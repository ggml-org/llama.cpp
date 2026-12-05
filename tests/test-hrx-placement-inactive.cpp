// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// engine #3824: the placement census counts only nodes that run. Builds the token / embd / mixed-batch input selection
// of llm_graph_context::build_inp_embd with ggml itself (no device), and checks placement_node_is_computed() per node.

#include "placement-active.h"

#include "ggml.h"

#include <cstdio>
#include <cstring>
#include <map>
#include <string>

static int failures = 0;

static void check(bool ok, const std::string & what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++failures;
    }
}

struct census {
    std::map<std::string, int> computed;   // op name -> count
    std::map<std::string, int> inactive;
};

static census count_nodes(ggml_cgraph * gf) {
    census c;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);
        auto & m = ggml::hrx::placement_node_is_computed(node) ? c.computed : c.inactive;
        m[ggml_op_name(node->op)]++;
    }
    return c;
}

static ggml_tensor * named(ggml_tensor * t, const char * name) {
    ggml_set_name(t, name);
    return t;
}

// The same shape as llama-graph.cpp: GET_ROWS pinned to the front with build_forward_order, then the three branches
// through ggml_build_forward_select, then one consumer.
static ggml_cgraph * build_input_selection(ggml_context * ctx, int idx) {
    const int64_t n_embd = 64, n_vocab = 32, n_tokens = 2, n_tok_rows = 1;
    ggml_cgraph * gf = ggml_new_graph(ctx);

    ggml_tensor * tok_embd     = named(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_vocab), "token_embd.weight");
    ggml_tensor * tokens       = named(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens), "inp_tokens");
    ggml_tensor * embd         = named(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens), "inp_embd");
    ggml_tensor * mixed_tokens = named(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok_rows), "inp_mixed_tokens");
    ggml_tensor * mixed_slots  = named(ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tok_rows), "inp_mixed_slots");
    ggml_tensor * mixed_embd   = named(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens), "inp_mixed_embd");
    for (ggml_tensor * t : { tokens, embd, mixed_tokens, mixed_slots, mixed_embd }) {
        ggml_set_input(t);
    }

    ggml_tensor * embd0 = ggml_get_rows(ctx, tok_embd, tokens);
    ggml_build_forward_order(gf, embd0);
    ggml_tensor * embd2 = ggml_get_rows(ctx, tok_embd, mixed_tokens);
    ggml_build_forward_order(gf, embd2);

    ggml_tensor * inps[3] = {
        embd0,
        embd,
        ggml_set_rows(ctx, ggml_dup(ctx, mixed_embd), embd2, mixed_slots),
    };
    ggml_tensor * cur = ggml_build_forward_select(gf, inps, 3, idx);
    ggml_build_forward_expand(gf, ggml_scale(ctx, cur, 2.0f));
    return gf;
}

static ggml_context * new_context() {
    ggml_init_params params = { 16 * 1024 * 1024, nullptr, true };
    return ggml_init(params);
}

int main() {
    // 1. A token batch (the warm-up and every decode step): the mixed branch is in the graph and never runs. These are
    //    the nodes Qwen4's strict load was refused on (DUP of inp_mixed_embd first).
    {
        ggml_context * ctx = new_context();
        const census c = count_nodes(build_input_selection(ctx, 0));
        check(c.inactive.count("DUP") == 1 && c.inactive.at("DUP") == 1, "token batch: the mixed DUP is inactive");
        check(c.inactive.count("SET_ROWS") == 1 && c.inactive.at("SET_ROWS") == 1, "token batch: the mixed SET_ROWS is inactive");
        check(c.inactive.count("GET_ROWS") == 1 && c.inactive.at("GET_ROWS") == 1, "token batch: the mixed-token GET_ROWS is inactive");
        check(c.computed.count("GET_ROWS") == 1 && c.computed.at("GET_ROWS") == 1, "token batch: the token GET_ROWS runs (order first, select later)");
        check(c.computed.count("SCALE") == 1, "token batch: the consumer runs");
        check(c.computed.count("DUP") == 0 && c.computed.count("SET_ROWS") == 0, "token batch: no mixed node counted as live");
        ggml_free(ctx);
    }
    // 2. A mixed batch: the mixed branch runs and the token GET_ROWS does not.
    {
        ggml_context * ctx = new_context();
        const census c = count_nodes(build_input_selection(ctx, 2));
        check(c.computed.count("DUP") == 1 && c.computed.count("SET_ROWS") == 1, "mixed batch: DUP and SET_ROWS run");
        check(c.computed.count("GET_ROWS") == 1 && c.computed.at("GET_ROWS") == 1, "mixed batch: the mixed-token GET_ROWS runs");
        check(c.inactive.count("GET_ROWS") == 1 && c.inactive.at("GET_ROWS") == 1, "mixed batch: the token GET_ROWS is inactive");
        check(c.inactive.count("DUP") == 0 && c.inactive.count("SET_ROWS") == 0, "mixed batch: no live node counted as inactive");
        ggml_free(ctx);
    }
    // 3. An embd batch: both GET_ROWS and the mixed branch are inactive; only the consumer runs.
    {
        ggml_context * ctx = new_context();
        const census c = count_nodes(build_input_selection(ctx, 1));
        check(c.computed.size() == 1 && c.computed.count("SCALE") == 1, "embd batch: only the consumer runs");
        check(c.inactive.count("GET_ROWS") == 1 && c.inactive.at("GET_ROWS") == 2, "embd batch: both GET_ROWS are inactive");
        ggml_free(ctx);
    }
    // 4. A plain graph with no select: every node runs, so strict sees all of them as before.
    {
        ggml_context * ctx = new_context();
        ggml_cgraph *  gf  = ggml_new_graph(ctx);
        ggml_tensor *  a   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 2);
        ggml_build_forward_expand(gf, ggml_scale(ctx, ggml_dup(ctx, a), 2.0f));
        const census c = count_nodes(gf);
        check(c.inactive.empty(), "plain graph: no node is inactive");
        check(c.computed.count("DUP") == 1 && c.computed.count("SCALE") == 1, "plain graph: DUP and SCALE run");
        ggml_free(ctx);
    }
    check(!ggml::hrx::placement_node_is_computed(nullptr), "a null node is not counted");

    if (failures != 0) {
        std::printf("test-hrx-placement-inactive: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test-hrx-placement-inactive: OK\n");
    return 0;
}
