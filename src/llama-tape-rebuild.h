#pragma once

// tape-follow-cell (B70-C43): the speculative tape rebuild in several graph parts.
//
// The rebuild graph (llama_qwen4exp_tape_rebuild_graph) chains one block of ops per verify ubatch ("segment") of the
// sequence through every recurrent layer, so it has about n_layer * (NODES_LAYER + NODES_SEG * n_segs) nodes. It used
// a fixed graph of 16384 nodes: with 36 recurrent layers that holds ~23 segments. A verify batch is normally one or
// two ubatches, but with three sequences in one batch split_equal can hand the long draft out a few rows per ubatch
// (B70-C43: 4 rows per ubatch, ~60 segments for a 256-row n-gram draft), and the graph build hit
// GGML_ASSERT(cgraph->n_nodes < cgraph->size). The rebuild now runs the segments in parts of at most
// llama_tape_rb_segs_per_part() segments, each part its own graph compute: the state after a part's last segment is
// written to plane 0 of the cell and read back by the next part (the same f32 bytes the single graph passed along),
// the conv histories are written by the last part only. Header only, so test-server-component can check the node
// bounds and the part plan with the same segment builder on the CPU backend.

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

// graph size of one rebuild part (also the size spec_tape_run reserves)
#define LLAMA_TAPE_RB_GRAPH_NODES 16384u

// upper bounds of the nodes one segment / one layer's fixed part adds (counted: 19 and 17; test-server-component
// checks the segment bound against llama_tape_rb_segment)
#define LLAMA_TAPE_RB_NODES_SEG   20u
#define LLAMA_TAPE_RB_NODES_LAYER 24u

struct llama_tape_rb_seg {
    uint32_t row0; // first tape row written by one ubatch
    uint32_t n;    // rows of the sequence in that ubatch
};

// upper bound of the nodes of a graph over n_layer recurrent layers and n_segs segments
static inline uint64_t llama_tape_rb_nodes(uint32_t n_layer, uint32_t n_segs) {
    return (uint64_t) n_layer*(LLAMA_TAPE_RB_NODES_LAYER + (uint64_t) LLAMA_TAPE_RB_NODES_SEG*n_segs);
}

// most segments one part may hold within `budget` nodes (0 = not even one: the rebuild cannot run)
static inline uint32_t llama_tape_rb_segs_per_part(uint32_t n_layer, uint32_t budget) {
    if (n_layer == 0) {
        return UINT32_MAX;
    }
    const uint32_t per_layer = budget/n_layer;
    if (per_layer < LLAMA_TAPE_RB_NODES_LAYER + LLAMA_TAPE_RB_NODES_SEG) {
        return 0;
    }
    return (per_layer - LLAMA_TAPE_RB_NODES_LAYER)/LLAMA_TAPE_RB_NODES_SEG;
}

// the parts [seg0, seg1) over n_segs segments; empty when per_part == 0 or n_segs == 0
static inline std::vector<std::pair<uint32_t, uint32_t>> llama_tape_rb_parts(uint32_t n_segs, uint32_t per_part) {
    std::vector<std::pair<uint32_t, uint32_t>> res;
    if (per_part == 0) {
        return res;
    }
    for (uint32_t s0 = 0; s0 < n_segs; s0 += std::min(per_part, n_segs - s0)) {
        res.emplace_back(s0, s0 + std::min(per_part, n_segs - s0));
    }
    return res;
}

// the segments that wrote rows 0..n_keep-1, in order from row 0 without gaps; false if they do not cover them
static inline bool llama_tape_rb_cover(const std::vector<llama_tape_rb_seg> & all, uint32_t n_keep,
                                       std::vector<llama_tape_rb_seg> & out) {
    out.clear();
    uint32_t r_end = 0;
    for (const auto & sg : all) {
        if (sg.row0 >= n_keep) {
            break;
        }
        if (sg.row0 != r_end || sg.n == 0) {
            return false;
        }
        out.push_back(sg);
        r_end = sg.row0 + sg.n;
    }
    return !out.empty() && r_end >= n_keep;
}

// the l2 norm of build_layer_attn_linear (models.h build_gdn_l2_norm: the same two ops)
static inline ggml_tensor * llama_tape_rb_l2_norm(ggml_context * ctx, ggml_tensor * x, float eps) {
    const float n = x->ne[0];
    return ggml_scale(ctx, ggml_rms_norm(ctx, x, eps/n), 1.0f/sqrtf(n));
}

struct llama_tape_rb_dims {
    int64_t head_k_dim;
    int64_t num_k_heads;
    int64_t head_v_dim;
    int64_t num_v_heads;
    int64_t K;        // GDN snapshot slots (n_rs_seq + 1)
    float   eps_norm;
};

// one verify ubatch's ops (as build_layer_attn_linear ran them): ssm_conv + silu over its n rows (state_cols columns
// of history before row0, from x_all = [old history | tape rows]), the l2 norms, and GATED_DELTA_NET over the first m
// rows from `state`. g_tape / b_tape: the taped gate / beta [H_v, rows, n_seq] (as fed to GATED_DELTA_NET), gb_seq
// the sequence's index in them. Returns the state after the m rows (a view of the GDN output, [S_v, S_v, H_v, 1]).
static inline ggml_tensor * llama_tape_rb_segment(ggml_context * ctx0, const llama_tape_rb_dims & d,
        ggml_tensor * x_all, ggml_tensor * conv_kernel, ggml_tensor * g_tape, ggml_tensor * b_tape, size_t gb_seq,
        ggml_tensor * state, uint32_t row0, int64_t n, int64_t m) {
    const int64_t state_cols = conv_kernel->ne[0] - 1;
    const int64_t C          = x_all->ne[1];

    // this ubatch's conv input: state_cols columns before its first row, then its rows
    ggml_tensor * conv_input = ggml_cont(ctx0, ggml_view_2d(ctx0, x_all, state_cols + n, C, x_all->nb[1],
            (size_t) row0*ggml_element_size(x_all)));
    conv_input = ggml_reshape_3d(ctx0, conv_input, state_cols + n, C, 1);

    ggml_tensor * conv_out = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    conv_out = ggml_silu(ctx0, conv_out);

    const size_t nb1_qkv = ggml_row_size(conv_out->type, C);

    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_out, d.head_k_dim, d.num_k_heads, n, 1,
            ggml_row_size(conv_out->type, d.head_k_dim), nb1_qkv, nb1_qkv*n, 0);
    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_out, d.head_k_dim, d.num_k_heads, n, 1,
            ggml_row_size(conv_out->type, d.head_k_dim), nb1_qkv, nb1_qkv*n,
            d.head_k_dim*d.num_k_heads*ggml_element_size(conv_out));
    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_out, d.head_v_dim, d.num_v_heads, n, 1,
            ggml_row_size(conv_out->type, d.head_v_dim), nb1_qkv, nb1_qkv*n,
            ggml_row_size(conv_out->type, 2*d.head_k_dim*d.num_k_heads));

    q_conv = llama_tape_rb_l2_norm(ctx0, q_conv, d.eps_norm);
    k_conv = llama_tape_rb_l2_norm(ctx0, k_conv, d.eps_norm);

    // the first m rows go through the delta net
    ggml_tensor * q = ggml_view_4d(ctx0, q_conv, d.head_k_dim, d.num_k_heads, m, 1, q_conv->nb[1], q_conv->nb[2], q_conv->nb[3], 0);
    ggml_tensor * k = ggml_view_4d(ctx0, k_conv, d.head_k_dim, d.num_k_heads, m, 1, k_conv->nb[1], k_conv->nb[2], k_conv->nb[3], 0);
    ggml_tensor * v = ggml_view_4d(ctx0, v_conv, d.head_v_dim, d.num_v_heads, m, 1, v_conv->nb[1], v_conv->nb[2], v_conv->nb[3], 0);

    // gate and beta as taped: [1, H_v, m, 1], contiguous like the verify graph's
    ggml_tensor * g = ggml_view_4d(ctx0, g_tape, 1, d.num_v_heads, m, 1,
            ggml_element_size(g_tape), g_tape->nb[1], g_tape->nb[1]*m, gb_seq*g_tape->nb[2] + (size_t) row0*g_tape->nb[1]);
    ggml_tensor * b = ggml_view_4d(ctx0, b_tape, 1, d.num_v_heads, m, 1,
            ggml_element_size(b_tape), b_tape->nb[1], b_tape->nb[1]*m, gb_seq*b_tape->nb[2] + (size_t) row0*b_tape->nb[1]);

    ggml_tensor * gdn = ggml_gated_delta_net(ctx0, q, k, v, g, b, state, d.K);

    // slot 0 of the snapshot tail = the state after the last of the m rows
    const size_t attn_bytes = ggml_row_size(gdn->type, d.head_v_dim*d.num_v_heads*m);
    return ggml_view_4d(ctx0, gdn, d.head_v_dim, d.head_v_dim, d.num_v_heads, 1,
            ggml_row_size(gdn->type, d.head_v_dim),
            ggml_row_size(gdn->type, d.head_v_dim*d.head_v_dim),
            ggml_row_size(gdn->type, d.head_v_dim*d.head_v_dim*d.num_v_heads),
            attn_bytes);
}
