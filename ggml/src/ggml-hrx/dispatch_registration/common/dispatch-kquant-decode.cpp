// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Decode projections (1 token, or 2-8 for MTP / speculative verify batches) on Q2_K, Q3_K, Q4_K, Q5_K,
// Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, Q8_0, TQ1_0, TQ2_0, MXFP4, NVFP4 and Q2_0 weights, read in
// their GGUF block layout (and exact-ternary Q4_0 repacked to 2 bits, see kquant_ternary; Q1_0 and PrismML's PQ2_0 /
// PTQ1_0 in their group-128 GGUF layout)
// (ops/kquant_decode_f32.loom): FFN gate/up pairs fused with SwiGLU, and plain projections with an
// optional following residual ADD. Mixed-quant models (Unsloth UD-Q4_K_XL and similar) pair these
// types freely per layer; without this they take the generic dequantize-4-values-at-a-time
// kernels.

#include "dispatch-kquant-decode.h"

#include "dispatch-mul-mat-common.h"
#include "dispatch-q4k-packed-tail.h"
#include "dispatch/ternary-q4-0.h"
#include "graph/graph-matcher.h"

#include <string>
#include <utility>
#include <vector>

namespace ggml::hrx {

namespace {

static constexpr KernelCatalogRef kKQuantSwiGLUDecodeKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_kquant_swiglu_decode_f32");
static constexpr KernelCatalogRef kKQuantMulMatDecodeKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_kquant_mul_mat_decode_f32");
// 2..8 tokens (MTP / speculative verify batches): weights dequantized once per lane for all tokens.
static constexpr KernelCatalogRef kKQuantSwiGLUDecodeTokensKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_kquant_swiglu_decode_tokens_f32");
static constexpr KernelCatalogRef kKQuantMulMatDecodeTokensKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_kquant_mul_mat_decode_tokens_f32");

bool kquant_format(CommonMulMatWeightFormat format) {
    switch (format) {
        case CommonMulMatWeightFormat::Q2K:
        case CommonMulMatWeightFormat::IQ1_S:
        case CommonMulMatWeightFormat::IQ1_M:
        case CommonMulMatWeightFormat::IQ2_XXS:
        case CommonMulMatWeightFormat::IQ2_XS:
        case CommonMulMatWeightFormat::IQ3_XXS:
        case CommonMulMatWeightFormat::IQ2_S:
        case CommonMulMatWeightFormat::Q3K:
        case CommonMulMatWeightFormat::Q4K:
        case CommonMulMatWeightFormat::Q5K:
        case CommonMulMatWeightFormat::Q6K:
        case CommonMulMatWeightFormat::IQ3_S:
        case CommonMulMatWeightFormat::IQ4_NL:
        case CommonMulMatWeightFormat::IQ4_XS:
        case CommonMulMatWeightFormat::Q8_0:
        case CommonMulMatWeightFormat::Q1_0:
        case CommonMulMatWeightFormat::PQ2_0:
        case CommonMulMatWeightFormat::PTQ1_0:
        case CommonMulMatWeightFormat::TQ1_0:
        case CommonMulMatWeightFormat::TQ2_0:
        case CommonMulMatWeightFormat::MXFP4:
        case CommonMulMatWeightFormat::NVFP4:
        case CommonMulMatWeightFormat::Q2_0:
            return true;
        default:
            return false;
    }
}

// Q4_0 joins as packed ternary (format 90, dispatch/ternary-q4-0.h) when GGML_HRX_TERNARY_Q4_0 is set, and
// TQ2_0 (BitNet b1.58's ternary GGUF format) always joins -- it is ternary by definition, so it is repacked
// to the same k128 layout at upload (which verifies every value and fails on a non-ternary code) and rides
// this fast decode kernel instead of the generic dequant-to-f32 mul_mat. The weight binding asks for the
// repacked layout; prefill (> kMaxTokens tokens) still uses the native WMMA mul_mat path.
bool kquant_ternary(const CommonMulMatMatch & match) {
    if (match.input_size % 256 != 0) {
        return false;
    }
    return (match.weight_format == CommonMulMatWeightFormat::Q4_0 && ternary_q4_0_enabled()) ||
           match.weight_format == CommonMulMatWeightFormat::TQ2_0;
}

bool kquant_supported(const CommonMulMatMatch & match) {
    // NOT under the IQ4_NL decode guard (common_decode_matvec_format_refused), on purpose: that guard covers kernels
    // built on mul_mat_f32_f32_decode.loom's body, the one that page-faulted on IQ4_NL (#557, #562), and this family's
    // ops/kquant_decode_f32.loom does not import that body. #561 refused IQ4_NL here by analogy; on the owned-group SDK
    // that sent the single-token IQ4_NL matmuls of mixed-quant UD models to the CPU (engine #3818's hw_gate: placement
    // qwen3.8-27b, 9 unexplained MUL_MAT off HRX), while at 14b72b76 this family ran them on HRX with a clean dmesg.
    return kquant_format(match.weight_format) || kquant_ternary(match);
}

int64_t kquant_format_value(const CommonMulMatMatch & match) {
    return kquant_ternary(match) ? kTernaryQ40K128FormatValue : common_mul_mat_format_config_value(match.weight_format);
}

DispatchBinding kquant_weight_binding(const CommonMulMatMatch & match) {
    if (kquant_ternary(match)) {
        return { match.weight->id,
                 0,
                 ternary_q4_0_k128_bytes(match.input_size, match.output_size),
                 kTernaryQ40K128Layout,
                 match.weight->type,
                 match.input_size,
                 match.output_size,
                 match.weight->byte_count };
    }
    return { match.weight->id, 0, match.weight->byte_count };
}

// The kernels' config ranges (ops/kquant_decode_f32.loom).
constexpr int64_t kMaxInputSize  = 65536;
constexpr int64_t kMaxOutputSize = 1048576;
constexpr int64_t kMaxTokens     = 8;
// engine#3035: the widest node a chunked prefill row may span, in tokens -- one short of the 256-token floor every
// wide IQ* prefill matcher declares, so a chunked row cannot steal the band those own. The chunker splits it into
// ceil(255 / 8) = 32 parts, each still within the kernel's own width; at the old 8 x 16 = 128 ceiling a 129..255-token
// node was too wide to chunk and, needing a multiple of 256, also refused by the wide matchers (measured: -ub 200 at
// 10.0 tok/s against 59.13 at -ub 8).
constexpr int64_t kMaxChunkedTokens = 255;

// A MUL_MAT with 1..kMaxTokens tokens: the common matcher's decode form admits exactly one token and
// its prefill form two or more.
CommonMulMatMatch match_few_token_mul_mat(const Graph & graph, const GraphNode * node, KernelCatalogRef kernel,
                                          int64_t max_tokens = kMaxTokens) {
    CommonMulMatMatch match = common_match_mul_mat_any_format(graph, node, kernel, true);
    if (!match.matched()) {
        match = common_match_mul_mat_any_format(graph, node, kernel, false);
    }
    if (!match.matched() || match.token_count > max_tokens) {
        return {};
    }
    return match;
}

// engine#3035: serve a node wider than the kernel from N token-dimension parts of that same kernel. Measured at pin
// 47c95e15c: -ub 8 runs these rows at 47.3-50.2 tok/s, and -ub 16 collapses to 4.77 because a >8-token node declined
// here and the FFN and projections fell to the generic f32 path (trace: mul_mat_swiglu_f32_f32_wmma and
// mul_mat_add_f32_f32_wmma at token_count=10,12,16). Two chained 8-token parts cost ~0.31 s where that generic node
// costs 3.35 s. The parts are balanced (base + one extra for the first `extra` of them) and each carries its own
// `ggml.kquant_decode.token_count`; only the token-major bindings are re-sliced, so weights stay whole.
struct KQuantChunkBinding {
    size_t binding;
    size_t row_bytes;
    size_t last_row_bytes;
};

static bool append_kquant_token_chunks(const Dispatch & whole, int64_t token_count,
                                       std::initializer_list<KQuantChunkBinding> bindings,
                                       DispatchMatch & dispatch_match) {
    const int64_t chunk_count = (token_count + kMaxTokens - 1) / kMaxTokens;
    const int64_t base        = token_count / chunk_count;
    const int64_t extra       = token_count % chunk_count;
    int64_t       first       = 0;
    for (int64_t chunk = 0; chunk < chunk_count; ++chunk) {
        const int64_t count = base + (chunk < extra ? 1 : 0);
        Dispatch      part  = whole;
        part.kernel.compile_parameters["ggml.kquant_decode.token_count"] = std::to_string(count);
        for (const KQuantChunkBinding & b : bindings) {
            const size_t skip = static_cast<size_t>(first) * b.row_bytes;
            part.bindings[b.binding].offset = whole.bindings[b.binding].offset + skip;
            part.bindings[b.binding].length = static_cast<size_t>(count - 1) * b.row_bytes + b.last_row_bytes;
        }
        dispatch_match.dispatches.push_back(std::move(part));
        first += count;
    }
    return true;
}

// A value is ready at this root when its producer (looking through layout aliases) is a graph input
// or an already-claimed node. A dispatch is emitted at its root's position, so reading a value that
// a later-rooted fusion will produce fails with "reads transient value before write".
bool value_ready(const DispatchMatchContext & context, ValueId id) {
    const Graph & graph = context.graph;
    for (int depth = 0; depth < 16; ++depth) {
        const GraphNode * producer = graph.index().producer(id);
        if (producer == nullptr) {
            return true;
        }
        size_t index = 0;
        if (!graph.index().node_index(producer, index) || index >= context.covered_nodes.size()) {
            return false;
        }
        if (context.covered_nodes[index]) {
            return true;
        }
        if (!is_layout_alias_node(graph, *producer) || producer->inputs.empty()) {
            return false;
        }
        id = producer->inputs[0];
    }
    return false;
}

// Some fused producers (e.g. qwen3_moe's routed down + next-layer norm) publish the next input only
// as a Q8_1 alternate and never write the F32 value when every consumer reads the alternate.
// These kernels read F32, so leave such inputs to the q8 consumers.
bool has_q8_alternate(const DispatchMatchContext & context, const Value & input, int64_t input_size,
                      int64_t token_count) {
    const size_t bytes = static_cast<size_t>(token_count) * ggml_row_size(GGML_TYPE_Q8_1, input_size);
    return find_alternate_value(context.graph, context.plan, input.id, GGML_TYPE_Q8_1, bytes) != nullptr;
}

// engine #2137: a 2-to-8-token batch (a short prompt, or a speculative verify batch) where prefill reads this Q4_K /
// Q6_K weight in the packed rows. These kernels read the stored layout, so taking the batch would add a second device
// copy of the weight; the packed prefill kernels take it instead. A single token, and a weight prefill reads stored (for
// example one decode already holds stored, dispatch-q4k-packed-tail.h), stay here.
// The upper end is kMaxTokens in this file: the callers reject larger batches before asking. The predicate would still
// be correct above it, because prefill reads these weights packed there too.
// Not for a weight a GET_ROWS also reads stored (a tied token embedding, engine #1316): prefill cannot pack that one
// (dispatch-mul-mat.cpp, weight_has_native_layout_reader), so it reads the same stored copy these kernels read, and
// declining would only hand the batch to a slower kernel. Same clause as the conv4 matcher in dispatch-ssm-conv.cpp.
bool few_token_batch_reads_packed(const Graph & graph, const CommonMulMatMatch & match) {
    if (match.token_count <= 1 || match.weight == nullptr) {
        return false;
    }
    for (const GraphNode * consumer : graph.index().consumers(match.weight->id)) {
        if (consumer != nullptr && consumer->op == GGML_OP_GET_ROWS) {
            return false;
        }
    }
    if (match.weight->type == GGML_TYPE_Q4_K) {
        return q4k_packed_tail_weight_ok(*match.weight, match.input_size, match.output_size) &&
               q4k_packed_tail_enabled(*match.weight);
    }
    if (match.weight->type == GGML_TYPE_Q6_K) {
        return q6k_packed_rows_weight_ok(*match.weight, match.input_size, match.output_size) &&
               q6k_packed_rows_enabled(*match.weight);
    }
    return false;
}

bool uncovered(const DispatchMatchContext & context, const GraphNode * node) {
    size_t index = 0;
    return context.graph.index().node_index(node, index) && index < context.covered_nodes.size() &&
           !context.covered_nodes[index];
}

bool match_kquant_swiglu_decode(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    const Graph & graph = context.graph;
    if (!graph.has_index()) {
        return false;
    }
    const CommonMulMatMatch root = match_few_token_mul_mat(graph, context.root_node, kKQuantSwiGLUDecodeKernel,
                                                           kMaxChunkedTokens);
    if (!root.matched() || root.token_count < 1 || root.token_count > kMaxChunkedTokens ||
        !kquant_supported(root) ||
        root.input_size % 256 != 0 || root.input_size > kMaxInputSize || root.output_size > kMaxOutputSize ||
        !value_ready(context, root.input->id) ||
        has_q8_alternate(context, *root.input, root.input_size, root.token_count) ||
        few_token_batch_reads_packed(graph, root)) {
        return false;
    }

    // The root's only consumer is a SwiGLU whose other operand is a matching MUL_MAT of the same input.
    const std::vector<const GraphNode *> & root_consumers = graph.index().consumers(context.root_node->output);
    const GraphNode * glu = root_consumers.size() == 1 ? root_consumers.front() : nullptr;
    BinaryKind        op;
    if (glu == nullptr || glu->inputs.size() != 2 || !common_fused_binary_kind_from_params(glu->params, op) ||
        op != BinaryKind::SwiGLU || !uncovered(context, glu)) {
        return false;
    }
    const bool root_is_gate = glu->inputs[0] == context.root_node->output;
    if (!root_is_gate && glu->inputs[1] != context.root_node->output) {
        return false;
    }
    const ValueId     peer_id = root_is_gate ? glu->inputs[1] : glu->inputs[0];
    const GraphNode * peer    = graph.index().producer(peer_id);
    if (peer == nullptr || peer == context.root_node || !uncovered(context, peer) ||
        graph.index().consumers(peer_id).size() != 1) {
        return false;
    }
    const CommonMulMatMatch other = match_few_token_mul_mat(graph, peer, kKQuantSwiGLUDecodeKernel);
    if (!other.matched() || !kquant_supported(other) || other.input->id != root.input->id ||
        other.input_size != root.input_size || other.output_size != root.output_size ||
        other.token_count != root.token_count || few_token_batch_reads_packed(graph, other)) {
        return false;
    }
    const Value * output = common_graph_value(graph, glu->output);
    if (output == nullptr || output->type != GGML_TYPE_F32 || !output->contiguous ||
        !common_same_shape(*output, *root.output)) {
        return false;
    }

    const CommonMulMatMatch & gate = root_is_gate ? root : other;
    const CommonMulMatMatch & up   = root_is_gate ? other : root;
    for (const GraphNode * node : { context.root_node, peer, glu }) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, node, dispatch_match.covered_nodes)) {
            dispatch_match.covered_nodes.clear();
            return false;
        }
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(root.token_count == 1 ? kKQuantSwiGLUDecodeKernel :
                                                                         kKQuantSwiGLUDecodeTokensKernel);
    if (root.token_count > 1) {
        dispatch.kernel.compile_parameters.emplace("ggml.kquant_decode.token_count",
                                                   std::to_string(root.token_count));
    }
    dispatch.kernel.compile_parameters.emplace("ggml.kquant_swiglu_decode.input_size",
                                               std::to_string(root.input_size));
    dispatch.kernel.compile_parameters.emplace("ggml.kquant_swiglu_decode.output_size",
                                               std::to_string(root.output_size));
    dispatch.kernel.compile_parameters.emplace("ggml.kquant_swiglu_decode.gate_weight_format",
                                               std::to_string(kquant_format_value(gate)));
    dispatch.kernel.compile_parameters.emplace("ggml.kquant_swiglu_decode.up_weight_format",
                                               std::to_string(kquant_format_value(up)));
    dispatch.bindings.push_back({ root.input->id, 0, root.input->byte_count });
    dispatch.bindings.push_back(kquant_weight_binding(gate));
    dispatch.bindings.push_back(kquant_weight_binding(up));
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    if (root.token_count > kMaxTokens) {
        // The fused pair takes the same token-dimension parts as the plain row: both weights stay whole (bindings 1
        // and 2), only the activation and the packed gate/up output are sliced. The GLU node stays covered by the
        // path, so no separate dispatch appears for it.
        const size_t input_row   = static_cast<size_t>(root.input->nb[1]);
        const size_t input_last  = static_cast<size_t>(root.input_size) * sizeof(float);
        const size_t output_row  = static_cast<size_t>(root.output->nb[1]);
        const size_t output_last = static_cast<size_t>(root.output_size) * sizeof(float);
        return append_kquant_token_chunks(dispatch, root.token_count,
                                          { { 0, input_row, input_last }, { 3, output_row, output_last } },
                                          dispatch_match);
    }
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}


bool match_kquant_mul_mat_decode_impl(const DispatchMatchContext & context, DispatchMatch & dispatch_match,
                                      bool require_add, bool allow_token_chunk = false) {
    const Graph & graph = context.graph;
    if (!graph.has_index()) {
        return false;
    }
    const int64_t root_max_tokens = allow_token_chunk ? kMaxChunkedTokens : kMaxTokens;
    const CommonMulMatMatch root =
        match_few_token_mul_mat(graph, context.root_node, kKQuantMulMatDecodeKernel, root_max_tokens);
    if (!root.matched() || root.token_count < 1 || root.token_count > root_max_tokens || !kquant_supported(root) ||
        root.input_size % 256 != 0 || root.input_size > kMaxInputSize || root.output_size > kMaxOutputSize ||
        !value_ready(context, root.input->id) ||
        has_q8_alternate(context, *root.input, root.input_size, root.token_count) ||
        few_token_batch_reads_packed(graph, root)) {
        return false;
    }

    // Fold a following residual ADD (the projection's only consumer) into the store.
    const Value *     addend = nullptr;
    const Value *     output = root.output;
    const GraphNode * add    = common_find_only_consumer_with_op(graph, root.output->id, GGML_OP_ADD);
    if (add != nullptr && common_binary_node_is_add(*add) && uncovered(context, add)) {
        const bool    root_is_lhs = add->inputs[0] == root.output->id;
        const Value * other       = common_graph_value(graph, root_is_lhs ? add->inputs[1] : add->inputs[0]);
        const Value * sum         = common_graph_value(graph, add->output);
        if ((root_is_lhs || add->inputs[1] == root.output->id) && other != nullptr && sum != nullptr &&
            other->type == GGML_TYPE_F32 && sum->type == GGML_TYPE_F32 && other->contiguous && sum->contiguous &&
            common_same_shape(*root.output, *other) && common_same_shape(*root.output, *sum) &&
            value_ready(context, other->id)) {
            addend = other;
            output = sum;
        } else {
            add = nullptr;
        }
    } else {
        add = nullptr;
    }
    if (require_add && add == nullptr) {
        return false;
    }

    if (!append_covered_node_index_once(graph, context.covered_nodes, context.root_node,
                                        dispatch_match.covered_nodes) ||
        (add != nullptr &&
         !append_covered_node_index_once(graph, context.covered_nodes, add, dispatch_match.covered_nodes))) {
        dispatch_match.covered_nodes.clear();
        return false;
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(root.token_count == 1 ? kKQuantMulMatDecodeKernel :
                                                                         kKQuantMulMatDecodeTokensKernel);
    if (root.token_count > 1) {
        dispatch.kernel.compile_parameters.emplace("ggml.kquant_decode.token_count",
                                                   std::to_string(root.token_count));
    }
    dispatch.kernel.compile_parameters.emplace("ggml.kquant_mul_mat_decode.input_size",
                                               std::to_string(root.input_size));
    dispatch.kernel.compile_parameters.emplace("ggml.kquant_mul_mat_decode.output_size",
                                               std::to_string(root.output_size));
    dispatch.kernel.compile_parameters.emplace("ggml.kquant_mul_mat_decode.weight_format",
                                               std::to_string(kquant_format_value(root)));
    dispatch.kernel.compile_parameters.emplace("ggml.kquant_mul_mat_decode.add", addend != nullptr ? "1" : "0");
    dispatch.bindings.push_back({ root.input->id, 0, root.input->byte_count });
    dispatch.bindings.push_back(kquant_weight_binding(root));
    // Without an ADD the addend is never read; bind the input in its place.
    const Value * addend_binding = addend != nullptr ? addend : root.input;
    dispatch.bindings.push_back({ addend_binding->id, 0, addend_binding->byte_count });
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    if (allow_token_chunk && root.token_count > kMaxTokens) {
        const size_t input_row   = static_cast<size_t>(root.input->nb[1]);
        const size_t input_last  = static_cast<size_t>(root.input_size) * sizeof(float);
        const size_t output_row  = static_cast<size_t>(root.output->nb[1]);
        const size_t output_last = static_cast<size_t>(root.output_size) * sizeof(float);
        // binding 2 is the addend when one is folded in and the input when not, so it carries that binding's strides.
        const size_t other_row  = addend != nullptr ? output_row : input_row;
        const size_t other_last = addend != nullptr ? output_last : input_last;
        return append_kquant_token_chunks(dispatch, root.token_count,
                                          { { 0, input_row, input_last },
                                            { 2, other_row, other_last },
                                            { 3, output_row, output_last } },
                                          dispatch_match);
    }
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

bool match_kquant_mul_mat_decode(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    return match_kquant_mul_mat_decode_impl(context, dispatch_match, false);
}

bool match_kquant_mul_mat_add_decode(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    return match_kquant_mul_mat_decode_impl(context, dispatch_match, true);
}

// engine#2832: the 2..8-token batch form, i.e. what prefill reads once the batch is chunked small. 1 is
// excluded so decode keeps its own row; above kMaxTokens is excluded because that is the kernel's width.
//
// The 1-bit codebook family plus Q8_0: that is the set measured to gain, and every neighbouring set measured to
// lose. Q8_0 is in it on a measured basis, not a taxonomic one -- the claim log shows the band's q8_0 hits are the
// small 48-wide projection (`in=5120 out=48`) and they are the largest single group in the winning model, while the
// losing model is 52 % `q5_K` claims.
//   IQ1_S model, UBATCH=8   44.2 -> 19.9 and 45.4 -> 20.0 ms/token     the win, output identical
//   Q4_K_XL model, same     13.9 -> 21.3, 13.8 -> 19.3, 13.9 -> 21.3    a loss, three times
// so a wide row is not safe: the loss is this row taking formats whose other reader is faster in this band (Q4_K,
// Q5_K and Q6_K have packed prefill tails, engine#2137; IQ4_NL and IQ4_XS likewise). With this guard the Q4_K_XL
// model measures 13.8 -> 13.8, i.e. inert rather than merely acceptable. Widening this list is a measurement, not
// an edit.
static bool kquant_reuse_format(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

bool match_kquant_mul_mat_few_token_prefill(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    // The probe's own ceiling is the parameter, not the kernel width: leaving it at the default capped the probe at 8
    // tokens, so the row never saw a 16-token node at all and the chunked emit below could never run (measured: the
    // patch was inert, ub16 4.77 -> 4.71, and a diagnostic inside the row printed zero lines because probe.matched()
    // was already false).
    const CommonMulMatMatch probe = match_few_token_mul_mat(context.graph, context.root_node,
                                                            kKQuantMulMatDecodeKernel,
                                                            kMaxChunkedTokens);
    if (!probe.matched() || probe.token_count < 2 || probe.token_count > kMaxChunkedTokens ||
        probe.weight == nullptr || !kquant_reuse_format(probe.weight->type)) {
        return false;
    }
    // DIAGNOSTIC (local, not for the PR): the chunked path did not claim a 16-token node, so say which guard in
    // match_kquant_mul_mat_decode_impl rejects it before guessing. GGML_HRX_KQUANT_CHUNK_DIAG=1.
    if (std::getenv("GGML_HRX_KQUANT_CHUNK_DIAG") != nullptr && probe.token_count > kMaxTokens) {
        std::fprintf(stderr,
                     "kquant-chunk-diag: tokens=%lld supported=%d q8_alt=%d packed=%d ready=%d in_mod256=%lld "
                     "out=%lld\n",
                     static_cast<long long>(probe.token_count), kquant_supported(probe) ? 1 : 0,
                     has_q8_alternate(context, *probe.input, probe.input_size, probe.token_count) ? 1 : 0,
                     few_token_batch_reads_packed(context.graph, probe) ? 1 : 0,
                     value_ready(context, probe.input->id) ? 1 : 0,
                     static_cast<long long>(probe.input_size % 256), static_cast<long long>(probe.output_size));
    }
    return match_kquant_mul_mat_decode_impl(context, dispatch_match, false, true);
}

}  // namespace

void register_kquant_decode_dispatches(DispatchRegistryBuilder & registry) {
    // Above common.mul_mat_swiglu.symmetric_i4_lowrow_adjacent_dual (310): that path repacks the
    // weights to int4 at first use and quantizes activations to int4, and under llama-server it
    // made 27B decode 10.7 tok/s against 11.9 with this kernel.
    registry.add({
        "kquant.swiglu.decode_f32",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        315,
        DispatchSource::Common,
        match_kquant_swiglu_decode,
    });
    // Projection + residual ADD above common.mul_mat_postops.f32_f32_wmma (180), which otherwise takes
    // the 2-8 token (MTP verify) projections through the prefill WMMA kernel.
    registry.add({
        "kquant.mul_mat_add.decode_f32",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        185,
        DispatchSource::Common,
        match_kquant_mul_mat_add_decode,
    });
    // Plain projections above the generic common.mul_mat f32 matchers (80/70/60), below every
    // specialized one.
    // engine#2832: ABOVE hip.dense_prefill.mm (299) and above common.mul_mat.q6_k_aligned_skinny (300), which would
    // otherwise win by registration order at equal priority. The add-on matcher claims an IQ1_S prefill and walks it
    // at decode width (llama-bench on this model: pp512 12.02 tok/s vs tg32 12.57), so the reuse kernel below at 85
    // never decides a prefill node; at 301 it is selected and the 1-bit model prefills 4.5x faster.
    registry.add({
        "kquant.mul_mat.few_token_prefill_f32",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        301,
        DispatchSource::Common,
        match_kquant_mul_mat_few_token_prefill,
    });
    registry.add({
        "kquant.mul_mat.decode_f32",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        85,
        DispatchSource::Common,
        match_kquant_mul_mat_decode,
    });
}

}  // namespace ggml::hrx
