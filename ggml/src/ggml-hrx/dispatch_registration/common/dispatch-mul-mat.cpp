#include "dispatch-mul-mat.h"

#include "ggml-impl.h"

#include "dispatch-copy.h"

#include <cstdlib>

#include "dispatch-mul-mat-common.h"
#include "dispatch-q4k-packed-tail.h"
#include "dispatch-token-chunks.h"
#include "dispatch-mul-mat-iq3-xxs.h"
#include "dispatch-mul-mat-tail.h"
#include "ggml.h"
#include "graph/graph-matcher.h"
#include "kernel-corpus/kernel-corpus-catalog-verify.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

// The prefill tile's token range: `common_is_supported_prefill_token_count` caps a single dispatch at 2048 tokens, which
// is a tile bound rather than a shape or layout limit. A vision graph contracts far more rows at once (a CLIP attention
// matmul is 8464 image tokens x 16 planes), so those nodes fell to the CPU while every operand layout was fine. Chunk the
// token dimension instead, exactly as ROPE and FLASH_ATTN do above their kernel ranges.
static constexpr int64_t kMulMatPrefillMaxTokens = 2048;

static constexpr KernelCatalogRef kMulMatF32F32WmmaKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_f32_f32_wmma");
static constexpr KernelCatalogRef kMulMatF32F32NarrowSplitK4Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_f32_f32_narrow_split_k4");
static constexpr KernelCatalogRef kMulMatF32F32DecodeWave64Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_f32_f32_decode_wave64");
// Decode matvec over batch planes in one dispatch: token_count is the plane count, workgroup.id<y> is the plane, and the
// weight carries one contiguous matrix per plane (ops/mul_mat_f32_f32_decode.loom).
static constexpr KernelCatalogRef kMulMatF32F32DecodePlanesWave64Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_f32_f32_decode_planes_wave64");
// Past this many planes the per-plane loop is the safer shape: the grid dimension is fine, but a single dispatch this
// wide would be one launch whose tail decides the whole layer.
static constexpr int64_t kMulMatDecodePlanesMax = 512;

// GUARD (engine #3809, fork #557): the decode matvec kernels are refused for IQ4_NL weights on the owned-group SDK
// until the page fault behind dense.iq4_nl.f32_f32_decode_wave64.1.1024.640 is proven fixed on hardware. That case
// faulted the GPU twice on 2026-12-04 and the second fault hung strixhalo. A bounds-checked CPU replay of the kernel's
// index arithmetic found and fixed one real out-of-bounds read (input_size % 256 != 0, the dequant block taken from
// the lane's block instead of its clamped k), and every HRX allocation now carries a 256-byte tail, but the faulting
// shape itself reads exactly to the last byte of its page-multiple buffers in the replay, so neither change is proven
// to be its fix. Refused here, an IQ4_NL matvec takes the next matcher (the dense WMMA kernel, or the CPU), which is
// slower and correct. Lift the guard only with a hardware run of that case in an attended window.
static bool decode_matvec_format_refused(CommonMulMatWeightFormat format) {
    return format == CommonMulMatWeightFormat::IQ4_NL;
}
static constexpr KernelCatalogRef kMulMatAddF32F32DecodeWave64Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_add_f32_f32_decode_wave64");
static constexpr KernelCatalogRef kMulMatBiasF32F32WmmaKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_bias_f32_f32_wmma");
static constexpr KernelCatalogRef kMulMatAddF32F32WmmaKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_add_f32_f32_wmma");
static constexpr KernelCatalogRef kMulMatBiasAddF32F32WmmaKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_bias_add_f32_f32_wmma");
static constexpr KernelCatalogRef kQuantizeF32SymmetricI4K64PlaneKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_quantize_f32_symmetric_i4_k64_plane");
static constexpr KernelCatalogRef kMulMatSymmetricI4WmmaKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_symmetric_i4_wmma");
static constexpr KernelCatalogRef kQuantizeF32SymmetricI4K32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_quantize_f32_symmetric_i4_k32");
static constexpr KernelCatalogRef kMulMatSymmetricI4LowRowWmmaKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_symmetric_i4_lowrow_wmma");
static constexpr KernelCatalogRef kMulMatSymmetricI4LowRowSplitK2WmmaKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_symmetric_i4_lowrow_split_k2_wmma");
static constexpr KernelCatalogRef kMulMatSymmetricI4LowRowSplitK2DirectDotKernels[] = {
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_symmetric_i4_lowrow_split_k2_direct_dot_c1"),
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_symmetric_i4_lowrow_split_k2_direct_dot_c2"),
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_symmetric_i4_lowrow_split_k2_direct_dot_c3"),
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_symmetric_i4_lowrow_split_k2_direct_dot_c4"),
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_symmetric_i4_lowrow_split_k2_direct_dot_c5"),
};
static constexpr KernelCatalogRef kQuantizeF32SymmetricI8K256Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_quantize_f32_symmetric_i8_k256");
static constexpr KernelCatalogRef kMulMatQ5KSymmetricI8WmmaKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_q5_k_symmetric_i8_wmma");
static constexpr KernelCatalogRef kMulMatQ5KIQ4XSQ8_1X4WmmaToken256Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_q5_k_iq4_xs_q8_1_x4_wmma_token256");
static constexpr KernelCatalogRef kMulMatQ4KF16WmmaPrefillWave32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_q4_k_f16_wmma_prefill_wave32");
static constexpr KernelCatalogRef kMulMatQ6KPackedToken1F16WmmaKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_q6_k_packed_token1_f16_wmma");
static constexpr int64_t          kMulMatQ6KPackedMaxOutputSize = 262144;
static constexpr KernelCatalogRef kMulMatQ6KI8PrepackedF16WmmaKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_q6_k_i8_prepacked_f16_wmma");
static constexpr KernelCatalogRef kMulMatQ6KF32WmmaPrefillWave32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_q6_k_f32_wmma_prefill_wave32");
static constexpr KernelCatalogRef kMulMatQ6KF16WmmaPrefillWave32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_q6_k_f16_wmma_prefill_wave32");
// engine #2832: the same schedule for an IQ1_S weight, whose motif arm reads stored 50-byte blocks and stages the
// 4 KiB codebook once per workgroup. IQ1_S reaches the corpus as format 26 (dispatch-mul-mat-weight-format.h).
static constexpr KernelCatalogRef kMulMatIQ1SF16WmmaPrefillWave32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_iq1_s_f16_wmma_prefill_wave32");
static constexpr KernelCatalogRef kMulMatIQ2XXSF16WmmaPrefillWave32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_iq2_xxs_f16_wmma_prefill_wave32");

static constexpr KernelCatalogRef kMulMatIQ2XSF16WmmaPrefillWave32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_iq2_xs_f16_wmma_prefill_wave32");
static constexpr KernelCatalogRef kMulMatIQ1MF16WmmaPrefillWave32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_iq1_m_f16_wmma_prefill_wave32");// engine #856: the same f16 prefill kernel reading the REPACKED int8 tiles the decode consumer already uses, so a
// q6_k weight needs ONE resident copy instead of one per layout. Opt-in (GGML_HRX_Q6K_PACKED_PREFILL=1): the stored
// path stays the default until PPL and tok/s are measured against it.
static constexpr KernelCatalogRef kMulMatQ6KF16WmmaPrefillFromPackedKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_q6_k_f16_wmma_prefill_from_packed");
static bool q6k_packed_prefill_enabled() {
    // Says which path it took, once. Without this the knob is invisible: GGML_HRX_LOG_DISPATCH prints registration names, and
    // this selection swaps the kernel ref *inside* one registration, so a dispatch histogram cannot tell the two apart - a run
    // with the knob on looks identical to one with it off (measured 2026-11-08, which is why this line exists).
    static const bool enabled = [] {
        const char * env = std::getenv("GGML_HRX_Q6K_PACKED_PREFILL");
        const bool   on  = env != nullptr && env[0] == '1';
        // ERROR, not INFO: the CLI's log sink drops WARN and below (the same reason #1316's gate logs at ERROR), and an
        // invisible selection is how the previous attempt at this validation came back "inconclusive".
        GGML_LOG_ERROR("%s: engine #856 q6_k prefill reads the %s layout (GGML_HRX_Q6K_PACKED_PREFILL=%s)\n", __func__,
                      on ? "REPACKED" : "stored", on ? "1" : "unset");
        return on;
    }();
    return enabled;
}
static constexpr KernelCatalogRef kSelectSymmetricI4K32GroupsKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_select_symmetric_i4_k32_groups");
static constexpr KernelCatalogRef kMulMatQ6KSymmetricI2ScanToken1Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_q6_k_symmetric_i2_scan_token1");
static constexpr KernelCatalogRef kTopK8F32PartitionsRegisterKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_top_k8_f32_partitions_register");
static constexpr KernelCatalogRef kTopK128F32ReduceGatherRegisterKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_top_k128_f32_reduce_gather_register");
static constexpr KernelCatalogRef kFillNegativeF32Kernel = GGML_HRX_KERNEL_REF("loom_libs", "ggml_fill_negative_f32");
static constexpr KernelCatalogRef kMulMatQ6KPackedSelectedRefineToken1Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_q6_k_packed_selected_refine_token1");

struct MulMatPostOpsMatch {
    const Value *                  input             = nullptr;
    const Value *                  weight            = nullptr;
    const Value *                  projection_output = nullptr;
    const Value *                  bias              = nullptr;
    const Value *                  residual_input    = nullptr;
    const Value *                  residual_output   = nullptr;
    const GraphNode *              bias_add_node     = nullptr;
    const GraphNode *              residual_add_node = nullptr;
    const GraphNode *              layout_node       = nullptr;
    std::vector<const GraphNode *> add_nodes;
    KernelCatalogRef               kernel                 = {};
    CommonMulMatWeightFormat       weight_format          = CommonMulMatWeightFormat::Q4K;
    int64_t                        input_size             = 0;
    int64_t                        output_size            = 0;
    int64_t                        token_count            = 0;
    bool                           has_bias               = false;
    bool                           has_residual           = false;
    bool                           requires_q8_activation = false;

    bool matched() const {
        return input != nullptr && weight != nullptr && projection_output != nullptr && residual_output != nullptr &&
               kernel.id != kUncatalogedKernelId && (has_bias || has_residual);
    }
};

struct DecodeMulMatAddMatch {
    CommonMulMatMatch root;
    const Value *     residual_input  = nullptr;
    const Value *     residual_output = nullptr;
    const GraphNode * add_node        = nullptr;

    bool matched() const {
        return root.matched() && residual_input != nullptr && residual_output != nullptr && add_node != nullptr;
    }
};

static bool is_bias_shape(const Value & value, int64_t output_size) {
    if (value.kind != ValueKind::External || value.type != GGML_TYPE_F32 || !value.contiguous ||
        value.ne[0] != output_size) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (value.ne[i] != 1) {
            return false;
        }
    }
    return true;
}

// engine #1316: a weight that some node reads in the native layout - a tied token embedding, gathered by GET_ROWS -
// cannot also be packed for this matmul. A command program holds one binding per value, so the packing request and the
// native request collide and the executor refuses the program ("weight value 0 has conflicting resident layout
// requests"), which is what made LLAMA_INPUT_LAYER_ON_DEV=1 fail with `ret = -3`. Using the native format here keeps both
// consumers on one resident copy.
static bool weight_has_native_layout_reader(const Graph & graph, const Value & value) {
    if (!graph.has_index()) {
        return false;
    }
    for (const GraphNode * consumer : graph.index().consumers(value.id)) {
        if (consumer != nullptr && consumer->op == GGML_OP_GET_ROWS) {
            return true;
        }
    }
    return false;
}

// engine #2137 (dispatch-q4k-packed-tail.h): the tiled path (more than 5 tokens, f32 activation) reading the packed
// row layout, when no other node of the graph reads the stored one (weight_has_native_layout_reader).
static bool q4k_packed_tail_applies(const DispatchMatchContext & context,
                                    const Value &                weight,
                                    CommonMulMatWeightFormat     format,
                                    int64_t                      token_count,
                                    int64_t                      input_size,
                                    int64_t                      output_size) {
    return format == CommonMulMatWeightFormat::Q4K && token_count > 5 && token_count <= kMulMatPrefillMaxTokens &&
           q4k_packed_tail_weight_ok(weight, input_size, output_size) &&
           !weight_has_native_layout_reader(context.graph, weight) && q4k_packed_tail_enabled(weight);
}

static bool q6k_packed_tail_applies(const DispatchMatchContext & context,
                                    const Value &                weight,
                                    CommonMulMatWeightFormat     format,
                                    int64_t                      token_count,
                                    int64_t                      input_size,
                                    int64_t                      output_size) {
    return format == CommonMulMatWeightFormat::Q6K && token_count > 5 && token_count <= kMulMatPrefillMaxTokens &&
           q6k_packed_rows_weight_ok(weight, input_size, output_size) &&
           !weight_has_native_layout_reader(context.graph, weight) && q6k_packed_rows_enabled(weight);
}

static bool has_normalized_rope_consumer(const Graph & graph, const Value & value) {
    if (!graph.has_index()) {
        return false;
    }
    for (const GraphNode * layout : graph.index().consumers(value.id)) {
        if (layout == nullptr || (layout->op != GGML_OP_RESHAPE && layout->op != GGML_OP_VIEW)) {
            continue;
        }
        const GraphNode * rms = common_find_single_consumer_with_op(graph, layout->output, GGML_OP_RMS_NORM);
        const GraphNode * mul =
            rms != nullptr ? common_find_single_consumer_with_op(graph, rms->output, GGML_OP_MUL) : nullptr;
        if (mul != nullptr && common_find_single_consumer_with_op(graph, mul->output, GGML_OP_ROPE) != nullptr) {
            return true;
        }
    }
    return false;
}

static bool has_reshaped_unary_mul_consumer(const Graph & graph, const Value & value) {
    const GraphNode * reshape = common_find_single_consumer_with_op(graph, value.id, GGML_OP_RESHAPE);
    const GraphNode * unary =
        reshape != nullptr ? common_find_single_consumer_with_op(graph, reshape->output, GGML_OP_UNARY) : nullptr;
    return unary != nullptr && common_find_single_consumer_with_op(graph, unary->output, GGML_OP_MUL) != nullptr;
}

static bool has_reshaped_transpose_concat_consumer(const Graph & graph, const Value & value) {
    const GraphNode * reshape = common_find_single_consumer_with_op(graph, value.id, GGML_OP_RESHAPE);
    const GraphNode * transpose =
        reshape != nullptr ? common_find_single_consumer_with_op(graph, reshape->output, GGML_OP_TRANSPOSE) : nullptr;
    return transpose != nullptr &&
           common_find_single_consumer_with_op(graph, transpose->output, GGML_OP_CONCAT) != nullptr;
}

static const Value * match_scaled_normalized_branch(const Graph & graph, ValueId branch_id, int64_t hidden_size) {
    const Value *     branch = common_graph_value(graph, branch_id);
    const GraphNode * mul    = graph.index().producer(branch_id);
    if (branch == nullptr || mul == nullptr || !common_binary_node_is_mul(*mul) || branch->type != GGML_TYPE_F32 ||
        !common_is_2d(*branch) || branch->ne[0] != hidden_size || branch->ne[1] != 1) {
        return nullptr;
    }

    const GraphNode * rms   = nullptr;
    const Value *     scale = nullptr;
    for (ValueId input_id : mul->inputs) {
        const GraphNode * producer = graph.index().producer(input_id);
        if (producer != nullptr && producer->op == GGML_OP_RMS_NORM) {
            if (rms != nullptr) {
                return nullptr;
            }
            rms = producer;
        } else {
            scale = common_graph_value(graph, input_id);
        }
    }
    if (rms == nullptr || rms->inputs.size() != 1 || scale == nullptr || scale->type != GGML_TYPE_F32 ||
        !common_is_2d(*scale) || scale->ne[0] != hidden_size || scale->ne[1] != 1) {
        return nullptr;
    }

    const Value * normalized = common_graph_value(graph, rms->output);
    const Value * source     = common_graph_value(graph, rms->inputs[0]);
    if (normalized == nullptr || source == nullptr || normalized->type != GGML_TYPE_F32 ||
        source->type != GGML_TYPE_F32 || !common_is_2d(*normalized) || !common_is_2d(*source) ||
        normalized->ne[0] != hidden_size || normalized->ne[1] != 1 || source->ne[0] != hidden_size ||
        source->ne[1] != 1) {
        return nullptr;
    }
    return source;
}

static bool matches_embedded_external_concat_projection(const Graph &     graph,
                                                        const GraphNode & projection,
                                                        int64_t           hidden_size) {
    if (projection.op != GGML_OP_MUL_MAT || projection.inputs.size() != 2) {
        return false;
    }

    const Value * weight = common_graph_value(graph, projection.inputs[0]);
    const Value * input  = common_graph_value(graph, projection.inputs[1]);
    const Value * output = common_graph_value(graph, projection.output);
    if (weight == nullptr || input == nullptr || output == nullptr || !common_is_2d(*weight) || !common_is_2d(*input) ||
        !common_is_2d(*output) || !weight->contiguous || !input->contiguous || !output->contiguous ||
        input->type != GGML_TYPE_F32 || output->type != GGML_TYPE_F32 || weight->ne[0] != 2 * hidden_size ||
        weight->ne[1] != hidden_size || input->ne[0] != 2 * hidden_size || input->ne[1] != 1 ||
        output->ne[0] != hidden_size || output->ne[1] != 1) {
        return false;
    }

    const GraphNode * concat = graph.index().producer(input->id);
    if (concat == nullptr || concat->op != GGML_OP_CONCAT || concat->inputs.size() != 2) {
        return false;
    }
    const Value * first_source  = match_scaled_normalized_branch(graph, concat->inputs[0], hidden_size);
    const Value * second_source = match_scaled_normalized_branch(graph, concat->inputs[1], hidden_size);
    if (first_source == nullptr || second_source == nullptr) {
        return false;
    }

    const GraphNode * first_producer  = graph.index().producer(first_source->id);
    const GraphNode * second_producer = graph.index().producer(second_source->id);
    const bool        first_is_embedding =
        first_producer != nullptr && first_producer->op == GGML_OP_GET_ROWS && first_producer->inputs.size() == 2;
    const bool second_is_embedding =
        second_producer != nullptr && second_producer->op == GGML_OP_GET_ROWS && second_producer->inputs.size() == 2;
    const bool first_is_external  = first_producer == nullptr;
    const bool second_is_external = second_producer == nullptr;
    // DECODE-BW: the MTP draft graph (common/speculative.cpp draft-mtp) gets the token embedding as an input
    // (mtp_tok_embd), not a GET_ROWS in the graph, so both branches are external there.
    return (first_is_embedding && second_is_external) || (second_is_embedding && first_is_external) ||
           (first_is_external && second_is_external);
}

static bool has_embedded_external_concat_projection_ancestor(const Graph & graph,
                                                             ValueId       endpoint_input,
                                                             int64_t       hidden_size) {
    if (!graph.has_index() || endpoint_input.value < 0 || hidden_size <= 0) {
        return false;
    }

    std::vector<bool>    visited(graph.values().size(), false);
    std::vector<ValueId> pending = { endpoint_input };
    while (!pending.empty()) {
        const ValueId current = pending.back();
        pending.pop_back();
        if (current.value < 0 || static_cast<size_t>(current.value) >= visited.size() || visited[current.value]) {
            continue;
        }
        visited[current.value]     = true;
        const GraphNode * producer = graph.index().producer(current);
        if (producer == nullptr) {
            continue;
        }
        if (matches_embedded_external_concat_projection(graph, *producer, hidden_size)) {
            return true;
        }
        pending.insert(pending.end(), producer->inputs.begin(), producer->inputs.end());
    }
    return false;
}

static bool match_symmetric_i4_low_row_dispatch(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    // Disabled: this symmetric matmul route causes a substantial numeric performance regression.
    (void) context;
    (void) dispatch_match;
    return false;

    CommonMulMatMatch match =
        common_match_mul_mat_any_format(context.graph, context.root_node, kMulMatSymmetricI4LowRowWmmaKernel, false);
    if (!match.matched()) {
        match =
            common_match_mul_mat_any_format(context.graph, context.root_node, kMulMatSymmetricI4LowRowWmmaKernel, true);
    }
    if (!match.matched() || (match.weight->type != GGML_TYPE_Q5_K && match.weight->type != GGML_TYPE_IQ4_XS) ||
        match.weight->alias_source.value >= 0 || match.token_count < 1 || match.token_count > 16 ||
        match.input_size % 64 != 0 || match.output_size % 64 != 0) {
        return false;
    }
    const CommonSymmetricI4ActivationLayout activation_layout =
        common_symmetric_i4_activation_layout(match.input_size, match.token_count);
    const CommandPlanAlternateValue * alternate = find_alternate_value(context.graph, context.plan, match.input->id,
                                                                       GGML_TYPE_COUNT, activation_layout.total_bytes);
    if (alternate != nullptr && alternate->name != kCommonSymmetricI4K32ActivationAlternateName) {
        alternate = nullptr;
    }

    const ValueId activation = alternate != nullptr ? alternate->alternate_value : context.next_plan_value;
    const int32_t next_value = context.next_plan_value.value + (alternate == nullptr ? 1 : 0);

    if (alternate == nullptr) {
        dispatch_match.transients.push_back(
            { activation, kCommonSymmetricI4K32ActivationAlternateName, activation_layout.total_bytes, 256 });

        Dispatch quantize;
        quantize.kernel = make_kernel_specialization(kQuantizeF32SymmetricI4K32Kernel);
        quantize.kernel.compile_parameters.emplace("ggml.quantize_symmetric_i4_k32.input_size",
                                                   common_to_config_value(match.input_size));
        quantize.kernel.compile_parameters.emplace("ggml.quantize_symmetric_i4_k32.token_count",
                                                   common_to_config_value(match.token_count));
        quantize.bindings.push_back({ match.input->id, 0, match.input->byte_count });
        quantize.bindings.push_back({ activation, 0, activation_layout.payload_bytes });
        quantize.bindings.push_back({ activation, activation_layout.scales_offset, activation_layout.metadata_bytes });
        quantize.bindings.push_back({ activation, activation_layout.sums_offset, activation_layout.metadata_bytes });
        dispatch_match.dispatches.push_back(std::move(quantize));

        Status metadata_status;
        if (!dispatch_match.metadata.append_alternate_value(
                { match.input->id, activation, GGML_TYPE_COUNT, activation_layout.total_bytes,
                  kCommonSymmetricI4K32ActivationAlternateName },
                metadata_status)) {
            dispatch_match.status.append(metadata_status);
            return false;
        }
    }

    const size_t materialized_weight_bytes =
        common_symmetric_i4_shared4_weight_byte_count(match.input_size, match.output_size);
    const bool split_k = match.input_size % 128 == 0 && materialized_weight_bytes >= size_t{ 16 } * 1024 * 1024 &&
                         match.output_size <= 2 * match.input_size;

    const ValueId  partial             = split_k ? ValueId(next_value) : ValueId{};
    const ValueId  completion_counters = split_k ? ValueId(next_value + 1) : ValueId{};
    const uint32_t completion_counter_count =
        static_cast<uint32_t>(common_ceil_div(match.output_size, 16) * common_ceil_div(match.token_count, 16));
    if (split_k) {
        dispatch_match.transients.push_back(
            { partial, "common.mul_mat.symmetric_i4_lowrow.split_k_partial", match.output->byte_count, 256 });
        dispatch_match.completion_counter_requests.push_back({
            completion_counters,
            "common.mul_mat.symmetric_i4_lowrow.split_k_completion_counters",
            completion_counter_count,
        });
    }

    const bool use_split_direct_dot = split_k && match.token_count <= 5 && match.input_size % 256 == 0;

    Dispatch contraction;
    contraction.kernel = make_kernel_specialization(
        use_split_direct_dot ? kMulMatSymmetricI4LowRowSplitK2DirectDotKernels[match.token_count - 1] :
        split_k              ? kMulMatSymmetricI4LowRowSplitK2WmmaKernel :
                               kMulMatSymmetricI4LowRowWmmaKernel);
    contraction.kernel.compile_parameters.emplace("ggml.mul_mat.symmetric_i4.lowrow.input_size",
                                                  common_to_config_value(match.input_size));
    contraction.kernel.compile_parameters.emplace("ggml.mul_mat.symmetric_i4.lowrow.output_size",
                                                  common_to_config_value(match.output_size));
    contraction.kernel.compile_parameters.emplace("ggml.mul_mat.symmetric_i4.lowrow.token_count",
                                                  common_to_config_value(match.token_count));
    contraction.kernel.compile_parameters.emplace(
        "ggml.mul_mat.symmetric_i4.lowrow.row_group_size",
        common_to_config_value(
            static_cast<int64_t>(common_symmetric_shared4_row_group_size(match.input_size, match.output_size, 4))));
    contraction.bindings.push_back(
        match.weight->type == GGML_TYPE_Q5_K && match.token_count == 1 ?
            common_symmetric_i4_shared4_multistart_weight_binding(*match.weight, match.input_size, match.output_size) :
            common_symmetric_i4_shared4_weight_binding(*match.weight, match.input_size, match.output_size));
    contraction.bindings.push_back({ match.input->id, 0, match.input->byte_count });
    contraction.bindings.push_back({ match.output->id, 0, match.output->byte_count });
    contraction.bindings.push_back({ activation, 0, activation_layout.payload_bytes });
    contraction.bindings.push_back({ activation, activation_layout.scales_offset, activation_layout.metadata_bytes });
    contraction.bindings.push_back({ activation, activation_layout.sums_offset, activation_layout.metadata_bytes });
    if (split_k) {
        contraction.bindings.push_back({ partial, 0, match.output->byte_count });
        contraction.bindings.push_back({ completion_counters, 0, completion_counter_count * sizeof(int32_t) });
    }

    dispatch_match.covered_nodes.push_back(context.root_index);
    dispatch_match.dispatches.push_back(std::move(contraction));
    return dispatch_match.status.success();
}

// DECODE-BW: the q6_k shortlist writes -inf outside its refined candidates. A reader of those logits is safe if it only
// looks at the best few: a TOP_K whose k fits in the candidates, or a GET_ROWS of the values at such a TOP_K's ids.
// No consumer at all (a graph output) is the original case. The draft backend sampler (llama_sampler_init_top_k(10),
// common/speculative.cpp) builds result_output -> PAD -> (reshape) -> TOP_K, plus GET_ROWS(logits, top_k).
static bool logits_read_only_by_candidate_readers(const Graph & graph, ValueId value, int64_t candidate_count, int depth) {
    if (depth > 6) {
        return false;
    }
    const std::vector<const GraphNode *> aliases = layout_alias_consumers(graph, value);
    for (const GraphNode * consumer : graph.index().consumers(value)) {
        if (consumer == nullptr) {
            return false;
        }
        const bool is_alias = std::find(aliases.begin(), aliases.end(), consumer) != aliases.end();
        if (is_alias || consumer->op == GGML_OP_PAD) {
            if (!logits_read_only_by_candidate_readers(graph, consumer->output, candidate_count, depth + 1)) {
                return false;
            }
            continue;
        }
        if (consumer->op == GGML_OP_TOP_K) {
            const Value * out = common_graph_value(graph, consumer->output);
            if (out == nullptr || out->ne[0] > candidate_count) {
                return false;
            }
            continue;
        }
        if (consumer->op == GGML_OP_GET_ROWS && consumer->inputs.size() == 2 && consumer->inputs[0] == value) {
            const GraphNode * ids       = graph.index().producer(consumer->inputs[1]);
            const Value *     ids_value = ids != nullptr ? common_graph_value(graph, ids->output) : nullptr;
            if (ids == nullptr || ids->op != GGML_OP_TOP_K || ids_value == nullptr ||
                ids_value->ne[0] > candidate_count) {
                return false;
            }
            continue;
        }
        return false;
    }
    return true;
}

static bool match_q6_k_token1_shortlist_dispatch(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    constexpr int64_t max_selected_groups   = 96;
    constexpr int64_t candidate_count       = 128;
    constexpr int64_t refine_tile_size      = 64;
    constexpr size_t  partition_entry_count = 1024;

    const CommonMulMatMatch match =
        common_match_mul_mat_any_format(context.graph, context.root_node, kMulMatQ6KSymmetricI2ScanToken1Kernel, true);
    if (!match.matched() || !context.graph.has_index() || match.weight->type != GGML_TYPE_Q6_K ||
        match.token_count != 1 || match.weight->alias_source.value >= 0 || match.input_size % 256 != 0 ||
        match.input_size > 8192 || match.output_size < 65536 || match.output_size % 64 != 0 ||
        match.output_size < 16 * match.input_size ||
        !has_embedded_external_concat_projection_ancestor(context.graph, match.input->id, match.input_size) ||
        !logits_read_only_by_candidate_readers(context.graph, match.output->id, candidate_count, 0)) {
        return false;
    }

    // engine #1962: the selection kernel writes one id per 32-wide activation group that exists, and the scan reads
    // `selected_group_count` ids. Asking for 96 at an input below 3072 (Qwen3.8-Flash-Next is 2560: 80 groups) left the
    // tail of the id buffer unwritten, and the scan used whatever was there as group indices: a read outside the weight
    // (a device memory fault at 256) or stray terms in the coarse scores. Never ask for more groups than there are.
    const int64_t selected_group_count = std::min<int64_t>(max_selected_groups, match.input_size / 32);

    const CommonSymmetricI4ActivationLayout activation_layout =
        common_symmetric_i4_activation_layout(match.input_size, match.token_count);
    const CommandPlanAlternateValue * alternate = find_alternate_value(context.graph, context.plan, match.input->id,
                                                                       GGML_TYPE_COUNT, activation_layout.total_bytes);
    if (alternate != nullptr && alternate->name != kCommonSymmetricI4K32ActivationAlternateName) {
        alternate = nullptr;
    }

    const ValueId activation     = alternate != nullptr ? alternate->alternate_value : context.next_plan_value;
    const int32_t transient_base = context.next_plan_value.value + (alternate == nullptr ? 1 : 0);
    const ValueId selected_groups(transient_base);
    const ValueId partial_values(transient_base + 1);
    const ValueId partial_ids(transient_base + 2);
    const ValueId candidates(transient_base + 3);
    const ValueId candidate_values(transient_base + 4);

    if (alternate == nullptr) {
        dispatch_match.transients.push_back(
            { activation, kCommonSymmetricI4K32ActivationAlternateName, activation_layout.total_bytes, 256 });

        Dispatch quantize;
        quantize.kernel = make_kernel_specialization(kQuantizeF32SymmetricI4K32Kernel);
        quantize.kernel.compile_parameters.emplace("ggml.quantize_symmetric_i4_k32.input_size",
                                                   common_to_config_value(match.input_size));
        quantize.kernel.compile_parameters.emplace("ggml.quantize_symmetric_i4_k32.token_count",
                                                   common_to_config_value(match.token_count));
        quantize.bindings.push_back({ match.input->id, 0, match.input->byte_count });
        quantize.bindings.push_back({ activation, 0, activation_layout.payload_bytes });
        quantize.bindings.push_back({ activation, activation_layout.scales_offset, activation_layout.metadata_bytes });
        quantize.bindings.push_back({ activation, activation_layout.sums_offset, activation_layout.metadata_bytes });
        dispatch_match.dispatches.push_back(std::move(quantize));

        Status metadata_status;
        if (!dispatch_match.metadata.append_alternate_value(
                { match.input->id, activation, GGML_TYPE_COUNT, activation_layout.total_bytes,
                  kCommonSymmetricI4K32ActivationAlternateName },
                metadata_status)) {
            dispatch_match.status.append(metadata_status);
            return false;
        }
    }

    dispatch_match.transients.push_back({ selected_groups, "common.mul_mat.q6_k_shortlist.selected_groups",
                                          static_cast<size_t>(selected_group_count) * sizeof(int32_t), 256 });
    dispatch_match.transients.push_back(
        { partial_values, "common.mul_mat.q6_k_shortlist.partial_values", partition_entry_count * sizeof(float), 256 });
    dispatch_match.transients.push_back(
        { partial_ids, "common.mul_mat.q6_k_shortlist.partial_ids", partition_entry_count * sizeof(int32_t), 256 });
    dispatch_match.transients.push_back(
        { candidates, "common.mul_mat.q6_k_shortlist.candidates", candidate_count * sizeof(int32_t), 256 });
    dispatch_match.transients.push_back(
        { candidate_values, "common.mul_mat.q6_k_shortlist.candidate_values", candidate_count * sizeof(float), 256 });

    Dispatch select_groups;
    select_groups.kernel = make_kernel_specialization(kSelectSymmetricI4K32GroupsKernel);
    select_groups.kernel.compile_parameters.emplace("ggml.mul_mat_q6_k_shortlist.input_size",
                                                    common_to_config_value(match.input_size));
    select_groups.kernel.compile_parameters.emplace("ggml.mul_mat_q6_k_shortlist.selected_group_count",
                                                    common_to_config_value(selected_group_count));
    select_groups.bindings.push_back({ match.input->id, 0, match.input->byte_count });
    select_groups.bindings.push_back(
        { selected_groups, 0, static_cast<size_t>(selected_group_count) * sizeof(int32_t) });
    dispatch_match.dispatches.push_back(std::move(select_groups));

    const size_t symmetric_i2_bytes =
        common_symmetric_shared4_weight_byte_count(match.input_size, match.output_size, 2);
    if (symmetric_i2_bytes > std::numeric_limits<size_t>::max() - match.weight->byte_count) {
        return false;
    }
    const size_t materialized_weight_bytes = symmetric_i2_bytes + match.weight->byte_count;
    Dispatch     scan;
    scan.kernel = make_kernel_specialization(kMulMatQ6KSymmetricI2ScanToken1Kernel);
    scan.kernel.compile_parameters.emplace("ggml.mul_mat_q6_k_shortlist.input_size",
                                           common_to_config_value(match.input_size));
    scan.kernel.compile_parameters.emplace("ggml.mul_mat_q6_k_shortlist.output_size",
                                           common_to_config_value(match.output_size));
    scan.kernel.compile_parameters.emplace("ggml.mul_mat_q6_k_shortlist.selected_group_count",
                                           common_to_config_value(selected_group_count));
    scan.bindings.push_back({ match.weight->id, 0, materialized_weight_bytes,
                              kQ6KSymmetricI2PackedK256Row64ScaleRowLayout, match.weight->type, match.input_size,
                              match.output_size, match.weight->byte_count });
    scan.bindings.push_back({ match.output->id, 0, match.output->byte_count });
    scan.bindings.push_back({ activation, 0, activation_layout.payload_bytes });
    scan.bindings.push_back({ activation, activation_layout.scales_offset, activation_layout.metadata_bytes });
    scan.bindings.push_back({ selected_groups, 0, static_cast<size_t>(selected_group_count) * sizeof(int32_t) });
    dispatch_match.dispatches.push_back(std::move(scan));

    Dispatch partition_top_k;
    partition_top_k.kernel = make_kernel_specialization(kTopK8F32PartitionsRegisterKernel);
    partition_top_k.kernel.integer_parameters.emplace("element_count", match.output_size);
    partition_top_k.bindings.push_back({ match.output->id, 0, match.output->byte_count });
    partition_top_k.bindings.push_back({ partial_values, 0, partition_entry_count * sizeof(float) });
    partition_top_k.bindings.push_back({ partial_ids, 0, partition_entry_count * sizeof(int32_t) });
    dispatch_match.dispatches.push_back(std::move(partition_top_k));

    Dispatch reduce_top_k;
    reduce_top_k.kernel = make_kernel_specialization(kTopK128F32ReduceGatherRegisterKernel);
    reduce_top_k.kernel.integer_parameters.emplace("element_count", match.output_size);
    reduce_top_k.bindings.push_back({ partial_values, 0, partition_entry_count * sizeof(float) });
    reduce_top_k.bindings.push_back({ partial_ids, 0, partition_entry_count * sizeof(int32_t) });
    reduce_top_k.bindings.push_back({ candidates, 0, candidate_count * sizeof(int32_t) });
    reduce_top_k.bindings.push_back({ candidate_values, 0, candidate_count * sizeof(float) });
    dispatch_match.dispatches.push_back(std::move(reduce_top_k));

    Dispatch fill;
    fill.kernel = make_kernel_specialization(kFillNegativeF32Kernel);
    fill.kernel.integer_parameters.emplace("element_count", match.output_size);
    fill.bindings.push_back({ match.output->id, 0, match.output->byte_count });
    dispatch_match.dispatches.push_back(std::move(fill));

    for (int64_t candidate_offset = 0; candidate_offset < candidate_count; candidate_offset += refine_tile_size) {
        Dispatch refine;
        refine.kernel = make_kernel_specialization(kMulMatQ6KPackedSelectedRefineToken1Kernel);
        refine.kernel.integer_parameters.emplace("token_count", match.token_count);
        refine.kernel.integer_parameters.emplace("candidate_count", refine_tile_size);
        refine.kernel.compile_parameters.emplace("ggml.mul_mat_q6_k_packed.input_size",
                                                 common_to_config_value(match.input_size));
        refine.kernel.compile_parameters.emplace("ggml.mul_mat_q6_k_packed.output_size",
                                                 common_to_config_value(match.output_size));
        refine.kernel.compile_parameters.emplace("ggml.mul_mat_q6_k_packed.output_accumulation", "0");
        refine.kernel.compile_parameters.emplace("ggml.mul_mat_q6_k_packed.weight_offset",
                                                 common_to_config_value(static_cast<int64_t>(symmetric_i2_bytes)));
        refine.bindings.push_back({ match.input->id, 0, match.input->byte_count });
        refine.bindings.push_back({ match.weight->id, 0, materialized_weight_bytes,
                                    kQ6KSymmetricI2PackedK256Row64ScaleRowLayout, match.weight->type, match.input_size,
                                    match.output_size, match.weight->byte_count });
        refine.bindings.push_back({ candidates, static_cast<size_t>(candidate_offset) * sizeof(int32_t),
                                    static_cast<size_t>(refine_tile_size) * sizeof(int32_t) });
        refine.bindings.push_back({ candidate_values, static_cast<size_t>(candidate_offset) * sizeof(float),
                                    static_cast<size_t>(refine_tile_size) * sizeof(float) });
        refine.bindings.push_back({ match.output->id, 0, match.output->byte_count });
        dispatch_match.dispatches.push_back(std::move(refine));
    }

    dispatch_match.covered_nodes.push_back(context.root_index);
    return dispatch_match.status.success();
}

static bool build_q6_k_aligned_skinny_dispatch(const CommonMulMatMatch & match,
                                               size_t                    root_index,
                                               KernelCatalogRef          kernel,
                                               DispatchMatch &           dispatch_match) {
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kernel);
    dispatch.kernel.integer_parameters.emplace("token_count", match.token_count);
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_q6_k_packed.input_size",
                                               common_to_config_value(match.input_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_q6_k_packed.output_size",
                                               common_to_config_value(match.output_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_q6_k_packed.output_accumulation", "0");
    dispatch.bindings.push_back({ match.input->id, 0, match.input->byte_count });
    dispatch.bindings.push_back({ match.weight->id, 0, match.weight->byte_count, kQ6KPackedK256Row64ScaleRowLayout,
                                  match.weight->type, match.input_size, match.output_size, match.weight->byte_count });
    dispatch.bindings.push_back({ match.output->id, 0, match.output->byte_count });

    dispatch_match.covered_nodes.push_back(root_index);
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

static bool match_q6_k_aligned_skinny_dispatch(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    CommonMulMatMatch match =
        common_match_mul_mat_any_format(context.graph, context.root_node, kMulMatQ6KPackedToken1F16WmmaKernel, false);
    if (!match.matched()) {
        match = common_match_mul_mat_any_format(context.graph, context.root_node, kMulMatQ6KPackedToken1F16WmmaKernel,
                                                true);
    }
    if (!match.matched() || !context.graph.has_index() || match.weight->type != GGML_TYPE_Q6_K ||
        match.weight->alias_source.value >= 0 || match.token_count > 16 || match.input_size % 256 != 0 ||
        match.output_size % 64 != 0 || match.output_size > kMulMatQ6KPackedMaxOutputSize ||
        (match.token_count > 1 && match.output_size < 8 * match.input_size) ||
        !context.graph.index().consumers(match.output->id).empty()) {
        return false;
    }

    return build_q6_k_aligned_skinny_dispatch(match, context.root_index, kMulMatQ6KPackedToken1F16WmmaKernel,
                                              dispatch_match);
}

static bool match_q6_k_i8_prepacked_dispatch(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    const CommonMulMatMatch match =
        common_match_mul_mat_any_format(context.graph, context.root_node, kMulMatQ6KI8PrepackedF16WmmaKernel, false);
    if (!match.matched() || match.weight->type != GGML_TYPE_Q6_K || match.weight->alias_source.value >= 0 ||
        match.token_count <= 5 || match.token_count > 16 || match.input_size % 256 != 0 || match.output_size % 64 != 0 ||
        (match.output_size > match.input_size / 2 && match.token_count > 5)) {
        return false;
    }
    // engine #2137: this kernel reads the weight in a layout of its own (i8, k32), a third device copy of a weight that
    // decode and the other prefill batches read as packed rows. Where the packed rows are the weight's layout (a weight
    // in the file mapping by default, see dispatch-q4k-packed-tail.h), leave the 6-to-16-token batch to the tiled
    // kernel, which reads them too.
    if (!weight_has_native_layout_reader(context.graph, *match.weight) &&
        q6k_i8_layout_is_extra_copy(*match.weight, match.input_size, match.output_size)) {
        return false;
    }

    const size_t block_count               = static_cast<size_t>(match.input_size / ggml_blck_size(GGML_TYPE_Q6_K));
    size_t       materialized_weight_bytes = static_cast<size_t>(match.output_size) * block_count;
    if (materialized_weight_bytes > std::numeric_limits<size_t>::max() / size_t{ 274 }) {
        return false;
    }
    materialized_weight_bytes *= size_t{ 274 };

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kMulMatQ6KI8PrepackedF16WmmaKernel);
    dispatch.kernel.integer_parameters.emplace("token_count", match.token_count);
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_q6_k_packed.input_size",
                                               common_to_config_value(match.input_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_q6_k_packed.output_size",
                                               common_to_config_value(match.output_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_q6_k_packed.output_accumulation", "0");
    dispatch.bindings.push_back({ match.input->id, 0, match.input->byte_count });
    dispatch.bindings.push_back({ match.weight->id, 0, materialized_weight_bytes, kQ6KI8K32Row64Layout,
                                  match.weight->type, match.input_size, match.output_size, match.weight->byte_count });
    dispatch.bindings.push_back({ match.output->id, 0, match.output->byte_count });

    dispatch_match.covered_nodes.push_back(context.root_index);
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

static bool build_q6_k_prefill_wave32_dispatch(const CommonMulMatMatch & match,
                                               ValueId                   input,
                                               size_t                    input_bytes,
                                               int                       input_scale_log2,
                                               KernelCatalogRef          kernel,
                                               size_t                    root_index,
                                               DispatchMatch &           dispatch_match,
                                               bool                      packed_rows = false) {
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kernel);
    if (packed_rows) {
        // engine #2137: the kernel reads the packed row layout decode reads (dispatch-q4k-packed-tail.h)
        dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_q6_k_packed.weight_layout", "2");
    }
    dispatch.kernel.integer_parameters.emplace("token_count", match.token_count);
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_q6_k_packed.input_size",
                                               common_to_config_value(match.input_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_q6_k_packed.output_size",
                                               common_to_config_value(match.output_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_q6_k_packed.output_accumulation", "0");
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_q6_k_packed.token_capacity",
                                               common_to_config_value(match.token_count));
    common_set_f16_prefill_activation_scale(dispatch, input_scale_log2);
    dispatch.bindings.push_back({ input, 0, input_bytes });
    if (packed_rows) {
        dispatch.bindings.push_back({ match.weight->id, 0, match.weight->byte_count, kQ6KPackedK256Row64ScaleRowLayout,
                                      match.weight->type, match.input_size, match.output_size,
                                      match.weight->byte_count });
    } else {
        dispatch.bindings.push_back({ match.weight->id, 0, match.weight->byte_count });
    }
    dispatch.bindings.push_back({ match.output->id, 0, match.output->byte_count });

    dispatch_match.covered_nodes.push_back(root_index);
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

static bool match_q6_k_prefill_wave32_dispatch(const DispatchMatchContext & context,
                                               DispatchMatch &              dispatch_match) {
    const CommonMulMatMatch match = common_match_mul_mat_any_format(
        context.graph, context.root_node, kMulMatQ6KF32WmmaPrefillWave32Kernel, false);
    if (!match.matched() || match.weight->type != GGML_TYPE_Q6_K || match.weight->alias_source.value >= 0 ||
        match.token_count < 128 || match.token_count > 2048 || match.token_count % 128 != 0 ||
        match.input_size % 256 != 0 || match.output_size % 64 != 0) {
        return false;
    }

    const bool packed_input = common_mul_mat_uses_k16_major_f16(
        match.weight_format, match.input_size, match.output_size, match.token_count);
    DispatchBinding activation;
    int             activation_scale_log2 = 0;
    const bool prepared = packed_input ?
        common_prepare_k16_major_f16_input(context, *match.input, match.input_size, match.token_count,
                                           dispatch_match, activation, activation_scale_log2) :
        common_prepare_f16_input(context, *match.input, match.input_size, match.token_count,
                                  dispatch_match, activation, activation_scale_log2);
    if (!prepared) {
        return false;
    }
    // engine #2137: with GGML_HRX_Q6K_PACKED_ROWS=1 the f16 kernel reads the packed rows decode reads. It takes
    // precedence over the older GGML_HRX_Q6K_PACKED_PREFILL, whose kernel is bound to the stored layout.
    // The from_packed kernel reads the stored rows on its wide tile (tokens a multiple of 256, outputs of 128) and
    // 17,536-byte int8 tiles on every other tile, while this dispatch binds the stored layout. Off the wide tile it
    // read past the weight: test-backend-ops MUL_MAT(q6_K, m=2048, n=128, k=4096, weight=resident) with
    // GGML_HRX_Q6K_PACKED_PREFILL=1 ended in "HRX buffer download failed" and a bus error. So the switch selects that
    // kernel only where it reads what is bound.
    const bool from_packed = q6k_packed_prefill_enabled() && match.token_count % 256 == 0 &&
                             match.output_size % 128 == 0;
    const bool packed_rows = q6k_packed_rows_weight_ok(*match.weight, match.input_size, match.output_size) &&
                             !weight_has_native_layout_reader(context.graph, *match.weight) &&
                             q6k_packed_rows_enabled(*match.weight);
    return build_q6_k_prefill_wave32_dispatch(match, activation.value, activation.length, activation_scale_log2,
                                              packed_rows ? kMulMatQ6KF16WmmaPrefillWave32Kernel :
                                              from_packed ? kMulMatQ6KF16WmmaPrefillFromPackedKernel
                                                          : kMulMatQ6KF16WmmaPrefillWave32Kernel,
                                              context.root_index,
                                              dispatch_match, packed_rows);
}

static bool match_iq1_s_prefill_wave32_dispatch(const DispatchMatchContext & context,
                                                DispatchMatch &              dispatch_match) {
    const CommonMulMatMatch match = common_match_mul_mat_any_format(
        context.graph, context.root_node, kMulMatIQ1SF16WmmaPrefillWave32Kernel, false);
    // The 256-token floor is the kernel's own assume (ops/mul_mat_f32_f32_wmma.loom); a 128-token batch would break it.
    if (!match.matched() || match.weight->type != GGML_TYPE_IQ1_S || match.weight->alias_source.value >= 0 ||
        match.token_count < 256 || match.token_count > 2048 || match.token_count % 256 != 0 ||
        match.input_size % 256 != 0 || match.output_size % 64 != 0) {
        return false;
    }

    // IQ1_S has no packed row layout, so the weight is bound as stored and the k16-major activation copy (a Q4_K/Q6_K
    // layout) does not apply; common_mul_mat_uses_k16_major_f16 already answers false for it.
    DispatchBinding activation;
    int             activation_scale_log2 = 0;
    if (!common_prepare_f16_input(context, *match.input, match.input_size, match.token_count, dispatch_match,
                                  activation, activation_scale_log2)) {
        return false;
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kMulMatIQ1SF16WmmaPrefillWave32Kernel);
    dispatch.kernel.integer_parameters.emplace("token_count", match.token_count);
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat.input_size", common_to_config_value(match.input_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat.output_size", common_to_config_value(match.output_size));
    dispatch.kernel.compile_parameters.emplace("ggml.workload.token_capacity",
                                               common_to_config_value(match.token_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat.f16_input_layout", "0");
    common_set_f16_prefill_activation_scale(dispatch, activation_scale_log2);
    dispatch.bindings.push_back({ activation.value, 0, activation.length });
    dispatch.bindings.push_back({ match.weight->id, 0, match.weight->byte_count });
    dispatch.bindings.push_back({ match.output->id, 0, match.output->byte_count });

    dispatch_match.covered_nodes.push_back(context.root_index);
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}
static bool match_iq2_xxs_prefill_wave32_dispatch(const DispatchMatchContext & context,
                                                DispatchMatch &              dispatch_match) {
    const CommonMulMatMatch match = common_match_mul_mat_any_format(
        context.graph, context.root_node, kMulMatIQ2XXSF16WmmaPrefillWave32Kernel, false);
    // The 256-token floor is the kernel's own assume (ops/mul_mat_f32_f32_wmma.loom); a 128-token batch would break it.
    if (!match.matched() || match.weight->type != GGML_TYPE_IQ2_XXS || match.weight->alias_source.value >= 0 ||
        match.token_count < 256 || match.token_count > 2048 || match.token_count % 256 != 0 ||
        match.input_size % 256 != 0 || match.output_size % 64 != 0) {
        return false;
    }

    // IQ2_XXS has no packed row layout, so the weight is bound as stored and the k16-major activation copy (a Q4_K/Q6_K
    // layout) does not apply; common_mul_mat_uses_k16_major_f16 already answers false for it.
    DispatchBinding activation;
    int             activation_scale_log2 = 0;
    if (!common_prepare_f16_input(context, *match.input, match.input_size, match.token_count, dispatch_match,
                                  activation, activation_scale_log2)) {
        return false;
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kMulMatIQ2XXSF16WmmaPrefillWave32Kernel);
    dispatch.kernel.integer_parameters.emplace("token_count", match.token_count);
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat.input_size", common_to_config_value(match.input_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat.output_size", common_to_config_value(match.output_size));
    dispatch.kernel.compile_parameters.emplace("ggml.workload.token_capacity",
                                               common_to_config_value(match.token_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat.f16_input_layout", "0");
    common_set_f16_prefill_activation_scale(dispatch, activation_scale_log2);
    dispatch.bindings.push_back({ activation.value, 0, activation.length });
    dispatch.bindings.push_back({ match.weight->id, 0, match.weight->byte_count });
    dispatch.bindings.push_back({ match.output->id, 0, match.output->byte_count });

    dispatch_match.covered_nodes.push_back(context.root_index);
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

static bool match_iq2_xs_prefill_wave32_dispatch(const DispatchMatchContext & context,
                                                DispatchMatch &              dispatch_match) {
    const CommonMulMatMatch match = common_match_mul_mat_any_format(
        context.graph, context.root_node, kMulMatIQ2XSF16WmmaPrefillWave32Kernel, false);
    // The 256-token floor is the kernel's own assume (ops/mul_mat_f32_f32_wmma.loom); a 128-token batch would break it.
    if (!match.matched() || match.weight->type != GGML_TYPE_IQ2_XS || match.weight->alias_source.value >= 0 ||
        match.token_count < 256 || match.token_count > 2048 || match.token_count % 256 != 0 ||
        match.input_size % 256 != 0 || match.output_size % 64 != 0) {
        return false;
    }

    // IQ2_XS has no packed row layout, so the weight is bound as stored and the k16-major activation copy (a Q4_K/Q6_K
    // layout) does not apply; common_mul_mat_uses_k16_major_f16 already answers false for it.
    DispatchBinding activation;
    int             activation_scale_log2 = 0;
    if (!common_prepare_f16_input(context, *match.input, match.input_size, match.token_count, dispatch_match,
                                  activation, activation_scale_log2)) {
        return false;
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kMulMatIQ2XSF16WmmaPrefillWave32Kernel);
    dispatch.kernel.integer_parameters.emplace("token_count", match.token_count);
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat.input_size", common_to_config_value(match.input_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat.output_size", common_to_config_value(match.output_size));
    dispatch.kernel.compile_parameters.emplace("ggml.workload.token_capacity",
                                               common_to_config_value(match.token_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat.f16_input_layout", "0");
    common_set_f16_prefill_activation_scale(dispatch, activation_scale_log2);
    dispatch.bindings.push_back({ activation.value, 0, activation.length });
    dispatch.bindings.push_back({ match.weight->id, 0, match.weight->byte_count });
    dispatch.bindings.push_back({ match.output->id, 0, match.output->byte_count });

    dispatch_match.covered_nodes.push_back(context.root_index);
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

static bool match_iq1_m_prefill_wave32_dispatch(const DispatchMatchContext & context,
                                                DispatchMatch &              dispatch_match) {
    const CommonMulMatMatch match = common_match_mul_mat_any_format(
        context.graph, context.root_node, kMulMatIQ1MF16WmmaPrefillWave32Kernel, false);
    // The 256-token floor is the kernel's own assume (ops/mul_mat_f32_f32_wmma.loom); a 128-token batch would break it.
    if (!match.matched() || match.weight->type != GGML_TYPE_IQ1_M || match.weight->alias_source.value >= 0 ||
        match.token_count < 256 || match.token_count > 2048 || match.token_count % 256 != 0 ||
        match.input_size % 256 != 0 || match.output_size % 64 != 0) {
        return false;
    }

    // IQ1_M has no packed row layout, so the weight is bound as stored and the k16-major activation copy (a Q4_K/Q6_K
    // layout) does not apply; common_mul_mat_uses_k16_major_f16 already answers false for it.
    DispatchBinding activation;
    int             activation_scale_log2 = 0;
    if (!common_prepare_f16_input(context, *match.input, match.input_size, match.token_count, dispatch_match,
                                  activation, activation_scale_log2)) {
        return false;
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kMulMatIQ1MF16WmmaPrefillWave32Kernel);
    dispatch.kernel.integer_parameters.emplace("token_count", match.token_count);
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat.input_size", common_to_config_value(match.input_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat.output_size", common_to_config_value(match.output_size));
    dispatch.kernel.compile_parameters.emplace("ggml.workload.token_capacity",
                                               common_to_config_value(match.token_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat.f16_input_layout", "0");
    common_set_f16_prefill_activation_scale(dispatch, activation_scale_log2);
    dispatch.bindings.push_back({ activation.value, 0, activation.length });
    dispatch.bindings.push_back({ match.weight->id, 0, match.weight->byte_count });
    dispatch.bindings.push_back({ match.output->id, 0, match.output->byte_count });

    dispatch_match.covered_nodes.push_back(context.root_index);
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

static bool match_symmetric_i4_prefill_dispatch(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    // Disabled: this symmetric matmul route causes a substantial numeric performance regression.
    (void) context;
    (void) dispatch_match;
    return false;

    const CommonMulMatMatch match =
        common_match_mul_mat_any_format(context.graph, context.root_node, kMulMatSymmetricI4WmmaKernel, false);
    if (!match.matched() || !context.graph.has_index() || match.weight->type != GGML_TYPE_Q5_K ||
        match.weight->alias_source.value >= 0 || match.token_count < 128 || match.token_count % 128 != 0 ||
        match.input_size % 64 != 0 || match.output_size < match.input_size || match.output_size % 128 != 0) {
        return false;
    }

    const GraphNode * input_producer = context.graph.index().producer(match.input->id);
    if (input_producer != nullptr && input_producer->op == GGML_OP_GLU) {
        return false;
    }
    if (!has_normalized_rope_consumer(context.graph, *match.output) &&
        !has_reshaped_unary_mul_consumer(context.graph, *match.output) &&
        !has_reshaped_transpose_concat_consumer(context.graph, *match.output)) {
        return false;
    }

    const CommonSymmetricI4ActivationLayout activation_layout =
        common_symmetric_i4_activation_layout(match.input_size, match.token_count);
    const ValueId activation = context.next_plan_value;
    dispatch_match.transients.push_back(
        { activation, "common.mul_mat.symmetric_i4_k64.activation", activation_layout.total_bytes, 256 });

    Dispatch quantize;
    quantize.kernel = make_kernel_specialization(kQuantizeF32SymmetricI4K64PlaneKernel);
    quantize.kernel.compile_parameters.emplace("ggml.quantize_symmetric_i4_k64.input_size",
                                               common_to_config_value(match.input_size));
    quantize.kernel.compile_parameters.emplace("ggml.quantize_symmetric_i4_k64.token_count",
                                               common_to_config_value(match.token_count));
    quantize.bindings.push_back({ match.input->id, 0, match.input->byte_count });
    quantize.bindings.push_back({ activation, 0, activation_layout.payload_bytes });
    quantize.bindings.push_back({ activation, activation_layout.scales_offset, activation_layout.metadata_bytes });
    quantize.bindings.push_back({ activation, activation_layout.sums_offset, activation_layout.metadata_bytes });

    const size_t materialized_weight_bytes =
        static_cast<size_t>(match.output_size) * static_cast<size_t>(match.input_size / 256) * size_t{ 144 };
    Dispatch contraction;
    contraction.kernel = make_kernel_specialization(kMulMatSymmetricI4WmmaKernel);
    contraction.kernel.compile_parameters.emplace("ggml.mul_mat.symmetric_i4.input_size",
                                                  common_to_config_value(match.input_size));
    contraction.kernel.compile_parameters.emplace("ggml.mul_mat.symmetric_i4.output_size",
                                                  common_to_config_value(match.output_size));
    contraction.kernel.compile_parameters.emplace("ggml.mul_mat.symmetric_i4.token_count",
                                                  common_to_config_value(match.token_count));
    contraction.bindings.push_back({ match.weight->id, 0, materialized_weight_bytes, kSymmetricI4K64Row64Layout,
                                     match.weight->type, match.input_size, match.output_size,
                                     match.weight->byte_count });
    contraction.bindings.push_back({ match.input->id, 0, match.input->byte_count });
    contraction.bindings.push_back({ match.output->id, 0, match.output->byte_count });
    contraction.bindings.push_back({ activation, 0, activation_layout.payload_bytes });
    contraction.bindings.push_back({ activation, activation_layout.scales_offset, activation_layout.metadata_bytes });
    contraction.bindings.push_back({ activation, activation_layout.sums_offset, activation_layout.metadata_bytes });

    dispatch_match.covered_nodes.push_back(context.root_index);
    dispatch_match.dispatches.push_back(std::move(quantize));
    dispatch_match.dispatches.push_back(std::move(contraction));
    return true;
}

static bool match_q5_k_symmetric_i8_prefill_dispatch(const DispatchMatchContext & context,
                                                     DispatchMatch &              dispatch_match) {
    // Disabled: this symmetric matmul route causes a substantial numeric performance regression.
    (void) context;
    (void) dispatch_match;
    return false;

    const CommonMulMatMatch match =
        common_match_mul_mat_any_format(context.graph, context.root_node, kMulMatQ5KSymmetricI8WmmaKernel, false);
    if (!match.matched() || !context.graph.has_index() || match.weight->type != GGML_TYPE_Q5_K ||
        match.weight->alias_source.value >= 0 || match.token_count < 256 || match.token_count % 256 != 0 ||
        match.input_size % 256 != 0 || match.output_size % 64 != 0 || match.output_size > match.input_size) {
        return false;
    }

    const GraphNode * input_producer = context.graph.index().producer(match.input->id);
    if (input_producer != nullptr && input_producer->op == GGML_OP_GLU) {
        return false;
    }

    const size_t element_count = static_cast<size_t>(match.token_count) * static_cast<size_t>(match.input_size);
    const size_t metadata_bytes =
        static_cast<size_t>(match.token_count) * static_cast<size_t>(match.input_size / 256) * sizeof(int32_t);
    const size_t  quantized_bytes = element_count + metadata_bytes;
    const ValueId quantized       = context.next_plan_value;
    dispatch_match.transients.push_back(
        { quantized, "common.mul_mat.symmetric_i8_k256.activation", quantized_bytes, 256 });

    Dispatch quantize;
    quantize.kernel = make_kernel_specialization(kQuantizeF32SymmetricI8K256Kernel);
    quantize.kernel.integer_parameters.emplace("token_count", match.token_count);
    quantize.kernel.integer_parameters.emplace("input_size_arg", match.input_size);
    quantize.kernel.compile_parameters.emplace("ggml.quantize_symmetric_i8_k256.token_count",
                                               common_to_config_value(match.token_count));
    quantize.kernel.compile_parameters.emplace("ggml.quantize_symmetric_i8_k256.input_size",
                                               common_to_config_value(match.input_size));
    quantize.bindings.push_back({ match.input->id, 0, match.input->byte_count });
    quantize.bindings.push_back({ quantized, 0, quantized_bytes });

    const size_t materialized_weight_bytes =
        static_cast<size_t>(match.output_size) * static_cast<size_t>(match.input_size / 256) * size_t{ 258 };
    Dispatch contraction;
    contraction.kernel = make_kernel_specialization(kMulMatQ5KSymmetricI8WmmaKernel);
    contraction.kernel.integer_parameters.emplace("token_count", match.token_count);
    contraction.kernel.compile_parameters.emplace("ggml.mul_mat.symmetric_i8.input_size",
                                                  common_to_config_value(match.input_size));
    contraction.kernel.compile_parameters.emplace("ggml.mul_mat.symmetric_i8.output_size",
                                                  common_to_config_value(match.output_size));
    contraction.kernel.compile_parameters.emplace("ggml.mul_mat.symmetric_i8.token_count",
                                                  common_to_config_value(match.token_count));
    contraction.bindings.push_back({ quantized, 0, quantized_bytes });
    contraction.bindings.push_back({ match.weight->id, 0, materialized_weight_bytes, kQ5KSymmetricI8K256Row64Layout,
                                     match.weight->type, match.input_size, match.output_size,
                                     match.weight->byte_count });
    contraction.bindings.push_back({ match.output->id, 0, match.output->byte_count });

    dispatch_match.covered_nodes.push_back(context.root_index);
    dispatch_match.dispatches.push_back(std::move(quantize));
    dispatch_match.dispatches.push_back(std::move(contraction));
    return true;
}


static bool match_packed_q8_1_x4_prefill_dispatch(const DispatchMatchContext & context,
                                                  DispatchMatch &              dispatch_match) {
    const CommonMulMatMatch match = common_match_mul_mat_any_format(context.graph, context.root_node,
                                                                    kMulMatQ5KIQ4XSQ8_1X4WmmaToken256Kernel, false);
    // A chunk with a remainder runs its 256-aligned head here and the rest on the generic
    // kernel (common_append_mul_mat_token_tail), when the relaxed policy is on. Q4_K is left
    // out: its head binds the weight in the packed Row64 layout, and one weight cannot be
    // resident in two layouts ("conflicting resident layout requests").
    const int64_t tail_tokens = match.matched() ? match.token_count % 256 : 0;
    const bool    split_tail  = common_q8_prefill_relaxed() && tail_tokens >= 2 &&
                              match.matched() && match.weight->type != GGML_TYPE_Q4_K;
    if (!match.matched() || !context.graph.has_index() ||
        (match.weight->type != GGML_TYPE_Q4_K && match.weight->type != GGML_TYPE_Q5_K &&
         match.weight->type != GGML_TYPE_IQ4_XS) ||
        match.token_count < 256 || match.token_count > 2048 ||
        (match.token_count % 256 != 0 && !split_tail) ||
        match.input_size % 256 != 0 || match.output_size % 64 != 0) {
        return false;
    }
    const int64_t q8_tokens = match.token_count - (split_tail ? tail_tokens : 0);

    for (const GraphNode * consumer : context.graph.index().consumers(match.output->id)) {
        if (!common_q8_prefill_relaxed() && match.weight->type != GGML_TYPE_Q4_K && consumer != nullptr &&
            consumer->op == GGML_OP_GLU) {
            return false;
        }
    }

    // engine #2137 (dispatch-q4k-packed-tail.h): a Q4_K weight that already has a stored copy is read stored, by the
    // 8-bit-block kernel, instead of being copied into the packed rows for the f16 kernel
    const bool stored_q4 = match.weight_format == CommonMulMatWeightFormat::Q4K &&
                           q4k_aligned_prefill_reads_stored(*match.weight);
    const bool use_f16 = !split_tail && !stored_q4 && match.weight->type == GGML_TYPE_Q4_K &&
                         match.weight->alias_source.value < 0 && match.output_size >= match.input_size / 4 &&
                         dispatch_weight_layout_eligible(*match.weight);  // AMD: layout eligibility
    DispatchBinding activation;
    int             activation_scale_log2 = 0;
    const bool packed_input = use_f16 && common_mul_mat_uses_k16_major_f16(
        match.weight_format, match.input_size, match.output_size, match.token_count,
        context.plan.metadata.find_generated_resource(match.input->id, GeneratedResourceRole::F16K16Major) != nullptr);
    if (use_f16) {
        const bool prepared = packed_input ?
            common_prepare_k16_major_f16_input(context, *match.input, match.input_size, match.token_count,
                                               dispatch_match, activation, activation_scale_log2) :
            common_prepare_f16_input(context, *match.input, match.input_size, match.token_count,
                                      dispatch_match, activation, activation_scale_log2);
        if (!prepared) {
            return false;
        }
    } else if (!common_prepare_q8_1_x4_input(context, *match.input, match.input_size, q8_tokens,
                                             dispatch_match, activation,
                                             match.weight->type == GGML_TYPE_Q4_K || common_q8_prefill_relaxed() ?
                                                 CommonQ8ActivationPolicy::AllowStandaloneQuantize :
                                                 CommonQ8ActivationPolicy::ExistingAlternateOnly)) {
        return false;
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(use_f16 ? kMulMatQ4KF16WmmaPrefillWave32Kernel :
                                                            kMulMatQ5KIQ4XSQ8_1X4WmmaToken256Kernel);
    dispatch.kernel.integer_parameters.emplace("token_count", q8_tokens);
    dispatch.kernel.compile_parameters.emplace(use_f16 ? "ggml.mul_mat.input_size" :
                                                         "ggml.mul_mat_q8_1_x4.input_size",
                                               common_to_config_value(match.input_size));
    dispatch.kernel.compile_parameters.emplace(use_f16 ? "ggml.mul_mat.output_size" :
                                                         "ggml.mul_mat_q8_1_x4.output_size",
                                               common_to_config_value(match.output_size));
    dispatch.kernel.compile_parameters.emplace(use_f16 ? "ggml.workload.token_capacity" :
                                                         "ggml.mul_mat_q8_1_x4.token_capacity",
                                               common_to_config_value(q8_tokens));
    const bool pack_q4 = match.weight_format == CommonMulMatWeightFormat::Q4K &&
                         match.weight->alias_source.value < 0 && !stored_q4 && dispatch_weight_layout_eligible(*match.weight);
    if (use_f16) {
        dispatch.kernel.compile_parameters.emplace("ggml.mul_mat.f16_input_layout", packed_input ? "1" : "0");
        common_set_f16_prefill_activation_scale(dispatch, activation_scale_log2);
    } else {
        dispatch.kernel.compile_parameters.emplace(
            "ggml.mul_mat_q8_1_x4.weight_format",
            common_to_config_value(common_mul_mat_format_config_value(pack_q4 ? CommonMulMatWeightFormat::Q4KRow64 :
                                                                               match.weight_format)));
    }
    dispatch.bindings.push_back(activation);
    if (pack_q4) {
        dispatch.bindings.push_back({ match.weight->id, 0, match.weight->byte_count, kQ4KPackedK256Row64Layout,
                                      match.weight->type, match.input_size, match.output_size,
                                      match.weight->byte_count });
    } else {
        dispatch.bindings.push_back({ match.weight->id, 0, match.weight->byte_count });
    }
    dispatch.bindings.push_back(
        { match.output->id, 0,
          split_tail ? static_cast<size_t>(q8_tokens) * static_cast<size_t>(match.output_size) * sizeof(float) :
                       match.output->byte_count });

    dispatch_match.covered_nodes.push_back(context.root_index);
    dispatch_match.dispatches.push_back(std::move(dispatch));
    if (split_tail && !common_append_mul_mat_token_tail(match, q8_tokens, dispatch_match)) {
        return false;
    }
    return true;
}

static bool match_q4_k_q8_1_x4_prefill_dispatch(const DispatchMatchContext & context,
                                                 DispatchMatch &              dispatch_match) {
    if (context.root_node == nullptr || context.root_node->inputs.empty()) {
        return false;
    }
    const Value * weight = common_graph_value(context.graph, context.root_node->inputs[0]);
    return weight != nullptr && weight->type == GGML_TYPE_Q4_K &&
           match_packed_q8_1_x4_prefill_dispatch(context, dispatch_match);
}

static MulMatPostOpsMatch match_mul_mat_postops(const DispatchMatchContext & context) {
    MulMatPostOpsMatch      match;
    CommonMulMatMatch root =
        common_match_mul_mat_any_format(context.graph, context.root_node, kMulMatF32F32WmmaKernel, false);
    if (!root.matched()) {
        root = common_match_mul_mat_any_format(context.graph, context.root_node, kMulMatF32F32WmmaKernel, true);
    }
    if (!root.matched() || !context.graph.has_index()) {
        return match;
    }

    const bool lowtoken_contraction = root.token_count <= 5 && root.weight->alias_source.value < 0 &&
                                      (root.weight_format == CommonMulMatWeightFormat::Q4K ||
                                       root.weight_format == CommonMulMatWeightFormat::Q6K) &&
                                      root.input_size >= 4096 && root.output_size >= 4096 &&
                                      root.output_size <= root.input_size && root.output_size % 64 == 0;
    const bool token1_requires_q8_activation = root.token_count == 1 && !lowtoken_contraction;

    const Value * current = root.output;
    if (lowtoken_contraction) {
        const GraphNode * reshape = common_find_only_consumer_with_op(context.graph, current->id, GGML_OP_RESHAPE);
        const Value * reshaped = reshape != nullptr ? common_graph_value(context.graph, reshape->output) : nullptr;
        if (reshaped != nullptr && is_layout_alias_node(context.graph, *reshape) && reshaped->contiguous &&
            same_full_value_range(*current, *reshaped) && common_same_shape(*current, *reshaped)) {
            match.layout_node = reshape;
            current = reshaped;
        }
    }
    const int add_limit = root.token_count == 1 || match.layout_node != nullptr ? 1 : 2;
    for (int add_index = 0; add_index < add_limit; ++add_index) {
        const GraphNode * add_node = common_find_only_consumer_with_op(context.graph, current->id, GGML_OP_ADD);
        if (add_node == nullptr || !common_binary_node_is_add(*add_node)) {
            break;
        }

        const bool current_is_lhs = add_node->inputs[0] == current->id;
        const bool current_is_rhs = add_node->inputs[1] == current->id;
        if (!current_is_lhs && !current_is_rhs) {
            return {};
        }

        const ValueId other_id = current_is_lhs ? add_node->inputs[1] : add_node->inputs[0];
        const Value * other    = common_graph_value(context.graph, other_id);
        const Value * output   = common_graph_value(context.graph, add_node->output);
        if (other == nullptr || output == nullptr || output->type != GGML_TYPE_F32 || !output->contiguous ||
            !common_same_shape(*root.output, *output)) {
            return {};
        }

        if (!match.has_bias && is_bias_shape(*other, root.output_size)) {
            match.bias          = other;
            match.bias_add_node = add_node;
            match.add_nodes.push_back(add_node);
            match.has_bias = true;
            current        = output;
            continue;
        }

        if (!match.has_residual && other->type == GGML_TYPE_F32 && other->contiguous &&
            common_same_shape(*root.output, *other)) {
            match.residual_input    = other;
            match.residual_output   = output;
            match.residual_add_node = add_node;
            match.add_nodes.push_back(add_node);
            match.has_residual = true;
            current            = output;
            continue;
        }

        break;
    }

    if (!match.has_bias && !match.has_residual) {
        return {};
    }

    match.residual_output = current;

    if (match.has_bias && match.has_residual) {
        match.kernel = kMulMatBiasAddF32F32WmmaKernel;
    } else if (match.has_residual) {
        match.kernel = kMulMatAddF32F32WmmaKernel;
    } else if (match.has_bias) {
        match.kernel = kMulMatBiasF32F32WmmaKernel;
    } else {
        return {};
    }

    match.input             = root.input;
    match.weight            = root.weight;
    match.projection_output = root.output;
    match.weight_format     = root.weight_format;
    match.input_size        = root.input_size;
    match.output_size       = root.output_size;
    match.token_count       = root.token_count;
    match.requires_q8_activation = token1_requires_q8_activation;
    return match;
}

static bool try_match_fused_unary(const DispatchMatchContext & context, CommonMulMatMatch & match) {
    if (!match.matched()) {
        return false;
    }

    const std::vector<const GraphNode *> & consumers = context.graph.index().consumers(context.root_node->output);
    if (consumers.size() != 1 || consumers.front() == nullptr) {
        return false;
    }

    const GraphNode * unary       = consumers.front();
    size_t            unary_index = 0;
    if (!context.graph.index().node_index(unary, unary_index) || unary_index >= context.covered_nodes.size() ||
        context.covered_nodes[unary_index] || unary->inputs.size() != 1) {
        return false;
    }

    const UnaryParams * params = op_params_as<UnaryParams>(unary->params);
    if (params == nullptr || !unary_kind_supported(params->op)) {
        return false;
    }

    const Value * unary_input  = common_graph_value(context.graph, unary->inputs[0]);
    const Value * unary_output = common_graph_value(context.graph, unary->output);
    if (unary_input == nullptr || unary_output == nullptr || unary_input->id != match.output->id ||
        unary_output->type != GGML_TYPE_F32 || !unary_output->contiguous ||
        !common_same_shape(*match.output, *unary_output)) {
        return false;
    }

    match.output           = unary_output;
    match.output_unary_op  = params->op;
    match.unary_node_index = unary_index;
    match.has_fused_unary  = true;
    return true;
}

}  // namespace

// Q5_K/IQ4_XS prefill matmuls quantize their own q8_1 activations and may feed a
// GLU, like Q4_K. Qwen3.8-27B UD-Q4_K_XL on gfx1151: pp512 99 -> 141 tok/s, KLD vs BF16
// unchanged (0.00717 / 0.00720). GGML_HRX_Q8_PREFILL_RELAX=0 restores the previous policy.
bool common_q8_prefill_relaxed() {
    static const bool relaxed = [] {
        const char * env = std::getenv("GGML_HRX_Q8_PREFILL_RELAX");
        return env == nullptr || std::atoi(env) != 0;
    }();
    return relaxed;
}

static bool build_mul_mat_dispatch(const DispatchMatchContext & context,
                                   const CommonMulMatMatch &  match,
                                   DispatchMatch &            dispatch_match,
                                   CommonQ8ActivationPolicy   q8_policy = CommonQ8ActivationPolicy::ExistingAlternateOnly) {
    // narrow_split_k4 assumes these bounds (index.assume in ops/mul_mat_f32_f32_wmma.loom): its reduction walks 4-wide
    // vectors, so output_size % 4 == 0 is required for correctness, not only speed (engine#3585). Widen both together.
    const bool split_k = match.weight_format == CommonMulMatWeightFormat::Q4K && !match.has_fused_unary &&
                         match.input_size >= 4096 && match.input_size % 1024 == 0 &&
                         match.output_size <= 64 && match.output_size % 4 == 0 &&
                         match.token_count >= 128 && match.token_count % 32 == 0 &&
                         common_ceil_div(match.token_count, 32) < 32;
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(split_k ? kMulMatF32F32NarrowSplitK4Kernel : match.kernel);
    dispatch.kernel.integer_parameters.emplace("token_count", match.token_count);
    dispatch.kernel.compile_parameters.emplace("ggml.workload.token_capacity",
                                               common_to_config_value(match.token_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat.input_size", common_to_config_value(match.input_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat.output_size", common_to_config_value(match.output_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat.output_accumulation", "0");
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat.output_unary_op",
                                               std::to_string(unary_kind_config_value(match.output_unary_op)));
    // Packing reads the activation through its own conversion, so it must not be combined with the row-padded densify
    // below: that path binds the packed transient as the activation and packing would overwrite it with a pass over the
    // strided source. Element-wise weights never pack, so this only rules out an untested combination.
    const bool pack_rows = match.token_count <= 5 && match.output_size % 64 == 0 &&
                           match.weight->alias_source.value < 0 && !match.strided_activation &&
                           !weight_has_native_layout_reader(context.graph, *match.weight) &&
                           dispatch_weight_layout_eligible(*match.weight);  // AMD
    const bool can_pack_q4 = pack_rows && match.weight_format == CommonMulMatWeightFormat::Q4K;
    const bool can_pack_q6 = pack_rows && match.weight_format == CommonMulMatWeightFormat::Q6K;
    bool       pack_q4     = false;
    bool       pack_q6     = false;
    DispatchBinding activation = { match.input->id, 0, match.input->byte_count };
    if (match.strided_activation) {
        // The producer handed us a row-padded view (each row dense, the rows gapped). The kernels bind a packed 2-D tile,
        // so copy it once into a transient rather than leaving the node -- and every node that consumes it -- on the CPU.
        const size_t packed_bytes = static_cast<size_t>(match.input->element_count) * sizeof(float);
        const ValueId packed_activation = context.next_plan_value;
        Dispatch      densify;
        if (!append_f32_densify_dispatch(*match.input, packed_activation, packed_bytes, densify)) {
            return false;
        }
        dispatch_match.transients.push_back({ packed_activation, "common.mul_mat.activation_packed", packed_bytes, 256 });
        dispatch_match.dispatches.push_back(std::move(densify));
        activation = { packed_activation, 0, packed_bytes };
    }
    if (can_pack_q4 || can_pack_q6) {
        if (common_prepare_q8_1_x4_input(context, *match.input, match.input_size, match.token_count,
                                         dispatch_match, activation, q8_policy)) {
            pack_q4 = can_pack_q4;
            pack_q6 = can_pack_q6;
            dispatch.kernel.compile_parameters.emplace("ggml.mul_mat.activation_format",
                                                       std::to_string(GGML_TYPE_Q8_1));
        } else if (q8_policy == CommonQ8ActivationPolicy::AllowStandaloneQuantize) {
            return false;
        }
    }
    // engine #2137: not with the split-k variant, which has not been run on the packed layout
    if (!pack_q4 && !pack_q6 && !split_k &&
        q4k_packed_tail_applies(context, *match.weight, match.weight_format, match.token_count, match.input_size,
                                match.output_size)) {
        pack_q4 = true;
    }
    if (!pack_q4 && !pack_q6 && !split_k &&
        q6k_packed_tail_applies(context, *match.weight, match.weight_format, match.token_count, match.input_size,
                                match.output_size)) {
        pack_q6 = true;
    }
    const CommonMulMatWeightFormat format = pack_q4 ? CommonMulMatWeightFormat::Q4KRow64 :
                                           pack_q6 ? CommonMulMatWeightFormat::Q6KRow64 : match.weight_format;
    dispatch.kernel.compile_parameters.emplace(
        "ggml.mul_mat.weight_format",
        common_to_config_value(common_mul_mat_format_config_value(format)));
    dispatch.bindings.push_back(activation);
    if (pack_q4 || pack_q6) {
        const char * layout = pack_q4 ? kQ4KPackedK256Row64Layout : kQ6KPackedK256Row64ScaleRowLayout;
        dispatch.bindings.push_back({ match.weight->id, 0, match.weight->byte_count, layout,
                                      match.weight->type, match.input_size, match.output_size,
                                      match.weight->byte_count });
    } else {
        dispatch.bindings.push_back({ match.weight->id, 0, match.weight->byte_count });
    }
    if (split_k) {
        const ValueId partial = context.next_plan_value;
        const ValueId counters(partial.value + 1);
        const size_t partial_bytes = 4 * match.output->byte_count;
        const uint32_t counter_count = static_cast<uint32_t>(match.token_count / 32);
        dispatch_match.transients.push_back(
            { partial, "common.mul_mat.narrow.split_k_partial", partial_bytes, 256 });
        dispatch_match.completion_counter_requests.push_back(
            { counters, "common.mul_mat.narrow.split_k_counters", counter_count });
        dispatch.bindings.push_back({ partial, 0, partial_bytes });
        dispatch.bindings.push_back({ match.output->id, 0, match.output->byte_count });
        dispatch.bindings.push_back({ counters, 0, counter_count * sizeof(int32_t) });
    } else {
        dispatch.bindings.push_back({ match.output->id, 0, match.output->byte_count });
    }

    dispatch_match.covered_nodes.push_back(context.root_index);
    if (match.has_fused_unary) {
        dispatch_match.covered_nodes.push_back(match.unary_node_index);
    }
    if (match.token_count > kMulMatPrefillMaxTokens) {
        // Above the tile's token range this is only safe for the plain 2-D contraction: a chunked dispatch cannot carry the
        // activation packing or the split-k path (both rewrite the whole activation), and it must bind the input itself.
        if (pack_q4 || pack_q6 || split_k || activation.value != match.input->id || match.has_fused_unary) {
            return false;
        }
        const size_t input_row  = static_cast<size_t>(match.input->nb[1]);
        const size_t output_row = static_cast<size_t>(match.output->nb[1]);
        const size_t input_last  = static_cast<size_t>(match.input_size) * sizeof(float);
        const size_t output_last = static_cast<size_t>(match.output_size) * sizeof(float);
        return append_token_chunked_dispatches(dispatch, match.token_count, kMulMatPrefillMaxTokens,
                                              { { 0, input_row, input_last }, { 2, output_row, output_last } },
                                              "token_count",
                                              [](Dispatch & part, int64_t count) {
                                                  part.kernel.compile_parameters["ggml.workload.token_capacity"] =
                                                      common_to_config_value(count);
                                              },
                                              dispatch_match);
    }
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

static bool match_q6_k_token1_final_projection_q8_dispatch(const DispatchMatchContext & context,
                                                           DispatchMatch &              dispatch_match) {
    CommonMulMatMatch match =
        common_match_mul_mat_any_format(context.graph, context.root_node, kMulMatF32F32WmmaKernel, true);
    if (!match.matched()) {
        match = common_match_mul_mat_any_format(context.graph, context.root_node, kMulMatF32F32WmmaKernel, false);
    }
    if (!match.matched() || !context.graph.has_index() || match.weight->type != GGML_TYPE_Q6_K ||
        match.token_count < 1 || match.token_count > 5 || match.weight->alias_source.value >= 0 ||
        match.input_size % 256 != 0 || match.output_size % 64 != 0 ||
        match.output_size > kMulMatQ6KPackedMaxOutputSize ||
        !context.graph.index().consumers(match.output->id).empty()) {
        return false;
    }

    if (match.token_count == 1 && match.output_size >= 16 * match.input_size) {
        return build_q6_k_aligned_skinny_dispatch(match, context.root_index, kMulMatQ6KPackedToken1F16WmmaKernel,
                                                  dispatch_match);
    }

    return build_mul_mat_dispatch(context, match, dispatch_match,
                                  CommonQ8ActivationPolicy::AllowStandaloneQuantize);
}

static bool match_mul_mat_postops_dispatch(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    const MulMatPostOpsMatch match = match_mul_mat_postops(context);
    if (!match.matched() || match.input_size % 256 != 0) {
        return false;
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(match.kernel);
    dispatch.kernel.integer_parameters.emplace("token_count", match.token_count);
    dispatch.kernel.compile_parameters.emplace("ggml.workload.token_capacity",
                                               common_to_config_value(match.token_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_postops.input_size",
                                               common_to_config_value(match.input_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_postops.output_size",
                                               common_to_config_value(match.output_size));
    const bool pack_rows = match.token_count <= 5 && match.output_size % 64 == 0 &&
                           match.weight->alias_source.value < 0 && dispatch_weight_layout_eligible(*match.weight);  // AMD: layout eligibility
    const bool can_pack_q4 = pack_rows && match.weight_format == CommonMulMatWeightFormat::Q4K;
    const bool can_pack_q6 = pack_rows && match.weight_format == CommonMulMatWeightFormat::Q6K;
    bool       pack_q4     = false;
    bool       pack_q6     = false;
    DispatchBinding activation = { match.input->id, 0, match.input->byte_count };
    if (match.requires_q8_activation && !can_pack_q4 && !can_pack_q6) {
        return false;
    }
    if (can_pack_q4 || can_pack_q6) {
        if (common_prepare_q8_1_x4_input(context, *match.input, match.input_size, match.token_count,
                                         dispatch_match, activation,
                                         CommonQ8ActivationPolicy::ExistingAlternateOnly)) {
            pack_q4 = can_pack_q4;
            pack_q6 = can_pack_q6;
            dispatch.kernel.compile_parameters.emplace("ggml.mul_mat.activation_format",
                                                       std::to_string(GGML_TYPE_Q8_1));
        }
    }
    if (match.requires_q8_activation && !pack_q4 && !pack_q6) {
        return false;
    }
    if (!pack_q4 && !pack_q6 &&
        q4k_packed_tail_applies(context, *match.weight, match.weight_format, match.token_count, match.input_size,
                                match.output_size)) {
        pack_q4 = true;  // engine #2137
    }
    if (!pack_q4 && !pack_q6 &&
        q6k_packed_tail_applies(context, *match.weight, match.weight_format, match.token_count, match.input_size,
                                match.output_size)) {
        pack_q6 = true;  // engine #2137
    }
    const CommonMulMatWeightFormat format = pack_q4 ? CommonMulMatWeightFormat::Q4KRow64 :
                                           pack_q6 ? CommonMulMatWeightFormat::Q6KRow64 : match.weight_format;
    dispatch.kernel.compile_parameters.emplace(
        "ggml.mul_mat_postops.weight_format",
        common_to_config_value(common_mul_mat_format_config_value(format)));
    dispatch.bindings.push_back(activation);
    if (pack_q4 || pack_q6) {
        const char * layout = pack_q4 ? kQ4KPackedK256Row64Layout : kQ6KPackedK256Row64ScaleRowLayout;
        dispatch.bindings.push_back({ match.weight->id, 0, match.weight->byte_count, layout,
                                      match.weight->type, match.input_size, match.output_size,
                                      match.weight->byte_count });
    } else {
        dispatch.bindings.push_back({ match.weight->id, 0, match.weight->byte_count });
    }
    if (match.has_bias) {
        dispatch.bindings.push_back({ match.bias->id, 0, match.bias->byte_count });
    }
    if (match.has_residual) {
        dispatch.bindings.push_back({ match.residual_input->id, 0, match.residual_input->byte_count });
    }
    dispatch.bindings.push_back({ match.residual_output->id, 0, match.residual_output->byte_count });

    if (!append_covered_node_index_once(context.graph, context.covered_nodes, context.root_node,
                                        dispatch_match.covered_nodes)) {
        return false;
    }
    if (match.layout_node != nullptr &&
        !append_covered_node_index_once(context.graph, context.covered_nodes, match.layout_node,
                                        dispatch_match.covered_nodes)) {
        return false;
    }
    for (const GraphNode * add_node : match.add_nodes) {
        if (!append_covered_node_index_once(context.graph, context.covered_nodes, add_node,
                                            dispatch_match.covered_nodes)) {
            return false;
        }
    }

    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

static DecodeMulMatAddMatch match_decode_mul_mat_add(const DispatchMatchContext & context) {
    DecodeMulMatAddMatch match;
    CommonMulMatMatch    root =
        common_match_mul_mat_any_format(context.graph, context.root_node, kMulMatAddF32F32DecodeWave64Kernel, true);
    if (!root.matched() || !context.graph.has_index() || root.token_count != 1 ||
        decode_matvec_format_refused(root.weight_format)) {
        return match;
    }

    const GraphNode * add_node = common_find_only_consumer_with_op(context.graph, root.output->id, GGML_OP_ADD);
    if (add_node == nullptr || !common_binary_node_is_add(*add_node)) {
        return match;
    }

    const bool root_is_lhs = add_node->inputs[0] == root.output->id;
    const bool root_is_rhs = add_node->inputs[1] == root.output->id;
    if (!root_is_lhs && !root_is_rhs) {
        return match;
    }

    const ValueId residual_id = root_is_lhs ? add_node->inputs[1] : add_node->inputs[0];
    const Value * residual    = common_graph_value(context.graph, residual_id);
    const Value * output      = common_graph_value(context.graph, add_node->output);
    if (residual == nullptr || output == nullptr || residual->type != GGML_TYPE_F32 || output->type != GGML_TYPE_F32 ||
        !residual->contiguous || !output->contiguous || !common_same_shape(*root.output, *residual) ||
        !common_same_shape(*root.output, *output)) {
        return match;
    }

    size_t add_index = 0;
    if (!context.graph.index().node_index(add_node, add_index) || add_index >= context.covered_nodes.size() ||
        context.covered_nodes[add_index]) {
        return match;
    }

    root.output           = output;
    match.root            = root;
    match.residual_input  = residual;
    match.residual_output = output;
    match.add_node        = add_node;
    return match;
}

static bool build_decode_mul_mat_add_dispatch(const DecodeMulMatAddMatch & match,
                                              const DispatchMatchContext & context,
                                              DispatchMatch &              dispatch_match) {
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kMulMatAddF32F32DecodeWave64Kernel);
    dispatch.kernel.integer_parameters.emplace("token_count", match.root.token_count);
    dispatch.kernel.integer_parameters.emplace("input_size", match.root.input_size);
    dispatch.kernel.integer_parameters.emplace("output_size", match.root.output_size);
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_f32_f32_decode.token_capacity",
                                               common_to_config_value(match.root.token_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_f32_f32_decode.output_capacity",
                                               common_to_config_value(match.root.output_size));
    dispatch.kernel.compile_parameters.emplace(
        "ggml.mul_mat_f32_f32_decode.weight_format",
        common_to_config_value(common_mul_mat_format_config_value(match.root.weight_format)));
    dispatch.bindings.push_back({ match.root.input->id, 0, match.root.input->byte_count });
    dispatch.bindings.push_back({ match.root.weight->id, 0, match.root.weight->byte_count });
    dispatch.bindings.push_back({ match.residual_input->id, 0, match.residual_input->byte_count });
    dispatch.bindings.push_back({ match.residual_output->id, 0, match.residual_output->byte_count });

    if (!append_covered_node_index_once(context.graph, context.covered_nodes, context.root_node,
                                        dispatch_match.covered_nodes) ||
        !append_covered_node_index_once(context.graph, context.covered_nodes, match.add_node,
                                        dispatch_match.covered_nodes)) {
        return false;
    }
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

static void build_decode_mul_mat_dispatch(const CommonMulMatMatch & match,
                                          DispatchMatch &           dispatch_match,
                                          size_t                    root_index) {
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(match.kernel);
    dispatch.kernel.integer_parameters.emplace("token_count", match.token_count);
    dispatch.kernel.integer_parameters.emplace("input_size", match.input_size);
    dispatch.kernel.integer_parameters.emplace("output_size", match.output_size);
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_f32_f32_decode.token_capacity",
                                               common_to_config_value(match.token_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_f32_f32_decode.output_capacity",
                                               common_to_config_value(match.output_size));
    dispatch.kernel.compile_parameters.emplace(
        "ggml.mul_mat_f32_f32_decode.weight_format",
        common_to_config_value(common_mul_mat_format_config_value(match.weight_format)));
    dispatch.bindings.push_back({ match.input->id, 0, match.input->byte_count });
    dispatch.bindings.push_back({ match.weight->id, 0, match.weight->byte_count });
    dispatch.bindings.push_back({ match.output->id, 0, match.output->byte_count });

    dispatch_match.covered_nodes.push_back(root_index);
    dispatch_match.dispatches.push_back(std::move(dispatch));
}

static bool build_batched_mul_mat_dispatch(const DispatchMatchContext & context,
                                           const CommonMulMatMatch &    match,
                                           DispatchMatch &              dispatch_match,
                                           bool                         decode) {
    // A batched matmul is one 2-D contraction per plane, so the same kernel is bound once for each plane with the
    // activation, weight and output offset to that plane. The weight is either shared or has one matrix per plane.
    const char * token_capacity_key = decode ? "ggml.mul_mat_f32_f32_decode.token_capacity" :
                                               "ggml.workload.token_capacity";
    const char * weight_format_key  = decode ? "ggml.mul_mat_f32_f32_decode.weight_format" :
                                               "ggml.mul_mat.weight_format";
    const int64_t weight_format = common_mul_mat_format_config_value(match.weight_format);

    for (int64_t plane = 0; plane < match.plane_count; ++plane) {
        Dispatch dispatch;
        dispatch.kernel = make_kernel_specialization(match.kernel);
        dispatch.kernel.integer_parameters.emplace("token_count", match.token_count);
        dispatch.kernel.integer_parameters.emplace("input_size", match.input_size);
        dispatch.kernel.integer_parameters.emplace("output_size", match.output_size);
        dispatch.kernel.compile_parameters.emplace(token_capacity_key, common_to_config_value(match.token_count));
        dispatch.kernel.compile_parameters.emplace(weight_format_key, common_to_config_value(weight_format));
        if (decode) {
            dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_f32_f32_decode.output_capacity",
                                                       common_to_config_value(match.output_size));
        } else {
            dispatch.kernel.compile_parameters.emplace("ggml.mul_mat.input_size",
                                                       common_to_config_value(match.input_size));
            dispatch.kernel.compile_parameters.emplace("ggml.mul_mat.output_size",
                                                       common_to_config_value(match.output_size));
            dispatch.kernel.compile_parameters.emplace("ggml.mul_mat.output_accumulation", "0");
            dispatch.kernel.compile_parameters.emplace(
                "ggml.mul_mat.output_unary_op",
                std::to_string(unary_kind_config_value(match.output_unary_op)));
        }
        const size_t input_offset  = common_plane_offset(*match.input, plane);
        const size_t output_offset = common_plane_offset(*match.output, plane);
        // ggml pairs the planes when the weight carries them too (a per-plane matrix), otherwise one matrix is shared.
        const size_t weight_offset = match.batched_weight ? common_plane_offset(*match.weight, plane) : 0;
        dispatch.bindings.push_back({ match.input->id, input_offset, match.input->byte_count - input_offset });
        dispatch.bindings.push_back({ match.weight->id, weight_offset, match.weight->byte_count - weight_offset });
        dispatch.bindings.push_back({ match.output->id, output_offset, match.output->byte_count - output_offset });
        if (!decode && match.token_count > kMulMatPrefillMaxTokens) {
            // One chunked set per plane: the activation's and the output's rows in dim 1 are the token dimension, so
            // each chunk rebinds them and carries the token capacity of its own row count.
            const size_t input_row  = static_cast<size_t>(match.input->nb[1]);
            const size_t output_row = static_cast<size_t>(match.output->nb[1]);
            const size_t input_last  = static_cast<size_t>(match.input_size) * sizeof(float);
            const size_t output_last = static_cast<size_t>(match.output_size) * sizeof(float);
            if (!append_token_chunked_dispatches(dispatch, match.token_count, kMulMatPrefillMaxTokens,
                                                 { { 0, input_row, input_last }, { 2, output_row, output_last } },
                                                 "token_count",
                                                 [&](Dispatch & part, int64_t count) {
                                                     part.kernel.compile_parameters[token_capacity_key] =
                                                         common_to_config_value(count);
                                                 },
                                                 dispatch_match)) {
                return false;
            }
            continue;
        }
        dispatch_match.dispatches.push_back(std::move(dispatch));
    }

    dispatch_match.covered_nodes.push_back(context.root_index);
    return true;
}

static bool match_batched_mul_mat_dispatch(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    CommonMulMatMatch match = common_match_mul_mat_any_format(context.graph, context.root_node, kMulMatF32F32WmmaKernel,
                                                              false, true, true, false, true);
    if (!match.matched()) {
        return false;
    }
    return build_batched_mul_mat_dispatch(context, match, dispatch_match, false);
}

static bool match_batched_decode_mul_mat_dispatch(const DispatchMatchContext & context,
                                                  DispatchMatch & dispatch_match) {
    CommonMulMatMatch match = common_match_mul_mat_any_format(context.graph, context.root_node,
                                                              kMulMatF32F32DecodeWave64Kernel, true, true, true);
    if (!match.matched() || decode_matvec_format_refused(match.weight_format)) {
        return false;
    }
    return build_batched_mul_mat_dispatch(context, match, dispatch_match, true);
}

// engine#3721: a batched decode matvec is one independent 128x128 matvec per plane, and the per-plane loop above turns
// each of them into its own dispatch: 10 dispatches of a 64-workgroup grid per cca_conv_grp node, 880 per ZAYA token,
// 4.2 us and 19 GB/s each (8.5% of the streaming roof) because one small grid cannot fill the machine, plus one launch
// of the ~1 us per-dispatch overhead for every one of them. Nothing in the arithmetic ties the planes together: the
// weight has one contiguous matrix per plane and the activation has one row per plane, so plane p is weight rows
// [p * output_size, (p + 1) * output_size) contracted with activation row p. One dispatch with grid (row pairs, planes)
// runs the same row-pair body, the same K-block loop and the same workgroup reduce per (plane, row), so the values are
// identical bit for bit while 20 launches per layer become 2.
static bool decode_planes_layout(const CommonMulMatMatch & match) {
    if (match.token_count != 1 || !match.batched_weight || match.plane_count <= 1 ||
        match.plane_count > kMulMatDecodePlanesMax) {
        return false;
    }
    const Value & weight = *match.weight;
    const Value & input  = *match.input;
    const Value & output = *match.output;
    if (weight.type != GGML_TYPE_F16 && weight.type != GGML_TYPE_BF16) {
        return false;
    }
    if (!weight.contiguous || !input.contiguous || !output.contiguous) {
        return false;
    }

    const size_t planes        = static_cast<size_t>(match.plane_count);
    const size_t weight_row    = static_cast<size_t>(match.input_size) * sizeof(uint16_t);
    const size_t input_plane   = static_cast<size_t>(match.input_size) * sizeof(float);
    const size_t output_plane  = static_cast<size_t>(match.output_size) * sizeof(float);
    // One matrix per plane, packed: the row stride is the row, the plane stride is the matrix, and nothing is padded.
    // A padded or transposed plane stride would make weight plane p start somewhere the kernel's row offset cannot name.
    if (weight.nb[1] != weight_row || weight.nb[2] != static_cast<size_t>(match.output_size) * weight_row ||
        weight.nb[3] != planes * weight.nb[2]) {
        return false;
    }
    // One activation row and one output row per plane, packed in the same order.
    if (input.nb[1] != input_plane || input.nb[2] != input_plane || input.nb[3] != planes * input_plane ||
        output.nb[1] != output_plane || output.nb[2] != output_plane || output.nb[3] != planes * output_plane) {
        return false;
    }
    return true;
}

static bool build_plane_batched_decode_mul_mat_dispatch(const DispatchMatchContext & context,
                                                        const CommonMulMatMatch &    match,
                                                        DispatchMatch &              dispatch_match) {
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kMulMatF32F32DecodePlanesWave64Kernel);
    // token_count is the plane count: the kernel reads the plane from workgroup.id<y> and turns it into the weight
    // matrix offset, so the one activation "token row" of each plane stays one token row.
    dispatch.kernel.integer_parameters.emplace("token_count", match.plane_count);
    dispatch.kernel.integer_parameters.emplace("input_size", match.input_size);
    dispatch.kernel.integer_parameters.emplace("output_size", match.output_size);
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_f32_f32_decode.token_capacity",
                                               common_to_config_value(match.plane_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_f32_f32_decode.output_capacity",
                                               common_to_config_value(match.output_size));
    dispatch.kernel.compile_parameters.emplace(
        "ggml.mul_mat_f32_f32_decode.weight_format",
        common_to_config_value(common_mul_mat_format_config_value(match.weight_format)));
    dispatch.bindings.push_back({ match.input->id, 0, match.input->byte_count });
    dispatch.bindings.push_back({ match.weight->id, 0, match.weight->byte_count });
    dispatch.bindings.push_back({ match.output->id, 0, match.output->byte_count });
    dispatch_match.covered_nodes.push_back(context.root_index);
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

static bool match_plane_batched_decode_mul_mat_dispatch(const DispatchMatchContext & context,
                                                        DispatchMatch &              dispatch_match) {
    CommonMulMatMatch match = common_match_mul_mat_any_format(context.graph, context.root_node,
                                                              kMulMatF32F32DecodePlanesWave64Kernel, true, true, true);
    if (!match.matched() || !decode_planes_layout(match) || decode_matvec_format_refused(match.weight_format)) {
        return false;
    }
    return build_plane_batched_decode_mul_mat_dispatch(context, match, dispatch_match);
}

static bool match_mul_mat_dispatch(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    CommonMulMatMatch match = common_match_mul_mat_any_format(context.graph, context.root_node, kMulMatF32F32WmmaKernel,
                                                             false, true, false, true, true);
    if (!match.matched()) {
        return false;
    }
    try_match_fused_unary(context, match);
    return build_mul_mat_dispatch(context, match, dispatch_match);
}

static bool match_mul_mat_unary_dispatch(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    CommonMulMatMatch match = common_match_mul_mat_any_format(context.graph, context.root_node, kMulMatF32F32WmmaKernel,
                                                             false, true, false, true);
    if (!match.matched() || !try_match_fused_unary(context, match)) {
        return false;
    }
    return build_mul_mat_dispatch(context, match, dispatch_match);
}

static bool match_decode_mul_mat_dispatch(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    CommonMulMatMatch match =
        common_match_mul_mat_any_format(context.graph, context.root_node, kMulMatF32F32DecodeWave64Kernel, true, true);
    if (!match.matched() || decode_matvec_format_refused(match.weight_format)) {
        return false;
    }
    if ((match.weight_format == CommonMulMatWeightFormat::Q4K ||
         match.weight_format == CommonMulMatWeightFormat::Q6K) && match.output_size % 64 == 0 &&
        common_is_supported_dense_output_size(match.output_size) && match.weight->alias_source.value < 0) {
        match.kernel = kMulMatF32F32WmmaKernel;
        return build_mul_mat_dispatch(context, match, dispatch_match);
    } else {
        build_decode_mul_mat_dispatch(match, dispatch_match, context.root_index);
    }
    return true;
}

// engine#3660: an output layer wider than the dense prefill tile (`common_is_supported_dense_output_size`, 2^18 rows;
// the WMMA kernel declares the same range) has no multi-token MUL_MAT, so every graph that computes logits for more than
// one row - llama.cpp's reserve graph with several output slots, a batch over several sequences, a request for all logits -
// put the head on the CPU, and strict placement refused the model. ZAYA1-8B's tied 262,147 x 2048 head is the case: 3 rows
// past 2^18. The decode kernel declares 2048 tokens and 2^20 output rows, so it takes these heads at any token count:
//   - tokens per dispatch are capped so its [token][row] output index stays inside 2^29 f32 elements (signed-32 byte
//     offsets; 2048 x 262,147 is 536,877,056, just past 2^29 = 536,870,912) and inside the kernel's 2048-token range;
//   - a longer batch is chunked over tokens (each chunk rebinds its activation and output rows);
//   - the weight's own byte span must fit a signed-32 offset too (262,147 x 4,096 B = 1.07 GB at F16 / BF16).
// It reads the weight once per token, so it is a bandwidth path, not a prefill tile; it applies only to heads the tile
// cannot take, so no shape that has a multi-token kernel today changes route.
static constexpr int64_t kWideOutputMaxElements = int64_t{ 1 } << 29;
static constexpr int64_t kWideOutputMaxWeightBytes = (int64_t{ 1 } << 31) - 1;

static bool match_wide_output_mul_mat_dispatch(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_MUL_MAT || node->inputs.size() != 2) {
        return false;
    }
    const Value * weight = common_graph_value(context.graph, node->inputs[0]);
    const Value * input  = common_graph_value(context.graph, node->inputs[1]);
    const Value * output = common_graph_value(context.graph, node->output);
    if (weight == nullptr || input == nullptr || output == nullptr || !weight->contiguous || !input->contiguous ||
        !output->contiguous || input->type != GGML_TYPE_F32 || output->type != GGML_TYPE_F32 ||
        !common_is_2d(*weight) || !common_is_2d(*input) || !common_is_2d(*output)) {
        return false;
    }
    CommonMulMatWeightFormat format = CommonMulMatWeightFormat::Q4K;
    if (!common_mul_mat_format_for_type(weight->type, format) || decode_matvec_format_refused(format)) {
        return false;
    }
    const int64_t input_size  = weight->ne[0];
    const int64_t output_size = weight->ne[1];
    const int64_t token_count = input->ne[1];
    if (input->ne[0] != input_size || output->ne[0] != output_size || output->ne[1] != token_count || token_count < 2 ||
        token_count > kCommonMaxChunkedTokens || common_is_supported_dense_output_size(output_size) ||
        !common_is_supported_dense_input_size(format, input_size) ||
        !common_is_supported_dense_decode_output_size(format, input_size, output_size) ||
        weight->byte_count > static_cast<size_t>(kWideOutputMaxWeightBytes)) {
        return false;
    }
    const int64_t max_tokens = std::min<int64_t>(kMulMatPrefillMaxTokens, kWideOutputMaxElements / output_size);
    if (max_tokens < 1) {
        return false;
    }

    CommonMulMatMatch match;
    match.input         = input;
    match.weight        = weight;
    match.output        = output;
    match.kernel        = kMulMatF32F32DecodeWave64Kernel;
    match.input_size    = input_size;
    match.output_size   = output_size;
    match.token_count   = token_count;
    match.weight_format = format;
    if (token_count <= max_tokens) {
        build_decode_mul_mat_dispatch(match, dispatch_match, context.root_index);
        return true;
    }
    DispatchMatch whole_match;
    build_decode_mul_mat_dispatch(match, whole_match, context.root_index);
    const size_t input_row   = static_cast<size_t>(input->nb[1]);
    const size_t output_row  = static_cast<size_t>(output->nb[1]);
    const size_t input_last  = static_cast<size_t>(input_size) * sizeof(float);
    const size_t output_last = static_cast<size_t>(output_size) * sizeof(float);
    if (!append_token_chunked_dispatches(whole_match.dispatches.front(), token_count, max_tokens,
                                         { { 0, input_row, input_last }, { 2, output_row, output_last } }, "token_count",
                                         [](Dispatch & part, int64_t count) {
                                             part.kernel.compile_parameters["ggml.mul_mat_f32_f32_decode.token_capacity"] =
                                                 common_to_config_value(count);
                                         },
                                         dispatch_match)) {
        return false;
    }
    dispatch_match.covered_nodes.push_back(context.root_index);
    return true;
}

static bool match_decode_mul_mat_add_dispatch(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    const DecodeMulMatAddMatch match = match_decode_mul_mat_add(context);
    if (!match.matched()) {
        return false;
    }
    return build_decode_mul_mat_add_dispatch(match, context, dispatch_match);
}


void register_mul_mat_dispatches(DispatchRegistryBuilder & registry) {
    register_mul_mat_iq3_xxs_dispatch(registry);
    registry.add({
        "common.mul_mat.q6_k_token1_shortlist",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        310,
        DispatchSource::Common,
        match_q6_k_token1_shortlist_dispatch,
    });
    registry.add({
        "common.mul_mat.q6_k_prefill_wave32",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        295,
        DispatchSource::Common,
        match_q6_k_prefill_wave32_dispatch,
    });
    registry.add({
        "common.mul_mat.iq1_s_prefill_wave32",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        294,
        DispatchSource::Common,
        match_iq1_s_prefill_wave32_dispatch,
    });

registry.add({
        "common.mul_mat.iq2_xxs_prefill_wave32",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        293,
        DispatchSource::Common,
        match_iq2_xxs_prefill_wave32_dispatch,
    });

registry.add({
        "common.mul_mat.iq2_xs_prefill_wave32",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        292,
        DispatchSource::Common,
        match_iq2_xs_prefill_wave32_dispatch,
    });

registry.add({
        "common.mul_mat.iq1_m_prefill_wave32",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        291,
        DispatchSource::Common,
        match_iq1_m_prefill_wave32_dispatch,
    });
    registry.add({
        "common.mul_mat.q6_k_token1_final_projection_q8",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        305,
        DispatchSource::Common,
        match_q6_k_token1_final_projection_q8_dispatch,
    });
    registry.add({
        "common.mul_mat.q6_k_aligned_skinny",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        300,
        DispatchSource::Common,
        match_q6_k_aligned_skinny_dispatch,
    });
    registry.add({
        "common.mul_mat.q5_k_iq4_xs_symmetric_i4_lowrow",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        285,
        DispatchSource::Common,
        match_symmetric_i4_low_row_dispatch,
    });
    registry.add({
        "common.mul_mat.q6_k_i8_prepacked",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        285,
        DispatchSource::Common,
        match_q6_k_i8_prepacked_dispatch,
    });
    registry.add({
        "common.mul_mat.q5_k_iq4_xs_q8_1_x4_prefill",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        260,
        DispatchSource::Common,
        match_packed_q8_1_x4_prefill_dispatch,
    });
    registry.add({
        "common.mul_mat.q4_k_q8_1_x4_prefill",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        305,
        DispatchSource::Common,
        match_q4_k_q8_1_x4_prefill_dispatch,
    });
    registry.add({
        "common.mul_mat.q5_k_symmetric_i4_prefill",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        270,
        DispatchSource::Common,
        match_symmetric_i4_prefill_dispatch,
    });
    registry.add({
        "common.mul_mat.q5_k_symmetric_i8_prefill",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        280,
        DispatchSource::Common,
        match_q5_k_symmetric_i8_prefill_dispatch,
    });
    registry.add({
        "common.mul_mat_unary.f32_f32_wmma",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        290,
        DispatchSource::Common,
        match_mul_mat_unary_dispatch,
    });
    registry.add({
        "common.mul_mat_postops.f32_f32_wmma",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        180,
        DispatchSource::Common,
        match_mul_mat_postops_dispatch,
    });
    registry.add({
        "common.mul_mat.f32_f32_wmma_batched",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        82,
        DispatchSource::Common,
        match_batched_mul_mat_dispatch,
    });
    registry.add({
        "common.mul_mat.f32_f32_decode_planes",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        63,
        DispatchSource::Common,
        match_plane_batched_decode_mul_mat_dispatch,
    });
    registry.add({
        "common.mul_mat.f32_f32_decode_batched",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        62,
        DispatchSource::Common,
        match_batched_decode_mul_mat_dispatch,
    });
    registry.add({
        "common.mul_mat.f32_f32_wmma",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        80,
        DispatchSource::Common,
        match_mul_mat_dispatch,
    });
    registry.add({
        "common.mul_mat_add.f32_f32_decode",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        70,
        DispatchSource::Common,
        match_decode_mul_mat_add_dispatch,
    });
    registry.add({
        "common.mul_mat.f32_f32_decode",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        60,
        DispatchSource::Common,
        match_decode_mul_mat_dispatch,
    });
    registry.add({
        "common.mul_mat.wide_output_decode",   // engine#3660: heads past 2^18 rows at more than one token
        GGML_OP_MUL_MAT,
        DispatchMatchKind::Fused,
        60,
        DispatchSource::Common,
        match_wide_output_mul_mat_dispatch,
    });
}

}  // namespace ggml::hrx
