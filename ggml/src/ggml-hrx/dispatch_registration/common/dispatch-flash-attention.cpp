#include "dispatch-attention-sink.h"
#include "dispatch-flash-attention.h"
#include "dispatch-q8-publication.h"
#include "dispatch-query-chunks.h"
#include "ubatch-token-limits.h"

#include "ggml.h"
#include "graph/graph-matcher.h"
#include "kernel-corpus/kernel-corpus-catalog-verify.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <string>
#include <utility>

namespace ggml::hrx {
namespace {

// Test knob for the decode-split partial transients' alignment. Production is 4096;
// the engine#123/#140 rig oracle used 256, a layout that exposes the divergence.
// Defaults to 4096 so production behaviour is unchanged unless explicitly requested.
static size_t decode_split_partial_alignment() {
    static const size_t value = []() -> size_t {
        const char * env = std::getenv("GGML_HRX_FA_PARTIAL_ALIGN");
        if (env == nullptr || *env == '\0') {
            return 4096u;
        }
        char *     end    = nullptr;
        const long parsed = std::strtol(env, &end, 10);
        if (end == env || parsed <= 0 || parsed > (1 << 20)) {
            return 4096u;
        }
        return static_cast<size_t>(parsed);
    }();
    return value;
}

static constexpr KernelCatalogRef kFlashAttentionF32F16WmmaKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_flash_attention_f32_f16_wmma");
static constexpr KernelCatalogRef kFlashAttentionDecodeSplitNextQ8Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_flash_attention_decode_split_f32_f16_wmma_next_q8");
static constexpr KernelCatalogRef kCopyTransposeF16Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_copy_transpose_f16");
static constexpr int64_t kDecodeRowCapacity         = 16;
static constexpr int64_t kDecodeKvTileSize          = 64;
// The decode-split reduce kernel (ggml.flash_attention.decode_split.reduce_fused, in the loom-libs
// kernel corpus) serves key_value_token_capacity 64-2048 with its cooperative reducer (one subgroup
// lane per partial KV block, at most 32 blocks) and everything above through
// `reduce_completed.multipass`, which folds the per-head partials with one workgroup per KV head and
// a serial per-lane block loop. The multipass arm costs more the longer the context, and on gfx1151
// it overtakes the general flash_attention_f32_f16_wmma at a measured crossover of ~2.9-3.0k tokens:
// Qwen3-4B-Q4_K_M, llama-bench -p 0 -n 128 -r 2, split-on vs registration-disabled (the general
// kernel), arms interleaved in one claim, tok/s split/general: d=2048 59.84/55.87 (+7.1%), d=2304
// 57.44/53.63 (+7.1%), d=3072 49.10/49.43 (parity), d=3584 45.50/46.78 (-2.7%), d=4096 40.66/43.96
// (-7.5%), d=8192 22.25/31.78 (-30%), d=16384 10.41/20.02 (-48%). So the split dispatch is offered up
// to 46 blocks (2944 tokens, just below that crossover) and the scheduler falls through to the
// general kernel (priority 50) above it. The general kernel is correct for arbitrary
// key_value_token_count - it already serves prefill - it is just not split-parallelized.
// The 2048-2944 band runs the multipass arm, which has its own CPU-reference row (kv=2304) in
// tests/test-hrx-ops.cpp. The crossover is shape-dependent - the reducer gets one workgroup per KV
// head - and this bound is measured on an 8-KV-head shape; a parallel reducer or a shape-aware bound
// is the follow-up, not another constant. engine#679.
static constexpr int64_t kDecodeSplitMaxKeyValueTokenCapacity = 2944;
// ggml.copy_transpose_f16 declares row_count and column_count in [32, 32768] (copy_f32.loom).
// Past that the JIT refuses the specialization ("violates constraint 'range'") and the whole
// prompt batch fails, so a longer context keeps V in the row-major cache layout instead.
static constexpr int64_t kCopyTransposeF16MaxExtent = 32768;
static constexpr int64_t kPrefillQkHeadSizeBlock    = 16;
static constexpr int64_t kPrefillValueHeadSizeBlock = 64;
// The decode-split kernel publishes V through 128-wide output tiles whose channel stores are clamped to
// `value_head_size` (`lane_output_channel < value_head_size`, 4-wide vectors), so its real requirement is a
// 16-value WMMA fragment rather than the prefill op's whole 64-wide tile. Zamba-7B-v1's 464 (29 x 16) is
// exactly the shape that needs this; the prefill op keeps the 64 block because it divides by it.
// The upper bound is the corpus' own value range (both flash-attention ops declare
// `range(value_head_size, 64, 512)`), not the wider Q/K cap: a contraction the JIT would reject must never be
// claimed, because a rejected claim is a hard failure where a decline is a CPU fallback.
static constexpr int64_t kDecodeValueHeadSizeBlock   = 16;
static constexpr int64_t kDecodeMaxValueHeadSize     = 512;
static constexpr int64_t kPrefillMinQkHeadSize      = kPrefillQkHeadSizeBlock;
static constexpr int64_t kPrefillMinValueHeadSize   = kPrefillValueHeadSizeBlock;
// Current cap keeps full-head Q/K staging within the kernel's fixed LDS budget
// (576 = DeepSeek-V2/V3 / GLM-4.7-Flash MLA key_length; 592 is the LDS ceiling).
static constexpr int64_t kPrefillMaxHeadSize        = 576;

static const Value * graph_value(const Graph & graph, ValueId id) {
    return graph.values().find(id);
}

static bool nearly_equal(float lhs, float rhs) {
    return std::fabs(lhs - rhs) <= 1.0e-6f;
}

// The prompt kernel takes at most 2048 query rows (its launch range); larger batches run as query chunks
// (dispatch-query-chunks.h).
static constexpr int64_t kPrefillMaxQueryTokens = 2048;

static bool is_supported_token_count(int64_t token_count) {
    return token_count >= 1 && token_count <= kUbatchMaxTokens;
}

static bool is_supported_key_value_token_count(int64_t token_count) {
    return token_count >= 1 && token_count <= 262144;
}

static bool is_supported_decode_key_value_token_count(int64_t token_count) {
    return token_count >= 1 && token_count <= 262144;
}

static bool is_supported_decode_query_length(int64_t query_length) {
    return query_length >= 1 && query_length < kDecodeRowCapacity;
}

static bool is_supported_head_count(int64_t head_count) {
    return head_count >= 1 && head_count <= 64;
}

static bool is_supported_qk_head_size(int64_t head_size) {
    return head_size >= kPrefillMinQkHeadSize && head_size <= kPrefillMaxHeadSize &&
           head_size % kPrefillQkHeadSizeBlock == 0;
}

static bool is_supported_value_head_size(int64_t head_size) {
    return head_size >= kPrefillMinValueHeadSize && head_size <= kPrefillMaxHeadSize &&
           head_size % kPrefillValueHeadSizeBlock == 0;
}

static bool is_supported_decode_value_head_size(int64_t head_size) {
    return head_size >= kPrefillMinValueHeadSize && head_size <= kDecodeMaxValueHeadSize &&
           head_size % kDecodeValueHeadSizeBlock == 0;
}

static bool has_query_layout(const Value & value, int64_t query_head_count, int64_t head_size) {
    const size_t element_size = sizeof(float);
    return value.nb[0] == element_size &&
           value.nb[1] == static_cast<size_t>(query_head_count * head_size) * element_size &&
           (value.ne[2] == 1 || value.nb[2] == static_cast<size_t>(head_size) * element_size);
}

static bool has_key_value_layout(const Value & value, int64_t key_value_head_count, int64_t head_size) {
    const size_t element_size = sizeof(ggml_fp16_t);
    return value.nb[0] == element_size &&
           value.nb[1] == static_cast<size_t>(key_value_head_count * head_size) * element_size &&
           (value.ne[2] == 1 || value.nb[2] == static_cast<size_t>(head_size) * element_size);
}

static bool has_mask_layout(const Value & value, int64_t key_value_token_count) {
    const size_t element_size = sizeof(ggml_fp16_t);
    return value.nb[0] == element_size && value.nb[1] == static_cast<size_t>(key_value_token_count) * element_size;
}

static bool has_output_layout(const Value & value, int64_t query_head_count, int64_t head_size) {
    const size_t element_size = sizeof(float);
    return value.nb[0] == element_size && value.nb[1] == static_cast<size_t>(head_size) * element_size &&
           value.nb[2] == static_cast<size_t>(query_head_count * head_size) * element_size;
}

static bool has_flash_attention_params(const GraphNode & node) {
    const FlashAttnExtParams * params = op_params_as<FlashAttnExtParams>(node.params);
    if (params == nullptr) {
        return false;
    }
    return nearly_equal(params->max_bias, 0.0f) && nearly_equal(params->logit_softcap, 0.0f) &&
           (params->prec == GGML_PREC_DEFAULT || params->prec == GGML_PREC_F32);
}

static std::string to_config_value(int64_t value) {
    return std::to_string(value);
}

static size_t q8_1_x4_byte_count(int64_t row_count, int64_t hidden_size) {
    if (row_count <= 0 || hidden_size <= 0) {
        return 0;
    }
    // Packed Q8 stores four 32-element blocks in each physical group.
    const int64_t padded_hidden_size = (hidden_size + 127) / 128 * 128;
    return static_cast<size_t>(row_count) * ggml_row_size(GGML_TYPE_Q8_1, padded_hidden_size);
}

static int64_t ceil_div(int64_t value, int64_t divisor) {
    return (value + divisor - 1) / divisor;
}

static ValueId match_value(const DispatchMatchContext & context, const DispatchMatch & dispatch_match, int32_t offset) {
    return ValueId(context.next_plan_value.value + static_cast<int32_t>(dispatch_match.transients.size()) +
                   static_cast<int32_t>(dispatch_match.completion_counter_requests.size()) + offset);
}

struct FlashAttentionMatch {
    const Value *     query         = nullptr;
    const Value *     key           = nullptr;
    const Value *     value         = nullptr;
    const Value *     mask          = nullptr;
    const Value *     output        = nullptr;
    const GraphNode * output_layout = nullptr;
    int64_t           query_token_count     = 0;
    int64_t           key_value_token_count = 0;
    int64_t           query_head_count      = 0;
    int64_t           key_value_head_count  = 0;
    int64_t           qk_head_size          = 0;
    int64_t           value_head_size       = 0;
    float             attention_scale       = 0.0f;

    bool matched() const {
        return query != nullptr && key != nullptr && value != nullptr && mask != nullptr && output != nullptr;
    }
};

struct DecodeSplitFlashAttentionMatch {
    const Value *     query                 = nullptr;
    const Value *     key                   = nullptr;
    const Value *     value                 = nullptr;
    const Value *     mask                  = nullptr;
    const Value *     output                = nullptr;
    const GraphNode * output_layout         = nullptr;
    int64_t           query_token_count     = 0;
    int64_t           key_value_token_count = 0;
    int64_t           key_value_capacity    = 0;
    int64_t           query_head_count      = 0;
    int64_t           key_value_head_count  = 0;
    int64_t           qk_head_size          = 0;
    int64_t           value_head_size       = 0;
    float             attention_scale       = 0.0f;

    bool matched() const {
        return query != nullptr && key != nullptr && value != nullptr && mask != nullptr && output != nullptr;
    }
};

static FlashAttentionMatch match_flash_attention_f32_f16(const Graph &       graph,
                                                         const GraphNode *   node) {
    FlashAttentionMatch match;
    if (node == nullptr || node->op != GGML_OP_FLASH_ATTN_EXT ||
        (node->inputs.size() != 4 && !attention_sinks_supported(graph, *node))) {
        return match;
    }

    const Value * query  = graph_value(graph, node->inputs[0]);
    const Value * key    = graph_value(graph, node->inputs[1]);
    const Value * value  = graph_value(graph, node->inputs[2]);
    const Value * mask   = graph_value(graph, node->inputs[3]);
    const Value * output = graph_value(graph, node->output);
    if (query == nullptr || key == nullptr || value == nullptr || mask == nullptr || output == nullptr) {
        return {};
    }
    if (query->type != GGML_TYPE_F32 || key->type != GGML_TYPE_F16 || value->type != GGML_TYPE_F16 ||
        mask->type != GGML_TYPE_F16 || output->type != GGML_TYPE_F32) {
        return {};
    }
    const int64_t qk_head_size    = query->ne[0];
    const int64_t value_head_size = value->ne[0];
    if (!is_supported_qk_head_size(qk_head_size) || !is_supported_value_head_size(value_head_size) ||
        !has_flash_attention_params(*node)) {
        return {};
    }
    if (key->ne[0] != qk_head_size || output->ne[0] != value_head_size) {
        return {};
    }
    if (query->ne[3] != 1 || key->ne[3] != 1 || value->ne[3] != 1 || output->ne[3] != 1 || mask->ne[2] != 1 ||
        mask->ne[3] != 1) {
        return {};
    }

    const int64_t query_token_count    = query->ne[1];
    const int64_t query_head_count     = query->ne[2];
    const int64_t key_value_capacity   = key->ne[1];
    const int64_t key_value_head_count = key->ne[2];
    if (!is_supported_token_count(query_token_count) || key_value_capacity < query_token_count ||
        !is_supported_head_count(query_head_count) || !is_supported_head_count(key_value_head_count) ||
        query_head_count % key_value_head_count != 0) {
        return {};
    }
    if (value->ne[1] != key_value_capacity || value->ne[2] != key_value_head_count ||
        mask->ne[0] > key_value_capacity || mask->ne[1] != query_token_count || output->ne[1] != query_head_count ||
        output->ne[2] != query_token_count) {
        return {};
    }

    const int64_t key_value_token_count = key_value_capacity;
    const bool mask_is_capacity = mask->ne[0] == key_value_capacity;
    if (!mask_is_capacity) {
        return {};
    }
    if (!is_supported_key_value_token_count(key_value_token_count)) {
        return {};
    }

    if (!has_query_layout(*query, query_head_count, qk_head_size) ||
        !has_key_value_layout(*key, key_value_head_count, qk_head_size) ||
        // MLA (deepseek2/GLM) stores the value with the QK head-size stride (the KV cache row
        // is padded to key_length), not the value head-size stride, so match the key stride (#95).
        !has_key_value_layout(*value, key_value_head_count, qk_head_size) ||
        !has_output_layout(*output, query_head_count, value_head_size)) {
        return {};
    }
    if (!has_mask_layout(*mask, key_value_token_count)) {
        return {};
    }

    match.query                 = query;
    match.key                   = key;
    match.value                 = value;
    match.mask                  = mask;
    match.output                = output;
    match.output_layout         = find_single_layout_alias_consumer(graph, output->id);
    match.query_token_count     = query_token_count;
    match.key_value_token_count = key_value_token_count;
    match.query_head_count      = query_head_count;
    match.key_value_head_count  = key_value_head_count;
    match.qk_head_size          = qk_head_size;
    match.value_head_size       = value_head_size;
    match.attention_scale       = op_params_as<FlashAttnExtParams>(node->params)->scale;
    return match;
}

static DecodeSplitFlashAttentionMatch match_decode_split_flash_attention_f32_f16(const Graph &     graph,
                                                                                 const GraphNode * node) {
    DecodeSplitFlashAttentionMatch match;
    if (node == nullptr || node->op != GGML_OP_FLASH_ATTN_EXT || node->inputs.size() != 4) {
        return match;
    }

    const Value * query  = graph_value(graph, node->inputs[0]);
    const Value * key    = graph_value(graph, node->inputs[1]);
    const Value * value  = graph_value(graph, node->inputs[2]);
    const Value * mask   = graph_value(graph, node->inputs[3]);
    const Value * output = graph_value(graph, node->output);
    if (query == nullptr || key == nullptr || value == nullptr || mask == nullptr || output == nullptr) {
        return {};
    }
    if (query->type != GGML_TYPE_F32 || key->type != GGML_TYPE_F16 || value->type != GGML_TYPE_F16 ||
        mask->type != GGML_TYPE_F16 || output->type != GGML_TYPE_F32) {
        return {};
    }

    const int64_t qk_head_size    = query->ne[0];
    const int64_t value_head_size = value->ne[0];
    if (!is_supported_qk_head_size(qk_head_size) || !is_supported_decode_value_head_size(value_head_size) ||
        !has_flash_attention_params(*node)) {
        return {};
    }
    if (key->ne[0] != qk_head_size || output->ne[0] != value_head_size) {
        return {};
    }
    if (query->ne[3] != 1 || key->ne[3] != 1 || value->ne[3] != 1 || output->ne[3] != 1 || mask->ne[2] != 1 ||
        mask->ne[3] != 1) {
        return {};
    }

    const int64_t query_token_count     = query->ne[1];
    const int64_t query_head_count      = query->ne[2];
    const int64_t key_value_capacity    = key->ne[1];
    const int64_t key_value_head_count  = key->ne[2];
    const int64_t key_value_token_count = mask->ne[0];
    if (!is_supported_decode_query_length(query_token_count) ||
        !is_supported_decode_key_value_token_count(key_value_token_count) ||
        key_value_capacity < key_value_token_count || !is_supported_head_count(query_head_count) ||
        !is_supported_head_count(key_value_head_count) || query_head_count % key_value_head_count != 0) {
        return {};
    }
    if (value->ne[1] != key_value_capacity || value->ne[2] != key_value_head_count ||
        mask->ne[1] != query_token_count || output->ne[1] != query_head_count || output->ne[2] != query_token_count) {
        return {};
    }
    if (!has_query_layout(*query, query_head_count, qk_head_size) ||
        !has_key_value_layout(*key, key_value_head_count, qk_head_size) ||
        !has_key_value_layout(*value, key_value_head_count, value_head_size) ||
        !has_mask_layout(*mask, key_value_token_count) ||
        !has_output_layout(*output, query_head_count, value_head_size)) {
        return {};
    }

    match.query                 = query;
    match.key                   = key;
    match.value                 = value;
    match.mask                  = mask;
    match.output                = output;
    match.output_layout         = find_single_layout_alias_consumer(graph, output->id);
    match.query_token_count     = query_token_count;
    match.key_value_token_count = key_value_token_count;
    match.key_value_capacity    = ceil_div(key_value_token_count, kDecodeKvTileSize) * kDecodeKvTileSize;
    if (match.key_value_capacity > kDecodeSplitMaxKeyValueTokenCapacity) {
        return {};
    }
    // engine#2494 (2026-11-17): the split kernel walks the K/V in WHOLE 64-token blocks (its body pads
    // `key_value_token_count` up to a block: produce_partials.active computes
    // `active_key_value_block_count = ceil(count/64)` and reads `block_ordinal * 64`), while the bindings below
    // cover only `key->byte_count` / `value->byte_count`. So the storage has to be at least the PADDED capacity, not
    // just the token count: a graph whose K/V tensor is exactly `key_value_token_count` long (65 keys, capacity 65,
    // padded 128) had the kernel read 63 slots past the end of its binding -- measured on the box as
    // `[gfxhub] page fault ... PERMISSION_FAULTS 0x3, RW 0x0` followed by a MODE2 reset, three times in 80 minutes,
    // every time from `hrx-ops-test`'s `common_flash_attention.decode.headNN.query2.kv65` cases (the only shapes in
    // the suite that build K/V with capacity == an odd token count). Production decode graphs carry a cache capacity
    // >= ctx, so they never hit it; the claim was unsafe for a legal ggml shape, which is this guard.
    if (key->ne[1] < match.key_value_capacity || value->ne[1] < match.key_value_capacity) {
        return {};
    }

    // engine#123 step 6: the decode-split pack handoff is only PROVEN with the production
    // partial-transient alignment. Any other layout is a test rig whose safety is not
    // established, so DECLINE (fall back to flash_attention_f32_f16_wmma) rather than run an
    // unproven layout and risk a probabilistic fault. Production behaviour is unchanged.
    if (decode_split_partial_alignment() != 4096u) {
        return {};
    }
    match.query_head_count      = query_head_count;
    match.key_value_head_count  = key_value_head_count;
    match.qk_head_size          = qk_head_size;
    match.value_head_size       = value_head_size;
    match.attention_scale       = op_params_as<FlashAttnExtParams>(node->params)->scale;
    return match;
}

static std::string to_config_value(float value) {
    std::ostringstream out;
    out.precision(9);
    out << value;
    return out.str();
}

static void add_flash_attention_decode_compile_parameters(KernelSpecialization & kernel,
                                                          int64_t                query_head_count,
                                                          int64_t                key_value_head_count,
                                                          int64_t                qk_head_size,
                                                          int64_t                value_head_size,
                                                          float                  attention_scale) {
    kernel.compile_parameters.emplace("ggml.flash_attention.query_head_count", to_config_value(query_head_count));
    kernel.compile_parameters.emplace("ggml.flash_attention.key_value_head_count",
                                      to_config_value(key_value_head_count));
    kernel.compile_parameters.emplace("ggml.flash_attention.qk_head_size", to_config_value(qk_head_size));
    kernel.compile_parameters.emplace("ggml.flash_attention.value_head_size", to_config_value(value_head_size));
    kernel.compile_parameters.emplace("ggml.flash_attention.attention_scale", to_config_value(attention_scale));
}

static void add_flash_attention_compile_parameters(KernelSpecialization & kernel,
                                                   int64_t                query_head_count,
                                                   int64_t                key_value_head_count,
                                                   int64_t                qk_head_size,
                                                   int64_t                value_head_size,
                                                   float                  attention_scale,
                                                   bool                   apply_gate,
                                                   int64_t                gate_stride_head,
                                                   int64_t                gate_stride_token,
                                                   int64_t                value_stride) {
    kernel.compile_parameters.emplace("ggml.flash_attention.query_head_count", to_config_value(query_head_count));
    kernel.compile_parameters.emplace("ggml.flash_attention.key_value_head_count",
                                      to_config_value(key_value_head_count));
    kernel.compile_parameters.emplace("ggml.flash_attention.qk_head_size", to_config_value(qk_head_size));
    kernel.compile_parameters.emplace("ggml.flash_attention.value_head_size", to_config_value(value_head_size));
    kernel.compile_parameters.emplace("ggml.flash_attention.value_stride", to_config_value(value_stride));
    kernel.compile_parameters.emplace("ggml.flash_attention.attention_scale", to_config_value(attention_scale));
    kernel.compile_parameters.emplace("ggml.flash_attention.apply_gate", apply_gate ? "1" : "0");
    kernel.compile_parameters.emplace("ggml.flash_attention.gate_stride_head", to_config_value(gate_stride_head));
    kernel.compile_parameters.emplace("ggml.flash_attention.gate_stride_token", to_config_value(gate_stride_token));
}

static const GraphNode * single_consumer_with_op(const Graph & graph, ValueId value, ggml_op op) {
    const std::vector<const GraphNode *> & consumers = graph.index().consumers(value);
    return consumers.size() == 1 && consumers.front() != nullptr && consumers.front()->op == op ? consumers.front() :
                                                                                                  nullptr;
}

// Query tokens per prefill attention dispatch (engine #1989). The kernel takes up to kPrefillMaxQueryTokens, but with
// the transposed V one launch over 512 query tokens is slower per token than two over 256 from about 4,096 keys up, and
// up to 2x slower at long key counts: measured on gfx1151 at Qwen3-4B's geometry, 0.65-0.77 us per key per layer in
// 256-token launches at every key count from 4,096 to 32,768, against 0.72-1.41 us in one launch. The chunks share the
// one transposed V. GGML_HRX_FA_QUERY_CHUNK overrides (diagnostic); GGML_HRX_QUERY_CHUNK_TOKENS still caps it.
static int64_t flash_attention_query_chunk_tokens(int64_t key_value_token_count) {
    static const int64_t limit = [] {
        const char * text = std::getenv("GGML_HRX_FA_QUERY_CHUNK");
        const int64_t value = text != nullptr && text[0] != '\0' ? static_cast<int64_t>(std::atoll(text)) : 256;
        return value >= 16 && value <= kPrefillMaxQueryTokens ? value : kPrefillMaxQueryTokens;
    }();
    // Below 4,096 keys one launch is as fast or faster (pp512 on Qwen3-4B: 2,988 tok/s in one launch, 2,929 in two), so
    // short prompts keep it.
    const int64_t whole = query_chunk_tokens(kPrefillMaxQueryTokens);
    return key_value_token_count >= 4096 ? std::min(limit, whole) : whole;
}

static DispatchBinding prepare_flash_attention_value(const DispatchMatchContext & context,
                                                     const FlashAttentionMatch & match,
                                                     DispatchMatch & dispatch_match,
                                                     KernelSpecialization & attention) {
    const int64_t columns = match.key_value_head_count * match.value_head_size;
    // ggml_copy_transpose_f16 reads `columns`-wide contiguous rows. MLA (deepseek2/GLM) stores V with the QK
    // head-size stride (the matcher accepts that layout, #95), so its rows are wider than `columns`: transposing
    // would read misaligned rows. Such a V keeps the row-major layout, whose kernel takes the real row stride.
    const bool contiguous_rows = match.value->nb[1] == static_cast<size_t>(columns) * sizeof(ggml_fp16_t);
    if (!contiguous_rows || match.query_token_count < 256 || match.key_value_token_count < 512 ||
        match.key_value_token_count % 32 != 0 || match.key_value_token_count > kCopyTransposeF16MaxExtent ||
        columns % 32 != 0 || columns > kCopyTransposeF16MaxExtent) {
        return { match.value->id, 0, match.value->byte_count };
    }

    // The attention kernel walks the transposed V across channels, i.e. across rows of this buffer. Packed, the rows are
    // 2 x keys bytes apart, and when that is a multiple of the page size the channels of a key block share cache sets:
    // at 256 query tokens the dispatch took 8.3 ms at 16,384 keys against 5.7 ms at 16,128 and at 16,640 (engine #1989).
    // The buffer is private to this dispatch, so a key count that is a multiple of 64 gets a pitch of keys + 32 (an odd
    // multiple of 64 bytes): 6.1 ms at 16,384. The attention kernel derives the same pitch from its key count
    // (value_layout 2), so the pitch is not one of its compile parameters. GGML_HRX_FA_VALUE_PITCH=0 keeps the packed
    // layout (diagnostic).
    static const bool spread_pitch = [] {
        const char * text = std::getenv("GGML_HRX_FA_VALUE_PITCH");
        return text == nullptr || text[0] == '\0' || std::atoi(text) != 0;
    }();
    const int64_t pitch = spread_pitch && match.key_value_token_count % 64 == 0 ? match.key_value_token_count + 32 :
                                                                                 match.key_value_token_count;
    const size_t source_bytes = static_cast<size_t>(match.key_value_token_count * columns) * sizeof(ggml_fp16_t);
    const size_t bytes        = static_cast<size_t>(pitch * columns) * sizeof(ggml_fp16_t);
    const ValueId transposed = match_value(context, dispatch_match, 0);
    dispatch_match.transients.push_back({ transposed, "common.flash_attention.transposed_value", bytes, 256 });

    Dispatch copy;
    copy.kernel = make_kernel_specialization(kCopyTransposeF16Kernel);
    copy.kernel.compile_parameters.emplace("ggml.copy_transpose_f16.row_count", to_config_value(match.key_value_token_count));
    copy.kernel.compile_parameters.emplace("ggml.copy_transpose_f16.column_count", to_config_value(columns));
    copy.kernel.compile_parameters.emplace("ggml.copy_transpose_f16.output_pitch", to_config_value(pitch));
    copy.bindings.push_back({ match.value->id, 0, source_bytes });
    copy.bindings.push_back({ transposed, 0, bytes });
    dispatch_match.dispatches.push_back(std::move(copy));
    attention.compile_parameters.emplace("ggml.flash_attention.value_layout", spread_pitch ? "2" : "1");
    return { transposed, 0, bytes };
}

static bool match_flash_attention_gate_dispatch(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    const FlashAttentionMatch match = match_flash_attention_f32_f16(context.graph, context.root_node);
    if (!match.matched() || match.output_layout == nullptr || match.output_layout->op != GGML_OP_RESHAPE) {
        return false;
    }

    const GraphNode * reshape  = match.output_layout;
    const Value *     reshaped = graph_value(context.graph, reshape->output);
    const GraphNode * mul =
        reshaped != nullptr ? single_consumer_with_op(context.graph, reshaped->id, GGML_OP_MUL) : nullptr;
    if (reshape->inputs.size() != 1 || reshaped == nullptr || mul == nullptr || mul->inputs.size() != 2 ||
        reshaped->type != GGML_TYPE_F32 || !reshaped->contiguous ||
        reshaped->ne[0] != match.value_head_size * match.query_head_count ||
        reshaped->ne[1] != match.query_token_count || reshaped->ne[2] != 1 || reshaped->ne[3] != 1) {
        return false;
    }

    ValueId gate_value_id;
    if (mul->inputs[0] == reshape->output) {
        gate_value_id = mul->inputs[1];
    } else if (mul->inputs[1] == reshape->output) {
        gate_value_id = mul->inputs[0];
    } else {
        return false;
    }

    const GraphNode *   sigmoid        = context.graph.index().producer(gate_value_id);
    const UnaryParams * sigmoid_params = sigmoid != nullptr ? op_params_as<UnaryParams>(sigmoid->params) : nullptr;
    if (sigmoid == nullptr || sigmoid->op != GGML_OP_UNARY || sigmoid->inputs.size() != 1 ||
        sigmoid_params == nullptr || sigmoid_params->op != UnaryKind::Sigmoid ||
        single_consumer_with_op(context.graph, sigmoid->output, GGML_OP_MUL) != mul) {
        return false;
    }

    const GraphNode * cont = context.graph.index().producer(sigmoid->inputs[0]);
    if (cont == nullptr || cont->op != GGML_OP_CONT || cont->inputs.size() != 1 ||
        single_consumer_with_op(context.graph, cont->output, GGML_OP_UNARY) != sigmoid) {
        return false;
    }

    const GraphNode * gate_view = context.graph.index().producer(cont->inputs[0]);
    const Value *     raw_gate  = gate_view != nullptr ? graph_value(context.graph, gate_view->output) : nullptr;
    const Value *     output    = graph_value(context.graph, mul->output);
    if (gate_view == nullptr || gate_view->op != GGML_OP_VIEW || gate_view->inputs.size() != 1 || raw_gate == nullptr ||
        output == nullptr || raw_gate->type != GGML_TYPE_F32 || output->type != GGML_TYPE_F32 ||
        raw_gate->ne[0] != match.value_head_size || raw_gate->ne[1] != match.query_head_count ||
        raw_gate->ne[2] != match.query_token_count || raw_gate->ne[3] != 1 || raw_gate->nb[0] != sizeof(float) ||
        output->ne != reshaped->ne || !output->contiguous ||
        single_consumer_with_op(context.graph, gate_view->output, GGML_OP_CONT) != cont) {
        return false;
    }
    if (output->storage_root == match.query->storage_root || output->storage_root == match.key->storage_root ||
        output->storage_root == match.value->storage_root || output->storage_root == match.mask->storage_root ||
        output->storage_root == raw_gate->storage_root) {
        return false;
    }

    dispatch_match.covered_nodes.push_back(context.root_index);
    for (const GraphNode * covered : { reshape, gate_view, cont, sigmoid, mul }) {
        if (!append_covered_node_index_once(context.graph, context.covered_nodes, covered,
                                            dispatch_match.covered_nodes)) {
            return false;
        }
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kFlashAttentionF32F16WmmaKernel);
    dispatch.kernel.integer_parameters.emplace("query_token_count", match.query_token_count);
    dispatch.kernel.integer_parameters.emplace("key_value_token_count", match.key_value_token_count);
    add_flash_attention_compile_parameters(dispatch.kernel, match.query_head_count, match.key_value_head_count,
                                           match.qk_head_size, match.value_head_size, match.attention_scale, true,
                                           static_cast<int64_t>(raw_gate->nb[1] / sizeof(float)),
                                           static_cast<int64_t>(raw_gate->nb[2] / sizeof(float)),
                                           static_cast<int64_t>(match.value->nb[1] / sizeof(ggml_fp16_t)));
    dispatch.bindings.push_back({ match.query->id, 0, match.query->byte_count });
    dispatch.bindings.push_back({ match.key->id, 0, match.key->byte_count });
    dispatch.bindings.push_back(prepare_flash_attention_value(context, match, dispatch_match, dispatch.kernel));
    dispatch.bindings.push_back({ match.mask->id, 0, match.mask->byte_count });
    dispatch.bindings.push_back({ raw_gate->id, 0, raw_gate->byte_count });
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    return append_query_chunked_dispatches(
        dispatch, match.query_token_count, flash_attention_query_chunk_tokens(match.key_value_token_count),
        { { 0, match.query->nb[1] },
          { 3, static_cast<size_t>(match.key_value_token_count) * sizeof(ggml_fp16_t) },
          { 4, raw_gate->nb[2] },
          { 5, output->nb[1] } },
        "query_token_count", dispatch_match);
}

static bool match_flash_attention_f32_f16_dispatch(const DispatchMatchContext & context,
                                                   DispatchMatch &              dispatch_match) {
    const FlashAttentionMatch match = match_flash_attention_f32_f16(context.graph, context.root_node);
    if (!match.matched()) {
        return false;
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kFlashAttentionF32F16WmmaKernel);
    dispatch.kernel.integer_parameters.emplace("query_token_count", match.query_token_count);
    dispatch.kernel.integer_parameters.emplace("key_value_token_count", match.key_value_token_count);
    add_flash_attention_compile_parameters(dispatch.kernel, match.query_head_count, match.key_value_head_count,
                                           match.qk_head_size, match.value_head_size, match.attention_scale, false, 1,
                                           1, static_cast<int64_t>(match.value->nb[1] / sizeof(ggml_fp16_t)));
    dispatch.bindings.push_back({ match.query->id, 0, match.query->byte_count });
    dispatch.bindings.push_back({ match.key->id, 0, match.key->byte_count });
    dispatch.bindings.push_back(prepare_flash_attention_value(context, match, dispatch_match, dispatch.kernel));
    dispatch.bindings.push_back({ match.mask->id, 0, match.mask->byte_count });
    dispatch.bindings.push_back({ match.query->id, 0, match.query->byte_count });
    dispatch.bindings.push_back({ match.output->id, 0, match.output->byte_count });

    dispatch_match.covered_nodes.push_back(context.root_index);
    if (match.output_layout != nullptr) {
        if (!append_covered_node_index_once(context.graph, context.covered_nodes, match.output_layout,
                                            dispatch_match.covered_nodes)) {
            return false;
        }
    }
    if (!append_query_chunked_dispatches(
            dispatch, match.query_token_count, flash_attention_query_chunk_tokens(match.key_value_token_count),
            { { 0, match.query->nb[1] },
              { 3, static_cast<size_t>(match.key_value_token_count) * sizeof(ggml_fp16_t) },
              { 4, match.query->nb[1] },
              { 5, match.output->nb[2] } },
            "query_token_count", dispatch_match)) {
        return false;
    }
    if (context.root_node->inputs.size() == 5 &&
        !append_attention_sink_dispatch(context.graph, *context.root_node, dispatch_match)) {
        return false;
    }
    return true;
}

// Consumer qualification for the split decode attention publication (engine #449). The split kernel computes the
// attention output's Q8_1 x4 alternate so the next projection can read it instead of quantizing the activation
// itself, so the publication is worth its buffer only when such a projection is in the graph. This answers that on
// the graph alone, through full ordered layout aliases: production reads the [value_head_size, heads, tokens] result
// as the [hidden_size, tokens] reshape input of the next MUL_MAT (engine#3384), and a projection whose weight is not
// a k-quant never reads the alternate at all. "Unqualified" means publish nothing: the cost is one separate quantize
// dispatch at the consumer, while a wrong "yes" publishes a value nobody reads (engine#3380).
static bool has_qualified_q8_consumer(const Graph & graph, const Value & value) {
    if (!graph.has_index() || value.type != GGML_TYPE_F32 || !value.contiguous) {
        return false;
    }
    bool qualified = false;
    common_for_each_q8_consumer(graph, value, [&](const GraphNode & consumer, const Value & activation) {
        qualified = qualified || common_q8_consumer_is_qualified_projection(graph, consumer, activation);
    });
    return qualified;
}

static bool match_flash_attention_decode_split_next_q8_dispatch(const DispatchMatchContext & context,
                                                                DispatchMatch &              dispatch_match) {
    const DecodeSplitFlashAttentionMatch match =
        match_decode_split_flash_attention_f32_f16(context.graph, context.root_node);
    if (!match.matched()) {
        return false;
    }

    const int64_t key_value_block_count = ceil_div(match.key_value_capacity, kDecodeKvTileSize);
    const size_t  partial_scalar_count  = static_cast<size_t>(match.key_value_head_count) *
                                        static_cast<size_t>(key_value_block_count) *
                                        static_cast<size_t>(kDecodeRowCapacity);
    const size_t  partial_value_count  = partial_scalar_count * static_cast<size_t>(match.value_head_size);
    const size_t  partial_scalar_bytes = partial_scalar_count * sizeof(float);
    const size_t  partial_output_bytes = partial_value_count * sizeof(ggml_fp16_t);
    const int64_t query_hidden_size    = match.query_head_count * match.qk_head_size;
    const int64_t output_hidden_size   = match.query_head_count * match.value_head_size;
    const size_t  q8_row_bytes         = q8_1_x4_byte_count(1, output_hidden_size);
    const size_t  q8_output_bytes      = q8_1_x4_byte_count(match.query_token_count, output_hidden_size);
    if (partial_scalar_bytes == 0 || partial_output_bytes == 0 || q8_row_bytes == 0 || q8_output_bytes == 0) {
        return false;
    }

    const ValueId partial_max        = match_value(context, dispatch_match, 0);
    const ValueId partial_sum        = match_value(context, dispatch_match, 1);
    const ValueId partial_output     = match_value(context, dispatch_match, 2);
    const ValueId completion_counter = match_value(context, dispatch_match, 3);
    const ValueId q8_output          = match_value(context, dispatch_match, 4);

    dispatch_match.transients.push_back(
        { partial_max, "common.decode.flash_attention.partial_max", partial_scalar_bytes, decode_split_partial_alignment() });
    dispatch_match.transients.push_back(
        { partial_sum, "common.decode.flash_attention.partial_sum", partial_scalar_bytes, decode_split_partial_alignment() });
    dispatch_match.transients.push_back(
        { partial_output, "common.decode.flash_attention.partial_output", partial_output_bytes, decode_split_partial_alignment() });
    dispatch_match.transients.push_back(
        { q8_output, "common.decode.flash_attention.next_q8_output", q8_output_bytes, 4096 });
    dispatch_match.completion_counter_requests.push_back({
        completion_counter,
        "common.decode.flash_attention.completion_counter",
        static_cast<uint32_t>(match.key_value_head_count),
    });

    // engine#3380: publish the alternate only when a qualified q8 projection reads this value. The q8 output stays a
    // private transient either way -- it is a kernel binding, and only the next_q8 kernel exists for this shape -- so
    // an unqualified graph keeps the dispatch and loses only the (unread) alternate registration.
    // engine#3580: the kernel packs the q8 alternate per query head in 32-value Q8_1 blocks that start at the head's
    // channel 0, published at head * value_head_size + channel; the consumer reads blocks aligned to the flattened
    // row. A head whose width is not a multiple of 32 (phi-2's 80, Zamba's 464) leaves its last, part-empty block
    // straddling the next head's first values, so the projection would read a corrupt q8 row and the text is wrong,
    // silently. The f32 output is right for any width this matcher takes, so for such a head the alternate is not
    // published: the projection quantizes the f32 row itself, and the attention stays on this kernel (on HRX).
    // The bound is 64, not 32 (PR #532 review): the q8 publish motif AMD's refactor carries
    // (motifs/flash_attention/publish_q8.loom) declares value_head_size multiple_of(64); the shipped export keeps its
    // own pack (multiple_of(16)), but a pin that moves it onto the motif must not inherit a wider claim. 96 (Phi-3)
    // loses the alternate too: one extra quantize on wo's input.
    if (match.value_head_size % 64 == 0 && has_qualified_q8_consumer(context.graph, *match.output)) {
        Status metadata_status;
        if (!dispatch_match.metadata.append_alternate_value({ match.output->id, q8_output, GGML_TYPE_Q8_1,
                                                              q8_output_bytes,
                                                              "common.decode.flash_attention.next_q8_output" },
                                                            metadata_status)) {
            dispatch_match.status.append(metadata_status);
            return false;
        }
    }

    const size_t query_row_bytes  = static_cast<size_t>(query_hidden_size) * sizeof(float);
    const size_t mask_row_bytes   = static_cast<size_t>(match.key_value_token_count) * sizeof(ggml_fp16_t);
    const size_t output_row_bytes = static_cast<size_t>(output_hidden_size) * sizeof(float);
    for (int64_t row = 0; row < match.query_token_count; ++row) {
        Dispatch dispatch;
        dispatch.kernel = make_kernel_specialization(kFlashAttentionDecodeSplitNextQ8Kernel);
        dispatch.kernel.integer_parameters.emplace("key_value_token_count", match.key_value_token_count);
        add_flash_attention_decode_compile_parameters(dispatch.kernel, match.query_head_count,
                                                      match.key_value_head_count, match.qk_head_size,
                                                      match.value_head_size, match.attention_scale);
        dispatch.kernel.compile_parameters.emplace("ggml.flash_attention.decode.key_value_token_capacity",
                                                   to_config_value(match.key_value_capacity));
        dispatch.bindings.push_back(
            { match.query->id, static_cast<size_t>(row) * match.query->nb[1], query_row_bytes });
        dispatch.bindings.push_back({ match.key->id, 0, match.key->byte_count });
        dispatch.bindings.push_back({ match.value->id, 0, match.value->byte_count });
        dispatch.bindings.push_back({ match.mask->id, static_cast<size_t>(row) * match.mask->nb[1], mask_row_bytes });
        dispatch.bindings.push_back({ partial_max, 0, partial_scalar_bytes });
        dispatch.bindings.push_back({ partial_sum, 0, partial_scalar_bytes });
        dispatch.bindings.push_back({ partial_output, 0, partial_output_bytes });
        dispatch.bindings.push_back(
            { completion_counter, 0, static_cast<size_t>(match.key_value_head_count) * sizeof(int32_t) });
        dispatch.bindings.push_back(
            { match.output->id, static_cast<size_t>(row) * match.output->nb[2], output_row_bytes });
        dispatch.bindings.push_back({ q8_output, static_cast<size_t>(row) * q8_row_bytes, q8_row_bytes });
        dispatch_match.dispatches.push_back(std::move(dispatch));
    }

    dispatch_match.covered_nodes.push_back(context.root_index);
    if (match.output_layout != nullptr) {
        if (!append_covered_node_index_once(context.graph, context.covered_nodes, match.output_layout,
                                            dispatch_match.covered_nodes)) {
            return false;
        }
    }
    return true;
}

}  // namespace

void register_flash_attention_dispatches(DispatchRegistryBuilder & registry) {
    registry.add({
        "common.flash_attention_f32_f16_gate",
        GGML_OP_FLASH_ATTN_EXT,
        DispatchMatchKind::Fused,
        100,
        DispatchSource::Common,
        match_flash_attention_gate_dispatch,
    });
    registry.add({
        "common.flash_attention_decode_split_next_q8",
        GGML_OP_FLASH_ATTN_EXT,
        DispatchMatchKind::SingleOp,
        75,
        DispatchSource::Common,
        match_flash_attention_decode_split_next_q8_dispatch,
    });
    registry.add({
        "common.flash_attention_f32_f16_wmma",
        GGML_OP_FLASH_ATTN_EXT,
        DispatchMatchKind::SingleOp,
        50,
        DispatchSource::Common,
        match_flash_attention_f32_f16_dispatch,
    });
}

}  // namespace ggml::hrx
