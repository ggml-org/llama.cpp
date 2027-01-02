#include "utils.h"

#include "device/npu_config.h"
#include "device/npu_quant_policy.h"
#include "ggml-impl.h"
#include "ggml-openvino-extra.h"
#include "ggml-openvino.h"
#include "ggml-openvino/ggml-decoder.h"
#include "ggml.h"
#include "model-cache.h"
#include "openvino/frontend.h"
#include "openvino/input_model.h"
#include "openvino/paged_gdn_fusion.h"
#include "openvino/recurrent_replay_fusion.h"
#include "openvino/recurrent_state_rows.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <openvino/core/any.hpp>
#include <openvino/core/graph_util.hpp>
#include <openvino/core/shape.hpp>
#include <openvino/core/type/float16.hpp>
#include <openvino/frontend/manager.hpp>
#include <openvino/op/add.hpp>
#include <openvino/op/concat.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/matmul.hpp>
#include <openvino/op/multiply.hpp>
#include <openvino/openvino.hpp>
#include <openvino/pass/constant_folding.hpp>
#include <openvino/pass/manager.hpp>
#include <openvino/runtime/compiled_model.hpp>
#include <openvino/runtime/infer_request.hpp>
#include <openvino/runtime/intel_gpu/ocl/ocl.hpp>
#include <openvino/runtime/intel_npu/properties.hpp>
#include <openvino/runtime/properties.hpp>
#include <openvino/runtime/tensor.hpp>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {
// The KV address the NPU binds: on-demand L0 storage (GGML_OPENVINO_NPU_KV_ON_DEMAND) or the ggml memory itself.
static void * kv_bind_ptr(void * data, const ov::element::Type & type, const ov::Shape & shape) {
    void * storage = ggml_openvino_kv_storage(data, ov::shape_size(shape) * type.size());
    return storage ? storage : data;
}

// Largest on-demand KV storage capacity (rows) among the graph's KV cache tensors.
static int kv_storage_rows(const ggml_cgraph * cgraph) {
    size_t rows = 0;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        for (const auto * src : cgraph->nodes[i]->src) {
            const auto * base = src && src->view_src ? src->view_src : src;
            if (base && (strncmp(base->name, "cache_k_l", 9) == 0 || strncmp(base->name, "cache_v_l", 9) == 0)) {
                rows = std::max(rows, ggml_openvino_kv_storage_capacity(base->data));
            }
        }
    }
    return static_cast<int>(rows);
}

// The language layers share the K write indices. Unlike V indices, these are row numbers even with -fa off.
static int64_t kv_max_write_row(const ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const auto * node = cgraph->nodes[i];
        if (node->op != GGML_OP_SET_ROWS || !node->view_src || strncmp(node->view_src->name, "cache_k_l", 9) != 0) {
            continue;
        }
        const auto * idx = node->src[1];
        if (!idx || !idx->data || !idx->buffer || !ggml_backend_buffer_is_host(idx->buffer) ||
            !ggml_is_contiguous(idx) || ggml_nelements(idx) == 0) {
            continue;
        }
        if (idx->type == GGML_TYPE_I64) {
            const auto * rows = static_cast<const int64_t *>(idx->data);
            return *std::max_element(rows, rows + ggml_nelements(idx));
        }
        if (idx->type == GGML_TYPE_I32) {
            const auto * rows = static_cast<const int32_t *>(idx->data);
            return *std::max_element(rows, rows + ggml_nelements(idx));
        }
    }
    return -1;
}

// For a KV cache input, return an ov::Tensor sized to n_kv (== attention_size
// for that layer) instead of the fully-allocated ctx_per_seq. Pre-conditions:
//   * dynamic CPU/GPU or opt-in static NPU prefill, single sequence, seq_active_start == 0
//   * ggml KV layout is a contiguous [1, 1, ctx_per_seq, n_heads_kv*head_size]
//     with one token per row (not the transposed V cache of `-fa off`), so the
//     first n_kv rows are the live prefix and shrinking the ctx axis gives a
//     valid tensor over the same host storage
//   * not an SWA layer (ring cache): once the window has wrapped the first
//     n_kv rows no longer contain the live prefix
// On any unmet pre-condition returns std::nullopt; the caller falls back to
// the full-size tensor.
std::optional<ov::Tensor> try_make_kv_sliced_tensor(const std::shared_ptr<GgmlOvDecoder> & ggml_decoder,
                                                    const std::string & name,
                                                    const ggml_tensor * ggml_tensor) {
    // Static graphs bake the sliced length into the prefill graph; decode is sliced to its KV window
    // with GGML_OPENVINO_NPU_BLOB_PREBUILD and otherwise keeps its full-context graph.
    const bool slice = !ggml_decoder->is_static() ? ggml_openvino_kv_slice_enabled() :
                       ggml_decoder->m_is_prefill ? ggml_openvino_kv_slice_enabled() :
                                                    ggml_openvino_npu_decode_bucket() > 0;
    if (!slice || ggml_decoder->is_stateful()) {
        return std::nullopt;
    }
    if (ggml_tensor->op != GGML_OP_NONE || ggml_tensor->view_src != nullptr || !ggml_is_contiguous(ggml_tensor)) {
        return std::nullopt;
    }
    // USAGE_ANY alone is not proof of an attention cache. Only the ordinary
    // llama.cpp K/V roots have this prefix layout; recurrent caches (including
    // rollback snapshots) must always bind their complete stored row bank.
    if (GgmlOvDecoder::is_recurrent_cache(ggml_tensor) ||
        (strncmp(ggml_tensor->name, "cache_k_l", strlen("cache_k_l")) != 0 &&
         strncmp(ggml_tensor->name, "cache_v_l", strlen("cache_v_l")) != 0)) {
        return std::nullopt;
    }

    const auto & compute_params = ggml_decoder->get_compute_params();
    if (compute_params.n_seq_active != 1 || compute_params.seq_active_start != 0) {
        return std::nullopt;
    }

    const int ctx_per_seq = ggml_decoder->get_ctx_per_seq();
    const int n_kv = compute_params.attention_size;
    if (ggml_decoder->is_static() && ggml_openvino_npu_kv_head_major_enabled() && ctx_per_seq > 0) {
        // The static graphs take the whole head-major storage, whose capacity is the attention window.
        const auto * op = ggml_decoder->get_tensor_used_op_cached(ggml_tensor);
        if (!GgmlOvDecoder::is_kvcache(ggml_tensor, op) || !ggml_decoder->is_kvcache_token_rows(ggml_tensor)) {
            return std::nullopt;
        }
        const auto layer = extract_layer_from_name(name);
        if (!layer.has_value() || ggml_decoder->is_swa_layer(*layer)) {
            return std::nullopt;
        }
        const auto type = ggml_decoder->get_ov_type(ggml_tensor);
        const size_t heads = ggml_decoder->get_n_heads_kv_for_tensor(ggml_tensor);
        const size_t rows = n_kv > 0 ? std::min(n_kv, ctx_per_seq) : ctx_per_seq;
        const size_t head_size = static_cast<size_t>(ggml_tensor->ne[0]) / heads;
        const ov::Shape shape = name.rfind("cache_v_l", 0) == 0 ?
                                    ov::Shape{1, heads, head_size, rows} :
                                    ov::Shape{1, heads, rows, head_size};
        return ov::Tensor(type, shape, kv_bind_ptr(ggml_tensor->data, type, shape));
    }
    if (ctx_per_seq <= 0 || n_kv <= 0 || n_kv >= ctx_per_seq) {
        return std::nullopt;
    }

    ov::Shape full_shape = GgmlOvDecoder::get_shape(ggml_tensor);
    if (full_shape.size() != 4 || full_shape[0] != 1 || full_shape[1] != 1 ||
        static_cast<int>(full_shape[2]) != ctx_per_seq) {
        return std::nullopt;
    }
    // The consumer lookup scans the whole graph, so it runs after the cheap checks.
    const auto * op = ggml_decoder->get_tensor_used_op_cached(ggml_tensor);
    if (!GgmlOvDecoder::is_kvcache(ggml_tensor, op) || !ggml_decoder->is_kvcache_token_rows(ggml_tensor)) {
        return std::nullopt;
    }

    int layer;
    if (auto layer_opt = extract_layer_from_name(name); layer_opt.has_value()) {
        layer = layer_opt.value();
    } else {
        return std::nullopt;
    }

    const bool is_swa = ggml_decoder->is_swa_layer(layer);
    if (is_swa) {
        return std::nullopt;
    }

    if (ggml_tensor->data == nullptr) {
        // unallocated input: let the caller build an owning zero tensor rather than slice a null
        // pointer
        return std::nullopt;
    }

    ov::Shape sliced_shape = full_shape;
    sliced_shape[2] = static_cast<size_t>(n_kv);

    const auto type = GgmlOvDecoder::get_ov_type(ggml_tensor);
    // On-demand KV storage moves when it grows, so it bypasses the per-pointer tensor cache.
    if (void * storage = kv_bind_ptr(ggml_tensor->data, type, sliced_shape); storage != ggml_tensor->data) {
        return ov::Tensor(type, sliced_shape, storage);
    }
    return ggml_decoder->cached_kv_tensor(ggml_tensor, type, sliced_shape, [&]() -> ov::Tensor {
        if (ggml_openvino_buffer_is_remote(ggml_tensor)) {
            auto remote_context = ggml_openvino_get_remote_context(ggml_decoder->device);
            auto gpu_context = remote_context->as<ov::intel_gpu::ocl::ClContext>();
            return gpu_context.create_tensor(type, sliced_shape, ggml_tensor->data);
        }
        return ov::Tensor(type, sliced_shape, ggml_tensor->data);
    });
}

// For a KV cache in the 4-D layout (GgmlOvDecoder::is_kvcache_4d), a [1, ctx, n_heads_kv, head_size] tensor over the
// whole cache. Its shape stays the same from one inference to the next, so the GPU plugin keeps writing the cache in
// place and reading it without a copy.
std::optional<ov::Tensor> try_make_kv_4d_tensor(const std::shared_ptr<GgmlOvDecoder> & ggml_decoder,
                                                const ggml_tensor * ggml_tensor) {
    if (!ggml_decoder->is_kvcache_4d_input(ggml_tensor)) {
        return std::nullopt;
    }
    const size_t n_heads_kv = static_cast<size_t>(ggml_decoder->get_n_heads_kv_for_tensor(ggml_tensor));
    const ov::Shape shape{1, static_cast<size_t>(ggml_tensor->ne[1]), n_heads_kv,
                          GgmlOvDecoder::get_shape(ggml_tensor).back() / n_heads_kv};
    const auto type = GgmlOvDecoder::get_ov_type(ggml_tensor);
    return ggml_decoder->cached_kv_tensor(ggml_tensor, type, shape, [&]() -> ov::Tensor {
        if (ggml_openvino_buffer_is_remote(ggml_tensor)) {
            auto remote_context = ggml_openvino_get_remote_context(ggml_decoder->device);
            auto gpu_context = remote_context->as<ov::intel_gpu::ocl::ClContext>();
            return gpu_context.create_tensor(type, shape, ggml_tensor->data);
        }
        return ov::Tensor(type, shape, ggml_tensor->data);
    });
}

// Per-layer virtual slice over a flat 1-D multi-layer KV buffer (e.g. Whisper kv_self/kv_cross).
// Pre-transposed read-only cross-KV slices bind the cached attention-layout copy from ggml_openvino_kv_heads_tensor().
// On the GPU, self-KV input and output ports share the same cached RemoteTensor so StatelessKV runs in place.
std::optional<ov::Tensor> try_make_flat_kv_slice_tensor(const std::shared_ptr<GgmlOvDecoder> & ggml_decoder,
                                                        const std::string & name) {
    auto slice = ggml_decoder->get_flat_kv_slice(name);
    if (!slice.has_value()) {
        return std::nullopt;
    }
    const size_t buffer_ctx_id =
        slice->base->buffer != nullptr ? ggml_backend_openvino_buffer_get_ctx_id(slice->base->buffer) : 0;
    if (slice->pre_transposed) {
        const void * copy_data = nullptr;
        ov::Tensor heads = ggml_openvino_kv_heads_tensor(slice->base, slice->byte_offset, slice->runtime_shape[1],
                                                         slice->runtime_shape[2], slice->runtime_shape[3], slice->type,
                                                         &copy_data);
        return ggml_decoder->cached_kv_slice_tensor_ptr(name, copy_data, buffer_ctx_id, slice->type,
                                                        slice->runtime_shape, [&]() { return heads; });
    }
    if (!slice->output_port_name.empty() && !slice->is_static_append) {
        // CPU: the input is the rows in use, the output is the new rows
        const auto & params = ggml_decoder->get_compute_params();
        auto & shape = slice->runtime_shape;
        shape[1] = static_cast<size_t>(slice->is_input ? params.attention_size : params.flat_kv_write_len);
        if (!slice->is_input) {
            slice->byte_offset += params.flat_kv_write_head * shape[2] * shape[3] * slice->type.size();
        }
    }
    uint8_t * ptr = static_cast<uint8_t *>(slice->base->data) + slice->byte_offset;
    return ggml_decoder->cached_kv_slice_tensor(
        name, slice->base, slice->byte_offset, buffer_ctx_id, slice->type, slice->runtime_shape, [&]() -> ov::Tensor {
            if (!ggml_decoder->is_static() &&
                (ggml_openvino_buffer_is_remote(slice->base) || ggml_openvino_buffer_is_usm_host(slice->base))) {
                auto remote_context = ggml_openvino_get_remote_context(ggml_decoder->device);
                auto gpu_context = remote_context->as<ov::intel_gpu::ocl::ClContext>();
                return gpu_context.create_tensor(slice->type, slice->runtime_shape, ptr);
            }
            return ov::Tensor(slice->type, slice->runtime_shape, ptr);
        });
}

// Column count of a static KQ mask input; must match GgmlOvDecoder::get_graph_input_shape().
static size_t get_static_attention_size(const std::shared_ptr<GgmlOvDecoder> & ggml_decoder, const std::string & name) {
    if (ggml_decoder->get_compute_params().flat_kv_write_head >= 0 &&
        ggml_decoder->get_compute_params().attention_size > 0) {
        return static_cast<size_t>(ggml_decoder->get_compute_params().attention_size);
    }
    const bool is_swa = ggml_decoder->is_swa_mask(ggml_decoder->get_input_ggml_tensor(name));
    if (ggml_decoder->m_is_prefill ? ggml_openvino_kv_slice_enabled() :
                                     ggml_openvino_npu_decode_bucket() > 0) {
        const auto & params = ggml_decoder->get_compute_params();
        const int attention_size = is_swa ? params.attention_size_swa : params.attention_size;
        if (attention_size > 0) {
            return static_cast<size_t>(attention_size);
        }
    }
    if (is_swa) {
        const auto & params = ggml_decoder->get_model_params();
        return static_cast<size_t>(params.ctx_per_seq_swa * params.n_seq);
    }
    return static_cast<size_t>(ggml_decoder->get_ctx_size());
}

static uint64_t ggml_openvino_model_cache_extra_cfg(bool stateful, bool recurrent) {
    const bool manual_gqa_enabled = ggml_openvino_manual_gqa_enabled();

    uint64_t extra_cfg = stateful ? (recurrent ? 2u : 1u) : 0u;
    extra_cfg = extra_cfg * 131 + (ggml_openvino_reduce_compile_mem_enabled() ? 1u : 0u);
    extra_cfg = extra_cfg * 131 + (ggml_openvino_kv_4d_enabled() ? 1u : 0u);
    extra_cfg = extra_cfg * 131 + (manual_gqa_enabled ? 1u : 0u);
    extra_cfg = extra_cfg * 131 + (ggml_openvino_shape_from_mask_enabled() ? 1u : 0u);
    extra_cfg = extra_cfg * 131 + (ggml_openvino_npu_hfa_prefill_enabled() ? 1u : 0u);
    extra_cfg = extra_cfg * 131 + (ggml_openvino_npu_host_gather_enabled() ? 1u : 0u);
    // The effective GGML_OPENVINO_ROPE_SINCOS: "auto" depends on the device, so the variable alone does not identify the graph.
    extra_cfg = extra_cfg * 131 + static_cast<uint64_t>(ggml_openvino_rope_sincos());
    if (ggml_openvino_is_npu()) {
        extra_cfg = extra_cfg * 131 + static_cast<uint64_t>(ggml_openvino_get_npu_requant_type());
        extra_cfg = extra_cfg * 131 + (ggml_openvino_npu_keeps_q8_0() ? 1u : 0u);
    }
    return extra_cfg;
}

std::map<std::string, std::shared_ptr<ov::Node>> get_weight_names(ggml_cgraph * cgraph) {
    std::map<std::string, std::shared_ptr<ov::Node>> names;
    for (const auto & name : GgmlOvDecoder::collect_weight_names(cgraph)) {
        names[name] = nullptr;
    }
    return names;
}

// A conservative, exact in-process key, evaluated only on a context-local cache
// miss. Include topology, layouts, op parameters, constant extra inputs and weight
// allocation identities. Never use a sampled weight hash or a graph name alone:
// different models can have identical topology. OV buffer IDs survive address reuse.
static void append_flat_kv_slices(std::string & key, const GgmlOvDecoder & decoder) {
    auto append = [&key](const auto & value) {
        key.append(reinterpret_cast<const char *>(&value), sizeof(value));
    };
    auto append_string = [&](const std::string & value) {
        append(value.size());
        key.append(value);
    };
    for (const auto & [name, slice] : decoder.get_flat_kv_slices()) {
        append_string(name);
        append(slice.is_input);
        append(slice.is_output);
        append(slice.is_static_append);
        append(slice.pre_transposed);
        append_string(slice.output_port_name);
        append_string(slice.type.get_type_name());
        append_string(slice.model_shape.to_string());
    }
}

static std::string compiled_graph_key(const ggml_cgraph * graph,
                                      const GgmlOvDecoder & decoder,
                                      const std::string & device,
                                      int prefill_chunk_size = 0,
                                      bool disk_cache = false) {
    std::string key;
    auto append = [&key](const auto & value) {
        key.append(reinterpret_cast<const char *>(&value), sizeof(value));
    };
    auto append_string = [&](const std::string & value) {
        append(value.size());
        key.append(value);
    };
    append_string(device);
    append(decoder.is_static());
    append(decoder.is_stateful());
    append(prefill_chunk_size);
    append(ggml_openvino_npu_hfa_prefill_enabled());
    bool has_weight_buffer_id = false;
    std::unordered_map<const ggml_tensor *, size_t> ids;
    std::function<void(const ggml_tensor *)> visit = [&](const ggml_tensor * tensor) {
        if (!tensor) {
            append(size_t(0));
            return;
        }
        auto inserted = ids.emplace(tensor, ids.size() + 1);
        append(inserted.first->second);
        if (!inserted.second) {
            return;
        }
        append_string(tensor->name);
        append(tensor->type);
        append(tensor->op);
        append(tensor->flags);
        append(tensor->ne);
        append(tensor->nb);
        append(tensor->op_params);
        append(tensor->view_offs);
        const auto * base = tensor->view_src ? tensor->view_src : tensor;
        // a quantized tensor outside a weight buffer (LoRA adapter) is a constant too
        const bool weight =
            base->buffer && (base->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                             (ggml_is_quantized(base->type) && !GgmlOvDecoder::is_quantized_kvcache(base)));
        append(weight);
        if (weight && !disk_cache) {
            const size_t buffer_id = ggml_backend_openvino_buffer_get_ctx_id(base->buffer);
            has_weight_buffer_id |= buffer_id != 0;
            append(buffer_id);
            append(tensor->data);
        }
        visit(tensor->view_src);
        for (const auto * src : tensor->src) {
            visit(src);
        }
    };
    append(graph->n_nodes);
    for (int i = 0; i < graph->n_nodes; ++i) {
        const auto * node = graph->nodes[i];
        visit(node);
        if (node->op == GGML_OP_MUL_MAT_ID && !disk_cache && node->src[0]->buffer) {
            // constants of any type, also those of a LoRA adapter, which is not in a weight buffer
            append(ggml_backend_openvino_buffer_get_ctx_id(node->src[0]->buffer));
            append(node->src[0]->data);
        }
    }
    append(graph->n_leafs);
    for (int i = 0; i < graph->n_leafs; ++i) {
        visit(graph->leafs[i]);
    }
    for (const auto & input : decoder.get_model_extra_inputs()) {
        append_string(input.first);
        append_string(input.second.type.get_type_name());
        if (input.second.parameter_shape.rank().is_static()) {
            append_string(input.second.parameter_shape.to_string());
        } else {
            append(input.second.shape.size());
            for (auto dim : input.second.shape) { append(dim); }
        }
        append(input.second.is_parameter);
        if (!input.second.is_parameter) {
            append(input.second.value);
        }
        append_string(input.second.shape_source);
        append(input.second.shape_axis);
    }
    append_flat_kv_slices(key, decoder);
    // Without an allocation generation, pointer reuse could select stale weights.
    // Such graphs still get private requests; they simply do not share compilation.
    return disk_cache || has_weight_buffer_id ? key : std::string{};
}

static std::string dynamic_graph_signature(const ggml_cgraph * graph,
                                           const GgmlOvDecoder & decoder,
                                           const ModelParams & params) {
    std::string key = "dynamic-1";
    auto append = [&key](const auto & value) {
        key.append(reinterpret_cast<const char *>(&value), sizeof(value));
    };
    auto append_string = [&](const std::string & value) {
        append(value.size());
        key.append(value);
    };
    graph_key graph_id(graph, decoder.is_static(), true, params.is_dynamic_vision);
    append(graph_id.n_nodes);
    append(graph_id.n_leaves);
    append_string(graph_id.first_node_name);
    append_string(graph_id.last_node_name);
    for (const auto & name : graph_id.input_srcs) {
        append_string(name);
    }
    append(params.n_rs_slots);
    append(params.has_rs_rollback);
    if (decoder.has_fixed_split_input(graph_id.split_tokens)) {
        append(graph_id.split_tokens);
    }
    // A model converted from a one-token graph with one KV head cannot run more tokens (can_run_tokens()). The
    // signature has no shapes, so the flag keeps its blob apart from the model converted again for a longer prompt.
    append(decoder.is_token_dim_ambiguous());
    append(params.mixed_rope_params);
    append(params.is_cacheless_attn);
    for (int layer : params.swa_layers) {
        append(layer);
    }
    for (const auto & [layer, heads] : params.n_heads_kv_per_layer) {
        append(layer);
        append(heads);
    }
    for (const auto & [name, input] : decoder.get_model_inputs()) {
        append_string(name);
        append_string(input.type.get_type_name());
    }
    for (const auto & [name, tensor] : decoder.get_model_outputs()) {
        append_string(name);
        append(tensor->type);
    }
    append_flat_kv_slices(key, decoder);
    for (const auto & [name, input] : decoder.get_model_extra_inputs()) {
        append_string(name);
        append_string(input.type.get_type_name());
        // Replay control lengths change with the batch. The compiled graph uses the declared Parameter shape.
        if (input.is_parameter && input.parameter_shape.rank().is_static() && input.parameter_shape.is_dynamic()) {
            append(std::numeric_limits<size_t>::max());
            append_string(input.parameter_shape.to_string());
        } else {
            const auto shape = input.is_parameter && input.parameter_shape.is_static() ?
                                   input.parameter_shape.to_shape() : input.shape;
            append(shape.size());
            for (const auto dim : shape) {
                append(dim);
            }
        }
        append(input.is_parameter);
        if (!input.is_parameter) {
            append(input.value);
        }
        append_string(input.shape_source);
        append(input.shape_axis);
    }
    return key;
}

// The CPU plugin exports its MoE op (GatherMatmulCompressed) but cannot import it again ("unsupported opset",
// OpenVINO 2026.4 and 2026.5). Writing such a blob makes every later run fail the import and compile again.
static bool ggml_openvino_cpu_blob_importable(const std::string & device, const std::shared_ptr<ov::Model> & model) {
    if (device != "CPU") {
        return true;
    }
    for (const auto & op : model->get_ops()) {
        if (std::string(op->get_type_name()).rfind("GatherMatmul", 0) == 0) {
            return false;
        }
    }
    return true;
}

static std::string_view get_compact_bank_output_prefix(const std::string & name) {
    using namespace ov::frontend::ggml;
    return name.compare(0, replay_cache_rows_prefix.size(), replay_cache_rows_prefix) == 0 ? replay_cache_rows_prefix :
                                                                                             std::string_view{};
}

static bool is_compact_bank_input(const std::string & name) {
    const auto prefix = ov::frontend::ggml::replay_bank_input_prefix;
    return name.compare(0, prefix.size(), prefix) == 0;
}

static bool is_gdn_state_bank(std::string_view name) {
    constexpr std::string_view prefix = "cache_s_l";
    return name.substr(0, prefix.size()) == prefix;
}

static bool compact_replay_state_alias_supported(const ov::CompiledModel & model,
                                                 const std::vector<std::string> & outputs) {
    if (ggml_openvino_getenv_str("GGML_OPENVINO_DEBUG_NODE")) {
        return false;
    }
    const size_t expected = std::count_if(outputs.begin(), outputs.end(), [](const std::string & name) {
        const auto prefix = get_compact_bank_output_prefix(name);
        return !prefix.empty() && is_gdn_state_bank(std::string_view(name).substr(prefix.size()));
    });
    if (expected == 0) {
        return false;
    }
    try {
        const auto runtime_model = model.get_runtime_model();
        if (!runtime_model) {
            return false;
        }
        // The replay kernel reads its state slice before writing that same slice.
        const auto ops = runtime_model->get_ops();
        const size_t fused = std::count_if(ops.begin(), ops.end(), [](const std::shared_ptr<ov::Node> & op) {
            if (op->get_input_size() != 12) {
                return false;
            }
            const auto & info = op->get_rt_info();
            const auto impl = info.find("primitiveType");
            return impl != info.end() && impl->second.is<std::string>() &&
                   impl->second.as<std::string>() == "ocl::gated_delta_net::replay___f32";
        });
        if (ggml_openvino_getenv_int("GGML_OPENVINO_DUMP_CGRAPH")) {
            GGML_LOG_INFO("ggml-openvino: %zu/%zu compact GDN replay layers fused\n", fused, expected);
        }
        return fused == expected;
    } catch (const ov::Exception &) {
        return false;
    }
}

static size_t compact_bank_row_count(const GgmlOvDecoder & decoder) {
    const auto & params = decoder.get_compute_params();
    if (params.replay) {
        return params.replay->counts.size();
    }
    if (ov::frontend::ggml::compact_recurrent_slot_begin(decoder) >= 0) {
        return params.s_copy_active_slot_len;
    }
    return 0;
}

static bool compiled_model_matches_graph(const ov::CompiledModel & model,
                                         const std::vector<std::string> & inputs,
                                         const std::vector<std::string> & outputs,
                                         const GgmlOvDecoder & decoder) {
    if (model.inputs().size() != inputs.size() || model.outputs().size() != outputs.size()) {
        return false;
    }
    const auto & graph_inputs = decoder.get_model_inputs();
    const auto & extra_inputs = decoder.get_model_extra_inputs();
    const auto & graph_outputs = decoder.get_model_outputs();
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto & port = model.input(i);
        if (is_compact_bank_input(inputs[i])) {
            const auto name = inputs[i].substr(ov::frontend::ggml::replay_bank_input_prefix.size());
            const size_t active = compact_bank_row_count(decoder);
            if (graph_inputs.count(name) == 0 || active == 0) {
                return false;
            }
            const auto * bank = decoder.get_input_ggml_tensor(name);
            auto shape = GgmlOvDecoder::get_shape(bank);
            shape[2] = active;
            if (!GgmlOvDecoder::is_recurrent_cache(bank) || !ggml_is_contiguous(bank) ||
                port.get_element_type() != GgmlOvDecoder::get_ov_type(bank) ||
                !port.get_partial_shape().compatible(ov::PartialShape(shape))) {
                return false;
            }
            continue;
        }
        auto graph_it = graph_inputs.find(inputs[i]);
        if (graph_it != graph_inputs.end()) {
            if (port.get_element_type() != graph_it->second.type ||
                !port.get_partial_shape().compatible(graph_it->second.shape)) {
                return false;
            }
            continue;
        }
        auto extra_it = extra_inputs.find(inputs[i]);
        if (extra_it == extra_inputs.end() || port.get_element_type() != extra_it->second.type ||
            !port.get_partial_shape().compatible(ov::PartialShape(extra_it->second.shape))) {
            return false;
        }
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        const auto & name = outputs[i];
        const auto prefix = get_compact_bank_output_prefix(name);
        auto graph_it = prefix.empty() ? graph_outputs.find(name) : graph_outputs.find(name.substr(prefix.size()));
        if (graph_it == graph_outputs.end()) {
            if (auto slice = decoder.get_flat_kv_slice(name); slice.has_value() && slice->is_output) {
                const auto & port = model.output(i);
                if (port.get_element_type() != slice->type ||
                    !port.get_partial_shape().compatible(slice->model_shape)) {
                    return false;
                }
                continue;
            }
            if (name.compare(0, 8, "__debug_") != 0) {
                return false;
            }
            continue;
        }
        const auto & port = model.output(i);
        const auto * tensor = graph_it->second;
        auto expected_shape = GgmlOvDecoder::get_shape(tensor);
        if (!prefix.empty()) {
            const size_t active = compact_bank_row_count(decoder);
            if (active == 0 || !GgmlOvDecoder::is_recurrent_cache(tensor) || !ggml_is_contiguous(tensor)) {
                return false;
            }
            expected_shape[2] = active;
        } else if (decoder.is_kvcache_4d_input(tensor)) {
            // Cache Results use the same head-split layout as their Parameters.
            const auto heads = static_cast<size_t>(decoder.get_n_heads_kv_for_tensor(tensor));
            expected_shape = {1, static_cast<size_t>(tensor->ne[1]), heads,
                              GgmlOvDecoder::get_shape(tensor).back() / heads};
        }
        if (port.get_element_type() != GgmlOvDecoder::get_ov_type(graph_it->second) ||
            !port.get_partial_shape().compatible(ov::PartialShape(expected_shape))) {
            return false;
        }
    }
    return true;
}

static std::string ov_profiling_csv_field(const std::string & value) {
    std::string escaped = "\"";
    for (char c : value) {
        escaped += c;
        if (c == '"') {
            escaped += c;
        }
    }
    escaped += '"';
    return escaped;
}

// GGML_OPENVINO_DEBUG_OUTPUT, or GGML_OPENVINO_DEBUG_NODE (its extra outputs)
static bool debug_output_enabled() {
    static const bool enabled = ggml_openvino_getenv_int("GGML_OPENVINO_DEBUG_OUTPUT") ||
                                ggml_openvino_getenv_str("GGML_OPENVINO_DEBUG_NODE");
    return enabled;
}

static bool debug_input_enabled() {
    static const bool enabled = ggml_openvino_getenv_int("GGML_OPENVINO_DEBUG_INPUT") != 0;
    return enabled;
}

static void dump_ov_profiling_info(const ov::InferRequest & infer_request) {
    if (ggml_openvino_getenv_int("GGML_OPENVINO_PROFILING") < 2) {
        return;
    }

    static std::atomic<uint64_t> inference_index{0};
    const uint64_t index = inference_index.fetch_add(1);
    const std::string path = "openvino_profile_" + std::to_string(index) + ".csv";
    std::ofstream output(path, std::ios::trunc);
    if (!output.is_open()) {
        GGML_LOG_WARN("ggml-openvino: failed to write profiling data to %s\n", path.c_str());
        return;
    }

    output << "status,real_time_us,cpu_time_us,start_time_us,node_type,node_name,exec_type\n";
    int64_t total_real_time = 0;
    int64_t total_cpu_time = 0;
    size_t executed_count = 0;
    for (const auto & info : infer_request.get_profiling_info()) {
        const char * status = "NOT_RUN";
        if (info.status == ov::ProfilingInfo::Status::EXECUTED) {
            status = "EXECUTED";
            total_real_time += info.real_time.count();
            total_cpu_time += info.cpu_time.count();
            executed_count++;
        } else if (info.status == ov::ProfilingInfo::Status::OPTIMIZED_OUT) {
            status = "OPTIMIZED_OUT";
        }

        output << status << ',' << info.real_time.count() << ',' << info.cpu_time.count() << ','
               << info.start_time.count() << ',' << ov_profiling_csv_field(info.node_type) << ','
               << ov_profiling_csv_field(info.node_name) << ',' << ov_profiling_csv_field(info.exec_type) << '\n';
    }

    GGML_LOG_INFO("ggml-openvino: profile %s: %zu executed nodes, %.3f ms device, %.3f ms CPU\n", path.c_str(),
                  executed_count, total_real_time / 1000.0, total_cpu_time / 1000.0);
}

static uint64_t ggml_openvino_model_cache_mix_string(uint64_t hash, const char * value) {
    if (!value) {
        return hash * 131;
    }
    while (*value) {
        hash = hash * 131 + static_cast<unsigned char>(*value++);
    }
    return hash * 131 + 1;
}

ov::Tensor create_ov_output_tensor(const std::shared_ptr<GgmlOvDecoder> & ggml_decoder,
                                   const std::shared_ptr<ov::InferRequest> & infer_request,
                                   int output_index,
                                   const ggml_tensor * ggml_tensor) {
    if (auto kv_4d = try_make_kv_4d_tensor(ggml_decoder, ggml_tensor)) {
        return *kv_4d;
    }
    if (auto sliced = try_make_kv_sliced_tensor(ggml_decoder, std::string(ggml_tensor->name), ggml_tensor)) {
        return *sliced;
    }

    auto output_type = ggml_decoder->get_ov_type(ggml_tensor);
    ov::Shape output_shape;
    void * output_data = ggml_tensor->data;
    if (ggml_decoder->is_static()) {
        output_shape = infer_request->get_output_tensor(output_index).get_shape();
        output_data = kv_bind_ptr(output_data, output_type, output_shape);
    } else {
        output_shape = GgmlOvDecoder::get_shape(ggml_tensor);
        if (ggml_tensor->op == GGML_OP_GATED_DELTA_NET && ggml_tensor->op_params[0] > 1) {
            const auto * value = ggml_tensor->src[2];
            const int64_t valid_count = std::min<int64_t>(value->ne[2], ggml_tensor->op_params[0]);
            output_shape[2] = (value->ne[2] + valid_count * value->ne[0]) * value->ne[3];
        }
    }

    // Reuse the caller-owned full-cache binding when its shape and storage match.
    // Not for a KV cache of several streams: bound to its own input memory, the GPU result is wrong.
    const bool multi_stream_kv = GgmlOvDecoder::is_kvcache(ggml_tensor, nullptr) && ggml_tensor->ne[2] > 1;
    if (!ggml_openvino_getenv_int("GGML_OPENVINO_DISABLE_REMOTE_OUTPUTS") && !ggml_decoder->is_static() &&
        !ggml_decoder->is_splited_model() && !multi_stream_kv &&
        (ggml_openvino_buffer_is_remote(ggml_tensor) || ggml_openvino_buffer_is_usm_host(ggml_tensor))) {
        auto resolved = output_data;
        if (ggml_tensor->extra != nullptr) {
            auto * base = static_cast<ggml_openvino_extra_base *>(ggml_tensor->extra);
            if (base->type == ggml_openvino_extra_base::Type::TENSOR) {
                auto & cached = static_cast<ggml_openvino_tensor_extra *>(base)->tensor;
                if (cached && cached->get_element_type() == output_type && cached->get_shape() == output_shape) {
                    auto remote = cached->as<ov::intel_gpu::ocl::USMTensor>();
                    if (remote.get() == resolved) {
                        return *cached;
                    }
                }
            }
        }
        auto context = ggml_openvino_get_remote_context(ggml_decoder->device)->as<ov::intel_gpu::ocl::ClContext>();
        return context.create_tensor(output_type, output_shape, resolved);
    }

    // A graph output can also have no backing storage. Give OV an owning tensor so the infer request
    // has somewhere to write; nothing downstream reads it.
    if (output_data == nullptr) {
        return ov::Tensor(output_type, output_shape);
    }
    ov::Tensor output_tensor(output_type, output_shape, output_data);
    return output_tensor;
}

// Rewrite ggml's KV rows into a relayout state that keeps the sequence on dim 2.
// ggml stores [seq][n_heads_kv * head_size]; the state wants [1, n_heads_kv, seq, head_size],
// a different element order, so the rows are copied instead of reinterpreted.
ov::Tensor kv_rows_to_seq_axis_2(const ov::Tensor & kv_tensor, size_t n_heads_kv) {
    const size_t rows = kv_tensor.get_shape()[2];
    const size_t head_size = kv_tensor.get_shape()[3] / n_heads_kv;
    const size_t elem = kv_tensor.get_element_type().size();
    const size_t head_bytes = head_size * elem;

    ov::Tensor out(kv_tensor.get_element_type(), ov::Shape{1, n_heads_kv, rows, head_size});
    const auto * src = static_cast<const uint8_t *>(kv_tensor.data());
    auto * dst = static_cast<uint8_t *>(out.data());
    for (size_t s = 0; s < rows; s++) {
        for (size_t h = 0; h < n_heads_kv; h++) {
            memcpy(dst + (h * rows + s) * head_bytes, src + (s * n_heads_kv + h) * head_bytes, head_bytes);
        }
    }
    return out;
}

// Open one column in each padded row, so that its softmax stays finite
template <typename T>
void set_zero_diagonal(std::vector<T> & matrix, size_t first_row, size_t rows, size_t cols, T zero_value = T{}) {
    for (size_t i = first_row; i < rows; ++i) {
        size_t diag_col = std::min(i, cols - 1);
        matrix[i * cols + diag_col] = zero_value;
    }
}

// build the padded causal mask directly in the destination buffer
template <typename T>
void fill_prefill_mask(T * dst, const T * src, size_t valid_rows, size_t src_cols, size_t padded_rows,
                       size_t padded_cols, T pad_value, T zero_value) {
    for (size_t i = 0; i < padded_rows; ++i) {
        T * row = dst + i * padded_cols;
        if (i < valid_rows) {
            const size_t ncopy = std::min(src_cols, padded_cols);
            std::memcpy(row, src + i * src_cols, ncopy * sizeof(T));
            std::fill(row + ncopy, row + padded_cols, pad_value);
        } else {
            std::fill(row, row + padded_cols, pad_value);
            // keep the softmax of a padded row finite
            row[std::min(i, padded_cols - 1)] = zero_value;
        }
    }
}

ov::Tensor make_contiguous_split_input_tensor(const struct ggml_tensor * ggml_tensor, const ov::Shape & input_shape) {
    const size_t element_size = ggml_type_size(ggml_tensor->type);
    const size_t block_size = ggml_blck_size(ggml_tensor->type);

    GGML_ASSERT(block_size == 1 && "non-contiguous split inputs must be plain element types");

    const struct ggml_tensor * source_tensor = ggml_tensor->view_src != nullptr ? ggml_tensor->view_src : ggml_tensor;
    const size_t source_offset = ggml_tensor->view_src != nullptr ? ggml_tensor->view_offs : 0;

    std::vector<uint8_t> source_data(ggml_nbytes(source_tensor));
    ggml_backend_tensor_get(source_tensor, source_data.data(), 0, source_data.size());

    ov::Tensor input_tensor(GgmlOvDecoder::get_ov_type(ggml_tensor), input_shape);
    auto * dst = static_cast<uint8_t *>(input_tensor.data());
    size_t dst_offset = 0;

    for (size_t i3 = 0; i3 < static_cast<size_t>(ggml_tensor->ne[3]); ++i3) {
        for (size_t i2 = 0; i2 < static_cast<size_t>(ggml_tensor->ne[2]); ++i2) {
            for (size_t i1 = 0; i1 < static_cast<size_t>(ggml_tensor->ne[1]); ++i1) {
                for (size_t i0 = 0; i0 < static_cast<size_t>(ggml_tensor->ne[0]); ++i0) {
                    const size_t src_offset = source_offset + i3 * ggml_tensor->nb[3] + i2 * ggml_tensor->nb[2] +
                                              i1 * ggml_tensor->nb[1] + i0 * ggml_tensor->nb[0];
                    std::memcpy(dst + dst_offset, source_data.data() + src_offset, element_size);
                    dst_offset += element_size;
                }
            }
        }
    }

    return input_tensor;
}

ov::Tensor convert_ggml_input_to_ov(const std::shared_ptr<GgmlOvDecoder> & ggml_decoder, const std::string & name) {
    if (auto flat_kv = try_make_flat_kv_slice_tensor(ggml_decoder, name)) {
        return *flat_kv;
    }

    const auto * ggml_tensor = ggml_decoder->get_input_ggml_tensor(name);

    if (name == "rs_active_rows") {
        const auto count = ggml_decoder->get_compute_params().s_copy_active_slot_len;
        GGML_ASSERT(count > 0 && count <= ggml_nelements(ggml_tensor));
        return ov::Tensor(ov::element::i32, ov::Shape{1, 1, 1, size_t(count)}, ggml_tensor->data);
    }

    if (auto kv_4d = try_make_kv_4d_tensor(ggml_decoder, ggml_tensor)) {
        return *kv_4d;
    }
    if (auto sliced = try_make_kv_sliced_tensor(ggml_decoder, name, ggml_tensor)) {
        return *sliced;
    }

    // KQ mask with fewer columns than the rounded KV length (see compute_llm_params): pad it with -inf
    const auto & compute_params = ggml_decoder->get_compute_params();
    if (!ggml_decoder->is_static() && name == compute_params.mask_name &&
        compute_params.attention_size > ggml_tensor->ne[0] && ggml_is_contiguous(ggml_tensor)) {
        const size_t rows = ggml_nrows(ggml_tensor);
        const size_t cols = ggml_tensor->ne[0];
        const size_t padded_cols = compute_params.attention_size;
        ov::Shape shape = GgmlOvDecoder::get_shape(ggml_tensor);
        shape.back() = padded_cols;
        ov::Tensor padded(GgmlOvDecoder::get_ov_type(ggml_tensor), shape);
        auto pad = [&](auto fill) {
            using T = decltype(fill);
            auto data = pad_input<T>((const T *) ggml_tensor->data, rows, cols, rows, padded_cols, fill);
            std::memcpy(padded.data(), data.data(), padded.get_byte_size());
        };
        if (ggml_tensor->type == GGML_TYPE_F16) {
            pad(GGML_FP32_TO_FP16(-INFINITY));
        } else {
            GGML_ASSERT(ggml_tensor->type == GGML_TYPE_F32);
            pad(-INFINITY);
        }
        return padded;
    }

    if (ggml_decoder->is_static() &&
        GgmlOvDecoder::is_kvcache(ggml_tensor, ggml_decoder->get_tensor_used_op_cached(ggml_tensor))) {
        const auto type = ggml_decoder->get_ov_type(ggml_tensor);
        const auto shape = ggml_decoder->get_shape(ggml_tensor);
        if (void * storage = ggml_openvino_kv_storage(ggml_tensor->data, ov::shape_size(shape) * type.size())) {
            return ov::Tensor(type, shape, storage);
        }
    }

    // A graph may start at the consumer of a layout alias. Its cached dense tensor
    // describes the original storage, not the order expected by the consumer.
    const bool permuted_input = (ggml_tensor->op == GGML_OP_TRANSPOSE || ggml_tensor->op == GGML_OP_PERMUTE) &&
                                ggml_tensor->data != nullptr && ggml_blck_size(ggml_tensor->type) == 1;
    if ((ggml_decoder->is_splited_model() || permuted_input) && !ggml_is_contiguous(ggml_tensor)) {
        return make_contiguous_split_input_tensor(ggml_tensor, GgmlOvDecoder::get_shape(ggml_tensor));
    }

    if (ggml_tensor->extra != nullptr && !ggml_decoder->is_splited_model()) {
        auto * extra_base = static_cast<ggml_openvino_extra_base *>(ggml_tensor->extra);
        if (extra_base->type == ggml_openvino_extra_base::Type::TENSOR) {
            auto * tensor_extra = static_cast<ggml_openvino_tensor_extra *>(extra_base);
            if (!ggml_decoder->is_static() && GgmlOvDecoder::is_recurrent_cache(ggml_tensor) &&
                ggml_openvino_buffer_is_remote(ggml_tensor)) {
                const auto & tensor = *tensor_extra->tensor;
                return ggml_decoder->cached_kv_tensor(ggml_tensor, tensor.get_element_type(), tensor.get_shape(),
                                                      [&] { return tensor; });
            }
            return *tensor_extra->tensor;
        }
    }

    auto * input_data = ggml_tensor->data;
    ov::Shape input_shape;
    if (ggml_tensor->op == GGML_OP_VIEW && !ggml_decoder->is_splited_model()) {
        // This case is added to make test-backend-ops work
        input_shape = GgmlOvDecoder::get_shape(ggml_tensor->view_src);
    } else {
        input_shape = GgmlOvDecoder::get_shape(ggml_tensor);
    }

    // A graph input may legitimately be left unallocated (data == nullptr, no buffer): llama.cpp
    // skips filling the attention mask when a graph only stores K/V without attending, which is what
    // a speculative KV-injection pass does. Such an input is never read, but OpenVINO still requires
    // a backing tensor for the Parameter and constructing an ov::Tensor over a null pointer asserts.
    // Hand OV an owning zero-filled tensor; its contents cannot affect the result because no op
    // consumes them.
    if (input_data == nullptr) {
        GGML_LOG_WARN("ggml-openvino: unallocated INPUT '%s' (ggml name '%s', type %s, ne=[%ld,%ld,%ld,%ld]) "
                      "-> zero tensor\n",
                      name.c_str(), ggml_tensor->name, ggml_type_name(ggml_tensor->type),
                      (long) ggml_tensor->ne[0], (long) ggml_tensor->ne[1], (long) ggml_tensor->ne[2],
                      (long) ggml_tensor->ne[3]);
        return ov::Tensor(GgmlOvDecoder::get_ov_type(ggml_tensor), input_shape);
    }
    auto input_tensor = ov::Tensor(GgmlOvDecoder::get_ov_type(ggml_tensor), input_shape, input_data);
    return input_tensor;
}

ov::Tensor get_ov_input_tensor(const std::shared_ptr<GgmlOvDecoder> & ggml_decoder, const std::string & param_name) {
    ov::Tensor input_tensor;
    auto extra_input = ggml_decoder->get_model_extra_inputs().find(param_name);
    if (extra_input != ggml_decoder->get_model_extra_inputs().end()) {
        auto & cached = ggml_decoder->runtime_input_tensors[param_name];
        if (!cached || cached.get_element_type() != extra_input->second.type ||
            cached.get_shape() != extra_input->second.shape) {
            if (ggml_openvino_is_gpu() && !ggml_decoder->is_static() && !ggml_decoder->is_stateful()) {
                auto context =
                    ggml_openvino_get_remote_context(ggml_decoder->device)->as<ov::intel_gpu::ocl::ClContext>();
                auto storage = context.create_usm_host_tensor(extra_input->second.type, extra_input->second.shape);
                cached = ov::Tensor(extra_input->second.type, extra_input->second.shape, storage.get());
                ggml_decoder->runtime_input_storage[param_name] = storage;
            } else {
                cached = ov::Tensor(extra_input->second.type, extra_input->second.shape);
            }
        }
        input_tensor = cached;
        if (param_name.compare(0, 13, "vision_shape_") == 0 || param_name.compare(0, 12, "vision_size_") == 0) {
            const auto & values = ggml_decoder->get_compute_params().vision_shapes.at(param_name);
            std::copy(values.begin(), values.end(), input_tensor.data<int64_t>());
        } else if (param_name.compare(0, 9, "vision_y_") == 0 || param_name.compare(0, 9, "vision_x_") == 0) {
            const auto & values = ggml_decoder->get_compute_params().vision_projections.at(param_name);
            std::copy(values.begin(), values.end(), input_tensor.data<float>());
        } else if (param_name == "sampling_rows") {
            auto * data = input_tensor.data<int64_t>();
            for (const auto & row : ggml_decoder->get_compute_params().sampling_rows) {
                *data++ = row.second;
            }
        } else if (param_name == "rs_replay_counts") {
            const auto & values = ggml_decoder->get_compute_params().replay.value().counts;
            std::copy(values.begin(), values.end(), input_tensor.data<int32_t>());
        } else if (param_name == "rs_replay_commit_live") {
            *input_tensor.data<int32_t>() = extra_input->second.value != 0;
        } else if (param_name == "kv_write_indices") {
            auto * data = input_tensor.data<int64_t>();
            const int64_t head = extra_input->second.value;
            const size_t count = extra_input->second.shape[0];
            for (size_t k = 0; k < count; ++k) {
                data[k] = head + static_cast<int64_t>(k);
            }
        } else {
            if (extra_input->second.type == ov::element::i64) {
                *input_tensor.data<int64_t>() = extra_input->second.value;
            } else {
                std::memset(input_tensor.data(), 0, input_tensor.get_byte_size());
            }
        }
    } else {
        input_tensor = convert_ggml_input_to_ov(ggml_decoder, param_name);
    }
    return input_tensor;
}

// Rows |first|..|first + count| of a host-gathered table (GGML_OPENVINO_NPU_HOST_GATHER), dequantized from the raw
// ggml table into a [1, 1, padded, row] f32 tensor. Padded rows repeat the last valid row; their outputs are unused.
static ov::Tensor make_host_rows_tensor(const ggml_tensor * node, size_t first, size_t count, size_t padded) {
    // The per-layer Add broadcasts this row. Neither a later chunk nor a KV-only output row advances the ID.
    if (GgmlOvDecoder::is_inp_tok_broadcast(node->src[1], node)) {
        first = 0;
        count = padded = 1;
    }
    const size_t n_ids = node->src[1]->ne[0];
    GGML_ASSERT(count > 0 && first < n_ids && count <= n_ids - first);
    const ggml_tensor * table = node->src[0];
    const auto * ids = static_cast<const int32_t *>(node->src[1]->data);
    const size_t row = table->ne[0];
    const auto to_float = ggml_get_type_traits(table->type)->to_float;
    ov::Tensor rows(ov::element::f32, ov::Shape{1, 1, padded, row});
    auto * dst = rows.data<float>();
    for (size_t i = 0; i < padded; i++) {
        const int64_t id = ids[first + std::min(i, count - 1)];
        to_float(static_cast<const char *>(table->data) + id * table->nb[1], dst + i * row, static_cast<int64_t>(row));
    }
    return rows;
}

template <typename T>
static void fill_flat_kv_append_mask(T * dst,
                                     const T * src,
                                     size_t cols,
                                     size_t chunk_start,
                                     size_t valid_rows,
                                     size_t t_static,
                                     size_t kv_window,
                                     int64_t write_head,
                                     T neg_inf,
                                     T zero) {
    const size_t total_cols = kv_window + t_static;
    std::fill(dst, dst + t_static * total_cols, neg_inf);
    const size_t copy_cols = std::min(cols, kv_window);
    for (size_t r = 0; r < valid_rows; ++r) {
        const T * src_row = src + (chunk_start + r) * cols;
        T * dst_row = dst + r * total_cols;
        std::copy(src_row, src_row + copy_cols, dst_row);
        for (size_t k = 0; k < valid_rows; ++k) {
            const int64_t slot = write_head + static_cast<int64_t>(k);
            if (slot >= 0 && static_cast<size_t>(slot) < cols) {
                dst_row[kv_window + k] = src_row[slot];
            }
            if (slot >= 0 && static_cast<size_t>(slot) < kv_window) {
                dst_row[slot] = neg_inf;
            }
        }
    }
    for (size_t r = valid_rows; r < t_static; ++r) {
        dst[r * total_cols + kv_window + r] = zero;
    }
}

static ov::Tensor make_flat_kv_append_mask(const ggml_tensor * mask_tensor,
                                           size_t chunk_start,
                                           size_t valid_rows,
                                           size_t t_static,
                                           size_t kv_window,
                                           int64_t write_head) {
    const size_t cols = static_cast<size_t>(mask_tensor->ne[0]);
    const ov::Shape out_shape{1, 1, t_static, kv_window + t_static};
    if (mask_tensor->type == GGML_TYPE_F16) {
        ov::Tensor input_tensor(ov::element::f16, out_shape);
        fill_flat_kv_append_mask<ggml_fp16_t>(static_cast<ggml_fp16_t *>(input_tensor.data()),
                                              static_cast<const ggml_fp16_t *>(mask_tensor->data), cols, chunk_start,
                                              valid_rows, t_static, kv_window, write_head,
                                              GGML_FP32_TO_FP16(-INFINITY), GGML_FP32_TO_FP16(0.0f));
        return input_tensor;
    }
    ov::Tensor input_tensor(ov::element::f32, out_shape);
    fill_flat_kv_append_mask<float>(input_tensor.data<float>(), static_cast<const float *>(mask_tensor->data), cols,
                                    chunk_start, valid_rows, t_static, kv_window, write_head, -INFINITY, 0.0f);
    return input_tensor;
}

// Input of the static decode model for token |row| of the graph: row 0 of a decode graph, or a row of a prefill graph
// whose outputs a KV-only prefill computes with the decode model (the decoder is then in decode mode, so that the KV
// cache and the masks bind at full context).
ov::Tensor get_ov_input_tensor_static_decode(const std::shared_ptr<GgmlOvDecoder> & ggml_decoder,
                                             const std::string & param_name,
                                             int64_t row = 0) {
    if (auto flat_kv = try_make_flat_kv_slice_tensor(ggml_decoder, param_name)) {
        return *flat_kv;
    }
    if (const auto * node = ggml_decoder->get_host_gather_rows(param_name)) {
        return make_host_rows_tensor(node, row, 1, 1);
    }
    // NPU decoding stage
    if (ggml_decoder->get_model_extra_inputs().count(param_name)) {
        return get_ov_input_tensor(ggml_decoder, param_name);
    }
    const auto * ggml_tensor = ggml_decoder->get_input_ggml_tensor(param_name);
    const auto * op = ggml_decoder->get_tensor_used_op_cached(ggml_tensor);

    if (GgmlOvDecoder::is_inp_tok_broadcast(ggml_tensor, op)) {
        return get_ov_input_tensor(ggml_decoder, param_name);
    }

    if (!ggml_decoder->get_model_params().is_cacheless_attn &&
        (GgmlOvDecoder::is_inp_tok(ggml_tensor, op) || GgmlOvDecoder::is_inp_pos(ggml_tensor, op) ||
         GgmlOvDecoder::is_kv_idx(ggml_tensor, op))) {
        // IMROPE's inp_pos holds one plane per t/h/w/e, each as long as the graph has tokens; take the row of each plane.
        const int n_planes = GgmlOvDecoder::is_inp_pos(ggml_tensor, op) ? GgmlOvDecoder::get_inp_pos_n_planes(op) : 1;
        const int64_t n_rows = ggml_tensor->ne[0] / n_planes;
        const size_t element_size = ggml_type_size(ggml_tensor->type);
        ov::Tensor input_tensor(GgmlOvDecoder::get_ov_type(ggml_tensor), ov::Shape{1, 1, 1, (size_t) n_planes});
        for (int p = 0; p < n_planes; p++) {
            std::memcpy(static_cast<char *>(input_tensor.data()) + p * element_size,
                        static_cast<const char *>(ggml_tensor->data) + (p * n_rows + row) * element_size, element_size);
        }
        return input_tensor;
    }

    if (!ggml_decoder->get_model_params().is_cacheless_attn && GgmlOvDecoder::is_output_idx(ggml_tensor, op)) {
        // The decode model computes the outputs of its one token. out_ids is empty when the graph has no output, so it
        // is not read.
        ov::Tensor input_tensor(GgmlOvDecoder::get_ov_type(ggml_tensor), ov::Shape{1, 1, 1, 1});
        *input_tensor.data<int32_t>() = 0;
        return input_tensor;
    }

    if ((GgmlOvDecoder::is_inp_scale_rows(ggml_tensor, op) || GgmlOvDecoder::is_inp_attn_scale(ggml_tensor, op)) &&
        ggml_nelements(ggml_tensor) > 1) {
        // One scale per token of the graph.
        ov::Tensor input_tensor(ov::element::f32, ov::Shape{1, 1, 1, 1});
        *input_tensor.data<float>() = static_cast<const float *>(ggml_tensor->data)[row];
        return input_tensor;
    }

    if (!ggml_decoder->get_model_params().is_cacheless_attn &&
        (GgmlOvDecoder::is_activation_input(ggml_tensor, op) || GgmlOvDecoder::is_inp_emb(ggml_tensor, op) ||
         ggml_decoder->has_inp_embd_leaf_use(ggml_tensor))) {
        const size_t n_embd = ggml_tensor->ne[0];
        const size_t element_size = ggml_type_size(ggml_tensor->type);
        ov::Tensor input_tensor(GgmlOvDecoder::get_ov_type(ggml_tensor), ov::Shape{1, 1, 1, n_embd});
        std::memcpy(input_tensor.data(),
                    static_cast<const char *>(ggml_tensor->data) + row * n_embd * element_size,
                    n_embd * element_size);
        return input_tensor;
    }

    if (GgmlOvDecoder::is_inp_mask(ggml_tensor, op)) {
        const size_t context_size = get_static_attention_size(ggml_decoder, param_name);
        if (ggml_decoder->get_compute_params().flat_kv_write_head >= 0) {
            return make_flat_kv_append_mask(ggml_tensor, static_cast<size_t>(row), 1, 1, context_size,
                                            static_cast<int64_t>(ggml_decoder->get_compute_params().flat_kv_write_head) +
                                                row);
        }
        const size_t cols = ggml_tensor->ne[0];
        if (ggml_tensor->type == GGML_TYPE_F16) {
            const auto * src = static_cast<const ggml_fp16_t *>(ggml_tensor->data) + row * cols;
            std::vector<ggml_fp16_t> padded_data =
                pad_input<ggml_fp16_t>(src, 1, cols, 1, context_size, GGML_FP32_TO_FP16(-INFINITY));
            ov::Tensor input_tensor(ov::element::f16, ov::Shape{1, 1, 1, context_size});
            std::memcpy(input_tensor.data(), padded_data.data(), padded_data.size() * sizeof(ggml_fp16_t));
            return input_tensor;
        }

        const auto * src = static_cast<const float *>(ggml_tensor->data) + row * cols;
        std::vector<float> padded_data = pad_input<float>(src, 1, cols, 1, context_size, -INFINITY);
        ov::Tensor input_tensor(ov::element::f32, ov::Shape{1, 1, 1, context_size});
        std::memcpy(input_tensor.data(), padded_data.data(), padded_data.size() * sizeof(float));
        return input_tensor;
    }

    return get_ov_input_tensor(ggml_decoder, param_name);
}

ov::Tensor get_ov_input_tensor_static_prefill(const std::shared_ptr<GgmlOvDecoder> & ggml_decoder,
                                              const std::string & param_name,
                                              int chunk_index) {
    if (auto flat_kv = try_make_flat_kv_slice_tensor(ggml_decoder, param_name)) {
        return *flat_kv;
    }
    // NPU prompt processing stage
    const size_t input_len = ggml_decoder->get_input_len();
    const size_t chunk_size = ggml_decoder->m_prefill_chunk_size;
    const size_t chunk_valid_size = std::min(chunk_size, input_len - chunk_index * chunk_size);
    const size_t chunk_pad_size = chunk_size - chunk_valid_size;

    if (param_name == "chunk_valid_len") {
        ov::Tensor input_tensor(ov::element::i64, ov::Shape{1});
        *input_tensor.data<int64_t>() = (int64_t) chunk_valid_size;
        return input_tensor;
    }
    if (param_name.rfind("ggml_hfa_past_", 0) == 0) {
        const std::string cache_name = param_name.substr(strlen("ggml_hfa_past_"));
        const ggml_tensor * kv_tensor = nullptr;
        for (const auto & [name, _] : ggml_decoder->get_model_inputs()) {
            if (name.substr(0, name.find('#')) == cache_name) {
                kv_tensor = ggml_decoder->get_input_ggml_tensor(name);
                break;
            }
        }
        if (kv_tensor == nullptr) {
            throw std::runtime_error("HFA past KV source not found for " + param_name);
        }
        const auto & info = ggml_decoder->get_model_extra_inputs().at(param_name);
        // Shape is [1, past, heads, head_size], or [1, heads, past, head_size] for head-major KV
        // ([1, heads, head_size, past] for transposed V).
        const bool head_major = ggml_openvino_npu_kv_head_major_enabled();
        const bool v_transposed = head_major && cache_name.rfind("cache_v_l", 0) == 0;
        const size_t past_capacity = v_transposed ? info.shape[3] : head_major ? info.shape[2] : info.shape[1];
        const size_t heads = head_major ? info.shape[1] : info.shape[2];
        const size_t head_size = v_transposed ? info.shape[2] : info.shape[3];
        const size_t row_bytes = heads * head_size * ggml_type_size(kv_tensor->type);
        if (static_cast<size_t>(kv_tensor->ne[0]) != heads * head_size || kv_tensor->nb[1] != row_bytes) {
            throw std::runtime_error("HFA past KV source shape is incompatible with " + param_name);
        }
        if (past_capacity <= static_cast<size_t>(kv_tensor->ne[1])) {
            // Zero-copy: the first past_capacity cache rows; HFA only reads the rows of the explicit history.
            return ov::Tensor(info.type, info.shape, kv_bind_ptr(kv_tensor->data, info.type, info.shape));
        }
        // Single-chunk prompt in a cache shorter than one chunk: history is empty, share one zero tensor.
        static std::mutex zeros_mutex;
        static std::map<std::string, ov::Tensor> zeros;
        std::lock_guard<std::mutex> lock(zeros_mutex);
        auto & zero = zeros[info.type.get_type_name() + info.shape.to_string()];
        if (!zero) {
            zero = ov::Tensor(info.type, info.shape);
            std::memset(zero.data(), 0, zero.get_byte_size());
        }
        return zero;
    }
    if (param_name == "ggml_hfa_mask") {
        const auto & info = ggml_decoder->get_model_extra_inputs().at(param_name);
        ov::Tensor input_tensor(info.type, info.shape);
        auto * data = static_cast<ggml_fp16_t *>(input_tensor.data());
        const size_t context_size = info.shape[3];
        const size_t past_capacity = context_size - chunk_size;
        const size_t history_size = std::min(static_cast<size_t>(chunk_index) * chunk_size, past_capacity);
        const auto neg_inf = GGML_FP32_TO_FP16(-INFINITY);
        const auto zero = GGML_FP32_TO_FP16(0.0f);
        std::fill(data, data + chunk_size * context_size, neg_inf);
        for (size_t row = 0; row < chunk_size; ++row) {
            std::fill(data + row * context_size, data + row * context_size + history_size, zero);
            for (size_t col = 0; col <= row; ++col) {
                data[row * context_size + past_capacity + col] = zero;
            }
        }
        return input_tensor;
    }
    if (const auto * node = ggml_decoder->get_host_gather_rows(param_name)) {
        return make_host_rows_tensor(node, chunk_index * chunk_size, chunk_valid_size, chunk_size);
    }
    if (chunk_index > 0 && param_name == "cache_rs_reset_len") {
        // The recurrent-state clear belongs to the start of the sequence. Re-applying it on every
        // chunk would wipe the state accumulated by the preceding chunks, so disable it (a zero
        // length makes translate_recurrent_cache_reset keep every slot) after the first chunk.
        ov::Tensor input_tensor(ov::element::i64, ov::Shape{1});
        *input_tensor.data<int64_t>() = 0;
        return input_tensor;
    }
    if (ggml_decoder->get_model_extra_inputs().count(param_name)) {
        return get_ov_input_tensor(ggml_decoder, param_name);
    }
    const auto * ggml_tensor = ggml_decoder->get_input_ggml_tensor(param_name);
    const auto * op = ggml_decoder->get_tensor_used_op_cached(ggml_tensor);

    if (GgmlOvDecoder::is_inp_tok_broadcast(ggml_tensor, op)) {
        return get_ov_input_tensor(ggml_decoder, param_name);
    }

    if (!ggml_decoder->get_model_params().is_cacheless_attn &&
        GgmlOvDecoder::is_inp_pos(ggml_tensor, op) && GgmlOvDecoder::get_inp_pos_n_planes(op) > 1) {
        // As in decode, the stacked position planes are spaced by the tensor's physical row count.
        // Pad each plane independently. Cacheless encoders bind the original tensor unchanged.
        const int n_planes = GgmlOvDecoder::get_inp_pos_n_planes(op);
        const size_t plane_len = ggml_tensor->ne[0] / n_planes;
        const size_t chunk_start = chunk_index * chunk_size;
        if (ggml_tensor->ne[0] % n_planes != 0 || chunk_start >= input_len || input_len > plane_len) {
            throw std::runtime_error("Invalid multi-plane position input for " + param_name);
        }
        const size_t element_size = ggml_type_size(ggml_tensor->type);
        ov::Shape input_shape = {1, 1, 1, (size_t) n_planes * chunk_size};
        ov::Tensor input_tensor(GgmlOvDecoder::get_ov_type(ggml_tensor), input_shape);
        for (int p = 0; p < n_planes; p++) {
            const char * src = static_cast<const char *>(ggml_tensor->data) + (p * plane_len + chunk_start) * element_size;
            char * dst = (char *) input_tensor.data() + p * chunk_size * element_size;
            std::memcpy(dst, src, chunk_valid_size * element_size);
            if (chunk_pad_size > 0) {
                if (ggml_tensor->type == GGML_TYPE_I32) {
                    int32_t last_value = *((const int32_t *) src + chunk_valid_size - 1);
                    int32_t * out = (int32_t *) dst;
                    std::fill(out + chunk_valid_size, out + chunk_size, last_value + 1);
                } else if (ggml_tensor->type == GGML_TYPE_I64) {
                    int64_t last_value = *((const int64_t *) src + chunk_valid_size - 1);
                    int64_t * out = (int64_t *) dst;
                    std::fill(out + chunk_valid_size, out + chunk_size, last_value + 1);
                } else {
                    throw std::runtime_error("Unexpected tensor type for " + param_name);
                }
            }
        }
        return input_tensor;
    }

    if (!ggml_decoder->get_model_params().is_cacheless_attn &&
        (GgmlOvDecoder::is_inp_tok(ggml_tensor, op) || GgmlOvDecoder::is_inp_pos(ggml_tensor, op) ||
         GgmlOvDecoder::is_kv_idx(ggml_tensor, op))) {
        ov::Shape input_shape = {1, 1, 1, chunk_size};
        ov::Tensor input_tensor(GgmlOvDecoder::get_ov_type(ggml_tensor), input_shape);
        // copy the chunk_index-th chunk from ggml_tensor
        size_t element_size = ggml_type_size(ggml_tensor->type);
        void * input_data = (char *) ggml_tensor->data + chunk_index * chunk_size * element_size;
        std::memcpy(input_tensor.data(), input_data, chunk_valid_size * element_size);
        // pad the rest with last_value + 1, so that kv's of padded positions are inserted
        // to the next row after the valids row in the kvcache
        if (chunk_pad_size > 0) {
            if (ggml_tensor->type == GGML_TYPE_I32) {
                int32_t last_value =
                    *((int32_t *) ggml_tensor->data + (chunk_index * chunk_size + chunk_valid_size - 1));
                int32_t pad_value = last_value + 1;
                if (GgmlOvDecoder::is_inp_tok(ggml_tensor, op) && op->src[0] != nullptr && op->src[0]->ne[1] > 0) {
                    pad_value = std::min<int32_t>(pad_value, static_cast<int32_t>(op->src[0]->ne[1] - 1));
                }
                int32_t * output_data = input_tensor.data<int32_t>();
                std::fill(output_data + chunk_valid_size, output_data + chunk_size, pad_value);
            } else if (ggml_tensor->type == GGML_TYPE_I64) {
                int64_t last_value =
                    *((int64_t *) ggml_tensor->data + (chunk_index * chunk_size + chunk_valid_size - 1));
                int64_t pad_value = last_value + 1;
                if (GgmlOvDecoder::is_inp_tok(ggml_tensor, op) && op->src[0] != nullptr && op->src[0]->ne[1] > 0) {
                    pad_value = std::min<int64_t>(pad_value, op->src[0]->ne[1] - 1);
                }
                int64_t * output_data = input_tensor.data<int64_t>();
                std::fill(output_data + chunk_valid_size, output_data + chunk_size, pad_value);
            } else {
                throw std::runtime_error("Unexpected tensor type for " + param_name);
            }
        }
        return input_tensor;
    }

    if (!ggml_decoder->get_model_params().is_cacheless_attn && GgmlOvDecoder::is_output_idx(ggml_tensor, op)) {
        size_t output_len = ggml_decoder->get_compute_params().output_len;
        ov::Shape input_shape = {1, 1, 1, output_len};
        ov::Tensor input_tensor(GgmlOvDecoder::get_ov_type(ggml_tensor), input_shape);
        if (ggml_tensor->ne[0] == 0) {
            *input_tensor.data<int32_t>() = 0;
        } else {
            auto * data_addr = input_tensor.data<int32_t>();
            for (size_t i = 0; i < output_len; i++) {
                data_addr[i] = ((int32_t *) ggml_tensor->data)[i] % chunk_size;
            }
        }
        return input_tensor;
    }

    const bool attn_scale = GgmlOvDecoder::is_inp_attn_scale(ggml_tensor, op);
    if (attn_scale || GgmlOvDecoder::is_inp_scale_rows(ggml_tensor, op)) {
        ov::Tensor input_tensor(ov::element::f32,
                                attn_scale ? ov::Shape{1, chunk_size, 1, 1} : ov::Shape{1, 1, chunk_size, 1});
        auto * dst = input_tensor.data<float>();
        const auto * src = static_cast<const float *>(ggml_tensor->data) + chunk_index * chunk_size;
        std::copy(src, src + chunk_valid_size, dst);
        std::fill(dst + chunk_valid_size, dst + chunk_size, 1.0f);
        return input_tensor;
    }

    if (!ggml_decoder->get_model_params().is_cacheless_attn &&
        (GgmlOvDecoder::is_activation_input(ggml_tensor, op) || GgmlOvDecoder::is_inp_emb(ggml_tensor, op) ||
         ggml_decoder->has_inp_embd_leaf_use(ggml_tensor))) {
        const size_t n_embd = ggml_tensor->ne[0];
        const size_t element_size = ggml_type_size(ggml_tensor->type);
        ov::Tensor input_tensor(GgmlOvDecoder::get_ov_type(ggml_tensor), ov::Shape{1, 1, chunk_size, n_embd});
        auto * dst = static_cast<char *>(input_tensor.data());
        const auto * src = static_cast<const char *>(ggml_tensor->data) + chunk_index * chunk_size * n_embd * element_size;
        const size_t valid_bytes = chunk_valid_size * n_embd * element_size;
        std::memcpy(dst, src, valid_bytes);
        if (chunk_pad_size > 0) {
            std::memset(dst + valid_bytes, 0, chunk_pad_size * n_embd * element_size);
        }
        return input_tensor;
    }

    if (GgmlOvDecoder::is_inp_mean(ggml_tensor, op)) {
        const size_t n_seqs = ggml_tensor->ne[1];
        const size_t src_stride = ggml_tensor->ne[0];
        const size_t copy_len = std::min<size_t>(chunk_valid_size, src_stride - chunk_index * chunk_size);
        ov::Tensor input_tensor(ov::element::f32, ov::Shape{1, 1, n_seqs, chunk_size});
        auto * dst = input_tensor.data<float>();
        std::fill(dst, dst + n_seqs * chunk_size, 0.0f);
        const auto * src = static_cast<const float *>(ggml_tensor->data) + chunk_index * chunk_size;
        for (size_t s = 0; s < n_seqs; s++) {
            std::memcpy(dst + s * chunk_size, src + s * src_stride, copy_len * sizeof(float));
        }
        return input_tensor;
    }

    if (GgmlOvDecoder::is_inp_mask(ggml_tensor, op)) {
        size_t cols = ggml_tensor->ne[0];
        size_t rows = ggml_tensor->ne[1];
        size_t chunk_valid_rows = std::min(chunk_size, rows - chunk_index * chunk_size);
        size_t context_size = get_static_attention_size(ggml_decoder, param_name);
        if (ggml_decoder->get_compute_params().flat_kv_write_head >= 0) {
            const size_t chunk_start = static_cast<size_t>(chunk_index) * chunk_size;
            return make_flat_kv_append_mask(ggml_tensor, chunk_start, chunk_valid_rows, chunk_size, context_size,
                                            static_cast<int64_t>(ggml_decoder->get_compute_params().flat_kv_write_head) +
                                                static_cast<int64_t>(chunk_start));
        }
        static const bool fast_mask = ggml_openvino_npu_fast_mask_enabled();
        if (ggml_tensor->type == GGML_TYPE_F16) {
            const auto * ggml_data =
                static_cast<const ggml_fp16_t *>(ggml_tensor->data) + chunk_index * chunk_size * cols;
            ov::Tensor input_tensor(ov::element::f16, ov::Shape{1, 1, chunk_size, context_size});
            if (fast_mask) {
                fill_prefill_mask<ggml_fp16_t>(static_cast<ggml_fp16_t *>(input_tensor.data()), ggml_data,
                                               chunk_valid_rows, cols, chunk_size, context_size,
                                               GGML_FP32_TO_FP16(-INFINITY), GGML_FP32_TO_FP16(0.0f));
                return input_tensor;
            }
            std::vector<ggml_fp16_t> padded_data = pad_input<ggml_fp16_t>(ggml_data, chunk_valid_rows, cols, chunk_size,
                                                                          context_size, GGML_FP32_TO_FP16(-INFINITY));
            set_zero_diagonal(padded_data, chunk_valid_rows, chunk_size, context_size, GGML_FP32_TO_FP16(0.0f));
            std::memcpy(input_tensor.data(), padded_data.data(), padded_data.size() * sizeof(ggml_fp16_t));
            return input_tensor;
        }

        const auto * ggml_data = static_cast<const float *>(ggml_tensor->data) + chunk_index * chunk_size * cols;
        ov::Tensor input_tensor(ov::element::f32, ov::Shape{1, 1, chunk_size, context_size});
        if (fast_mask) {
            fill_prefill_mask<float>(input_tensor.data<float>(), ggml_data, chunk_valid_rows, cols, chunk_size,
                                     context_size, -INFINITY, 0.0f);
            return input_tensor;
        }
        std::vector<float> padded_data =
            pad_input<float>(ggml_data, chunk_valid_rows, cols, chunk_size, context_size, -INFINITY);
        set_zero_diagonal(padded_data, chunk_valid_rows, chunk_size, context_size);
        auto * data_ptr = input_tensor.data<float>();
        std::copy(padded_data.begin(), padded_data.begin() + chunk_size * context_size, data_ptr);
        return input_tensor;
    }

    return get_ov_input_tensor(ggml_decoder, param_name);
}

// A graph with one ROPE on the NPU, which computes in f16: rotate with one MatMul, [x, x] * [high; low]. The coefficients are computed on the host, "low" holds what f16 loses of "high".
static bool try_standalone_rope(std::shared_ptr<ov::Model> & original,
                                const std::shared_ptr<GgmlOvDecoder> & decoder,
                                const ggml_tensor * node) {
    if (node->op != GGML_OP_ROPE || node->type != GGML_TYPE_F32 || decoder->get_ctx_size() > 0 ||
        (node->op_params[2] != GGML_ROPE_TYPE_NORMAL && node->op_params[2] != GGML_ROPE_TYPE_NEOX) ||
        ggml_openvino_rope_sincos() != ggml_openvino_rope_sincos_mode::HOST) {
        return false;
    }
    const bool neox = node->op_params[2] == GGML_ROPE_TYPE_NEOX;
    const size_t tokens = node->ne[2];
    const size_t dims = node->op_params[1];
    constexpr size_t max_weights = (8u << 20) / sizeof(float);
    if (!tokens || !dims || dims % 2 || dims > max_weights / 2 / dims / tokens) {
        return false;
    }
    auto model = original->clone();
    const auto params = model->get_parameters();
    for (const auto & param : params) {
        const auto & name = param->get_friendly_name();
        const auto * input = decoder->get_input_ggml_tensor(name);
        if (input && (input == node->src[1] || input == node->src[2])) {
            if (!ggml_is_contiguous(input) || ggml_openvino_buffer_is_remote(input)) {
                return false;
            }
            auto value = std::make_shared<ov::op::v0::Constant>(get_ov_input_tensor(decoder, name));
            param->output(0).replace(value->output(0));
            model->remove_parameter(param);
        }
    }
    if (model->get_parameters().size() != 1) {
        return false;
    }
    ov::pass::Manager manager;
    manager.register_pass<ov::pass::ConstantFolding>();
    manager.run_passes(model);
    for (const auto & operation : model->get_ordered_ops()) {
        auto sum = ov::as_type_ptr<ov::op::v1::Add>(operation);
        if (!sum) {
            continue;
        }
        auto first = ov::as_type_ptr<ov::op::v1::Multiply>(sum->get_input_node_shared_ptr(0));
        auto second = ov::as_type_ptr<ov::op::v1::Multiply>(sum->get_input_node_shared_ptr(1));
        if (!first || !second) {
            continue;
        }
        auto cosine = ov::as_type_ptr<ov::op::v0::Constant>(first->get_input_node_shared_ptr(1));
        auto sine = ov::as_type_ptr<ov::op::v0::Constant>(second->get_input_node_shared_ptr(1));
        if (!cosine || !sine || cosine->get_shape() != ov::Shape{1, tokens, 1, dims} ||
            sine->get_shape() != cosine->get_shape()) {
            continue;
        }
        const auto input = first->input_value(0);
        const auto & shape = input.get_partial_shape();
        if (shape.is_dynamic() || shape.size() != 4 || shape[1] != node->ne[2] || shape[3] != node->op_params[1] ||
            shape != sum->get_output_partial_shape(0)) {
            continue;
        }
        const auto cos_values = cosine->cast_vector<float>();
        const auto sin_values = sine->cast_vector<float>();
        const ov::Shape matrix_shape{1, tokens, 2 * dims, dims};
        std::vector<float> weights(ov::shape_size(matrix_shape), 0.0f);
        for (size_t token = 0; token < tokens; ++token) {
            for (size_t col = 0; col < dims; ++col) {
                const size_t index = token * dims + col;
                const size_t partner = neox ? (col + dims / 2) % dims : col ^ 1;
                auto set = [&](size_t row, float value) {
                    const size_t entry = (token * 2 * dims + row) * dims + col;
                    const float high = static_cast<float>(ov::float16(value));
                    weights[entry] = high;
                    weights[entry + dims * dims] = value - high;
                };
                set(col, cos_values[index]);
                set(partner, col < partner ? -sin_values[index] : sin_values[index]);
            }
        }
        auto coefficients = std::make_shared<ov::op::v0::Constant>(ov::element::f32, matrix_shape, weights);
        auto pair = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{input, input}, -1);
        auto rotation = std::make_shared<ov::op::v0::MatMul>(pair, coefficients);
        ov::replace_node(sum, rotation);
        original = std::move(model);
        return true;
    }
    return false;
}

enum ggml_status naive_compute(ggml_cgraph * cgraph,
                               ov::Core & core,
                               const std::string & device,
                               const ov::AnyMap & config,
                               ov_compiled_model_cache & cache) {
    std::unique_lock<std::mutex> compile_lock(cache.mutex);
    bool naive = true;
    auto model_weights = GgmlOvDecoder::create_weight_nodes(cgraph, naive);
    auto decoder = std::make_shared<GgmlOvDecoder>(cgraph, model_weights);
    decoder->device = device;
    auto input_model = std::make_shared<ov::frontend::ggml::InputModel>(decoder);
    auto model = ov::frontend::ggml::FrontEnd::convert(input_model, naive);
    const bool rope_dot =
        device == "NPU" && cgraph->n_nodes == 1 && try_standalone_rope(model, decoder, cgraph->nodes[0]);
    if (ggml_openvino_getenv_int("GGML_OPENVINO_DUMP_IR")) {
        ov::serialize(model, "IR_naive.xml");
    }

    std::shared_ptr<ov::InferRequest> infer_request;
    auto remote_context = ggml_openvino_get_remote_context(device);
    ov::AnyMap compile_config = config;
    if (cgraph->nodes[0]->op == GGML_OP_MUL_MAT) {
        // TODO ACCURACY hint triggers a bug in GPU plugin/driver on Lunar Lake. Remove once CVS-182166 is resolved
        compile_config[ov::hint::execution_mode.name()] = ov::hint::ExecutionMode::PERFORMANCE;
    } else {
        compile_config[ov::hint::execution_mode.name()] = ov::hint::ExecutionMode::ACCURACY;
    }
    if (remote_context.has_value()) {
        infer_request = std::make_shared<ov::InferRequest>(
            core.compile_model(model, remote_context.value(), compile_config).create_infer_request());
    } else {
        infer_request = std::make_shared<ov::InferRequest>(
            core.compile_model(model, device, compile_config).create_infer_request());
    }
    std::vector<std::string> input_names;
    std::vector<std::string> output_names;
    for (const auto & param : model->get_parameters()) {
        input_names.push_back(param->get_friendly_name());
    }
    for (const auto & result : model->get_results()) {
        output_names.push_back(result->get_friendly_name());
    }
    // Destroy the frontend graph under the compilation lock as well: it can
    // still own edges into the shared weight nodes.
    model.reset();
    input_model.reset();
    decoder->clear_model_weights();
    model_weights.clear();
    compile_lock.unlock();

    for (size_t i = 0; i < input_names.size(); i++) {
        const auto & param_name = input_names[i];
        auto input_tensor = get_ov_input_tensor(decoder, param_name);
        infer_request->set_input_tensor(i, input_tensor);
    }

    // Defer writeback until inference finishes because input and output buffers can overlap.
    infer_request->infer();
    if (rope_dot && ggml_openvino_getenv_int("GGML_OPENVINO_PROFILING")) {
        const auto devices = infer_request->get_compiled_model().get_property(ov::execution_devices);
        GGML_LOG_INFO("ggml-openvino: standalone RoPE host coefficients + residual MatMul completed on %s\n",
                      devices.empty() ? "unknown" : devices.front().c_str());
    }

    // Copy the results back in graph order. Every computed node is a model output here, and ggml-alloc gives the
    // memory of a node to a later node once nothing reads it (in whisper's conv graph both IM2COL results and
    // the final GELU share memory). Copied in name order, a dead intermediate overwrote the live result. A result
    // that is the view_src of later nodes (an in-place write) takes the position of the last of them.
    std::unordered_map<const ggml_tensor *, int> write_pos;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * node = cgraph->nodes[i];
        write_pos[node] = i;
        if (node->view_src != nullptr && !ggml_op_is_empty(node->op)) {
            write_pos[node->view_src] = i;
        }
    }
    const auto & model_outputs = decoder->get_model_outputs();
    std::vector<std::pair<int, size_t>> copy_order;
    copy_order.reserve(output_names.size());
    for (size_t i = 0; i < output_names.size(); i++) {
        int pos = -1;
        auto it = model_outputs.find(output_names[i]);
        if (it != model_outputs.end()) {
            auto pos_it = write_pos.find(it->second);
            if (pos_it != write_pos.end()) {
                pos = pos_it->second;
            }
        }
        copy_order.emplace_back(pos, i);
    }
    std::stable_sort(copy_order.begin(), copy_order.end());

    for (const auto & [pos, i] : copy_order) {
        auto output_tensor = infer_request->get_output_tensor(i);
        auto model_output_it = model_outputs.find(output_names[i]);
        if (model_output_it == model_outputs.end()) {
            // Debug-only output added via GGML_OPENVINO_DEBUG_NODE; nothing to copy into.
            if (debug_output_enabled()) {
                print_output_tensor_info(output_names[i], output_tensor, nullptr);
            }
            continue;
        }
        auto * ggml_tensor = model_output_it->second;
        if (ggml_openvino_buffer_is_remote(ggml_tensor)) {
            // GPU device memory, which the host cannot write directly
            ggml_backend_tensor_set(ggml_tensor, output_tensor.data(), 0, output_tensor.get_byte_size());
        } else {
            std::memcpy(ggml_tensor->data, output_tensor.data(), output_tensor.get_byte_size());
        }
    }
    return GGML_STATUS_SUCCESS;
}

namespace {

// Small host inputs and outputs go through backend-owned USM host tensors, so the GPU plugin has no per-call copies.
constexpr size_t k_io_staging_max_bytes = 4u << 20;

bool io_staging_enabled() {
    static const bool enabled =
        ggml_openvino_is_gpu() && ggml_openvino_get_remote_context(ggml_openvino_get_device_name()).has_value();
    return enabled;
}

// Told from the ggml side: asking an ov::Tensor if it is remote is slow (it throws for a host tensor).
bool is_host_input(const std::shared_ptr<GgmlOvDecoder> & ggml_decoder, const std::string & name) {
    if (ggml_decoder->get_model_extra_inputs().count(name) != 0) {
        return true;
    }
    if (ggml_decoder->get_flat_kv_slice(name).has_value()) {
        return false;
    }
    const auto * t = ggml_decoder->get_input_ggml_tensor(name);
    return t != nullptr && !ggml_openvino_buffer_is_remote(t) && !ggml_openvino_buffer_is_usm_host(t);
}

// Off until the OpenVINO GPU plugin is fixed: it writes out of bounds when a dynamic output it bound to USM host memory
// is later bound to plain host memory, which output staging does when the output count changes between calls.
constexpr bool k_stage_outputs = false;

bool stageable_size(const ov::Tensor & t) {
    return t.get_byte_size() > 0 && t.get_byte_size() <= k_io_staging_max_bytes;
}

// GGML_OPENVINO_GPU_HOST_GET_ROWS: the rows that the CPU backend looked up are an f32 input of row width x tokens,
// often above the staging limit (18 MiB for the per-layer rows of gemma-4-E2B at 512 tokens). The GPU plugin copies a
// plain host input into its own device buffer on every call (SyncInferRequest::prepare_input), and shares a USM host
// tensor without a copy. Staged at any size, these rows take one memcpy instead.
bool stageable_input(const std::shared_ptr<GgmlOvDecoder> & ggml_decoder,
                     const std::string & name,
                     const ov::Tensor & t) {
    static const bool host_get_rows = ggml_openvino_gpu_host_get_rows_enabled();
    if (host_get_rows && t.get_byte_size() > 0 && ggml_decoder->get_model_extra_inputs().count(name) == 0) {
        const auto * src = ggml_decoder->get_input_ggml_tensor(name);
        if (src != nullptr && src->op == GGML_OP_GET_ROWS) {
            return true;
        }
    }
    return stageable_size(t);
}

ov::Tensor & staging_for(const GgmlOvDecoder & decoder, GgmlOvDecoder::ov_port_binding & b, const ov::Tensor & like) {
    const size_t bytes = like.get_byte_size();
    if (!b.staging || b.staging_bytes < bytes || b.staging.get_element_type() != like.get_element_type()) {
        auto gpu_context = ggml_openvino_get_remote_context(decoder.device)->as<ov::intel_gpu::ocl::ClContext>();
        auto usm = gpu_context.create_usm_host_tensor(like.get_element_type(), like.get_shape());
        b.staging_ptr = usm.get();
        b.staging = usm;
        b.staging_bytes = bytes;
        b.staging_id = decoder.next_tensor_id();
    } else if (b.staging.get_shape() != like.get_shape()) {
        b.staging.set_shape(like.get_shape());
    }
    return b.staging;
}

// False when the port already holds this tensor (same id) with the same shape and type.
bool needs_bind(GgmlOvDecoder::ov_port_binding & b, const ov::Tensor & t, uint64_t id) {
    if (io_staging_enabled() && id != 0 && id == b.bound_id && t.get_element_type() == b.bound_type &&
        t.get_shape() == b.bound_shape) {
        return false;
    }
    b.bound_id = id;
    b.bound_shape = t.get_shape();
    b.bound_type = t.get_element_type();
    return true;
}

struct RecurrentRowPlan {
    struct Span {
        size_t source;
        size_t destination;
        size_t count;
    };

    static constexpr size_t scratch_row = std::numeric_limits<size_t>::max();
    std::vector<Span> sources;
    std::vector<Span> moves;
    std::vector<size_t> resets;
    std::optional<size_t> source_view;
    size_t destination;
    size_t count;
    size_t required_slots = 0;
    bool in_place_state = false;
    bool saves_cycle_row = false;

    RecurrentRowPlan(const std::vector<int64_t> & rows, size_t active, const std::vector<int64_t> & reset_rows) {
        OPENVINO_ASSERT(rows.size() % 2 == 0 && rows.size() / 2 >= active, "Invalid recurrent row map");
        count = active;
        destination = active > 0 ? static_cast<size_t>(rows[0]) : 0;
        std::vector<Span> pending;
        for (size_t i = 0; i < rows.size() / 2; ++i) {
            OPENVINO_ASSERT(rows[2 * i] >= 0 && rows[2 * i + 1] >= 0, "Invalid recurrent source or destination row");
            OPENVINO_ASSERT(i == 0 || rows[2 * i] > rows[2 * (i - 1)],
                            "Recurrent destinations must be ordered and unique");
            const auto dst = static_cast<size_t>(rows[2 * i]);
            const auto src = static_cast<size_t>(rows[2 * i + 1]);
            required_slots = std::max({required_slots, dst + 1, src + 1});
            if (i < count) {
                OPENVINO_ASSERT(dst == destination + i, "Active replay destinations must be contiguous");
                if (!sources.empty() && src == sources.back().source + sources.back().count) {
                    ++sources.back().count;
                } else {
                    sources.push_back({src, i, 1});
                }
            } else if (src != dst) {
                pending.push_back({src, dst, 1});
            }
        }
        if (sources.size() == 1) {
            const auto first = sources.front().source;
            if (std::none_of(pending.begin(), pending.end(), [&](const Span & move) {
                    return first <= move.destination && move.destination < first + count;
                })) {
                if (first + count <= destination || first >= destination + count) {
                    source_view = first;
                }
                in_place_state = first == destination;
            }
        }
        if (!pending.empty()) {
            schedule_moves(pending);
        }
        for (const auto reset : reset_rows) {
            OPENVINO_ASSERT(reset >= 0, "Invalid recurrent reset row");
            const auto row = static_cast<size_t>(reset);
            resets.push_back(row);
            required_slots = std::max(required_slots, row + 1);
        }
    }

private:
    void append_move(size_t source, size_t destination) {
        if (!moves.empty() && source != scratch_row && destination != scratch_row) {
            auto & previous = moves.back();
            if (previous.source != scratch_row && previous.destination != scratch_row &&
                source == previous.source + previous.count && destination == previous.destination + previous.count &&
                (source < previous.destination || destination < previous.source)) {
                ++previous.count;
                return;
            }
        }
        moves.push_back({source, destination, 1});
    }

    void schedule_moves(const std::vector<Span> & pending) {
        const size_t n = pending.size();
        std::vector<size_t> source_writer(n, n);
        std::vector<size_t> readers(n, 0);
        for (size_t i = 0; i < n; ++i) {
            const auto source = pending[i].source;
            auto writer = std::lower_bound(pending.begin(), pending.end(), source,
                                           [](const Span & move, size_t row) { return move.destination < row; });
            if (writer != pending.end() && writer->destination == source) {
                source_writer[i] = writer - pending.begin();
                ++readers[source_writer[i]];
            }
        }

        // Write a destination once all moves that read its old value have run.
        std::vector<size_t> ready;
        for (size_t i = 0; i < n; ++i) {
            if (readers[i] == 0) {
                ready.push_back(i);
            }
        }
        for (size_t i = 0; i < ready.size(); ++i) {
            const auto move = ready[i];
            append_move(pending[move].source, pending[move].destination);
            const auto writer = source_writer[move];
            if (writer != n && --readers[writer] == 0) {
                ready.push_back(writer);
            }
        }

        // Any remaining moves form cycles. Save one row to break each cycle.
        for (size_t i = 0; i < n; ++i) {
            if (readers[i] == 0) {
                continue;
            }
            saves_cycle_row = true;
            append_move(pending[i].destination, scratch_row);
            auto move = i;
            while (source_writer[move] != i) {
                append_move(pending[move].source, pending[move].destination);
                readers[move] = 0;
                move = source_writer[move];
            }
            append_move(scratch_row, pending[move].destination);
            readers[move] = 0;
        }
    }
};

RecurrentRowPlan make_ordinary_recurrent_row_plan(const GgmlOvDecoder & decoder, int64_t head, int64_t active) {
    const auto & params = decoder.get_compute_params();
    const auto * row_map = decoder.get_input_ggml_tensor("rs_active_rows");
    OPENVINO_ASSERT(row_map->type == GGML_TYPE_I32 && ggml_is_contiguous(row_map),
                    "Invalid recurrent row map type or layout");
    const auto * copy = static_cast<const int32_t *>(row_map->data);
    const auto count = ggml_nelements(row_map);
    OPENVINO_ASSERT(copy && head >= 0 && active >= 0 && active <= count, "Invalid recurrent row map");
    std::vector<int64_t> rows;
    if (active > 0) {
        rows.reserve(2 * count);
    }
    for (int64_t i = 0; i < count; ++i) {
        const auto dst = head + i;
        if (i < active || dst != copy[i]) {
            rows.push_back(dst);
            rows.push_back(copy[i]);
        }
    }
    std::vector<int64_t> resets;
    for (int64_t i = 0; i < params.cache_rs_reset_len; ++i) {
        resets.push_back(params.cache_rs_reset_idx + i);
    }
    return {rows, static_cast<size_t>(active), resets};
}

RecurrentRowPlan make_compact_bank_row_plan(const GgmlOvDecoder & decoder) {
    const auto & params = decoder.get_compute_params();
    if (params.replay) {
        const auto & replay = *params.replay;
        return {replay.row_pairs, replay.counts.size(), replay.reset_rows};
    }
    return make_ordinary_recurrent_row_plan(decoder, ov::frontend::ggml::compact_recurrent_slot_begin(decoder),
                                            params.s_copy_active_slot_len);
}

struct RecurrentRowInput {
    char * staged;
    const ggml_tensor * bank;
};

bool can_bind_remote_recurrent_rows(const ggml_tensor * bank, const std::string & device) {
    return ggml_openvino_buffer_is_remote(bank) && ggml_is_contiguous(bank) &&
           !ggml_openvino_getenv_int("GGML_OPENVINO_DISABLE_REMOTE_OUTPUTS") && ggml_openvino_get_cl_queue(device) &&
           ggml_openvino_get_clEnqueueMemcpyINTEL() && ggml_openvino_get_clEnqueueMemFillINTEL();
}

ov::Tensor bind_recurrent_bank_rows(const GgmlOvDecoder & decoder,
                                    GgmlOvDecoder::ov_port_binding & binding,
                                    const ggml_tensor * bank,
                                    const RecurrentRowPlan & plan,
                                    bool remote,
                                    std::optional<size_t> first) {
    OPENVINO_ASSERT(bank->data && bank->type == GGML_TYPE_F32 && ggml_is_contiguous(bank) &&
                        plan.required_slots <= static_cast<size_t>(bank->ne[1]),
                    "Invalid GGML bank for replay: ", bank->name);
    auto shape = GgmlOvDecoder::get_shape(bank);
    shape[2] = plan.count;
    void * target = remote && first ? static_cast<char *>(bank->data) + *first * bank->nb[1] : nullptr;
    if (!binding.staging || binding.staging.get_shape() != shape || binding.staging_ptr != target ||
        binding.staging.is<ov::RemoteTensor>() != remote) {
        if (remote) {
            auto context = ggml_openvino_get_remote_context(decoder.device)->as<ov::intel_gpu::ocl::ClContext>();
            binding.staging = target ? context.create_tensor(ov::element::f32, shape, target) :
                                       context.create_usm_device_tensor(ov::element::f32, shape);
        } else {
            binding.staging = ov::Tensor(ov::element::f32, shape);
        }
        binding.staging_ptr = target;
        binding.staging_id = decoder.next_tensor_id();
    }
    return binding.staging;
}

void prepare_host_recurrent_rows(const std::vector<std::pair<ggml_tensor *, ov::Tensor>> & outputs,
                                 const std::vector<RecurrentRowInput> & inputs,
                                 const RecurrentRowPlan & plan) {
    for (const auto & [bank, tensor] : outputs) {
        for (const auto row : plan.resets) {
            ggml_backend_tensor_memset(bank, 0, row * bank->nb[1], bank->nb[1]);
        }
    }
    for (const auto & [staged, bank] : inputs) {
        for (const auto & span : plan.sources) {
            ggml_backend_tensor_get(bank, staged + span.destination * bank->nb[1], span.source * bank->nb[1],
                                    span.count * bank->nb[1]);
        }
    }
    std::vector<char> staging, cycle;
    for (const auto & [bank, tensor] : outputs) {
        const auto bytes = bank->nb[1];
        for (const auto & move : plan.moves) {
            if (move.source == RecurrentRowPlan::scratch_row) {
                ggml_backend_tensor_set(bank, cycle.data(), move.destination * bytes, bytes);
            } else if (move.destination == RecurrentRowPlan::scratch_row) {
                cycle.resize(bytes);
                ggml_backend_tensor_get(bank, cycle.data(), move.source * bytes, bytes);
            } else {
                const size_t size = move.count * bytes;
                staging.resize(size);
                ggml_backend_tensor_get(bank, staging.data(), move.source * bytes, size);
                ggml_backend_tensor_set(bank, staging.data(), move.destination * bytes, size);
            }
        }
    }
}

void check_recurrent_enqueue(cl_command_queue queue, cl_int status) {
    if (status != CL_SUCCESS) {
        clFinish(queue);
        OPENVINO_THROW("Recurrent bank update failed with OpenCL error ", status);
    }
}

char * recurrent_move_scratch(GgmlOvDecoder & decoder,
                              const std::vector<const ggml_tensor *> & banks,
                              const RecurrentRowPlan & plan,
                              const char * key) {
    if (!plan.saves_cycle_row) {
        return nullptr;
    }
    size_t bytes = 0;
    for (const auto * bank : banks) {
        bytes = std::max(bytes, bank->nb[1]);
    }
    auto & scratch = decoder.runtime_output_scratch[key];
    if (!scratch || scratch.get_byte_size() < bytes) {
        auto context = ggml_openvino_get_remote_context(decoder.device)->as<ov::intel_gpu::ocl::ClContext>();
        scratch = context.create_usm_device_tensor(ov::element::u8, {bytes});
    }
    auto tensor = scratch.as<ov::intel_gpu::ocl::USMTensor>();
    return static_cast<char *>(tensor.get());
}

void prepare_recurrent_bank_rows(const std::vector<const ggml_tensor *> & banks,
                                 const std::vector<RecurrentRowInput> & inputs,
                                 const RecurrentRowPlan & plan,
                                 char * move_scratch,
                                 const std::string & device) {
    if (plan.resets.empty() && inputs.empty() && plan.moves.empty()) {
        return;
    }
    const auto queue = ggml_openvino_get_cl_queue(device);
    const auto fill = ggml_openvino_get_clEnqueueMemFillINTEL();
    const auto copy = ggml_openvino_get_clEnqueueMemcpyINTEL();
    OPENVINO_ASSERT(queue && fill && copy, "Recurrent bank preparation requires OpenCL USM");
    const float zero = 0.0f;
    if (!plan.resets.empty()) {
        for (const auto * bank : banks) {
            auto * data = static_cast<char *>(bank->data);
            const size_t bytes = bank->nb[1];
            for (const auto row : plan.resets) {
                check_recurrent_enqueue(
                    queue, fill(queue, data + row * bytes, &zero, sizeof(zero), bytes, 0, nullptr, nullptr));
            }
        }
    }
    for (const auto & [staged, bank] : inputs) {
        const auto * source = static_cast<const char *>(bank->data);
        const size_t bytes = bank->nb[1];
        for (const auto & span : plan.sources) {
            check_recurrent_enqueue(queue, copy(queue, CL_FALSE, staged + span.destination * bytes,
                                                source + span.source * bytes, span.count * bytes, 0, nullptr, nullptr));
        }
    }
    if (!plan.moves.empty()) {
        for (const auto * bank : banks) {
            auto * data = static_cast<char *>(bank->data);
            const size_t bytes = bank->nb[1];
            for (const auto & move : plan.moves) {
                auto * source =
                    move.source == RecurrentRowPlan::scratch_row ? move_scratch : data + move.source * bytes;
                auto * target =
                    move.destination == RecurrentRowPlan::scratch_row ? move_scratch : data + move.destination * bytes;
                check_recurrent_enqueue(queue,
                                        copy(queue, CL_FALSE, target, source, move.count * bytes, 0, nullptr, nullptr));
            }
        }
    }
}

}  // namespace

static bool reads_openvino_weights(const ggml_cgraph * cgraph);

// A graph of only GET_ROWS from weight tables in host memory: the token embedding when the first layers run on the CPU.
// The naive path would convert and compile the whole table again on every call, so the rows are looked up here.
static bool is_host_get_rows_graph(const ggml_cgraph * cgraph) {
    int n_get_rows = 0;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_NONE) {
            continue;
        }
        const ggml_tensor * table = node->src[0];
        const ggml_tensor * ids = node->op == GGML_OP_GET_ROWS ? node->src[1] : nullptr;
        if (ids == nullptr || table->view_src != nullptr || table->buffer == nullptr ||
            table->buffer->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS || !ggml_backend_buffer_is_host(table->buffer) ||
            ggml_backend_buffer_is_openvino(table->buffer) ||
            (table->type != GGML_TYPE_F32 && ggml_get_type_traits(table->type)->to_float == nullptr) ||
            table->ne[2] != 1 || table->ne[3] != 1 || ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids) ||
            ggml_nelements(ids) != ids->ne[0] || node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node)) {
            return false;
        }
        n_get_rows++;
    }
    return n_get_rows > 0;
}

static void host_get_rows_compute(const ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_NONE) {
            continue;
        }
        const ggml_tensor * table = node->src[0];
        const int64_t row = table->ne[0];
        std::vector<int32_t> ids(node->src[1]->ne[0]);
        ggml_backend_tensor_get(node->src[1], ids.data(), 0, ids.size() * sizeof(int32_t));
        std::vector<float> rows(ids.size() * row);
        const auto to_float = ggml_get_type_traits(table->type)->to_float;
        for (size_t r = 0; r < ids.size(); r++) {
            const char * src = static_cast<const char *>(table->data) + ids[r] * table->nb[1];
            if (table->type == GGML_TYPE_F32) {
                std::memcpy(rows.data() + r * row, src, row * sizeof(float));
            } else {
                to_float(src, rows.data() + r * row, row);
            }
        }
        ggml_backend_tensor_set(node, rows.data(), 0, rows.size() * sizeof(float));
    }
}

// One part of a model that is split between backends: another backend computes an input, or most of a weight buffer belongs to the other parts.
static bool is_split_part(const ggml_cgraph * cgraph, const graph_key & key) {
    if (std::any_of(key.input_srcs.begin(), key.input_srcs.end(),
                    [](const std::string & src) { return src.compare(0, 12, "split_input_") == 0; })) {
        return true;
    }
    std::unordered_set<const ggml_tensor *> weights;
    std::unordered_map<ggml_backend_buffer_t, size_t> used;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        for (const ggml_tensor * src : cgraph->nodes[i]->src) {
            const ggml_tensor * root = src != nullptr && src->view_src != nullptr ? src->view_src : src;
            if (root != nullptr && root->buffer != nullptr &&
                root->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                ggml_backend_buffer_is_openvino(root->buffer) && weights.insert(root).second) {
                used[root->buffer] += ggml_backend_buffer_get_alloc_size(root->buffer, root);
            }
        }
    }
    return std::any_of(used.begin(), used.end(),
                       [](const auto & u) { return u.second < ggml_backend_buffer_get_size(u.first) / 2; });
}

struct graph_profile {
    ov_runtime_context & context;
    const char * mode;
    const char * phase;
    const bool enabled = ggml_openvino_getenv_int("GGML_OPENVINO_PROFILING") != 0;
    size_t callback = 0;
    bool complete = false;
    size_t compile_calls = 0;
    size_t import_calls = 0;
    size_t export_calls = 0;

    graph_profile(ov_runtime_context & context,
                  const char * mode,
                  const char * phase,
                  const ov_static_variant_key * key = nullptr) :
        context(context),
        mode(mode),
        phase(phase) {
        if (enabled) {
            if (context.profile_instance == 0) {
                static std::atomic<size_t> instances{0};
                context.profile_instance = instances.fetch_add(1, std::memory_order_relaxed) + 1;
            }
            callback = ++context.profile_callback;
            event("begin", key);
        }
    }

    ~graph_profile() {
        if (enabled && !complete) {
            event("aborted");
        }
    }

    void event(const char * action,
               const ov_static_variant_key * key = nullptr,
               ov::InferRequest * request = nullptr,
               int64_t binding_us = -1) const {
        if (!enabled) {
            return;
        }
        char variant[80] = "NA";
        if (key) {
            snprintf(variant, sizeof(variant), "%s:%d:%d:%d", key->prefill ? "prefill" : "decode", key->attention_size,
                     key->attention_size_swa, key->output_len);
        }
        std::string devices;
        if (request) {
            try {
                for (const auto & device : request->get_compiled_model().get_property(ov::execution_devices)) {
                    if (!devices.empty()) {
                        devices += ',';
                    }
                    devices += device;
                }
            } catch (const std::exception &) {
                devices.clear();
            }
        }
        char binding[32] = "NA";
        if (binding_us >= 0) {
            snprintf(binding, sizeof(binding), "%lld", static_cast<long long>(binding_us));
        }
        GGML_LOG_INFO(
            "ggml-openvino: profile instance=%zu callback=%zu mode=%s phase=%s device=%s variant=%s "
            "event=%s compile_calls=%zu import_calls=%zu export_calls=%zu execution=%s binding_us=%s\n",
            context.profile_instance, callback, mode, phase, context.device.c_str(), variant, action, compile_calls,
            import_calls, export_calls, devices.empty() ? "NA" : devices.c_str(), binding);
    }
};

enum ggml_status ov_graph_compute_dynamic(ggml_cgraph * cgraph, const std::shared_ptr<ov_runtime_context> & r_ctx) {
    auto & core = ov_singleton_core();
    const auto & config = ggml_openvino_get_compile_config();
    const auto & device = r_ctx->device;
    constexpr bool is_static = false;

    static const bool cache_disabled = ggml_openvino_getenv_int("GGML_OPENVINO_DISABLE_CACHE");

    auto start_time = ggml_time_us();

    if (is_host_get_rows_graph(cgraph)) {
        host_get_rows_compute(cgraph);
        return GGML_STATUS_SUCCESS;
    }

    // is_model_splitted is O(n_nodes^2) plus a create_weight_nodes scan and takes ~20 ms
    // on a Llama-1B decode graph. It is called once per graph_compute invocation but the
    // graph shape is identical across all decode steps, so memoize by graph_key: compute
    // graph_key first (a few hundred us), and if the same key is already in decoder_cache
    // we know the graph is not splitted (only not-splitted graphs get inserted there).
    const int64_t cache_key_start_time = ggml_time_us();
    const bool dynamic_vision = GgmlOvDecoder::is_dynamic_vision_graph(cgraph);
    graph_key key(cgraph, is_static, false, dynamic_vision);
    const int64_t cache_key_compute_time = ggml_time_us() - cache_key_start_time;
    int64_t cache_lookup_time = 0;
    bool key_seen = false;
    if (!cache_disabled) {
        const int64_t cache_lookup_start_time = ggml_time_us();
        std::lock_guard<std::mutex> map_lock(r_ctx->ctx_mutex);
        r_ctx->use_prompt_key_locked(key);
        key_seen = r_ctx->decoder_cache.find(key) != r_ctx->decoder_cache.end();
        cache_lookup_time += ggml_time_us() - cache_lookup_start_time;
    }

    const int64_t model_split_check_start_time = ggml_time_us();
    bool model_is_splitted = key_seen ? false : is_model_splitted(cgraph);
    const int64_t model_split_check_time = ggml_time_us() - model_split_check_start_time;

    if (ggml_openvino_model_cache_only() && (model_is_splitted || is_naive(cgraph, is_static))) {
        GGML_LOG_ERROR("ggml-openvino: cache-only mode requires a complete model graph\n");
        return GGML_STATUS_FAILED;
    }
    if (is_naive(cgraph, is_static)) {
        if (!model_is_splitted) {
            // naive_compute compiles from the host weights on every call, so they must stay in host memory
            if (ggml_openvino_release_weights_enabled() && reads_openvino_weights(cgraph)) {
                ggml_openvino_keep_weight_buffers();
            }
            return naive_compute(cgraph, core, device, config, *r_ctx->compiled_cache);
        }
    }

    std::shared_ptr<GgmlOvDecoder> ggml_decoder;
    std::shared_ptr<ov::InferRequest> infer_request;
    ModelParams m_params;
    ComputeParams c_params;
    const int64_t graph_param_compute_start_time = ggml_time_us();
    std::tie(m_params, c_params) = GgmlOvDecoder::compute_llm_params(cgraph, is_static, dynamic_vision);
    const int64_t graph_param_compute_time = ggml_time_us() - graph_param_compute_start_time;
    graph_profile profile(*r_ctx, "dynamic",
                          m_params.is_cacheless_attn || c_params.input_len > 1 ? "prefill" :
                          c_params.input_len == 1                              ? "decode" :
                                                                                 "NA");

    const bool cache_enabled = !model_is_splitted && !cache_disabled;
    const bool stateful_recurrent = r_ctx->stateful && m_params.state_size >= 0;
    const bool stateful_kv_only = r_ctx->stateful && !stateful_recurrent;
    if (r_ctx->stateful &&
        (m_params.n_seq > 1 || c_params.n_seq_active > 1 || m_params.n_rs_slots > 1 || m_params.has_rs_rollback)) {
        GGML_LOG_ERROR("OpenVINO stateful execution requires a single slot without recurrent rollback. Use -np 1.\n");
        return GGML_STATUS_FAILED;
    }
    if (stateful_recurrent && !cache_enabled) {
        GGML_LOG_ERROR("OpenVINO recurrent stateful execution requires an unsplit graph with model caching enabled.\n");
        return GGML_STATUS_FAILED;
    }
    bool cache_hit = false;

    int64_t decoder_end_time;
    int64_t conversion_end_time;
    int64_t compile_end_time;
    int64_t infer_end_time;

    {
        std::shared_ptr<decoder_runtime_ctx> entry;
        ModelParams old_m_params;
        bool reconvert = false;

        const int64_t cache_lookup_start_time = ggml_time_us();
        if (cache_enabled) {
            std::lock_guard<std::mutex> map_lock(r_ctx->ctx_mutex);
            entry = r_ctx->find_locked(key);
            cache_hit = entry != nullptr;
            if (!cache_hit) {
                if (r_ctx->stateful) {
                    r_ctx->clear_caches_locked();
                }
                entry = r_ctx->add_locked(key, is_static);
            }
        } else {
            auto mutex = std::make_shared<std::mutex>();
            entry = std::make_shared<decoder_runtime_ctx>(mutex);
            cache_hit = false;
        }
        cache_lookup_time += ggml_time_us() - cache_lookup_start_time;

        std::lock_guard<std::mutex> lock(*(entry->mutex));
        cache_hit = cache_hit && entry->ptr && entry->infer_request;

        if (cache_hit) {
            ggml_decoder = entry->ptr;
            // The graph key holds the output set, so a hit always has the outputs the compiled model was built with.
            old_m_params = ggml_decoder->get_model_params();
            if (!ggml_decoder->is_splited_model()) {
                cache_hit = old_m_params.can_reuse_dynamically(m_params);
            }
            // A model converted from a one-token graph may have the token dim in the wrong place for more tokens
            // (GLM-4.7-Flash -fa off: a warm-up decode, then a prompt). Convert again; that model also runs decode.
            if (cache_hit && !ggml_decoder->can_run_tokens(c_params.input_len)) {
                cache_hit = false;
                reconvert = true;
            }
            if (cache_hit && entry->fixed_tokens != 0 && entry->fixed_tokens != key.split_tokens) {
                cache_hit = false;
                reconvert = true;
            }
        }

        auto & ov_input_names = entry->input_names;
        auto & ov_output_names = entry->output_names;

        if (cache_hit) {
            profile.event("instance_hit");
            ggml_decoder->set_compute_params(c_params);
            ggml_decoder->set_model_params(m_params);
            if (old_m_params.kv_buffer_changed(m_params) || !ggml_decoder->is_bound_to(cgraph)) {
                ggml_decoder->update_io(cgraph);
            }
            ggml_decoder->add_extra_inputs();
            infer_request = entry->infer_request;

            if (stateful_kv_only) {
                const auto * inp_pos = get_inp_pos_tensor(cgraph);
                int32_t * pos_data = (int32_t *) inp_pos->data;
                auto pos_shape = GgmlOvDecoder::get_shape(inp_pos);
                if (pos_data[0] == 0) {
                    infer_request->reset_state();
                    r_ctx->stateful_kv_size = pos_shape[3];
                } else if (r_ctx->stateful_kv_size == static_cast<size_t>(pos_data[0])) {
                    r_ctx->stateful_kv_size += pos_shape[3];
                } else {
                    const size_t pos_begin = static_cast<size_t>(pos_data[0]);
                    const bool refill = pos_begin > r_ctx->stateful_kv_size;

                    // A refill seeds the state from ggml's KV cache, so it needs that cache to be a
                    // plain prefix: cell i must hold position i. An SWA layer keeps only the last
                    // n_swa positions, so once a position leaves the window ggml drops it and the
                    // remaining cells shift - cell i stops holding position i. While every position
                    // is still inside the window nothing has been dropped and the refill is sound.
                    if (refill && !ggml_decoder->get_model_params().swa_layers.empty()) {
                        const int n_swa = ggml_decoder->get_compute_params().swa_window;
                        if (n_swa < 0 || static_cast<size_t>(n_swa) < pos_begin) {
                            GGML_LOG_ERROR(
                                "GGML OpenVINO backend stateful inference failed: cannot resume at position %zu from a "
                                "state that holds %zu tokens, because the sliding-window layers keep only the last %d "
                                "positions. Run without GGML_OPENVINO_STATEFUL_EXECUTION.\n",
                                pos_begin, r_ctx->stateful_kv_size, n_swa);
                            return GGML_STATUS_FAILED;
                        }
                    }

                    const bool relayout_enabled = !ggml_openvino_getenv_int("GGML_OPENVINO_DISABLE_KV_STATE_RELAYOUT");

                    auto states = infer_request->query_state();
                    for (auto state : states) {
                        auto state_tensor = state.get_state();
                        auto state_tensor_shape = state_tensor.get_shape();

                        std::string state_name;
                        if (auto it = r_ctx->kv_state_input_name_map.find(state.get_name());
                            it != r_ctx->kv_state_input_name_map.end()) {
                            state_name = it->second;
                        }

                        // Which axis holds the sequence: pass::KVStateSeqAxis moves it from dim 1
                        // to dim 2. The head count is still needed below, because only a 1-head
                        // state stays byte-compatible with ggml's cache buffer. gemma-4 12B mixes
                        // 1-head full layers with 8-head sliding layers, so it is per state.
                        int n_heads_kv = ggml_decoder->get_model_params().n_heads_kv;
                        if (auto layer = extract_layer_from_name(state_name); layer.has_value()) {
                            n_heads_kv = ggml_decoder->get_n_heads_kv_for_layer(layer.value());
                        }
                        const bool relayout_this_state = relayout_enabled;
                        const size_t seq_axis = relayout_this_state ? 2 : 1;
                        const size_t head_axis = seq_axis == 2 ? 1 : 2;

                        if (refill) {
                            if (state_name.empty()) {
                                GGML_LOG_ERROR(
                                    "GGML OpenVINO backend stateful inference failed: no input found for the state\n");
                                return GGML_STATUS_FAILED;
                            }
                            auto kv_tensor = get_ov_input_tensor(ggml_decoder, state_name);
                            if (relayout_this_state && n_heads_kv != 1) {
                                // several heads with seq on dim 2: not the same bytes as ggml's
                                // buffer, so the rows have to be copied into the new order
                                state_tensor = kv_rows_to_seq_axis_2(kv_tensor, (size_t) n_heads_kv);
                            } else {
                                ov::Shape refill_shape(4);
                                refill_shape[0] = state_tensor_shape[0];
                                refill_shape[seq_axis] = kv_tensor.get_shape()[2];
                                refill_shape[head_axis] = state_tensor_shape[head_axis];
                                refill_shape[3] = state_tensor_shape[3];
                                kv_tensor.set_shape(refill_shape);
                                state_tensor = kv_tensor;
                            }
                            state_tensor_shape = state_tensor.get_shape();
                        }
                        // Only ever shrink to a prefix the source really has. Slicing past it used to
                        // surface as a bare ov::Exception from the ROI constructor.
                        if (state_tensor_shape[seq_axis] < pos_begin) {
                            GGML_LOG_ERROR(
                                "GGML OpenVINO backend stateful inference failed: state '%s' holds %zu tokens on axis "
                                "%zu, cannot resume at position %zu\n",
                                state.get_name().c_str(), state_tensor_shape[seq_axis], seq_axis, pos_begin);
                            return GGML_STATUS_FAILED;
                        }
                        ov::Coordinate begin = {0, 0, 0, 0};
                        ov::Coordinate end(state_tensor_shape.begin(), state_tensor_shape.end());
                        end[seq_axis] = pos_begin;
                        ov::Tensor new_state_tensor(state_tensor, begin, end);
                        state.set_state(new_state_tensor);
                    }
                    r_ctx->stateful_kv_size = pos_begin + pos_shape[3];
                }
            }

            decoder_end_time = ggml_time_us();
            conversion_end_time = decoder_end_time;
            compile_end_time = decoder_end_time;
        } else {
            // Compilation can mutate shared weight nodes, so serialize cold paths.
            // The lock is released before binding tensors or running inference.
            auto shared_cache = r_ctx->compiled_cache;
            std::unique_lock<std::mutex> compile_lock(shared_cache->mutex);
            ov_input_names.clear();
            ov_output_names.clear();
            if (reconvert) {
                // release the one-token model before compiling, so the device does not hold two copies of the weights
                shared_cache->graphs.erase(entry->shared_key);
                entry->ptr.reset();
                entry->infer_request.reset();
            }
            auto weight_names = get_weight_names(cgraph);
            ggml_decoder = std::make_shared<GgmlOvDecoder>(cgraph, m_params, c_params, weight_names,
                                                          is_static, r_ctx->stateful, model_is_splitted);
            ggml_decoder->device = device;
            const std::string model_cache_dir = ggml_openvino_model_cache_dir();
            const std::string exact_key = cache_enabled ? compiled_graph_key(cgraph, *ggml_decoder, device) : "";
            uint64_t model_fp = 0;
            uint64_t exact_fp = 0;
            std::string blob_path, manifest_path;
            if (!model_cache_dir.empty() && !model_is_splitted) {
                uint64_t extra_cfg =
                    ggml_openvino_model_cache_extra_cfg(r_ctx->stateful, stateful_recurrent);
                if (ggml_decoder->get_compute_params().replay) {
                    extra_cfg = extra_cfg * 131 + 1;
                } else if (ov::frontend::ggml::compact_recurrent_slot_begin(*ggml_decoder) >= 0) {
                    extra_cfg = extra_cfg * 131 + 2;
                }
                model_fp =
                    ggml_openvino_model_fingerprint(cgraph, device, /*fa=*/true, m_params.rope_params, 16, extra_cfg,
                                                    dynamic_graph_signature(cgraph, *ggml_decoder, m_params));
                exact_fp =
                    ggml_openvino_model_fingerprint(cgraph, device, /*fa=*/true, m_params.rope_params, 16, extra_cfg,
                                                    compiled_graph_key(cgraph, *ggml_decoder, device, 0, true));
                blob_path = ggml_openvino_model_cache_blob_path(model_cache_dir, model_fp);
                manifest_path = ggml_openvino_model_cache_manifest_path(model_cache_dir, model_fp);
            }
            std::string shared_key =
                cache_enabled ? (model_fp ? "dynamic:" + std::to_string(model_fp) : exact_key) : "";
            ov::CompiledModel shared_model;
            bool imported = false;
            bool reused_shared_model = false;
            auto shared_it = shared_cache->graphs.find(shared_key);
            if (!shared_key.empty() && shared_it != shared_cache->graphs.end() &&
                (model_fp == 0 || compiled_model_matches_graph(shared_it->second.decode, shared_it->second.input_names,
                                                               shared_it->second.output_names, *ggml_decoder))) {
                shared_model = shared_it->second.decode;
                infer_request = std::make_shared<ov::InferRequest>(shared_model.create_infer_request());
                ov_input_names = shared_it->second.input_names;
                ov_output_names = shared_it->second.output_names;
                imported = true;
                reused_shared_model = true;
                GGML_LOG_DEBUG("ggml-openvino: shared compiled model HIT (dynamic)\n");
            } else if (model_fp && shared_it != shared_cache->graphs.end()) {
                shared_key = exact_key;
                shared_it = shared_cache->graphs.find(shared_key);
                if (shared_it != shared_cache->graphs.end()) {
                    shared_model = shared_it->second.decode;
                    infer_request = std::make_shared<ov::InferRequest>(shared_model.create_infer_request());
                    ov_input_names = shared_it->second.input_names;
                    ov_output_names = shared_it->second.output_names;
                    imported = true;
                    reused_shared_model = true;
                }
                model_fp = exact_fp;
                blob_path = ggml_openvino_model_cache_blob_path(model_cache_dir, model_fp);
                manifest_path = ggml_openvino_model_cache_manifest_path(model_cache_dir, model_fp);
            }
            entry->infer_request.reset();

            // Import standalone blobs with weights before graph conversion and compilation.
            // Split models use the plugin cache instead. The decoder still maps graph I/O.
            ov::AnyMap mc_config = config;
            if (!model_cache_dir.empty()) {
                mc_config.erase("CACHE_DIR");
                mc_config[ov::cache_mode.name()] = ov::CacheMode::OPTIMIZE_SPEED;
            }
            if (!imported && !model_cache_dir.empty() && !model_is_splitted) {
                const uint64_t preferred_fp = model_fp;
                bool dynamic_incompatible = preferred_fp == exact_fp;
                for (int candidate = 0; candidate < 2; ++candidate) {
                    if (imported || (candidate == 1 && preferred_fp == exact_fp)) {
                        break;
                    }
                    const uint64_t candidate_fp = candidate == 0 ? preferred_fp : exact_fp;
                    const std::string candidate_blob =
                        ggml_openvino_model_cache_blob_path(model_cache_dir, candidate_fp);
                    const std::string candidate_manifest =
                        ggml_openvino_model_cache_manifest_path(model_cache_dir, candidate_fp);
                    std::vector<std::string> saved_inputs, saved_outputs;
                    if (!std::ifstream(candidate_blob, std::ios::binary).is_open() ||
                        !ggml_openvino_model_cache_verify_manifest(candidate_manifest, cgraph, candidate_fp,
                                                                   saved_inputs, saved_outputs)) {
                        continue;
                    }
                    const int64_t import_start = ggml_time_us();
                    try {
                        // Import from a memory-mapped tensor instead of a stream: a stream import reads the whole
                        // blob into a heap buffer while the plugin builds its own copy of the weights.
                        const ov::Tensor blob = ov::read_tensor_data(candidate_blob);
                        ov::CompiledModel cm;
                        auto remote_context = ggml_openvino_get_remote_context(device);
                        ++profile.import_calls;
                        if (remote_context.has_value()) {
                            cm = core.import_model(blob, remote_context.value(), mc_config);
                        } else {
                            cm = core.import_model(blob, device, mc_config);
                        }
                        // CPU serialization can rename Results that share a name with a Parameter.
                        if (!saved_inputs.empty() || !saved_outputs.empty()) {
                            ov_input_names = std::move(saved_inputs);
                            ov_output_names = std::move(saved_outputs);
                        } else {
                            for (const auto & p : cm.inputs()) {
                                ov_input_names.push_back(p.get_node()->get_friendly_name());
                            }
                            for (const auto & o : cm.outputs()) {
                                ov_output_names.push_back(o.get_node()->get_friendly_name());
                            }
                        }
                        if (!compiled_model_matches_graph(cm, ov_input_names, ov_output_names, *ggml_decoder)) {
                            profile.event("import_incompatible");
                            dynamic_incompatible |= candidate == 0;
                            ov_input_names.clear();
                            ov_output_names.clear();
                            continue;
                        }
                        infer_request = std::make_shared<ov::InferRequest>(cm.create_infer_request());
                        shared_model = cm;
                        entry->ptr = ggml_decoder;
                        imported = true;
                        model_fp = candidate_fp;
                        blob_path = candidate_blob;
                        manifest_path = candidate_manifest;
                        if (candidate_fp == exact_fp) {
                            shared_key = exact_key;
                            shared_it = shared_cache->graphs.find(shared_key);
                        }
                        if (ggml_openvino_getenv_int("GGML_OPENVINO_PROFILING")) {
                            GGML_LOG_INFO("  - Model cache import time: %.3f ms \n",
                                          (ggml_time_us() - import_start) / 1000.0);
                        }
                        GGML_LOG_INFO("ggml-openvino: model cache HIT %s\n", candidate_blob.c_str());
                    } catch (const std::exception & e) {
                        profile.event("import_failed");
                        GGML_LOG_WARN("ggml-openvino: model cache import failed: %s\n", e.what());
                        dynamic_incompatible |= candidate == 0;
                        imported = false;
                        ov_input_names.clear();
                        ov_output_names.clear();
                        infer_request.reset();
                        shared_model = {};
                    }
                }
                if (!imported && dynamic_incompatible) {
                    model_fp = exact_fp;
                    shared_key = exact_key;
                    shared_it = shared_cache->graphs.find(shared_key);
                    blob_path = ggml_openvino_model_cache_blob_path(model_cache_dir, model_fp);
                    manifest_path = ggml_openvino_model_cache_manifest_path(model_cache_dir, model_fp);
                }
            }

            std::shared_ptr<ov::Model> model;
            // No blob is ever written for these (see ggml_openvino_cpu_blob_importable). MXFP4 does not use GatherMatmul.
            const auto is_gather_matmul_moe = [](const ggml_tensor * n) {
                return n->op == GGML_OP_MUL_MAT_ID && n->src[0]->type != GGML_TYPE_MXFP4;
            };
            const bool never_cached = !imported && device == "CPU" &&
                                      std::any_of(cgraph->nodes, cgraph->nodes + cgraph->n_nodes, is_gather_matmul_moe);
            if (!imported && ggml_openvino_model_cache_only()) {
                // The generic advice to run once without cache-only cannot help here.
                if (never_cached) {
                    GGML_LOG_ERROR(
                        "ggml-openvino: GGML_OPENVINO_COMPILED_MODEL_CACHE_ONLY does not work for MoE models on CPU: "
                        "the CPU plugin cannot import MoE models with this OpenVINO version, so they are not cached\n");
                    return GGML_STATUS_FAILED;
                }
                GGML_LOG_ERROR(
                    "ggml-openvino: missing or incompatible compiled model: %s; run once without "
                    "GGML_OPENVINO_COMPILED_MODEL_CACHE_ONLY\n",
                    blob_path.c_str());
                return GGML_STATUS_FAILED;
            }
            if (!imported && !model_cache_dir.empty() && !model_is_splitted && !never_cached) {
                ggml_openvino_model_cache_log_miss(model_cache_dir);
            }
            if (!imported && !ggml_openvino_restore_weight_buffers()) {
                return GGML_STATUS_FAILED;
            }
            if (imported) {
                profile.event(reused_shared_model ? "shared_hit" : "imported");
                decoder_end_time = conversion_end_time = compile_end_time = ggml_time_us();
            } else {
                // The parts of a split model compile one after the other. If one part dropped the weights that it uploads, the next one would write all of them again from the model file.
                // They are released after a pass over all parts (see below).
                ggml_openvino_evict_defer_scope defer_scope(is_split_part(cgraph, key));
                auto model_weights = GgmlOvDecoder::create_weight_nodes(cgraph);

                ggml_decoder = std::make_shared<GgmlOvDecoder>(cgraph, m_params, c_params, model_weights, is_static,
                                                               r_ctx->stateful, model_is_splitted);
                ggml_decoder->device = device;
                decoder_end_time = ggml_time_us();

                auto input_model = std::make_shared<ov::frontend::ggml::InputModel>(ggml_decoder);
                model = ov::frontend::ggml::FrontEnd::convert(input_model);
                ggml_decoder->clear_model_weights();
                conversion_end_time = ggml_time_us();

                if (ggml_openvino_getenv_int("GGML_OPENVINO_DUMP_IR")) {
                    char timestamped_filename[64];
                    auto timestamp = (long long) ggml_time_us();
                    snprintf(timestamped_filename, sizeof(timestamped_filename), "model_%lld.xml", timestamp);
                    ov::serialize(model, timestamped_filename);
                }

                // Use the cache-stripped config when the frontend model cache is active, so
                // the resulting CompiledModel can be exported and later re-imported.
                const ov::AnyMap & compile_config = model_cache_dir.empty() ? config : mc_config;
                ov::CompiledModel compiled_model;
                auto remote_context = ggml_openvino_get_remote_context(device);
                {
                    ggml_openvino_spill_trim_scope trim_scope;
                    ++profile.compile_calls;
                    if (remote_context.has_value()) {
                        compiled_model = core.compile_model(model, remote_context.value(), compile_config);
                    } else {
                        compiled_model = core.compile_model(model, device, compile_config);
                    }
                }
                compile_end_time = ggml_time_us();
                profile.event("compiled");

                for (const auto & ov_param : model->get_parameters()) {
                    ov_input_names.push_back(ov_param->get_friendly_name());
                }
                for (const auto & ov_output : model->get_results()) {
                    ov_output_names.push_back(ov_output->get_friendly_name());
                }

                // Export to the frontend model cache for next time. Publish the blob first,
                // then the manifest, so a cache hit only sees fully written artifacts.
                const bool blob_importable = ggml_openvino_cpu_blob_importable(device, model);
                if (!blob_importable && !model_cache_dir.empty()) {
                    GGML_LOG_WARN(
                        "ggml-openvino: model cache not written: the CPU plugin cannot import MoE models with this "
                        "OpenVINO version\n");
                }
                if (!model_cache_dir.empty() && !model_is_splitted && model_fp != 0 && blob_importable) {
                    try {
                        ggml_openvino_model_cache_remove_stale_temps(model_cache_dir);
                        const std::string blob_tmp = ggml_openvino_model_cache_temp_path(blob_path);
                        const std::string manifest_tmp = ggml_openvino_model_cache_temp_path(manifest_path);
                        if (ggml_openvino_model_cache_write_manifest(manifest_tmp, cgraph, model_fp, ov_input_names,
                                                                     ov_output_names)) {
                            std::ofstream blob_out(blob_tmp, std::ios::binary | std::ios::trunc);
                            if (blob_out.is_open()) {
                                ++profile.export_calls;
                                compiled_model.export_model(blob_out);
                                blob_out.close();
                                if (blob_out.good()) {
                                    if (ggml_openvino_model_cache_publish(blob_tmp, blob_path, manifest_tmp,
                                                                          manifest_path)) {
                                        profile.event("published");
                                        GGML_LOG_INFO("ggml-openvino: model cache WROTE %s\n", blob_path.c_str());
                                    }
                                } else {
                                    std::remove(blob_tmp.c_str());
                                    std::remove(manifest_tmp.c_str());
                                }
                            } else {
                                std::remove(manifest_tmp.c_str());
                            }
                        }
                    } catch (const std::exception & e) {
                        profile.event("export_failed");
                        GGML_LOG_WARN("ggml-openvino: model cache export failed: %s\n", e.what());
                    }
                }

                infer_request = std::make_shared<ov::InferRequest>(compiled_model.create_infer_request());
                shared_model = compiled_model;
            }  // end non-imported (compile) path

            entry->paged_gdn_banks =
                ov::frontend::ggml::get_paged_gdn_banks(*ggml_decoder, ov_input_names, ov_output_names);
            entry->replay_state_alias_supported =
                ggml_openvino_is_gpu() &&
                (reused_shared_model ? shared_it->second.replay_state_alias_supported :
                                       ggml_decoder->get_compute_params().replay.has_value() &&
                                           compact_replay_state_alias_supported(shared_model, ov_output_names));
            entry->ptr = ggml_decoder;
            entry->fixed_tokens = ggml_decoder->has_fixed_split_input(key.split_tokens) ? key.split_tokens : 0;
            entry->shared_key = shared_key;
            if (!shared_key.empty() && shared_it == shared_cache->graphs.end()) {
                ov_compiled_graph graph;
                graph.decode = shared_model;
                graph.input_names = ov_input_names;
                graph.output_names = ov_output_names;
                graph.replay_state_alias_supported = entry->replay_state_alias_supported;
                shared_cache->graphs.emplace(shared_key, std::move(graph));
            }
            entry->infer_request = infer_request;

            if (stateful_kv_only && cache_enabled) {
                const auto * inp_pos = get_inp_pos_tensor(cgraph);
                auto pos_shape = GgmlOvDecoder::get_shape(inp_pos);
                // A freshly compiled model starts with an empty state, so it can only serve a
                // sequence from its beginning. A non-zero start position means the KV history was
                // built elsewhere (a restored ggml cache), which the state cannot adopt.
                const int32_t pos_begin = ((int32_t *) inp_pos->data)[0];
                if (pos_begin != 0) {
                    GGML_LOG_ERROR(
                        "GGML OpenVINO backend stateful inference failed: a new model was compiled for a sequence that "
                        "starts at position %d, but its state is empty. Run without "
                        "GGML_OPENVINO_STATEFUL_EXECUTION.\n",
                        pos_begin);
                    return GGML_STATUS_FAILED;
                }
                r_ctx->stateful_kv_size = pos_shape[3];
                const auto kv_param_res_names = ggml_decoder->get_kv_param_res_names();
                for (const auto & pair : kv_param_res_names) {
                    r_ctx->kv_state_input_name_map[pair.first + pair.second] = pair.first;
                }
            }
        }

        if (stateful_recurrent) {
            const auto * inp_pos = get_inp_pos_tensor(cgraph);
            const int32_t pos_begin = static_cast<const int32_t *>(inp_pos->data)[0];
            if (pos_begin == 0) {
                infer_request->reset_state();
            } else if (!cache_hit || old_m_params.kv_buffer_changed(m_params) || c_params.cache_rs_reset_len > 0 ||
                       pos_begin < 0 || static_cast<size_t>(pos_begin) != r_ctx->stateful_kv_size) {
                GGML_LOG_ERROR(
                    "OpenVINO recurrent stateful execution cannot restore or rewind a sequence. Restart at position 0 "
                    "or disable GGML_OPENVINO_STATEFUL_EXECUTION.\n");
                return GGML_STATUS_FAILED;
            }
        }

        const auto bind_start = ggml_time_us();
        std::optional<RecurrentRowPlan> compact_row_plan;
        auto get_compact_row_plan = [&]() -> const RecurrentRowPlan & {
            if (!compact_row_plan) {
                compact_row_plan.emplace(make_compact_bank_row_plan(*ggml_decoder));
            }
            return *compact_row_plan;
        };
        std::vector<RecurrentRowInput> compact_staged_inputs, compact_host_inputs;
        auto & in_bindings = ggml_decoder->port_bindings(true, ov_input_names.size(), infer_request.get());
        for (size_t i = 0; i < ov_input_names.size(); i++) {
            const auto & param_name = ov_input_names[i];
            auto & binding = in_bindings[i];
            ov::Tensor input_tensor;
            uint64_t id;
            if (is_compact_bank_input(param_name)) {
                const auto name = param_name.substr(ov::frontend::ggml::replay_bank_input_prefix.size());
                const auto * bank = ggml_decoder->get_input_ggml_tensor(name);
                const auto & plan = get_compact_row_plan();
                const bool remote = can_bind_remote_recurrent_rows(bank, device);
                const bool alias_state =
                    remote && entry->replay_state_alias_supported && plan.in_place_state && is_gdn_state_bank(name);
                const auto first = alias_state ? std::optional{plan.destination} : plan.source_view;
                input_tensor = bind_recurrent_bank_rows(*ggml_decoder, binding, bank, plan, remote, first);
                id = binding.staging_id;
                if (!remote) {
                    compact_host_inputs.push_back({static_cast<char *>(input_tensor.data()), bank});
                } else if (!first) {
                    auto usm = input_tensor.as<ov::intel_gpu::ocl::USMTensor>();
                    compact_staged_inputs.push_back({static_cast<char *>(usm.get()), bank});
                }
            } else {
                ggml_decoder->take_last_kv_tensor_id();  // clear
                input_tensor = get_ov_input_tensor(ggml_decoder, param_name);
                id = ggml_decoder->take_last_kv_tensor_id();
                if (id == 0 && io_staging_enabled() && is_host_input(ggml_decoder, param_name) &&
                    stageable_input(ggml_decoder, param_name, input_tensor)) {
                    auto & staging = staging_for(*ggml_decoder, binding, input_tensor);
                    std::memcpy(binding.staging_ptr, input_tensor.data(), input_tensor.get_byte_size());
                    input_tensor = staging;
                    id = binding.staging_id;
                }
            }
            if (needs_bind(binding, input_tensor, id)) {
                try {
                    infer_request->set_input_tensor(i, input_tensor);
                } catch (const std::exception & e) {
                    binding.bound_id = 0;  // not bound: the next call must try again
                    if (ggml_openvino_getenv_int("GGML_OPENVINO_DIAG_GRAPH_IO")) {
                        auto port = infer_request->get_compiled_model().input(i);
                        GGML_LOG_WARN(
                            "ggml-openvino: DIAG set_input_tensor[%zu] '%s' threw for n_nodes=%d first=%s last=%s: %s\n"
                            "  model_shape=%s bound_shape=%s\n",
                            i, param_name.c_str(), key.n_nodes, key.first_node_name.c_str(),
                            key.last_node_name.c_str(), e.what(), port.get_partial_shape().to_string().c_str(),
                            input_tensor.get_shape().to_string().c_str());
                    }
                    throw;
                }
            }

            if (debug_input_enabled()) {
                print_input_tensor_info(param_name, input_tensor);
            }
        }

        auto & out_bindings = ggml_decoder->port_bindings(false, ov_output_names.size(), infer_request.get());

        struct staged_output {
            void * dst;
            const void * src;
            size_t bytes;
        };

        std::vector<staged_output> staged_outputs;  // copied back after infer()
        std::vector<const ggml_tensor *> compact_banks;
        std::vector<std::pair<ggml_tensor *, ov::Tensor>> compact_host_outputs;
        for (size_t i = 0; i < ov_output_names.size(); i++) {
            // Debug-only outputs added via GGML_OPENVINO_DEBUG_NODE (see
            // translate_session.cpp) have no corresponding ggml tensor; leave
            // them unbound so OpenVINO allocates its own tensor for them,
            // rather than aliasing a ggml buffer that may be overwritten by a
            // later in-place op before we get to read it.
            const auto & name = ov_output_names[i];
            const auto prefix = get_compact_bank_output_prefix(name);
            const bool compact_rows = !prefix.empty();
            const auto & model_outputs = ggml_decoder->get_model_outputs();
            auto model_output_it =
                prefix.empty() ? model_outputs.find(name) : model_outputs.find(name.substr(prefix.size()));
            if (model_output_it == model_outputs.end()) {
                OPENVINO_ASSERT(prefix.empty(), "Missing GGML replay bank for ", name);
                if (auto flat_kv = try_make_flat_kv_slice_tensor(ggml_decoder, name)) {
                    auto & binding = out_bindings[i];
                    const uint64_t id = ggml_decoder->take_last_kv_tensor_id();
                    if (needs_bind(binding, *flat_kv, id)) {
                        infer_request->set_output_tensor(i, *flat_kv);
                    }
                }
                continue;
            }
            auto * ggml_tensor = model_output_it->second;
            ggml_decoder->take_last_kv_tensor_id();  // clear
            auto & binding = out_bindings[i];
            ov::Tensor output_tensor;
            const bool inactive = (ggml_tensor->op != GGML_OP_NONE && !(ggml_tensor->flags & GGML_TENSOR_FLAG_COMPUTE)) ||
                                  ggml_nbytes(ggml_tensor) == 0;
            if (compact_rows) {
                const auto & plan = get_compact_row_plan();
                if (compact_banks.empty()) {
                    compact_banks.reserve(ov_output_names.size());
                }
                OPENVINO_ASSERT(!inactive, "Missing storage for replay bank ", name);
                const bool remote = can_bind_remote_recurrent_rows(ggml_tensor, device);
                output_tensor =
                    bind_recurrent_bank_rows(*ggml_decoder, binding, ggml_tensor, plan, remote, plan.destination);
                if (remote) {
                    compact_banks.push_back(ggml_tensor);
                } else {
                    compact_host_outputs.emplace_back(ggml_tensor, output_tensor);
                }
            } else if (inactive) {
                // Inactive pure sampling branches have no scheduler allocation. Never bind a stale active output.
                auto & scratch = ggml_decoder->runtime_output_scratch[ov_output_names[i]];
                const auto type = GgmlOvDecoder::get_ov_type(ggml_tensor);
                const auto shape = GgmlOvDecoder::get_shape(ggml_tensor);
                if (!scratch || scratch.get_element_type() != type || scratch.get_shape() != shape) {
                    if (ggml_openvino_is_gpu() && ggml_nbytes(ggml_tensor) > 0) {
                        auto context = ggml_openvino_get_remote_context(device)->as<ov::intel_gpu::ocl::ClContext>();
                        scratch = context.create_usm_device_tensor(type, shape);
                    } else {
                        scratch = ov::Tensor(type, shape);
                    }
                }
                output_tensor = scratch;
            } else if (ggml_openvino_buffer_is_usm_host(ggml_tensor)) {
                // A tensor in GPU host memory that is not bound as a flat-KV virtual slice. The plugin fails when such an output shares memory with an input of the same call, so it gets a tensor of its own and is copied back.
                auto & scratch = ggml_decoder->runtime_output_scratch[ov_output_names[i]];
                const auto type = GgmlOvDecoder::get_ov_type(ggml_tensor);
                const auto shape = GgmlOvDecoder::get_shape(ggml_tensor);
                if (!scratch || scratch.get_element_type() != type || scratch.get_shape() != shape) {
                    scratch = ov::Tensor(type, shape);
                }
                output_tensor = scratch;
                staged_outputs.push_back({ggml_tensor->data, scratch.data(), scratch.get_byte_size()});
            } else {
                output_tensor = create_ov_output_tensor(ggml_decoder, infer_request, i, ggml_tensor);
            }
            uint64_t id = ggml_decoder->take_last_kv_tensor_id();
            if (compact_rows) {
                id = binding.staging_id;
            }
            if (k_stage_outputs && !inactive && id == 0 && io_staging_enabled() &&
                !ggml_openvino_buffer_is_remote(ggml_tensor) && stageable_size(output_tensor)) {
                void * dst = output_tensor.data();
                const size_t bytes = output_tensor.get_byte_size();
                output_tensor = staging_for(*ggml_decoder, binding, output_tensor);
                staged_outputs.push_back({dst, binding.staging_ptr, bytes});
                id = binding.staging_id;
            }
            if (needs_bind(binding, output_tensor, id)) {
                try {
                    infer_request->set_output_tensor(i, output_tensor);
                } catch (const std::exception & e) {
                    binding.bound_id = 0;  // not bound: the next call must try again
                    if (ggml_openvino_getenv_int("GGML_OPENVINO_DIAG_GRAPH_IO")) {
                        auto port = infer_request->get_compiled_model().output(i);
                        GGML_LOG_WARN(
                            "ggml-openvino: DIAG set_output_tensor[%zu] '%s' threw for n_nodes=%d first=%s last=%s: %s\n"
                            "  model_shape=%s bound_shape=%s\n",
                            i, ov_output_names[i].c_str(), key.n_nodes, key.first_node_name.c_str(),
                            key.last_node_name.c_str(), e.what(), port.get_partial_shape().to_string().c_str(),
                            output_tensor.get_shape().to_string().c_str());
                    }
                    throw;
                }
            }
        }

        const auto prepare_start = ggml_time_us();
        if (!compact_host_outputs.empty()) {
            prepare_host_recurrent_rows(compact_host_outputs, compact_host_inputs, *compact_row_plan);
        }
        const auto & paged = entry->paged_gdn_banks;
        const auto & compute = ggml_decoder->get_compute_params();
        std::optional<RecurrentRowPlan> paged_row_plan;
        std::vector<const ggml_tensor *> paged_banks;
        if (!paged.names.empty()) {
            if (paged.shared_row_map && compute.shared_rs_reset && compute.gdn_state_slot_begin >= 0) {
                auto plan = make_ordinary_recurrent_row_plan(*ggml_decoder, compute.gdn_state_slot_begin, 0);
                if (!plan.resets.empty() || !plan.moves.empty()) {
                    paged_banks.reserve(paged.names.size());
                    for (const auto & name : paged.names) {
                        const auto * bank = ggml_decoder->get_input_ggml_tensor(name);
                        OPENVINO_ASSERT(plan.required_slots <= static_cast<size_t>(bank->ne[1]),
                                        "Paged GDN row map exceeds bank ", name);
                        paged_banks.push_back(bank);
                    }
                    paged_row_plan.emplace(std::move(plan));
                }
            } else {
                ov::frontend::ggml::prepare_paged_gdn_banks(*ggml_decoder, paged.names);
            }
        }
        auto * paged_scratch = paged_row_plan ? recurrent_move_scratch(*ggml_decoder, paged_banks, *paged_row_plan,
                                                                       "__ggml_paged_gdn_move_scratch") :
                                                nullptr;
        auto * compact_scratch =
            compact_row_plan && !compact_banks.empty() ?
                recurrent_move_scratch(*ggml_decoder, compact_banks, *compact_row_plan, "__ggml_replay_move_scratch") :
                nullptr;
        // The shared in-order queue applies resets, input copies and row moves before inference.
        if (paged_row_plan) {
            prepare_recurrent_bank_rows(paged_banks, {}, *paged_row_plan, paged_scratch, device);
        }
        if (compact_row_plan && !compact_banks.empty()) {
            prepare_recurrent_bank_rows(compact_banks, compact_staged_inputs, *compact_row_plan, compact_scratch,
                                        device);
        }
        const auto ov_raw_infer_start = ggml_time_us();
        try {
            infer_request->infer();
        } catch (const std::exception & e) {
            if (paged_row_plan ||
                (!compact_banks.empty() && (!compact_row_plan->resets.empty() || !compact_staged_inputs.empty() ||
                                            !compact_row_plan->moves.empty()))) {
                clFinish(ggml_openvino_get_cl_queue(device));
            }
            if (ggml_openvino_getenv_int("GGML_OPENVINO_DIAG_GRAPH_IO")) {
                auto cm = infer_request->get_compiled_model();
                GGML_LOG_WARN("ggml-openvino: DIAG infer() threw for n_nodes=%d first=%s last=%s: %s\n", key.n_nodes,
                              key.first_node_name.c_str(), key.last_node_name.c_str(), e.what());
                for (size_t i = 0; i < ov_input_names.size(); i++) {
                    auto port = cm.input(i);
                    GGML_LOG_WARN("  param[%zu] name=%s model_shape=%s bound_shape=%s\n", i,
                                  ov_input_names[i].c_str(), port.get_partial_shape().to_string().c_str(),
                                  infer_request->get_input_tensor(i).get_shape().to_string().c_str());
                }
            }
            throw;
        }
        const auto ov_raw_infer_end = ggml_time_us();
        ggml_decoder->mark_flat_kv_transposed_writes();
        for (const auto & [bank, updated] : compact_host_outputs) {
            const size_t expected = compact_row_plan->count * bank->nb[1];
            OPENVINO_ASSERT(updated.get_byte_size() == expected, "Invalid compact output size for ", bank->name);
            ggml_backend_tensor_set(bank, updated.data(), compact_row_plan->destination * bank->nb[1], expected);
        }
        infer_end_time = ggml_time_us();
        for (const auto & out : staged_outputs) {
            std::memcpy(out.dst, out.src, out.bytes);
        }
        if (stateful_recurrent) {
            const auto * inp_pos = get_inp_pos_tensor(cgraph);
            r_ctx->stateful_kv_size =
                static_cast<const int32_t *>(inp_pos->data)[0] + get_inp_pos_n_tokens(cgraph, inp_pos);
        }
        dump_ov_profiling_info(*infer_request);

        if (debug_output_enabled()) {
            for (size_t i = 0; i < ov_output_names.size(); i++) {
                const auto output_tensor = infer_request->get_output_tensor(i);
                print_output_tensor_info(ov_output_names[i], output_tensor, nullptr);
            }
        }

        if (profile.enabled) {
            profile.complete = true;
            profile.event("summary", nullptr, infer_request.get(), prepare_start - bind_start);
            GGML_LOG_INFO("\nGGML OpenVINO Backend: \n");
            GGML_LOG_INFO("  - Graph decoder time: %.3f ms \n", (decoder_end_time - start_time) / 1000.0);
            GGML_LOG_INFO("    - cache key compute time: %.3f ms \n", cache_key_compute_time / 1000.0);
            GGML_LOG_INFO("    - model split check time: %.3f ms \n", model_split_check_time / 1000.0);
            GGML_LOG_INFO("    - graph param compute time: %.3f ms \n", graph_param_compute_time / 1000.0);
            GGML_LOG_INFO("    - cache lookup time: %.3f ms \n", cache_lookup_time / 1000.0);
            if (profile.compile_calls) {
                GGML_LOG_INFO("  - Graph conversion time: %.3f ms \n",
                              (conversion_end_time - decoder_end_time) / 1000.0);
                GGML_LOG_INFO("  - Graph compile time: %.3f ms \n", (compile_end_time - conversion_end_time) / 1000.0);
            } else if (!cache_hit) {
                GGML_LOG_INFO("  - Graph conversion time: NA\n");
                GGML_LOG_INFO("  - Graph compile time: NA\n");
            }
            GGML_LOG_INFO("  - Graph inference time: %.3f ms \n", (infer_end_time - compile_end_time) / 1000.0);
            GGML_LOG_INFO("    - Tensor binding time: %.3f ms \n", (prepare_start - bind_start) / 1000.0);
            GGML_LOG_INFO("    - Recurrent preparation time: %.3f ms \n",
                          (ov_raw_infer_start - prepare_start) / 1000.0);
            GGML_LOG_INFO("    - OV raw infer time: %.3f ms \n", (ov_raw_infer_end - ov_raw_infer_start) / 1000.0);
            GGML_LOG_INFO("    - Recurrent host writeback time: %.3f ms \n",
                          (infer_end_time - ov_raw_infer_end) / 1000.0);
        }
    }

    // GGML_OPENVINO_RELEASE_WEIGHTS (GPU): the plugin holds its own device copy of
    // every weight after compile, so the host weight buffers can be dropped to reclaim
    // RSS. Release only while holding the compilation mutex so another context cannot
    // be reading host weights during conversion/compilation. A new, uncached graph
    // writes them again from the model file first (see above). A model split into several graphs (CPU layers,
    // -sm tensor) compiles them one after the other between hits, so release only after a pass over all of them.
    bool all_graphs_hit;
    {
        std::lock_guard<std::mutex> map_lock(r_ctx->ctx_mutex);
        // the one-token parts compile after the prompt, so a prompt does not count
        r_ctx->hits_since_compile = cache_hit && key.split_tokens == 0 ? r_ctx->hits_since_compile + 1 : 0;
        all_graphs_hit = r_ctx->hits_since_compile >= r_ctx->decoder_cache.size();
    }
    if (cache_hit && all_graphs_hit && ggml_openvino_release_weights_enabled()) {
        // when another context compiles, do not wait: a later hit releases
        std::unique_lock<std::mutex> compile_lock(r_ctx->compiled_cache->mutex, std::try_to_lock);
        if (compile_lock) {
            ggml_openvino_release_weight_buffers();
        }
    }

    return GGML_STATUS_SUCCESS;
}

// The row indices of every cache a SET_ROWS of the graph writes.
static std::map<const ggml_tensor *, const ggml_tensor *> set_rows_indices(const ggml_cgraph * cgraph) {
    std::map<const ggml_tensor *, const ggml_tensor *> indices;
    for (int n = 0; n < cgraph->n_nodes; n++) {
        const auto * node = cgraph->nodes[n];
        if (node->op == GGML_OP_SET_ROWS && node->view_src) {
            indices[node->view_src] = node->src[1];
        }
    }
    return indices;
}

static int64_t row_index_at(const ggml_tensor * idx, size_t r) {
    return idx->type == GGML_TYPE_I64 ? static_cast<const int64_t *>(idx->data)[r] :
                                        static_cast<const int32_t *>(idx->data)[r];
}

// A KV cache output that DecodeKvRowOutputs cut to the new row.
static bool is_kv_row_output(ov::InferRequest & request, size_t output_index, const ggml_tensor * cache) {
    if (!ggml_openvino_npu_decode_kv_rows_enabled() ||
        (strncmp(cache->name, "cache_k_l", 9) != 0 && strncmp(cache->name, "cache_v_l", 9) != 0)) {
        return false;
    }
    const auto output = request.get_compiled_model().output(output_index);
    return ov::shape_size(output.get_shape()) * output.get_element_type().size() == cache->nb[1];
}

// Copies the new KV rows of token |row| of the graph into their caches.
static void write_kv_rows(ov::InferRequest & request,
                          const std::vector<std::pair<size_t, const ggml_tensor *>> & kv_rows,
                          const ggml_cgraph * cgraph,
                          size_t row) {
    if (kv_rows.empty()) {
        return;
    }
    const auto indices = set_rows_indices(cgraph);
    for (const auto & [output_index, cache] : kv_rows) {
        const int64_t slot = row_index_at(indices.at(cache), row);
        GGML_ASSERT(slot >= 0 && slot < ggml_nrows(cache));
        const auto new_row = request.get_output_tensor(output_index);
        std::memcpy(static_cast<char *>(cache->data) + slot * cache->nb[1], new_row.data(), cache->nb[1]);
    }
}

static uint64_t static_model_salt(uint64_t base_extra, bool prefill, int chunk, int attn, int attn_swa, bool unfold) {
    uint64_t h = base_extra;
    h = h * 131 + (prefill ? 1u : 0u);
    h = h * 131 + static_cast<uint64_t>(static_cast<uint32_t>(chunk));
    h = h * 131 + static_cast<uint64_t>(static_cast<uint32_t>(attn));
    h = h * 131 + static_cast<uint64_t>(static_cast<uint32_t>(attn_swa));
    h = h * 131 + (unfold ? 1u : 0u);
    return h;
}

static bool static_blob_valid(const std::string & model_cache_dir, uint64_t fp, const ggml_cgraph * cgraph) {
    if (model_cache_dir.empty() || fp == 0) {
        return false;
    }
    std::ifstream blob_in(ggml_openvino_model_cache_blob_path(model_cache_dir, fp), std::ios::binary);
    std::vector<std::string> inputs, outputs;  // ports are bound in frontend order
    return blob_in.is_open() &&
           ggml_openvino_model_cache_verify_manifest(ggml_openvino_model_cache_manifest_path(model_cache_dir, fp),
                                                     cgraph, fp, inputs, outputs);
}

struct static_build_args {
    ov::Core *    core;
    std::string   device;
    bool          dump_ir;
    long long     dump_ir_timestamp;
    std::string   model_cache_dir;
    ggml_cgraph * cgraph;
    // NPU with GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR: weightless blob whose weights live in weights_path,
    // or self-contained plain-NPU blob that embeds its own weights (no NPUW).
    bool weightless_bank;
    bool self_contained_blob;
    bool skip_weights;
    std::string   weights_path;
};

static std::shared_ptr<ov::Model> convert_static_model(const static_build_args & a,
                                                       const std::shared_ptr<GgmlOvDecoder> & decoder,
                                                       const char * tag,
                                                       int64_t & local_conversion_end_time) {
    if (a.skip_weights) {
        return nullptr;
    }
    auto input_model = std::make_shared<ov::frontend::ggml::InputModel>(decoder);
    auto model = ov::frontend::ggml::FrontEnd::convert(input_model);
    decoder->clear_model_weights();
    local_conversion_end_time = ggml_time_us();

    if (a.dump_ir) {
        char timestamped_filename[64];
        snprintf(timestamped_filename, sizeof(timestamped_filename), "model_%s_%lld.xml", tag, a.dump_ir_timestamp);
        ov::serialize(model, timestamped_filename);
    }
    return model;
}

// The error of a failed compile or infer request creation of a device-routed decode graph
static std::runtime_error moe_device_routed_error(const char * stage, const std::string & what) {
    const bool out_of_memory =
        what.find("OUT_OF_HOST_MEMORY") != std::string::npos || what.find("OUT_OF_DEVICE_MEMORY") != std::string::npos;
    return std::runtime_error(std::string("GGML_OPENVINO_NPU_MOE_DEVICE_ROUTED: ") + stage +
                              " of the decode graph failed, " +
                              (out_of_memory ? "out of NPU shared memory (per-channel weights need less: "
                                               "GGML_OPENVINO_NPU_REQUANT_POLICY=channel-wise)" :
                                               "this OpenVINO may not support it") +
                              ". OpenVINO " + ov::get_openvino_version().buildNumber +
                              ". Unset GGML_OPENVINO_NPU_MOE_DEVICE_ROUTED to route the experts on the host: " + what);
}

static bool build_static_model(const static_build_args & a,
                               std::shared_ptr<GgmlOvDecoder> decoder,
                               graph_profile & profile,
                               const ov_static_variant_key & key,
                               std::shared_ptr<ov::Model> model,
                               const ov::AnyMap & model_config,
                               uint64_t model_fp,
                               ov::CompiledModel & compiled_model,
                               std::vector<std::string> & names_in,
                               std::vector<std::string> & names_out,
                               int64_t & local_conversion_end_time,
                               int64_t & local_compile_end_time) {
    const char * tag = key.prefill ? "prefill" : "decode";
    auto & core = *a.core;
    const auto & device = a.device;
    const auto & model_cache_dir = a.model_cache_dir;
    auto * cgraph = a.cgraph;
    std::string blob_path;
    std::string manifest_path;
    if (!model_cache_dir.empty() && model_fp != 0) {
        blob_path = ggml_openvino_model_cache_blob_path(model_cache_dir, model_fp);
        manifest_path = ggml_openvino_model_cache_manifest_path(model_cache_dir, model_fp);
    }

    if (a.skip_weights) {
        if (a.self_contained_blob) {
            std::vector<std::string> cached_inputs, cached_outputs;
            if (!ggml_openvino_model_cache_verify_manifest(manifest_path, cgraph, model_fp, cached_inputs,
                                                           cached_outputs) ||
                cached_inputs.empty() || cached_outputs.empty()) {
                throw std::runtime_error("self-contained blob manifest invalid or missing ports: " + manifest_path);
            }
            std::ifstream blob_in(blob_path, std::ios::binary);
            if (!blob_in.is_open()) {
                throw std::runtime_error("cannot open self-contained blob: " + blob_path);
            }
            const int64_t import_start_time = ggml_time_us();
            ++profile.import_calls;
            compiled_model = core.import_model(blob_in, device, model_config);
            if (ggml_openvino_getenv_int("GGML_OPENVINO_PROFILING")) {
                fprintf(stderr, "ggml-openvino: model cache IMPORT %s: %.3f ms\n", tag,
                        (ggml_time_us() - import_start_time) / 1000.0);
            }
            if (cached_inputs.size() != compiled_model.inputs().size() ||
                cached_outputs.size() != compiled_model.outputs().size()) {
                throw std::runtime_error("self-contained blob port count mismatch for " + std::string(tag) +
                                         ": manifest inputs=" + std::to_string(cached_inputs.size()) +
                                         ", compiled inputs=" + std::to_string(compiled_model.inputs().size()) +
                                         ", manifest outputs=" + std::to_string(cached_outputs.size()) +
                                         ", compiled outputs=" + std::to_string(compiled_model.outputs().size()));
            }
            names_in = std::move(cached_inputs);
            names_out = std::move(cached_outputs);
            decoder->clear_model_weights();
            local_conversion_end_time = local_compile_end_time = ggml_time_us();
            profile.event("imported", &key);
            GGML_LOG_INFO("ggml-openvino: model cache HIT (self-contained blob) %s (%s)\n", blob_path.c_str(), tag);
            return true;
        }
        try {
            ov::AnyMap import_config = model_config;
            import_config[ov::weights_path.name()] = a.weights_path;
            import_config[ov::enable_weightless.name()] = true;
            std::ifstream blob_in(blob_path, std::ios::binary);
            const int64_t import_start_time = ggml_time_us();
            ++profile.import_calls;
            compiled_model = core.import_model(blob_in, device, import_config);
            if (ggml_openvino_getenv_int("GGML_OPENVINO_PROFILING")) {
                fprintf(stderr, "ggml-openvino: model cache IMPORT %s: %.3f ms\n", tag,
                        (ggml_time_us() - import_start_time) / 1000.0);
            }
        } catch (const std::exception & e) {
            profile.event("import_failed", &key);
            // out of memory says nothing about the entry, keep it. core.import_model() rethrows a plugin's std::bad_alloc as an ov::Exception with the same text, so match the text as well as the type.
            const std::string what = e.what();
            if (dynamic_cast<const std::bad_alloc *>(&e) != nullptr || what.find("bad_alloc") != std::string::npos ||
                what.find("bad allocation") != std::string::npos ||
                what.find("OUT_OF_HOST_MEMORY") != std::string::npos ||
                what.find("OUT_OF_DEVICE_MEMORY") != std::string::npos) {
                throw std::runtime_error("weightless-bank cache import ran out of memory for " + std::string(tag) +
                                         "; kept " + blob_path +
                                         ": free memory and rerun, or delete it to rebuild it: " + what);
            }
            std::remove(blob_path.c_str());
            std::remove(manifest_path.c_str());
            throw std::runtime_error("weightless-bank cache import failed for " + std::string(tag) +
                                     "; removed the invalid entry, rerun to rebuild it: " + e.what());
        }
        std::set<std::string> compiled_input_names;
        for (const auto & input : compiled_model.inputs()) {
            compiled_input_names.insert(input.get_node()->get_friendly_name());
        }
        // The frontend drops inputs nothing reads: HFA prefill, KV-only prefill (out_ids) and host gather (token
        // ids) can leave decoder inputs out of the compiled model. Keep the decoder order.
        for (const auto & [name, _] : decoder->get_model_inputs()) {
            if (compiled_input_names.count(name) != 0) {
                names_in.push_back(name);
            }
        }
        for (const auto & [name, info] : decoder->get_model_extra_inputs()) {
            if (info.is_parameter && compiled_input_names.count(name) != 0) {
                names_in.push_back(name);
            }
        }
        // A KV-only prefill model keeps only the cache outputs (pass::KeepCacheResults), in decoder order.
        for (const auto & name : decoder->is_kv_only_outputs() ? decoder->get_cache_output_names() :
                                                                 decoder->get_model_output_names()) {
            names_out.push_back(name);
        }
        if (names_in.size() != compiled_model.inputs().size() || names_out.size() != compiled_model.outputs().size()) {
            throw std::runtime_error("weightless-bank cache port count mismatch for " + std::string(tag) +
                                     ": decoder inputs=" + std::to_string(names_in.size()) +
                                     ", compiled inputs=" + std::to_string(compiled_model.inputs().size()) +
                                     ", decoder outputs=" + std::to_string(names_out.size()) +
                                     ", compiled outputs=" + std::to_string(compiled_model.outputs().size()));
        }
        decoder->clear_model_weights();
        local_conversion_end_time = local_compile_end_time = ggml_time_us();
        profile.event("imported", &key);
        GGML_LOG_INFO("ggml-openvino: model cache HIT (weightless bank) %s (%s)\n", blob_path.c_str(), tag);
        return true;
    }

    bool imported = false;
    // A weightless-bank or self-contained NPU blob is handled via skip_weights above; never import it with
    // ov::hint::model here.
    if (!model_cache_dir.empty() && model_fp != 0 && !a.weightless_bank && !a.self_contained_blob) {
        std::ifstream blob_in(blob_path, std::ios::binary);
        std::vector<std::string> cached_inputs, cached_outputs;
        if (blob_in.is_open() &&
            ggml_openvino_model_cache_verify_manifest(manifest_path, cgraph, model_fp, cached_inputs, cached_outputs)) {
            try {
                ov::AnyMap import_config = model_config;
                import_config[ov::hint::model.name()] = std::shared_ptr<const ov::Model>(model);
                const int64_t import_start_time = ggml_time_us();
                ggml_openvino_spill_trim_scope trim_scope;  // ov::hint::model: the import can read the weights
                ++profile.import_calls;
                compiled_model = core.import_model(blob_in, device, import_config);
                const int64_t import_end_time = ggml_time_us();
                if (ggml_openvino_getenv_int("GGML_OPENVINO_PROFILING")) {
                    fprintf(stderr, "ggml-openvino: model cache IMPORT %s: %.3f ms\n", tag,
                            (import_end_time - import_start_time) / 1000.0);
                }
                imported = true;
                GGML_LOG_INFO("ggml-openvino: model cache HIT %s (%s)\n", blob_path.c_str(), tag);
            } catch (const std::exception & e) {
                profile.event("import_failed", &key);
                GGML_LOG_WARN("ggml-openvino: model cache import failed (%s), recompiling %s\n", e.what(), tag);
                imported = false;
            }
        }
    }

    if (!imported) {
        ov::AnyMap compile_config = model_config;
        if (a.weightless_bank) {
            compile_config[ov::enable_weightless.name()] = true;
        }
        ggml_openvino_spill_trim_scope trim_scope;
        try {
            ++profile.compile_calls;
            compiled_model = core.compile_model(model, device, compile_config);
        } catch (const std::exception & e) {
            profile.event("compile_failed", &key);
            if (key.prefill || !ggml_openvino_npu_moe_device_routed_enabled() || !decoder->has_moe_block()) {
                throw;
            }
            throw moe_device_routed_error("the NPU compile", e.what());
        }
    }
    local_compile_end_time = ggml_time_us();
    profile.event(imported ? "imported" : "compiled", &key);

    for (const auto & ov_param : model->get_parameters()) {
        names_in.push_back(ov_param->get_friendly_name());
    }
    for (const auto & ov_output : model->get_results()) {
        names_out.push_back(ov_output->get_friendly_name());
    }

    if (!imported && !model_cache_dir.empty() && model_fp != 0) {
        try {
            ggml_openvino_model_cache_remove_stale_temps(model_cache_dir);
            const std::string blob_tmp = ggml_openvino_model_cache_temp_path(blob_path);
            const std::string manifest_tmp = ggml_openvino_model_cache_temp_path(manifest_path);
            const std::string source_manifest_tmp = ggml_openvino_model_cache_source_manifest_path(manifest_path);
            const bool manifest_ready = a.weightless_bank ? std::ifstream(source_manifest_tmp).good() :
                                                            ggml_openvino_model_cache_write_manifest(
                                                                manifest_tmp, cgraph, model_fp, names_in, names_out);
            const std::string & manifest_publish = a.weightless_bank ? source_manifest_tmp : manifest_tmp;
            if (manifest_ready) {
                std::ofstream blob_out(blob_tmp, std::ios::binary | std::ios::trunc);
                if (blob_out.is_open()) {
                    ++profile.export_calls;
                    compiled_model.export_model(blob_out);
                    blob_out.close();
                    if (blob_out.good() &&
                        ggml_openvino_model_cache_publish(blob_tmp, blob_path, manifest_publish, manifest_path)) {
                        profile.event("published", &key);
                        GGML_LOG_INFO("ggml-openvino: model cache WROTE %s (%s)\n", blob_path.c_str(), tag);
                    } else {
                        std::remove(blob_tmp.c_str());
                        std::remove(manifest_publish.c_str());
                    }
                } else {
                    std::remove(manifest_publish.c_str());
                }
            }
        } catch (const std::exception & e) {
            profile.event("export_failed", &key);
            GGML_LOG_WARN("ggml-openvino: model cache export failed (%s): %s\n", tag, e.what());
        }
    }
    return imported;
}

// A layer that reuses the KV cache of an earlier layer (Gemma 3n/4 E-series) reads a KV cache tensor that another
// attention op also reads. Every other layer reads its own cache, whichever caches it writes (MLA has no V cache).
static bool has_kv_shared_attention(const ggml_cgraph * cgraph) {
    std::unordered_map<const ggml_tensor *, int> readers;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_FLASH_ATTN_EXT || node->src[1] == nullptr) {
            continue;
        }
        const ggml_tensor * k = node->src[1];
        while (k->view_src != nullptr) {
            k = k->view_src;
        }
        if (GgmlOvDecoder::is_kvcache(k, nullptr) && ++readers[k] > 1) {
            return true;
        }
    }
    return false;
}

// The output step runs a token of the batch through the decode model again. That rewrites the token's KV rows with the
// same values, but would apply a recurrent state update twice.
static bool has_recurrent_state(const ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (GgmlOvDecoder::is_recurrent_cache(node->view_src)) {
            return true;
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (GgmlOvDecoder::is_recurrent_cache(node->src[j])) {
                return true;
            }
        }
    }
    return false;
}

// Set when a KV-only prefill could not compute the outputs of a batch; later graphs use the full prefill.
static std::atomic<bool> g_kv_only_prefill_failed{false};

// What a static graph call builds its compiled models with. A model takes the call's compute params with the
// attention sizes and output count of its key.
struct static_graph_args {
    ov::Core & core;
    const std::string & device;
    ggml_cgraph * cgraph;
    const graph_key & key;
    const ModelParams & m_params;
    const ComputeParams & c_params;
    int chunk;
    int decode_bucket;
    const ov::AnyMap & compile_config;
    std::string model_cache_dir;
    // NPU with a model cache: weightless blobs sharing one weights file (NPUW), or self-contained blobs (plain NPU).
    bool weightless_bank;
    bool self_contained_blob;
    // GGML_OPENVINO_SELF_CONTAINED_MMAP: import every model, never compile.
    bool self_contained_mmap;
    bool no_kv_cache;
    bool dump_ir;
    long long dump_ir_timestamp;
};

struct static_converted {
    std::shared_ptr<GgmlOvDecoder> decoder;
    std::shared_ptr<ov::Model> model;
    int64_t t_conv = 0;
};

// KV windows base*2^k below the context, then the context.
static std::vector<int> static_kv_windows(int ctx, int base) {
    if (base <= 0 || ctx <= 0) {
        return {ctx};
    }
    std::vector<int> windows;
    for (int window = base;; window *= 2) {
        window = std::min(window, ctx);
        windows.push_back(window);
        if (window >= ctx) {
            break;
        }
    }
    return windows;
}

// Every compiled model a phase of the graph can run: a prefill model per sliced KV window, a decode model per decode
// KV window (GGML_OPENVINO_NPU_BLOB_PREBUILD), otherwise one model of the full context.
static std::vector<ov_static_variant_key> static_variant_keys(const static_graph_args & a, bool prefill) {
    const int ctx = a.m_params.ctx_per_seq;
    std::vector<int> windows;
    if (prefill) {
        windows = ggml_openvino_kv_slice_enabled() && !a.m_params.is_cacheless_attn &&
                          a.c_params.flat_kv_write_head < 0 ?
                      static_kv_windows(ctx, ggml_openvino_kv_slice_base()) :
                      std::vector<int>{a.c_params.attention_size};
    } else {
        windows = a.decode_bucket > 0 ? static_kv_windows(ctx, a.decode_bucket) : std::vector<int>{ctx};
    }
    std::vector<ov_static_variant_key> keys;
    const int key_chunk = prefill ? a.chunk : 1;
    for (const int window : windows) {
        keys.push_back({prefill, key_chunk, window, a.c_params.attention_size_swa, prefill ? a.c_params.output_len : 1});
    }
    return keys;
}

// Fingerprint salt of every compiled model of a static graph.
static uint64_t static_cache_base_extra(bool weightless_bank, bool kv_only_prefill, bool is_cacheless_attn) {
    uint64_t base_extra = ggml_openvino_model_cache_extra_cfg(/*stateful=*/false, /*recurrent=*/false);
    base_extra = base_extra * 131 + (weightless_bank ? 3u : 0u);
    base_extra = ggml_openvino_model_cache_mix_string(base_extra,
                                                      ggml_openvino_getenv_str("GGML_OPENVINO_NPU_TOKEN_EMBD_QUANT"));
    // KV slice window base; the default base (1024) keeps the fingerprint of the former on/off flag.
    const int kv_slice_base = ggml_openvino_kv_slice_base();
    base_extra = base_extra * 131 + static_cast<uint64_t>(kv_slice_base == 1024 ? 1 : kv_slice_base);
    base_extra = base_extra * 131 + (ggml_openvino_npu_kv_head_major_enabled() ? 1u : 0u);
    base_extra = base_extra * 131 + (kv_only_prefill ? 1u : 0u);
    for (const char * name : {"GGML_OPENVINO_NPU_CONFIG", "GGML_OPENVINO_NPU_COMPILE_CONFIG",
                              "GGML_OPENVINO_NPU_COMPILER_TYPE", "GGML_OPENVINO_NPUW_FUNCALL_FOR_ALL",
                              "GGML_OPENVINO_NPUW_UNFOLD_IREQS", "GGML_OPENVINO_COMPILATION_NUM_THREADS"}) {
        base_extra = ggml_openvino_model_cache_mix_string(base_extra, ggml_openvino_getenv_str(name));
    }
    if (is_cacheless_attn) {
        base_extra = ggml_openvino_model_cache_mix_string(
            base_extra, ggml_openvino_getenv_str("GGML_OPENVINO_NPU_ENCODER_CONFIG"));
    }
    // Only when set, so that the caches built without it stay valid.
    if (ggml_openvino_npu_decode_kv_rows_enabled()) {
        base_extra = base_extra * 131 + 1;
    }
    // the decode graph differs when on; mixed in only then, so existing cache keys stay the same
    if (ggml_openvino_npu_moe_device_routed_enabled()) {
        base_extra = ggml_openvino_model_cache_mix_string(base_extra, "NPU_MOE_DEVICE_ROUTED");
    }
    return base_extra;
}

static uint64_t static_variant_fp(const static_graph_args & a,
                                  const decoder_runtime_ctx & e,
                                  const ov_static_variant_key & k) {
    // out_ids is bound at a fixed length, so the output count is part of the static shape
    std::string signature = "static-1 out=" + std::to_string(k.output_len);
    // the slot count of the recurrent cache and the KV cache types are part of the static ports
    signature += " rs=" + std::to_string(a.m_params.n_rs_slots);
    for (int i = 0; i < a.cgraph->n_nodes; ++i) {
        if (a.cgraph->nodes[i]->op == GGML_OP_SET_ROWS) {
            signature += std::string(" ") + ggml_type_name(a.cgraph->nodes[i]->type);
        }
    }
    if (a.m_params.is_cacheless_attn) {
        // so is the length of the pooling index (cls) and static input shapes (e.g. Whisper mel / audio_ctx)
        signature += " rows=" + std::to_string(a.m_params.cacheless_output_rows);
    }
    if (a.m_params.is_cacheless_attn || a.c_params.flat_kv_write_head >= 0) {
        for (const auto & src : a.key.input_srcs) {
            signature += " " + src;
        }
    }
    const int chunk = k.prefill && k.prefill_chunk > 0 ? k.prefill_chunk : a.chunk;
    return ggml_openvino_model_fingerprint(a.cgraph, a.device, true, a.m_params.rope_params, 16,
                                           static_model_salt(e.cache_base_extra, k.prefill, chunk, k.attention_size,
                                                             k.attention_size_swa, !k.prefill && e.decode_unfold),
                                           signature);
}

// The weights file and NPUW bank of a graph's blobs: one per model, or the graph's own when its weights differ from
// the model file (static_layout_weights). NPUW matches weights by the LazyTensor hash recorded at compile time and
// keeps one resident copy per bank.
static void static_select_weights(const static_graph_args & a, decoder_runtime_ctx & e, bool own) {
    char bank[96];
    if (own) {
        const uint64_t prefill_fp = static_variant_fp(a, e, static_variant_keys(a, true).front());
        const uint64_t decode_fp =
            a.no_kv_cache ? prefill_fp : static_variant_fp(a, e, static_variant_keys(a, false).front());
        snprintf(bank, sizeof(bank), "ggml-wl-shared-%016llx-%016llx", static_cast<unsigned long long>(prefill_fp),
                 static_cast<unsigned long long>(decode_fp));
        e.weights_path = ggml_openvino_model_cache_weights_path(a.model_cache_dir, prefill_fp, decode_fp);
    } else {
        const uint64_t weights_fp = ggml_openvino_model_fingerprint(a.cgraph, a.device, true, a.m_params.rope_params,
                                                                    16, e.cache_base_extra, "weights");
        snprintf(bank, sizeof(bank), "ggml-wl-model-%016llx", static_cast<unsigned long long>(weights_fp));
        e.weights_path = ggml_openvino_model_cache_weights_path(a.model_cache_dir, weights_fp, weights_fp);
    }
    e.weights_bank = bank;
}

// Why a cached blob cannot be imported, empty if it can: its manifest must match the graph and, for a weightless blob, its weights file must be complete and not newer than the blob (a rewritten file invalidates the blobs exported against the former one).
static std::string static_blob_unusable_reason(const static_graph_args & a,
                                               const decoder_runtime_ctx & e,
                                               uint64_t fp) {
    if (a.model_cache_dir.empty() || fp == 0) {
        return "no model cache directory";
    }
    const std::string blob_path = ggml_openvino_model_cache_blob_path(a.model_cache_dir, fp);
    if (!std::ifstream(blob_path, std::ios::binary).is_open()) {
        return "no blob " + blob_path;
    }
    if (!static_blob_valid(a.model_cache_dir, fp, a.cgraph)) {
        return "manifest does not match the graph: " + ggml_openvino_model_cache_manifest_path(a.model_cache_dir, fp);
    }
    if (a.self_contained_blob) {
        std::vector<std::string> inputs, outputs;
        const std::string manifest_path = ggml_openvino_model_cache_manifest_path(a.model_cache_dir, fp);
        if (!ggml_openvino_model_cache_verify_manifest(manifest_path, a.cgraph, fp, inputs, outputs) ||
            inputs.empty() || outputs.empty()) {
            return "manifest missing port list: " + manifest_path;
        }
        return "";
    }
    if (!a.weightless_bank) {
        return "";
    }
    if (!ggml_openvino_model_cache_weights_valid(e.weights_path)) {
        return "weights file missing or of the wrong size: " + e.weights_path;
    }
    std::error_code ec1, ec2;
    const auto blob_time = std::filesystem::last_write_time(std::filesystem::u8path(blob_path), ec1);
    const auto weights_time = std::filesystem::last_write_time(std::filesystem::u8path(e.weights_path), ec2);
    if (ec1 || ec2) {
        return "cannot read the time of " + std::string(ec1 ? blob_path : e.weights_path);
    }
    if (blob_time < weights_time) {
        return "blob older than the weights file " + e.weights_path;
    }
    return "";
}

static static_build_args static_build_args_of(const static_graph_args & a,
                                              const decoder_runtime_ctx & e,
                                              bool skip_weights) {
    return {&a.core,  a.device,          a.dump_ir,             a.dump_ir_timestamp, a.model_cache_dir,
            a.cgraph, a.weightless_bank, a.self_contained_blob, skip_weights,        e.weights_path};
}

static std::shared_ptr<GgmlOvDecoder> static_build_decoder(const static_graph_args & a,
                                                           const decoder_runtime_ctx & e,
                                                           const ov_static_variant_key & k,
                                                           bool with_weights) {
    auto weights = with_weights ? GgmlOvDecoder::create_weight_nodes(a.cgraph) : get_weight_names(a.cgraph);
    auto m_params = a.m_params;
    auto c_params = a.c_params;
    c_params.attention_size = k.attention_size;
    c_params.attention_size_swa = k.attention_size_swa;
    c_params.output_len = k.output_len;
    const int chunk = k.prefill && k.prefill_chunk > 0 ? k.prefill_chunk : a.chunk;
    auto decoder = std::make_shared<GgmlOvDecoder>(a.cgraph, m_params, c_params, weights, /*is_static=*/true,
                                                   /*stateful=*/false, false, k.prefill, chunk);
    decoder->set_kv_only_outputs(k.prefill && e.kv_only_prefill);
    decoder->device = a.device;
    return decoder;
}

static ov::AnyMap static_variant_config(const static_graph_args & a,
                                        const decoder_runtime_ctx & e,
                                        const GgmlOvDecoder & decoder,
                                        bool prefill) {
    // A graph with a MoE block that translate_moe_tiled turns into the batched form also needs the NPUW properties
    // that make NPUW isolate the experts and run only the routed ones (ggml_openvino_npu_moe_config). They are
    // NPUW properties, so not for cacheless graphs, which can compile without NPUW, and not for the static path that
    // GGML_OPENVINO_FORCE_STATIC runs on the CPU or the GPU. The decoder finds the block once, when it is built.
    const bool moe = !a.no_kv_cache && a.device == "NPU" && decoder.has_moe_block();
    // device-routed decode selects its experts in the graph: NPUW isolates none, folds 4 layers into a function (the expert weights are function inputs from the weights bank) and unfolds the calls
    const bool device_routed = moe && !prefill && ggml_openvino_npu_moe_device_routed_enabled();
    ov::AnyMap base = moe && !device_routed ? ggml_openvino_npu_moe_config(a.compile_config) : a.compile_config;
    if (device_routed) {
        base.insert({"NPUW_ONLINE_PIPELINE", "REP"});
        base.insert({"NPUW_ONLINE_KEEP_BLOCK_SIZE", "4"});
        base.insert({"NPUW_UNFOLD_IREQS", "YES"});
    }
    ov::AnyMap config =
        prefill ? ggml_openvino_npu_prefill_config(base, decoder) : ggml_openvino_npu_decode_config(base, a.device);
    if (!a.model_cache_dir.empty()) {
        config.erase("CACHE_DIR");
        config.erase("CACHE_MODE");
    }
    if (a.weightless_bank) {
        config["NPUW_WEIGHTS_BANK"] = e.weights_bank;
    }
    return config;
}

static void static_convert(const static_graph_args & a,
                           const decoder_runtime_ctx & e,
                           const ov_static_variant_key & k,
                           static_converted & c) {
    c.decoder = static_build_decoder(a, e, k, /*with_weights=*/true);
    c.model =
        convert_static_model(static_build_args_of(a, e, false), c.decoder, k.prefill ? "prefill" : "decode", c.t_conv);
    if (e.weights_layout) {
        // weights outside the file (none for a model of the same graph) are embedded in the blob
        ggml_openvino_model_cache_retag_weights(c.model, *e.weights_layout);
    }
}

// Lays the graph's weights out in its weights file before the first compile, reusing a valid file of the same
// weights. The layout comes from the first prefill and decode models, converted here and returned for compiling.
// |rewritten|: the file was (re)written, so none of its former blobs is usable.
static std::map<ov_static_variant_key, static_converted> static_layout_weights(const static_graph_args & a,
                                                                               decoder_runtime_ctx & e,
                                                                               bool & rewritten) {
    std::map<ov_static_variant_key, static_converted> converted;
    std::vector<std::shared_ptr<ov::Model>> models;
    for (const bool prefill : {true, false}) {
        if (!prefill && a.no_kv_cache) {
            continue;
        }
        const auto k = static_variant_keys(a, prefill).front();
        auto & c = converted[k];
        static_convert(a, e, k, c);
        models.push_back(c.model);
    }
    auto status = ggml_openvino_weights_status::written;
    e.weights_layout = ggml_openvino_model_cache_write_weights(e.weights_path, models, /*keep_existing=*/true, &status);
    if (status == ggml_openvino_weights_status::mismatch) {
        GGML_LOG_WARN("ggml-openvino: weights differ from %s, using a per-graph weights file\n",
                      e.weights_path.c_str());
        static_select_weights(a, e, /*own=*/true);
        ggml_openvino_model_cache_remove_weights(e.weights_path);
        e.weights_layout = ggml_openvino_model_cache_write_weights(e.weights_path, models);
    }
    if (!e.weights_layout) {
        // E.g. a full disk. The models still compile and run, without a cached blob.
        GGML_LOG_WARN("ggml-openvino: could not write the NPU weights file %s; not caching this graph\n",
                      e.weights_path.c_str());
    }
    rewritten = status != ggml_openvino_weights_status::reused;
    return converted;
}

// Loads the models |keys| of a static graph: imports each usable cached blob, converts and compiles (and exports) the
// others. Every decode model stays loaded, as a growing sequence switches between them; another prefill model than
// |needed| is only exported, and imported on first use, unless every model is imported (self-contained mmap) or the
// prompt length picks the prefill KV window (head-major KV), where a prompt would otherwise import one mid-request.
// Caller holds the compile mutex.
static void static_load_variants(const static_graph_args & a,
                                 decoder_runtime_ctx & e,
                                 const std::vector<ov_static_variant_key> & keys,
                                 const ov_static_variant_key & needed,
                                 graph_profile & profile) {
    struct pending_model {
        ov_static_variant_key key;
        uint64_t fp;
        bool import;
        static_converted conv;
    };

    const bool keep_all = a.self_contained_mmap || ggml_openvino_npu_kv_head_major_enabled();
    auto keep = [&](const ov_static_variant_key & k) {
        return keep_all || !k.prefill || k == needed;
    };
    std::vector<pending_model> pending;
    for (const auto & k : keys) {
        if (e.variants.count(k) != 0) {
            continue;
        }
        const uint64_t fp = a.model_cache_dir.empty() ? 0 : static_variant_fp(a, e, k);
        const std::string unusable =
            (a.weightless_bank || a.self_contained_blob) ? static_blob_unusable_reason(a, e, fp) : "no weightless bank";
        const bool import = unusable.empty();
        if (!import && a.self_contained_mmap) {
            throw std::runtime_error("GGML_OPENVINO_SELF_CONTAINED_MMAP: no usable cached " +
                                     std::string(k.prefill ? "prefill" : "decode") + " model of KV window " +
                                     std::to_string(k.attention_size) + " in " + a.model_cache_dir + " (" + unusable +
                                     "); run once with GGML_OPENVINO_SELF_CONTAINED_MMAP=0 to build the cache");
        }
        if (!import || keep(k)) {
            pending.push_back({k, fp, import, {}});
        }
    }
    const size_t n_compile = std::count_if(pending.begin(), pending.end(), [](const auto & p) { return !p.import; });
    if (n_compile != 0) {
        if (a.weightless_bank || a.self_contained_blob) {
            ggml_openvino_model_cache_log_miss(a.model_cache_dir);
        }
        // as in the dynamic path: write the released host weights again before they are read for the compile
        if (!ggml_openvino_restore_weight_buffers()) {
            throw std::runtime_error("ggml-openvino: cannot write the released host weights again");
        }
        std::map<ov_static_variant_key, static_converted> converted;
        if (a.weightless_bank && !e.weights_layout) {
            bool rewritten = false;
            converted = static_layout_weights(a, e, rewritten);
            if (rewritten) {
                pending.clear();
                for (const auto & k : keys) {
                    if (e.variants.count(k) == 0) {
                        pending.push_back({k, static_variant_fp(a, e, k), false, {}});
                    }
                }
            }
        }
        // Convert the first prefill and decode models before compiling either: a decode model converted after the
        // prefill compile gives wrong output on some NPU models (Bonsai-8B).
        bool prefill_converted = false;
        bool decode_converted = false;
        for (auto & p : pending) {
            bool & done = p.key.prefill ? prefill_converted : decode_converted;
            if (p.import || done) {
                continue;
            }
            auto it = converted.find(p.key);
            if (it != converted.end()) {
                p.conv = std::move(it->second);
            } else {
                static_convert(a, e, p.key, p.conv);
            }
            done = true;
        }
    }

    for (auto & p : pending) {
        const char * tag = p.key.prefill ? "prefill" : "decode";
        // Without a weights file (it could not be written), compile without caching.
        const uint64_t fp = a.weightless_bank && !p.import && !e.weights_layout ? 0 : p.fp;
        if (!p.import && !p.conv.model) {
            static_convert(a, e, p.key, p.conv);
        }
        if (!p.conv.decoder) {
            p.conv.decoder = static_build_decoder(a, e, p.key, /*with_weights=*/false);
        }
        if (!p.import && a.weightless_bank && fp != 0) {
            ggml_openvino_model_cache_write_manifest(
                ggml_openvino_model_cache_source_manifest_path(
                    ggml_openvino_model_cache_manifest_path(a.model_cache_dir, fp)),
                a.cgraph, fp, {}, {});
        }
        const int64_t t0 = ggml_time_us();
        ov_static_variant v;
        int64_t t_compile = 0;
        const ov::AnyMap var_config = static_variant_config(a, e, *p.conv.decoder, p.key.prefill);
        bool imported = false;
        try {
            imported = build_static_model(static_build_args_of(a, e, p.import), p.conv.decoder, profile, p.key,
                                          std::move(p.conv.model), var_config, fp, v.model, v.input_names,
                                          v.output_names, p.conv.t_conv, t_compile);
        } catch (const std::exception & ex) {
            const std::string what = ex.what();
            const bool oom = dynamic_cast<const std::bad_alloc *>(&ex) != nullptr ||
                             what.find("bad_alloc") != std::string::npos ||
                             what.find("bad allocation") != std::string::npos ||
                             what.find("OUT_OF_HOST_MEMORY") != std::string::npos ||
                             what.find("OUT_OF_DEVICE_MEMORY") != std::string::npos;
            if (!(a.self_contained_blob && p.import && !a.self_contained_mmap && !oom)) {
                throw;
            }
            profile.event("import_failed", &p.key);
            const std::string blob_path = ggml_openvino_model_cache_blob_path(a.model_cache_dir, fp);
            const std::string manifest_path = ggml_openvino_model_cache_manifest_path(a.model_cache_dir, fp);
            GGML_LOG_WARN("ggml-openvino: self-contained blob import failed (%s), recompiling %s\n", what.c_str(), tag);
            std::remove(blob_path.c_str());
            std::remove(manifest_path.c_str());
            p.import = false;
            p.conv = {};
            v = {};
            if (!ggml_openvino_restore_weight_buffers()) {
                throw std::runtime_error("ggml-openvino: cannot write the released host weights again");
            }
            static_convert(a, e, p.key, p.conv);
            imported = build_static_model(static_build_args_of(a, e, false), p.conv.decoder, profile, p.key,
                                          std::move(p.conv.model), var_config, fp, v.model, v.input_names,
                                          v.output_names, p.conv.t_conv, t_compile);
        }
        v.device_routed =
            !p.key.prefill && ggml_openvino_npu_moe_device_routed_enabled() && p.conv.decoder->has_moe_block();
        GGML_LOG_INFO("ggml-openvino: %s model of KV window %d %s in %.1f ms\n", tag, p.key.attention_size,
                      imported ? "imported" : "compiled", (ggml_time_us() - t0) / 1000.0);
        p.conv = {};
        if (keep(p.key)) {
            e.variants.emplace(p.key, std::move(v));
        }
    }
}

static bool reads_openvino_weights(const ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; i++) {
        for (const ggml_tensor * src : cgraph->nodes[i]->src) {
            if (src != nullptr && src->buffer != nullptr && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                ggml_backend_buffer_is_openvino(src->buffer)) {
                return true;
            }
        }
    }
    return false;
}

// Token ids or positions. The encoder, conv and cross-attention graphs of Whisper have none.
static bool has_index_input(const ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        for (const ggml_tensor * src : cgraph->nodes[i]->src) {
            if (src != nullptr && src->op == GGML_OP_NONE && src->type == GGML_TYPE_I32) {
                return true;
            }
        }
    }
    return false;
}

constexpr int DEFAULT_PREFILL_CHUNK_SIZE = 256;
// Models with GATED_DELTA_NET (Qwen3.5, Qwen3.6) prefill faster with 512 than with 256
constexpr int GDN_PREFILL_CHUNK_SIZE = 512;

static bool cgraph_has_gated_delta_net(const ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op == GGML_OP_GATED_DELTA_NET) {
            return true;
        }
    }
    return false;
}

enum ggml_status ov_graph_compute_static(ggml_cgraph * cgraph, const std::shared_ptr<ov_runtime_context> & r_ctx) {
    auto & core = ov_singleton_core();

    // Normally NPU, but honors GGML_OPENVINO_DEVICE so GGML_OPENVINO_FORCE_STATIC can run the
    // static-shape path on CPU/GPU to isolate translation bugs from NPUW/NPU-driver issues.
    const auto & device = r_ctx->device;
    constexpr bool is_static = true;
    constexpr bool stateful = false;

    if (r_ctx->prefill_chunk_size == 0) {
        const int env_prefill_chunk_size = ggml_openvino_getenv_int("GGML_OPENVINO_PREFILL_CHUNK_SIZE");
        const int default_chunk_size =
            cgraph_has_gated_delta_net(cgraph) ? GDN_PREFILL_CHUNK_SIZE : DEFAULT_PREFILL_CHUNK_SIZE;
        r_ctx->prefill_chunk_size = env_prefill_chunk_size > 0 ? env_prefill_chunk_size : default_chunk_size;
    }
    auto prefill_chunk_size = r_ctx->prefill_chunk_size;
    const auto & config = ggml_openvino_get_compile_config();

    if (is_naive(cgraph, is_static)) {
        // naive_compute compiles from the host weights on every call, so they must stay in host memory
        if (ggml_openvino_npu_release_weights_enabled() && reads_openvino_weights(cgraph)) {
            ggml_openvino_keep_weight_buffers();
        }
        const ov::AnyMap naive_config =
            ggml_openvino_is_npu() ? ggml_openvino_npu_without_npuw(config) : config;
        return naive_compute(cgraph, core, device, naive_config, *r_ctx->compiled_cache);
    }

    auto start_time = ggml_time_us();

    std::shared_ptr<GgmlOvDecoder> ggml_decoder;
    std::shared_ptr<ov::InferRequest> infer_request;
    ModelParams m_params;
    ComputeParams c_params;
    std::tie(m_params, c_params) = GgmlOvDecoder::compute_llm_params(cgraph, is_static);

    const bool no_kv_cache = m_params.is_cacheless_attn;
    const bool has_flat_kv = c_params.flat_kv_write_head >= 0;
    // An encoder without RoPE (BERT, with learned position embeddings) has no RoPE position input; its token count
    // is the query length of its attention. Whisper decoders have flat KV without RoPE.
    const auto * inp_pos = (no_kv_cache || has_flat_kv) ? find_inp_pos_tensor(cgraph) : get_inp_pos_tensor(cgraph);
    const int64_t input_tokens =
        inp_pos ? get_inp_pos_n_tokens(cgraph, inp_pos) : (c_params.input_len > 0 ? c_params.input_len : 1);
    const auto is_prefill = no_kv_cache ? true : (inp_pos ? get_is_prefill(cgraph, inp_pos) : input_tokens > 1);
    if (no_kv_cache && c_params.input_len <= 0) {
        c_params.input_len = static_cast<int>(input_tokens);
    }
    if (has_flat_kv && is_prefill && ggml_openvino_getenv_int("GGML_OPENVINO_PREFILL_CHUNK_SIZE") <= 0) {
        if (input_tokens <= 8) {
            prefill_chunk_size = 8;
        } else if (input_tokens <= 16) {
            prefill_chunk_size = 16;
        } else if (input_tokens <= 64) {
            prefill_chunk_size = 64;
        } else {
            prefill_chunk_size = 256;
        }
    }
    if (ggml_openvino_getenv_int("GGML_OPENVINO_PROFILING")) {
        fprintf(stderr, "GGML OpenVINO profiling: static graph kind=%s, input_tokens=%lld, chunk_size=%d\n",
                is_prefill ? "prefill" : "decode", static_cast<long long>(input_tokens), prefill_chunk_size);
    }
    // Deep cacheless encoders (e.g. Whisper medium/large/turbo with >= 20 attention layers) compile much faster with
    // NPUW repeating-block folding; shallow encoders, conv, and cross stay on the plain NPU plugin.
    bool use_npuw_encoder = false;
    if (no_kv_cache && device == "NPU") {
        int attn_layers = 0;
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const auto * node = cgraph->nodes[i];
            if (node->op == GGML_OP_FLASH_ATTN_EXT ||
                (node->op == GGML_OP_SOFT_MAX && node->src[0] != nullptr && node->src[0]->op == GGML_OP_MUL_MAT)) {
                ++attn_layers;
            }
        }
        const char * enc_cfg = ggml_openvino_getenv_str("GGML_OPENVINO_NPU_ENCODER_CONFIG");
        const bool enc_disables_npuw = enc_cfg != nullptr &&
                                       (std::strstr(enc_cfg, "NPU_USE_NPUW=NO") != nullptr ||
                                        std::strstr(enc_cfg, "NPU_USE_NPUW=0") != nullptr ||
                                        std::strstr(enc_cfg, "NPU_USE_NPUW=FALSE") != nullptr);
        use_npuw_encoder = attn_layers >= 20 && !enc_disables_npuw;
    }
    // Compile properties for this graph: shallow cacheless graphs compile on the plain NPU plugin, graphs with
    // GATED_DELTA_NET layers may switch the compiler (see npu_config.h), the others take the base config.
    const ov::AnyMap compile_config = (no_kv_cache && !use_npuw_encoder) ? ggml_openvino_npu_without_npuw(config) :
                                      m_params.state_size >= 0           ? ggml_openvino_npu_gdn_config(config) :
                                                                           config;
    // Decided by the first call of a graph; later calls follow entry->kv_only_prefill.
    // The output step runs the decode model of the KV window covering the output token (the full context without
    // decode KV windows).
    const bool kv_only_prefill = !no_kv_cache && !has_flat_kv && ggml_openvino_kv_only_prefill_enabled() &&
                                 !g_kv_only_prefill_failed && !ggml_openvino_npu_hfa_prefill_enabled() &&
                                 c_params.output_len <= 1 && has_kv_shared_attention(cgraph) &&
                                 !has_recurrent_state(cgraph);
    if (m_params.n_heads_kv == -1) {
        prefill_chunk_size = static_cast<int>(input_tokens);
    }
    graph_key key(cgraph, is_static);
    static const bool cache_enabled = !ggml_openvino_getenv_int("GGML_OPENVINO_DISABLE_CACHE");
    bool cache_hit = false;

    // Decode KV window: smallest base*2^k covering the next decode position, clamped to ctx. Prefill
    // calls pick the decode model their KV-only output step runs.
    // Flat-KV caches (Whisper) derive their window from physical kv_self capacity and write head, never beam-local inp_pos.
    const int decode_bucket =
        (!no_kv_cache && !has_flat_kv && cache_enabled && inp_pos != nullptr && inp_pos->type == GGML_TYPE_I32) ?
            ggml_openvino_npu_decode_bucket() :
            0;
    int decode_window = m_params.ctx_per_seq;
    // With decode KV windows and sliced (not head-major) KV, prefill sizes follow the decode KV windows.
    const bool prefill_window_aligned = decode_bucket > 0 && !ggml_openvino_npu_kv_head_major_enabled();
    if (decode_bucket > 0 && m_params.ctx_per_seq > 0) {
        const int last_pos = static_cast<const int32_t *>(inp_pos->data)[std::max<int64_t>(input_tokens, 1) - 1];
        // With M-RoPE an image advances the position by max(width, height), but writes one KV row per token.
        // Account for those rows even on the text steps following the image. Prefill also writes a padding row.
        const int64_t last_row = inp_pos->ne[0] > input_tokens ? kv_max_write_row(cgraph) : -1;
        // With a unified KV cache, other slots take rows too: the rows of a sequence can be above its positions.
        const int64_t needed =
            std::max<int64_t>(std::max<int64_t>(last_pos, last_row) + (is_prefill ? 2 : 1), c_params.n_kv);
        const int rows = static_cast<int>(std::min<int64_t>(needed, m_params.ctx_per_seq));
        decode_window = ggml_openvino_static_kv_window(rows, m_params.ctx_per_seq, decode_bucket);
        if (ggml_openvino_npu_kv_head_major_enabled()) {
            // Head-major KV is bound whole, so prefill and decode both use the window of the storage capacity.
            decode_window = std::min(std::max(decode_window, kv_storage_rows(cgraph)), m_params.ctx_per_seq);
            c_params.attention_size = decode_window;
        } else if (is_prefill && prefill_window_aligned && c_params.attention_size > 0) {
            // A prefill attends at least the decode KV window, so the prefill sizes are the window sizes and the
            // weightless-bank export can build them all up front.
            c_params.attention_size = std::min(std::max(c_params.attention_size, decode_window), m_params.ctx_per_seq);
        }
        if (!is_prefill) {
            c_params.attention_size = decode_window;
        }
    }

    int64_t decoder_end_time;
    int64_t conversion_end_time;
    int64_t compile_end_time;
    int64_t infer_end_time;
    int64_t ov_raw_infer_start;
    int64_t ov_raw_infer_total = 0;

    std::shared_ptr<decoder_runtime_ctx> entry;
    if (cache_enabled) {
        std::lock_guard<std::mutex> map_lock(r_ctx->ctx_mutex);
        entry = r_ctx->find_locked(key);
        if (!entry) {
            entry = r_ctx->add_locked(key, is_static);
        }
    } else {
        entry = std::make_shared<decoder_runtime_ctx>(std::make_shared<std::mutex>());
    }

    std::lock_guard<std::mutex> lock(*(entry->mutex));
    ModelParams old_m_params;
    if (entry->ptr) {
        old_m_params = entry->ptr->get_model_params();
        if (!old_m_params.can_reuse_statically(m_params)) {
            // Another model with the same graph: none of the compiled models applies.
            *entry = decoder_runtime_ctx(entry->mutex);
        }
    }

    // NPU: weightless blobs plus one shared weights file for NPUW graphs, or self-contained blobs (with embedded
    // weights and manifest port lists) for plain-NPU cacheless graphs (conv, cross, shallow encoders).
    // Embedding models and vision encoders have a graph for each token count, so they are not cached.
    const std::string model_cache_dir =
        device == "NPU" && no_kv_cache && has_index_input(cgraph) ? std::string() : ggml_openvino_model_cache_dir();
    const bool weightless_bank = device == "NPU" && !model_cache_dir.empty() && (!no_kv_cache || use_npuw_encoder);
    const bool self_contained_blob = device == "NPU" && !model_cache_dir.empty() && !weightless_bank;
    const static_graph_args args{core,
                                 device,
                                 cgraph,
                                 key,
                                 m_params,
                                 c_params,
                                 prefill_chunk_size,
                                 decode_bucket,
                                 compile_config,
                                 model_cache_dir,
                                 weightless_bank,
                                 self_contained_blob,
                                 (weightless_bank || self_contained_blob) && ggml_openvino_self_contained_mmap_enabled(),
                                 no_kv_cache,
                                 ggml_openvino_getenv_int("GGML_OPENVINO_DUMP_IR") != 0,
                                 static_cast<long long>(ggml_time_us())};
    if (!entry->ptr && entry->variants.empty()) {
        entry->kv_only_prefill = kv_only_prefill;
        entry->decode_unfold = ggml_openvino_npu_decode_config(compile_config, device).count("NPUW_UNFOLD_IREQS") != 0;
        if (!model_cache_dir.empty()) {
            entry->cache_base_extra = static_cache_base_extra(weightless_bank, kv_only_prefill, no_kv_cache);
        }
        if (weightless_bank) {
            // Only a graph exported with weights differing from the model file has its own file.
            static_select_weights(args, *entry, /*own=*/true);
            if (!ggml_openvino_model_cache_weights_valid(entry->weights_path)) {
                static_select_weights(args, *entry, /*own=*/false);
            }
        }
    }

    // The model this call runs. Decode: the KV window of the next decode position (the full context without decode
    // KV windows, or the flat-KV physical window).
    const int decode_attn_size =
        has_flat_kv ? c_params.attention_size : (decode_bucket > 0 ? decode_window : m_params.ctx_per_seq);
    const ov_static_variant_key decode_key{false, 1, decode_attn_size, c_params.attention_size_swa, 1};
    ov_static_variant_key needed = decode_key;
    if (is_prefill) {
        // The output count is part of the static prefill shape (more than 1 only for llama-perplexity).
        needed = {true, prefill_chunk_size, c_params.attention_size, c_params.attention_size_swa, c_params.output_len};
        if (!has_flat_kv && ggml_openvino_kv_slice_enabled() && !ggml_openvino_npu_kv_head_major_enabled()) {
            // A larger loaded prefill model also serves a smaller attended length: the extra KV rows are masked, as
            // with the power-of-two rounding. Head-major KV is bound at the storage size, so it keeps the exact
            // match. The map order makes the first match the smallest.
            for (const auto & [k, v] : entry->variants) {
                if (k.prefill && k.prefill_chunk == needed.prefill_chunk && k.output_len == needed.output_len &&
                    k.attention_size >= needed.attention_size && k.attention_size_swa >= needed.attention_size_swa) {
                    needed = k;
                    break;
                }
            }
        }
    }

    // With a model cache and decode KV windows, the first prefill call exports (or imports) the prefill model of every
    // KV window; the first call loads every decode model, as a growing sequence switches between them.
    const bool prepare_prefill =
        is_prefill && weightless_bank && decode_bucket > 0 && !has_flat_kv && !entry->prefill_prepared;
    const bool prepare_decode = !no_kv_cache && !has_flat_kv && !entry->decode_prepared;
    std::vector<ov_static_variant_key> keys;
    if (prepare_prefill) {
        keys = static_variant_keys(args, true);
    }
    if (prepare_decode) {
        for (const auto & k : static_variant_keys(args, false)) {
            keys.push_back(k);
        }
    }
    for (const auto & k : {needed, decode_key}) {
        if ((k.prefill || !no_kv_cache) && std::find(keys.begin(), keys.end(), k) == keys.end()) {
            keys.push_back(k);
        }
    }
    decoder_end_time = ggml_time_us();
    graph_profile profile(*r_ctx, "static", is_prefill ? "prefill" : "decode", &needed);
    if (std::any_of(keys.begin(), keys.end(), [&](const auto & k) { return entry->variants.count(k) == 0; })) {
        if (!weightless_bank && !has_flat_kv && is_prefill && entry->variants.count(needed) == 0) {
            // Without a model cache, keep one prefill model: each loaded prefill model keeps NPU memory for its
            // inferences, and next to a second one the NPU can run out
            // (pfnAppendGraphExecute: ZE_RESULT_ERROR_UNINITIALIZED). Whisper decoders are small and change their
            // prefill size from call to call, so theirs stay loaded.
            for (auto it = entry->variants.begin(); it != entry->variants.end();) {
                it = it->first.prefill ? entry->variants.erase(it) : std::next(it);
            }
        }
        std::lock_guard<std::mutex> compile_lock(r_ctx->compiled_cache->mutex);
        static_load_variants(args, *entry, keys, needed, profile);
        if (entry->kv_only_prefill && is_prefill) {
            GGML_LOG_INFO("ggml-openvino: KV-only prefill model (outputs via one decode step)\n");
        }
    } else {
        cache_hit = true;
        profile.event("instance_hit", &needed);
    }
    entry->prefill_prepared |= prepare_prefill;
    entry->decode_prepared |= prepare_decode;
    conversion_end_time = compile_end_time = ggml_time_us();

    // A request is created on first use. One prefill request at a time: each holds NPU memory for its inferences.
    auto variant_with_request = [&](const ov_static_variant_key & k) -> ov_static_variant & {
        auto & v = entry->variants.at(k);
        if (!v.request) {
            if (k.prefill) {
                for (auto & [other_key, other] : entry->variants) {
                    if (other_key.prefill) {
                        other.request.reset();
                    }
                }
            }
            try {
                v.request = std::make_shared<ov::InferRequest>(v.model.create_infer_request());
            } catch (const std::exception & e) {
                if (!v.device_routed) {
                    throw;
                }
                throw moe_device_routed_error("the creation of the infer request", e.what());
            }
        }
        return v;
    };
    const auto & variant = variant_with_request(needed);
    infer_request = variant.request;
    const auto & ov_input_names_local = variant.input_names;
    const auto & ov_output_names_local = variant.output_names;

    if (is_prefill) {
        c_params.attention_size = needed.attention_size;
        c_params.attention_size_swa = needed.attention_size_swa;
    }
    if (!entry->ptr) {
        auto weight_names = get_weight_names(cgraph);
        entry->ptr = std::make_shared<GgmlOvDecoder>(cgraph, m_params, c_params, weight_names, is_static, stateful,
                                                     false, is_prefill, prefill_chunk_size);
        entry->ptr->device = device;
        ggml_decoder = entry->ptr;
    } else {
        ggml_decoder = entry->ptr;
        const int prev_attn = ggml_decoder->get_compute_params().attention_size;
        ggml_decoder->m_is_prefill = is_prefill;
        // The chunk of a cacheless graph is its token count, which changes from call to call.
        ggml_decoder->m_prefill_chunk_size = prefill_chunk_size;
        ggml_decoder->set_model_params(m_params);
        ggml_decoder->set_compute_params(c_params);
        if (old_m_params.kv_buffer_changed(m_params) || !ggml_decoder->is_bound_to(cgraph) ||
            (has_flat_kv && prev_attn != c_params.attention_size)) {
            ggml_decoder->update_io(cgraph);
        }
        ggml_decoder->add_extra_inputs();
    }

    // On-demand KV: grow the storage to this call's KV window before binding, so every view of the call
    // (KV inputs, HFA past, KV outputs) addresses the same storage.
    bool kv_grew = false;
    size_t kv_rows = 0;
    if (ggml_openvino_npu_kv_on_demand_enabled()) {
        for (const auto & input_name : ov_input_names_local) {
            // A transposed-V HFA prefill only takes V through its past input; resolve it to the cache input.
            std::string name = input_name;
            if (input_name.rfind("ggml_hfa_past_", 0) == 0) {
                const std::string cache_name = input_name.substr(strlen("ggml_hfa_past_"));
                for (const auto & [model_input, _] : ggml_decoder->get_model_inputs()) {
                    if (model_input.substr(0, model_input.find('#')) == cache_name) {
                        name = model_input;
                        break;
                    }
                }
            }
            if (name.rfind("cache_k_l", 0) == 0 || name.rfind("cache_v_l", 0) == 0) {
                const auto * kv_tensor = ggml_decoder->get_input_ggml_tensor(name);
                size_t heads =
                    ggml_openvino_npu_kv_head_major_enabled() ? ggml_decoder->get_n_heads_kv_for_tensor(kv_tensor) : 0;
                if (heads > 0 && name.rfind("cache_v_l", 0) == 0) {
                    // [heads][head_size][rows] is head-major storage with one "head" per channel.
                    heads = static_cast<size_t>(kv_tensor->ne[0]);
                }
                kv_rows = get_static_attention_size(ggml_decoder, name);
                kv_grew |= ggml_openvino_kv_storage_reserve(kv_tensor->data, kv_rows, heads);
            }
        }
    }

    struct flat_kv_append_output {
        size_t output_index;
        GgmlOvDecoder::FlatKvSliceInfo slice;
    };
    auto bind_flat_kv_append_output = [&](size_t output_index, const std::string & name,
                                          std::vector<flat_kv_append_output> & append_outputs) -> bool {
        auto append_slice = ggml_decoder->get_flat_kv_append_slice(name);
        if (!append_slice) {
            return false;
        }
        const auto expected_shape = infer_request->get_output_tensor(output_index).get_shape();
        auto & scratch = ggml_decoder->runtime_output_scratch[name];
        if (!scratch || scratch.get_element_type() != append_slice->type || scratch.get_shape() != expected_shape) {
            scratch = ov::Tensor(append_slice->type, expected_shape);
        }
        infer_request->set_output_tensor(output_index, scratch);
        append_outputs.push_back({output_index, *append_slice});
        return true;
    };
    auto writeback_flat_kv_append_outputs = [&](const std::vector<flat_kv_append_output> & append_outputs,
                                                int64_t row_offset, size_t n_rows) {
        const int64_t write_head =
            static_cast<int64_t>(ggml_decoder->get_compute_params().flat_kv_write_head) + row_offset;
        for (const auto & ao : append_outputs) {
            const auto out_tensor = infer_request->get_output_tensor(ao.output_index);
            const size_t row_bytes = ao.slice.runtime_shape[2] * ao.slice.runtime_shape[3] * ao.slice.type.size();
            uint8_t * dst = static_cast<uint8_t *>(ao.slice.base->data) + ao.slice.byte_offset +
                            static_cast<size_t>(write_head) * row_bytes;
            std::memcpy(dst, out_tensor.data(), n_rows * row_bytes);
        }
    };

    if (is_prefill) {
        const int64_t inp_len = input_tokens;
        // Transposed-V HFA prefill outputs each chunk's V^T rows (see set_rows); they are copied into the cache here.
        const bool vt_rows = ggml_openvino_npu_kv_head_major_enabled() && ggml_openvino_npu_hfa_prefill_enabled();
        auto is_vt_rows_output = [&](const std::string & name) {
            if (!vt_rows || name.rfind("cache_v_l", 0) != 0) {
                return false;
            }
            const auto layer = extract_layer_from_name(name);
            return layer.has_value() && !ggml_decoder->is_swa_layer(*layer);
        };
        const auto vt_rows_indices =
            vt_rows ? set_rows_indices(cgraph) : std::map<const ggml_tensor *, const ggml_tensor *>();
        for (int chunk_index = 0; chunk_index * prefill_chunk_size < inp_len; chunk_index++) {
            const int64_t chunk_start = static_cast<int64_t>(chunk_index) * prefill_chunk_size;
            const int64_t chunk_valid_len = std::min<int64_t>(prefill_chunk_size, inp_len - chunk_start);
            for (size_t i = 0; i < ov_input_names_local.size(); i++) {
                const auto & param_name = ov_input_names_local[i];
                auto input_tensor = get_ov_input_tensor_static_prefill(ggml_decoder, param_name, chunk_index);
                infer_request->set_input_tensor(i, input_tensor);

                if (debug_input_enabled()) {
                    const auto input_tensor = infer_request->get_input_tensor(i);
                    print_input_tensor_info(param_name, input_tensor);
                }
            }

            struct chunked_output {
                size_t output_index;
                ggml_tensor * tensor;
                size_t outer_planes;
                size_t inner_bytes;
            };
            std::vector<chunked_output> chunked_outputs;
            std::vector<flat_kv_append_output> flat_kv_append_outputs;
            for (size_t i = 0; i < ov_output_names_local.size(); i++) {
                if (bind_flat_kv_append_output(i, ov_output_names_local[i], flat_kv_append_outputs)) {
                    continue;
                }
                if (auto flat_kv = try_make_flat_kv_slice_tensor(ggml_decoder, ov_output_names_local[i])) {
                    infer_request->set_output_tensor(i, *flat_kv);
                    continue;
                }
                const auto & model_outputs = ggml_decoder->get_model_outputs();
                auto model_output_it = model_outputs.find(ov_output_names_local[i]);
                if (model_output_it == model_outputs.end()) {
                    continue;
                }
                auto * ggml_tensor = model_output_it->second;
                if (ggml_nbytes(ggml_tensor) == 0) {
                    // Zero-row in-place writeback (e.g. the empty s_copy defrag remainder). The OV
                    // Result is the full cache, so binding it over this 0-byte buffer overflows it.
                    continue;
                }
                if (is_vt_rows_output(ov_output_names_local[i])) {
                    continue;
                }
                const auto expected_shape = infer_request->get_output_tensor(i).get_shape();
                const auto out_type = ggml_decoder->get_ov_type(ggml_tensor);
                const size_t expected_bytes = ov::shape_size(expected_shape) * out_type.size();
                const size_t ggml_bytes = ggml_nbytes(ggml_tensor);
                if (expected_bytes != ggml_bytes && expected_shape.size() == 4 && ggml_is_contiguous(ggml_tensor)) {
                    const size_t chunk_sz = static_cast<size_t>(prefill_chunk_size);
                    const bool axis2_match = expected_shape[2] == chunk_sz &&
                                             ggml_tensor->ne[1] == inp_len &&
                                             expected_shape[3] == static_cast<size_t>(ggml_tensor->ne[0]);
                    const bool axis3_match = !axis2_match && expected_shape[3] == chunk_sz &&
                                             ggml_tensor->ne[0] == inp_len &&
                                             expected_shape[2] == static_cast<size_t>(ggml_tensor->ne[1]);
                    if (axis2_match || axis3_match) {
                        const size_t outer_planes = axis2_match ?
                                                        expected_shape[0] * expected_shape[1] :
                                                        expected_shape[0] * expected_shape[1] * expected_shape[2];
                        const size_t inner_bytes = axis2_match ? expected_shape[3] * out_type.size() : out_type.size();
                        const size_t row_bytes = outer_planes * inner_bytes;
                        if (ggml_bytes != static_cast<size_t>(inp_len) * row_bytes) {
                            throw std::runtime_error("ggml-openvino: static prefill output " +
                                                     ov_output_names_local[i] + " size mismatch: expected " +
                                                     std::to_string(inp_len * row_bytes) + " bytes, got " +
                                                     std::to_string(ggml_bytes));
                        }
                        auto & scratch = ggml_decoder->runtime_output_scratch[ov_output_names_local[i]];
                        if (!scratch || scratch.get_element_type() != out_type ||
                            scratch.get_shape() != expected_shape) {
                            scratch = ov::Tensor(out_type, expected_shape);
                        }
                        infer_request->set_output_tensor(i, scratch);
                        chunked_outputs.push_back({i, ggml_tensor, outer_planes, inner_bytes});
                        continue;
                    }
                }
                auto output_tensor = create_ov_output_tensor(ggml_decoder, infer_request, i, ggml_tensor);
                infer_request->set_output_tensor(i, output_tensor);
            }

            ov_raw_infer_start = ggml_time_us();
            infer_request->infer();
            const int64_t chunk_infer_us = ggml_time_us() - ov_raw_infer_start;
            ov_raw_infer_total += chunk_infer_us;

            writeback_flat_kv_append_outputs(flat_kv_append_outputs, chunk_start, static_cast<size_t>(chunk_valid_len));

            for (const auto & co : chunked_outputs) {
                const auto out_tensor = infer_request->get_output_tensor(co.output_index);
                const char * src_base = static_cast<const char *>(out_tensor.data());
                char * dst_base = static_cast<char *>(co.tensor->data);
                const size_t copy_bytes = static_cast<size_t>(chunk_valid_len) * co.inner_bytes;
                for (size_t p = 0; p < co.outer_planes; ++p) {
                    std::memcpy(dst_base +
                                    (p * static_cast<size_t>(inp_len) + static_cast<size_t>(chunk_start)) *
                                        co.inner_bytes,
                                src_base + p * static_cast<size_t>(prefill_chunk_size) * co.inner_bytes, copy_bytes);
                }
            }

            if (vt_rows) {
                const size_t base_row = static_cast<size_t>(chunk_start);
                const size_t valid = static_cast<size_t>(chunk_valid_len);
                const auto & model_outputs = ggml_decoder->get_model_outputs();
                for (size_t i = 0; i < ov_output_names_local.size(); i++) {
                    if (!is_vt_rows_output(ov_output_names_local[i])) {
                        continue;
                    }
                    const auto * kv_tensor = model_outputs.at(ov_output_names_local[i]);
                    const auto * idx = vt_rows_indices.at(kv_tensor);
                    auto row_index = [&](size_t r) {
                        return row_index_at(idx, base_row + r);
                    };
                    const auto rows = infer_request->get_output_tensor(i);
                    for (size_t r0 = 0; r0 < valid;) {
                        const int64_t dst0 = row_index(r0);
                        size_t len = 1;
                        while (r0 + len < valid && row_index(r0 + len) == dst0 + static_cast<int64_t>(len)) {
                            ++len;
                        }
                        if (!ggml_openvino_kv_storage_write_rows(kv_tensor->data, rows.data(), rows.get_shape()[3], r0,
                                                                 static_cast<size_t>(dst0), len)) {
                            throw std::runtime_error("ggml-openvino: transposed V rows need head-major KV storage");
                        }
                        r0 += len;
                    }
                }
            }
            if (ggml_openvino_getenv_int("GGML_OPENVINO_PROFILING")) {
                fprintf(stderr,
                        "GGML OpenVINO profiling: prefill chunk %d: valid_len=%lld, padded_len=%d, logical_history=%lld, raw infer=%.3f ms\n",
                        chunk_index, static_cast<long long>(chunk_valid_len), prefill_chunk_size,
                        static_cast<long long>(chunk_start), chunk_infer_us / 1000.0);
            }

            if (debug_output_enabled()) {
                for (size_t i = 0; i < ov_output_names_local.size(); i++) {
                    const auto output_tensor = infer_request->get_output_tensor(i);
                    print_output_tensor_info(ov_output_names_local[i], output_tensor, nullptr);
                }
            }
        }

        if (entry->kv_only_prefill) {
            // The prefill model only filled the KV cache. Compute the outputs of the requested token by running the
            // decode model on it: it rewrites that token's KV rows with the same values and runs the layers the
            // prefill model dropped, reading the now complete cache.
            const ggml_tensor * out_ids = nullptr;
            for (const auto & [name, info] : ggml_decoder->get_model_inputs()) {
                const ggml_tensor * tensor = ggml_decoder->get_input_ggml_tensor(name);
                // gemma-4's inp_prune_keep indexes the gathered rows, not the rows of the graph
                if (tensor != nullptr && tensor != ggml_decoder->get_model_params().prune_keep &&
                    GgmlOvDecoder::is_output_idx(tensor, ggml_decoder->get_tensor_used_op(tensor))) {
                    out_ids = tensor;
                    break;
                }
            }
            const int64_t n_outputs = out_ids != nullptr ? out_ids->ne[0] : 0;
            std::string kv_only_error;
            if (n_outputs > 1) {
                kv_only_error = "the batch needs " + std::to_string(n_outputs) + " output tokens";
            } else if (n_outputs == 1) {
                const int64_t row = static_cast<const int32_t *>(out_ids->data)[0];
                const ComputeParams prefill_c_params = ggml_decoder->get_compute_params();
                ggml_decoder->m_is_prefill = false;
                try {
                    // Run the decode model of the KV window the next decode step uses (it covers the output
                    // token); its inputs are sized by the decoder's attention size.
                    auto & step = variant_with_request(decode_key);
                    auto step_request = step.request;
                    auto step_c_params = prefill_c_params;
                    step_c_params.attention_size = decode_key.attention_size;
                    step_c_params.attention_size_swa = decode_key.attention_size_swa;
                    ggml_decoder->set_compute_params(step_c_params);
                    const auto & compiled_inputs = step.model.inputs();
                    for (size_t i = 0; i < step.input_names.size(); i++) {
                        const auto & name = step.input_names[i];
                        auto input_tensor = get_ov_input_tensor_static_decode(ggml_decoder, name, row);
                        if (input_tensor.get_shape() != compiled_inputs[i].get_shape()) {
                            throw std::runtime_error("decode input " + name + " has shape " +
                                                     input_tensor.get_shape().to_string() + ", expected " +
                                                     compiled_inputs[i].get_shape().to_string());
                        }
                        step_request->set_input_tensor(i, input_tensor);
                    }
                    const auto & model_outputs = ggml_decoder->get_model_outputs();
                    std::vector<std::pair<size_t, const ggml_tensor *>> kv_row_outputs;
                    for (size_t i = 0; i < step.output_names.size(); i++) {
                        auto it = model_outputs.find(step.output_names[i]);
                        if (it == model_outputs.end() || ggml_nbytes(it->second) == 0) {
                            continue;
                        }
                        if (is_kv_row_output(*step_request, i, it->second)) {
                            kv_row_outputs.emplace_back(i, it->second);
                            continue;
                        }
                        step_request->set_output_tensor(
                            i, create_ov_output_tensor(ggml_decoder, step_request, i, it->second));
                    }
                    const int64_t decode_start = ggml_time_us();
                    step_request->infer();
                    write_kv_rows(*step_request, kv_row_outputs, cgraph, static_cast<size_t>(row));
                    const int64_t decode_us = ggml_time_us() - decode_start;
                    ov_raw_infer_total += decode_us;
                    if (ggml_openvino_getenv_int("GGML_OPENVINO_PROFILING")) {
                        profile.event("kv_output", &decode_key, step_request.get());
                        fprintf(stderr,
                                "GGML OpenVINO profiling: KV-only prefill output step: row=%lld, kv_window=%d, raw "
                                "infer=%.3f ms\n",
                                static_cast<long long>(row), ggml_decoder->get_compute_params().attention_size,
                                decode_us / 1000.0);
                    }
                } catch (const std::exception & e) {
                    kv_only_error = e.what();
                }
                ggml_decoder->set_compute_params(prefill_c_params);
                ggml_decoder->m_is_prefill = true;
            }
            if (!kv_only_error.empty()) {
                // Fall back to the full prefill: drop this backend's requests and run the graph again. The KV-only prefill
                // has already written the batch's KV rows, and the full prefill writes the same values.
                GGML_LOG_WARN("ggml-openvino: KV-only prefill cannot compute the outputs (%s); using the full prefill\n",
                              kv_only_error.c_str());
                g_kv_only_prefill_failed = true;
                {
                    std::lock_guard<std::mutex> map_lock(r_ctx->ctx_mutex);
                    r_ctx->clear_caches_locked();
                }
                // Free the KV-only models before the full ones are built.
                infer_request.reset();
                entry->variants.clear();
                entry->ptr.reset();
                profile.complete = true;
                profile.event("retry", &needed);
                return ov_graph_compute_static(cgraph, r_ctx);
            }
        }
        infer_end_time = ggml_time_us();
    } else {
        if (ggml_openvino_npu_decode_lean_state_enabled() &&
            ggml_decoder->get_compute_params().cache_rs_reset_len > 0) {
            // The decode graph has no reset Select: clear the rows to reset in the caches here
            const auto & cp = ggml_decoder->get_compute_params();
            for (const auto & name : ov_input_names_local) {
                if (ggml_decoder->get_model_inputs().count(name) == 0) {
                    continue;
                }
                const auto * cache = ggml_decoder->get_input_ggml_tensor(name);
                if (GgmlOvDecoder::is_recurrent_cache(cache) && cache->data != nullptr) {
                    std::memset(static_cast<char *>(cache->data) + cp.cache_rs_reset_idx * cache->nb[1], 0,
                                cp.cache_rs_reset_len * cache->nb[1]);
                }
            }
        }
        for (size_t i = 0; i < ov_input_names_local.size(); i++) {
            const auto & param_name = ov_input_names_local[i];
            auto input_tensor = get_ov_input_tensor_static_decode(ggml_decoder, param_name);
            infer_request->set_input_tensor(i, input_tensor);

            if (debug_input_enabled()) {
                const auto input_tensor = infer_request->get_input_tensor(i);
                print_input_tensor_info(param_name, input_tensor);
            }
        }

        std::vector<std::pair<size_t, const ggml_tensor *>> kv_row_outputs;
        std::vector<flat_kv_append_output> flat_kv_append_outputs;
        for (size_t i = 0; i < ov_output_names_local.size(); i++) {
            if (bind_flat_kv_append_output(i, ov_output_names_local[i], flat_kv_append_outputs)) {
                continue;
            }
            if (auto flat_kv = try_make_flat_kv_slice_tensor(ggml_decoder, ov_output_names_local[i])) {
                infer_request->set_output_tensor(i, *flat_kv);
                continue;
            }
            const auto & model_outputs = ggml_decoder->get_model_outputs();
            auto model_output_it = model_outputs.find(ov_output_names_local[i]);
            if (model_output_it == model_outputs.end()) {
                continue;
            }
            auto * ggml_tensor = model_output_it->second;
            if (ggml_nbytes(ggml_tensor) == 0) {
                continue;
            }
            if (is_kv_row_output(*infer_request, i, ggml_tensor)) {
                kv_row_outputs.emplace_back(i, ggml_tensor);
                continue;
            }
            auto output_tensor = create_ov_output_tensor(ggml_decoder, infer_request, i, ggml_tensor);
            infer_request->set_output_tensor(i, output_tensor);
        }

        ov_raw_infer_start = ggml_time_us();
        infer_request->infer();
        write_kv_rows(*infer_request, kv_row_outputs, cgraph, 0);
        infer_end_time = ggml_time_us();
        ov_raw_infer_total = infer_end_time - ov_raw_infer_start;

        writeback_flat_kv_append_outputs(flat_kv_append_outputs, 0, 1);

        if (debug_output_enabled()) {
            for (size_t i = 0; i < ov_output_names_local.size(); i++) {
                const auto output_tensor = infer_request->get_output_tensor(i);
                print_output_tensor_info(ov_output_names_local[i], output_tensor, nullptr);
            }
        }
    }

    ggml_decoder->mark_flat_kv_transposed_writes();

    if (kv_grew) {
        GGML_LOG_INFO("ggml-openvino: on-demand KV storage moved to cover a %zu-row window\n", kv_rows);
        // Idle requests still bound to the previous KV storage keep it (and their own buffers) alive: drop them, they
        // are recreated on next use.
        for (auto & [k, v] : entry->variants) {
            if (v.request != infer_request) {
                v.request.reset();
            }
        }
    }

    if (profile.enabled) {
        profile.complete = true;
        profile.event("summary", &needed, infer_request.get());
        GGML_LOG_INFO("\nGGML OpenVINO Backend: \n");
        GGML_LOG_INFO("  - Graph decoder time: %.3f ms \n", (decoder_end_time - start_time) / 1000.0);
        if (!cache_hit) {
            GGML_LOG_INFO("  - Graph variant preparation time: %.3f ms\n",
                          (conversion_end_time - decoder_end_time) / 1000.0);
            GGML_LOG_INFO("  - Graph compile time: NA\n");
        }
        GGML_LOG_INFO("  - Graph inference time: %.3f ms \n", (infer_end_time - compile_end_time) / 1000.0);
        GGML_LOG_INFO("  - OV raw infer time: %.3f ms \n", ov_raw_infer_total / 1000.0);
    }

    // The compiled models hold their own copy of the weights, so drop the host copy. A new compile writes it again
    // from the model file first (static_load_variants). Releasing in the call that compiled keeps the cost in the load.
    if (!cache_hit && ggml_openvino_npu_release_weights_enabled()) {
        std::lock_guard<std::mutex> compile_lock(r_ctx->compiled_cache->mutex);
        ggml_openvino_release_weight_buffers();
    }

    return GGML_STATUS_SUCCESS;
}
}  // namespace

// Drop unselected branches except pure top-k sampling. Keeping those branches gives MTP a stable
// model interface as active slots change; inactive results use private output buffers.
static ggml_cgraph * get_compute_graph(ggml_cgraph * cgraph, ov_runtime_context & r_ctx, bool stable_sampling) {
    auto is_skipped = [](const ggml_tensor * node) {
        return node->op != GGML_OP_NONE && !(node->flags & GGML_TENSOR_FLAG_COMPUTE);
    };
    if (std::none_of(cgraph->nodes, cgraph->nodes + cgraph->n_nodes, is_skipped)) {
        return cgraph;
    }
    std::unordered_set<const ggml_tensor *> retained;
    if (stable_sampling) {
        auto use_count = [&](const ggml_tensor * node) {
            return cgraph->use_counts[ggml_hash_find(&cgraph->visited_hash_set, node)];
        };
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const auto * scores = cgraph->nodes[i];
            if (scores->op != GGML_OP_GET_ROWS || !GgmlOvDecoder::is_sampling_top_k(scores->src[1])) {
                continue;
            }
            const auto * top_k = scores->src[1];
            const auto * flat = top_k->src[0];
            const auto * rows = scores->src[0];
            if (!rows || rows->op != GGML_OP_RESHAPE || rows->src[0] != flat ||
                use_count(scores) != 0 || use_count(top_k) != 1 || use_count(rows) != 1 ||
                use_count(flat) != 2 || use_count(flat->src[0]) != 1) {
                continue;
            }
            // Retain only read-only top-k chains. Stateful samplers must keep their branch selection semantics.
            std::vector<const ggml_tensor *> pending = {scores};
            while (!pending.empty()) {
                const auto * node = pending.back();
                pending.pop_back();
                if (!is_skipped(node) || !retained.insert(node).second) {
                    continue;
                }
                for (const auto * src : node->src) {
                    if (src) {
                        pending.push_back(src);
                    }
                }
            }
        }
    }
    auto & compute = r_ctx.compute_graphs[cgraph];
    compute.nodes.clear();
    std::copy_if(cgraph->nodes, cgraph->nodes + cgraph->n_nodes, std::back_inserter(compute.nodes),
                 [&](const ggml_tensor * node) { return !is_skipped(node) || retained.count(node); });
    compute.graph = *cgraph;
    compute.graph.nodes = compute.nodes.data();
    compute.graph.n_nodes = (int) compute.nodes.size();
    return &compute.graph;
}

// Both execution paths first reuse this backend's decoder/request via graph_key and compatibility checks.
// On a local miss, the dynamic path looks up compiled_graph_key in the shared compilation cache, compiles if
// needed, then creates a private request. The static path compiles its own variants for each backend.
// The shared lock covers compilation and frontend cleanup, never inference.
enum ggml_status ov_graph_compute(ggml_cgraph * cgraph, ggml_backend_t backend) {
    ggml_backend_openvino_context * ctx = (ggml_backend_openvino_context *) backend->context;
    try {
        if (ggml_openvino_getenv_int("GGML_OPENVINO_DUMP_CGRAPH")) {
            std::string filename = "cgraph_ov.txt";
            GgmlOvDecoder::dump_cgraph(cgraph, filename);
        }

        const auto is_static = ggml_openvino_is_static();

        GGML_ASSERT(ctx->runtime_context != nullptr);
        std::shared_ptr<ov_runtime_context> r_ctx = std::static_pointer_cast<ov_runtime_context>(ctx->runtime_context);
        std::lock_guard<std::mutex> execution_lock(r_ctx->execution_mutex);
        cgraph = get_compute_graph(cgraph, *r_ctx, !is_static && !r_ctx->stateful);

        // Layout-only splits have no results to compile. Quantized KV permutations
        // still need the decoder's cross-backend flash attention check.
        const auto layout_only = [](const ggml_tensor * node) {
            return ggml_op_is_empty(node->op) &&
                   !(node->op == GGML_OP_PERMUTE && GgmlOvDecoder::is_quantized_kvcache(node->view_src));
        };
        if (std::all_of(cgraph->nodes, cgraph->nodes + cgraph->n_nodes, layout_only)) {
            return GGML_STATUS_SUCCESS;
        }

        // A node that computes into another tensor's memory (CPY, SET_ROWS, the in-place ops) changes a buffer that is not the graph's own. Count it, for the copies the backend keeps of such a buffer (ggml_openvino_kv_heads_tensor).
        for (int i = 0; i < cgraph->n_nodes; i++) {
            const ggml_tensor * node = cgraph->nodes[i];
            if (node->view_src != nullptr && node->op != GGML_OP_VIEW && node->op != GGML_OP_RESHAPE &&
                node->op != GGML_OP_PERMUTE && node->op != GGML_OP_TRANSPOSE) {
                ggml_openvino_buffer_mark_written(node->view_src);
            }
        }

        return is_static ? ov_graph_compute_static(cgraph, r_ctx) : ov_graph_compute_dynamic(cgraph, r_ctx);
    } catch (const ov::Exception & e) {
        GGML_LOG_ERROR("GGML OpenVINO backend ov::Exception: %s\n", e.what());
        // A plugin reports a property it rejects as a failed internal check that does not name the property
        const std::string overrides = ggml_openvino_config_overrides_in_use();
        if (!overrides.empty()) {
            GGML_LOG_ERROR("GGML OpenVINO backend: plugin properties from the environment: %s\n", overrides.c_str());
        }
        if (ggml_openvino_getenv_int("GGML_OPENVINO_PROFILING")) {
            fprintf(stderr, "GGML OpenVINO profiling: ov::Exception: %s\n", e.what());
        }
        return GGML_STATUS_FAILED;
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("GGML OpenVINO backend std::exception: %s\n", e.what());
        // moe_device_routed_error rewraps a plugin error as a std::runtime_error
        const std::string overrides = ggml_openvino_config_overrides_in_use();
        if (!overrides.empty()) {
            GGML_LOG_ERROR("GGML OpenVINO backend: plugin properties from the environment: %s\n", overrides.c_str());
        }
        if (ggml_openvino_getenv_int("GGML_OPENVINO_PROFILING")) {
            fprintf(stderr, "GGML OpenVINO profiling: std::exception: %s\n", e.what());
        }
        return GGML_STATUS_FAILED;
    } catch (...) {
        GGML_LOG_ERROR("GGML OpenVINO backend unknown exception\n");
        if (ggml_openvino_getenv_int("GGML_OPENVINO_PROFILING")) {
            fprintf(stderr, "GGML OpenVINO profiling: unknown exception\n");
        }
        return GGML_STATUS_FAILED;
    }
}

// Detect whether a cgraph is a split subgraph or not.
// Step 1 compares each node's recorded use_count with actual fan-out references in node->src.
// Step 2 verifies that node inputs come from model nodes/weights/leafs; external sources imply split.
bool is_model_splitted(ggml_cgraph * cgraph) {
    static const bool fallback_enabled = ggml_openvino_getenv_int("GGML_OPENVINO_ENABLE_FALLBACK") != 0;
    if (!fallback_enabled) {
        return false;
    }

    // Backend op tests execute each node through ggml_graph_view(), which preserves the original
    // graph use_counts while exposing only one node. Treat those single-node views as regular
    // naive graphs so intermediate ops do not look like split-model fragments.
    if (cgraph->n_nodes <= 1 && cgraph->n_leafs == 0) {
        return false;
    }

    // check the nodes of the model are used by the following nodes, through compare the node's use count and the count of nodes that use it as input. If does not match, return true, else return false.
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        int use_count = cgraph->use_counts[ggml_hash_find(&cgraph->visited_hash_set, node)];
        // TODO: this is a workround for the tests case from llama.cpp, fix should from the root cause in the future.
        if ((cgraph->n_nodes <= 1 && use_count == 0) ||
            (cgraph->n_nodes <= 1 && node->op == GGML_OP_VIEW && use_count == 1 && node->src[0] != nullptr &&
             node->src[0]->op == GGML_OP_NONE)) {
            return false;
        }
        if (cgraph->n_nodes == 1 &&
            (cgraph->nodes[0]->op == GGML_OP_TRANSPOSE || cgraph->nodes[0]->op == GGML_OP_PERMUTE)) {
            return false;
        }
        int input_use_count = 0;
        for (int j = 0; j < cgraph->n_nodes; j++) {
            ggml_tensor * other_node = cgraph->nodes[j];
            for (int k = 0; k < GGML_MAX_SRC; k++) {
                if (other_node->src[k] == node) {
                    input_use_count++;
                }
            }
        }
        if (use_count != input_use_count && node->op != GGML_OP_NONE) {
            return true;
        }
    }
    // if all nodes's src node's src is not come from the nodes in the model, we think the model is splitted. This is a complementary check for the above check, because for some special case like the output node is not used by any node, the use count and input use count are both 0, we can not determine whether the model is splitted or not just based on the first check.
    // Only weight-name membership is needed below. With GGML_OPENVINO_REDUCE_COMPILE_MEM
    // use the name-only collector (no weight extraction); otherwise keep the original
    // behavior of building (naive) weight nodes and take their names.
    std::set<std::string> model_weights;
    if (ggml_openvino_reduce_compile_mem_enabled()) {
        model_weights = GgmlOvDecoder::collect_weight_names(cgraph);
    } else {
        for (const auto & kv : GgmlOvDecoder::create_weight_nodes(cgraph, true)) {
            model_weights.insert(kv.first);
        }
    }
    std::set<ggml_tensor *> model_nodes(cgraph->nodes, cgraph->nodes + cgraph->n_nodes);
    // leaf nodes
    std::set<ggml_tensor *> model_leafs(cgraph->leafs, cgraph->leafs + cgraph->n_leafs);
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            ggml_tensor * src = node->src[j];
            // the src is also not the model weights, we think the model is splitted.
            // the src is also not in model leafs, we think the model is splitted.
            if (src != nullptr && model_nodes.find(src) == model_nodes.end() &&
                model_weights.find(std::string(src->name)) == model_weights.end() &&
                model_leafs.find(src) == model_leafs.end()) {
                if (GgmlOvDecoder::is_inp_tok(src, node)) {
                    return false;
                }
                return true;
            }
        }
    }
    return false;
}

bool is_naive(ggml_cgraph * cgraph, bool is_static) {
    // Small graphs, and graphs without model weights (whole-graph op tests, -sm tensor reductions), are translated op by op; the model path relies on LLM graph patterns.
    // A small graph with a weight matmul (or conv via IM2COL + MUL_MAT, as in Whisper's conv frontend) is a part of a model. The dynamic path uses the model path for it; the static path needs a whole model.
    auto is_weight_tensor = [](const ggml_tensor * t) {
        while (t != nullptr && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        if (t != nullptr && t->view_src != nullptr) {
            t = t->view_src;
        }
        return t != nullptr && t->buffer != nullptr && t->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    };
    constexpr int naive_graph_size_threshold = 20;
    int count = 0;
    bool has_weights = false;
    bool has_weight_matmul = false;
    bool has_weight_im2col = false;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_NONE) {
            count++;
        }
        for (int j = 0; j < GGML_MAX_SRC && !has_weights; j++) {
            has_weights = is_weight_tensor(node->src[j]);
        }
        has_weight_matmul =
            has_weight_matmul ||
            ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) &&
             (is_weight_tensor(node->src[0]) || is_weight_tensor(node->src[1]))) ||
            (node->op == GGML_OP_IM2COL && is_weight_tensor(node->src[0]));
        has_weight_im2col = has_weight_im2col || (node->op == GGML_OP_IM2COL && is_weight_tensor(node->src[0]));
    }
    return !has_weights ||
           (count < naive_graph_size_threshold && ((is_static && !has_weight_im2col) || !has_weight_matmul));
}

void print_input_tensor_info(const std::string & name, const ov::Tensor & input) {
    // GPU inputs can be device (USM) tensors, whose data() throws; print a host copy of those.
    const bool is_remote = input.is<ov::RemoteTensor>();
    ov::Tensor tensor = input;
    if (is_remote) {
        tensor = ov::Tensor(input.get_element_type(), input.get_shape());
        input.copy_to(tensor);
    }
    std::cout << "Input name: " << name << ", Input shape: " << tensor.get_shape() << ", Address: ";
    if (is_remote) {
        std::cout << "device";
    } else {
        std::cout << tensor.data();
    }
    std::cout << '\n';
    switch (tensor.get_element_type()) {
    case ov::element::f32: {
        if (name.find("self_kq_mask") == std::string::npos && name.find("KQ_mask") == std::string::npos) {
            std::cout << *(tensor.data<float>()) << '\n';
        } else {
            size_t rows = tensor.get_shape()[2];
            size_t cols = tensor.get_shape()[3];
            const float * data = tensor.data<float>();
            for (size_t i = 0; i < rows; ++i) {
                for (size_t j = 0; j < cols; ++j) {
                    float val = data[i * cols + j];
                    if (std::isinf(val) && val < 0) {
                        std::cout << std::setw(5) << "-inf";
                    } else {
                        std::cout << std::setw(5) << val;
                    }
                }
                std::cout << '\n';
            }
        }

        break;
    }
    case ov::element::f16:
        std::cout << *(tensor.data<ov::float16>()) << '\n';
        break;
    case ov::element::i32:
        for (size_t i = 0; i < tensor.get_size(); ++i) {
            std::cout << tensor.data<int32_t>()[i] << ' ';
        }
        std::cout << '\n';
        break;
    case ov::element::i64:
        for (size_t i = 0; i < tensor.get_size(); ++i) {
            std::cout << tensor.data<int64_t>()[i] << ' ';
        }
        std::cout << '\n';
        break;
    default:
        break;
    }
}

void print_output_tensor_info(const std::string & name, const ov::Tensor & tensor, const void * output_dst) {
    ov::Tensor host(tensor.get_element_type(), tensor.get_shape());
    tensor.copy_to(host);
    std::cout << "Output name: " << name << ", Output shape: " << tensor.get_shape() << ", Address: " << output_dst
              << '\n';

    auto print_float_stats = [](const std::string & type_name, size_t size, auto get_value) {
        if (size == 0) {
            return;
        }

        float first = get_value(0);
        float min = first;
        float max = first;
        size_t max_idx = 0;
        double sum = first;

        for (size_t i = 1; i < size; ++i) {
            float v = get_value(i);
            min = std::min(v, min);
            if (v > max) {
                max = v;
                max_idx = i;
            }
            sum += v;
        }
        double mean = sum / size;

        std::cout << std::right << std::setw(6) << type_name << std::right << std::setw(12) << "First" << std::setw(12)
                  << "Min" << std::setw(12) << "Max" << std::setw(12) << "Mean" << std::setw(12) << "MaxIdx" << '\n';
        std::cout << std::right << std::setw(6) << "" << std::right << std::setw(12) << first << std::setw(12) << min
                  << std::setw(12) << max << std::setw(12) << mean << std::setw(12) << max_idx << '\n';
    };

    switch (tensor.get_element_type()) {
    case ov::element::f32: {
        const float * data = host.data<float>();
        size_t size = tensor.get_size();
        print_float_stats("[f32]", size, [data](size_t i) { return data[i]; });
        break;
    }
    case ov::element::f16: {
        const ov::float16 * data = host.data<ov::float16>();
        size_t size = tensor.get_size();
        print_float_stats("[f16]", size, [data](size_t i) { return static_cast<float>(data[i]); });
        break;
    }
    default:
        break;
    }
}

const ggml_tensor * find_inp_pos_tensor(ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        auto * op = cgraph->nodes[i];
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            auto * src = op->src[j];
            if (src == nullptr) {
                break;
            }
            if (GgmlOvDecoder::is_inp_pos(src, op)) {
                return src;
            }
        }
    }
    return nullptr;
}

const ggml_tensor * get_inp_pos_tensor(ggml_cgraph * cgraph) {
    if (const auto * inp_pos = find_inp_pos_tensor(cgraph)) {
        return inp_pos;
    }
    GGML_LOG_ERROR("get_inp_pos_tensor: inp_pos not found in cgraph");
    throw std::runtime_error("get_inp_pos_tensor: inp_pos not found in cgraph");
}

int64_t get_inp_pos_n_tokens(ggml_cgraph * cgraph, const ggml_tensor * inp_pos) {
    // IMROPE stacks n_planes (t/h/w/e) position planes into inp_pos, so ne[0] is
    // n_planes * n_tokens. Callers that need a token count must divide the planes out.
    int n_planes = 1;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        auto * op = cgraph->nodes[i];
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (op->src[j] == inp_pos) {
                n_planes = GgmlOvDecoder::get_inp_pos_n_planes(op);
                break;
            }
        }
    }
    return inp_pos->ne[0] / n_planes;
}

bool get_is_prefill(ggml_cgraph * cgraph, const ggml_tensor * inp_pos) {
    return get_inp_pos_n_tokens(cgraph, inp_pos) > 1;
}
