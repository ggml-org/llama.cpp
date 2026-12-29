#include "ggml-decoder.h"

#include "ggml-impl.h"
#include "ggml-openvino-extra.h"
#include "ggml-openvino.h"
#include "ggml-quants.h"
#include "ggml.h"
#include "model-cache.h"
#include "utils.h"
#include "openvino/utils.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <openvino/core/dimension.hpp>
#include <openvino/core/except.hpp>
#include <openvino/core/node.hpp>
#include <openvino/core/partial_shape.hpp>
#include <openvino/core/type/bfloat16.hpp>
#include <openvino/core/type/element_type.hpp>
#include <openvino/core/type/float16.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/convert.hpp>
#include <openvino/runtime/tensor.hpp>
#include <ostream>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

GgmlOvDecoder::GgmlOvDecoder(ggml_cgraph * cgraph,
                             ModelParams & model_params,
                             ComputeParams & compute_params,
                             std::map<std::string, std::shared_ptr<ov::Node>> & model_weights,
                             bool is_static,
                             bool is_stateful,
                             bool model_is_splitted,
                             bool is_prefill,
                             int prefill_chunk_size) :
    m_is_static(is_static),
    m_is_stateful(is_stateful),
    m_is_prefill(is_prefill),
    m_naive(false),
    m_prefill_chunk_size(prefill_chunk_size),
    m_model_is_splitted(model_is_splitted),
    m_cgraph(cgraph),
    m_model_weights(model_weights),
    m_model_params(model_params),
    m_compute_params(compute_params) {
    static bool printed_address_map = false;
    if (!printed_address_map) {
        if (ggml_openvino_getenv_int("GGML_OPENVINO_PRINT_CGRAPH_TENSOR_ADDRESS")) {
            printed_address_map = true;
            print_tensor_address_map(cgraph);
        }
    }

    build_first_user();
    validate_cgraph();

    m_token_dim_ambiguous = m_compute_params.input_len == 1 && m_model_params.has_single_kv_head();

    set_input_output();
    compute_node_dynamic_dims();
    detect_flat_kv_patterns();
    detect_fused_sdpa_patterns();
    compute_model_inputs();

    for (int node_n = 0; node_n < cgraph->n_nodes; node_n++) {
        m_node_info_list[node_n].node_op_case = compute_op_case(m_node_info_list[node_n].node, node_n);
        m_node_info_list[node_n].node_op_type = compute_op_type(m_node_info_list[node_n].node);
    }

    compute_model_outputs();
    add_extra_inputs();
}

void GgmlOvDecoder::update_io(ggml_cgraph * cgraph) {
    m_cgraph = cgraph;
    build_first_user();
    m_model_inputs.clear();
    m_model_outputs.clear();
    m_node_info_list.clear();
    m_node_dynamic_dims.clear();
    set_input_output();
    compute_node_dynamic_dims();
    detect_flat_kv_patterns();
    detect_fused_sdpa_patterns();
    compute_model_inputs();
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        m_node_info_list[i].node_op_case = compute_op_case(m_node_info_list[i].node, i);
        m_node_info_list[i].node_op_type = compute_op_type(m_node_info_list[i].node);
    }
    compute_model_outputs();
}

// The nodes, their sources, and the tensors that these are views of.
static std::vector<const ggml_tensor *> get_graph_tensors(const ggml_cgraph * cgraph) {
    std::vector<const ggml_tensor *> tensors;
    tensors.reserve(6 * cgraph->n_nodes);
    for (int i = 0; i < cgraph->n_nodes; i++) {
        tensors.push_back(cgraph->nodes[i]);
        for (const ggml_tensor * src : cgraph->nodes[i]->src) {
            for (const ggml_tensor * t = src; t != nullptr; t = t->op == GGML_OP_VIEW ? t->src[0] : t->view_src) {
                tensors.push_back(t);
            }
        }
    }
    return tensors;
}

// llama keeps separate graphs for batches with and without outputs, so a cache hit can come from a
// graph built in other memory. The decoder then still points at the old graph's tensors.
// Compare all nodes, their sources, and view bases in place (zero allocation), plus flat-KV view
// geometry so same-arena rebuilds (e.g. whisper-server changing audio_ctx) trigger update_io().
bool GgmlOvDecoder::is_bound_to(const ggml_cgraph * cgraph) const {
    if (m_cgraph != cgraph) {
        return false;
    }
    size_t idx = 0;
    const size_t n = m_graph_tensors.size();
    for (int i = 0; i < cgraph->n_nodes; i++) {
        if (idx >= n || m_graph_tensors[idx++] != cgraph->nodes[i]) {
            return false;
        }
        for (const ggml_tensor * src : cgraph->nodes[i]->src) {
            for (const ggml_tensor * t = src; t != nullptr; t = t->op == GGML_OP_VIEW ? t->src[0] : t->view_src) {
                if (idx >= n || m_graph_tensors[idx++] != t) {
                    return false;
                }
            }
        }
    }
    if (idx != n) {
        return false;
    }
    for (const auto & b : m_flat_kv_view_bindings) {
        if (b.tensor->view_offs != b.view_offs || b.tensor->nb[1] != b.nb1 ||
            (b.ne0 != 0 && b.tensor->ne[0] != b.ne0) || (b.ne1 != 0 && b.tensor->ne[1] != b.ne1)) {
            return false;
        }
    }
    return true;
}

GgmlOvDecoder::GgmlOvDecoder(ggml_cgraph * cgraph, std::map<std::string, std::shared_ptr<ov::Node>> & model_weights) {
    m_cgraph = cgraph;
    m_model_weights = model_weights;
    m_naive = true;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if ((cgraph->nodes[i]->op == GGML_OP_GATED_DELTA_NET && cgraph->nodes[i]->op_params[0] > 1) ||
            is_sampling_view(cgraph->nodes[i]) || is_conv_state_snapshot_writeback(cgraph->nodes[i]) ||
            is_ssm_state_writeback(cgraph->nodes[i])) {
            std::tie(m_model_params, m_compute_params) = compute_llm_params(cgraph, false);
            add_extra_inputs();
            break;
        }
    }
    set_input_output();
    compute_model_inputs();
    for (int node_n = 0; node_n < cgraph->n_nodes; node_n++) {
        m_node_info_list[node_n].node_op_case = compute_op_case(m_node_info_list[node_n].node, node_n);
        m_node_info_list[node_n].node_op_type = compute_op_type(m_node_info_list[node_n].node);
    }
    compute_model_outputs();
}

namespace {
bool is_inplace_op(const ggml_tensor * node) {
    const bool is_scale_or_fill = node->op == GGML_OP_SCALE || node->op == GGML_OP_FILL;
    return node->op == GGML_OP_SET_ROWS || node->op == GGML_OP_CPY || (is_scale_or_fill && node->view_src);
}

// The static block write and the flat scatter return the entire buffer. Quantized KV casts bypass the scatter.
bool is_cpy_buffer_writeback(const GgmlOvDecoder::NodeInfo & info) {
    const auto * node = info.node;
    if (node->op != GGML_OP_CPY || !node->view_src) {
        return false;
    }
    return info.node_op_case == 4 || ((info.node_op_case == 5 || info.node_op_case == 6) &&
                                      !GgmlOvDecoder::is_quantized_kvcache(node) &&
                                      !GgmlOvDecoder::is_quantized_kvcache(node->src[0]));
}

bool is_conv_states_all_tensor(const ggml_tensor * tensor) {
    return tensor != nullptr && strncmp(tensor->name, "conv_states_all", strlen("conv_states_all")) == 0;
}

bool is_descending_snapshot_order(const ggml_tensor * order, int64_t capacity, int64_t windows) {
    if (!order || order->op != GGML_OP_VIEW || capacity < 1 || windows < 1 || windows > capacity) {
        return false;
    }
    const auto cast = order->src[0];
    if (!cast || cast->op != GGML_OP_CPY || cast->type != GGML_TYPE_I32 || !cast->src[0] ||
        cast->src[0]->op != GGML_OP_SCALE || !cast->src[0]->src[0] ||
        cast->src[0]->src[0]->op != GGML_OP_ARANGE) {
        return false;
    }
    float scale[2], range[3];
    memcpy(scale, cast->src[0]->op_params, sizeof(scale));
    memcpy(range, cast->src[0]->src[0]->op_params, sizeof(range));
    return cast->ne[0] == capacity && scale[0] == -1 && scale[1] == capacity - 1 &&
           range[0] == 0 && range[1] == capacity && range[2] == 1 &&
           order->ne[0] == windows && ggml_is_contiguous(order) &&
           order->view_offs == size_t(capacity - windows) * sizeof(int32_t);
}
}  // namespace

bool GgmlOvDecoder::is_conv_state_snapshot_writeback(const ggml_tensor * node) {
    if (!node || node->op != GGML_OP_SET_ROWS || !is_recurrent_cache(node->view_src) ||
        !node->src[0] || node->src[0]->op != GGML_OP_VIEW || !node->src[0]->src[0] ||
        node->src[0]->src[0]->op != GGML_OP_CONCAT || !node->src[2] || node->src[2]->op != GGML_OP_VIEW ||
        node->src[2]->view_src != node->view_src) {
        return false;
    }
    const auto source = node->src[0];
    const auto concat = source->src[0];
    const auto dest = node->src[2];
    const auto cache = node->view_src;
    const auto count = dest->ne[1];
    if (!is_descending_snapshot_order(node->src[1], count, source->ne[1])) {
        return false;
    }
    const size_t elem = ggml_type_size(cache->type);
    const size_t row = cache->nb[1];
    const int64_t tokens = concat->ne[0] - source->ne[0];
    return (cache->type == GGML_TYPE_F32 || cache->type == GGML_TYPE_F16) &&
           source->type == cache->type && dest->type == cache->type && ggml_is_contiguous(cache) &&
           cache->ne[2] == 1 && cache->ne[3] == 1 && row > 0 && concat->op_params[0] == 0 &&
           concat->ne[3] == 1 && concat->src[0] && source->ne[0] > 0 && source->ne[2] > 0 && source->ne[3] > 0 &&
           size_t(source->ne[0]) <= row / elem &&
           source->ne[0] == concat->src[0]->ne[0] &&
           source->ne[2] == concat->ne[1] && source->ne[3] == concat->ne[2] &&
           source->nb[0] == elem && source->nb[1] == elem && source->nb[2] == concat->nb[1] &&
           source->nb[3] == concat->nb[2] && source->ne[1] == std::min(tokens, count) &&
           source->view_offs == size_t(tokens - source->ne[1] + 1) * elem &&
           dest->ne[0] == source->ne[0] && dest->ne[2] == source->ne[2] && dest->ne[3] == source->ne[3] &&
           dest->nb[0] == elem && dest->nb[1] > 0 && dest->nb[1] % row == 0 &&
           dest->nb[2] == size_t(source->ne[0]) * elem && dest->nb[3] == row &&
           size_t(source->ne[2]) <= (row - dest->view_offs % row) / dest->nb[2] &&
           size_t(count) <= size_t(cache->ne[1]) / (dest->nb[1] / row) &&
           size_t(dest->ne[3]) <= dest->nb[1] / row &&
           dest->view_offs / row <= dest->nb[1] / row - size_t(dest->ne[3]);
}

bool GgmlOvDecoder::is_rs_cache_gather(const ggml_tensor * node) {
    if (node == nullptr || node->op != GGML_OP_GET_ROWS || node->src[0] == nullptr ||
        node->src[0]->op != GGML_OP_RESHAPE || !is_recurrent_cache(node->src[0]->src[0])) {
        return false;
    }
    const ggml_tensor * rows = node->src[1];
    return rows != nullptr && rows->op == GGML_OP_VIEW && rows->view_offs == 0 && rows->src[0] != nullptr &&
           rows->src[0]->op == GGML_OP_NONE && (rows->ne[0] == 0 || rows->ne[0] == rows->src[0]->ne[0]);
}

bool GgmlOvDecoder::is_rs_cache_read(const ggml_cgraph * cgraph, const ggml_tensor * node) {
    if (node == nullptr || node->op != GGML_OP_VIEW || node->src[0] == nullptr || node->src[0]->op != GGML_OP_RESHAPE ||
        !is_recurrent_cache(node->src[0]->src[0]) || node->ne[0] != node->src[0]->ne[0] || node->ne[1] < 1 ||
        node->ne[2] != 1 || node->ne[3] != 1 || node->nb[1] != node->src[0]->nb[1] ||
        node->view_offs % node->src[0]->nb[1] != 0) {
        return false;
    }
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * user = cgraph->nodes[i];
        if (is_inplace_op(user) && (user->op == GGML_OP_CPY ? user->src[1] : user->src[0]) == node) {
            return false;
        }
    }
    return true;
}

// MoE expert aggregation (build_moe_ffn in llama-graph.cpp): each expert plane is
// `ggml_view_2d(experts, n_embd, n_tokens, experts->nb[2], i*experts->nb[1])` and the planes
// are summed with a chain of ADDs: moe_out = ((view_0 + view_1) + view_2) + ... + view_{n-1}.
// Detected structurally by walking the ADD chain and checking every leaf is a same-shape,
// same-stride VIEW of one common base tensor, indexed by a distinct expert-plane offset, and
// that the chain covers every plane of that base (leaf count == base->ne[1]). Only the
// outermost ADD of the chain satisfies this (inner ADDs see fewer leaves than base->ne[1]).
bool is_moe_expert_sum_add(const ggml_tensor * node) {
    std::vector<const ggml_tensor *> leaves;
    const ggml_tensor * cur = node;
    while (cur->op == GGML_OP_ADD) {
        if (cur->src[0] == nullptr || cur->src[1] == nullptr) {
            return false;
        }
        leaves.push_back(cur->src[1]);
        cur = cur->src[0];
    }
    leaves.push_back(cur);

    const ggml_tensor * base = nullptr;
    std::set<int64_t> plane_indices;
    for (const ggml_tensor * leaf : leaves) {
        if (leaf->op != GGML_OP_VIEW || leaf->src[0] == nullptr) {
            return false;
        }
        const ggml_tensor * leaf_base = leaf->src[0];
        if (base == nullptr) {
            base = leaf_base;
        } else if (leaf_base != base) {
            return false;
        }
        if (leaf->ne[0] != base->ne[0] || leaf->ne[1] != base->ne[2] || leaf->ne[2] != 1 || leaf->ne[3] != 1 ||
            leaf->nb[1] != base->nb[2]) {
            return false;
        }
        if (base->nb[1] == 0 || leaf->view_offs % base->nb[1] != 0) {
            return false;
        }
        int64_t plane = static_cast<int64_t>(leaf->view_offs / base->nb[1]);
        if (plane < 0 || plane >= base->ne[1] || !plane_indices.insert(plane).second) {
            return false;
        }
    }

    return base != nullptr && base->ne[1] > 1 && plane_indices.size() == static_cast<size_t>(base->ne[1]);
}

// Walks the graph that build_moe_ffn emits for a softmax router with SwiGLU experts:
//   probs = softmax(logits); ids = top_k(probs); w = get_rows(probs, ids); [w = w / clamp(sum_rows(w))]
//   out = sum_i(down(swiglu(gate(x, ids), up(x, ids)), ids)[i] * w[i])
// and returns false for any other shape of the block (bias on the router, sigmoid gating, scaled weights, GELU ...).
bool match_moe_block(const ggml_tensor * sum_add, moe_block & block) {
    // build_moe_ffn reshapes the router probs and the weights between the steps matched below
    auto skip_reshape = [](const ggml_tensor * t) {
        while (t != nullptr && t->op == GGML_OP_RESHAPE) {
            t = t->src[0];
        }
        return t;
    };

    if (sum_add->op != GGML_OP_ADD || !is_moe_expert_sum_add(sum_add)) {
        return false;
    }
    const ggml_tensor * plane = sum_add;
    while (plane->op == GGML_OP_ADD) {
        plane = plane->src[0];
    }
    const ggml_tensor * weighted = plane->src[0];
    if (weighted == nullptr || weighted->op != GGML_OP_MUL) {
        return false;
    }
    const ggml_tensor * down = weighted->src[0];
    if (down == nullptr || down->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const ggml_tensor * glu = down->src[1];
    if (glu == nullptr || glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU ||
        ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up = glu->src[1];
    const ggml_tensor * ids = down->src[2];
    if (gate == nullptr || up == nullptr || gate->op != GGML_OP_MUL_MAT_ID || up->op != GGML_OP_MUL_MAT_ID ||
        gate->src[1] != up->src[1] || gate->src[2] != ids || up->src[2] != ids) {
        return false;
    }
    // translate_moe_tiled applies no scale of ggml_mul_mat_id_ext
    for (const ggml_tensor * mm : {gate, up, down}) {
        if (ggml_get_src_scale(mm, 0) || ggml_get_src_scale(mm, 1)) {
            return false;
        }
    }
    // ids = view(argsort(probs)) or top_k(probs)
    const ggml_tensor * selection = ids;
    while (selection != nullptr && selection->op == GGML_OP_VIEW) {
        selection = selection->src[0];
    }
    if (selection == nullptr || (selection->op != GGML_OP_ARGSORT && selection->op != GGML_OP_TOP_K) ||
        selection->src[0] == nullptr || selection->src[0]->op != GGML_OP_SOFT_MAX) {
        return false;
    }
    const ggml_tensor * probs = selection->src[0];

    const ggml_tensor * w = skip_reshape(weighted->src[1]);
    const ggml_tensor * clamp = nullptr;
    if (w != nullptr && w->op == GGML_OP_DIV) {
        const ggml_tensor * den = w->src[1];
        if (den == nullptr || den->op != GGML_OP_CLAMP || den->src[0] == nullptr ||
            den->src[0]->op != GGML_OP_SUM_ROWS || skip_reshape(den->src[0]->src[0]) != skip_reshape(w->src[0])) {
            return false;
        }
        float bounds[2];
        memcpy(bounds, den->op_params, sizeof(bounds));
        if (bounds[1] < 1e30f) {
            return false;  // only a lower bound is translated
        }
        clamp = den;
        w = skip_reshape(w->src[0]);
    }
    if (w == nullptr || w->op != GGML_OP_GET_ROWS || w->src[1] != ids || skip_reshape(w->src[0]) != probs) {
        return false;
    }
    if (gate->src[0]->ne[2] != probs->ne[0] || gate->src[0]->ne[2] <= ids->ne[0]) {
        return false;
    }

    block.probs = probs;
    block.x = gate->src[1];
    block.gate = gate->src[0];
    block.up = up->src[0];
    block.down = down->src[0];
    block.down_out = down;
    block.clamp = clamp;
    return true;
}

std::string GgmlOvDecoder::get_tensor_name(const ggml_cgraph * cgraph, const ggml_tensor * tensor) {
    if (tensor == nullptr) {
        return "";
    }
    if (tensor->op != GGML_OP_NONE || is_kvcache(tensor, nullptr)) {
        // Hash-table slots depend on tensor addresses and differ between contexts.
        // Graph ordinals disambiguate duplicate names while keeping compiled-model
        // ports identical for equivalent graphs in different contexts, including inactive sampling branches.
        const auto * node = std::find(cgraph->nodes, cgraph->nodes + cgraph->n_nodes, tensor);
        if (node != cgraph->nodes + cgraph->n_nodes) {
            return std::string(tensor->name) + "#n" + std::to_string(node - cgraph->nodes);
        }
        const auto * leaf = std::find(cgraph->leafs, cgraph->leafs + cgraph->n_leafs, tensor);
        if (leaf != cgraph->leafs + cgraph->n_leafs) {
            return std::string(tensor->name) + "#l" + std::to_string(leaf - cgraph->leafs);
        }
        if (cgraph->leafs == nullptr || cgraph->n_leafs == 0) {
            // ggml_graph_view sets n_leafs to 0, loop over all node srcs to give each leaf a unique name
            for (int i = 0; i < cgraph->n_nodes; i++) {
                auto *cur_node = cgraph->nodes[i];
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (cur_node->src[j] == tensor) {
                        return std::string(tensor->name) + "#l" + std::to_string(i * GGML_MAX_SRC + j);
                    }
                }
            }
        }
    }
    return tensor->name;
}

static std::string get_tensor_ov_name(const ggml_cgraph * cgraph, const ggml_tensor * tensor) {
    return GgmlOvDecoder::get_tensor_name(cgraph, tensor);
}

std::string GgmlOvDecoder::get_position_input_ov_name(const ggml_tensor * tensor) const {
    // Keep independent spatial position tensors on independent ports.
    for (int i = 0; i < m_cgraph->n_nodes; ++i) {
        const auto * node = m_cgraph->nodes[i];
        if (node->op == GGML_OP_ROPE) {
            if (node->src[1] != tensor) { return get_tensor_name(m_cgraph, tensor); }
            break;
        }
    }
    return "inp_pos";
}

static std::string get_tensor_graph_input_ov_name(const GgmlOvDecoder * decoder,
                                                  const ggml_cgraph * cgraph,
                                                  const ggml_tensor * tensor,
                                                  const ggml_tensor * op) {
    if (GgmlOvDecoder::is_inp_pos(tensor, op)) {
        return decoder->get_position_input_ov_name(tensor);
    }
    if (GgmlOvDecoder::is_inp_emb(tensor, op)) {
        return "embd";
    }
    const auto & model_params = decoder->get_model_params();
    if (tensor == model_params.prune_ids) {
        return "inp_prune_ids";
    }
    if (tensor == model_params.prune_keep) {
        return "inp_prune_keep";
    }
    if (auto it = model_params.pruned_masks.find(tensor); it != model_params.pruned_masks.end()) {
        // not a graph input: get_kq_mask_input() gathers the rows from the input mask of this name
        return get_tensor_graph_input_ov_name(decoder, cgraph, it->second, op) + "_pruned";
    }
    // gemma-4's KV-shared layers read the mask rows of their output tokens through GET_ROWS, which is not a mask
    // consumer, so match the masks by identity too
    if (GgmlOvDecoder::is_inp_mask(tensor, op) || decoder->is_kq_mask(tensor)) {
        // Give the two attention masks distinct OV parameter names. build_attn_inp_kq_mask()
        // names the full-attention mask and the sliding-window mask identically, so keying a
        // parameter off the name alone makes the second mask overwrite the first and both
        // attention types read one parameter. Tell them apart by tensor identity, using the
        // SWA classification computed in compute_llm_params(). An empty swa_layers set means
        // there is only one mask in play and the plain name is correct.
        const bool is_swa = decoder->is_swa_mask(tensor);
        if (decoder->is_stateful()) {
            return is_swa ? "self_kq_mask_swa" : "self_kq_mask";
        }
        if (is_swa) {
            return get_tensor_ov_name(cgraph, tensor) + "_swa";
        }
    }
    if (!decoder->get_model_params().swa_layers.empty() && GgmlOvDecoder::is_kv_idx(tensor, op) &&
        op->src[2] != nullptr) {
        // same as the masks: the full and the sliding-window cache get KV write indices of the same name
        const ggml_tensor * cache = op->src[2]->view_src != nullptr ? op->src[2]->view_src : op->src[2];
        auto layer = extract_layer_from_name(cache->name);
        if (layer.has_value() && decoder->is_swa_layer(layer.value())) {
            return get_tensor_ov_name(cgraph, tensor) + "_swa";
        }
    }
    return get_tensor_ov_name(cgraph, tensor);
}

void GgmlOvDecoder::set_input_output() {
    m_graph_tensors = get_graph_tensors(m_cgraph);
    m_moe_tiled_replaced.clear();
    m_has_moe_block = false;
    for (int node_n = 0; node_n < m_cgraph->n_nodes; node_n++) {
        auto * node = m_cgraph->nodes[node_n];

        NodeInfo current_node_info;
        auto node_name = get_tensor_ov_name(m_cgraph, node);

        current_node_info.node = node;
        current_node_info.node_name = node_name;
        current_node_info.node_op_case = 0;
        current_node_info.data_addr = node->data;

        for (int i = 0; i < GGML_MAX_SRC; i++) {
            auto * src = node->src[i];
            if (src == nullptr) {
                continue;
            }
            auto src_name = get_tensor_ov_name(m_cgraph, src);
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                src_name = get_tensor_graph_input_ov_name(this, m_cgraph, src, node);
            }
            // Same name as in create_weight_nodes(), so ROPE reads the weight Constant.
            if (is_rope_freqs_weight(src->view_src ? src->view_src : src, node)) {
                src_name = "rope_freqs.weight";
            }
            current_node_info.node_inputs[src_name] = src;
            current_node_info.node_inputs_names.push_back(src_name);

            if (src->op == GGML_OP_VIEW) {
                // Traverse upward through nested VIEW operations
                std::remove_reference_t<decltype(current_node_info.node_inputs_views[src_name])> view_chain;
                auto * current = src;

                while (current != nullptr) {
                    auto current_name = get_tensor_ov_name(m_cgraph, current);
                    if (current->flags & GGML_TENSOR_FLAG_INPUT) {
                        current_name = get_tensor_graph_input_ov_name(this, m_cgraph, current, node);
                    }
                    view_chain.emplace_back(current_name, current);
                    // If current src is also a VIEW, continue traversing
                    if (current->src[0] != nullptr && current->src[0]->op == GGML_OP_VIEW) {
                        current = current->src[0];
                    } else {
                        break;
                    }
                }

                // Assign all collected view inputs to node_inputs_views
                current_node_info.node_inputs_views[src_name] = view_chain;
            }
        }

        // The expert sum of a MoE block also reads the router, the input and the expert weights (translate_moe_tiled).
        moe_block block;
        if (ggml_openvino_moe_tiled_enabled() && match_moe_block(node, block)) {
            m_has_moe_block = true;
            for (const ggml_tensor * t : {block.probs, block.x, block.gate, block.up, block.down, block.down_out, block.clamp}) {
                if (t != nullptr) {
                    auto name = get_tensor_ov_name(m_cgraph, t);
                    current_node_info.node_inputs[name] = const_cast<ggml_tensor *>(t);
                    current_node_info.node_inputs_names.push_back(name);
                }
            }
            // the ADD chain below this node and its expert-plane VIEWs
            for (const ggml_tensor * cur = node; cur->op == GGML_OP_ADD; cur = cur->src[0]) {
                if (cur != node) {
                    m_moe_tiled_replaced.insert(cur);
                }
                m_moe_tiled_replaced.insert(cur->src[1]);
                if (cur->src[0]->op != GGML_OP_ADD) {
                    m_moe_tiled_replaced.insert(cur->src[0]);
                }
            }
        }

        m_node_info_list.push_back(std::move(current_node_info));
    }
}

// Only host-readable buffers of the OpenVINO buffer type: the backend counts every write into them, but host code can write into a host buffer directly.
bool GgmlOvDecoder::can_keep_kv_heads(const ggml_tensor * buf) {
    return buf->buffer != nullptr && ggml_backend_buft_is_openvino(buf->buffer->buft) &&
           !ggml_openvino_buffer_is_remote(buf);
}

// True if the GDN attention output is only read by rms_norm (gated norm, e.g. qwen3.5) and the state by
// cache writeback CPYs. Then q may be pre-scaled, since rms_norm cancels the scale. Static (NPU) path only.
bool GgmlOvDecoder::is_gdn_out_prescaled(const ggml_tensor * gdn) const {
    if (!ggml_openvino_is_npu()) {
        return false;
    }
    bool has_norm = false;
    for (int i = 0; i < m_cgraph->n_nodes; i++) {
        const ggml_tensor * n = m_cgraph->nodes[i];
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            const ggml_tensor * s = n->src[j];
            if (s == gdn && n->op != GGML_OP_VIEW) {
                return false;
            }
            if (s == nullptr || s->op != GGML_OP_VIEW || s->src[0] != gdn) {
                continue;
            }
            if (n->op == GGML_OP_RMS_NORM) {
                has_norm = true;
            } else if (n->op != GGML_OP_CPY) {
                return false;
            }
        }
    }
    return has_norm;
}

static bool is_gdn_output_gate_view(const ggml_tensor * node, const ggml_cgraph * graph) {
    if (node->op != GGML_OP_VIEW || !ggml_is_contiguous(node) || node->view_offs != 0 ||
        !node->src[0] || node->src[0]->op != GGML_OP_MUL_MAT ||
        ggml_nelements(node) != ggml_nelements(node->src[0])) {
        return false;
    }
    for (int i = 0; i < graph->n_nodes; ++i) {
        const auto * consumer = graph->nodes[i];
        if (consumer->op != GGML_OP_MUL || std::memcmp(node->ne, consumer->ne, sizeof(node->ne)) != 0) { continue; }
        for (int j = 0; j < 2; ++j) {
            const auto * gate = consumer->src[j];
            const auto * norm = consumer->src[1 - j];
            if (gate->op != GGML_OP_UNARY || gate->src[0] != node) { continue; }
            if (norm->op == GGML_OP_MUL) { norm = norm->src[0]; }
            if (norm->op == GGML_OP_RMS_NORM && norm->src[0]->op == GGML_OP_VIEW &&
                norm->src[0]->src[0]->op == GGML_OP_GATED_DELTA_NET) {
                return true;
            }
        }
    }
    return false;
}

int GgmlOvDecoder::compute_op_case(const ggml_tensor * node, int node_idx) const {
    int op_case = 0;
    switch (node->op) {
    case GGML_OP_RESHAPE: {
        if (m_naive) {
            break;
        }
        auto name = std::string(node->name);
        auto * src = node->src[0];
        if (src->op == GGML_OP_MUL && node->ne[0] == src->ne[0] * src->ne[1] && node->ne[3] == 1) {
            for (int j = 0; j < 2; ++j) {
                const auto * norm = src->src[j];
                if (norm->op == GGML_OP_MUL) {
                    norm = norm->src[0];
                }
                if (norm->op == GGML_OP_RMS_NORM && norm->src[0]->op == GGML_OP_VIEW &&
                    norm->src[0]->src[0]->op == GGML_OP_GATED_DELTA_NET) {
                    // The post-GDN projection rejoins the flat token stream.
                    return node->ne[2] == 1 ? 5 : 6;
                }
            }
        }
        // Identify recurrent sequence reshapes before size checks, which are ambiguous for one token.
        bool recurrent_sequence = false;
        for (int i = 0; i < m_cgraph->n_nodes && !recurrent_sequence; ++i) {
            const auto * consumer = m_cgraph->nodes[i];
            if (consumer->op == GGML_OP_ROPE && consumer->src[1] == node) {
                return 11;
            } else if (consumer->op == GGML_OP_MUL_MAT_ID && consumer->src[1] == node) {
                return 1;
            } else if (consumer->op == GGML_OP_GATED_DELTA_NET) {
                for (int j : {3, 4}) {
                    const auto * gate = consumer->src[j];
                    if (gate->op == GGML_OP_UNARY) {
                        gate = gate->src[0];
                    }
                    if (gate == node) {
                        return 10;
                    }
                }
            } else if (consumer->op == GGML_OP_SSM_CONV) {
                const auto * concat = consumer->src[0];
                if (concat->op == GGML_OP_CONCAT && concat->src[1]->op == GGML_OP_TRANSPOSE) {
                    const auto * seq = concat->src[1]->src[0];
                    // Short convolutions may gate two views of the same projection before transposing.
                    if (seq->op == GGML_OP_MUL && seq->src[0]->op == GGML_OP_VIEW && seq->src[0]->src[0] == node &&
                        seq->src[1]->op == GGML_OP_VIEW && seq->src[1]->src[0] == node) {
                        seq = node;
                    }
                    // Mamba splits the convolution input from its packed projection.
                    recurrent_sequence = seq == node || (seq->op == GGML_OP_VIEW && seq->src[0] == node);
                } else if (concat->op == GGML_OP_CONT && concat->src[0]->op == GGML_OP_TRANSPOSE) {
                    const auto * cols = concat->src[0]->src[0];
                    recurrent_sequence = cols->op == GGML_OP_CONCAT && cols->op_params[0] == 1 && cols->src[1] == node;
                }
            } else if (consumer->op == GGML_OP_UNARY && ggml_get_unary_op(consumer) == GGML_UNARY_OP_SOFTPLUS) {
                const auto * biased = consumer->src[0];
                recurrent_sequence = biased->op == GGML_OP_ADD && biased->src[0] == node;
            } else if (consumer->op == GGML_OP_MUL) {
                for (int j = 0; j < 2; ++j) {
                    const auto * gate = consumer->src[j];
                    const auto * norm = consumer->src[1 - j];
                    if (gate->op != GGML_OP_UNARY || gate->src[0] != node) {
                        continue;
                    }
                    if (norm->op == GGML_OP_MUL) {
                        norm = norm->src[0];
                    }
                    if (norm->op == GGML_OP_RMS_NORM && norm->src[0]->op == GGML_OP_VIEW &&
                        norm->src[0]->src[0]->op == GGML_OP_GATED_DELTA_NET) {
                        return 10;
                    }
                }
            }
        }
        if (recurrent_sequence && node->ne[0] == src->ne[0] && node->ne[3] == 1) {
            return 6;
        }
        if (node->ne[0] == src->ne[0] && node->ne[2] == 1 && node->ne[3] == 1) {
            return 5;
        }
        if (src->op == GGML_OP_RESHAPE && src->src[0]->ne[0] == node->ne[0] && src->src[0]->ne[1] == node->ne[1]) {
            // The OpenVINO flash attention output has a sequence dim, so a batch of several sequences needs the reshape.
            op_case = src->src[0]->op == GGML_OP_FLASH_ATTN_EXT ? 0 : 4;
        } else if (node->ne[0] == 1 && node->ne[1] == src->ne[0] && ggml_nrows(src) == 1) {
            // [n] -> [1, n] (gemma-4 gathers the positions of its output rows this way): the source dim
            // becomes dim 1. The next check matches too, but would make dim 2 dynamic.
            op_case = 3;
        } else if (node->ne[0] * node->ne[1] == src->ne[0]) {
            op_case = 1;
        } else if (src->ne[0] * src->ne[1] == node->ne[0]) {
            op_case = 2;
            if (src->ne[2] * src->ne[3] == node->ne[1]) {
                op_case = 5;
            }
        } else if (node->ne[0] == 1 && src->ne[0] * src->ne[1] * src->ne[2] == node->ne[1]) {
            op_case = 3;
        } else if (node->ne[0] * node->ne[1] == src->ne[0] * src->ne[1] && node->ne[2] == src->ne[2] &&
                   node->ne[3] == src->ne[3]) {
            // head regroup, e.g. mamba2's [head_dim, n_head, n_tokens, n_seqs] -> [d_inner/n_group, n_group, n_tokens, n_seqs]
            op_case = 1;
        } else if (name.find("linear_attn_qkv_mixed") == 0 || name.find("alpha") == 0) {
            op_case = 6;
        } else if (name.find("linear_attn_out") == 0) {
            op_case = 7;
        } else if (name.find("state_predelta") == 0) {
            op_case = 8;
        }
        const auto it = m_node_dynamic_dims.find(const_cast<ggml_tensor *>(node));
        const int dynamic_dim = it != m_node_dynamic_dims.end() ? it->second : -1;
        // op_case 5 flattens to [x, n_tokens]; a deeper dynamic dim means the size match above held only because
        // there is one token, e.g. the last-layer expert groups with a single output row. op_case 3 ([n] -> [1, n])
        // matches the same way, e.g. the last-layer expert probabilities [n_expert, 1] -> [1, n_expert, 1]
        if (op_case == 1 || op_case == 2 || op_case == 3 || (op_case == 5 && dynamic_dim != -1 && dynamic_dim != 1)) {
            // The rules above read the token dim off a 2D source. With a deeper source, e.g. the MoE expert groups
            // [n_exp_per_group, n_groups, n_tokens], the tracked dynamic dim is the reliable one:
            // op_case 0 marks ggml dim 0, op_case 2 dim 1, op_case 1 dim 2, op_case 8 dim 3
            if (dynamic_dim == 0) {
                op_case = 0;
            } else if (dynamic_dim == 1) {
                op_case = 2;
            } else if (dynamic_dim == 2) {
                op_case = 1;
            } else if (dynamic_dim == 3) {
                op_case = 8;
            }
        }
        if (op_case == 1 && m_is_stateful) {
            // Recurrent convolution and GDN gates retain their rank-4 layout.
            // The gathered states may come through a view of the one gather of all states (see build_rs).
            const auto * gather = src->op == GGML_OP_VIEW ? src->src[0] : src;
            bool recurrent = gather->op == GGML_OP_GET_ROWS && is_recurrent_cache(gather->src[0]);
            for (int i = 0; i < m_cgraph->n_nodes && !recurrent; ++i) {
                const auto * consumer = m_cgraph->nodes[i];
                if (consumer->op == GGML_OP_GATED_DELTA_NET) {
                    for (int j : {3, 4}) {
                        const auto * gate = consumer->src[j];
                        if (gate->op == GGML_OP_UNARY) {
                            gate = gate->src[0];
                        }
                        recurrent = recurrent || gate == node;
                    }
                } else if (consumer->op == GGML_OP_MUL) {
                    for (int j = 0; j < 2; ++j) {
                        const auto * gate = consumer->src[j];
                        const auto * norm = consumer->src[1 - j];
                        if (gate->op != GGML_OP_UNARY || gate->src[0] != node) {
                            continue;
                        }
                        if (norm->op == GGML_OP_MUL) {
                            norm = norm->src[0];
                        }
                        recurrent = recurrent || (norm->op == GGML_OP_RMS_NORM && norm->src[0]->op == GGML_OP_VIEW &&
                                                   norm->src[0]->src[0]->op == GGML_OP_GATED_DELTA_NET);
                    }
                }
            }
            if (recurrent) {
                op_case = 9;
            }
        }
        break;
    }
    case GGML_OP_PERMUTE: {
        if (node->src[0]->op != GGML_OP_VIEW) {
            op_case = 1;
        } else if (node->src[0]->src[0]->op == GGML_OP_NONE) {
            // kv cache tensor
            std::string src_name(node->view_src->name);
            int layer = extract_layer_from_name(src_name).value();
            // a transposed V cache view is contiguous too when the attended length is the whole cache (one ubatch
            // that fills it)
            const bool v_trans_cache = m_model_params.v_trans && src_name.rfind("cache_v_l", 0) == 0;
            // with several streams the view is contiguous within each stream only: the streams are kv_size cells apart
            const ggml_tensor * view = node->src[0];
            const bool stream_contiguous = view->nb[0] == ggml_type_size(view->type) &&
                                           view->nb[1] == ggml_row_size(view->type, view->ne[0]) &&
                                           view->nb[2] == view->nb[1] * view->ne[1];
            if (stream_contiguous && !v_trans_cache) {
                // -  19: [    64,     8,   256,     1] VIEW            cache_k_l0 (view)             [ 2,   128,  1024, 1048576]
                //         [   512,  1024,     1,     1]      0: NONE     cache_k_l0                    [ 2,  1024, 1048576, 1048576]
                // -  20: [    64,   256,     8,     1] PERMUTE         cache_k_l0 (view) (permuted)  [ 2,  1024,   128, 1048576]
                //         [    64,     8,   256,     1]      0: VIEW     cache_k_l0 (view)             [ 2,   128,  1024, 1048576]
                if (!is_swa_layer(layer)) {
                    op_case = 3;
                } else {
                    op_case = 4;
                }
            } else {
                // special case of cache v when `-fa off`
                // -  17: [   256,     8,    64,     1] VIEW            cache_v_l0 (view)             [ 2, 131072,  2048, 1048576]
                //         [   512,  1024,     1,     1]      0: NONE     cache_v_l0                   [ 2,  1024, 1048576, 1048576]
                // -  18: [   256,    64,     8,     1] PERMUTE         cache_v_l0 (view) (permuted)  [ 2,  2048, 131072, 1048576]
                //         [   256,     8,    64,     1]      0: VIEW     cache_v_l0 (view)            [ 2, 131072,  2048, 1048576]
                if (!is_swa_layer(layer)) {
                    op_case = 5;
                } else {
                    op_case = 6;
                }
            }
        } else {
            // rope'ed query tensor
            op_case = 2;
        }
        break;
    }
    case GGML_OP_SET_ROWS: {
        if (is_conv_state_snapshot_writeback(node)) {
            op_case = 3;
            break;
        }
        if (is_column_set_rows(node)) {
            op_case = 4;
            break;
        }
        // `-fa off` writes the V cache transposed, through a [1, n] reshape of the cache: one element per row
        if (node->src[2] != nullptr && node->src[2]->op == GGML_OP_RESHAPE && node->src[2]->ne[0] == 1 &&
            is_kvcache(node->src[2]->src[0], nullptr)) {
            op_case = 1;
        } else if (!is_kvcache_write(node)) {
            op_case = 2;
        }
        break;
    }
    case GGML_OP_MUL_MAT: {
        if (node_idx >= 0 && m_fused_sdpa_info.count(node_idx) != 0) {
            op_case = 5;
        } else if (node_idx >= 0 && m_flat_kv_read_info.count({node_idx, 0}) != 0) {
            op_case = node->src[1]->op == GGML_OP_SOFT_MAX ? 4 : 3;
        } else if (node->src[1]->op == GGML_OP_SOFT_MAX) {
            // In the case of `-fa off`, softmax is used, v_trans=true, the dynamic dim is ne[0] for cache_v
            op_case = 2;
        }
        break;
    }
    case GGML_OP_GET_ROWS: {
        // GET_ROWS gathering recurrent state cache rows via the inp->s_copy index list:
        // src[0] is a reshape of cache_r/cache_s, src[1] is a view of the s_copy leaf, or the leaf itself
        // when one gather covers all states (see build_rs).
        // op_case 1/2: active/extra rows, independent of cache capacity.
        if (node->src[0]->op == GGML_OP_RESHAPE && node->src[0]->src[0] != nullptr &&
            is_recurrent_cache(node->src[0]->src[0])) {
            if (node->src[1]->op == GGML_OP_VIEW) {
                op_case = node->src[1]->view_offs == 0 ? 1 : 2;
            }
            // op_case 3: every s_copy row (is_rs_cache_gather). States in place map the ubatch cells to
            // themselves, so the whole gather moves nothing, like the empty one.
            if (!m_is_static && m_compute_params.s_copy_active_slot_len != -1 && is_rs_cache_gather(node)) {
                op_case = 3;
            }
        } else if (is_get_rows_batched_4d(node)) {
            // with one token the batch dims look like a 3D gather; the tracked token dim tells them apart
            const auto it = m_node_dynamic_dims.find(const_cast<ggml_tensor *>(node));
            if (node->ne[3] > 1 || (it != m_node_dynamic_dims.end() && it->second == 3)) {
                op_case = 5;
            }
        }
        break;
    }
    case GGML_OP_ROPE: {
        const int mode = node->op_params[2];
        switch (mode) {
        case GGML_ROPE_TYPE_NEOX: {
            op_case = 1;
            break;
        }
        case GGML_ROPE_TYPE_IMROPE: {
            op_case = 2;
            break;
        }
        case GGML_ROPE_TYPE_VISION: {
            op_case = 3;
            break;
        }
        case GGML_ROPE_TYPE_MROPE: {
            op_case = 4;
            break;
        }
        default:
            op_case = 0;
            break;
        }
        break;
    }
    case GGML_OP_VIEW: {
        if (node->view_src != nullptr &&
            (m_flat_kv_scratch_buffers.count(node->view_src) != 0 || m_flat_kv_bases.count(node->view_src) != 0)) {
            return 7;  // handled directly by its flat-KV CPY / FLASH_ATTN_EXT consumers
        }
        if (!m_naive && !m_is_static && is_gdn_output_gate_view(node, m_cgraph)) {
            return 5;
        }
        if (is_sampling_view(node)) {
            return 3;
        }
        if (m_moe_tiled_replaced.count(node)) {
            return 1;  // identity: expert-plane view of an expert sum replaced by translate_moe_tiled
        }
        if (node->view_offs == 0 && node->src[0]->op == GGML_OP_GET_ROWS && is_recurrent_cache(node->src[0]->src[0]) &&
            node->ne[0] == node->src[0]->ne[0] && node->ne[2] == 1 && node->ne[3] == 1 &&
            m_compute_params.s_copy_active_slot_len != -1 && (m_is_static || !is_rs_cache_gather(node->src[0]))) {
            // build_rs gathers active and inactive rows together; consumers need only the
            // active prefix, whose length changes independently of the gather's row count.
            // The rows moved into the cache are sliced by the writeback (rs_src_begin) instead.
            return 4;
        }
        if (!m_is_static && m_compute_params.s_copy_active_slot_len != -1 &&
            m_compute_params.rs_read_slots.count(get_tensor_ov_name(m_cgraph, node)) != 0) {
            // the ubatch states read from the cache, at a first slot that moves with the batch
            return 6;
        }
        if (is_direct_gdn_view(node)) {
            // The GDN translator publishes native attention/state outputs under these VIEW names.
            op_case = 2;
            break;
        }
        if (m_is_static && node->src[0] != nullptr &&
            (node->src[0]->op == GGML_OP_GATED_DELTA_NET || node->src[0]->op == GGML_OP_CONCAT)) {
            // VIEW slicing a GATED_DELTA_NET combined [attn|state] output, or the conv_input
            // CONCAT. The consuming CPY/RMS_NORM op recovers the true window at runtime via
            // ssm_state_size / the fixed conv kernel width, so this VIEW must stay an identity
            // pass-through of the full source here too (it already is on the dynamic path);
            // otherwise the generic static-mode Slice below would bake in the *captured*
            // cgraph's token count, which is wrong once the compiled static model runs with a
            // different token count (prefill chunk size or 1).
            op_case = 1;
            break;
        }
        break;
    }
    case GGML_OP_RMS_NORM: {
        if (node->src[0]->op == GGML_OP_VIEW) {
            if (ggml_are_same_shape(node->src[0]->src[0], node->src[0])) {
                op_case = 1;
            } else if (is_direct_gdn_view(node->src[0])) {
                // GDN attention is routed directly to this VIEW by get_output_names(). 3: the GDN q input may be
                // pre-scaled, and the norm then scales its eps to match; 4: it is not.
                op_case = is_gdn_out_prescaled(node->src[0]->src[0]) ? 3 : 4;
            } else if (node->src[0]->src[0]->op == GGML_OP_GATED_DELTA_NET) {
                // packed [attn | state] output, sliced by the norm. 5: pre-scaled, as in 3; 2: not.
                op_case = is_gdn_out_prescaled(node->src[0]->src[0]) ? 5 : 2;
            }
        }
        break;
    }
    case GGML_OP_MUL: {
        const auto * norm = node->src[0];
        const auto * weight = node->src[1];
        if (norm->op == GGML_OP_RMS_NORM && norm->src[0]->op == GGML_OP_RESHAPE &&
            weight->op == GGML_OP_NONE && weight->ne[0] == norm->ne[0] && weight->ne[1] == norm->ne[1] &&
            weight->ne[1] > 1 && weight->ne[2] == 1 && weight->ne[3] == 1 && ggml_openvino_is_gpu()) {
            return 1;
        }
        break;
    }
    case GGML_OP_GATED_DELTA_NET: {
        if (is_gdn_out_prescaled(node)) {
            op_case = 1;
        }
        break;
    }
    case GGML_OP_POOL_1D:
    case GGML_OP_POOL_2D: {
        const ggml_op_pool pool_mode = static_cast<ggml_op_pool>(node->op_params[0]);
        switch (pool_mode) {
        case GGML_OP_POOL_MAX: {
            op_case = 1;
            break;
        }
        case GGML_OP_POOL_AVG: {
            op_case = 2;
            break;
        }
        default:
            op_case = 0;
            break;
        }
        break;
    }
    case GGML_OP_UPSCALE: {
        const int32_t mode_flags = node->op_params[0];
        const ggml_scale_mode scale_mode = static_cast<ggml_scale_mode>(mode_flags & 0xFF);
        switch (scale_mode) {
        case GGML_SCALE_MODE_NEAREST: {
            op_case = 1;
            break;
        }
        case GGML_SCALE_MODE_BILINEAR: {
            op_case = 2;
            break;
        }
        case GGML_SCALE_MODE_BICUBIC: {
            op_case = 3;
            break;
        }
        default:
            op_case = 0;
            break;
        }
        break;
    }
    case GGML_OP_CPY: {
        // op_case 7: per-layer scratch flat KV buffer write (e.g. Whisper encoder kv_pad)
        // op_case 8: per-layer 4-D virtual slice write (e.g. Whisper decoder kv_self)
        // op_case 9: write-only per-layer slice (e.g. Whisper cross precomputation)
        if (node_idx >= 0) {
            if (m_flat_kv_scratch_writes.count(node_idx) != 0) {
                return 7;
            }
            auto write_it = m_flat_kv_write_info.find(node_idx);
            if (write_it != m_flat_kv_write_info.end()) {
                auto slice_it = m_flat_kv_slices.find(write_it->second.port_name);
                if (slice_it != m_flat_kv_slices.end()) {
                    return slice_it->second.is_input ? 8 : 9;
                }
            }
        }
        const auto * dst = node->src[1];
        const auto * base = node->view_src;
        const bool dst_view = dst && dst->op == GGML_OP_VIEW && base && dst->view_src == base;
        const bool plain_view = dst_view && base->op == GGML_OP_NONE && ggml_is_contiguous(dst) &&
                                !is_recurrent_cache(base) && strncmp(base->name, "cache_", strlen("cache_")) != 0;
        if (node->src[0]->op == GGML_OP_VIEW) {
            if (node->src[0]->src[0]->op == GGML_OP_GATED_DELTA_NET) {
                if (is_gdn_snapshot_writeback(node)) {
                    op_case = is_direct_gdn_view(node->src[0]) ? 12 : 11;
                } else if (!m_model_params.has_rs_rollback) {
                    // Write native GDN state into the runtime active range of the cache.
                    op_case = 10;
                } else {
                    op_case = 1;
                }
            } else if (is_ssm_state_writeback(node)) {
                op_case = 13;
                break;
            } else if (GgmlOvDecoder::is_conv_state_writeback(node)) {
                op_case = 2;
                break;
            } else if (plain_view || (dst_view && is_conv_states_all_tensor(base))) {
                // View writeback into a contiguous block of a plain (non-KV, non-recurrent) tensor at
                // a static offset, e.g. the mamba-style conv state copy into its cache row.
                op_case = 4;
                break;
            } else if (node->src[0]->src[0]->op == GGML_OP_GET_ROWS && node->src[1] != nullptr &&
                       node->src[1]->op == GGML_OP_VIEW && node->src[1]->view_src != nullptr &&
                       is_recurrent_cache(node->src[1]->view_src)) {
                // Remainder view of the combined state gather (see build_rs).
                op_case = 3;
            }
        } else if (node->src[0]->op == GGML_OP_GET_ROWS && node->src[1] != nullptr &&
                   node->src[1]->op == GGML_OP_VIEW && node->src[1]->view_src != nullptr &&
                   is_recurrent_cache(node->src[1]->view_src)) {
            // s_copy defrag remainder writeback: gathered extra state rows copied back into the cache
            op_case = 3;
        } else if (node->src[1] != nullptr && node->src[1]->op == GGML_OP_VIEW && node->src[1]->view_src != nullptr) {
            // op_case 5: KV write for decoder self-attention (dynamic write offset)
            // op_case 6: KV write for encoder self-attn or cross-attn (static offset)
            const ggml_tensor * kv_buf = node->src[1]->view_src;
            if (kv_buf->ne[1] == 1 && kv_buf->ne[2] == 1 && kv_buf->ne[3] == 1) {
                op_case = 6;
                // Forward-scan the graph for a FLASH_ATTN_EXT that reads from
                // the same buffer. Having a mask (src[3] != nullptr) implies
                // decoder self-attention and the write offset is dynamic.
                for (int i = 0; i < m_cgraph->n_nodes; i++) {
                    const ggml_tensor * n = m_cgraph->nodes[i];
                    if (n->op != GGML_OP_FLASH_ATTN_EXT) {
                        continue;
                    }
                    // K (src[1]) and V (src[2]) are 3-D views whose view_src is
                    // the flat KV buffer we are writing to.
                    if ((n->src[1] != nullptr && n->src[1]->view_src == kv_buf) ||
                        (n->src[2] != nullptr && n->src[2]->view_src == kv_buf)) {
                        if (n->src[3] != nullptr) {
                            op_case = 5;  // decoder self-attention: mask present
                        }
                        break;
                    }
                }
            } else if (plain_view) {
                op_case = 4;
            }
        }
        break;
    }
    case GGML_OP_ADD: {
        if (m_moe_tiled_replaced.count(node)) {
            op_case = 4;  // inner ADD of an expert sum replaced by translate_moe_tiled
            break;
        }
        moe_block block;
        if (ggml_openvino_moe_tiled_enabled() && match_moe_block(node, block)) {
            // The whole MoE block in the batched form: 2 with the weights as they are, 3 normalized and clamped
            op_case = block.clamp != nullptr ? 3 : 2;
        } else if (is_moe_expert_sum_add(node)) {
            // Outermost ADD of a MoE expert-plane sum chain: translated as a single
            // ReduceSum over the base tensor instead of N-1 chained Adds over N Slices.
            op_case = 1;
        }
        break;
    }
    case GGML_OP_SCALE:
    case GGML_OP_FILL: {
        if (node->view_src && node->buffer->usage == GGML_BACKEND_BUFFER_USAGE_ANY) {
            op_case = 1;
        }
        break;
    }
    case GGML_OP_PAD: {
        // [TAG_NO_CACHE_PAD]: K and V padded on dim 2, or the KQ bias on dim 0, at the end, up to the KQ mask width
        int padded_dim = -1;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (node->op_params[2 * d] != 0 || (node->op_params[2 * d + 1] != 0 && padded_dim >= 0)) {
                return 0;
            }
            if (node->op_params[2 * d + 1] != 0) {
                padded_dim = d;
            }
        }
        if (padded_dim != 0 && padded_dim != 2) {
            break;
        }
        for (int i = 0; i < m_cgraph->n_nodes; ++i) {
            const auto * consumer = m_cgraph->nodes[i];
            const ggml_tensor * mask = consumer->op == GGML_OP_FLASH_ATTN_EXT ? consumer->src[3] :
                                       consumer->op == GGML_OP_SOFT_MAX       ? consumer->src[1] :
                                                                                nullptr;
            if (mask != nullptr && mask->ne[0] == node->ne[padded_dim]) {
                return 1;
            }
        }
        break;
    }
    case GGML_OP_SOFT_MAX: {
        op_case = node->src[1] == nullptr && node->src[2] != nullptr ? 1 : 0;
        break;
    }
    case GGML_OP_L2_NORM: {
        if (std::string(node->name).find("predelta") != std::string::npos) {
            op_case = 1;
        }
        break;
    }
    case GGML_OP_FLASH_ATTN_EXT: {
        if (node_idx >= 0) {
            if (m_flat_kv_scratch_reads.count(node_idx) != 0) {
                op_case = 3;
                break;
            }
            auto rk = m_flat_kv_read_info.find({node_idx, 1});
            auto rv = m_flat_kv_read_info.find({node_idx, 2});
            if (rk != m_flat_kv_read_info.end() && rv != m_flat_kv_read_info.end()) {
                auto sk = m_flat_kv_slices.find(rk->second.port_name);
                if (sk != m_flat_kv_slices.end()) {
                    op_case = sk->second.is_output ? 4 : 5;
                    break;
                }
            }
        }
        if (node->src[1] != nullptr && node->src[1]->op == GGML_OP_VIEW && node->src[1]->view_src != nullptr) {
            const ggml_tensor * kv_buf = node->src[1]->view_src;
            if (kv_buf->ne[1] == 1 && kv_buf->ne[2] == 1 && kv_buf->ne[3] == 1) {
                op_case = (node->src[3] != nullptr) ? 1 : 2;
            }
        }
        break;
    }
    default:
        break;
    }
    return op_case;
}

std::optional<int> extract_layer_from_name(const std::string & name) {
    size_t pos1 = name.find("_l");
    if (pos1 == std::string::npos) {
        return std::nullopt;
    }
    pos1 += 2;
    if (pos1 >= name.size() || !std::isdigit(static_cast<unsigned char>(name[pos1]))) {
        return std::nullopt;
    }
    return std::stoi(name.substr(pos1));
}

// Recover the sliding window width from ggml's own SWA mask. llama.cpp never passes n_swa to a
// backend, but fill_mask() writes it into the mask: a query row keeps exactly the cells inside
// its window, so the widest row counts min(pos + 1, n_swa) unmasked cells. Counting rather than
// looking for a contiguous band is what makes this work on the KV-cache mask, where columns are
// physical cache cells in arbitrary order, not positions.
// Assumes LLAMA_SWA_TYPE_STANDARD, the only type the caller reconstructs.
static int get_swa_window_from_mask(const ggml_tensor * mask) {
    if (mask->data == nullptr || !ggml_backend_buffer_is_host(mask->buffer)) {
        return -1;
    }
    if (mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_F32) {
        return -1;
    }

    const int64_t n_kv = mask->ne[0];
    const int64_t n_tokens = mask->ne[1];
    int64_t window = 0;

    for (int64_t r = 0; r < n_tokens; r++) {
        int64_t kept = 0;
        for (int64_t c = 0; c < n_kv; c++) {
            const size_t i = (size_t) r * n_kv + c;
            const float v = mask->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(((const ggml_fp16_t *) mask->data)[i]) :
                                                          ((const float *) mask->data)[i];
            if (v > -INFINITY) {
                kept++;
            }
        }
        window = std::max(window, kept);
    }

    return window > 0 ? (int) window : -1;
}

// The KQ product that the SOFT_MAX of an attention reads: directly, or through the logit soft-capping of gemma-2
// (SCALE, TANH, SCALE)
static const ggml_tensor * softmax_scores_source(const ggml_tensor * scores) {
    while (scores != nullptr && (scores->op == GGML_OP_SCALE ||
                                 (scores->op == GGML_OP_UNARY && ggml_get_unary_op(scores) == GGML_UNARY_OP_TANH))) {
        scores = scores->src[0];
    }
    return scores;
}

std::vector<int64_t> GgmlOvDecoder::vision_reshape_pattern(const ggml_tensor * node) {
    const auto * src = node->src[0];
    if (node->op == GGML_OP_CONT && std::memcmp(node->ne, src->ne, sizeof(node->ne)) == 0) {
        // No reshape is emitted; all dimensions come directly from the input.
        return {-2, -2, -2, -2};
    }
    if (node->ne[2] == 1 && node->ne[3] == 1) {
        return {1, 1, -1, node->ne[0]};
    }
    if (node->op == GGML_OP_RESHAPE && src->op == GGML_OP_MUL_MAT && src->src[0] &&
        src->src[0]->op == GGML_OP_RESHAPE && src->src[0]->src[0]->op == GGML_OP_IM2COL &&
        node->ne[2] == 1 && node->ne[3] == src->ne[1]) {
        // Unflatten patch convolution: [channels, 1, patch_height, patch_width].
        return {node->ne[3], 1, -2, -2};
    }
    if (node->op == GGML_OP_RESHAPE && src->op == GGML_OP_CONT && src->ne[3] == 1 &&
        node->ne[0] == src->ne[0] && node->ne[1] == src->ne[1] && node->ne[2] * node->ne[3] == src->ne[2]) {
        // Split rows into fixed-size merge groups while retaining both grid axes.
        return {-2, node->ne[2], -2, node->ne[0]};
    }
    if (node->op == GGML_OP_CONT && src->ne[3] == 1 && node->ne[3] == 1 &&
        node->ne[2] == src->ne[2] && node->ne[0] * node->ne[1] == src->ne[0] * src->ne[1]) {
        // Merge adjacent patch features into each column; the feature width is fixed.
        return {1, -2, -2, node->ne[0]};
    }
    return {-2, -2, -2, -2};
}

bool GgmlOvDecoder::is_dynamic_vision_graph(const ggml_cgraph * cgraph) {
    bool image_patches = false, vision_rope = false, attention = false;
    // Recognize the operation patterns covered by the dynamic patch-encoder path.
    // Reject language graphs before allocating the set used to check external sources.
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const auto * node = cgraph->nodes[i];
        switch (node->op) {
        case GGML_OP_NONE: case GGML_OP_RESHAPE: case GGML_OP_PERMUTE: case GGML_OP_CONT:
        case GGML_OP_VIEW: case GGML_OP_MUL_MAT: case GGML_OP_ADD: case GGML_OP_MUL:
        case GGML_OP_NORM: case GGML_OP_RMS_NORM: case GGML_OP_UNARY: case GGML_OP_CPY:
            break;
        case GGML_OP_IM2COL:
            if (node->op_params[6] != 1) { return false; }
            image_patches |= node->src[1] && node->src[1]->op == GGML_OP_NONE &&
                             (node->src[1]->flags & GGML_TENSOR_FLAG_INPUT);
            break;
        case GGML_OP_UPSCALE:
            // Spatial position-grid interpolation; channel/batch resampling stays static.
            if (node->ne[2] != node->src[0]->ne[2] || node->ne[3] != node->src[0]->ne[3]) { return false; }
            break;
        case GGML_OP_ROPE:
            if (node->op_params[2] != GGML_ROPE_TYPE_VISION) { return false; }
            vision_rope = true;
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            if (node->src[3] || node->src[4]) { return false; }
            attention = true;
            break;
        default:
            return false;
        }
    }
    if (!image_patches || !vision_rope || !attention) {
        return false;
    }
    std::unordered_set<const ggml_tensor *> nodes;
    nodes.reserve(cgraph->n_nodes);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        nodes.insert(cgraph->nodes[i]);
    }
    // Require declared inputs or weights at graph boundaries before enabling spatial reuse.
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        for (const auto * src : cgraph->nodes[i]->src) {
            if (!src || nodes.count(src)) { continue; }
            const auto * root = src->view_src ? src->view_src : src;
            if (!(root->flags & GGML_TENSOR_FLAG_INPUT) &&
                !(root->buffer && root->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS)) { return false; }
        }
    }
    return true;
}

std::pair<ModelParams, ComputeParams> GgmlOvDecoder::compute_llm_params(ggml_cgraph * cgraph,
                                                                      bool is_static,
                                                                      bool dynamic_vision) {
    ModelParams model_params;
    ComputeParams compute_params;
    model_params.is_dynamic_vision = !is_static && dynamic_vision;
    if (model_params.is_dynamic_vision) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const auto * node = cgraph->nodes[i];
            const auto name = get_tensor_ov_name(cgraph, node);
            const auto * root = node->view_src ? node->view_src : node;
            const bool weight = root->buffer && root->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
            if ((node->op == GGML_OP_RESHAPE || node->op == GGML_OP_CONT) && !weight) {
                const auto shape = get_shape(node);
                compute_params.vision_shapes["vision_shape_" + name] = {shape.begin(), shape.end()};
            }
            if (node->op == GGML_OP_UPSCALE) {
                compute_params.vision_shapes["vision_size_" + name] = {node->ne[1], node->ne[0]};
                if ((node->op_params[0] & 0xff) == GGML_SCALE_MODE_BILINEAR &&
                    (node->op_params[0] & GGML_SCALE_FLAG_ANTIALIAS)) {
                    compute_params.vision_projections["vision_y_" + name] =
                        ov::frontend::ggml::bilinear_antialias_projection(node->src[0]->ne[1], node->ne[1], false);
                    compute_params.vision_projections["vision_x_" + name] =
                        ov::frontend::ggml::bilinear_antialias_projection(node->src[0]->ne[0], node->ne[0], true);
                }
            }
        }
    }
    auto get_attention_pattern_case = [](const ggml_tensor * node) -> int {
        if (node == nullptr) {
            return -1;
        }

        switch (node->op) {
        case GGML_OP_FLASH_ATTN_EXT:
            if (node->src[0] == nullptr || node->src[1] == nullptr) {
                return -1;
            }
            switch (node->src[1]->op) {
            case GGML_OP_PERMUTE:
                // case 0: src[1] is PERMUTE of a cache VIEW, mask required
                if (node->src[3] != nullptr && node->src[1]->src[0] != nullptr &&
                    node->src[1]->src[0]->op == GGML_OP_VIEW) {
                    return 0;
                }
                break;
            case GGML_OP_CPY:
                // case 1: src[1] is CPY of a PERMUTE(VIEW), mask required
                if (node->src[3] != nullptr && node->src[1]->src[0] != nullptr &&
                    node->src[1]->src[0]->op == GGML_OP_PERMUTE && node->src[1]->src[0]->src[0] != nullptr &&
                    node->src[1]->src[0]->src[0]->op == GGML_OP_VIEW) {
                    return 1;
                }
                break;
            case GGML_OP_VIEW:
                // cases 4/5/6: whisper - K is a direct non-contiguous VIEW_3D of a KV cache
                if (node->src[1]->view_src != nullptr) {
                    if (node->src[3] != nullptr) {
                        return 4;  // decoder self-attention
                    }
                    return 5;      // cross-attention or encoder self-attention
                }
                break;
            default:
                break;
            }
            break;
        case GGML_OP_SOFT_MAX: {
            // case 2: node op is SOFT_MAX, its scores come from a MUL_MAT (see softmax_scores_source) & the src 0 of MUL_MAT is PERMUTE & the permuted tensor src is the view of cache k
            const ggml_tensor * kq = softmax_scores_source(node->src[0]);
            if (kq != nullptr && node->src[1] != nullptr && kq->op == GGML_OP_MUL_MAT && kq->src[0] != nullptr &&
                kq->src[1] != nullptr && kq->src[0]->op == GGML_OP_PERMUTE && kq->src[0]->src[0] != nullptr &&
                kq->src[0]->src[0]->op == GGML_OP_VIEW) {
                return 2;
            }
            // case 3: node op is SOFT_MAX, src 0 not null & op is ADD & the src 0 of ADD is MUL_MAT & the src 0 of MUL_MAT is PERMUTE
            if (node->src[0]->op == GGML_OP_ADD && node->src[0]->src[0] != nullptr &&
                node->src[0]->src[0]->op == GGML_OP_MUL_MAT && node->src[0]->src[0]->src[0] != nullptr &&
                node->src[0]->src[0]->src[0]->op == GGML_OP_PERMUTE) {
                return 3;
            }
            // case 4: whisper (-nfa) - K is a direct non-contiguous VIEW_3D of a flat self-attention KV cache
            if (kq != nullptr && node->src[1] != nullptr && kq->op == GGML_OP_MUL_MAT && kq->src[0] != nullptr &&
                kq->src[1] != nullptr && kq->src[0]->op == GGML_OP_VIEW && kq->src[0]->view_src != nullptr) {
                return 4;
            }
            break;
        }
        default:
            break;
        }

        return -1;
    };

    // Resolve the attention mask an attention node consumes, mirroring the src layout that
    // get_attention_pattern_case() classifies. Used by the SWA pre-pass below.
    auto get_attention_op_mask = [&get_attention_pattern_case](const ggml_tensor * node) -> const ggml_tensor * {
        switch (get_attention_pattern_case(node)) {
        case 0:
        case 1:
            return node->src[3];
        case 2:
        case 3:
            return node->src[1];
        default:
            return nullptr;
        }
    };

    // The PERMUTE of the K cache view an attention node reads, for the same src layouts
    auto get_attention_cache_k_permute = [&get_attention_pattern_case](const ggml_tensor * node) -> ggml_tensor * {
        switch (get_attention_pattern_case(node)) {
        case 0:
            return node->src[1];
        case 1:
            return node->src[1]->src[0];
        case 2:
            return softmax_scores_source(node->src[0])->src[0];
        case 3:
            return node->src[0]->src[0]->src[0];
        default:
            return nullptr;
        }
    };

    // Pre-pass: classify sliding-window vs full-attention layers.
    //
    // An interleaved-SWA model keeps two KV caches and two attention masks, and hands each layer
    // whichever pair matches its attention type. The mask tensor does not say which is which: both
    // are named "attn_inp_kq_mask" by build_attn_inp_kq_mask(), and both carry the same n_kv because
    // llama_kv_cache::get_n_kv() pads occupancy up to a common multiple.
    //
    // The KV cache does say. Each cache allocates cache_k_l<N> once at load time with its own cell
    // count: the windowed cache is sized from the window
    // (PAD(min(size_base, n_swa*(unified ? n_seq_max : 1) + n_ubatch), 256), see
    // llama_kv_cache_iswa), the full-attention one spans the whole context. Read the LEAF buffer
    // behind the VIEW rather than the VIEW itself: the leaf extent is a constant per layer, known
    // from the first graph onwards, while the view grows with context depth and would invert the
    // comparison at shallow depth.
    //
    // Layers whose leaf is smaller than the largest leaf are the windowed ones. Equal extents do not
    // rule them out: the windowed cache is padded to n_swa + n_ubatch, which can equal the full
    // context (gemma-4 at -c 1024 -ub 512). See the mask fallback below.
    //
    // Getting this wrong is silent and severe: with the windowed layers classified as
    // full-attention, permute's KV slicing uses attention_size instead of attention_size_swa. The
    // two agree while the context is shorter than the window, then diverge, and the mask add fails
    // shape inference ("Failed to broadcast-merge input shapes") partway into a long prompt.
    {
        std::map<int, int64_t> layer_extent;                      // layer -> leaf cache_k cell count
        std::map<int, const ggml_tensor *> layer_mask;            // layer -> mask it consumes
        int64_t max_extent = 0;

        for (int i = 0; i < cgraph->n_nodes; i++) {
            const ggml_tensor * mask = get_attention_op_mask(cgraph->nodes[i]);
            if (mask == nullptr) {
                continue;
            }
            const ggml_tensor * cache_k_view = get_attention_cache_k_permute(cgraph->nodes[i])->src[0];
            if (cache_k_view->op != GGML_OP_VIEW) {
                continue;
            }
            const ggml_tensor * leaf = cache_k_view->src[0];
            auto layer = extract_layer_from_name(leaf->name);
            if (!layer.has_value()) {
                continue;
            }
            layer_extent[layer.value()] = leaf->ne[1];
            // the layer's own attention comes first: gemma-4's KV-shared layers read the same cache with mask rows
            // taken from the graph input
            layer_mask.emplace(layer.value(), mask);
            max_extent = std::max(max_extent, leaf->ne[1]);
            if (mask->op == GGML_OP_NONE) {
                const ggml_tensor * layer_input_mask = layer_mask[layer.value()];
                if (layer_input_mask != mask && layer_input_mask->op == GGML_OP_NONE) {
                    // a second input mask on the cache of a layer: the mask rows of gemma-4's KV-shared layers
                    model_params.pruned_masks.emplace(mask, layer_input_mask);
                } else {
                    model_params.kq_masks.insert(mask);
                }
            }
        }

        if (!model_params.pruned_masks.empty()) {
            // The first output row index list gathers the rows of the KV-shared layers, a later one the output rows
            // among them
            for (int i = 0; i < cgraph->n_nodes; i++) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (node->op != GGML_OP_GET_ROWS || !is_output_idx(node->src[1], node)) {
                    continue;
                }
                if (model_params.prune_ids == nullptr) {
                    model_params.prune_ids = node->src[1];
                } else if (node->src[1] != model_params.prune_ids) {
                    model_params.prune_keep = node->src[1];
                }
            }
            if (model_params.prune_ids == nullptr) {
                throw std::runtime_error("OpenVINO: masks of KV-shared layers without their row index list");
            }
        }

        for (const auto & [layer, extent] : layer_extent) {
            if (extent < max_extent) {
                model_params.swa_layers.push_back(layer);
                if (model_params.swa_mask == nullptr) {
                    model_params.swa_mask = layer_mask[layer];
                }
            }
        }

        // equal extents: tell the two masks apart by the layers that read them, the larger group gets the swa role (gemma-4: 4 of 5 layers). Groups of equal size (gpt-oss alternates the two) can not be told apart, so the group of the first layer takes the role. Leaving them unclassified would give both masks one parameter.
        // Two masks do not imply swa (deepseek sparse attention builds two full masks), but the role does not need them to: it gives each group its own mask, KV write indices and attention size, which is right either way.
        // The only use of the window itself, the stateful mask rebuild, reads it back from the mask, and on a full mask that gives back the causal mask. Decide from the first graph, before the window shows in the mask, so the graph does not change, and is not recompiled, when it does.
        // TODO: "larger group is swa" is a model-level guess. Revisit when llama.cpp tells the backend which layers use a sliding window. Stateless graphs only need the two groups kept apart (separate mask, KV write index and attention size inputs), not the swa role itself, so the guess could be limited to stateful execution.
        if (model_params.swa_layers.empty()) {
            std::map<const ggml_tensor *, std::vector<int>> mask_layers;
            for (const auto & [layer, mask] : layer_mask) {
                mask_layers[mask].push_back(layer);
            }
            if (mask_layers.size() == 2) {
                auto swa = mask_layers.begin();
                const auto & first = swa->second;
                const auto & second = std::next(swa)->second;
                if (second.size() > first.size() || (second.size() == first.size() && second.front() < first.front())) {
                    swa = std::next(swa);
                }
                model_params.swa_layers = swa->second;
                model_params.swa_mask = swa->first;
            }
        }
        std::sort(model_params.swa_layers.begin(), model_params.swa_layers.end());

        if (ggml_openvino_getenv_int("GGML_OPENVINO_LOG_SWA_LAYERS")) {
            std::string per_layer;
            for (const auto & [layer, extent] : layer_extent) {
                per_layer += " " + std::to_string(layer) + ":" + std::to_string(extent) +
                             (extent < max_extent ? "(swa)" : "");
            }
            GGML_LOG_WARN("ov-swa: attn_layers=%zu max_extent=%ld swa_layers=%zu |%s\n", layer_extent.size(),
                          (long) max_extent, model_params.swa_layers.size(), per_layer.c_str());
        }
    }

    bool rope_seen = false;
    const ggml_tensor * flat_kv_self_buf = nullptr;
    size_t flat_kv_self_row_bytes = 0;
    std::vector<size_t> flat_kv_self_read_offs;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        // `-fa off` stores the V cache transposed: SET_ROWS writes it through a [1, n] reshape, one element per row
        if (node->op == GGML_OP_SET_ROWS && node->src[2] != nullptr && node->src[2]->op == GGML_OP_RESHAPE &&
            node->src[2]->ne[0] == 1 && is_kvcache(node->src[2]->src[0], nullptr)) {
            model_params.v_trans = true;
        }
        if (node->op == GGML_OP_FLASH_ATTN_EXT) {
            float logit_softcap = 0.0f;
            memcpy(&logit_softcap, (const float *) node->op_params + 2, sizeof(float));
            model_params.softcap_attn = model_params.softcap_attn || logit_softcap != 0.0f;
        }
        const int attention_pattern_case = get_attention_pattern_case(node);
        if (attention_pattern_case != -1) {
            ggml_tensor * cache_k_permute = get_attention_cache_k_permute(node);
            ggml_tensor * mask = nullptr;

            switch (attention_pattern_case) {
            case 0:
            case 1:
                mask = node->src[3];
                break;
            case 2:
            case 3:
                mask = node->src[1];
                break;
            case 4: {
                // whisper: K is a direct VIEW_3D of kv_self.k, no PERMUTE node (-fa and -nfa)
                const bool is_fa = node->op == GGML_OP_FLASH_ATTN_EXT;
                const ggml_tensor * kq = is_fa ? nullptr : softmax_scores_source(node->src[0]);
                auto * cache_k_view = is_fa ? node->src[1] : kq->src[0];
                auto * q_tensor = is_fa ? node->src[0] : kq->src[1];
                const ggml_tensor * mask_src = is_fa ? node->src[3] : node->src[1];
                model_params.head_size = static_cast<int>(cache_k_view->ne[0]);
                model_params.n_heads_kv = static_cast<int>(cache_k_view->ne[2]);
                model_params.n_seq = 1;
                compute_params.token_len_per_seq = static_cast<int>(q_tensor->ne[1]);
                compute_params.input_len = std::max<int>(compute_params.input_len, static_cast<int>(q_tensor->ne[1]));
                compute_params.attention_size = static_cast<int>(cache_k_view->ne[1]);
                while (mask_src != nullptr && mask_src->op == GGML_OP_CPY) {
                    mask_src = mask_src->src[0];
                }
                if (mask_src != nullptr && mask_src->op == GGML_OP_NONE) {
                    compute_params.mask_name = get_tensor_ov_name(cgraph, mask_src);
                    compute_params.n_seq_active = static_cast<int>(mask_src->ne[3]);
                }
                // Derive shared kv_head write offset and per-layer capacity for flat self-attention KV buffers.
                if (cache_k_view->view_src != nullptr) {
                    const ggml_tensor * kv_buf = cache_k_view->view_src;
                    if (kv_buf->buffer != nullptr) {
                        model_params.kv_buffer_ctx_id = ggml_backend_openvino_buffer_get_ctx_id(kv_buf->buffer);
                    }
                    const size_t elem_sz = ggml_type_size(kv_buf->type);
                    const int64_t n_state = cache_k_view->ne[0] * cache_k_view->ne[2];
                    if (elem_sz > 0 && n_state > 0) {
                        const size_t row_bytes = static_cast<size_t>(n_state) * elem_sz;
                        if (flat_kv_self_buf == nullptr) {
                            flat_kv_self_buf = kv_buf;
                            flat_kv_self_row_bytes = row_bytes;
                        }
                        if (kv_buf == flat_kv_self_buf && row_bytes == flat_kv_self_row_bytes) {
                            flat_kv_self_read_offs.push_back(cache_k_view->view_offs);
                        }
                    }
                    if (elem_sz > 0 && n_state > 0 && compute_params.flat_kv_write_head == -1) {
                        const size_t row_bytes = static_cast<size_t>(n_state) * elem_sz;
                        for (int j = i - 1; j >= 0; --j) {
                            const ggml_tensor * wn = cgraph->nodes[j];
                            if (wn->op == GGML_OP_CPY && wn->src[0] != nullptr && wn->src[1] != nullptr &&
                                wn->src[1]->op == GGML_OP_VIEW && wn->src[1]->view_src == kv_buf &&
                                wn->src[1]->view_offs >= cache_k_view->view_offs) {
                                const size_t rel = wn->src[1]->view_offs - cache_k_view->view_offs;
                                if (rel % row_bytes == 0) {
                                    compute_params.flat_kv_write_head = static_cast<int>(rel / row_bytes);
                                    compute_params.flat_kv_write_len = static_cast<int>(wn->src[0]->ne[1]);
                                }
                                break;
                            }
                        }
                    }
                }
                continue;
            }
            case 5: {
                // whole-buffer fallback (split whisper graphs): cross-attention or encoder self-attention
                auto * cache_k_view = node->src[1];
                compute_params.token_len_per_seq = node->src[0]->ne[1];
                compute_params.attention_size_static = cache_k_view->ne[1];
                continue;
            }
            default:
                break;
            }

            assert(cache_k_permute != nullptr);

            model_params.head_size = cache_k_permute->ne[0];
            model_params.n_heads_kv = cache_k_permute->ne[2];
            // gemma-4's KV-shared layers attend for the output tokens only, so the batch is the largest query
            compute_params.input_len = std::max<int>(compute_params.input_len, node->src[0]->ne[1]);
            compute_params.token_len_per_seq = std::max<int>(compute_params.token_len_per_seq, node->src[0]->ne[1]);

            auto * cache_k_view = cache_k_permute->src[0];
            if (cache_k_view->op != GGML_OP_VIEW || mask == nullptr) {
                continue;
            }

            ggml_tensor * cache_k = cache_k_view->src[0];
            const auto layer_opt = extract_layer_from_name(cache_k->name);
            if (!layer_opt) {
                continue;
            }
            const int layer = *layer_opt;

            // Classified by the pre-pass above, which groups layers by mask tensor identity. The
            // mask NAME cannot be used: build_attn_inp_kq_mask() gives both masks the same name.
            const bool layer_is_swa = std::find(model_params.swa_layers.begin(), model_params.swa_layers.end(),
                                                layer) != model_params.swa_layers.end();

            model_params.kv_buffer_ctx_id = ggml_backend_openvino_buffer_get_ctx_id(cache_k->buffer);
            model_params.n_heads_kv_per_layer[layer] = cache_k_permute->ne[2];
            if (layer_is_swa) {
                model_params.ctx_per_seq_swa = cache_k->ne[1];
            } else {
                model_params.ctx_per_seq = cache_k->ne[1];
                model_params.n_seq = cache_k->ne[2];
            }

            compute_params.n_seq_active = mask->ne[3];
            size_t offset;
            memcpy(&offset, cache_k_view->op_params, sizeof(size_t));
            compute_params.seq_active_start = offset / cache_k->nb[2];

            // a mask that is itself a graph input has the shape of its OV parameter
            const std::string mask_name = mask->op != GGML_OP_NONE || model_params.pruned_masks.count(mask) ?
                                              std::string() :
                                          mask == model_params.swa_mask ? get_tensor_ov_name(cgraph, mask) + "_swa" :
                                                                          get_tensor_ov_name(cgraph, mask);
            // gemma-4's KV-shared layers come last and take their mask rows from the input masks with GET_ROWS: keep
            // the name and window read from the input
            const bool derived_mask = mask_name.empty();
            if (layer_is_swa) {
                compute_params.attention_size_swa = mask->ne[0];
                if (!derived_mask || compute_params.mask_swa_name.empty()) {
                    // only the stateful SWA mask uses the window
                    if (ggml_openvino_getenv_int("GGML_OPENVINO_STATEFUL_EXECUTION")) {
                        compute_params.swa_window = get_swa_window_from_mask(mask);
                    }
                    compute_params.mask_swa_name = mask_name;
                }
            } else {
                compute_params.attention_size = mask->ne[0];
                compute_params.n_kv = mask->ne[0];
                if (!derived_mask || compute_params.mask_name.empty()) {
                    compute_params.mask_name = mask_name;
                }
            }
            if (is_static) {
                const bool slice_prefill =
                    ggml_openvino_kv_slice_enabled() && compute_params.input_len > 1;
                if (!slice_prefill) {
                    compute_params.attention_size = model_params.ctx_per_seq;
                }
                compute_params.attention_size_swa = model_params.ctx_per_seq_swa;
                compute_params.token_len_per_seq = 1;
            }
        }

        if (node->op == GGML_OP_MUL_MAT && node->src[0]->op == GGML_OP_PERMUTE &&
            node->src[0]->src[0]->op == GGML_OP_VIEW && is_kvcache(node->src[0]->view_src, node->view_src)) {
            if (node->src[1]->op == GGML_OP_PERMUTE && node->src[1]->src[0]->op == GGML_OP_VIEW &&
                node->src[1]->src[0]->src[0]->op == GGML_OP_ROPE) {
                compute_params.attention_size = node->ne[0];
                compute_params.mask_name.clear();
            }
        }

        // if the node op is TRANSPOSE and its input is PERMUTE and the source of the PERMUTE is VIEW, then get the attention size with the TRANSPOSE node ne[0] (in case no GGML_OP_FLASH_ATTN_EXT)
        if (node->op == GGML_OP_TRANSPOSE && node->src[0]->op == GGML_OP_PERMUTE &&
            node->src[0]->src[0]->op == GGML_OP_VIEW) {
            compute_params.attention_size = node->ne[0];
            compute_params.mask_name.clear();
            if (is_static && !(ggml_openvino_kv_slice_enabled() && compute_params.input_len > 1)) {
                compute_params.attention_size = model_params.ctx_per_seq;
            }
        }
        if (node->op == GGML_OP_ROPE) {
            if (compute_params.token_len_per_seq == -1 && node->src[1] != nullptr) {
                compute_params.token_len_per_seq = ggml_nelements(node->src[1]);
            }

            // Multiple ROPE ops can disagree on op_params (e.g. gemma4's mixed SWA/non-SWA layers with different
            // n_dims or freq_base). Track divergence for the graph key and for decoder reuse.
            static_assert(sizeof(model_params.rope_params) == sizeof(int32_t) * 16, "rope_params size");
            if (!rope_seen) {
                memcpy(model_params.rope_params, node->op_params, sizeof(int32_t) * 16);
                rope_seen = true;
            } else if (memcmp(model_params.rope_params, node->op_params, sizeof(int32_t) * 16) != 0) {
                model_params.mixed_rope_params = true;
            }
        }
        if (node->op == GGML_OP_GATED_DELTA_NET) {
            model_params.state_size = node->src[0]->ne[0];
            model_params.has_rs_rollback |= node->op_params[0] > 1;
            compute_params.gdn_attention_rows[get_tensor_ov_name(cgraph, node)] = node->src[2]->ne[2] * node->src[2]->ne[3];
        }
        if (is_sampling_view(node)) {
            compute_params.sampling_rows[get_tensor_ov_name(cgraph, node)] =
                (node->flags & GGML_TENSOR_FLAG_COMPUTE) ? node->view_offs / node->src[0]->nb[1] : 0;
        }
        if (is_gdn_snapshot_writeback(node)) {
            const auto * source = node->src[0];
            const auto * destination = node->src[1];
            const auto * packed = source->src[0];
            ComputeParams::RsWriteback writeback;
            writeback.slot_begin = destination->view_offs / destination->nb[1];
            writeback.src_begin = source->view_offs / packed->nb[1];
            writeback.seq_count = destination->ne[1];
            writeback.snapshot_stride = destination->nb[2] / destination->nb[1];
            compute_params.rs_writebacks[get_tensor_ov_name(cgraph, node)] = writeback;
        }
        if (is_ssm_state_writeback(node)) {
            ComputeParams::RsWriteback writeback;
            writeback.slot_begin = (int64_t) (node->src[1]->view_offs / node->src[1]->nb[1]);
            compute_params.rs_writebacks[get_tensor_ov_name(cgraph, node)] = writeback;
        }
        if (is_conv_state_snapshot_writeback(node)) {
            const auto source = node->src[0];
            const auto dest = node->src[2];
            ComputeParams::RsWriteback writeback;
            writeback.slot_begin = dest->view_offs / node->view_src->nb[1];
            writeback.src_begin = source->view_offs / source->nb[0];
            writeback.seq_count = dest->ne[3];
            writeback.snapshot_stride = dest->nb[1] / node->view_src->nb[1];
            writeback.window_count = source->ne[1];
            compute_params.rs_writebacks[get_tensor_ov_name(cgraph, node)] = writeback;
            compute_params.s_copy_active_slot_len = dest->ne[3];
        }
        if (is_recurrent_cache_reset(node)) {
            if (model_params.n_rs_slots == -1) {
                model_params.n_rs_slots = node->view_src->ne[1];
            } else {
                GGML_ASSERT(model_params.n_rs_slots == node->view_src->ne[1]);
            }
            const int reset_len = ggml_nelements(node) / node->view_src->ne[0];
            const int reset_idx = node->src[0]->view_offs / node->view_src->nb[1];
            if (compute_params.cache_rs_reset_len >= 0 &&
                (compute_params.cache_rs_reset_len != reset_len ||
                 (reset_len > 0 && compute_params.cache_rs_reset_idx != reset_idx))) {
                compute_params.shared_rs_reset = false;
            }
            compute_params.cache_rs_reset_len = reset_len;
            compute_params.cache_rs_reset_idx = reset_idx;
        }
        if (!is_static && is_rs_cache_read(cgraph, node)) {
            compute_params.rs_read_slots[get_tensor_ov_name(cgraph, node)] =
                (int64_t) (node->view_offs / node->src[0]->nb[1]);
        }
        // Capture the destination slot block of every recurrent state cache writeback, plus the
        // source window needed by conv state and packed GDN rollback writes. The active sequences
        // occupy a contiguous slot block [begin, begin + n_seqs) of the cache; these offsets move
        // with the batch, so they are fed to the cached model as runtime inputs.
        if (node->op == GGML_OP_CPY && node->view_src != nullptr && is_recurrent_cache(node->view_src) &&
            node->src[1] != nullptr && node->src[1]->op == GGML_OP_VIEW && node->src[1]->view_src == node->view_src) {
            const bool is_conv = is_conv_state_writeback(node);
            const bool is_gdn = node->src[0]->op == GGML_OP_VIEW && node->src[0]->src[0] != nullptr &&
                                node->src[0]->src[0]->op == GGML_OP_GATED_DELTA_NET;
            const bool is_extra_view = node->src[0]->op == GGML_OP_VIEW &&
                                       node->src[0]->src[0]->op == GGML_OP_GET_ROWS;
            const bool is_extra = node->src[0]->op == GGML_OP_GET_ROWS || is_extra_view;
            const bool is_gdn_rollback =
                is_gdn && node->src[0]->src[0]->op_params[1] == 0 && ggml_are_same_shape(node->src[0], node->src[1]);

            const ggml_tensor * dest_view = node->src[1];
            const ggml_tensor * cache = node->view_src;
            const size_t row_bytes = cache->ne[0] * ggml_type_size(cache->type);
            if (is_gdn_rollback) {
                // Rollback GDN exposes an already-flattened [state, seq, snapshot] VIEW and copies
                // it to an identically-shaped cache VIEW. Non-rollback copies native 4-D state
                // [value, key, head, seq] into flattened cache rows, so the shapes differ. This
                // signature is local to the CPY and still works when fallback splits the graph.
                model_params.has_rs_rollback = true;
            }
            if (row_bytes > 0 && (is_conv || is_gdn || is_extra) &&
                !(is_gdn && node->src[0]->src[0]->op_params[0] > 1)) {
                ComputeParams::RsWriteback writeback;
                writeback.slot_begin = (int) (dest_view->view_offs / row_bytes);
                if (is_conv) {
                    writeback.src_begin = (int) (node->src[0]->view_offs / node->src[0]->view_src->nb[0]);
                    if (dest_view->ne[0] == cache->ne[0] && dest_view->view_offs % row_bytes == 0) {
                        auto & begin = compute_params.conv_history_slot_begin;
                        begin = begin == -1 || begin == writeback.slot_begin ? writeback.slot_begin : -2;
                    }
                } else if (is_gdn && !is_gdn_rollback && node->src[0]->src[0]->op_params[1] == 0 &&
                           dest_view->ne[0] == cache->ne[0] && dest_view->view_offs % row_bytes == 0) {
                    auto & begin = compute_params.gdn_state_slot_begin;
                    begin = begin == -1 || begin == writeback.slot_begin ? writeback.slot_begin : -2;
                } else if (is_gdn_rollback) {
                    writeback.src_begin = (int) (node->src[0]->view_offs / node->src[0]->view_src->nb[1]);
                } else if (is_extra_view) {
                    writeback.src_begin = (int) (node->src[0]->view_offs / row_bytes);
                    if (!is_static && is_rs_cache_gather(node->src[0]->src[0])) {
                        // the OV gather keeps the n_rs - rows states that build_rs skips (GET_ROWS op_case 3)
                        const ggml_tensor * rows = node->src[0]->src[0]->src[1];
                        writeback.src_begin += (int) (rows->src[0]->ne[0] - rows->ne[0]);
                    }
                }
                compute_params.rs_writebacks[get_tensor_ov_name(cgraph, node)] = writeback;
            }
            if (is_conv || is_gdn) {
                // One cache row per active sequence: [conv_state_size, n_seqs] (qwen35) or, with the q/k/v conv
                // states packed in one row, [d_conv - 1, d_inner, n_seqs] (bailingmoe3), so count the rows spanned.
                compute_params.s_copy_active_slot_len = (int) ((ggml_nbytes(dest_view) + row_bytes - 1) / row_bytes);
            }
        }
    }
    if (flat_kv_self_buf != nullptr && flat_kv_self_row_bytes > 0 && model_params.ctx_per_seq <= 0) {
        std::sort(flat_kv_self_read_offs.begin(), flat_kv_self_read_offs.end());
        flat_kv_self_read_offs.erase(std::unique(flat_kv_self_read_offs.begin(), flat_kv_self_read_offs.end()),
                                     flat_kv_self_read_offs.end());
        if (flat_kv_self_read_offs.size() >= 2) {
            size_t min_stride = flat_kv_self_read_offs[1] - flat_kv_self_read_offs[0];
            for (size_t k = 2; k < flat_kv_self_read_offs.size(); ++k) {
                min_stride = std::min(min_stride, flat_kv_self_read_offs[k] - flat_kv_self_read_offs[k - 1]);
            }
            model_params.ctx_per_seq = static_cast<int>(min_stride / flat_kv_self_row_bytes);
        } else {
            model_params.ctx_per_seq = static_cast<int>(ggml_nbytes(flat_kv_self_buf) / flat_kv_self_row_bytes);
        }
    }
    if (is_static && compute_params.flat_kv_write_head >= 0 && model_params.ctx_per_seq > 0) {
        const int needed_rows = std::max(compute_params.attention_size,
                                         compute_params.flat_kv_write_head + compute_params.flat_kv_write_len);
        compute_params.attention_size = ggml_openvino_static_kv_window(needed_rows, model_params.ctx_per_seq, 256);
    }
    if (model_params.n_heads_kv == -1) {
        for (int i = 0; i < cgraph->n_nodes; i++) {
            const auto * node = cgraph->nodes[i];
            const ggml_tensor * mask = nullptr;
            if (node->op == GGML_OP_SOFT_MAX) {
                mask = node->src[1];
            } else if (node->op == GGML_OP_FLASH_ATTN_EXT) {
                mask = node->src[3];
            } else {
                continue;
            }
            if (mask == nullptr || mask->op != GGML_OP_NONE || !(mask->flags & GGML_TENSOR_FLAG_INPUT) ||
                node->src[0] == nullptr) {
                continue;
            }
            model_params.is_cacheless_attn = true;
            model_params.n_seq = 1;
            model_params.ctx_per_seq = mask->ne[0];
            compute_params.input_len = node->src[0]->ne[1];
            compute_params.token_len_per_seq = compute_params.input_len;
            break;
        }
        if (!model_params.is_cacheless_attn && model_params.state_size < 0) {
            model_params.is_cacheless_attn = true;
            model_params.n_seq = 1;
        }
    }

    auto * output_tensor = cgraph->nodes[cgraph->n_nodes - 1];
    compute_params.output_len = output_tensor->ne[1];
    if (model_params.is_cacheless_attn) {
        model_params.cacheless_output_rows = output_tensor->ne[1];
    }
    {
        bool has_output_idx = false;
        for (int i = 0; i < cgraph->n_nodes; i++) {
            const auto * node = cgraph->nodes[i];
            if (node->op == GGML_OP_GET_ROWS && is_output_idx(node->src[1], node)) {
                compute_params.output_len = node->src[1]->ne[0];
                has_output_idx = true;
                break;
            }
        }
        if (is_static && compute_params.flat_kv_write_head >= 0 && !has_output_idx) {
            compute_params.output_len = 1;
        }
    }
    // for NPU, output_len is always 1 except for llama-perplexity
    if (is_static && compute_params.output_len == 0) {
        compute_params.output_len = 1;
    }
    // A sliced static prefill attends base*2^k KV rows (base from GGML_OPENVINO_KV_SLICE): every attended size needs
    // its own compiled prefill model, so a growing sequence compiles one when the attended length doubles, not for
    // each ubatch. Rounding up adds masked rows, which cost prefill time, so it stops at the next window.
    if (is_static && ggml_openvino_kv_slice_enabled() && compute_params.input_len > 1 &&
        !model_params.is_cacheless_attn && compute_params.flat_kv_write_head < 0 &&
        compute_params.attention_size > 0 && model_params.ctx_per_seq > 0) {
        compute_params.attention_size = ggml_openvino_static_kv_window(
            compute_params.attention_size, model_params.ctx_per_seq, ggml_openvino_kv_slice_base());
    }
    // The GPU plugin keeps device memory for each KV length it sees, and llama.cpp grows the KV length in steps of
    // 256. Round it up (ggml_openvino_gpu_kv_window), so that a long context uses a few lengths and not one per step.
    // The KQ mask input is padded to this length with -inf (convert_ggml_input_to_ov).
    if (!is_static && ggml_openvino_is_gpu() && ggml_openvino_getenv_int("GGML_OPENVINO_GPU_KV_ROUND_UP", 1) &&
        !ggml_openvino_getenv_int("GGML_OPENVINO_STATEFUL_EXECUTION") &&
        !compute_params.mask_name.empty() && compute_params.attention_size > 0 && model_params.ctx_per_seq > 0) {
        compute_params.attention_size = ggml_openvino_gpu_kv_window(compute_params.attention_size,
                                                                    model_params.ctx_per_seq, compute_params.input_len);
    }
    model_params.ctx = model_params.ctx_per_seq * model_params.n_seq;
    return {model_params, compute_params};
}

void GgmlOvDecoder::validate_cgraph() const {
    if (m_model_params.n_seq > 1 && m_is_static == true) {
        throw std::runtime_error("n_seq > 1 is not supported on NPU. Try setting -np 1 or --kv-unified.");
    }
}

bool GgmlOvDecoder::has_inp_embd_leaf_use(const ggml_tensor * tensor) const {
    for (int i = 0; i < m_cgraph->n_nodes; i++) {
        if (is_inp_embd_leaf(tensor, m_cgraph->nodes[i])) {
            return true;
        }
    }
    return false;
}

ov::PartialShape GgmlOvDecoder::get_graph_input_shape(const ggml_tensor * op,
                                                      const ggml_tensor * input,
                                                      int dynamic_dim_index) const {
    if (m_naive) {
        return input != nullptr ? ov::PartialShape{get_shape(input)} : ov::PartialShape{get_shape(op)};
    }
    const std::string name = input != nullptr ? std::string(input->name) : std::string();
    ov::PartialShape input_shape;
    bool kv_layout_4d = false;

    if (m_model_params.is_dynamic_vision && input && op->op == GGML_OP_IM2COL &&
        input == op->src[1]) {
        return ov::PartialShape{input->ne[3], input->ne[2], -1, -1};
    }

    if (is_inp_tok(input, op) || is_inp_pos(input, op)) {
        // tokens or positions
        if (m_is_static && (m_model_params.is_cacheless_attn || is_inp_tok_broadcast(input, op))) {
            input_shape = ov::PartialShape{get_shape(input)};
        } else {
            int len = m_is_static ? (m_is_prefill ? m_prefill_chunk_size : 1) : -1;
            if (m_is_static && is_inp_pos(input, op)) {
                // IMROPE stacks n_planes (t/h/w/e) position planes back to back
                len *= get_inp_pos_n_planes(op);
            }
            input_shape = ov::PartialShape{1, 1, 1, len};
        }

    } else if (is_output_idx(input, op)) {
        // output index
        if (m_is_static && m_model_params.is_cacheless_attn) {
            // Bound unchanged. A pooled graph has two index inputs of different lengths: out_ids and cls.
            input_shape = ov::PartialShape{get_shape(input)};
        } else {
            input_shape = ov::PartialShape{1, 1, 1, m_is_static ? m_compute_params.output_len : -1};
        }

    } else if (!m_is_static && is_dynamic_embedding_input(input, op)) {
        input_shape = ov::PartialShape{get_shape(input)};
        input_shape[2] = -1;

    } else if (m_is_static && !m_model_params.is_cacheless_attn && is_activation_input(input, op)) {
        input_shape = ov::PartialShape{1, 1, m_is_prefill ? m_prefill_chunk_size : 1, input->ne[0]};

    } else if (is_inp_mean(input, op)) {
        input_shape = m_is_static ? ov::PartialShape{1, 1, input->ne[1], m_prefill_chunk_size} :
                                    ov::PartialShape{1, 1, -1, -1};

    } else if (is_inp_scale_rows(input, op)) {
        input_shape = ov::PartialShape{1, 1, m_is_static ? (m_is_prefill ? m_prefill_chunk_size : 1) : -1, 1};

    } else if (is_inp_attn_scale(input, op)) {
        input_shape = ov::PartialShape{1, m_is_static ? (m_is_prefill ? m_prefill_chunk_size : 1) : -1, 1, 1};

    } else if (is_inp_mask(input, op)) {
        // mask
        if (m_is_static) {
            // The sliding-window mask spans the window cache, which is smaller than the context once
            // the context exceeds n_swa + n_ubatch (gemma-4 at -c 4096 -ub 1024: 1536 vs 4096 cells).
            // Both masks are named "attn_inp_kq_mask", so tell them apart by tensor identity.
            const bool swa_mask = is_swa_mask(input);
            int attention_size = swa_mask ? m_model_params.ctx_per_seq_swa * m_model_params.n_seq : m_model_params.ctx;
            // A cacheless (encoder) graph has no KV window: its mask spans its own tokens (ctx_per_seq is the mask
            // width), and attention_size stays unset.
            if (m_compute_params.flat_kv_write_head >= 0) {
                const int kv_window =
                    m_compute_params.attention_size > 0 ? m_compute_params.attention_size : m_model_params.ctx;
                const int t_static = m_is_prefill ? m_prefill_chunk_size : 1;
                input_shape = ov::PartialShape{1, 1, t_static, kv_window + t_static};
            } else {
                const bool kv_window = !m_model_params.is_cacheless_attn &&
                                       (m_is_prefill ? ggml_openvino_kv_slice_enabled() :
                                                       ggml_openvino_npu_decode_bucket() > 0);
                if (kv_window) {
                    attention_size = swa_mask ? m_compute_params.attention_size_swa : m_compute_params.attention_size;
                }
                input_shape = ov::PartialShape{1, 1, m_is_prefill ? m_prefill_chunk_size : 1, attention_size};
            }
        } else if (m_is_stateful) {
            input_shape = ov::PartialShape{1, 1, -1, -1};
        } else {
            input_shape = ov::PartialShape{-1, 1, -1, -1};
        }

    } else if (is_recurrent_cache(input)) {
        input_shape = ov::PartialShape{get_shape(input)};
        if (!m_is_static && !m_is_stateful && input->ne[1] > 1) {
            input_shape[2] = -1;
        }

    } else if (is_kvcache(input, op)) {
        // kvcache
        input_shape = ov::PartialShape{get_shape(input)};
        // Whisper.cpp uses a fixed size 1D KV buffer [N, 1, 1, 1] (GGML) or [1, 1, 1, N] (OV).
        // the token fill level is handled by token_len_per_seq + dynamic mask input.
        // skip dynamic dim and stateful reshape for this layout.
        const bool is_flat_kv = (input->ne[1] == 1 && input->ne[2] == 1 && input->ne[3] == 1);
        if (!m_is_static && !is_flat_kv) {
            // do not fix ctx size to make llama-bench work across test params
            input_shape[2] = -1;
        } else if (m_is_prefill ? ggml_openvino_kv_slice_enabled() :
                                  m_is_static && ggml_openvino_npu_decode_bucket() > 0) {
            const auto layer = extract_layer_from_name(name);
            if (layer.has_value() && !is_swa_layer(*layer) && m_compute_params.attention_size > 0 &&
                m_compute_params.attention_size < input_shape[2].get_length()) {
                const int attention_size = m_compute_params.attention_size;
                input_shape[2] = attention_size;
            }
            if (layer.has_value() && !is_swa_layer(*layer) && ggml_openvino_npu_kv_head_major_enabled()) {
                GGML_ASSERT(input_shape[1].get_length() == 1);
                const int64_t heads = get_n_heads_kv_for_tensor(input);
                const int64_t head_size = input_shape[3].get_length() / heads;
                input_shape = name.rfind("cache_v_l", 0) == 0 ?
                                  ov::PartialShape{1, heads, head_size, input_shape[2]} :
                                  ov::PartialShape{1, heads, input_shape[2], head_size};
            }
        }
        if ((is_stateful() && !is_flat_kv) || is_kvcache_4d(input)) {
            // Convert stateless KV cache layout [1, 1, seq, n_heads_kv * head_size]
            // to stateful layout [1, seq, n_heads_kv, head_size]. Stateless GPU graphs use the same
            // layout for the caches that qualify (see is_kvcache_4d), bound over the same memory.
            // NOTE: Gemma4 uses per-layer-type KV shapes, so no single scalar describes every
            // layer. E2B varies only the head size (sliding 256, full 512); 12B also varies the
            // head COUNT (sliding 8 x 256, full 1 x 512). Take the head count for this tensor's
            // own layer type and derive the head size from its own combined dim, so both layer
            // types get the correct split. Using the model-level count split 12B's sliding
            // states as 1 x 2048 and decoded garbage.
            assert(input_shape.size() == 4 && input_shape[0] == 1 && input_shape[1] == 1 &&
                   input_shape[2].is_dynamic() && input_shape[3].is_static());
            const int n_heads_kv = get_n_heads_kv_for_tensor(input);
            assert(n_heads_kv > 0 && input_shape[3].get_length() % n_heads_kv == 0);
            const int64_t combined_dim = input_shape[3].get_length();  // n_heads_kv * head_size
            const int64_t head_size = combined_dim / n_heads_kv;
            input_shape = {input_shape[0], ov::Dimension::dynamic(), n_heads_kv, head_size};
            kv_layout_4d = true;
        }

    } else if (is_kv_idx(input, op)) {
        // kv update index
        int len = m_is_static ? (m_is_prefill ? m_prefill_chunk_size : 1) : -1;
        input_shape = ov::PartialShape{1, 1, 1, len};

    } else if (is_inp_s_copy(input, op) || is_s_copy_leaf(input)) {
        // On NPU the total slot count (n_seq_max) is fixed at translation time, so the s_copy
        // index list has a static length; on CPU/GPU it may change across compiles (defrag).
        input_shape = m_is_static ? ov::PartialShape{get_shape(input)} : ov::PartialShape{1, 1, 1, -1};

    } else if (input != nullptr && op != nullptr && ((m_is_static && is_inp_emb(input, op)) || has_inp_embd_leaf_use(input))) {
        input_shape = ov::PartialShape{get_shape(input)};
        if (!m_is_static) {
            input_shape[2] = -1;
        } else if (!m_model_params.is_cacheless_attn) {
            input_shape[2] = m_is_prefill ? m_prefill_chunk_size : 1;
        }
    }
    else {
        input_shape = ov::PartialShape{get_shape(input)};
    }
    // A static graph (NPU) keeps the fixed token count set above; only a split static graph, whose parts are fed by other backends, marks the dimension dynamic. Without this the token dimension of inp_tokens becomes dynamic in the NPU graph (and, for example, the GATED_DELTA_NET pad masking fails).
    // the 4-D KV layout already has its ctx axis (1) dynamic; 3 - dynamic_dim_index would hit the head axis. A quantized KV cache read by the CPY of a K shift has no dynamic dim recorded; its row bytes stay static.
    if (dynamic_dim_index != -1 && (!m_is_static || m_model_is_splitted) && !kv_layout_4d &&
        !is_quantized_kvcache(input)) {
        input_shape[3 - dynamic_dim_index] = -1;
    }
    // A static cacheless (encoder) graph pads K and V up to the mask width (TAG_NO_CACHE_PAD, see translate_pad), so
    // its softmax mask keeps the width set above.
    const bool static_cacheless = m_is_static && m_model_params.is_cacheless_attn;
    if (op->op == GGML_OP_SOFT_MAX && op->src[1] != nullptr && op->src[1]->op == GGML_OP_NONE &&
        op->src[1]->flags & GGML_TENSOR_FLAG_INPUT && op->src[1] == input && !static_cacheless &&
        m_compute_params.flat_kv_write_head < 0) {
        // for softmax input mask, the shape is [1, 1, seq_active, seq_active], where seq_active is determined by the input active sequence length instead of the kv cache sequence length
        if (m_is_static) {
            const int64_t seq_active = m_is_prefill ? m_prefill_chunk_size : 1;
            input_shape[2] = seq_active;
            input_shape[3] = seq_active;
        } else {
            input_shape[2] = -1;
            input_shape[3] = -1;
        }
    }
    return input_shape;
}

bool GgmlOvDecoder::is_s_copy_leaf(const ggml_tensor * tensor) const {
    if (tensor == nullptr || tensor->op != GGML_OP_NONE || m_cgraph == nullptr) {
        return false;
    }
    for (int i = 0; i < m_cgraph->n_nodes; i++) {
        const ggml_tensor * node = m_cgraph->nodes[i];
        if (node->op != GGML_OP_GET_ROWS || node->src[0] == nullptr || node->src[1] == nullptr) {
            continue;
        }
        // The index list may reach the s_copy leaf through one or more VIEWs.
        const ggml_tensor * idx = node->src[1];
        while (idx != nullptr && idx->op == GGML_OP_VIEW) {
            idx = idx->src[0];
        }
        if (idx != tensor) {
            continue;
        }
        // The gathered data must be a recurrent state cache (cache_r/cache_s).
        const ggml_tensor * data = node->src[0];
        while (data != nullptr && (data->op == GGML_OP_VIEW || data->op == GGML_OP_RESHAPE)) {
            data = data->src[0];
        }
        if (data != nullptr && is_recurrent_cache(data)) {
            return true;
        }
    }
    return false;
}

bool GgmlOvDecoder::is_host_gather_rows(const ggml_tensor * node) {
    if (!ggml_openvino_npu_host_gather_enabled() || node == nullptr || node->op != GGML_OP_GET_ROWS) {
        return false;
    }
    const ggml_tensor * table = node->src[0];
    const ggml_tensor * ids = node->src[1];
    // The table must hold raw ggml rows in host memory. OpenVINO buffers store weights in the extracted layout, except
    // with the NPU weightless cache, where they keep (or, with SELF_CONTAINED_MMAP, wrap) the raw GGUF bytes.
    constexpr size_t min_table_bytes = 64ull * 1024 * 1024;
    if (table == nullptr || ids == nullptr || table->view_src != nullptr || table->buffer == nullptr) {
        return false;
    }
    const bool raw_cache = ggml_openvino_npu_weightless_cache_enabled();
    const bool raw_rows = ggml_backend_buffer_is_openvino(table->buffer) ? raw_cache :
                                                                           ggml_backend_buffer_is_host(table->buffer);
    return table->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && raw_rows &&
           ggml_get_type_traits(table->type)->to_float != nullptr &&
           ggml_nbytes(table) >= min_table_bytes && ids->type == GGML_TYPE_I32 && ids->op == GGML_OP_NONE &&
           ggml_nelements(ids) == ids->ne[0] && node->ne[1] == ids->ne[0];
}

void GgmlOvDecoder::add_extra_inputs() {
    m_model_extra_inputs.clear();
    m_host_gather_rows.clear();
    if (m_is_static) {
        for (const auto & info : m_node_info_list) {
            if (is_host_gather_rows(info.node)) {
                const std::string name = std::string(host_rows_prefix) + info.node_name;
                m_host_gather_rows[name] = info.node;
                const size_t rows = is_inp_tok_broadcast(info.node->src[1], info.node) ? 1 : get_static_n_tokens();
                m_model_extra_inputs[name] = {ov::element::f32,
                                              ov::Shape{1, 1, rows, (size_t) info.node->ne[0]},
                                              0,
                                              true,
                                              {},
                                              -1};
            }
        }
    }

    // Extra inputs:
    // 1. `attention_size`, used in FLASH_ATTN where the shape of the matmul's are 256 aligned,
    //     see llama_kv_cache_unified::get_n_kv and llama_kv_cache_unified::get_padding.
    // 2. `n_seq_active` and `seq_active_start`, used in FLASH_ATTN_EXT to indicate the active sequences in the batch

    auto create_1d_input = [this](const std::string & name, int64_t value, bool force_parameter = false) {
        m_model_extra_inputs[name] = {ov::element::i64, ov::Shape{1}, value, force_parameter || !m_is_static, {}, -1};
    };

    for (const auto & [name, shape] : m_compute_params.vision_shapes) {
        m_model_extra_inputs[name] = {ov::element::i64, ov::Shape{shape.size()}, 0, true, {}, -1};
    }
    for (int i = 0; i < m_cgraph->n_nodes && !m_compute_params.vision_projections.empty(); ++i) {
        const auto * node = m_cgraph->nodes[i];
        if (node->op != GGML_OP_UPSCALE) { continue; }
        const auto name = get_tensor_ov_name(m_cgraph, node);
        if (m_compute_params.vision_projections.count("vision_y_" + name) == 0) { continue; }
        m_model_extra_inputs["vision_y_" + name] = {ov::element::f32,
            ov::Shape{size_t(node->ne[1]), size_t(node->src[0]->ne[1])}, 0, true, {}, -1,
            ov::PartialShape{-1, node->src[0]->ne[1]}};
        m_model_extra_inputs["vision_x_" + name] = {ov::element::f32,
            ov::Shape{size_t(node->src[0]->ne[0]), size_t(node->ne[0])}, 0, true, {}, -1,
            ov::PartialShape{node->src[0]->ne[0], -1}};
    }

    if (m_compute_params.attention_size != -1) {
        create_1d_input("attention_size", m_compute_params.attention_size);
    }
    if (m_compute_params.attention_size_static != -1) {
        create_1d_input("attention_size_static", m_compute_params.attention_size_static);
    }
    if (m_compute_params.attention_size_swa != -1) {
        create_1d_input("attention_size_swa", m_compute_params.attention_size_swa);
    }
    // only the stateful SWA mask consumes this
    if (is_stateful() && m_compute_params.swa_window != -1) {
        create_1d_input("swa_window", m_compute_params.swa_window);
    }
    create_1d_input("n_seq_active", m_compute_params.n_seq_active);
    create_1d_input("seq_active_start", m_compute_params.seq_active_start);
    create_1d_input("seq_active_end", m_compute_params.seq_active_start + m_compute_params.n_seq_active);
    if (m_compute_params.token_len_per_seq != -1) {
        create_1d_input("token_len_per_seq", m_compute_params.token_len_per_seq);
    }
    // whisper writes the decoder KV of a batch at kv_head, the slot whisper_kv_cache_find_slot() picked. With beam
    // search that is often a free run inside the cache rather than its end, so the start of each such write (CPY
    // op_case 5) is a runtime input. It is named by the node index: the tensor names of the first graph after the
    // cache is (re)allocated differ from the later ones (the views are named before ggml names the cache leaf).
    // The naive decoder calls this before the node list is built; its graphs have no such write.
    for (size_t i = 0; i < m_node_info_list.size(); i++) {
        const ggml_tensor * node = m_node_info_list[i].node;
        if (node->op == GGML_OP_CPY && m_node_info_list[i].node_op_case == 5) {
            const ggml_tensor * dst = node->src[1];
            create_1d_input("kv_write_start_n" + std::to_string(i), static_cast<int64_t>(dst->view_offs / dst->nb[0]),
                            /*force_parameter=*/true);
        }
    }
    // Flat multi-layer self-attention KV caches (e.g. Whisper kv_self) share a single kv_write_indices Parameter
    // [n_tokens] across layers in dynamic mode; whisper_kv_cache_find_slot() can write at an arbitrary kv_head.
    // Static mode uses append + host writeback instead, so it needs no kv_write_indices Parameter.
    if (!m_is_static && !m_flat_kv_write_info.empty() && m_compute_params.flat_kv_write_head >= 0 &&
        m_compute_params.flat_kv_write_len > 0) {
        bool has_self_kv_write = false;
        for (const auto & [node_idx, info] : m_flat_kv_write_info) {
            auto it = m_flat_kv_slices.find(info.port_name);
            if (it != m_flat_kv_slices.end() && it->second.is_input) {
                has_self_kv_write = true;
                break;
            }
        }
        if (has_self_kv_write) {
            const size_t write_len = static_cast<size_t>(m_compute_params.flat_kv_write_len);
            m_model_extra_inputs["kv_write_indices"] = {
                ov::element::i64,
                ov::Shape{write_len},
                static_cast<int64_t>(m_compute_params.flat_kv_write_head),
                /*is_parameter=*/true,
                {},
                -1,
                ov::PartialShape{ov::Dimension::dynamic()}};
        }
    }
    if (m_is_static && m_is_prefill && !m_model_params.is_cacheless_attn && ggml_openvino_npu_hfa_prefill_enabled()) {
        if (m_compute_params.n_seq_active != 1) {
            throw std::runtime_error("GGML_OPENVINO_NPU_HFA_PREFILL currently requires one active sequence");
        }
        if (!m_model_params.swa_layers.empty()) {
            throw std::runtime_error("GGML_OPENVINO_NPU_HFA_PREFILL does not yet support sliding-window layers");
        }
        const auto chunk_size = static_cast<size_t>(m_prefill_chunk_size);
        const auto input_len = static_cast<size_t>(m_compute_params.input_len);
        const auto num_chunks = (input_len + chunk_size - 1) / chunk_size;
        // Head-major KV: the past is the whole cache storage [1, heads, attention_size, head_size].
        const bool head_major = ggml_openvino_npu_kv_head_major_enabled();
        const auto past_capacity = head_major ? static_cast<size_t>(m_compute_params.attention_size) :
                                                std::max(chunk_size, (num_chunks - 1) * chunk_size);
        for (const auto & [kv_name, kv_tensor] : m_inputs) {
            if (kv_name.rfind("cache_k_l", 0) != 0 && kv_name.rfind("cache_v_l", 0) != 0) {
                continue;
            }
            const auto n_heads_kv = static_cast<size_t>(get_n_heads_kv_for_tensor(kv_tensor));
            const auto combined_dim = static_cast<size_t>(kv_tensor->ne[0]);
            GGML_ASSERT(n_heads_kv > 0 && combined_dim % n_heads_kv == 0);
            const auto head_size = combined_dim / n_heads_kv;
            // flash_attn_ext looks the past input up by layer, so drop the graph-ordinal suffix ("#l12").
            const std::string cache_name = kv_name.substr(0, kv_name.find('#'));
            const bool v_transposed = head_major && kv_name.rfind("cache_v_l", 0) == 0;
            m_model_extra_inputs["ggml_hfa_past_" + cache_name] = {
                get_ov_type(kv_tensor),
                v_transposed ? ov::Shape{1, n_heads_kv, head_size, past_capacity} :
                head_major   ? ov::Shape{1, n_heads_kv, past_capacity, head_size} :
                               ov::Shape{1, past_capacity, n_heads_kv, head_size},
                0, true, {}, -1};
        }
        m_model_extra_inputs["ggml_hfa_mask"] = {
            ov::element::f16, ov::Shape{1, 1, chunk_size, past_capacity + chunk_size}, 0, true, {}, -1};
    }

    // n_seq_active and attention_size(_swa) are dimensions of the KQ masks. Read them from the mask shape inside the
    // model: the GPU plugin then gets the Q Reshape and KV Slice shapes from shape inference instead of waiting for
    // the input values on the device
    if (!m_is_static && !m_is_stateful && ggml_openvino_shape_from_mask_enabled()) {
        auto from_mask = [this](const std::string & name, const std::string & mask, int64_t axis) {
            auto it = m_model_extra_inputs.find(name);
            if (it != m_model_extra_inputs.end() && !mask.empty() && m_model_inputs.count(mask) != 0) {
                it->second.shape_source = mask;
                it->second.shape_axis = axis;
            }
        };
        const auto & full = m_compute_params.mask_name;
        const auto & swa = m_compute_params.mask_swa_name;
        from_mask("attention_size", full, 3);
        from_mask("attention_size_swa", swa, 3);
        from_mask("n_seq_active", full.empty() ? swa : full, 0);
    }

    if (m_compute_params.cache_rs_reset_idx != -1) {
        // Whether/which cache slot to reset varies per compute call (e.g. a new sequence starting
        // vs. continued decoding). can_reuse_statically() does not invalidate the cached static
        // model on ComputeParams changes, so these must stay runtime Parameters even when static
        // (translate_recurrent_cache_reset only uses them in value comparisons, never as Slice bounds, so this
        // does not reintroduce dynamic shapes).
        create_1d_input("cache_rs_reset_idx", m_compute_params.cache_rs_reset_idx, /*force_parameter=*/true);
        create_1d_input("cache_rs_reset_len", m_compute_params.cache_rs_reset_len, /*force_parameter=*/true);
    }

    if (m_compute_params.s_copy_active_slot_len != -1) {
        create_1d_input("s_copy_active_slot_len", m_compute_params.s_copy_active_slot_len);
        if (m_model_inputs.count("rs_active_rows") != 0) {
            // The row-map prefix is rebound with its current length on every compute.
            // Shape consumers must not wait for a scalar uploaded to the GPU.
            auto & active = m_model_extra_inputs.at("s_copy_active_slot_len");
            active.shape_source = "rs_active_rows";
            active.shape_axis = 3;
        }
        if (m_is_static) {
            // Number of real tokens in the current prefill chunk. The last chunk is padded with
            // fabricated token ids; attention masks them out, but the recurrent (GDN/conv) path
            // would otherwise fold them into cache_r/cache_s permanently. Varies per chunk, so it
            // must stay a runtime Parameter; it is only compared against a Range or used as Gather
            // indices, so it does not make any shape dynamic.
            create_1d_input("chunk_valid_len", get_static_n_tokens(), /*force_parameter=*/true);
        }
    }

    if (m_compute_params.s_copy_active_slot_len != -1) {
        for (const auto & [node_name, slot] : m_compute_params.rs_read_slots) {
            create_1d_input("rs_slot_begin_" + node_name, slot);
        }
    }
    for (const auto & [node_name, writeback] : m_compute_params.rs_writebacks) {
        create_1d_input("rs_slot_begin_" + node_name, writeback.slot_begin);
        if (!m_is_static && writeback.src_begin >= 0) {
            create_1d_input("rs_src_begin_" + node_name, writeback.src_begin);
        }
        if (writeback.seq_count >= 0) {
            create_1d_input("rs_seq_count_" + node_name, writeback.seq_count);
            create_1d_input("rs_snapshot_stride_" + node_name, writeback.snapshot_stride);
        }
        if (writeback.window_count >= 0) {
            create_1d_input("rs_window_count_" + node_name, writeback.window_count);
        }
    }
    m_compute_params.replay.reset();
    if (!m_naive && !m_is_static && !m_is_stateful) {
        for (int i = 0; i < m_cgraph->n_nodes; ++i) {
            const auto gdn = m_cgraph->nodes[i];
            if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->op_params[1] <= 0) continue;
            const auto B = gdn->src[2]->ne[3];
            const ggml_tensor * rows = gdn->src[5];
            while (rows && (rows->op == GGML_OP_VIEW || rows->op == GGML_OP_RESHAPE)) rows = rows->src[0];
            if (rows && rows->op == GGML_OP_NONE) {
                // the states are read in place from the cache: take the gather that moves them into their cells
                const ggml_tensor * bank = rows;
                rows = nullptr;
                for (int j = 0; j < m_cgraph->n_nodes && !rows; ++j) {
                    const ggml_tensor * src = m_cgraph->nodes[j]->src[0];
                    while (src && (src->op == GGML_OP_VIEW || src->op == GGML_OP_RESHAPE)) {
                        src = src->src[0];
                    }
                    if (m_cgraph->nodes[j]->op == GGML_OP_GET_ROWS && src == bank) {
                        rows = m_cgraph->nodes[j];
                    }
                }
            }
            if (!rows || rows->op != GGML_OP_GET_ROWS) continue;
            rows = rows->src[1];
            while (rows && rows->op == GGML_OP_VIEW) rows = rows->src[0];
            const auto * replay_counts = gdn->src[9];
            if (B <= 0 || !rows || rows->type != GGML_TYPE_I32 || !rows->data || !ggml_is_contiguous(rows) ||
                ggml_nelements(rows) < B || !replay_counts || replay_counts->type != GGML_TYPE_I32 ||
                !replay_counts->data || !ggml_is_contiguous(replay_counts) || ggml_nelements(replay_counts) != B) {
                continue;
            }
            const ggml_tensor * root = gdn->src[5];
            while (root && (root->op == GGML_OP_VIEW || root->op == GGML_OP_RESHAPE || root->op == GGML_OP_GET_ROWS)) root = root->src[0];
            int64_t head = -1, reset_begin = 0, reset_count = 0;
            for (int j = 0; j < m_cgraph->n_nodes; ++j) {
                const auto t = m_cgraph->nodes[j];
                if (t->view_src != root) continue;
                if (t->op == GGML_OP_CPY && t->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0] == gdn)
                    head = t->src[1]->view_offs / root->nb[1];
                if (is_recurrent_cache_reset(t)) {
                    reset_begin = t->src[0]->view_offs / root->nb[1];
                    reset_count = ggml_nelements(t->src[0]) / root->ne[0];
                }
            }
            if (head < 0) continue;
            auto & replay = m_compute_params.replay.emplace();
            const auto * copy = static_cast<const int32_t *>(rows->data);
            const auto n_rows = ggml_nelements(rows);
            for (int64_t j = 0; j < n_rows; ++j) {
                const auto dst = head + j;
                if (j < B || dst != copy[j]) {
                    replay.row_pairs.push_back(dst);
                    replay.row_pairs.push_back(copy[j]);
                }
            }
            for (int64_t j = 0; j < reset_count; ++j) {
                replay.reset_rows.push_back(reset_begin + j);
            }
            const auto * counts = static_cast<const int32_t *>(replay_counts->data);
            replay.counts.assign(counts, counts + B);
            m_model_extra_inputs["rs_replay_counts"] = {
                ov::element::i32, ov::Shape{replay.counts.size()}, 0, true, {}, -1, ov::PartialShape{-1}};
            m_model_extra_inputs["rs_replay_commit_live"] = {
                ov::element::i32, ov::Shape{}, gdn->op_params[2] == 0, true, {}, -1};
            break;
        }
    }
    if (!m_is_static && !m_compute_params.sampling_rows.empty()) {
        m_model_extra_inputs["sampling_rows"] =
            {ov::element::i64, ov::Shape{m_compute_params.sampling_rows.size()}, 0, true, {}, -1};
    } else {
        for (const auto & [node_name, row] : m_compute_params.sampling_rows) {
            create_1d_input("sampling_row_" + node_name, row);
        }
    }
    for (const auto & [node_name, rows] : m_compute_params.gdn_attention_rows) {
        create_1d_input("gdn_attention_rows_" + node_name, rows);
    }
}

bool GgmlOvDecoder::node_is_used_as_src(const int node_idx) {
    ggml_tensor * node = m_cgraph->nodes[node_idx];
    for (int i = node_idx; i < m_cgraph->n_nodes; i++) {
        ggml_tensor * other_node = m_cgraph->nodes[i];
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (other_node->src[j] == node) {
                return true;
            }
        }
    }
    return false;
}

bool GgmlOvDecoder::is_flat_kv_transposed_v_write(const ggml_tensor * node) {
    if (node == nullptr || node->op != GGML_OP_CPY || node->view_src == nullptr || node->src[0] == nullptr ||
        node->src[1] == nullptr) {
        return false;
    }
    const ggml_tensor * base = node->view_src;
    if (base->op != GGML_OP_NONE || base->view_src != nullptr || base->ne[0] <= 0 || base->ne[1] != 1 ||
        base->ne[2] != 1 || base->ne[3] != 1 || base->buffer == nullptr ||
        base->buffer->usage != GGML_BACKEND_BUFFER_USAGE_ANY || !ggml_backend_buffer_is_openvino(base->buffer) ||
        ggml_is_quantized(base->type)) {
        return false;
    }
    const size_t elem_sz = ggml_type_size(base->type);
    if (elem_sz == 0) {
        return false;
    }
    const ggml_tensor * dst = node->src[1];
    if (dst->op != GGML_OP_VIEW || dst->view_src != base || dst->type != base->type || dst->ne[2] != 1 ||
        dst->ne[3] != 1 || dst->nb[0] != elem_sz || dst->nb[1] == 0 || dst->nb[1] % elem_sz != 0 ||
        dst->nb[1] < static_cast<size_t>(dst->ne[0]) * elem_sz) {
        return false;
    }
    const ggml_tensor * src0 = node->src[0];
    return src0->op == GGML_OP_TRANSPOSE && src0->src[0] != nullptr && ggml_is_contiguous(src0->src[0]) &&
           src0->ne[2] == 1 && src0->ne[3] == 1 && src0->ne[0] == dst->ne[0] && src0->ne[1] == dst->ne[1];
}

void GgmlOvDecoder::mark_flat_kv_transposed_writes() const {
    for (const auto * base : m_flat_kv_transposed_write_bases) {
        ggml_openvino_mark_flat_kv_token_major(base, true);
    }
}

void GgmlOvDecoder::detect_flat_kv_patterns() {
    m_flat_kv_scratch_buffers.clear();
    m_flat_kv_bases.clear();
    m_flat_kv_transposed_write_bases.clear();
    m_flat_kv_scratch_writes.clear();
    m_flat_kv_scratch_reads.clear();
    m_flat_kv_view_bindings.clear();
    m_flat_kv_slices.clear();
    m_flat_kv_append_outputs.clear();
    m_flat_kv_write_info.clear();
    m_flat_kv_read_info.clear();

    if (m_naive || m_is_stateful || m_model_is_splitted || m_cgraph == nullptr) {
        m_compute_params.flat_kv_write_head = -1;
        m_compute_params.flat_kv_write_len = -1;
        return;
    }

    struct WriteRec {
        int node_idx = -1;
        size_t view_offs = 0;
        int64_t n_state = 0;
        int64_t n_tokens = 0;
        bool is_transposed = false;
        int64_t stride_ctx = 0;
    };
    struct ReadRec {
        int node_idx = -1;
        int input_idx = -1;
        size_t view_offs = 0;
        bool has_mask = false;
        int64_t head_size = 0;
        int64_t n_kv = 0;
        int64_t n_heads = 0;
        bool is_transposed = false;
        int64_t stride_ctx = 0;
    };

    // Map KQ MUL_MAT nodes feeding SOFT_MAX to whether that SOFT_MAX has a mask (-nfa).
    std::unordered_map<const ggml_tensor *, bool> kq_softmax_has_mask;
    for (int i = 0; i < m_cgraph->n_nodes; ++i) {
        const auto * node = m_cgraph->nodes[i];
        if (node->op == GGML_OP_SOFT_MAX) {
            const ggml_tensor * kq = softmax_scores_source(node->src[0]);
            if (kq != nullptr && kq->op == GGML_OP_MUL_MAT) {
                kq_softmax_has_mask[kq] = (node->src[1] != nullptr);
            }
        }
    }

    // Collect candidate flat 1-D KV buffers referenced via VIEW by CPY, FLASH_ATTN_EXT, or MUL_MAT (-nfa).
    std::set<const ggml_tensor *> candidates;
    for (int i = 0; i < m_cgraph->n_nodes; ++i) {
        const auto * node = m_cgraph->nodes[i];
        auto check_view = [&](const ggml_tensor * v) {
            if (v == nullptr || v->op != GGML_OP_VIEW || v->view_src == nullptr) {
                return;
            }
            const auto * base = v->view_src;
            if (base->op == GGML_OP_NONE && base->view_src == nullptr && base->ne[0] > 0 && base->ne[1] == 1 &&
                base->ne[2] == 1 && base->ne[3] == 1 && base->buffer != nullptr &&
                base->buffer->usage == GGML_BACKEND_BUFFER_USAGE_ANY && !(base->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                !is_recurrent_cache(base) && !ggml_is_quantized(base->type)) {
                candidates.insert(base);
            }
        };
        if (node->op == GGML_OP_CPY) {
            check_view(node->src[1]);
        } else if (node->op == GGML_OP_FLASH_ATTN_EXT) {
            check_view(node->src[1]);
            check_view(node->src[2]);
        } else if (node->op == GGML_OP_MUL_MAT) {
            check_view(node->src[0]);
        }
    }
    if (candidates.empty()) {
        return;
    }

    // Track whether a VIEW over a candidate is used only by CPY(src[1]), FLASH_ATTN_EXT(src[1]/src[2]), or MUL_MAT(src[0]).
    std::unordered_map<const ggml_tensor *, std::vector<WriteRec>> writes_by_base;
    std::unordered_map<const ggml_tensor *, std::vector<ReadRec>> reads_by_base;
    std::unordered_set<const ggml_tensor *> disqualified;

    for (int i = 0; i < m_cgraph->n_nodes; ++i) {
        auto * node = m_cgraph->nodes[i];

        // Disqualify if a candidate base is used directly by any non-VIEW op.
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const auto * src = node->src[j];
            if (src == nullptr) {
                continue;
            }
            if (candidates.count(src) != 0 && !(node->op == GGML_OP_VIEW && j == 0)) {
                disqualified.insert(src);
            }
            if (src->op == GGML_OP_VIEW && src->view_src != nullptr && candidates.count(src->view_src) != 0) {
                const auto * base = src->view_src;
                if (src->flags & GGML_TENSOR_FLAG_OUTPUT) {
                    disqualified.insert(base);
                    continue;
                }
                const bool ok_cpy_dst = (node->op == GGML_OP_CPY && j == 1);
                const bool ok_fa_kv = (node->op == GGML_OP_FLASH_ATTN_EXT && (j == 1 || j == 2));
                const bool ok_mulmat_kv = (node->op == GGML_OP_MUL_MAT && j == 0);
                if (!ok_cpy_dst && !ok_fa_kv && !ok_mulmat_kv) {
                    disqualified.insert(base);
                    continue;
                }
                const size_t base_elem_sz = ggml_type_size(base->type);
                if (ok_cpy_dst) {
                    if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
                        disqualified.insert(base);
                        continue;
                    }
                    const auto * src0 = node->src[0];
                    if (is_flat_kv_transposed_v_write(node)) {
                        writes_by_base[base].push_back(
                            {i, src->view_offs, src->ne[1], src->ne[0], true,
                             static_cast<int64_t>(src->nb[1] / base_elem_sz)});
                    } else if (src0 != nullptr && ggml_is_contiguous(src0) && src0->ne[2] == 1 && src0->ne[3] == 1 &&
                               src->ne[1] == 1 && src->ne[2] == 1 && src->ne[3] == 1 && src->nb[0] == base_elem_sz &&
                               src->type == base->type && src->ne[0] == src0->ne[0] * src0->ne[1]) {
                        writes_by_base[base].push_back({i, src->view_offs, src0->ne[0], src0->ne[1], false, 0});
                    } else {
                        disqualified.insert(base);
                        continue;
                    }
                } else if (ok_mulmat_kv) {
                    if (node->src[1] != nullptr && node->src[1]->op == GGML_OP_SOFT_MAX) {
                        if (src->ne[3] != 1 || src->type != base->type || src->nb[0] != base_elem_sz ||
                            src->nb[1] < static_cast<size_t>(src->ne[0]) * base_elem_sz ||
                            src->nb[1] % base_elem_sz != 0 ||
                            src->nb[2] != src->nb[1] * static_cast<size_t>(src->ne[1])) {
                            disqualified.insert(base);
                            continue;
                        }
                        reads_by_base[base].push_back(
                            {i, 0, src->view_offs, node->src[1]->src[1] != nullptr, src->ne[1], src->ne[0], src->ne[2],
                             true, static_cast<int64_t>(src->nb[1] / base_elem_sz)});
                    } else if (auto sm_it = kq_softmax_has_mask.find(node); sm_it != kq_softmax_has_mask.end()) {
                        if (src->ne[3] != 1 || src->type != base->type || src->nb[0] != base_elem_sz ||
                            src->nb[2] != static_cast<size_t>(src->ne[0]) * base_elem_sz ||
                            src->nb[1] != static_cast<size_t>(src->ne[0] * src->ne[2]) * base_elem_sz) {
                            disqualified.insert(base);
                            continue;
                        }
                        reads_by_base[base].push_back(
                            {i, 0, src->view_offs, sm_it->second, src->ne[0], src->ne[1], src->ne[2], false, 0});
                    } else {
                        disqualified.insert(base);
                        continue;
                    }
                } else {
                    if (src->ne[3] != 1 || src->type != base->type || src->nb[0] != base_elem_sz ||
                        src->nb[2] != static_cast<size_t>(src->ne[0]) * base_elem_sz ||
                        src->nb[1] != static_cast<size_t>(src->ne[0] * src->ne[2]) * base_elem_sz) {
                        disqualified.insert(base);
                        continue;
                    }
                    reads_by_base[base].push_back(
                        {i, j, src->view_offs, node->src[3] != nullptr, src->ne[0], src->ne[1], src->ne[2], false, 0});
                }
            }
        }
        // Also ensure no CPY write output is read by another node.
        if (node->op == GGML_OP_CPY && node->view_src != nullptr && candidates.count(node->view_src) != 0) {
            const size_t hash_idx = ggml_hash_find(&m_cgraph->visited_hash_set, node);
            if (hash_idx != GGML_HASHSET_FULL && m_cgraph->use_counts[hash_idx] > 0) {
                disqualified.insert(node->view_src);
            }
        }
    }

    // Track self-attention write parameters across K/V bases so they share one kv_write_indices input.
    int shared_write_head = -1;
    int shared_write_len = -1;
    bool self_kv_conflict = false;
    std::vector<const ggml_tensor *> self_kv_bases;
    std::vector<const ggml_tensor *> self_kv_trans_bases;
    std::vector<FlatKvViewBinding> self_kv_view_bindings;

    for (const auto * base : candidates) {
        if (disqualified.count(base) != 0) {
            continue;
        }
        auto & writes = writes_by_base[base];
        auto & reads = reads_by_base[base];
        const size_t elem_sz = ggml_type_size(base->type);
        const size_t total_bytes = ggml_nbytes(base);
        const std::string base_name = get_tensor_ov_name(m_cgraph, base);
        const ov::element::Type ov_type = get_ov_type(base);

        // Pattern 0: Per-layer scratch buffer (e.g. Whisper encoder kv_pad).
        if (!writes.empty() && !reads.empty()) {
            bool is_scratch = true;
            const int64_t expected_state = writes[0].n_state;
            const int64_t expected_tokens = writes[0].n_tokens;
            const size_t expected_bytes = static_cast<size_t>(expected_state * expected_tokens) * elem_sz;
            if (expected_bytes > total_bytes) {
                is_scratch = false;
            }
            for (const auto & w : writes) {
                if (w.is_transposed || w.view_offs != 0 || w.n_state != expected_state ||
                    w.n_tokens != expected_tokens) {
                    is_scratch = false;
                    break;
                }
            }
            for (const auto & r : reads) {
                if (r.is_transposed || r.has_mask || r.view_offs != 0 || r.n_heads * r.head_size != expected_state ||
                    r.n_kv != expected_tokens) {
                    is_scratch = false;
                    break;
                }
            }
            if (is_scratch) {
                // Verify temporal order: first access is a write, and every write is followed by reads before next write.
                size_t wi = 0, ri = 0;
                bool have_value = false;
                bool saw_read_since_write = true;
                while (wi < writes.size() || ri < reads.size()) {
                    const bool take_write =
                        (wi < writes.size()) && (ri >= reads.size() || writes[wi].node_idx < reads[ri].node_idx);
                    if (take_write) {
                        if (have_value && !saw_read_since_write) {
                            is_scratch = false;
                            break;
                        }
                        have_value = true;
                        saw_read_since_write = false;
                        ++wi;
                    } else {
                        if (!have_value) {
                            is_scratch = false;
                            break;
                        }
                        saw_read_since_write = true;
                        ++ri;
                    }
                }
            }
            if (is_scratch) {
                m_flat_kv_scratch_buffers.insert(base);
                for (const auto & w : writes) {
                    m_flat_kv_scratch_writes.insert(w.node_idx);
                }
                for (const auto & r : reads) {
                    m_flat_kv_scratch_reads.insert(r.node_idx);
                }
                continue;
            }
        }

        std::sort(writes.begin(), writes.end(),
                  [](const WriteRec & a, const WriteRec & b) { return a.view_offs < b.view_offs; });
        std::sort(reads.begin(), reads.end(),
                  [](const ReadRec & a, const ReadRec & b) { return a.view_offs < b.view_offs; });

        // Pattern A: Decoder self-attention KV cache (writes + masked reads paired 1-to-1 per layer).
        if (!writes.empty() && writes.size() == reads.size()) {
            const int64_t n_heads = reads[0].n_heads;
            const int64_t head_size = reads[0].head_size;
            const int64_t n_kv = reads[0].n_kv;
            const int64_t n_state = n_heads * head_size;
            const int64_t n_tokens = writes[0].n_tokens;
            const size_t row_bytes = static_cast<size_t>(n_state) * elem_sz;
            bool ok = n_state > 0 && n_tokens > 0 && n_kv > 0 && row_bytes > 0;
            if (ok && reads[0].view_offs != 0) {
                ok = false;
            }
            const size_t n_layers = reads.size();
            size_t layer_stride_bytes = 0;
            if (ok) {
                if (n_layers >= 2) {
                    layer_stride_bytes = reads[1].view_offs - reads[0].view_offs;
                } else {
                    layer_stride_bytes = total_bytes;
                }
                if (layer_stride_bytes == 0 || layer_stride_bytes % row_bytes != 0 ||
                    n_layers * layer_stride_bytes > total_bytes) {
                    ok = false;
                }
            }
            const int64_t n_ctx = ok ? static_cast<int64_t>(layer_stride_bytes / row_bytes) : 0;
            const bool is_trans = reads[0].is_transposed;
            if (ok && is_trans && !ggml_backend_buffer_is_openvino(base->buffer)) {
                ok = false;
            }
            int64_t kv_head = -1;
            if (ok && n_kv <= n_ctx) {
                for (size_t il = 0; il < n_layers; ++il) {
                    const auto & r = reads[il];
                    const auto & w = writes[il];
                    if (r.is_transposed != is_trans || w.is_transposed != is_trans || !r.has_mask ||
                        r.n_heads != n_heads || r.head_size != head_size || r.n_kv != n_kv ||
                        r.view_offs != il * layer_stride_bytes || w.n_state != n_state || w.n_tokens != n_tokens ||
                        w.node_idx >= r.node_idx || w.view_offs < r.view_offs) {
                        ok = false;
                        break;
                    }
                    int64_t cur_head = -1;
                    if (is_trans) {
                        if (r.stride_ctx != n_ctx || w.stride_ctx != n_ctx ||
                            (w.view_offs - r.view_offs) % elem_sz != 0) {
                            ok = false;
                            break;
                        }
                        cur_head = static_cast<int64_t>((w.view_offs - r.view_offs) / elem_sz);
                    } else {
                        if ((w.view_offs - r.view_offs) % row_bytes != 0) {
                            ok = false;
                            break;
                        }
                        cur_head = static_cast<int64_t>((w.view_offs - r.view_offs) / row_bytes);
                    }
                    if (il == 0) {
                        kv_head = cur_head;
                    } else if (cur_head != kv_head) {
                        ok = false;
                        break;
                    }
                    if (kv_head + n_tokens > n_ctx) {
                        ok = false;
                        break;
                    }
                }
            } else {
                ok = false;
            }
            if (ok) {
                if (shared_write_head == -1) {
                    shared_write_head = static_cast<int>(kv_head);
                    shared_write_len = static_cast<int>(n_tokens);
                } else if (shared_write_head != static_cast<int>(kv_head) ||
                           shared_write_len != static_cast<int>(n_tokens)) {
                    self_kv_conflict = true;
                }
                if (!self_kv_conflict) {
                    m_flat_kv_bases.insert(base);
                    self_kv_bases.push_back(base);
                    if (is_trans) {
                        self_kv_trans_bases.push_back(base);
                    }
                    const int64_t kv_window = (m_is_static && m_compute_params.attention_size > 0) ?
                                                  std::min<int64_t>(m_compute_params.attention_size, n_ctx) :
                                                  n_ctx;
                    for (size_t il = 0; il < n_layers; ++il) {
                        const auto & r = reads[il];
                        const auto & w = writes[il];
                        const std::string port_name = base_name + "_layer_" + std::to_string(il);
                        const std::string out_port_name = m_is_static ? port_name + "_new" : std::string();
                        m_flat_kv_slices[port_name] = {
                            base,
                            r.view_offs,
                            ov::Shape{1, static_cast<size_t>(kv_window), static_cast<size_t>(n_heads),
                                      static_cast<size_t>(head_size)},
                            m_is_static ? ov::PartialShape{1, kv_window, n_heads, head_size} :
                                          ov::PartialShape{1, ov::Dimension::dynamic(), n_heads, head_size},
                            ov_type,
                            /*is_input=*/true,
                            /*is_output=*/true,
                            /*is_static_append=*/m_is_static,
                            /*pre_transposed=*/false,
                            out_port_name};
                        if (m_is_static) {
                            m_flat_kv_append_outputs[out_port_name] = port_name;
                        }
                        m_flat_kv_write_info[w.node_idx] = {port_name, n_heads, head_size, out_port_name,
                                                            /*pre_transposed=*/false, is_trans, /*is_self=*/true};
                        m_flat_kv_read_info[{r.node_idx, r.input_idx}] = {port_name, n_heads, head_size, out_port_name,
                                                                          /*pre_transposed=*/false, is_trans,
                                                                          /*is_self=*/true};
                        const ggml_tensor * rv = m_cgraph->nodes[r.node_idx]->src[r.input_idx];
                        self_kv_view_bindings.push_back({rv, /*ne0=*/0, /*ne1=*/0, rv->nb[1], rv->view_offs});
                    }
                    continue;
                }
            }
        }

        // Pattern B: Read-only cross-attention KV cache in decoder.
        // When the buffer is host-readable OpenVINO storage (CPU, NPU, or GPU USM host), pre-transpose each layer
        // once per write into attention layout [1, n_heads, n_kv, head_size] via ggml_openvino_kv_heads_tensor().
        if (writes.empty() && !reads.empty()) {
            bool ok = true;
            size_t prev_end = 0;
            for (const auto & r : reads) {
                const size_t slice_bytes = static_cast<size_t>(r.n_kv * r.n_heads * r.head_size) * elem_sz;
                if (r.has_mask || slice_bytes == 0 || r.view_offs < prev_end || r.view_offs + slice_bytes > total_bytes ||
                    (r.is_transposed && (r.stride_ctx != r.n_kv || !ggml_openvino_is_flat_kv_token_major(base)))) {
                    ok = false;
                    break;
                }
                prev_end = r.view_offs + slice_bytes;
            }
            if (ok) {
                m_flat_kv_bases.insert(base);
                const bool use_kv_heads = can_keep_kv_heads(base);
                for (size_t il = 0; il < reads.size(); ++il) {
                    const auto & r = reads[il];
                    const std::string port_name = base_name + "_layer_" + std::to_string(il);
                    const ov::Shape runtime_shape =
                        use_kv_heads ? ov::Shape{1, static_cast<size_t>(r.n_heads), static_cast<size_t>(r.n_kv),
                                                 static_cast<size_t>(r.head_size)} :
                                       ov::Shape{1, static_cast<size_t>(r.n_kv), static_cast<size_t>(r.n_heads),
                                                 static_cast<size_t>(r.head_size)};
                    const ov::PartialShape model_shape =
                        use_kv_heads ? (m_is_static ? ov::PartialShape{1, r.n_heads, r.n_kv, r.head_size} :
                                                      ov::PartialShape{1, r.n_heads, ov::Dimension::dynamic(), r.head_size}) :
                                       (m_is_static ? ov::PartialShape{1, r.n_kv, r.n_heads, r.head_size} :
                                                      ov::PartialShape{1, ov::Dimension::dynamic(), r.n_heads, r.head_size});
                    m_flat_kv_slices[port_name] = {base,
                                                   r.view_offs,
                                                   runtime_shape,
                                                   model_shape,
                                                   ov_type,
                                                   /*is_input=*/true,
                                                   /*is_output=*/false,
                                                   /*is_static_append=*/false,
                                                   /*pre_transposed=*/use_kv_heads,
                                                   ""};
                    m_flat_kv_read_info[{r.node_idx, r.input_idx}] = {port_name, r.n_heads, r.head_size, "",
                                                                      /*pre_transposed=*/use_kv_heads,
                                                                      r.is_transposed, /*is_self=*/false};
                    const ggml_tensor * rv = m_cgraph->nodes[r.node_idx]->src[r.input_idx];
                    m_flat_kv_view_bindings.push_back({rv, rv->ne[0], rv->ne[1], rv->nb[1], rv->view_offs});
                }
                continue;
            }
        }

        // Pattern C: Write-only cross-attention precomputation graph.
        if (reads.empty() && !writes.empty()) {
            bool ok = true;
            size_t prev_end = 0;
            bool any_trans = false;
            for (const auto & w : writes) {
                const size_t slice_bytes = static_cast<size_t>(w.n_tokens * w.n_state) * elem_sz;
                if (slice_bytes == 0 || w.view_offs < prev_end || w.view_offs + slice_bytes > total_bytes ||
                    (w.is_transposed && (w.stride_ctx != w.n_tokens || !ggml_backend_buffer_is_openvino(base->buffer)))) {
                    ok = false;
                    break;
                }
                any_trans = any_trans || w.is_transposed;
                prev_end = w.view_offs + slice_bytes;
            }
            if (ok) {
                m_flat_kv_bases.insert(base);
                if (any_trans) {
                    m_flat_kv_transposed_write_bases.push_back(base);
                    ggml_openvino_mark_flat_kv_token_major(base, true);
                }
                for (size_t il = 0; il < writes.size(); ++il) {
                    const auto & w = writes[il];
                    const std::string port_name = base_name + "_layer_" + std::to_string(il);
                    m_flat_kv_slices[port_name] = {
                        base,
                        w.view_offs,
                        ov::Shape{1, 1, static_cast<size_t>(w.n_tokens), static_cast<size_t>(w.n_state)},
                        m_is_static ? ov::PartialShape{1, 1, w.n_tokens, w.n_state} :
                                      ov::PartialShape{1, 1, ov::Dimension::dynamic(), w.n_state},
                        ov_type,
                        /*is_input=*/false,
                        /*is_output=*/true,
                        /*is_static_append=*/false,
                        /*pre_transposed=*/false,
                        ""};
                    m_flat_kv_write_info[w.node_idx] = {port_name, 0, w.n_state, "",
                                                        /*pre_transposed=*/false, w.is_transposed, /*is_self=*/false};
                    const ggml_tensor * wv = m_cgraph->nodes[w.node_idx]->src[1];
                    m_flat_kv_view_bindings.push_back({wv, wv->ne[0], wv->ne[1], wv->nb[1], wv->view_offs});
                }
                continue;
            }
        }
    }

    if (self_kv_conflict) {
        // Roll back Pattern A slices if K and V write offsets disagreed.
        for (const auto * base : self_kv_bases) {
            m_flat_kv_bases.erase(base);
        }
        m_flat_kv_append_outputs.clear();
        for (auto it = m_flat_kv_slices.begin(); it != m_flat_kv_slices.end();) {
            if (it->second.is_input && it->second.is_output) {
                it = m_flat_kv_slices.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = m_flat_kv_write_info.begin(); it != m_flat_kv_write_info.end();) {
            if (m_flat_kv_slices.count(it->second.port_name) == 0) {
                it = m_flat_kv_write_info.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = m_flat_kv_read_info.begin(); it != m_flat_kv_read_info.end();) {
            if (m_flat_kv_slices.count(it->second.port_name) == 0) {
                it = m_flat_kv_read_info.erase(it);
            } else {
                ++it;
            }
        }
        m_compute_params.flat_kv_write_head = -1;
        m_compute_params.flat_kv_write_len = -1;
    } else if (shared_write_head >= 0 && shared_write_len > 0) {
        m_flat_kv_view_bindings.insert(m_flat_kv_view_bindings.end(), self_kv_view_bindings.begin(),
                                       self_kv_view_bindings.end());
        for (const auto * base : self_kv_trans_bases) {
            m_flat_kv_transposed_write_bases.push_back(base);
            ggml_openvino_mark_flat_kv_token_major(base, true);
        }
        m_compute_params.flat_kv_write_head = shared_write_head;
        m_compute_params.flat_kv_write_len = shared_write_len;
    } else {
        m_compute_params.flat_kv_write_head = -1;
        m_compute_params.flat_kv_write_len = -1;
    }
}

void GgmlOvDecoder::detect_fused_sdpa_patterns() {
    m_fused_sdpa_info.clear();
    m_fused_sdpa_skipped_nodes.clear();

    if (m_naive || m_is_stateful || m_model_is_splitted || m_cgraph == nullptr) {
        return;
    }

    std::unordered_map<const ggml_tensor *, int> tensor_to_idx;
    tensor_to_idx.reserve(static_cast<size_t>(m_cgraph->n_nodes));
    for (int i = 0; i < m_cgraph->n_nodes; ++i) {
        tensor_to_idx[m_cgraph->nodes[i]] = i;
    }

    auto use_count = [this](const ggml_tensor * t) -> int {
        const size_t hash_idx = ggml_hash_find(&m_cgraph->visited_hash_set, t);
        if (hash_idx == GGML_HASHSET_FULL) {
            return -1;
        }
        return m_cgraph->use_counts[hash_idx];
    };

    auto is_perm = [](const ggml_tensor * t, int p0, int p1, int p2, int p3) {
        return t != nullptr && t->op == GGML_OP_PERMUTE && t->op_params[0] == p0 && t->op_params[1] == p1 &&
               t->op_params[2] == p2 && t->op_params[3] == p3;
    };

    // Map each single-consumer tensor to its sole consumer node for output_f16 checking.
    std::unordered_map<const ggml_tensor *, const ggml_tensor *> sole_consumer;
    sole_consumer.reserve(static_cast<size_t>(m_cgraph->n_nodes));
    for (int i = 0; i < m_cgraph->n_nodes; ++i) {
        const ggml_tensor * n = m_cgraph->nodes[i];
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (n->src[j] != nullptr && use_count(n->src[j]) == 1) {
                sole_consumer[n->src[j]] = n;
            }
        }
    }

    for (int node_idx = 0; node_idx < m_cgraph->n_nodes; ++node_idx) {
        const ggml_tensor * node = m_cgraph->nodes[node_idx];
        if (node->op != GGML_OP_MUL_MAT || node->src[0] == nullptr || node->src[1] == nullptr) {
            continue;
        }
        const ggml_tensor * sm = node->src[1];
        if (sm->op != GGML_OP_SOFT_MAX || sm->src[0] == nullptr || sm->src[2] != nullptr ||
            use_count(sm) != 1 || (sm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            continue;
        }
        auto sm_it = tensor_to_idx.find(sm);
        if (sm_it == tensor_to_idx.end()) {
            continue;
        }
        float sm_scale = 1.0f;
        float max_bias = 0.0f;
        std::memcpy(&sm_scale, reinterpret_cast<const float *>(sm->op_params) + 0, sizeof(float));
        std::memcpy(&max_bias, reinterpret_cast<const float *>(sm->op_params) + 1, sizeof(float));
        if (max_bias != 0.0f) {
            continue;
        }

        const ggml_tensor * kq = sm->src[0];
        if (kq->op != GGML_OP_MUL_MAT || kq->src[0] == nullptr || kq->src[1] == nullptr ||
            use_count(kq) != 1 || (kq->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            continue;
        }
        auto kq_it = tensor_to_idx.find(kq);
        if (kq_it == tensor_to_idx.end()) {
            continue;
        }

        const ggml_tensor * Q = kq->src[1];
        const ggml_tensor * K = kq->src[0];
        const ggml_tensor * V = node->src[0];
        if (Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 ||
            Q->ne[2] != K->ne[2] || K->ne[2] != V->ne[2] ||
            Q->ne[0] != K->ne[0] || K->ne[0] != V->ne[1] ||
            K->ne[1] != V->ne[0]) {
            continue;
        }

        ov::frontend::ggml::FusedSdpaInfo info;
        bool matched = false;

        // Mode A: flat-KV K/V reads (Whisper decoder self/cross attention).
        auto rk = m_flat_kv_read_info.find({kq_it->second, 0});
        auto rv = m_flat_kv_read_info.find({node_idx, 0});
        if (rk != m_flat_kv_read_info.end() && rv != m_flat_kv_read_info.end() &&
            rk->second.is_self == rv->second.is_self) {
            info.q_name = get_tensor_ov_name(m_cgraph, Q);
            info.k_flat_kv = rk->second;
            info.v_flat_kv = rv->second;
            info.scale = sm_scale;
            if (sm->src[1] != nullptr) {
                info.mask_name = (sm->src[1]->flags & GGML_TENSOR_FLAG_INPUT) ?
                                     get_tensor_graph_input_ov_name(this, m_cgraph, sm->src[1], sm) :
                                     get_tensor_ov_name(m_cgraph, sm->src[1]);
            }
            matched = true;
        }

        // Mode B: cacheless Whisper encoder attention (no mask, f16 K and transposed f16 V).
        if (!matched && sm->src[1] == nullptr && is_perm(Q, 0, 2, 1, 3) && is_perm(K, 0, 2, 1, 3) &&
            K->type == GGML_TYPE_F16 && V->op == GGML_OP_CPY && V->type == GGML_TYPE_F16 &&
            is_perm(V->src[0], 1, 2, 0, 3)) {
            info.q_name = get_tensor_ov_name(m_cgraph, Q);
            info.k_name = get_tensor_ov_name(m_cgraph, K);
            info.v_name = get_tensor_ov_name(m_cgraph, V);
            info.scale = sm_scale;
            info.v_is_transposed = true;
            matched = true;
        }

        if (!matched) {
            continue;
        }

        if (use_count(node) == 1 && !(node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            if (auto c1 = sole_consumer.find(node); c1 != sole_consumer.end() &&
                is_perm(c1->second, 0, 2, 1, 3) && use_count(c1->second) == 1 &&
                !(c1->second->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                if (auto c2 = sole_consumer.find(c1->second); c2 != sole_consumer.end() &&
                    c2->second->op == GGML_OP_CONT && c2->second->type == GGML_TYPE_F32) {
                    info.output_f16 = true;
                }
            }
        }

        m_fused_sdpa_info[node_idx] = std::move(info);
        m_fused_sdpa_skipped_nodes.insert(kq_it->second);
        m_fused_sdpa_skipped_nodes.insert(sm_it->second);
    }
}

void GgmlOvDecoder::compute_model_inputs() {
    m_model_inputs.clear();
    m_inputs.clear();
    m_kvcache_4d.clear();
    // remember the KV caches that get_graph_input_shape gave the 4-D layout, so that they are bound with that shape
    auto note_kvcache_4d = [this](const ggml_tensor * input, const ggml_tensor * op, const ov::PartialShape & shape) {
        if (!m_is_stateful && is_kvcache(input, op) && shape.rank().is_static() && shape.rank().get_length() == 4 &&
            shape[1].is_dynamic()) {
            m_kvcache_4d.insert(input);
        }
    };
    const std::unordered_set<const ggml_tensor *> graph_nodes(m_cgraph->nodes, m_cgraph->nodes + m_cgraph->n_nodes);
    for (int i = 0; i < m_cgraph->n_nodes; i++) {
        ggml_tensor * node = m_cgraph->nodes[i];
        // the node op is NONE means this node maybe as input of later nodes, we should add it to model inputs for this node.
        if (node->op == GGML_OP_NONE && node_is_used_as_src(i)) {
            std::string node_name = get_tensor_ov_name(m_cgraph, node);
            if (m_model_weights.find(node_name) == m_model_weights.end()) {
                m_inputs[node_name] = node;
                m_model_inputs[node_name] = {get_ov_type(node),
                                             get_graph_input_shape(node, nullptr, m_node_dynamic_dims[node])};
                note_kvcache_4d(node, nullptr, m_model_inputs[node_name].shape);
            }
            continue;
        }
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            auto * src = node->src[i];
            if (src == nullptr) {
                continue;
            }
            std::string src_name = get_tensor_ov_name(m_cgraph, src);
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                src_name = get_tensor_graph_input_ov_name(this, m_cgraph, src, node);
            }
            // ROPE frequency factors (rope_factors_short/long in Phi-3, Phi-4 and MiniCPM) are registered as
            // "rope_freqs.weight" in create_weight_nodes(). Without the same name here they become a
            // Parameter fed from the host weight buffer, which is empty in cache-only mode and after
            // GGML_OPENVINO_RELEASE_WEIGHTS.
            if (is_rope_freqs_weight(src->view_src ? src->view_src : src, node)) {
                src_name = "rope_freqs.weight";
            }
            if (m_model_weights.find(src_name) != m_model_weights.end()) {
                continue;
            }
            // A view over a weight is served by the base tensor's Constant, never by a Parameter.
            if (src->view_src != nullptr &&
                m_model_weights.find(get_tensor_ov_name(m_cgraph, src->view_src)) != m_model_weights.end()) {
                continue;
            }

            if (graph_nodes.count(src) != 0) {
                continue;
            }
            if (m_model_inputs.find(src_name) != m_model_inputs.end()) {
                continue;
            }
            if (is_pruned_mask(src)) {
                continue;
            }
            const auto * resolved = src;
            while (resolved->op == GGML_OP_VIEW && resolved->src[0] != nullptr) {
                resolved = resolved->src[0];
            }
            if (m_flat_kv_scratch_buffers.count(resolved) != 0 || m_flat_kv_bases.count(resolved) != 0) {
                continue;
            }

            m_inputs[src_name] = src;

            ggml_backend_buffer * buffer = src->buffer;
            // GGML_BACKEND_BUFFER_USAGE_ANY are kv caches
            if (buffer->usage == GGML_BACKEND_BUFFER_USAGE_ANY) {
                if (auto it = std::find(m_model_params.kv_names.begin(), m_model_params.kv_names.end(), src_name);
                    it == m_model_params.kv_names.end()) {
                    m_model_params.kv_names.push_back(src_name);
                }
            }
            // Resolve nested VIEW nodes by following src[0] until the first non-VIEW tensor.
            while (src->op == GGML_OP_VIEW && src->src[0] != nullptr) {
                src = src->src[0];
                src_name = get_tensor_ov_name(m_cgraph, src);
            }
            m_inputs[src_name] = src;
            m_model_inputs[src_name] = {get_ov_type(src),
                                        get_graph_input_shape(node, src, m_node_dynamic_dims[src])};
            note_kvcache_4d(src, node, m_model_inputs[src_name].shape);
        }
    }
    for (const auto & [port_name, slice] : m_flat_kv_slices) {
        if (slice.is_input) {
            m_model_inputs[port_name] = {slice.type, slice.model_shape};
        }
    }
    if (!m_naive && !m_is_static && !m_is_stateful && !m_model_is_splitted && ggml_openvino_is_gpu() &&
        m_compute_params.s_copy_active_slot_len > 0) {
        const ggml_tensor * rows = nullptr;
        for (const auto & [name, tensor] : m_inputs) {
            if (tensor->type == GGML_TYPE_I32 && is_s_copy_leaf(tensor)) {
                if (rows && rows != tensor) {
                    return;  // Different recurrent row maps cannot share one active shape.
                }
                rows = tensor;
            }
        }
        if (rows && m_compute_params.s_copy_active_slot_len <= ggml_nelements(rows)) {
            m_inputs["rs_active_rows"] = const_cast<ggml_tensor *>(rows);
            m_model_inputs["rs_active_rows"] = {ov::element::i32, ov::PartialShape{1, 1, 1, -1}};
        }
    }
}

void GgmlOvDecoder::compute_model_outputs() {
    m_model_outputs.clear();
    m_model_output_names.clear();

    // In reverse graph order all local consumers are known when we reach their producer.
    // A split retains the full graph's use counts, including reads by other backends.
    std::unordered_map<const ggml_tensor *, int> local_uses;
    std::unordered_set<const ggml_tensor *> alias_outputs;
    local_uses.reserve(m_cgraph->n_nodes);
    for (int node_n = m_cgraph->n_nodes - 1; node_n >= 0; --node_n) {
        auto * cur_node = m_cgraph->nodes[node_n];
        if (cur_node->op == GGML_OP_NONE) {
            continue;
        }
        for (const auto * src : cur_node->src) {
            if (src != nullptr) {
                ++local_uses[src];
            }
        }
        const int cur_node_use_count = m_cgraph->use_counts[ggml_hash_find(&m_cgraph->visited_hash_set, cur_node)];
        const bool external_read = local_uses[cur_node] != cur_node_use_count;
        const bool terminal = cur_node_use_count == 0 || alias_outputs.count(cur_node) != 0;
        if (ggml_op_is_empty(cur_node->op)) {
            // OV results are dense. Propagate the writeback through layout aliases instead of
            // writing their logical order into shared storage. Stop at this split's inputs.
            if (terminal || external_read || (cur_node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                // `-fa off` reads the quantized K cache with a MUL_MAT on another backend.
                if (cur_node->op == GGML_OP_PERMUTE && is_quantized_kvcache(cur_node->view_src)) {
                    throw std::runtime_error("ggml-openvino: a quantized KV cache needs flash attention (-fa on)");
                }
                alias_outputs.insert(cur_node->src[0]);
            }
            continue;
        }
        const bool runtime_recurrent_write = !m_naive && is_recurrent_cache(cur_node->view_src) &&
                                              ::is_inplace_op(cur_node) &&
                                              (is_recurrent_cache_reset(cur_node) || !m_is_static);
        if (::is_inplace_op(cur_node) && ggml_nbytes(cur_node) == 0 && !runtime_recurrent_write) {
            continue;
        }
        if (m_flat_kv_scratch_writes.count(node_n) != 0) {
            continue;
        }
        if (auto write_it = m_flat_kv_write_info.find(node_n); write_it != m_flat_kv_write_info.end()) {
            const std::string & out_name =
                !write_it->second.write_port_name.empty() ? write_it->second.write_port_name : write_it->second.port_name;
            m_model_output_names.insert(out_name);
            continue;
        }
        if (is_cpy_buffer_writeback(m_node_info_list[node_n])) {
            // CPY aliases a slice of the buffer. One write to the base also supplies explicit outputs and other splits.
            auto * base = cur_node->view_src;
            const auto name = get_tensor_ov_name(m_cgraph, base);
            m_model_outputs[name] = base;
            m_model_output_names.insert(name);
            continue;
        }
        const bool inactive_top_k = is_sampling_top_k(cur_node) && !(cur_node->flags & GGML_TENSOR_FLAG_COMPUTE);
        // llama flags result_norm in every graph but reads it only with embeddings on, when it has no consumer
        // and is kept by the rule below.
        const bool unread_embd = strcmp(cur_node->name, "result_norm") == 0 && cur_node_use_count > 0;
        if (((cur_node->flags & GGML_TENSOR_FLAG_OUTPUT) && !unread_embd) || inactive_top_k) {
            const auto name = get_tensor_ov_name(m_cgraph, cur_node);
            m_model_outputs[name] = cur_node;
            m_model_output_names.insert(name);
        }
        if (is_gdn_snapshot_writeback(cur_node)) {
            auto * cache = cur_node->view_src;
            const auto name = get_tensor_ov_name(m_cgraph, cache);
            m_model_outputs[name] = cache;
            m_model_output_names.insert(name);
        }
        if (is_ssm_state_writeback(cur_node)) {
            auto * cache = cur_node->view_src;
            const auto name = get_tensor_ov_name(m_cgraph, cache);
            m_model_outputs[name] = cache;
            m_model_output_names.insert(name);
        }
        // Op tests on the naive path can inspect any computed intermediate.
        if (!terminal && !external_read && !m_naive) {
            continue;
        }
        if (::is_inplace_op(cur_node) && (terminal || !external_read)) {
            cur_node = cur_node->view_src;
        }
        if (cur_node != nullptr) {
            std::string cur_node_name = get_tensor_ov_name(m_cgraph, cur_node);
            m_model_outputs[cur_node_name] = cur_node;
            m_model_output_names.insert(cur_node_name);
        }
    }
}

void GgmlOvDecoder::build_first_user() {
    m_first_user.clear();
    if (!m_is_static) {
        return;
    }
    for (int i = 0; i < m_cgraph->n_nodes; i++) {
        const auto * node = m_cgraph->nodes[i];
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (node->src[j] != nullptr) {
                m_first_user.emplace(node->src[j], node);
            }
        }
    }
}

const ggml_tensor * GgmlOvDecoder::get_tensor_used_op_cached(const ggml_tensor * tensor) const {
    if (!m_is_static || tensor == nullptr) {
        return get_tensor_used_op(tensor);
    }
    // A tensor that is not in the index, or an entry that no longer has the tensor as a source (the graph changed without
    // update_io), is looked up by a scan of the graph.
    const ggml_tensor * found = nullptr;
    if (const auto it = m_first_user.find(tensor); it != m_first_user.end()) {
        for (int j = 0; j < GGML_MAX_SRC && found == nullptr; j++) {
            found = it->second->src[j] == tensor ? it->second : nullptr;
        }
    }
    if (found == nullptr) {
        return get_tensor_used_op(tensor);
    }
    return found;
}

const ggml_tensor * GgmlOvDecoder::get_tensor_used_op(const ggml_tensor * tensor) const {
    if (tensor == nullptr) {
        return nullptr;
    }
    for (int i = 0; i < m_cgraph->n_nodes; i++) {
        const auto * node = m_cgraph->nodes[i];
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (node->src[j] == tensor) {
                return node;
            }
        }
    }
    return nullptr;
}

bool GgmlOvDecoder::is_kvcache_4d(const ggml_tensor * cache) const {
    if (!ggml_openvino_kv_4d_enabled() || m_is_static || m_is_stateful || m_model_is_splitted ||
        !ggml_openvino_is_gpu()) {
        return false;
    }
    // `-fa off` (transposed V cache): keep the [1, 1, ctx, n_heads_kv * head_size] layout. The 4-D K cache breaks the
    // MUL_MAT attention of the Phi-3 models (Phi-3.5 mini, Phi-4 mini), and the soft-capped manual attention of
    // gemma-2 with `-fa on` ("could not construct a memory descriptor using strides" in the GPU plugin's oneDNN path).
    if (m_model_params.v_trans || m_model_params.softcap_attn) {
        return false;
    }
    if (cache->op != GGML_OP_NONE || cache->view_src != nullptr || !is_kvcache(cache, nullptr)) {
        return false;
    }
    // one sequence, [n_heads_kv * head_size, ctx, 1, 1]; whisper's flat KV buffer has ctx == 1
    if (cache->ne[1] <= 1 || cache->ne[2] != 1 || cache->ne[3] != 1) {
        return false;
    }
    const int n_heads_kv = get_n_heads_kv_for_tensor(cache);
    if (n_heads_kv <= 0 || cache->ne[0] % n_heads_kv != 0) {
        return false;
    }
    // The plugin fuses the in-place write only for f16 and byte caches. An f32 / bf16 cache would be converted to f16
    // and copied whole at every step, so it takes the sliced layout, which converts only the attended rows.
    if (cache->type == GGML_TYPE_F32 || cache->type == GGML_TYPE_BF16) {
        return false;
    }
    // a quantized cache needs whole blocks per head
    if (ggml_is_quantized(cache->type) && (cache->ne[0] / n_heads_kv) % ggml_blck_size(cache->type) != 0) {
        return false;
    }
    // check the nodes that take the cache itself as a source (views of those views, such as the PERMUTE of the read
    // VIEW, are checked through them)
    auto feeds_only_permutes = [this](const ggml_tensor * view) {
        for (int i = 0; i < m_cgraph->n_nodes; i++) {
            const auto * node = m_cgraph->nodes[i];
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                if (node->src[j] == view && node->op != GGML_OP_PERMUTE) {
                    return false;
                }
            }
        }
        return true;
    };
    int n_reads = 0;
    for (int i = 0; i < m_cgraph->n_nodes; i++) {
        const auto * node = m_cgraph->nodes[i];
        bool uses_cache = false;
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            uses_cache = uses_cache || node->src[j] == cache;
        }
        if (!uses_cache) {
            continue;
        }
        // write: whole rows into the cache itself
        if (node->op == GGML_OP_SET_ROWS && node->src[2] == cache && node->src[0]->ne[0] == cache->ne[0]) {
            continue;
        }
        // read: the first rows of the cache, each row split into heads, permuted for attention
        if (node->op == GGML_OP_VIEW && node->src[0] == cache && node->view_offs == 0 &&
            node->ne[0] * node->ne[1] == cache->ne[0] && node->nb[2] == cache->nb[1] && node->ne[3] == 1 &&
            feeds_only_permutes(node)) {
            n_reads++;
            continue;
        }
        return false;
    }
    // A cache read by several layers (gemma-4 KV sharing) is not read in place in the 4-D layout, and the GPU plugin
    // runs the attention of those layers on its reference SDPA (gemma-4 E4B 45x slower with `-fa on`).
    return n_reads <= 1;
}

bool GgmlOvDecoder::is_kvcache_token_rows(const ggml_tensor * cache) const {
    for (int i = 0; i < m_cgraph->n_nodes; i++) {
        const auto * node = m_cgraph->nodes[i];
        if (node->op != GGML_OP_SET_ROWS) {
            continue;
        }
        // SET_ROWS writes whole rows of src[2], which is the cache or a view of it
        const auto * dst = node->src[2];
        if (dst != nullptr && (dst == cache || dst->view_src == cache) && dst->ne[0] != cache->ne[0]) {
            return false;
        }
    }
    return true;
}

std::string GgmlOvDecoder::get_hfa_history_input_name() const {
    for (const auto & [name, tensor] : m_inputs) {
        const auto * op = get_tensor_used_op(tensor);
        if (op != nullptr && is_inp_pos(tensor, op)) {
            return name;
        }
    }
    throw std::runtime_error("HFA prefill position input was not found");
}

std::map<std::string, std::string> GgmlOvDecoder::get_kv_param_res_names() const {
    std::map<std::string, std::string> kv_param_res_names;
    for (const auto & name : m_model_params.kv_names) {
        kv_param_res_names[name] = name;
    }
    return kv_param_res_names;
}

// MUL_MAT_ID's src[0] is the [k, m, n_expert] expert-weight tensor. It is always a constant per-expert
// weight table -- never a computed activation -- regardless of whether the backend happened to mark its
// buffer as GGML_BACKEND_BUFFER_USAGE_WEIGHTS (test-backend-ops, for example, never sets that usage
// flag, unlike real inference). Without this, non-quantized (F16/F32/BF16) expert weights would fall
// through the check below as "not a weight", get decoded as a Parameter/activation instead of a
// Constant, and crash GatherMatmul's "only constant weights are supported" check.
static bool is_mul_mat_id_expert_weight(const ggml_tensor * node, int src_index) {
    return node->op == GGML_OP_MUL_MAT_ID && src_index == 0;
}

std::map<std::string, std::shared_ptr<ov::Node>> GgmlOvDecoder::create_weight_nodes(ggml_cgraph * cgraph, bool naive) {
    std::map<std::string, std::shared_ptr<ov::Node>> model_weights;
    auto * nodes = cgraph->nodes;
    auto n_nodes = cgraph->n_nodes;
    for (int node_i = 0; node_i < n_nodes; node_i++) {
        auto * node = nodes[node_i];
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            auto * src = node->src[i];
            if (src == nullptr) {
                continue;
            }

            // A table whose rows are gathered on the host needs no OV weight for that use.
            if (i == 0 && is_host_gather_rows(node)) {
                continue;
            }
            // A view over a weight is served by the base tensor's Constant.
            ggml_tensor * base = src->view_src ? src->view_src : src;
            std::string src_name = get_tensor_ov_name(cgraph, base);
            if (is_rope_freqs_weight(base, node)) {
                src_name = "rope_freqs.weight";
            }
            ggml_backend_buffer * buffer = base->buffer;
            if (buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                (ggml_is_quantized(base->type) && !is_quantized_kvcache(base)) ||
                is_mul_mat_id_expert_weight(node, i)) {
                if (model_weights.find(src_name) == model_weights.end()) {
                    auto weight_node = create_weight_node(base, naive);
                    weight_node->set_friendly_name(src_name);
                    model_weights[src_name] = weight_node;
                }
            }
        }
    }
    return model_weights;
}

// Process-lifetime cache for weight nodes built from NON-OpenVINO buffers (e.g. the
// token_embd.weight copy that lives in a CPU/mmap buffer and feeds GET_ROWS). Such
// tensors have no OV buffer context to own a cached extra, so without this they are
// re-extracted/re-requantized on every (re)compile - for token_embd that is a ~1-2 GB
// F32 dequant each time. Keyed by tensor->data, which a later model can reuse, so the
// cache is cleared when a backend is freed. OV-buffer weights keep using the
// per-tensor extra cache and never reach here.
static std::mutex g_nonov_weight_cache_mutex;

struct nonov_weight_entry {
    ggml_type type;
    std::array<int64_t, GGML_MAX_DIMS> ne;
    std::shared_ptr<ov::Node> node;

    bool matches(const ggml_tensor * tensor) const {
        return node && type == tensor->type && std::equal(ne.begin(), ne.end(), tensor->ne);
    }
};

static std::unordered_map<const void *, nonov_weight_entry> g_nonov_weight_cache;

void GgmlOvDecoder::clear_nonov_weight_cache() {
    std::lock_guard<std::mutex> lock(g_nonov_weight_cache_mutex);
    g_nonov_weight_cache.clear();
}

std::set<std::string> GgmlOvDecoder::collect_weight_names(ggml_cgraph * cgraph) {
    // Mirrors the name-selection logic of create_weight_nodes() but builds no nodes,
    // so topology checks don't trigger weight extraction/requantization.
    std::set<std::string> names;
    for (int node_i = 0; node_i < cgraph->n_nodes; node_i++) {
        auto * node = cgraph->nodes[node_i];
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            auto * src = node->src[i];
            if (src == nullptr) {
                continue;
            }
            const ggml_tensor * base = src->view_src ? src->view_src : src;
            std::string src_name(base->name);
            if (is_rope_freqs_weight(base, node)) {
                src_name = "rope_freqs.weight";
            }
            ggml_backend_buffer * buffer = base->buffer;
            if (buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                (ggml_is_quantized(base->type) && !is_quantized_kvcache(base))) {
                names.insert(src_name);
            }
        }
    }
    return names;
}

std::shared_ptr<ov::Node> GgmlOvDecoder::create_weight_node(ggml_tensor * tensor, bool naive) {
    const bool is_ov_buffer = ggml_backend_buffer_is_openvino(tensor->buffer);

    // Check if we have a pre-built constant from the OpenVINO backend buffer
    // This is set during ggml_backend_openvino_buffer_set_tensor
    if (tensor->extra) {
        OPENVINO_ASSERT(is_ov_buffer, "Unsupported weight tensor: " + std::string(tensor->name) +
                                          " Possibly this is a cpu backend repacked quantized weights");
        // Cast to our extra base type and check the type
        auto * extra_base = static_cast<ggml_openvino_extra_base *>(tensor->extra);

        if (extra_base->type == ggml_openvino_extra_base::Type::WEIGHT) {
            // F16/F32/BF16 weight with shared-memory constant
            auto * weight_extra = static_cast<ggml_openvino_weight_extra *>(tensor->extra);
            if (weight_extra->weight_node) {
                // GGML_LOG_DEBUG("%s: using pre-built weight node for %s\n", __func__, tensor->name);
                return weight_extra->weight_node;
            }
        } else if (extra_base->type == ggml_openvino_extra_base::Type::QUANTIZED_WEIGHT) {
            // Quantized weight with pre-extracted data
            auto * quant_extra = static_cast<ggml_openvino_quantized_weight_extra *>(tensor->extra);
            if (quant_extra->weight_node) {
                // GGML_LOG_DEBUG("%s: using pre-extracted quantized weight node for %s\n", __func__, tensor->name);
                return quant_extra->weight_node;
            }
        }
    }

    // MUL_MAT_ID expert weights are 3D GGML tensors [k, m, n_expert].
    // Keep the full reversed 4D shape when materializing non-quantized constants,
    // otherwise the expert dimension is collapsed and later Gather/MatMul logic
    // only sees a single expert slice.
    if (!ggml_is_quantized(tensor->type) && (tensor->ne[2] > 1 || tensor->ne[3] > 1)) {
        auto weight_tensor = ov::Tensor(get_ov_type(tensor), get_shape(tensor), tensor->data);
        auto weight_node = std::make_shared<ov::op::v0::Constant>(weight_tensor);
        weight_node->set_friendly_name(tensor->name);
        return weight_node;
    }

    // Non-OV-buffer weights (CPU/mmap, e.g. the GET_ROWS token_embd copy) have no buffer
    // context to cache an extra in, so memoize them here keyed by their (stable) data
    // pointer to avoid re-extracting on every recompile. Opt-in via
    // GGML_OPENVINO_REDUCE_COMPILE_MEM or GGML_OPENVINO_MEMORY_OPTIMIZE. Skip
    // for `naive` (test/naive path) since use_bias changes the produced node.
    // Cached decode-window models are built after the pair; reusing the node keeps e.g. the
    // token_embd vocab on the pair's NPUW bank uid instead of embedding and importing a second copy.
    const bool keep_for_windows = ggml_openvino_npu_weightless_cache_enabled() && ggml_openvino_npu_decode_bucket() > 0;
    const bool cacheable_nonov = (ggml_openvino_reduce_compile_mem_enabled() || keep_for_windows) && !is_ov_buffer &&
                                 !naive && tensor->data != nullptr;
    if (cacheable_nonov) {
        std::lock_guard<std::mutex> lock(g_nonov_weight_cache_mutex);
        auto it = g_nonov_weight_cache.find(tensor->data);
        if (it != g_nonov_weight_cache.end() && it->second.matches(tensor)) {
            return it->second.node;
        }
    }

    // There are three cases where we need to create a new weight node:
    // 1. weights are in openvino_host_buffer. Weight loading to host buffer will not trigger backend_buffer_set_tensor
    // 2. weights are in cpu/cpu_mapped buffer. On token_embd.weight goes to case 1 or 2, depending on whether mmap or direct_io is used
    // 3. test-backend-ops. buffers in test-backend-ops does not set USAGE_WEIGHT so backend_buffer_set_tensor will not create weight node

    // GGML_LOG_DEBUG("%s: creating new weight node for %s\n", __func__, tensor->name);
    static const std::set<ggml_type> weight_types = {
        GGML_TYPE_F32,    GGML_TYPE_F16,     GGML_TYPE_BF16,  GGML_TYPE_Q8_0, GGML_TYPE_Q4_0,
        GGML_TYPE_Q4_1,   GGML_TYPE_Q5_0,    GGML_TYPE_Q5_1,  GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
        GGML_TYPE_Q6_K,   GGML_TYPE_MXFP4,   GGML_TYPE_Q2_0,  GGML_TYPE_Q3_K, GGML_TYPE_IQ4_XS,
        GGML_TYPE_IQ4_NL, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_I64};
    if (weight_types.find(tensor->type) == weight_types.end()) {
        throw std::runtime_error("Unexpected weight tensor type: " + std::string(tensor->name) + " with type " +
                                 ggml_type_name(tensor->type));
    }

    OvWeight ov_weight;
    if (ggml_is_quantized(tensor->type)) {
        auto use_bias = naive;
        if (is_ov_buffer) {
            const bool preserve_raw = ggml_openvino_npu_weightless_cache_enabled();
            if (preserve_raw) {
                // A later context must fingerprint the same raw GGUF bytes before importing its
                // cached blob, so keep the model buffer immutable in this mode.
                ov_weight = process_weight_tensor(tensor, tensor->data, nullptr, use_bias);
            } else {
                // The regular path stores extracted weights in the model buffer. Copy raw data
                // first because input and output ranges would otherwise overlap.
                const char * cache_dir = ggml_openvino_getenv_str("GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR");
                if (cache_dir != nullptr && cache_dir[0] != '\0') {
                    ggml_backend_openvino_weight_fingerprint(tensor);
                }
                size_t raw_size = ggml_nbytes(tensor);
                std::vector<uint8_t> tmp(raw_size);
                memcpy(tmp.data(), tensor->data, raw_size);
                ov_weight = process_weight_tensor(tensor, tmp.data(), tensor->data, use_bias);
                ggml_openvino_note_weight_repacked(tensor, use_bias);
            }
        } else {
            ov_weight = process_weight_tensor(tensor, tensor->data, nullptr, use_bias);
        }
    } else {
        // For non-quantized weights (F16/F32/BF16), data is already in tensor->data.
        // process_weight_tensor will create an ov::Tensor wrapping tensor->data directly.
        ov_weight = process_weight_tensor(tensor, tensor->data, tensor->data);
    }

    ov_weight.weight_node->set_friendly_name(tensor->name);
    if (!is_ov_buffer) {
        if (cacheable_nonov) {
            std::lock_guard<std::mutex> lock(g_nonov_weight_cache_mutex);
            // Another thread may have inserted concurrently; keep the first.
            auto & entry = g_nonov_weight_cache[tensor->data];
            if (!entry.matches(tensor)) {
                entry = {tensor->type, {}, ov_weight.weight_node};
                std::copy(tensor->ne, tensor->ne + GGML_MAX_DIMS, entry.ne.begin());
            }
            return entry.node;
        }
        return ov_weight.weight_node;
    }

    ggml_openvino_extra_base * extra;
    if (ov_weight.is_quantized()) {
        extra = new ggml_openvino_quantized_weight_extra(std::move(ov_weight.weights), std::move(ov_weight.scales),
                                                         std::move(ov_weight.zp), ov_weight.weight_node);
    } else {
        extra = new ggml_openvino_weight_extra(std::move(ov_weight.weights), ov_weight.weight_node);
    }
    ggml_openvino_buffer_register_extra(tensor, extra);

    return ov_weight.weight_node;
}

void GgmlOvDecoder::dump_cgraph(const ggml_cgraph * cgraph, std::string & filename) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Failed to open file" << '\n';
        return;
    }

    file << "=== GRAPH ===\n";

    // clang-format off
    file << "n_nodes = " << cgraph->n_nodes << "\n";
    file << " " << std::setw(3) << "nodes"
                <<  std::setw(15) << "shape"
                << std::setw(20) << "op"
                << std::setw(20) << "name"
                << std::setw(3) << "    "
                << std::setw(62) << "stride"
                << std::setw(20) << "buffer_type"
                << "\n";
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        // Get buffer type name
        const char * buf_name = "none";
        ggml_backend_buffer_t buf = node->view_src ? node->view_src->buffer : node->buffer;
        if (buf) {
            buf_name = ggml_backend_buffer_name(buf);
        }

        file << " - " << std::setw(3) << i << ": [ "
             << std::setw(5) << node->ne[0] << ", "
             << std::setw(5) << node->ne[1] << ", "
             << std::setw(5) << node->ne[2] << ", "
             << std::setw(5) << node->ne[3] << "] "
             << std::left << std::setw(20) << ggml_op_name(node->op) << std::right << " "
             << std::left << std::setw(45) << node->name << std::right
             << std::setw(2) << "[ "
             << std::setw(0) << node->nb[0] << ", "
             << std::setw(5) << node->nb[1] << ", "
             << std::setw(5) << node->nb[2] << ", "
             << std::setw(5) << node->nb[3] << "] "
             << std::right << std::setw(15) << buf_name << std::right
             << " compute=" << ((node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0)
             << " output=" << ((node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0)
             << " view_offs=" << node->view_offs
             << "\n";

        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (auto* src = node->src[i]) {
                // Get buffer type name for source
                const char * src_buf_name = "none";
                ggml_backend_buffer_t src_buf = src->view_src ? src->view_src->buffer : src->buffer;
                if (src_buf) {
                    src_buf_name = ggml_backend_buffer_name(src_buf);
                }

                file << std::setw(10) << " [ "
                << std::setw(5) << src->ne[0] << ", "
                << std::setw(5) << src->ne[1] << ", "
                << std::setw(5) << src->ne[2] << ", "
                << std::setw(5) << src->ne[3] << "] "
                << std::setw(12)
                << i << ": " << std::left << std::setw(12) << ggml_op_name(src->op) << std::right;
                file << std::left << std::setw(30) << src->name << std::right
                << std::setw(16) << "[ "
                << std::setw(0) << src->nb[0] << ", "
                << std::setw(5) << src->nb[1] << ", "
                << std::setw(5) << src->nb[2] << ", "
                << std::setw(5) << src->nb[3] << "] "
                << std::right << std::setw(15) << src_buf_name << std::right
                << "\n";
            }
        }
    }

    file << "n_leafs = " << cgraph->n_leafs << "\n";
    for (int i = 0; i < cgraph->n_leafs; i++) {
        ggml_tensor * node = cgraph->leafs[i];

        // Get buffer type name for leaf
        const char * leaf_buf_name = "none";
        ggml_backend_buffer_t leaf_buf = node->view_src ? node->view_src->buffer : node->buffer;
        if (leaf_buf) {
            leaf_buf_name = ggml_backend_buffer_name(leaf_buf);
        }

        file << " - " << std::setw(3) << i << ": [ "
             << std::setw(5) << node->ne[0] << ", "
             << std::setw(5) << node->ne[1] << "] "
             << std::setw(8) << ggml_op_name(node->op) << " "
             << std::setw(16) << ggml_get_name(node)
             << std::setw(20) << leaf_buf_name << "\n";
    }
    // clang-format on
    file << "========================================\n";

    file.close();
}

void print_tensor_address_map(const ggml_cgraph * cgraph) {
    std::map<void *, std::vector<std::string>> address_map;
    for (int node_n = 0; node_n < cgraph->n_nodes; node_n++) {
        auto * node = cgraph->nodes[node_n];
        if (node->data) {
            auto it = address_map.find(node->data);
            if (it == address_map.end()) {
                address_map[node->data] = std::vector<std::string>();
            }
            address_map[node->data].push_back(node->name);
        }
    }
    for (const auto & pair : address_map) {
        std::cout << "Address: " << pair.first << '\n';
        for (const auto & name : pair.second) {
            std::cout << name << " ; ";
        }
        std::cout << "\n\n";
    }
}

ov::Shape GgmlOvDecoder::get_shape(const ggml_tensor * tensor) {
    std::vector<size_t> shape;
    for (int i = GGML_MAX_DIMS - 1; i >= 0; --i) {
        shape.push_back(static_cast<size_t>(tensor->ne[i]));
    }
    if (is_quantized_kvcache(tensor)) {
        shape.back() = ggml_row_size(tensor->type, tensor->ne[0]);
    }
    return shape;
}

std::vector<size_t> GgmlOvDecoder::get_stride(const ggml_tensor * tensor) {
    std::vector<size_t> stride;
    for (int i = GGML_MAX_DIMS - 1; i >= 0; --i) {
        stride.push_back(static_cast<size_t>(tensor->nb[i]));
    }
    return stride;
}

ov::element::Type GgmlOvDecoder::get_ov_type(const ggml_tensor * tensor) {
    if (is_quantized_kvcache(tensor)) {
        return ov::element::i8;
    }
    switch (tensor->type) {
    case GGML_TYPE_F64:
        return ov::element::f64;
    case GGML_TYPE_F32:
        return ov::element::f32;
    case GGML_TYPE_F16:
        return ov::element::f16;
    case GGML_TYPE_BF16:
        return ov::element::bf16;
    case GGML_TYPE_I8:
        return ov::element::i8;
    case GGML_TYPE_I16:
        return ov::element::i16;
    case GGML_TYPE_I32:
        return ov::element::i32;
    case GGML_TYPE_I64:
        return ov::element::i64;
    default:
        return ov::element::dynamic;
    }
}

ov::PartialShape GgmlOvDecoder::get_input_shape(int node_idx, const std::string & name) const {
    return ov::PartialShape(get_shape(m_node_info_list[node_idx].node_inputs.at(name)));
}

std::vector<size_t> GgmlOvDecoder::get_input_stride(int node_idx, const std::string & name) const {
    return get_stride(m_node_info_list[node_idx].node_inputs.at(name));
}

size_t GgmlOvDecoder::get_view_input_size(int node_idx, const std::string & name) const {
    auto it = m_node_info_list[node_idx].node_inputs_views.find(name);
    if (it != m_node_info_list[node_idx].node_inputs_views.end()) {
        return it->second.size();
    }
    return 0;
}

size_t GgmlOvDecoder::get_view_input_offset(int node_idx, const std::string & name, size_t view_index) const {
    auto it = m_node_info_list[node_idx].node_inputs_views.find(name);
    if (it != m_node_info_list[node_idx].node_inputs_views.end()) {
        if (view_index < it->second.size()) {
            return it->second[view_index].second->view_offs;
        }
    }
    return 0;
}

size_t GgmlOvDecoder::get_view_input_src_offset(int node_idx, const std::string & name, size_t view_index) const {
    auto it = m_node_info_list[node_idx].node_inputs_views.find(name);
    if (it != m_node_info_list[node_idx].node_inputs_views.end()) {
        if (view_index < it->second.size()) {
            auto * view_tensor = it->second[view_index].second;
            if (view_tensor && view_tensor->src[0]) {
                return view_tensor->src[0]->view_offs;
            }
        }
    }
    return 0;
}

std::vector<size_t> GgmlOvDecoder::get_view_input_stride(int node_idx,
                                                         const std::string & name,
                                                         size_t view_index) const {
    auto it = m_node_info_list[node_idx].node_inputs_views.find(name);
    if (it != m_node_info_list[node_idx].node_inputs_views.end()) {
        if (view_index < it->second.size()) {
            return get_stride(it->second[view_index].second);
        }
    }
    return {};
}

std::vector<size_t> GgmlOvDecoder::get_view_input_src_stride(int node_idx,
                                                             const std::string & name,
                                                             size_t view_index) const {
    auto it = m_node_info_list[node_idx].node_inputs_views.find(name);
    if (it != m_node_info_list[node_idx].node_inputs_views.end()) {
        if (view_index < it->second.size()) {
            auto * view_tensor = it->second[view_index].second;
            if (view_tensor && view_tensor->src[0]) {
                return get_stride(view_tensor->src[0]);
            }
        }
    }
    return {};
}

ov::Shape GgmlOvDecoder::get_view_input_ggml_shape(int node_idx, const std::string & name, size_t view_index) const {
    auto it = m_node_info_list[node_idx].node_inputs_views.find(name);
    if (it != m_node_info_list[node_idx].node_inputs_views.end()) {
        if (view_index < it->second.size()) {
            return get_shape(it->second[view_index].second);
        }
    }
    return {};
}

ov::Shape GgmlOvDecoder::get_view_input_src_ggml_shape(int node_idx,
                                                       const std::string & name,
                                                       size_t view_index) const {
    auto it = m_node_info_list[node_idx].node_inputs_views.find(name);
    if (it != m_node_info_list[node_idx].node_inputs_views.end()) {
        if (view_index < it->second.size()) {
            auto * view_tensor = it->second[view_index].second;
            if (view_tensor && view_tensor->src[0]) {
                return get_shape(view_tensor->src[0]);
            }
        }
    }
    return {};
}

ov::PartialShape GgmlOvDecoder::get_view_input_ov_shape(int node_idx,
                                                        const std::string & name,
                                                        size_t view_index) const {
    auto it = m_node_info_list[node_idx].node_inputs_views.find(name);
    if (it != m_node_info_list[node_idx].node_inputs_views.end()) {
        if (view_index < it->second.size()) {
            auto * tensor = it->second[view_index].second;
            ov::PartialShape shape = ov::PartialShape{get_shape(tensor)};

            // Check if this tensor has a dynamic dimension
            auto dynamic_it = m_node_dynamic_dims.find(tensor);
            if (dynamic_it != m_node_dynamic_dims.end() && dynamic_it->second != -1) {
                int dynamic_dim_index = dynamic_it->second;
                // GGML uses reverse indexing, so convert to OpenVINO indexing
                shape[3 - dynamic_dim_index] = m_is_static ? get_static_n_tokens() : -1;
            }

            return shape;
        }
    }
    return {};
}

std::string GgmlOvDecoder::get_view_input_name(int node_idx, const std::string & name, size_t view_index) const {
    auto it = m_node_info_list[node_idx].node_inputs_views.find(name);
    if (it != m_node_info_list[node_idx].node_inputs_views.end()) {
        if (view_index < it->second.size()) {
            return it->second[view_index].first;
        }
    }
    return "";
}

std::string GgmlOvDecoder::get_view_input_src_name(int node_idx, const std::string & name, size_t view_index) const {
    auto it = m_node_info_list[node_idx].node_inputs_views.find(name);
    if (it != m_node_info_list[node_idx].node_inputs_views.end()) {
        if (view_index < it->second.size()) {
            auto * view_tensor = it->second[view_index].second;
            if (view_tensor && view_tensor->src[0]) {
                return get_tensor_ov_name(m_cgraph, view_tensor->src[0]);
            }
        }
    }
    return "";
}

ov::element::Type GgmlOvDecoder::get_input_type(int node_idx, const std::string & name) const {
    return get_ov_type(m_node_info_list[node_idx].node_inputs.at(name));
}

size_t GgmlOvDecoder::get_input_size() const {
    return m_model_inputs.size();
}

size_t GgmlOvDecoder::get_input_size(int node_idx) const {
    return m_node_info_list[node_idx].node_inputs_names.size();
}

std::vector<std::string> GgmlOvDecoder::get_input_names(int node_idx) const {
    return m_node_info_list[node_idx].node_inputs_names;
}

ov::PartialShape GgmlOvDecoder::get_output_shape(int node_idx) const {
    auto * ggml_tensor = m_node_info_list[node_idx].node;
    return ov::PartialShape(get_shape(ggml_tensor));
}

ov::element::Type GgmlOvDecoder::get_output_type(const int node_idx) const {
    return get_ov_type(m_node_info_list[node_idx].node);
}

int GgmlOvDecoder::get_input_ggml_type(int node_idx, const std::string & name) const {
    return m_node_info_list[node_idx].node_inputs.at(name)->type;
}

int GgmlOvDecoder::get_output_ggml_type(int node_idx) const {
    return m_node_info_list[node_idx].node->type;
}

std::vector<size_t> GgmlOvDecoder::get_output_stride(int node_idx) const {
    auto * ggml_tensor = m_node_info_list[node_idx].node;
    return get_stride(ggml_tensor);
}

bool GgmlOvDecoder::is_direct_gdn_view(const ggml_tensor * node) const {
    if (node == nullptr || node->op != GGML_OP_VIEW || node->src[0] == nullptr ||
        node->src[0]->op != GGML_OP_GATED_DELTA_NET) {
        return false;
    }
    for (int i = 0; i < m_cgraph->n_nodes; ++i) {
        if (m_cgraph->nodes[i] == node->src[0]) {
            return get_output_names(i).size() > 1;
        }
    }
    return false;
}

std::vector<std::string> GgmlOvDecoder::get_output_names(int node_idx) const {
    const auto & info = m_node_info_list[node_idx];
    auto * node = info.node;
    if (auto write_it = m_flat_kv_write_info.find(node_idx); write_it != m_flat_kv_write_info.end()) {
        const std::string & out_name =
            !write_it->second.write_port_name.empty() ? write_it->second.write_port_name : write_it->second.port_name;
        return {out_name};
    }
    if (is_cpy_buffer_writeback(info)) {
        // Only readers inside this graph need a separate value for the written block.
        const auto base_name = get_tensor_ov_name(m_cgraph, node->view_src);
        if (get_tensor_used_op(node) == nullptr) {
            return {base_name};
        }
        return {info.node_name, base_name};
    }
    if (is_ssm_state_writeback(node)) {
        // the written state block plus the full updated cache (see translate_cpy op_case 13)
        return {info.node_name, get_tensor_ov_name(m_cgraph, node->view_src)};
    }
    // Naive (op test) graphs have no runtime slot inputs for the native state writeback, so they keep the packed
    // [attention | state] output, which the consumers slice through the generic view path.
    if (!m_naive && node->op == GGML_OP_GATED_DELTA_NET &&
        (!m_model_params.has_rs_rollback || node->op_params[0] > 1)) {
        std::string attn_name;
        std::string state_name;
        for (int i = node_idx + 1; i < m_cgraph->n_nodes; i++) {
            auto * consumer = m_cgraph->nodes[i];
            if (consumer->op != GGML_OP_VIEW || consumer->src[0] != node) {
                continue;
            }
            // GGML packs [attention | state]. The attention VIEW starts at offset 0 and the
            // state VIEW starts after the token-dependent attention segment.
            auto & name = consumer->view_offs == 0 ? attn_name : state_name;
            if (!name.empty()) {
                return {m_node_info_list[node_idx].node_name};
            }
            name = get_tensor_ov_name(m_cgraph, consumer);
        }
        if (!attn_name.empty() && !state_name.empty()) {
            if (m_model_params.has_rs_rollback) {
                return {m_node_info_list[node_idx].node_name, attn_name, state_name};
            }
            return {attn_name, state_name};
        }
    }
    return {m_node_info_list[node_idx].node_name};
}

std::string GgmlOvDecoder::get_inplace_op_src(int node_idx) const {
    auto * node = m_node_info_list[node_idx].node;
    if (m_flat_kv_write_info.count(node_idx) != 0) {
        return "";
    }
    if (is_ssm_state_writeback(node)) {
        // translate_cpy publishes the updated cache as a second named output
        return "";
    }
    // Reset lengths (also in static mode) and dynamic remainder views can become nonempty
    // after compilation. Keep their alias updates in the translated cache chain.
    const bool runtime_recurrent_write = !m_naive && is_recurrent_cache(node->view_src) &&
                                          (is_recurrent_cache_reset(node) || !m_is_static);
    if (!::is_inplace_op(node) || node->view_src == nullptr || (ggml_nbytes(node) == 0 && !runtime_recurrent_write)) {
        return "";
    }
    const int op_case = m_node_info_list[node_idx].node_op_case;
    if (node->op == GGML_OP_CPY && (op_case == 1 || op_case == 2 || op_case == 3) &&
        m_compute_params.s_copy_active_slot_len == -1) {
        return "";
    }
    return get_tensor_ov_name(m_cgraph, node->view_src);
}

bool GgmlOvDecoder::is_view_like_alias_of(int node_idx, const std::string & view_src_name) const {
    auto * node = m_node_info_list[node_idx].node;
    if (node->view_src == nullptr || get_tensor_ov_name(m_cgraph, node->view_src) != view_src_name) {
        return false;
    }
    return node->op == GGML_OP_RESHAPE || node->op == GGML_OP_VIEW;
}

const std::string & GgmlOvDecoder::get_op_name() const {
    static const std::string unknown_name = "UNKNOWN_OP_NAME";
    return unknown_name;
}

int32_t GgmlOvDecoder::get_op_dynamic_dim(int node_idx) const {
    auto it = m_node_dynamic_dims.find(m_node_info_list[node_idx].node);
    if (it == m_node_dynamic_dims.end()) {
        return -1;
    }
    return it->second;
}

int32_t GgmlOvDecoder::get_view_input_dynamic_dim(int node_idx, const std::string & name, size_t view_index) const {
    auto it = m_node_info_list[node_idx].node_inputs_views.find(name);
    if (it == m_node_info_list[node_idx].node_inputs_views.end() || view_index >= it->second.size()) {
        return -1;
    }
    auto dim = m_node_dynamic_dims.find(it->second[view_index].second);
    return dim == m_node_dynamic_dims.end() ? -1 : dim->second;
}

const std::string & GgmlOvDecoder::get_op_name(int node_idx) const {
    return m_node_info_list[node_idx].node_name;
}

int32_t * GgmlOvDecoder::get_input_op_params(int node_idx, const std::string & name) const {
    return m_node_info_list[node_idx].node_inputs.at(name)->op_params;
}

int32_t * GgmlOvDecoder::get_output_op_params(int node_idx) const {
    return m_node_info_list[node_idx].node->op_params;
}

size_t GgmlOvDecoder::get_output_op_offset(int node_idx) const {
    return m_node_info_list[node_idx].node->view_offs;
}

void GgmlOvDecoder::visit_subgraph(std::function<void(std::shared_ptr<GgmlDecoder>, int node_idx)> node_visitor) const {
    // One copy for the whole walk: translators only read the decoder, and a copy per node costs a full
    // copy of the node list for every node.
    auto decoder = std::make_shared<GgmlOvDecoder>(*this);
    for (int node_idx = 0; node_idx < m_cgraph->n_nodes; node_idx++) {
        if (m_cgraph->nodes[node_idx]->op == GGML_OP_NONE) {
            continue;
        }
        node_visitor(decoder, node_idx);
    }
}

std::string GgmlOvDecoder::compute_op_type(const ggml_tensor * node) {
    switch (node->op) {
    case GGML_OP_UNARY:
        return std::string("GGML_UNARY_OP_") + ggml_unary_op_name(ggml_get_unary_op(node));
    case GGML_OP_GLU:
        return std::string("GGML_GLU_OP_") + ggml_glu_op_name(ggml_get_glu_op(node));
    default:
        return std::string("GGML_OP_") + ggml_op_name(node->op);
    }
}

const std::string & GgmlOvDecoder::get_op_type(int node_idx) const {
    return m_node_info_list[node_idx].node_op_type;
}

const std::string & GgmlOvDecoder::get_op_type() const {
    static const std::string unknown_op = "UNKNOWN_GGML_OP";
    return unknown_op;
}

bool GgmlOvDecoder::is_split_activation_input(const ggml_tensor * tensor, const ggml_tensor * op) const {
    return tensor->type == GGML_TYPE_F32 && !(tensor->flags & GGML_TENSOR_FLAG_INPUT) &&
           ggml_are_same_shape(tensor, op) &&
           !(tensor->buffer != nullptr && tensor->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) &&
           std::find(m_cgraph->nodes, m_cgraph->nodes + m_cgraph->n_nodes, tensor) ==
               m_cgraph->nodes + m_cgraph->n_nodes;
}

bool GgmlOvDecoder::has_fixed_split_input(int64_t n_tokens) const {
    return n_tokens > 0 && std::any_of(m_model_inputs.begin(), m_model_inputs.end(), [&](const auto & input) {
               const ggml_tensor * tensor = m_inputs.at(input.first);
               return (tensor->op != GGML_OP_NONE || strchr(tensor->name, '#') != nullptr) &&
                      input.second.shape.is_static() &&
                      std::find(tensor->ne + 1, tensor->ne + GGML_MAX_DIMS, n_tokens) != tensor->ne + GGML_MAX_DIMS;
           });
}

void GgmlOvDecoder::compute_node_dynamic_dims() {
    // number of elements of `dim` and all dims after it
    auto n_from_dim = [](const ggml_tensor * tensor, int dim) {
        return std::accumulate(tensor->ne + dim, tensor->ne + GGML_MAX_DIMS, int64_t(1), std::multiplies<int64_t>());
    };
    auto visit_node = [&](auto && self, ggml_tensor * node) -> void {
        if (!node) {
            return;
        }

        if (node->op == GGML_OP_CPY) {
            m_node_dynamic_dims[node] = -1;
        }

        if (m_node_dynamic_dims.count(node)) {
            return;
        }
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            ggml_tensor * src = node->src[i];
            if (src == nullptr) {
                continue;
            }
            if (is_inp_tok(src, node) || is_inp_pos(src, node) || is_get_rows_input_idx(src, node)) {
                m_node_dynamic_dims[src] = m_is_static && is_inp_tok_broadcast(src, node) ? -1 : 0;
                continue;
            }
            if (is_inp_scale_rows(src, node) || is_inp_embd_leaf(src, node)) {
                m_node_dynamic_dims[src] = 1;
                continue;
            }
            if (is_inp_attn_scale(src, node)) {
                m_node_dynamic_dims[src] = 2;
                continue;
            }
            if (!m_is_static && is_activation_input(src, node)) {
                m_node_dynamic_dims[src] = 1;
                continue;
            }
            // a view of a model weight (BERT's token type row) has no token dim
            if (node->op == GGML_OP_VIEW && src->op == GGML_OP_NONE && !is_stateful() && !m_model_is_splitted &&
                !(src->buffer != nullptr && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS)) {
                m_node_dynamic_dims[src] = 1;
                continue;
            }
            // [n_tokens, n_seqs]: the number of sequences varies
            if (is_inp_mean(src, node)) {
                m_node_dynamic_dims[src] = 1;
                continue;
            }
            self(self, src);
        }
        if (!m_is_static && (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL)) {
            // An activation computed by another backend (the experts of --n-cpu-moe) has no token dim recorded, take it from the other operand.
            for (int i = 0; i < 2; i++) {
                const int token_dim = m_node_dynamic_dims[node->src[1 - i]];
                if (token_dim != -1 && m_node_dynamic_dims[node->src[i]] == -1 &&
                    is_split_activation_input(node->src[i], node) &&
                    node->src[i]->ne[token_dim] == node->src[1 - i]->ne[token_dim]) {
                    m_node_dynamic_dims[node->src[i]] = token_dim;
                }
            }
        }
        switch (node->op) {
        case GGML_OP_NONE:
            m_node_dynamic_dims[node] = -1;
            break;
        case GGML_OP_GET_ROWS:
            m_node_dynamic_dims[node] = -1;
            if (m_node_dynamic_dims[node->src[1]] != -1) {
                auto dynamic_dim_idx = m_node_dynamic_dims[node->src[1]];
                if (dynamic_dim_idx == 0) {
                    m_node_dynamic_dims[node] = 1;
                } else if (dynamic_dim_idx == 2 && node->ne[3] == node->src[1]->ne[2]) {
                    // indices [k, ne11, ne12] -> result [ne00, k, ne11, ne12]
                    m_node_dynamic_dims[node] = 3;
                } else {
                    auto dynamic_dim_stride = node->src[1]->nb[dynamic_dim_idx] / ggml_type_size(node->src[1]->type) *
                                              ggml_type_size(node->src[0]->type);
                    for (int i = 0; i < GGML_MAX_DIMS; i++) {
                        if (dynamic_dim_stride == node->src[0]->nb[i]) {
                            m_node_dynamic_dims[node] = i;
                            break;
                        }
                    }
                }
            }
            break;
        case GGML_OP_MUL:
        case GGML_OP_MUL_MAT:
            m_node_dynamic_dims[node] = -1;
            if (m_node_dynamic_dims[node->src[0]] != -1) {
                m_node_dynamic_dims[node] = m_node_dynamic_dims[node->src[0]];
            }
            if (m_node_dynamic_dims[node->src[1]] != -1) {
                m_node_dynamic_dims[node] = m_node_dynamic_dims[node->src[1]];
            }
            break;
        case GGML_OP_PERMUTE:
            m_node_dynamic_dims[node] = -1;
            if (m_node_dynamic_dims[node->src[0]] != -1) {
                auto dynamic_dim_idx = m_node_dynamic_dims[node->src[0]];
                // src dim i moves to dim op_params[i]
                if (dynamic_dim_idx >= 0 && dynamic_dim_idx < GGML_MAX_DIMS) {
                    m_node_dynamic_dims[node] = node->op_params[dynamic_dim_idx];
                }
                // OPENVINO_ASSERT(dynamic_dim_value == node->ne[m_node_dynamic_dims[node]],
                //                 "Dynamic dim value mismatch for node: " + std::string(node->name) +
                //                     " and its src[0]: " + std::string(node->src[0]->name));
            }
            break;
        case GGML_OP_VIEW: {
            if (is_sampling_view(node)) {
                m_node_dynamic_dims[node] = -1;
                break;
            }

            if (node->src[0]->op == GGML_OP_GATED_DELTA_NET && node->view_offs == 0) {
                m_node_dynamic_dims[node] = 2;
                break;
            }
            if (node->src[0]->op == GGML_OP_SSM_SCAN) {
                // y part [head_dim, n_head, n_tokens, n_seqs] at offset 0; the state part is token-independent
                m_node_dynamic_dims[node] = node->view_offs == 0 ? 2 : -1;
                break;
            }

            // A VIEW that does not change the shape is a pass-through for dynamic-dim purposes.
            if (ggml_are_same_shape(node->src[0], node)) {
                m_node_dynamic_dims[node] = m_node_dynamic_dims[node->src[0]];
                break;
            }
            // Use stride-based matching: the stride of a VIEW dimension directly
            // encodes which source dimension it indexes into, so it uniquely
            // identifies the dynamic dim even when two dims share the same size.
            m_node_dynamic_dims[node] = -1;
            if (!m_model_params.has_rs_rollback && node->src[0]->op == GGML_OP_GATED_DELTA_NET) {
                // The GDN translator publishes attention [S_v, H_v, n_tokens, n_seqs] and state directly under these
                // VIEW names (get_output_names), not the packed [attention | state] the strides describe.
                m_node_dynamic_dims[node] = node->view_offs == 0 ? 2 : -1;
                break;
            }
            if (m_node_dynamic_dims[node->src[0]] != -1) {
                auto dynamic_dim_idx = m_node_dynamic_dims[node->src[0]];
                auto dynamic_dim_value = node->src[0]->ne[dynamic_dim_idx];
                auto dynamic_dim_stride =
                    node->src[0]->nb[dynamic_dim_idx] / ggml_type_size(node->src[0]->type) * ggml_type_size(node->type);
                if (node->src[0]->op == GGML_OP_NONE) {
                    // A view of a KV cache covers fewer cells than the cache holds, so only the stride identifies the
                    // dim: [n_embd, kv_size] viewed as [head_dim, n_head_kv, n_kv] moves the cells from dim 1 to 2.
                    m_node_dynamic_dims[node] = dynamic_dim_idx;
                    for (int i = 0; i < GGML_MAX_DIMS; i++) {
                        if (node->nb[i] == dynamic_dim_stride && node->ne[i] != 1) {
                            m_node_dynamic_dims[node] = i;
                            break;
                        }
                    }
                    break;
                }
                // With a split KV cache, build_attn_mha() views Q [head_dim, n_head, n_tokens] as [head_dim, n_head, n_tokens / n_stream, n_stream].
                if (n_from_dim(node, dynamic_dim_idx) == dynamic_dim_value &&
                    node->nb[dynamic_dim_idx] == dynamic_dim_stride &&
                    std::equal(node->ne, node->ne + dynamic_dim_idx, node->src[0]->ne)) {
                    m_node_dynamic_dims[node] = dynamic_dim_idx;
                    break;
                }
                // A size-1 dim may carry any stride (MLA's k_pe = ggml_view_3d(.., ne1 = 1, ..) gives it the row
                // stride), so among the dims with the source's stride take the outermost one of the same size.
                // With a dynamic size of 1 every trailing size-1 dim matches (Qwen3.5's Qcur view: ne2 = n_tokens = 1,
                // nb3 == nb2), so keep the innermost match there.
                for (int i = 0; i < GGML_MAX_DIMS; i++) {
                    const bool first_match = m_node_dynamic_dims[node] == -1;
                    const bool same_size = dynamic_dim_value != 1 && node->ne[i] == dynamic_dim_value;
                    if (node->nb[i] == dynamic_dim_stride && (first_match || same_size)) {
                        m_node_dynamic_dims[node] = i;
                    }
                }
                if (m_node_dynamic_dims[node] != -1 && dynamic_dim_value != node->ne[m_node_dynamic_dims[node]]) {
                    m_node_dynamic_dims[node] = -1;
                    // an empty view, e.g. the extra states of a single-slot recurrent cache, always mismatches
                    if (ggml_nelements(node) > 0) {
                        GGML_LOG_WARN("ggml-openvino: dynamic dim value mismatch for VIEW node '%s', src[0]: '%s'\n",
                                      node->name, node->src[0]->name);
                    }
                }
            }
            break;
        }
        case GGML_OP_TRANSPOSE: {
            // dims 0 and 1 swap, also when they have the same size (MLA: 512 head dim and 512 KV cells)
            const int src_dim = m_node_dynamic_dims[node->src[0]];
            m_node_dynamic_dims[node] = src_dim == 0 || src_dim == 1 ? 1 - src_dim : src_dim;
            break;
        }
        case GGML_OP_RESHAPE: {
            if (ggml_are_same_shape(node->src[0], node)) {
                m_node_dynamic_dims[node] = m_node_dynamic_dims[node->src[0]];
                break;
            }
            // RESHAPE requires src[0] to be contiguous, so both src and result
            // have standard compact strides: nb[i] = type_size * prod(ne[0..i-1]).
            // Match src->nb[dynamic_dim] against result->nb[i] to find the output
            // dimension whose flat-memory boundary aligns with the source dynamic
            // boundary. This handles merged-lower-dim cases that ne-value matching
            // misses. A size-1 dim has the same stride as the dim after it
            // ([head_dim, T] -> [head_dim, 1, T] with one KV head), so prefer the
            // matching dim that also has the source dim's size.
            m_node_dynamic_dims[node] = -1;
            if (m_node_dynamic_dims[node->src[0]] != -1) {
                auto dynamic_dim_idx = m_node_dynamic_dims[node->src[0]];
                auto dynamic_dim_value = node->src[0]->ne[dynamic_dim_idx];
                auto dynamic_dim_stride = node->src[0]->nb[dynamic_dim_idx];
                bool same_size = false;
                int stride_match = -1;
                for (int i = 0; i < GGML_MAX_DIMS; i++) {
                    if (node->nb[i] != dynamic_dim_stride) {
                        continue;
                    }
                    // all matching dims before the last one have size 1
                    stride_match = i;
                    if (node->ne[i] == dynamic_dim_value) {
                        m_node_dynamic_dims[node] = i;
                        same_size = true;
                        break;
                    }
                }
                if (!same_size) {
                    // A reshape can also split or merge the dynamic axis (e.g. the blockwise Hadamard rotation: [T, K] <-> [T * K / block, block], or DTW aheads_KQs: [1500, T, 8, 1] <-> [1500*T, 8, 1, 1]), so check the element span first.
                    int64_t src_below = 1;
                    for (int i = 0; i < dynamic_dim_idx; i++) {
                        src_below *= node->src[0]->ne[i];
                    }
                    int64_t src_above = 1;
                    for (int i = dynamic_dim_idx + 1; i < GGML_MAX_DIMS; i++) {
                        src_above *= node->src[0]->ne[i];
                    }
                    const int64_t src_upto = src_below * node->src[0]->ne[dynamic_dim_idx];

                    int64_t dst_below = 1;
                    for (int i = 0; i < GGML_MAX_DIMS; i++) {
                        int64_t dst_above = 1;
                        for (int j = i + 1; j < GGML_MAX_DIMS; j++) {
                            dst_above *= node->ne[j];
                        }
                        if (dst_above == src_above && dst_below * node->ne[i] == src_upto) {
                            m_node_dynamic_dims[node] = i;
                            break;
                        }
                        dst_below *= node->ne[i];
                    }
                }
                if (m_node_dynamic_dims[node] == -1) {
                    // Fallback when the dynamic dim is merged with static dims and spans no clean output axis: if it is the outermost non-1 dim of the source, keep it on the outermost non-1 dim of the result.
                    auto outermost = [](const ggml_tensor * t) {
                        int d = 0;
                        for (int i = 0; i < GGML_MAX_DIMS; i++) {
                            if (t->ne[i] > 1) {
                                d = i;
                            }
                        }
                        return d;
                    };
                    if (outermost(node->src[0]) == dynamic_dim_idx) {
                        m_node_dynamic_dims[node] = outermost(node);
                    } else if (stride_match != -1) {
                        m_node_dynamic_dims[node] = stride_match;
                    }
                }
                if (m_node_dynamic_dims[node] == -1) {
                    GGML_LOG_WARN("ggml-openvino: cannot determine dynamic dim for RESHAPE node '%s'\n", node->name);
                }
            }
            break;
        }
        case GGML_OP_FLASH_ATTN_EXT: {
            // Output shape is hard-coded in ggml_flash_attn_ext as:
            //   ne = { v->ne[0], q->ne[2], q->ne[1], q->ne[3] }
            // i.e. output dim 0 <- v dim 0 (head_size, static)
            //      output dim 1 <- q dim 2 (n_heads,   static)
            //      output dim 2 <- q dim 1 (n_tokens,  potentially dynamic)
            //      output dim 3 <- q dim 3 (batch,     static)
            // Using the fixed q-dim -> output-dim mapping table.
            // q is src[0]; the mapping from q's dynamic dim to the output dim is:
            //   q dim 1 -> output dim 2
            //   q dim 2 -> output dim 1
            //   q dim 3 -> output dim 3
            //   q dim 0 -> output dim 0  (head_size axis, unlikely to be dynamic)
            constexpr int q_to_out[GGML_MAX_DIMS] = {0, 2, 1, 3};
            m_node_dynamic_dims[node] = -1;
            if (m_node_dynamic_dims[node->src[0]] != -1) {
                auto q_dynamic_dim = m_node_dynamic_dims[node->src[0]];
                m_node_dynamic_dims[node] = q_to_out[q_dynamic_dim];
            }
            break;
        }
        case GGML_OP_CONT:
            m_node_dynamic_dims[node] = -1;
            if (m_node_dynamic_dims[node->src[0]] != -1) {
                auto dynamic_dim_idx = m_node_dynamic_dims[node->src[0]];
                if (ggml_are_same_shape(node, node->src[0])) {
                    m_node_dynamic_dims[node] = dynamic_dim_idx;
                } else {
                    size_t src_logical_nb[GGML_MAX_DIMS];
                    src_logical_nb[0] = ggml_type_size(node->src[0]->type);
                    src_logical_nb[1] = src_logical_nb[0] * (node->src[0]->ne[0] / ggml_blck_size(node->src[0]->type));
                    for (int i = 2; i < GGML_MAX_DIMS; i++) {
                        src_logical_nb[i] = src_logical_nb[i - 1] * node->src[0]->ne[i - 1];
                    }

                    auto dynamic_dim_stride = src_logical_nb[dynamic_dim_idx] / ggml_type_size(node->src[0]->type) *
                                              ggml_type_size(node->type);
                    // build_attn_mha() merges the tokens of all streams again (`-fa off` with a split KV cache)
                    const int64_t n_merged = n_from_dim(node->src[0], dynamic_dim_idx);
                    int matched_dim_count = 0;
                    int first_matched_dim = -1;
                    for (int i = 0; i < GGML_MAX_DIMS; i++) {
                        if (node->nb[i] == dynamic_dim_stride &&
                            (node->ne[i] == node->src[0]->ne[dynamic_dim_idx] || node->ne[i] == n_merged)) {
                            if (first_matched_dim == -1) {
                                first_matched_dim = i;
                            }
                            m_node_dynamic_dims[node] = i;
                            matched_dim_count++;
                        }
                    }
                    if (matched_dim_count > 1 && node->src[0]->ne[dynamic_dim_idx] == 1) {
                        // Single-token capture: every trailing dim is size 1 with the same stride, so
                        // the match is ambiguous. The lowest index is the real axis; the rest are
                        // ggml's size-1 padding. Bailing out here would bake the captured token count
                        // into the static prefill model, which then runs with a different one.
                        m_node_dynamic_dims[node] = first_matched_dim;
                    } else if (matched_dim_count != 1) {
                        m_node_dynamic_dims[node] = -1;
                        GGML_LOG_WARN("ggml-openvino: cannot determine dynamic dim for CONT node '%s', src[0]: '%s'\n",
                                      node->name, node->src[0]->name);
                    }
                }
            }
            break;
        case GGML_OP_CONCAT: {
            const int axis = node->op_params[0];
            const int src0_dynamic_dim = m_node_dynamic_dims[node->src[0]];
            const int src1_dynamic_dim = m_node_dynamic_dims[node->src[1]];
            if (src0_dynamic_dim != -1 && src0_dynamic_dim != axis &&
                src1_dynamic_dim != -1 && src1_dynamic_dim != axis && src0_dynamic_dim != src1_dynamic_dim) {
                GGML_LOG_WARN("ggml-openvino: different dynamic dims for CONCAT node '%s', src[0]: '%s', src[1]: '%s'\n",
                              node->name, node->src[0]->name, node->src[1]->name);
            }
            m_node_dynamic_dims[node] = -1;
            if (src0_dynamic_dim == axis || src1_dynamic_dim == axis) {
                m_node_dynamic_dims[node] = axis;
            }
            for (int i = 0; i < 2; ++i) {
                const int dynamic_axis = m_node_dynamic_dims[node->src[i]];
                if (dynamic_axis != -1 && dynamic_axis != axis) {
                    m_node_dynamic_dims[node] = dynamic_axis;
                    break;
                }
            }
            break;
        }
        case GGML_OP_SSM_CONV:
            m_node_dynamic_dims[node] = (m_node_dynamic_dims[node->src[0]] != -1) ? 1 : -1;
            break;
        case GGML_OP_GATED_DELTA_NET:
            m_node_dynamic_dims[node] = 1;
            break;
        case GGML_OP_SSM_SCAN:
            // packed 1-D [y | state]; the y part grows with tokens
            m_node_dynamic_dims[node] = 0;
            break;
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
        case GGML_OP_NORM:
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_GLU:
        case GGML_OP_ROPE:
        case GGML_OP_SCALE:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_ADD_ID:
        case GGML_OP_UNARY:
        case GGML_OP_CUMSUM:
        case GGML_OP_FILL:
        case GGML_OP_SET:
        case GGML_OP_DIAG:
        case GGML_OP_TRI:
        case GGML_OP_REPEAT:
        case GGML_OP_DUP:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        // Shape-preserving elementwise ops: the dynamic dim is unchanged from src[0].
        // DIV/CLAMP are used in the MoE routing-weight normalization
        // (sum_rows -> clamp -> div). If they are left untracked here the dynamic
        // (token) dim is lost there, the captured prefill token count gets baked into
        // the downstream reshapes, and every decoder layer after layer 0 turns static
        // (which then triggers the GPU in-place-concat KV-cache corruption).
        case GGML_OP_DIV:
        case GGML_OP_CLAMP:
        case GGML_OP_PAD:
        case GGML_OP_UPSCALE:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
        case GGML_OP_ROLL:
            m_node_dynamic_dims[node] = m_node_dynamic_dims[node->src[0]];
            break;
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_POOL_1D:
            // Only axis 0 changes. Preserve a dynamic dimension on any other axis.
            m_node_dynamic_dims[node] =
                (m_node_dynamic_dims[node->src[0]] == 0) ? -1 : m_node_dynamic_dims[node->src[0]];
            break;
        case GGML_OP_MUL_MAT_ID:
            // The activations are [n_embd, n_used or 1, n_tokens]. With one token, the reshape that adds dim 1 matches that dim first.
            if (m_node_dynamic_dims[node->src[1]] == 1 && node->src[1]->ne[1] == 1 && node->src[1]->ne[2] == 1) {
                m_node_dynamic_dims[node->src[1]] = 2;
            }
            m_node_dynamic_dims[node] = m_node_dynamic_dims[node->src[1]];
            break;
        case GGML_OP_CPY:
        case GGML_OP_SUM:
        case GGML_OP_ARANGE:
            m_node_dynamic_dims[node] = -1;
            break;
        case GGML_OP_SET_ROWS:
            // a cache or column write returns its whole buffer; other rows writes keep the shape of their destination
            m_node_dynamic_dims[node] =
                (is_kvcache_write(node) || is_conv_state_snapshot_writeback(node) || is_column_set_rows(node)) ?
                    -1 :
                    m_node_dynamic_dims[node->src[2]];
            break;
        case GGML_OP_IM2COL: {
            m_node_dynamic_dims[node] = -1;
            if (m_node_dynamic_dims[node->src[1]] != -1) {
                const bool is_2D = node->op_params[6] == 1;
                const int src_dyn = m_node_dynamic_dims[node->src[1]];
                if (is_2D) {
                    if (src_dyn == 0) {
                        m_node_dynamic_dims[node] = 1;  // IW -> OW
                    } else if (src_dyn == 1) {
                        m_node_dynamic_dims[node] = 2;  // IH -> OH
                    } else if (src_dyn == 3) {
                        m_node_dynamic_dims[node] = 3;  // N  -> N
                    }
                } else {
                    if (src_dyn == 0) {
                        m_node_dynamic_dims[node] = 1;  // IW -> OW
                    } else if (src_dyn == 2) {
                        m_node_dynamic_dims[node] = 2;  // N  -> N  (1D: b->ne[2] is the batch/channel dim)
                    }
                }
                if (m_node_dynamic_dims[node] != -1 && ((is_2D && src_dyn == 3) || (!is_2D && src_dyn == 2))) {
                    OPENVINO_ASSERT(node->src[1]->ne[src_dyn] == node->ne[m_node_dynamic_dims[node]],
                                    "Dynamic dim value mismatch for IM2COL node: " + std::string(node->name) +
                                        " and its src[1]: " + std::string(node->src[1]->name));
                }
            }
            break;
        }
        case GGML_OP_IM2COL_3D: {
            m_node_dynamic_dims[node] = -1;
            if (m_node_dynamic_dims[node->src[1]] != -1) {
                const int src_dyn = m_node_dynamic_dims[node->src[1]];
                if (src_dyn == 0) {
                    m_node_dynamic_dims[node] = 1;  // IW -> OW
                } else if (src_dyn == 1) {
                    m_node_dynamic_dims[node] = 2;  // IH -> OH
                } else if (src_dyn == 3) {
                    m_node_dynamic_dims[node] = 3;  // N  -> N
                }
                if (m_node_dynamic_dims[node] != -1 && src_dyn == 3) {
                    OPENVINO_ASSERT(node->src[1]->ne[src_dyn] == node->ne[m_node_dynamic_dims[node]],
                                    "Dynamic dim value mismatch for IM2COL_3D node: " + std::string(node->name) +
                                        " and its src[1]: " + std::string(node->src[1]->name));
                }
            }
            break;
        }
        default:
            GGML_LOG_DEBUG("ggml-openvino: compute_node_dynamic_dims: unhandled op %s for node '%s'\n",
                           ggml_op_name(node->op), node->name);
            break;
        }
    };

    for (int i = 0; i < m_cgraph->n_nodes; i++) {
        ggml_tensor * node = m_cgraph->nodes[i];
        visit_node(visit_node, node);
    }

    // GGML_OPENVINO_DEBUG_DYNAMIC_DIMS: print each node and its sources with their shapes, '*' marking the dynamic dim
    if (ggml_openvino_getenv_int("GGML_OPENVINO_DEBUG_DYNAMIC_DIMS")) {
        for (int i = 0; i < m_cgraph->n_nodes; i++) {
            ggml_tensor * node = m_cgraph->nodes[i];
            int dynamic_dim = m_node_dynamic_dims[node];
            std::cout << "[" << i << "] " << "node_name: " << node->name << " op: " << ggml_op_name(node->op)
                      << " shape: [";
            for (int j = 0; j < 4; j++) {
                if (j == dynamic_dim) {
                    std::cout << "*";
                } else {
                    std::cout << node->ne[j];
                }
                if (j < 3) {
                    std::cout << ", ";
                }
            }
            std::cout << "]" << '\n';
            // print the src name & shape with the dynamic dim for debugging
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                ggml_tensor * src = node->src[j];
                if (src == nullptr) {
                    continue;
                }
                int src_dynamic_dim = m_node_dynamic_dims[src];
                std::cout << "    [" << j << "] src_name: " << src->name << " [";
                for (int k = 0; k < 4; k++) {
                    if (k == src_dynamic_dim) {
                        std::cout << "*";
                    } else {
                        std::cout << src->ne[k];
                    }
                    if (k < 3) {
                        std::cout << ", ";
                    }
                }
                std::cout << "]" << '\n';
            }
            std::cout << '\n';
        }
    }
}
