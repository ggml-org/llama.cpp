#include "recurrent_state_rows.h"

#include "../ggml-openvino-extra.h"
#include "ggml-impl.h"
#include "recurrent_replay_fusion.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <openvino/op/constant.hpp>
#include <openvino/op/parameter.hpp>
#include <openvino/op/reshape.hpp>
#include <openvino/op/slice.hpp>
#include <set>

namespace ov::frontend::ggml {
namespace {
bool reads_bank(const ggml_tensor * node, const ggml_tensor * bank) {
    for (; node; node = node->src[0]) {
        if (node == bank || node->view_src == bank) {
            return true;
        }
        if (node->op != GGML_OP_VIEW && node->op != GGML_OP_RESHAPE && node->op != GGML_OP_GET_ROWS) {
            break;
        }
    }
    return false;
}
}  // namespace

int64_t compact_recurrent_slot_begin(const GgmlOvDecoder & decoder) {
    const auto & compute = decoder.get_compute_params();
    if (decoder.m_naive || decoder.is_static() || decoder.is_stateful() || decoder.is_splited_model() ||
        !ggml_openvino_is_gpu() || decoder.get_model_params().has_rs_rollback || compute.replay ||
        !decoder.get_model_inputs().count("rs_active_rows") || compute.s_copy_active_slot_len <= 0 ||
        (compute.conv_history_slot_begin >= 0 && compute.gdn_state_slot_begin >= 0 &&
         compute.conv_history_slot_begin != compute.gdn_state_slot_begin)) {
        return -1;
    }
    const auto * map = decoder.get_input_ggml_tensor("rs_active_rows");
    if (map->type != GGML_TYPE_I32 || !map->buffer || !ggml_backend_buffer_is_host(map->buffer)) {
        return -1;
    }
    return std::max(compute.conv_history_slot_begin, compute.gdn_state_slot_begin);
}

RecurrentStateRows::RecurrentStateRows(const std::shared_ptr<GgmlDecoder> & decoder,
                                       const TensorMap & tensors,
                                       ParameterVector & params,
                                       const std::set<std::string> & paged_banks) :
    m_tensors(tensors) {
    const auto actual = std::dynamic_pointer_cast<GgmlOvDecoder>(decoder);
    const auto head = actual ? compact_recurrent_slot_begin(*actual) : -1;
    if (head < 0) {
        return;
    }
    const auto * graph = actual->get_cgraph();
    const auto & compute = actual->get_compute_params();
    const auto * row_map = actual->get_input_ggml_tensor("rs_active_rows");
    std::set<const ggml_tensor *> banks;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const auto * op = graph->nodes[i];
        const bool gdn = op->op == GGML_OP_GATED_DELTA_NET && op->op_params[0] == 1 && op->op_params[1] == 0;
        const bool conv =
            op->op == GGML_OP_SSM_CONV && op->src[0]->op == GGML_OP_CONCAT && op->src[0]->op_params[0] == 0;
        if (!conv && !gdn) {
            continue;
        }
        const auto * concat = conv ? op->src[0] : nullptr;
        const auto * history = conv ? concat->src[0] : op->src[5];
        if (history->op != GGML_OP_RESHAPE || !GgmlOvDecoder::is_rs_cache_read(graph, history->src[0])) {
            continue;
        }
        const auto * read = history->src[0];
        const auto * bank = read->view_src;
        const int64_t width = conv ? op->src[1]->ne[0] - 1 : 0;
        if (!bank || banks.count(bank) || bank->type != GGML_TYPE_F32 || bank->ne[2] != 1 || bank->ne[3] != 1 ||
            !ggml_is_contiguous(bank) ||
            (conv && (reads_bank(concat->src[1], bank) || width <= 0 || history->ne[0] != width ||
                      history->ne[1] * width != bank->ne[0])) ||
            (gdn &&
             (!ggml_is_contiguous(history) || history->ne[3] != read->ne[1] ||
              std::any_of(op->src, op->src + 5, [bank](const ggml_tensor * src) { return reads_bank(src, bank); }))) ||
            read->ne[1] != compute.s_copy_active_slot_len ||
            read->view_offs / bank->nb[1] != static_cast<size_t>(head)) {
            continue;
        }
        const auto name = GgmlOvDecoder::get_tensor_name(graph, bank);
        const auto input = tensors.find(name);
        if (input == tensors.end() || !actual->get_model_outputs().count(name) || paged_banks.count(name) ||
            (gdn && actual->get_output_names(i).size() != 2)) {
            continue;
        }
        int read_index = -1, write_index = -1;
        int64_t gathered_rows = -1, moved_rows = 0;
        bool reset = false, complete = true;
        std::vector<int> copies;
        for (int j = 0; j < graph->n_nodes && complete; ++j) {
            const auto * node = graph->nodes[j];
            if (node == read) {
                read_index = j;
            }
            if (node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE || node == concat || (gdn && node == op)) {
                continue;
            }
            if (!reads_bank(node->view_src, bank) &&
                std::none_of(std::begin(node->src), std::end(node->src),
                             [bank](const ggml_tensor * src) { return reads_bank(src, bank); })) {
                continue;
            }
            if (GgmlOvDecoder::is_recurrent_cache_reset(node) && node->view_src == bank) {
                float value;
                std::memcpy(&value, node->op_params, sizeof(value));
                complete =
                    !reset && read_index < 0 && value == 0 &&
                    (compute.cache_rs_reset_len == 0 || node->view_offs == compute.cache_rs_reset_idx * bank->nb[1]) &&
                    ggml_nbytes(node) == compute.cache_rs_reset_len * bank->nb[1];
                reset = true;
                copies.push_back(j);
            } else if (GgmlOvDecoder::is_rs_cache_gather(node) && node->src[1]->src[0] == row_map) {
                complete = gathered_rows < 0 && read_index < 0 && reset;
                gathered_rows = node->ne[1];
                copies.push_back(j);
            } else if (node->op == GGML_OP_CPY && node->view_src == bank) {
                const auto * src = node->src[0];
                const auto * dst = node->src[1];
                const bool conv_write = conv && GgmlOvDecoder::is_conv_state_writeback(node) && src->src[0] == concat;
                const bool gdn_write = gdn && src->op == GGML_OP_VIEW && src->src[0] == op;
                if (conv_write || gdn_write) {
                    complete = write_index < 0 && src->type == bank->type && dst->type == bank->type &&
                               dst->ne[0] == bank->ne[0] && dst->nb[1] == bank->nb[1] &&
                               dst->view_offs == read->view_offs && dst->ne[1] == read->ne[1];
                    if (conv_write) {
                        complete &= src->ne[0] == width && src->ne[1] == history->ne[1] && src->ne[2] == read->ne[1] &&
                                    src->view_offs == (concat->ne[0] - width) * concat->nb[0];
                    } else {
                        complete &= ggml_are_same_shape(src, history) && ggml_is_contiguous(src) &&
                                    src->view_offs == ggml_nbytes(op) - ggml_nbytes(history);
                    }
                    write_index = j;
                } else {
                    const auto * from = src->op == GGML_OP_VIEW ? src->src[0] : src;
                    complete = GgmlOvDecoder::is_rs_cache_gather(from) && from->src[1]->src[0] == row_map &&
                               write_index < 0 && dst->ne[0] == bank->ne[0] && dst->nb[1] == bank->nb[1] &&
                               ggml_nbytes(src) == ggml_nbytes(dst);
                    if (complete && dst->ne[1] > 0) {
                        const size_t offset = src == from ? 0 : src->view_offs;
                        complete =
                            offset == moved_rows * bank->nb[1] && dst->view_offs == (head + moved_rows) * bank->nb[1];
                        moved_rows += dst->ne[1];
                    }
                }
                copies.push_back(j);
            } else {
                complete = false;
            }
        }
        if (!complete || !reset || gathered_rows != moved_rows || read_index < 0 || write_index <= read_index) {
            continue;
        }
        const auto port = std::string(replay_bank_input_prefix) + name;
        auto parameter = std::make_shared<ov::op::v0::Parameter>(element::f32, PartialShape{1, 1, -1, bank->ne[0]});
        parameter->set_friendly_name(port);
        parameter->output(0).get_tensor().set_names({port});
        params.push_back(parameter);
        for (const auto index : copies) {
            m_nodes[index] = m_groups.size();
        }
        m_nodes[read_index] = m_groups.size();
        m_groups.push_back({name, concat ? GgmlOvDecoder::get_tensor_name(graph, concat) : std::string{}, input->second,
                            parameter, read_index, write_index, width, bank->ne[0]});
        banks.insert(bank);
    }
    if (ggml_openvino_getenv_int("GGML_OPENVINO_DUMP_CGRAPH") && !m_groups.empty()) {
        GGML_LOG_INFO("ggml-openvino: compact ordinary recurrent state: %zu groups\n", m_groups.size());
    }
}

OutputVector RecurrentStateRows::translate(int index, const NodeContext & context) {
    const auto found = m_nodes.find(index);
    if (found == m_nodes.end()) {
        return {};
    }
    const auto & group = m_groups[found->second];
    if (index == group.read) {
        return {group.history};
    }
    if (index == group.write) {
        using ov::op::v0::Constant;
        auto vector = [](const std::vector<int64_t> & values) {
            return Constant::create(element::i64, {values.size()}, values);
        };
        const Output<Node> state = group.concat_name.empty() ?
                                       context.get_input(0) :
                                       std::make_shared<ov::op::v8::Slice>(
                                           m_tensors.at(group.concat_name), vector({-group.width}),
                                           vector({std::numeric_limits<int64_t>::max()}), vector({1}), vector({3}));
        m_updated_banks[group.bank_name] =
            std::make_shared<ov::op::v1::Reshape>(state, vector({1, 1, -1, group.features}), false);
    }
    return OutputVector(context.get_output_names().size(), group.bank);
}
}  // namespace ov::frontend::ggml
