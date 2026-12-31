#include "paged_gdn_fusion.h"

#include "../ggml-openvino-extra.h"
#include "ggml-backend.h"
#include "ggml-impl.h"
#include "op/paged_gated_delta_net.hpp"
#include "op_table.h"
#include "utils.h"

#include <algorithm>
#include <openvino/core/model.hpp>
#include <openvino/op/parameter.hpp>
#include <unordered_map>

namespace ov::frontend::ggml {
namespace {
const ggml_tensor * view_root(const ggml_tensor * node) {
    while (node && (node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE)) {
        node = node->src[0];
    }
    return node;
}

bool is_gather_of(const ggml_tensor * t, const ggml_tensor * bank) {
    return t && t->op == GGML_OP_GET_ROWS && view_root(t->src[0]) == bank;
}

// Node j reads the bank of the group. Returns false when the bank cannot be updated in place.
bool add_bank_reader(PagedGdnGroup & group, const ggml_cgraph * graph, int j) {
    const auto t = graph->nodes[j];
    const auto node = graph->nodes[group.compute];
    const auto bank = group.bank;
    if (is_gather_of(t, bank)) {
        const auto map = view_root(t->src[1]);
        const bool ok = map->type == GGML_TYPE_I32 && (!group.copy || group.copy == map);
        group.copy = map;
        return ok;
    }
    if (t->op == GGML_OP_CPY && is_gather_of(view_root(t->src[0]), bank)) {
        // moves the gathered states into their cells, done by prepare_paged_gdn_banks
        return true;
    }
    if (GgmlOvDecoder::is_recurrent_cache_reset(t)) {
        const bool ok = !group.reset;
        group.reset = t;
        return ok;
    }
    if (t->op == GGML_OP_CPY && t->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0] == node &&
        ggml_nbytes(t) == ggml_nbytes(node->src[5]) && group.write < 0) {
        group.write = j;
        return ((const char *) t->data - (const char *) bank->data) % bank->nb[1] == 0;
    }
    return ggml_nelements(t) == 0;
}
}  // namespace

bool paged_gdn_enabled(const GgmlOvDecoder & decoder) {
    if (decoder.m_naive || decoder.is_static() || decoder.is_stateful() || decoder.is_splited_model() ||
        decoder.get_compute_params().replay) {
        return false;
    }
    const auto * cgraph = decoder.get_cgraph();
    if (cgraph == nullptr) {
        return false;
    }
    bool has_gdn = false;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op == GGML_OP_GATED_DELTA_NET) {
            has_gdn = true;
            break;
        }
    }
    return has_gdn && ggml_openvino_paged_gdn_enabled();
}

std::vector<PagedGdnGroup> find_paged_gdn_groups(const ggml_cgraph * graph) {
    std::vector<PagedGdnGroup> groups;
    std::vector<bool> ok;
    std::unordered_map<const ggml_tensor *, size_t> by_bank;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const auto node = graph->nodes[i];
        if (node->op != GGML_OP_GATED_DELTA_NET || node->op_params[0] != 1 || node->op_params[1] != 0 ||
            node->src[3]->ne[0] != 1) {
            continue;
        }
        const auto state = node->src[5];
        // the state is a view of the cache cells, or a gather of them
        const auto root = view_root(state);
        const auto bank = root && root->op == GGML_OP_GET_ROWS ? view_root(root->src[0]) : root;
        if (!bank || bank->op != GGML_OP_NONE || !GgmlOvDecoder::is_recurrent_cache(bank) ||
            bank->type != GGML_TYPE_F32 || !ggml_is_contiguous(bank) || bank->ne[2] != 1 || bank->ne[3] != 1 ||
            !ggml_openvino_buffer_is_remote(bank) || !ggml_is_contiguous(state) ||
            ggml_nbytes(state) != state->ne[3] * bank->nb[1]) {
            continue;
        }
        if (!by_bank.emplace(bank, groups.size()).second) {
            // two GDN nodes on one bank: neither runs in place
            ok[by_bank.at(bank)] = false;
            continue;
        }
        PagedGdnGroup group;
        group.compute = i;
        group.bank = bank;
        groups.push_back(group);
        ok.push_back(true);
    }
    // one pass over the graph: every other node that reads a bank must be a move done by prepare_paged_gdn_banks
    for (int j = 0; j < graph->n_nodes && !groups.empty(); ++j) {
        const auto t = graph->nodes[j];
        if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) {
            continue;
        }
        size_t read[GGML_MAX_SRC + 1];
        int n_read = 0;
        auto add_read = [&](const ggml_tensor * root) {
            const auto found = root ? by_bank.find(root) : by_bank.end();
            if (found != by_bank.end() && std::find(read, read + n_read, found->second) == read + n_read) {
                read[n_read++] = found->second;
            }
        };
        add_read(t->view_src);
        for (int port = 0; port < GGML_MAX_SRC; ++port) {
            if (t->src[port]) {
                add_read(view_root(t->src[port]));
            }
        }
        for (int r = 0; r < n_read; ++r) {
            const size_t g = read[r];
            if (ok[g] && j != groups[g].compute) {
                ok[g] = add_bank_reader(groups[g], graph, j);
            }
        }
    }
    std::vector<PagedGdnGroup> found;
    for (size_t g = 0; g < groups.size(); ++g) {
        if (ok[g] && groups[g].write >= 0) {
            found.push_back(groups[g]);
        }
    }
    return found;
}

PagedGdnBanks get_paged_gdn_banks(const GgmlOvDecoder & decoder,
                                  const std::vector<std::string> & inputs,
                                  const std::vector<std::string> & outputs) {
    PagedGdnBanks banks;
    if (!paged_gdn_enabled(decoder)) {
        return banks;
    }
    const auto * graph = decoder.get_cgraph();
    const auto & params = decoder.get_compute_params();
    const auto * map =
        decoder.get_model_inputs().count("rs_active_rows") ? decoder.get_input_ggml_tensor("rs_active_rows") : nullptr;
    banks.shared_row_map = map && map->type == GGML_TYPE_I32 && map->buffer &&
                           ggml_backend_buffer_is_host(map->buffer) && params.gdn_state_slot_begin >= 0 &&
                           params.shared_rs_reset && params.cache_rs_reset_len >= 0 &&
                           ggml_openvino_get_cl_queue(decoder.device) && ggml_openvino_get_clEnqueueMemcpyINTEL() &&
                           ggml_openvino_get_clEnqueueMemFillINTEL();
    for (const auto & group : find_paged_gdn_groups(graph)) {
        const auto name = GgmlOvDecoder::get_tensor_name(graph, group.bank);
        // Only prepare banks whose compiled model performs the write in place.
        if (std::find(inputs.begin(), inputs.end(), name) == inputs.end() ||
            std::find(outputs.begin(), outputs.end(), name) != outputs.end()) {
            continue;
        }
        banks.names.push_back(name);
        if (banks.shared_row_map) {
            const auto row = group.bank->nb[1];
            const auto head = graph->nodes[group.write]->view_offs / row;
            banks.shared_row_map =
                group.copy == map && group.reset && head == static_cast<size_t>(params.gdn_state_slot_begin) &&
                ggml_nbytes(group.reset) == params.cache_rs_reset_len * row &&
                (params.cache_rs_reset_len == 0 || group.reset->view_offs == params.cache_rs_reset_idx * row);
        }
    }
    if (banks.shared_row_map && !banks.names.empty() && ggml_openvino_getenv_int("GGML_OPENVINO_DUMP_CGRAPH")) {
        GGML_LOG_INFO("ggml-openvino: paged GDN USM row moves: %zu banks\n", banks.names.size());
    }
    return banks;
}

void prepare_paged_gdn_banks(const GgmlOvDecoder & decoder, const std::vector<std::string> & banks) {
    if (banks.empty()) {
        return;
    }
    const auto graph = decoder.get_cgraph();
    std::vector<char> rows;
    for (const auto & group : find_paged_gdn_groups(graph)) {
        const auto name = GgmlOvDecoder::get_tensor_name(graph, group.bank);
        if (std::find(banks.begin(), banks.end(), name) == banks.end()) {
            continue;
        }
        // the bank is a graph leaf in a writable buffer
        auto * bank = const_cast<ggml_tensor *>(group.bank);
        const size_t row = bank->nb[1];
        if (group.reset && ggml_nbytes(group.reset) > 0) {
            const size_t offset = (const char *) group.reset->data - (const char *) bank->data;
            ggml_backend_tensor_memset(bank, 0, offset, ggml_nbytes(group.reset));
        }
        if (!group.copy) {
            continue;
        }
        // cell head + i takes the state of cell s_copy[i]; all sources are read before any cell is written
        const int64_t head = ((const char *) graph->nodes[group.write]->data - (const char *) bank->data) / row;
        const auto * map = (const int32_t *) group.copy->data;
        const int64_t n = group.copy->ne[0];
        bool moved = false;
        for (int64_t i = 0; i < n && !moved; ++i) {
            moved = map[i] != head + i;
        }
        if (!moved) {
            continue;
        }
        rows.resize(n * row);
        for (int64_t i = 0; i < n; ++i) {
            ggml_backend_tensor_get(bank, rows.data() + i * row, map[i] * row, row);
        }
        ggml_backend_tensor_set(bank, rows.data(), head * row, n * row);
    }
}

PagedGdnFusion::PagedGdnFusion(const std::shared_ptr<GgmlDecoder> & decoder,
                               const std::shared_ptr<TensorMap> & tensors) {
    auto actual = std::dynamic_pointer_cast<GgmlOvDecoder>(decoder);
    if (!actual || !paged_gdn_enabled(*actual)) {
        return;
    }
    const auto graph = actual->get_cgraph();
    for (const auto & rows : find_paged_gdn_groups(graph)) {
        // taken before translation: in-place resets replace the bank in the tensor map
        const auto name = GgmlOvDecoder::get_tensor_name(graph, rows.bank);
        const auto table = tensors->find(name);
        const auto head =
            tensors->find("rs_slot_begin_" + GgmlOvDecoder::get_tensor_name(graph, graph->nodes[rows.write]));
        if (table == tensors->end() || head == tensors->end() ||
            !ov::is_type<ov::op::v0::Parameter>(table->second.get_node_shared_ptr())) {
            continue;
        }
        m_nodes[rows.compute] = m_groups.size();
        m_nodes[rows.write] = m_groups.size();
        m_banks.insert(name);
        m_groups.push_back({rows.compute, table->second, head->second});
    }
    if (!m_groups.empty() && ggml_openvino_getenv_int("GGML_OPENVINO_DUMP_CGRAPH")) {
        GGML_LOG_INFO("ggml-openvino: paged GDN: %zu groups\n", m_groups.size());
    }
}

OutputVector PagedGdnFusion::translate(int index, const NodeContext & context) {
    const auto found = m_nodes.find(index);
    if (found == m_nodes.end()) {
        return {};
    }
    const auto & group = m_groups[found->second];
    if (index != group.compute) {
        // the write-back CPY: the op already updated the bank
        return OutputVector(context.get_output_names().size(), group.table);
    }
    return op::translate_paged_gated_delta_net(context, {group.table, group.head});
}
}  // namespace ov::frontend::ggml

// Asks the device once: OpenVINO releases without a GPU PagedGatedDeltaNet leave the node out of query_model
bool ggml_openvino_paged_gdn_enabled() {
    static const bool enabled = [] {
        if (!ggml_openvino_is_gpu() || ggml_openvino_getenv_int("GGML_OPENVINO_DISABLE_PAGED_GDN")) {
            return false;
        }
        ov::ParameterVector params;
        auto param = [&params](ov::element::Type type, const ov::Shape & shape) {
            params.push_back(std::make_shared<ov::op::v0::Parameter>(type, shape));
            return params.back();
        };
        const auto f32 = ov::element::f32, i32 = ov::element::i32;
        const auto gdn = std::make_shared<ov::op::internal::PagedGatedDeltaNet>(
            param(f32, {1, 1, 16}), param(f32, {1, 1, 16}), param(f32, {1, 1, 16}), param(f32, {1, 1, 16, 16}),
            param(f32, {1, 1}), param(f32, {1, 1}), param(i32, {2}), param(i32, {2}), param(i32, {2}), param(i32, {1}),
            param(i32, {1}));
        const auto model = std::make_shared<ov::Model>(gdn->outputs(), params);
        try {
            const auto supported = ov_singleton_core().query_model(model, ggml_openvino_get_device_name());
            return supported.count(gdn->get_friendly_name()) != 0;
        } catch (const ov::Exception &) {
            return false;
        }
    }();
    return enabled;
}
