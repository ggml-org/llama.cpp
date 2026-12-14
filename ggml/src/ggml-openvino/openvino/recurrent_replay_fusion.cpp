#include "recurrent_replay_fusion.h"

#include "../ggml-openvino-extra.h"
#include "ggml-impl.h"
#include "op/recurrent_replay_graph.hpp"
#include "op_table.h"
#include "utils.h"

#include <openvino/op/constant.hpp>
#include <openvino/op/parameter.hpp>
#include <openvino/op/reshape.hpp>

#include <array>

namespace ov::frontend::ggml {
namespace {
const ggml_tensor * cache_root(const ggml_tensor * node) {
    while (node && (node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_GET_ROWS)) {
        node = node->src[0];
    }
    return node && node->op == GGML_OP_NONE && GgmlOvDecoder::is_recurrent_cache(node) ? node : nullptr;
}
}  // namespace

bool standalone_replay_op_supported(bool conv) {
#ifdef GGML_OPENVINO_STANDALONE_REPLAY_DEV_OPS
    if (!ggml_openvino_standalone_replay_enabled()) {
        return false;
    }
    static const auto supported = [] {
        auto probe = [](bool convolution) {
            ParameterVector parameters;
            auto param = [&](const element::Type & type, const PartialShape & shape) {
                auto input = std::make_shared<ov::op::v0::Parameter>(type, shape);
                parameters.push_back(input);
                return input;
            };
            const auto f32 = element::f32;
            std::shared_ptr<Node> node;
            if (convolution) {
                node = std::make_shared<ov::op::internal::CausalConv1DReplay>(OutputVector{
                    param(f32, {1, -1, -1, 128}), param(f32, {1, 1, 128, 4}), param(f32, {1, -1, 6, 128}),
                    param(element::i64, {-1}), param(element::boolean, {})});
            } else {
                node = std::make_shared<ov::op::internal::GatedDeltaNetReplay>(OutputVector{
                    param(f32, {-1, -1, 1, 128}), param(f32, {-1, -1, 1, 128}), param(f32, {-1, -1, 2, 128}),
                    param(f32, {-1, 2, 128, 128}), param(f32, {-1, -1, 2, 1}), param(f32, {-1, -1, 2, 1}),
                    param(f32, {-1, 3, 1, 128}), param(f32, {-1, 3, 2, 128}), param(f32, {-1, 3, 2, 1}),
                    param(f32, {-1, 3, 2, 1}), param(element::i64, {-1}), param(element::boolean, {})}, false);
            }
            auto model = std::make_shared<Model>(node->outputs(), parameters);
            try {
                auto ops = ov_singleton_core().query_model(model, ggml_openvino_get_device_name());
                return ops.count(node->get_friendly_name()) != 0;
            } catch (const ov::Exception &) {
                return false;
            }
        };
        return std::array{probe(false), probe(true)};
    }();
    return supported[conv];
#else
    (void) conv;
    return false;
#endif
}

RecurrentReplayFusion::RecurrentReplayFusion(const std::shared_ptr<GgmlDecoder> & decoder,
                                             const std::shared_ptr<TensorMap> & tensors) :
    m_tensors(tensors) {
    auto actual = std::dynamic_pointer_cast<GgmlOvDecoder>(decoder);
    if (!actual || actual->m_naive || decoder->is_static() || decoder->is_stateful() || decoder->is_splited_model() ||
        !ggml_openvino_is_gpu() || ggml_openvino_getenv_int("GGML_OPENVINO_DISABLE_FUSED_RECURRENCE") ||
        !tensors->count("rs_replay_rows")) {
        return;
    }
    m_graph = actual->get_cgraph();
    for (int i = 0; i < m_graph->n_nodes; ++i) {
        const auto node = m_graph->nodes[i];
        Group group;
        group.compute = i;
        if (node->op == GGML_OP_GATED_DELTA_NET && node->op_params[1] > 0) {
            for (int port : {5, 6, 7, 8}) {
                group.banks.push_back(cache_root(node->src[port]));
            }
        } else if (node->op == GGML_OP_SSM_CONV && node->src[0]->op == GGML_OP_CONT &&
                   node->src[0]->src[0]->op == GGML_OP_TRANSPOSE) {
            const auto cols = node->src[0]->src[0]->src[0];
            if (cols->op != GGML_OP_CONCAT || cols->op_params[0] != 1 || cols->src[0]->op != GGML_OP_GET_ROWS) {
                continue;
            }
            group.conv = true;
            group.current = cols->src[1];
            group.banks.push_back(cache_root(cols->src[0]->src[0]));
        } else {
            continue;
        }
        if (std::any_of(group.banks.begin(), group.banks.end(), [](const ggml_tensor * bank) {
                return !bank || bank->type != GGML_TYPE_F32 || bank->ne[2] != 1 || bank->ne[3] != 1 ||
                       !ggml_is_contiguous(bank);
            })) {
            continue;
        }
        auto is_bank = [&](const ggml_tensor * t) {
            return std::find(group.banks.begin(), group.banks.end(), t) != group.banks.end();
        };
        // Collect only cache-owned paths. Current-token producers remain outside this group.
        std::function<void(const ggml_tensor *)> collect = [&](const ggml_tensor * t) {
            if (!t || t->op == GGML_OP_NONE || t == group.current || is_bank(t) || !group.consumed.insert(t).second) {
                return;
            }
            for (int port = 0; port < (t->op == GGML_OP_GET_ROWS ? 1 : GGML_MAX_SRC); ++port) {
                if (t->src[port]) {
                    collect(t->src[port]);
                }
            }
        };
        if (group.conv) {
            collect(node->src[0]);
        } else {
            for (int port : {5, 6, 7, 8}) {
                collect(node->src[port]);
            }
        }
        std::map<const ggml_tensor *, int> resets, writes;
        for (int j = 0; j < m_graph->n_nodes; ++j) {
            const auto t = m_graph->nodes[j];
            if (!is_bank(t->view_src)) {
                continue;
            }
            if (GgmlOvDecoder::is_recurrent_cache_reset(t)) {
                float value;
                memcpy(&value, t->op_params, sizeof(value));
                if (value != 0) {
                    continue;
                }
                ++resets[t->view_src];
                collect(t);
            } else if (t->op == GGML_OP_CPY) {
                const auto src = t->src[0];
                const bool extra =
                    src->op == GGML_OP_VIEW && src->src[0]->op == GGML_OP_GET_ROWS && cache_root(src) == t->view_src;
                bool update = false;
                if (group.conv) {
                    update = src->op == GGML_OP_VIEW && src->src[0] == node->src[0]->src[0]->src[0];
                } else {
                    update = src->op == GGML_OP_VIEW && src->src[0] == node;
                    for (int port : {1, 2, 3, 4}) {
                        update |= src->op == GGML_OP_VIEW && src->src[0] == node->src[port];
                    }
                }
                if (!extra && !update) {
                    continue;
                }
                if (update) {
                    ++writes[t->view_src];
                }
                group.consumed.insert(t);
                collect(t->src[1]);
                if (extra) {
                    collect(src);
                } else {
                    group.consumed.insert(src);
                }
            }
        }
        bool complete = true;
        for (const auto bank : group.banks) {
            complete &= resets[bank] == 1 && writes[bank] == (bank == group.banks.back() && !group.conv ? 2 : 1);
        }
        group.consumed.insert(node);
        // A bank reader or writer outside this group would race with the implicit stores.
        for (int j = 0; j < m_graph->n_nodes && complete; ++j) {
            const auto t = m_graph->nodes[j];
            if (group.consumed.count(t)) {
                continue;
            }
            if (is_bank(t->view_src) && t->op != GGML_OP_VIEW && t->op != GGML_OP_RESHAPE) {
                complete = false;
            }
            for (int port = 0; port < GGML_MAX_SRC; ++port) {
                const auto src = t->src[port];
                if (!is_bank(cache_root(src))) {
                    continue;
                }
                if (t->op != GGML_OP_VIEW && t->op != GGML_OP_RESHAPE) {
                    complete = false;
                }
            }
        }
        if (!complete) {
            continue;
        }
        const auto id = m_groups.size();
        for (int j = 0; j < m_graph->n_nodes; ++j) {
            if (group.consumed.count(m_graph->nodes[j])) {
                m_nodes[j] = id;
            }
        }
        m_groups.push_back(std::move(group));
    }
    if (ggml_openvino_getenv_int("GGML_OPENVINO_DUMP_CGRAPH")) {
        const auto conv =
            std::count_if(m_groups.begin(), m_groups.end(), [](const Group & group) { return group.conv; });
        GGML_LOG_INFO("ggml-openvino: replay fusion: %zu convolution, %zu GDN groups\n", size_t(conv),
                      m_groups.size() - conv);
        if (!m_groups.empty()) {
            GGML_LOG_INFO("ggml-openvino: compact replay uses %s convolution, %s GDN\n",
                          standalone_replay_op_supported(true) ? "native" : "standard",
                          standalone_replay_op_supported(false) ? "native" : "standard");
        }
    }
}

OutputVector RecurrentReplayFusion::translate(int index, const NodeContext & context, ParameterVector & params) {
    const auto found = m_nodes.find(index);
    if (found == m_nodes.end()) {
        return {};
    }
    const auto & group = m_groups[found->second];
    using namespace ov::op;
    auto bank_input = [&](const ggml_tensor * t) -> Output<Node> {
        const auto name = GgmlOvDecoder::get_tensor_name(m_graph, t);
        const auto found = m_tensors->find(name);
        FRONT_END_OP_CONVERSION_CHECK(found != m_tensors->end(), "Replay input missing: ", name, " while translating ",
                                      context.get_name());
        return found->second;
    };
    if (index != group.compute) {
        const auto node = m_graph->nodes[index];
        auto root = cache_root(node);
        if (!root && node->view_src &&
            std::find(group.banks.begin(), group.banks.end(), node->view_src) != group.banks.end()) {
            root = node->view_src;
        }
        return OutputVector(context.get_output_names().size(), bank_input(root ? root : group.banks[0]));
    }
    const bool native = standalone_replay_op_supported(group.conv);
    OutputVector banks;
    for (const auto bank : group.banks) {
        auto input = bank_input(bank);
        auto source = input.get_node_shared_ptr();
        while (ov::is_type<v1::Reshape>(source)) {
            source = source->input_value(0).get_node_shared_ptr();
        }
        FRONT_END_OP_CONVERSION_CHECK(ov::is_type<v0::Parameter>(source),
                                      "Replay banks require writable Parameter storage");
        const auto name = std::string(replay_bank_input_prefix) + GgmlOvDecoder::get_tensor_name(m_graph, bank);
        auto active_bank = std::make_shared<v0::Parameter>(input.get_element_type(), PartialShape{1, 1, -1, bank->ne[0]});
        active_bank->set_friendly_name(name);
        active_bank->output(0).get_tensor().set_names({name});
        params.push_back(active_bank);
        banks.push_back(active_bank);
    }
    const recurrent_replay::ActiveReplayInputs active{context.get_input("rs_replay_counts"),
                                                     context.get_input("rs_replay_keep")};
    if (group.conv) {
        auto x = bank_input(group.current);
        const auto history = m_graph->nodes[index]->src[1]->ne[0] - 1;
        auto pattern =
            v0::Constant::create(element::i64, Shape{4}, std::vector<int64_t>{1, 1, group.current->ne[0], history + 1});
        auto weights = std::make_shared<v1::Reshape>(context.get_input(1), pattern, false);
        auto replay = ov::recurrent_replay::build({banks[0], x, weights}, true, active, native);
        m_updated_banks[GgmlOvDecoder::get_tensor_name(m_graph, group.banks[0])] = {replay[1], replay_cache_rows_prefix};
        return {replay[0]};
    }
    auto outputs = op::translate_recurrent_gated_delta_net_replay(
        context, banks, active, native);
    for (size_t i = 0; i < group.banks.size(); ++i) {
        const auto prefix = i == 0 && native ? replay_state_rows_prefix : replay_cache_rows_prefix;
        m_updated_banks[GgmlOvDecoder::get_tensor_name(m_graph, group.banks[i])] = {outputs[i + 1], prefix};
    }
    return {outputs[0], outputs[1]};
}
}  // namespace ov::frontend::ggml
