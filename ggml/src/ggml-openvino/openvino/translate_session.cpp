#include "translate_session.h"

#include "ggml-impl.h"
#include "ggml-openvino/ggml-openvino-extra.h"
#include "ggml-openvino/openvino/node_context.h"
#include "ggml-openvino/openvino/utils.h"
#include "input_model.h"
#include "paged_gdn_fusion.h"
#include "recurrent_replay_fusion.h"
#include "pass/mark_decompression_convert_constant_folding.h"
#include "pass/mark_dequantization_subgraph.h"
#include "pass_registry/pipeline.h"
#include "rt_info/weightless_caching_attributes.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <openvino/core/node.hpp>
#include <openvino/core/preprocess/pre_post_process.hpp>
#include <openvino/core/shape.hpp>
#include <openvino/core/type.hpp>
#include <openvino/core/type/element_type.hpp>
#include <openvino/op/add.hpp>
#include <openvino/op/assign.hpp>
#include <openvino/op/broadcast.hpp>
#include <openvino/op/concat.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/convert.hpp>
#include <openvino/op/convert_like.hpp>
#include <openvino/op/cos.hpp>
#include <openvino/op/divide.hpp>
#include <openvino/op/gather.hpp>
#include <openvino/op/greater_eq.hpp>
#include <openvino/op/less.hpp>
#include <openvino/op/logical_and.hpp>
#include <openvino/op/multiply.hpp>
#include <openvino/op/parameter.hpp>
#include <openvino/op/range.hpp>
#include <openvino/op/reshape.hpp>
#include <openvino/op/result.hpp>
#include <openvino/op/select.hpp>
#include <openvino/op/shape_of.hpp>
#include <openvino/op/sin.hpp>
#include <openvino/op/slice.hpp>
#include <openvino/op/squeeze.hpp>
#include <openvino/op/strided_slice.hpp>
#include <openvino/op/subtract.hpp>
#include <openvino/op/transpose.hpp>
#include <openvino/op/unsqueeze.hpp>
#include <openvino/op/util/op_types.hpp>
#include <openvino/pass/constant_folding.hpp>
#include <openvino/pass/make_stateful.hpp>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ov {
namespace frontend {
namespace ggml {

using namespace ov::op;

namespace {

std::shared_ptr<ov::op::v0::Parameter> create_parameter(const std::string & name,
                                                        const ModelInputInfo & input_info) {
    auto param_node = std::make_shared<ov::op::v0::Parameter>(input_info.type, input_info.shape);
    param_node->set_friendly_name(name);
    param_node->output(0).get_tensor().set_names({name});
    return param_node;
}

std::shared_ptr<ov::Node> create_extra_input(const std::string & name, const ModelExtraInputInfo & input_info) {
    if (input_info.is_parameter) {
        const auto shape = input_info.parameter_shape.rank().is_static() ? input_info.parameter_shape :
                                                                          ov::PartialShape(input_info.shape);
        auto param_node = std::make_shared<ov::op::v0::Parameter>(input_info.type, shape);
        param_node->set_friendly_name(name);
        param_node->output(0).get_tensor().set_names({name});
        return param_node;
    }

    auto constant = std::make_shared<ov::op::v0::Constant>(input_info.type, input_info.shape,
                                                          std::vector<int64_t>{input_info.value});
    constant->set_friendly_name(name);
    return constant;
}

ov::pass::MakeStateful::ParamResPairs get_kv_param_res_pairs(
    const std::shared_ptr<ov::Model> & model,
    const std::map<std::string, std::string> & kv_param_res_names) {
    ov::pass::MakeStateful::ParamResPairs pairs;
    const auto & params = model->get_parameters();
    const auto & results = model->get_results();

    for (const auto & param_res : kv_param_res_names) {
        const auto & param_name = param_res.first;
        const auto & res_name = param_res.second;

        auto param_it = std::find_if(params.begin(), params.end(), [&](const std::shared_ptr<v0::Parameter> & node) {
            return node->get_friendly_name() == param_name;
        });

        OPENVINO_ASSERT(param_it != params.end(), "The tensor name ", param_name,
                        " is not associated with any of "
                        "Parameters in the network.");

        auto res_it = std::find_if(results.begin(), results.end(), [&](const std::shared_ptr<v0::Result> & node) {
            return node->get_friendly_name() == res_name;
        });

        OPENVINO_ASSERT(res_it != results.end(), "The tensor name ", res_name,
                        " is not associated with any of "
                        "Results in the network.");

        std::shared_ptr<ov::op::v0::Parameter> param = *param_it;
        std::shared_ptr<ov::op::v0::Result> res = *res_it;
        pairs.emplace_back(param, res);
    }
    return pairs;
}

void add_sliced_mask_stateful(TensorMap & tensor_map, bool imrope) {
    auto create_sliced_mask = [&](const std::string & mask_name, const std::string & sliced_name) {
        if ((tensor_map.find(mask_name) != tensor_map.end()) &&
            (tensor_map.find("token_len_per_seq") != tensor_map.end()) &&
            (tensor_map.find("inp_pos") != tensor_map.end())) {
            auto token_len_per_seq = tensor_map.at("token_len_per_seq").get_node_shared_ptr();
            auto mask = tensor_map.at(mask_name).get_node_shared_ptr();
            std::shared_ptr<ov::Node> mask_sliced = mask;
            auto one = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
            auto zero = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
            auto three = ov::op::v0::Constant::create(ov::element::i64, {1}, {3});
            auto neg_one = ov::op::v0::Constant::create(ov::element::i64, {1}, {-1});

            auto step = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
            auto axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {-1});

            auto inp_pos = tensor_map.at("inp_pos").get_node_shared_ptr();
            // IMROPE's fourth position plane is zero for text; use the token's first plane.
            ov::Output<ov::Node> last_index = neg_one;
            if (imrope) {
                last_index = std::make_shared<ov::op::v1::Add>(token_len_per_seq, neg_one);
            }
            auto last_inp_pos = std::make_shared<ov::op::v8::Gather>(inp_pos, last_index, three);
            auto last_inp_pos_1d = std::make_shared<ov::op::v1::Reshape>(
                last_inp_pos, ov::op::v0::Constant::create(ov::element::i64, {1}, {1}), false);
            auto last_inp_pos_cvt = std::make_shared<ov::op::v0::Convert>(last_inp_pos_1d, ov::element::i64);
            auto last_inp_pos_inc = std::make_shared<ov::op::v1::Add>(last_inp_pos_cvt, one);

            mask_sliced = std::make_shared<ov::op::v8::Slice>(mask, zero, last_inp_pos_inc, step, axes);
            mask_sliced = std::make_shared<ov::op::v0::Convert>(mask_sliced, ov::element::f16);
            mask_sliced->set_friendly_name(sliced_name);

            tensor_map.insert({sliced_name, mask_sliced->output(0)});
        }
    };

    create_sliced_mask("self_kq_mask", "KQ_mask_sliced");
    create_sliced_mask("KQ_mask", "KQ_mask_sliced");
    create_sliced_mask("self_kq_mask_swa", "KQ_mask_swa_sliced");
}

// Rebuild the sliding-window mask from absolute positions.
// ggml caps self_kq_mask_swa at the size of its own SWA cache, but the stateful KV state is
// Concat-appended and grows without bound, so past that cap the two disagree on length and the
// mask add fails. A pure-Concat state is ordered by position, so positions can rebuild the mask.
// swa_window holds the real n_swa, read back from the ggml mask in ggml-decoder.cpp.
// No-op when the graph has no SWA mask, or when the window could not be read back.
void add_position_mask_stateful_swa(TensorMap & tensor_map) {
    if (tensor_map.find("self_kq_mask_swa") == tensor_map.end() || tensor_map.find("inp_pos") == tensor_map.end() ||
        tensor_map.find("swa_window") == tensor_map.end()) {
        return;
    }

    auto inp_pos = tensor_map.at("inp_pos").get_node_shared_ptr();

    auto zero_i64 = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
    auto one_i64 = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
    auto three = ov::op::v0::Constant::create(ov::element::i64, {1}, {3});
    auto neg_one = ov::op::v0::Constant::create(ov::element::i64, {1}, {-1});

    auto query_pos = std::make_shared<ov::op::v0::Convert>(inp_pos, ov::element::i64);
    auto query_pos_1d = std::make_shared<ov::op::v1::Reshape>(
        query_pos, ov::op::v0::Constant::create(ov::element::i64, {1}, {-1}), false);

    auto last_pos = std::make_shared<ov::op::v8::Gather>(inp_pos, neg_one, three);
    auto last_pos_1d = std::make_shared<ov::op::v1::Reshape>(last_pos, one_i64, false);
    auto last_pos_cvt = std::make_shared<ov::op::v0::Convert>(last_pos_1d, ov::element::i64);
    auto total_len = std::make_shared<ov::op::v1::Add>(last_pos_cvt, one_i64);
    auto total_len_scalar = std::make_shared<ov::op::v0::Squeeze>(total_len);

    auto cached_pos = std::make_shared<ov::op::v4::Range>(
        ov::op::v0::Constant::create(ov::element::i64, {}, {0}), total_len_scalar,
        ov::op::v0::Constant::create(ov::element::i64, {}, {1}), ov::element::i64);

    auto query_col = std::make_shared<ov::op::v1::Reshape>(
        query_pos_1d, ov::op::v0::Constant::create(ov::element::i64, {2}, {-1, 1}), false);
    auto cached_row = std::make_shared<ov::op::v1::Reshape>(
        cached_pos, ov::op::v0::Constant::create(ov::element::i64, {2}, {1, -1}), false);
    auto diff = std::make_shared<ov::op::v1::Subtract>(query_col, cached_row);

    auto swa_window = tensor_map.at("swa_window").get_node_shared_ptr();
    auto window = std::make_shared<ov::op::v0::Convert>(swa_window, ov::element::i64);
    auto causal_ok = std::make_shared<ov::op::v1::GreaterEqual>(diff, zero_i64);
    auto window_ok = std::make_shared<ov::op::v1::Less>(diff, window);
    auto keep = std::make_shared<ov::op::v1::LogicalAnd>(causal_ok, window_ok);

    auto zero_f = ov::op::v0::Constant::create(ov::element::f32, {}, {0.0f});
    auto neg_inf_f = ov::op::v0::Constant::create(ov::element::f32, {}, {-std::numeric_limits<float>::infinity()});
    std::shared_ptr<ov::Node> mask = std::make_shared<ov::op::v1::Select>(keep, zero_f, neg_inf_f);

    auto batch_axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
    mask = std::make_shared<ov::op::v0::Unsqueeze>(mask, batch_axis);
    mask = std::make_shared<ov::op::v0::Unsqueeze>(mask, batch_axis);
    mask = std::make_shared<ov::op::v0::Convert>(mask, ov::element::f16);
    mask->set_friendly_name("KQ_mask_swa_sliced");

    tensor_map["KQ_mask_swa_sliced"] = mask->output(0);
}

// Create common patterns
void preprocess(TensorMap & tensor_map, GgmlDecoder & ggml_model_decoder) {
    if (ggml_model_decoder.is_stateful()) {
        add_sliced_mask_stateful(tensor_map, ggml_model_decoder.get_rope_params()[2] == GGML_ROPE_TYPE_IMROPE);
        add_position_mask_stateful_swa(tensor_map);
    }
}

}  // namespace

TranslateSession::TranslateSession(const frontend::InputModel::Ptr & input_model,
                                   const std::unordered_map<std::string, CreatorFunction> & translator_map,
                                   bool naive) :
    m_input_model(input_model),
    m_translator_map(translator_map),
    m_ov_model(nullptr),
    m_naive(naive) {}

std::shared_ptr<Model> TranslateSession::get_converted_model() {
    if (m_ov_model) {
        return m_ov_model;
    }
    m_ov_model = translate_graph(m_input_model);
    return m_ov_model;
}

std::shared_ptr<Model> TranslateSession::translate_graph(const frontend::InputModel::Ptr & input_model) {
    ov::ParameterVector params;
    ov::ResultVector results;
    auto tensor_map = std::make_shared<TensorMap>();
    std::shared_ptr<Model> resulting_model;

    const auto & ggml_model = ov::as_type_ptr<InputModel>(input_model);
    std::shared_ptr<GgmlDecoder> ggml_model_decoder = ggml_model->get_model_decoder();

    for (const auto & it : ggml_model_decoder->get_model_inputs()) {
        auto param_node = create_parameter(it.first, it.second);
        params.push_back(param_node);
        (*tensor_map)[it.first] = param_node;
    }

    for (const auto & it : ggml_model_decoder->get_model_extra_inputs()) {
        auto source = tensor_map->find(it.second.shape_source);
        if (!it.second.shape_source.empty() && source != tensor_map->end()) {
            auto dim = std::make_shared<v8::Gather>(std::make_shared<v3::ShapeOf>(source->second, it.second.type),
                                                    v0::Constant::create(element::i64, {1}, {it.second.shape_axis}),
                                                    v0::Constant::create(element::i64, {}, {0}));
            dim->set_friendly_name(it.first);
            (*tensor_map)[it.first] = dim;
            continue;
        }
        auto input_node = create_extra_input(it.first, it.second);
        if (it.second.is_parameter) {
            params.push_back(ov::as_type_ptr<ov::op::v0::Parameter>(input_node));
        }
        (*tensor_map)[it.first] = input_node;
    }

    for (const auto & it : ggml_model_decoder->get_model_weights()) {
        (*tensor_map)[it.first] = it.second;
    }

    if (tensor_map->count("sampling_rows")) {
        // Match ComputeParams::sampling_rows ordering without one Parameter per sampling branch.
        std::set<std::string> names;
        ggml_model_decoder->visit_subgraph([&](const std::shared_ptr<GgmlDecoder> & decoder, int node_idx) {
            if (decoder->get_op_type(node_idx) == "GGML_OP_VIEW" && decoder->get_op_case(node_idx) == 3) {
                names.insert("sampling_row_" + decoder->get_op_name(node_idx));
            }
        });
        int64_t index = 0;
        for (const auto & name : names) {
            (*tensor_map)[name] = std::make_shared<v8::Gather>(tensor_map->at("sampling_rows"),
                v0::Constant::create(element::i64, {1}, {index++}),
                v0::Constant::create(element::i64, {}, {0}));
        }
    }

    RecurrentReplayFusion replay_fusion(ggml_model_decoder, tensor_map);
    PagedGdnFusion paged_gdn(ggml_model_decoder, tensor_map);
    auto translate_node = [&](const std::shared_ptr<GgmlDecoder> & decoder, int node_idx) {
        auto operation_type = decoder->get_op_type(node_idx);
        if (operation_type == "GGML_OP_NONE") {
            return ov::OutputVector{};
        }

        const auto & node_output_names = decoder->get_output_names(node_idx);
        if (operation_type == "GGML_OP_VIEW" && decoder->get_op_case(node_idx) == 2 && node_output_names.size() == 1) {
            auto direct_output = tensor_map->find(node_output_names[0]);
            if (direct_output != tensor_map->end()) {
                // GDN publishes its native attention/state outputs under the two GGML VIEW names.
                // Keep those mappings instead of rebuilding slices of a packed temporary.
                return ov::OutputVector{direct_output->second};
            }
        }

        auto it = m_translator_map.find(operation_type);
        FRONT_END_OP_CONVERSION_CHECK(it != m_translator_map.end(), "Translation for operation type ", operation_type,
                                      " is not implemented.");
        NodeContext node_context(decoder, tensor_map, node_idx);
        auto converted_outputs = replay_fusion.translate(node_idx, node_context);
        if (converted_outputs.empty()) {
            converted_outputs = paged_gdn.translate(node_idx, node_context);
        }
        if (converted_outputs.empty()) {
            converted_outputs = it->second(node_context);
        }

        FRONT_END_OP_CONVERSION_CHECK(node_output_names.size() == converted_outputs.size(), "Number of ",
                                      operation_type, " outputs greater than number of converted outputs, which are ",
                                      node_output_names.size(), " and ", converted_outputs.size(), " respectively.");

        for (size_t i = 0; i < node_output_names.size(); ++i) {
            auto output_name = node_output_names[i];
            if (i < converted_outputs.size() && converted_outputs[i].get_node_shared_ptr() != nullptr) {
                (*tensor_map)[output_name] = converted_outputs[i];
            }
        }
        return converted_outputs;
    };

    // To handle cases like this
    // 3: [ 18432,     1,     1,     1] RESHAPE              cache_r_l0 (reshaped)#3
    //     [ 18432,     1,     1,     1]            0: NONE        cache_r_l0
    // 4: [     0,     1,     1,     1] VIEW                 cache_r_l0 (reshaped) (view)#4
    //     [ 18432,     1,     1,     1]            0: RESHAPE     cache_r_l0 (reshaped)#3
    // 5: [     0,     1,     1,     1] SCALE                cache_r_l0 (reshaped) (view) (view)#5
    //     [     0,     1,     1,     1]            0: VIEW        cache_r_l0 (reshaped) (view)#4
    // 6: [     1,     1,     1,     1] VIEW                  (view)#6
    //     [     1,     1,     1,     1]            0: NONE        leaf_5
    // 7: [ 18432,     1,     1,     1] GET_ROWS             conv_states-0#7
    //     [ 18432,     1,     1,     1]            0: RESHAPE     cache_r_l0 (reshaped)#3
    //     [     1,     1,     1,     1]            1: VIEW         (view)#6
    // The scale is in-place which modifies cache_r_l0 (reshaped)#3
    // The translation of scale overwrites cache_r in the tensor_map,
    // but we also need to overwrite the old cache_r_l0 (reshaped)#3
    auto refresh_inplace_aliases = [&](const std::shared_ptr<GgmlDecoder> & decoder, int inplace_node_idx,
                                       const std::string & view_src_name) {
        for (int node_idx = 0; node_idx < inplace_node_idx; node_idx++) {
            if (decoder->is_view_like_alias_of(node_idx, view_src_name)) {
                translate_node(decoder, node_idx);
            }
        }
    };

    auto node_visitor = [&](const std::shared_ptr<GgmlDecoder> & decoder, int node_idx) {
        auto converted_outputs = translate_node(decoder, node_idx);
        if (converted_outputs.empty()) {
            return;
        }
        const auto inplace_src = decoder->get_inplace_op_src(node_idx);
        if (inplace_src.empty()) {
            return;
        }
        if (converted_outputs[0].get_node_shared_ptr() != nullptr) {
            (*tensor_map)[inplace_src] = converted_outputs[0];
        }
        refresh_inplace_aliases(decoder, node_idx, inplace_src);
    };

    if (!m_naive) {
        preprocess(*tensor_map, *ggml_model_decoder);
    }
    ggml_model_decoder->visit_subgraph(node_visitor);

    ov::SinkVector sinks;
    const auto actual_decoder = std::dynamic_pointer_cast<GgmlOvDecoder>(ggml_model_decoder);
    for (const auto & updated : replay_fusion.updated_banks()) (*tensor_map)[updated.first] = updated.second;
    for (const auto & name : ggml_model_decoder->get_model_output_names()) {
        FRONT_END_GENERAL_CHECK(tensor_map->find(name) != tensor_map->end(),
                                "Output name not found in tensor map: ", name);
        if (paged_gdn.inplace_banks().count(name)) {
            continue;
        }
        if (const auto bank = replay_fusion.updated_banks().find(name);
            bank != replay_fusion.updated_banks().end() && actual_decoder &&
            ggml_openvino_buffer_is_remote(actual_decoder->get_model_outputs().at(name))) {
            const auto & update = bank->second;
            // Let the Assign input determine the state type. GPU precision conversion can rewrite
            // declared variable types even when the precision-sensitive input stays in FP32.
            auto variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{
                update.get_partial_shape(), element::dynamic, std::string(replay_cache_state_prefix) + name});
            auto assign = std::make_shared<v6::Assign>(update, variable);
            sinks.push_back(assign);
            continue;
        }
        auto result = std::make_shared<v0::Result>(tensor_map->at(name));
        result->set_friendly_name(name);
        results.push_back(result);
    }

    // Debug-only hook: GGML_OPENVINO_DEBUG_NODE=<name1>,<name2>,... adds extra
    // Result nodes for arbitrary intermediate tensors (looked up by name in
    // tensor_map), on top of the real model outputs above. These debug
    // Results are deliberately NOT added to ggml_decoder's model outputs, so
    // the caller (ov_graph_compute_dynamic in utils.cpp) will not bind them
    // to any ggml tensor buffer -- OpenVINO allocates its own tensor for
    // them. This avoids the risk of reading a ggml buffer that has since
    // been overwritten by a later in-place op (ggml aggressively reuses
    // buffers), which can happen if trying to inspect an intermediate value
    // via GGML_OPENVINO_DEBUG_OUTPUT by hacking it into a real output.
    //
    // tensor_map keys are usually the plain ggml tensor name (e.g. "embd"),
    // but tensors that are recomputed multiple times in the same cgraph
    // (GGML_TENSOR_FLAG_COMPUTE) are disambiguated with a "#<hash>" suffix
    // (e.g. "cache_k_l0#4853", see get_tensor_ov_name()) which is not
    // predictable ahead of time. To keep the env var usable, a requested
    // name is matched either exactly, or as the "name" part before "#" of a
    // suffixed key (first match wins; ambiguous requests should include the
    // full "name#hash" form seen in a previous run's log/dump).
    if (const char * debug_nodes = ggml_openvino_getenv_str("GGML_OPENVINO_DEBUG_NODE")) {
        std::stringstream ss(debug_nodes);
        std::string name;
        while (std::getline(ss, name, ',')) {
            auto it = tensor_map->find(name);
            if (it == tensor_map->end()) {
                it = std::find_if(tensor_map->begin(), tensor_map->end(), [&](const auto & entry) {
                    return entry.first.compare(0, name.size(), name) == 0 && entry.first.size() > name.size() &&
                           entry.first[name.size()] == '#';
                });
            }
            if (it == tensor_map->end()) {
                GGML_LOG_WARN("GGML_OPENVINO_DEBUG_NODE: node '%s' not found in tensor map, skipping\n", name.c_str());
                continue;
            }
            auto result = std::make_shared<v0::Result>(it->second);
            result->set_friendly_name("__debug_" + it->first);
            results.push_back(result);
        }
    }

    ov::ParameterVector used_params;
    for (const auto & param : params) {
        if (!param->output(0).get_target_inputs().empty()) {
            used_params.push_back(param);
        }
    }
    resulting_model = std::make_shared<Model>(results, sinks, used_params);

    apply_transformations(resulting_model);

    // Set WeightlessCacheAttribute on large constants to avoid unnecessary memory copies
    // in the NPUW plugin. Without this attribute, NPUW's LazyTensor constructor
    // (lazy_tensor.cpp, op::Const::Const) will memcpy every constant "in case export
    // occurs", doubling memory usage per compile_model call.
    //
    // The bin_offset field serves as a unique key (not a real file offset) — this is
    // the same convention the GPU plugin uses for non-IR models (see
    // Plugin::set_weightless_cache_attributes in intel_gpu/src/plugin/plugin.cpp).
    // Each constant must have a distinct bin_offset, otherwise GPU's weightless cache
    // import will map multiple constants to the same data.
    //
    // A cached blob is imported with this model as ov::hint::model and its constants are matched by key, so a
    // model must get the same keys in every process, however it is built. Weight nodes are shared between models
    // (the NPU prefill/decode pair, and the whole process through the tensor extras), so a number from this
    // model's counter would depend on which model converted the weight first. Key weights by name instead, above
    // the counter's range.
    //
    // Small constants (< 16 elements) are excluded since they may be introduced by
    // optimization patterns and the overhead is negligible.
    //
    // Note: use shape_size() rather than byte_size()/element_type().size() - GatherMatmul's default
    // bias is a Constant(element::dynamic, Shape{0}), whose element_type().size() is 0 and would
    // divide by zero.
    std::unordered_map<const ov::Node *, size_t> weight_keys;
    for (const auto & [name, weight] : ggml_model_decoder->get_model_weights()) {
        uint64_t name_hash = 0xcbf29ce484222325ULL;
        for (const unsigned char c : name) {
            name_hash = (name_hash ^ c) * 0x100000001b3ULL;
        }
        // A quantized weight is a subgraph: number its constants (data, scales, zero points) in input order.
        size_t index = 0;
        std::vector<const ov::Node *> stack;
        if (weight) {
            // The zero-point correction of the weight (see translate_mulmat) comes after the weight's own constants.
            const auto & info = weight->get_rt_info();
            if (const auto it = info.find(GGML_OV_ZP_CORRECTION); it != info.end()) {
                stack.push_back(it->second.as<std::shared_ptr<ov::Node>>().get());
            }
            stack.push_back(weight.get());
        }
        while (!stack.empty()) {
            const ov::Node * node = stack.back();
            stack.pop_back();
            if (ov::is_type<ov::op::v0::Constant>(node)) {
                const uint64_t key = (name_hash + index++ * 0x9e3779b97f4a7c15ULL) & ((1ULL << 61) - 1);
                weight_keys.emplace(node, static_cast<size_t>((1ULL << 61) | key));
                continue;
            }
            for (size_t i = node->get_input_size(); i-- > 0;) {
                stack.push_back(node->get_input_node_ptr(i));
            }
        }
    }
    size_t offset = 0;
    for (auto & node : resulting_model->get_ordered_ops()) {
        if (auto cnst = ov::as_type_ptr<ov::op::v0::Constant>(node); cnst && ov::shape_size(cnst->get_shape()) >= 16) {
            auto & rt_info = cnst->get_rt_info();
            if (rt_info.find(ov::WeightlessCacheAttribute::get_type_info_static()) == rt_info.end()) {
                const auto weight_key = weight_keys.find(cnst.get());
                rt_info[ov::WeightlessCacheAttribute::get_type_info_static()] = ov::WeightlessCacheAttribute(
                    cnst->get_byte_size(), weight_key != weight_keys.end() ? weight_key->second : offset++,
                    cnst->get_element_type());
            }
        }
    }

    // NPUW folding (NPUW_FOLD=YES) assumes each weight Constant has a single repeated-block consumer (partitioning.cpp).
    // Unshare multi-consumer weight subgraphs with zero-copy Constant aliases and preserve WeightlessCacheAttribute for compiled_model.cpp.
    if (ggml_openvino_is_npu()) {
        std::unordered_map<const ov::Node *, bool> is_const_only;
        std::unordered_map<const ov::Node *, bool> has_large_const;
        for (const auto & node : resulting_model->get_ordered_ops()) {
            if (auto cnst = ov::as_type_ptr<ov::op::v0::Constant>(node)) {
                is_const_only[node.get()] = true;
                has_large_const[node.get()] = ov::shape_size(cnst->get_shape()) >= 16;
            } else if (ov::op::util::is_parameter(node) || ov::op::util::is_output(node) ||
                       ov::op::util::is_sink(node) || node->get_input_size() == 0) {
                is_const_only[node.get()] = false;
                has_large_const[node.get()] = false;
            } else {
                bool all_const = true;
                bool any_large = false;
                for (size_t i = 0; i < node->get_input_size(); ++i) {
                    const ov::Node * src = node->get_input_node_ptr(i);
                    auto it_c = is_const_only.find(src);
                    if (it_c == is_const_only.end() || !it_c->second) {
                        all_const = false;
                        break;
                    }
                    auto it_l = has_large_const.find(src);
                    if (it_l != has_large_const.end() && it_l->second) {
                        any_large = true;
                    }
                }
                is_const_only[node.get()] = all_const;
                has_large_const[node.get()] = all_const && any_large;
            }
        }

        auto subgraph_has_multi_consumer = [&](const std::shared_ptr<ov::Node> & root) -> bool {
            std::unordered_set<const ov::Node *> visited;
            std::vector<const ov::Node *> stack{root.get()};
            while (!stack.empty()) {
                const ov::Node * cur = stack.back();
                stack.pop_back();
                if (!visited.insert(cur).second) {
                    continue;
                }
                for (size_t o = 0; o < cur->get_output_size(); ++o) {
                    if (cur->get_output_target_inputs(o).size() > 1) {
                        return true;
                    }
                }
                for (size_t i = 0; i < cur->get_input_size(); ++i) {
                    stack.push_back(cur->get_input_node_ptr(i));
                }
            }
            return false;
        };

        std::unordered_set<const ov::Node *> claimed_roots;
        size_t clone_counter = 0;
        size_t unshared_edges = 0;

        auto clone_weight_subgraph = [&](const std::shared_ptr<ov::Node> & root, size_t cid) {
            std::unordered_map<const ov::Node *, std::shared_ptr<ov::Node>> memo;
            const std::string suffix = "__ovloop" + std::to_string(cid);
            std::function<std::shared_ptr<ov::Node>(const std::shared_ptr<ov::Node> &)> clone_rec =
                [&](const std::shared_ptr<ov::Node> & n) -> std::shared_ptr<ov::Node> {
                auto it = memo.find(n.get());
                if (it != memo.end()) {
                    return it->second;
                }
                std::shared_ptr<ov::Node> cloned;
                if (auto cnst = ov::as_type_ptr<ov::op::v0::Constant>(n)) {
                    std::shared_ptr<ov::op::v0::Constant> cloned_c;
                    if (ov::shape_size(cnst->get_shape()) >= 16) {
                        cloned_c = std::make_shared<ov::op::v0::Constant>(
                            cnst->get_element_type(), cnst->get_shape(), cnst->get_data_ptr(),
                            std::static_pointer_cast<void>(cnst));
                    } else {
                        cloned_c = std::make_shared<ov::op::v0::Constant>(*cnst);
                    }
                    cloned = cloned_c;
                } else {
                    ov::OutputVector new_inputs;
                    new_inputs.reserve(n->get_input_size());
                    for (size_t i = 0; i < n->get_input_size(); ++i) {
                        auto src_out = n->input(i).get_source_output();
                        auto cloned_src = clone_rec(src_out.get_node_shared_ptr());
                        new_inputs.push_back(cloned_src->output(src_out.get_index()));
                    }
                    cloned = n->clone_with_new_inputs(new_inputs);
                }
                cloned->set_friendly_name(n->get_friendly_name() + suffix);
                cloned->get_rt_info() = n->get_rt_info();
                memo[n.get()] = cloned;
                return cloned;
            };
            return clone_rec(root);
        };

        for (const auto & consumer : resulting_model->get_ordered_ops()) {
            if (is_const_only[consumer.get()]) {
                continue;
            }
            for (size_t i = 0; i < consumer->get_input_size(); ++i) {
                auto input_desc = consumer->input(i);
                auto src_out = input_desc.get_source_output();
                auto src_node = src_out.get_node_shared_ptr();
                if (!is_const_only[src_node.get()] || !has_large_const[src_node.get()]) {
                    continue;
                }
                if (!subgraph_has_multi_consumer(src_node) && claimed_roots.insert(src_node.get()).second) {
                    continue;
                }
                auto cloned_root = clone_weight_subgraph(src_node, ++clone_counter);
                input_desc.replace_source_output(cloned_root->output(src_out.get_index()));
                unshared_edges++;
            }
        }
        if (unshared_edges > 0) {
            GGML_LOG_INFO("ggml-openvino: unshared %zu looped/shared weight edges for NPUW folding\n", unshared_edges);
            resulting_model->validate_nodes_and_infer_types();
        }
    }
    return resulting_model;
}

std::shared_ptr<Model> TranslateSession::apply_transformations(std::shared_ptr<Model> model) {
    auto ggml_model_decoder = ov::as_type_ptr<InputModel>(m_input_model)->get_model_decoder();
    {
        ov::pass::Manager manager;
        manager.set_per_pass_validation(true);
        const auto traits = pipeline::analyze_graph(*ggml_model_decoder);
        ov::pass::MakeStateful::ParamResPairs kv_param_res_pairs;
        if (traits.is_stateful) {
            kv_param_res_pairs = get_kv_param_res_pairs(model, ggml_model_decoder->get_kv_param_res_names());
        }
        pipeline::register_common_passes(manager, traits);
        pipeline::register_device_passes(manager, traits);
        pipeline::register_execution_passes(manager, traits, kv_param_res_pairs);
        manager.run_passes(model);
        if (ggml_model_decoder->is_stateful()) {
            ov::preprocess::PrePostProcessor ppp(model);
            for (size_t i = 0; i < model->get_output_size(); i++) {
                auto model_output_shape = model->output(i).get_partial_shape();
                if (model_output_shape.rank().is_static() && model_output_shape.rank().get_length() == 3) {
                    ppp.output(i).postprocess().custom([](const ov::Output<ov::Node>& node) {
                        auto axes = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, {0});
                        return std::make_shared<ov::op::v0::Unsqueeze>(node, axes);
                    });
                }
            }
            model = ppp.build();
        }
    }
    return model;
}

}  // namespace ggml
}  // namespace frontend
}  // namespace ov
