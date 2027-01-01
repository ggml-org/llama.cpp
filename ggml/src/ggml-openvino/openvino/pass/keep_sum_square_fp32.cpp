#include "keep_sum_square_fp32.h"

#include <algorithm>
#include <map>
#include <openvino/core/type/element_type.hpp>
#include <openvino/core/visibility.hpp>
#include <openvino/op/add.hpp>
#include <openvino/op/broadcast.hpp>
#include <openvino/op/concat.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/convert.hpp>
#include <openvino/op/divide.hpp>
#include <openvino/op/multiply.hpp>
#include <openvino/op/reduce_mean.hpp>
#include <openvino/op/reduce_sum.hpp>
#include <openvino/op/reshape.hpp>
#include <openvino/op/result.hpp>
#include <openvino/op/slice.hpp>
#include <openvino/op/sqrt.hpp>
#include <openvino/op/squeeze.hpp>
#include <openvino/op/tile.hpp>
#include <openvino/op/transpose.hpp>
#include <openvino/op/unsqueeze.hpp>
#include <openvino/op/util/gather_base.hpp>
#include <openvino/op/util/pad_base.hpp>
#include <openvino/pass/pattern/op/wrap_type.hpp>
#include <unordered_set>
#include <vector>

#ifdef OPENVINO_STATIC_LIBRARY
#    define TRANSFORMATIONS_API
#else
#    ifdef IMPLEMENT_OPENVINO_API
#        define TRANSFORMATIONS_API OPENVINO_CORE_EXPORTS
#    else
#        define TRANSFORMATIONS_API OPENVINO_CORE_IMPORTS
#    endif  // IMPLEMENT_OPENVINO_API
#endif      // OPENVINO_STATIC_LIBRARY

namespace ov {
// from transformations/rt_info/disable_precision_conversion.hpp, which the OpenVINO runtime package does not ship
TRANSFORMATIONS_API void disable_conversion(const std::shared_ptr<Node> & node, const element::Type & to);
}  // namespace ov

namespace ov {
namespace frontend {
namespace ggml {
namespace pass {

namespace {
// the only consumer of node's output 0, or nullptr
std::shared_ptr<ov::Node> single_consumer(const std::shared_ptr<ov::Node> & node) {
    const auto targets = node->output(0).get_target_inputs();
    return targets.size() == 1 ? targets.begin()->get_node()->shared_from_this() : nullptr;
}

bool is_scalar_constant(const ov::Output<ov::Node> & output) {
    auto constant = ov::as_type_ptr<ov::op::v0::Constant>(output.get_node_shared_ptr());
    return constant && ov::shape_size(constant->get_shape()) == 1;
}

// Marks the island to stay in f32 and puts a no-op Convert on every edge into or out of it.
// MarkSugraphsToKeepInMixedPrecision spreads the mark through elementwise/reshape/slice/concat ops in both
// directions and stops at a Convert. Without the Converts it reaches most of the graph, which then runs in
// f32 with a Reorder at every boundary and makes decode slow.
void keep_island_in_fp32(const std::vector<std::shared_ptr<ov::Node>> & island) {
    std::unordered_set<const ov::Node *> members;
    for (const auto & node : island) {
        members.insert(node.get());
        ov::disable_conversion(node, ov::element::f16);
    }

    std::map<ov::Output<ov::Node>, std::shared_ptr<ov::Node>> converts_in;
    for (const auto & node : island) {
        for (auto input : node->inputs()) {
            const auto source = input.get_source_output();
            const auto * producer = source.get_node();
            if (members.count(producer) || !source.get_element_type().is_real() ||
                ov::is_type<ov::op::v0::Constant>(producer) || ov::is_type<ov::op::v0::Convert>(producer)) {
                continue;
            }
            auto & convert = converts_in[source];
            if (!convert) {
                convert = std::make_shared<ov::op::v0::Convert>(source, source.get_element_type());
            }
            input.replace_source_output(convert);
        }
    }

    for (const auto & node : island) {
        for (const auto & output : node->outputs()) {
            std::shared_ptr<ov::Node> convert;
            for (auto target : output.get_target_inputs()) {
                const auto * consumer = target.get_node();
                if (members.count(consumer) || ov::is_type<ov::op::v0::Convert>(consumer)) {
                    continue;
                }
                if (!convert) {
                    convert = std::make_shared<ov::op::v0::Convert>(output, output.get_element_type());
                }
                target.replace_source_output(convert);
            }
        }
    }
}

// true when node is x * (c / Sqrt(ReduceMean(x * x) + eps)), the RMS_NORM translation
bool is_rms_norm_of(const std::shared_ptr<ov::Node> & node, const ov::Output<ov::Node> & x) {
    if (!ov::is_type<ov::op::v1::Multiply>(node)) {
        return false;
    }
    for (size_t i = 0; i < 2; ++i) {
        if (node->input_value(i) != x) {
            continue;
        }
        auto div = ov::as_type_ptr<ov::op::v1::Divide>(node->get_input_node_shared_ptr(1 - i));
        auto sqrt = div ? ov::as_type_ptr<ov::op::v0::Sqrt>(div->get_input_node_shared_ptr(1)) : nullptr;
        auto add = sqrt ? ov::as_type_ptr<ov::op::v1::Add>(sqrt->get_input_node_shared_ptr(0)) : nullptr;
        auto mean = add ? ov::as_type_ptr<ov::op::v1::ReduceMean>(add->get_input_node_shared_ptr(0)) : nullptr;
        auto square = mean ? ov::as_type_ptr<ov::op::v1::Multiply>(mean->get_input_node_shared_ptr(0)) : nullptr;
        if (square && square->input_value(0) == x && square->input_value(1) == x) {
            return true;
        }
    }
    return false;
}

// rms_norm(x) * w
bool is_post_norm(const std::shared_ptr<ov::Node> & node) {
    if (!ov::is_type<ov::op::v1::Multiply>(node)) {
        return false;
    }
    for (size_t i = 0; i < 2; ++i) {
        auto norm = node->get_input_node_shared_ptr(i);
        if (ov::is_type<ov::op::v1::Multiply>(norm) &&
            (is_rms_norm_of(norm, norm->input_value(0)) || is_rms_norm_of(norm, norm->input_value(1)))) {
            return true;
        }
    }
    return false;
}
}  // namespace

bool GatherResidualAddends::run_on_model(const std::shared_ptr<ov::Model> & model) {
    std::unordered_set<const ov::Node *> residuals;
    bool changed = false;
    for (const auto & node : model->get_ordered_ops()) {
        if (!ov::is_type<ov::op::v1::Add>(node) ||
            !(is_post_norm(node->get_input_node_shared_ptr(0)) || is_post_norm(node->get_input_node_shared_ptr(1)))) {
            continue;
        }
        residuals.insert(node.get());
        for (size_t i = 0; i < 2; ++i) {
            // output rows gathered from the previous residual (get_rows on the last layer)
            std::vector<std::shared_ptr<ov::Node>> path;
            auto src = node->get_input_node_shared_ptr(i);
            while (ov::is_type<ov::op::util::GatherBase>(src) || ov::is_type<ov::op::v1::Reshape>(src) ||
                   ov::is_type<ov::op::v0::Squeeze>(src) || ov::is_type<ov::op::v0::Unsqueeze>(src)) {
                path.push_back(src);
                src = src->get_input_node_shared_ptr(0);
            }
            if (path.empty() || !residuals.count(src.get()) ||
                src->get_input_partial_shape(0) != src->get_output_partial_shape(0) ||
                src->get_input_partial_shape(1) != src->get_output_partial_shape(0)) {
                continue;
            }
            // gather both addends and add them after, so the residual is an Add again and the GPU plugin's
            // Gemma 3 pattern RMS(Add(Add, RMS)) keeps the last layer in f32
            ov::OutputVector rows;
            for (const auto & addend : src->input_values()) {
                ov::Output<ov::Node> cur = addend;
                for (auto it = path.rbegin(); it != path.rend(); ++it) {
                    auto inputs = (*it)->input_values();
                    inputs[0] = cur;
                    auto clone = (*it)->clone_with_new_inputs(inputs);
                    if (ov::is_type<ov::op::util::GatherBase>(clone)) {
                        ov::disable_conversion(clone, ov::element::f16);
                    }
                    cur = clone;
                }
                rows.push_back(cur);
            }
            node->input(i).replace_source_output(std::make_shared<ov::op::v1::Add>(rows[0], rows[1]));
            changed = true;
        }
    }
    return changed;
}

bool KeepTokenIdsFP32::run_on_model(const std::shared_ptr<ov::Model> & model) {
    const auto moves_data = [](const ov::Node * node) {
        return ov::is_type<ov::op::v1::Reshape>(node) || ov::is_type<ov::op::v0::Concat>(node) ||
               ov::is_type<ov::op::util::PadBase>(node) || ov::is_type<ov::op::v8::Slice>(node) ||
               ov::is_type<ov::op::v1::Transpose>(node) || ov::is_type<ov::op::v0::Squeeze>(node) ||
               ov::is_type<ov::op::v0::Unsqueeze>(node);
    };

    bool reaches_result = false;
    std::vector<std::shared_ptr<ov::Node>> island;
    std::unordered_set<const ov::Node *> seen;
    for (const auto & node : model->get_ordered_ops()) {
        if (!ov::is_type<ov::op::v0::Convert>(node) || !node->get_input_element_type(0).is_integral_number() ||
            node->get_output_element_type(0) != ov::element::f32) {
            continue;
        }
        std::vector<std::shared_ptr<ov::Node>> path{node};
        bool is_output = false;
        for (size_t i = 0; i < path.size(); ++i) {
            for (const auto & target : path[i]->output(0).get_target_inputs()) {
                const auto * consumer = target.get_node();
                const bool is_result = ov::is_type<ov::op::v0::Result>(consumer);
                is_output |= is_result;
                if ((is_result || moves_data(consumer)) &&
                    std::find(path.begin(), path.end(), consumer->shared_from_this()) == path.end()) {
                    path.push_back(target.get_node()->shared_from_this());
                }
            }
        }
        if (!is_output) {
            continue;
        }
        reaches_result = true;
        for (const auto & member : path) {
            if (seen.insert(member.get()).second) {
                island.push_back(member);
            }
        }
    }
    if (reaches_result) {
        keep_island_in_fp32(island);
    }
    return reaches_result;
}

KeepSumSquareFP32::KeepSumSquareFP32() {
    auto square = ov::pass::pattern::wrap_type<ov::op::v1::Multiply>();
    auto pattern = ov::pass::pattern::wrap_type<ov::op::v1::ReduceSum>({square, ov::pass::pattern::any_input()});

    const auto callback = [=](ov::pass::pattern::Matcher & m) {
        auto sum = m.get_match_root();
        auto square_node = m.get_pattern_value_map().at(square).get_node_shared_ptr();
        if (square_node->input_value(0) != square_node->input_value(1)) {
            return false;
        }
        std::vector<std::shared_ptr<ov::Node>> island{square_node, sum};

        // optional ggml_scale (e.g. 1/(n-1) in a std), then Sqrt brings the result back into f16 range
        auto next = single_consumer(sum);
        if (ov::is_type<ov::op::v1::Multiply>(next) &&
            (is_scalar_constant(next->input_value(0)) || is_scalar_constant(next->input_value(1)))) {
            island.push_back(next);
            next = single_consumer(next);
        }
        if (ov::is_type<ov::op::v0::Sqrt>(next)) {
            island.push_back(next);

            // a * s / ||x|| (Gemma 3n altup magnitude matching): a * s overflows f16 before the Divide
            std::vector<std::shared_ptr<ov::Node>> norms{next};
            for (size_t i = 0; i < norms.size(); ++i) {
                for (const auto & target : norms[i]->output(0).get_target_inputs()) {
                    auto consumer = target.get_node()->shared_from_this();
                    if (ov::is_type<ov::op::v0::Tile>(consumer) || ov::is_type<ov::op::v3::Broadcast>(consumer)) {
                        norms.push_back(consumer);
                    } else if (ov::is_type<ov::op::v1::Divide>(consumer) && target.get_index() == 1) {
                        island.push_back(consumer);
                        auto numerator = consumer->get_input_node_shared_ptr(0);
                        if (ov::is_type<ov::op::v1::Multiply>(numerator)) {
                            island.push_back(numerator);
                        }
                    }
                }
            }
        }

        keep_island_in_fp32(island);
        return true;
    };

    register_matcher(std::make_shared<ov::pass::pattern::Matcher>(pattern, "ov::frontend::ggml::pass::KeepSumSquareFP32"),
                     callback);
}

}  // namespace pass
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
