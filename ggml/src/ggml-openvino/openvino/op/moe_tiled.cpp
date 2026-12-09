#include "../node_context.h"
#include "../op_table.h"
#include "../utils.h"
#include "ggml-openvino/ggml-openvino-extra.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <openvino/op/ops.hpp>
#include <optional>
#include <vector>

namespace ov {
namespace frontend {
namespace ggml {
namespace op {

namespace {

ov::Output<ov::Node> const_i32(const std::vector<int32_t> & values) {
    return ov::op::v0::Constant::create(ov::element::i32, ov::Shape{values.size()}, values);
}

ov::Output<ov::Node> const_i32_scalar(int32_t value) {
    return ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {value});
}

// Expert weights as [n_expert, rows, cols] in the type of the activations
ov::Output<ov::Node> expert_weights_3d(ov::Output<ov::Node> weights,
                                       int64_t n_expert,
                                       const ov::element::Type & type) {
    const auto rank = weights.get_partial_shape().rank();
    FRONT_END_OP_CONVERSION_CHECK(rank.is_static(), "Expected static rank for MoE expert weights");
    if (rank.get_length() == 4) {
        const auto shape = weights.get_partial_shape();
        FRONT_END_OP_CONVERSION_CHECK(shape.is_static(), "Expected static shape for MoE expert weights");
        weights = std::make_shared<ov::op::v1::Reshape>(
            weights,
            const_i32({static_cast<int32_t>(n_expert), static_cast<int32_t>(shape[2].get_length()),
                       static_cast<int32_t>(shape[3].get_length())}),
            false);
    }
    if (weights.get_element_type() != type) {
        weights = std::make_shared<ov::op::v0::Convert>(weights, type);
    }
    return weights;
}

// A weight chain (constants and their dequantization) rebuilt on the routed experts only.
// axis is the expert axis of out, -1 if there is none (e.g. a scalar zero point).
struct routed_weight {
    ov::Output<ov::Node> out;
    int64_t axis;
};

// Gathers the routed experts out of the expert weight chains before their dequantization.
// Weights are gathered as 2D [E * M, last] on the rows of the K experts, the scales on the expert axis.
class routed_weight_gather {
public:
    routed_weight_gather(int64_t n_expert, int64_t k, ov::Output<ov::Node> ids) :
        n_expert(n_expert),
        k(k),
        ids(std::move(ids)) {}

    std::optional<routed_weight> gather(const ov::Output<ov::Node> & value) {
        const auto node = value.get_node_shared_ptr();
        const auto & shape = value.get_partial_shape();
        if (!shape.is_static()) {
            return std::nullopt;
        }
        if (ov::is_type<ov::op::v0::Constant>(node)) {
            return gather_constant(value, shape.to_shape());
        }
        if (ov::is_type<ov::op::v0::Convert>(node)) {
            auto in = gather(node->input_value(0));
            if (!in) {
                return std::nullopt;
            }
            if (in->axis < 0) {
                return routed_weight{value, -1};
            }
            return routed_weight{std::make_shared<ov::op::v0::Convert>(in->out, value.get_element_type()), in->axis};
        }
        if (ov::is_type<ov::op::v1::Reshape>(node)) {
            if (!ov::is_type<ov::op::v0::Constant>(node->input_value(1).get_node())) {
                return std::nullopt;
            }
            auto in = gather(node->input_value(0));
            if (!in) {
                return std::nullopt;
            }
            if (in->axis < 0) {
                return routed_weight{value, -1};
            }
            // the expert axis must stay one axis, with only unit axes before it
            const auto out_shape = shape.to_shape();
            const auto in_shape = node->input_value(0).get_shape();
            const auto p = expert_axis(out_shape);
            if (p < 0 || leading(out_shape, p) != leading(in_shape, in->axis)) {
                return std::nullopt;
            }
            std::vector<int64_t> pattern(out_shape.begin(), out_shape.end());
            pattern[p] = k;
            return routed_weight{std::make_shared<ov::op::v1::Reshape>(in->out, const_i64(pattern), false), p};
        }
        if (ov::is_type<ov::op::v1::Multiply>(node) || ov::is_type<ov::op::v1::Subtract>(node) ||
            ov::is_type<ov::op::v1::Add>(node)) {
            const auto rank = static_cast<int64_t>(shape.size());
            int64_t axis = -1;
            ov::OutputVector inputs;
            for (const auto & input : node->input_values()) {
                auto in = gather(input);
                if (!in) {
                    return std::nullopt;
                }
                if (in->axis >= 0) {
                    // NumPy broadcast aligns the trailing axes
                    const int64_t a = in->axis + rank - static_cast<int64_t>(input.get_partial_shape().size());
                    if (axis >= 0 && a != axis) {
                        return std::nullopt;
                    }
                    axis = a;
                }
                inputs.push_back(in->out);
            }
            if (axis < 0) {
                return routed_weight{value, -1};
            }
            return routed_weight{node->clone_with_new_inputs(inputs)->output(value.get_index()), axis};
        }
        return std::nullopt;
    }

private:
    int64_t n_expert;
    int64_t k;
    ov::Output<ov::Node> ids;
    // row indices of the routed experts in a [E * M, last] weight, per M
    std::map<int64_t, ov::Output<ov::Node>> rows_of;

    static ov::Output<ov::Node> const_i64(const std::vector<int64_t> & values) {
        return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{values.size()}, values);
    }

    // The one axis of length E, -1 if there is none or more than one
    int64_t expert_axis(const ov::Shape & shape) const {
        int64_t axis = -1;
        for (size_t i = 0; i < shape.size(); ++i) {
            if (static_cast<int64_t>(shape[i]) == n_expert) {
                if (axis >= 0) {
                    return -1;
                }
                axis = static_cast<int64_t>(i);
            }
        }
        return axis;
    }

    static size_t leading(const ov::Shape & shape, int64_t axis) {
        return std::accumulate(shape.begin(), shape.begin() + axis, size_t{1}, std::multiplies<size_t>());
    }

    std::optional<routed_weight> gather_constant(const ov::Output<ov::Node> & value, const ov::Shape & shape) {
        const bool has_experts =
            std::any_of(shape.begin(), shape.end(), [&](size_t d) { return static_cast<int64_t>(d) == n_expert; });
        if (!has_experts) {
            return routed_weight{value, -1};  // e.g. a scalar zero point, broadcast to all experts
        }
        const int64_t axis = expert_axis(shape);
        const int64_t rank = static_cast<int64_t>(shape.size());
        if (axis < 0 || axis == rank - 1 || leading(shape, axis) != 1) {
            return std::nullopt;
        }
        const int64_t last = static_cast<int64_t>(shape.back());
        if (last == 1) {
            // scales ([E, rows, 1] or [E, rows, groups, 1]): gather on the expert axis (a 2D gather is slower)
            auto gathered = std::make_shared<ov::op::v8::Gather>(value, ids, const_i64({axis}));
            return routed_weight{gathered, axis};
        }
        // [.., E, d.., last] -> [E * M, last], M = the product of the axes between the experts and the last one
        int64_t m = 1;
        for (int64_t i = axis + 1; i < rank - 1; ++i) {
            m *= static_cast<int64_t>(shape[i]);
        }
        auto flat = std::make_shared<ov::op::v1::Reshape>(value, const_i64({n_expert * m, last}), false);
        auto gathered = std::make_shared<ov::op::v8::Gather>(flat, rows(m), const_i64({0}));
        std::vector<int64_t> pattern(shape.begin(), shape.end());
        pattern[axis] = k;
        return routed_weight{std::make_shared<ov::op::v1::Reshape>(gathered, const_i64(pattern), false), axis};
    }

    // ids [K] -> [K * M]: ids[i] * M + j
    ov::Output<ov::Node> rows(int64_t m) {
        auto it = rows_of.find(m);
        if (it != rows_of.end()) {
            return it->second;
        }
        ov::Output<ov::Node> result = ids;
        if (m > 1) {
            std::vector<int32_t> range(static_cast<size_t>(m));
            std::iota(range.begin(), range.end(), 0);
            auto starts = std::make_shared<ov::op::v1::Multiply>(
                std::make_shared<ov::op::v1::Reshape>(ids, const_i32({static_cast<int32_t>(k), 1}), false),
                const_i32_scalar(static_cast<int32_t>(m)));
            auto all = std::make_shared<ov::op::v1::Add>(
                starts, ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1, static_cast<size_t>(m)}, range));
            result = std::make_shared<ov::op::v1::Reshape>(all, const_i32({static_cast<int32_t>(k * m)}), false);
        }
        rows_of.emplace(m, result);
        return result;
    }
};

}  // namespace

// The MoE block in the batched form that the NPUW MoE support (intel_npu/src/plugin/npuw/moe*) looks for; the same graph
// optimum-intel exports for Qwen3-30B-A3B. Every expert is computed for every token and the result is weighted by the
// router scores scattered to all experts (0 for a not selected one); NPUW runs only the routed experts.
//
//   router:  probs -> TopK(K) -> [ReduceSum -> Maximum -> Divide] -> ScatterElementsUpdate(zeros, ids, scores)
//            -> Transpose -> Reshape [n_expert, 1, n_tokens] -> Unsqueeze  = scores [n_expert, 1, n_tokens, 1]
//   experts: x -> Tile -> Reshape [n_expert, n_tokens, n_embd] -> MatMul(gate) -> Swish, MatMul(up) -> Multiply
//            -> MatMul(down) -> Reshape [n_expert, 1, n_tokens, n_embd] -> Multiply(scores) -> ReduceSum(axis 0)
//
// Inputs of the node (see GgmlOvDecoder::set_input_output): the two ADD operands, then router probs, x, the gate, up and
// down expert weights, the down MUL_MAT_ID (for the number of used experts) and, for op case 3, the CLAMP of the weights.
OutputVector translate_moe_tiled(const NodeContext & context) {
    const bool normalize = context.get_op_case() == 3;
    num_inputs_check(context, normalize ? 9 : 8, normalize ? 9 : 8);

    auto probs = context.get_input(2);
    auto x = context.get_input(3);
    const auto act_type = x.get_element_type();

    // ggml [n_embd, n_ff, n_expert] and [n_ff, n_embd, n_expert] -> OV [1, n_expert, rows, cols]
    const auto gate_shape = context.get_input_shape(4);
    FRONT_END_OP_CONVERSION_CHECK(gate_shape.rank().is_static() && gate_shape.rank().get_length() == 4 &&
                                      gate_shape.is_static(),
                                  "MoE expert weights need a static 4D shape");
    const int64_t n_expert = gate_shape[1].get_length();
    const int64_t n_embd = gate_shape[3].get_length();
    // down MUL_MAT_ID: ggml [n_embd, n_expert_used, n_tokens] -> OV [1, n_tokens, n_expert_used, n_embd]
    const auto used_shape = context.get_input_shape(7);
    FRONT_END_OP_CONVERSION_CHECK(used_shape[2].is_static(), "MoE needs a static number of used experts");
    const int32_t n_used = static_cast<int32_t>(used_shape[2].get_length());

    ov::Output<ov::Node> x_2d =
        std::make_shared<ov::op::v1::Reshape>(x, const_i32({-1, static_cast<int32_t>(n_embd)}), false);
    ov::Output<ov::Node> probs_2d =
        std::make_shared<ov::op::v1::Reshape>(probs, const_i32({-1, static_cast<int32_t>(n_expert)}), false);

    // Router scores of the used experts: TopK, then optionally normalized to a sum of 1
    auto routed = [&](const ov::Output<ov::Node> & router_probs) {
        auto topk =
            std::make_shared<ov::op::v11::TopK>(router_probs, const_i32_scalar(n_used), 1, ov::op::v11::TopK::Mode::MAX,
                                                ov::op::v11::TopK::SortType::SORT_VALUES, ov::element::i32);
        ov::Output<ov::Node> scores = topk->output(0);
        if (normalize) {
            float clamp_min;
            memcpy(&clamp_min, context.get_input_op_params(8), sizeof(clamp_min));
            auto sum = std::make_shared<ov::op::v1::ReduceSum>(scores, const_i32({1}), true);
            auto denominator = std::make_shared<ov::op::v1::Maximum>(
                sum, ov::op::v0::Constant::create(scores.get_element_type(), ov::Shape{}, {clamp_min}));
            scores = std::make_shared<ov::op::v1::Divide>(scores, denominator);
        }
        return std::make_pair(topk, scores);
    };

    // device-routed, single-token decode: gather the weights of the top-k experts, compute only those:
    //   x -> Tile [K, 1] -> MatMul(Gather(gate)) -> Swish, MatMul(Gather(up)) -> Multiply -> MatMul(Gather(down))
    //   -> Multiply(top-k scores) -> ReduceSum(axis 0)
    if (ggml_openvino_npu_moe_device_routed_enabled() && context.is_static() && !context.is_prefill() &&
        x_2d.get_partial_shape()[0] == 1) {
        auto [topk, scores] = routed(probs_2d);
        auto ids = std::make_shared<ov::op::v1::Reshape>(topk->output(1), const_i32({n_used}), false);
        routed_weight_gather selector(n_expert, n_used, ids);
        auto gather_weights = [&](int index) {
            const auto input = context.get_input(index);
            auto gathered = selector.gather(input);
            FRONT_END_OP_CONVERSION_CHECK(gathered && gathered->axis >= 0,
                                          "GGML_OPENVINO_NPU_MOE_DEVICE_ROUTED: cannot select the routed experts in "
                                          "the weights of ",
                                          context.get_name(), " (", input.get_node_shared_ptr()->get_type_name(),
                                          "); unset it to route the experts on the host");
            return expert_weights_3d(gathered->out, n_used, act_type);
        };
        auto gate_w = gather_weights(4);
        auto up_w = gather_weights(5);
        auto down_w = gather_weights(6);

        auto tiled = std::make_shared<ov::op::v0::Tile>(x_2d, const_i32({n_used, 1}));
        auto expert_in =
            std::make_shared<ov::op::v1::Reshape>(tiled, const_i32({n_used, 1, static_cast<int32_t>(n_embd)}), false);
        auto gate_out = std::make_shared<ov::op::v0::MatMul>(expert_in, gate_w, false, true);
        auto activated = std::make_shared<ov::op::v4::Swish>(gate_out);
        auto up_out = std::make_shared<ov::op::v0::MatMul>(expert_in, up_w, false, true);
        auto merged = std::make_shared<ov::op::v1::Multiply>(activated, up_out);
        auto down_out = std::make_shared<ov::op::v0::MatMul>(merged, down_w, false, true);  // [K, 1, n_embd]
        ov::Output<ov::Node> expert_scores =
            std::make_shared<ov::op::v1::Reshape>(scores, const_i32({n_used, 1, 1}), false);
        if (expert_scores.get_element_type() != down_out->get_element_type()) {
            expert_scores = std::make_shared<ov::op::v0::Convert>(expert_scores, down_out->get_element_type());
        }
        auto weighted = std::make_shared<ov::op::v1::Multiply>(down_out, expert_scores);
        auto reduced = std::make_shared<ov::op::v1::ReduceSum>(weighted, const_i32({0}), false);  // [1, n_embd]
        ov::Output<ov::Node> result =
            std::make_shared<ov::op::v1::Reshape>(reduced, const_i32({1, 1, -1, static_cast<int32_t>(n_embd)}), false);
        if (result.get_element_type() != context.get_output_type()) {
            result = std::make_shared<ov::op::v0::Convert>(result, context.get_output_type());
        }
        return rename_outputs_with_suffix({result}, context.get_name());
    }

    auto gate_w = expert_weights_3d(context.get_input(4), n_expert, act_type);
    auto up_w = expert_weights_3d(context.get_input(5), n_expert, act_type);
    auto down_w = expert_weights_3d(context.get_input(6), n_expert, act_type);

    // In a static graph the last layer can run on fewer tokens than the graph: its rows are selected by the output ids
    // (1 row in the prefill graph). Pad the block to the tokens of the graph, so that it is the same as the block of the
    // other layers: NPUW only lowers MoE blocks that it folds into one repeated function. The padded rows are zero and
    // are dropped after the block.
    int64_t n_rows = -1;
    int64_t n_pad = 0;
    if (context.is_static()) {
        const auto rows = x_2d.get_partial_shape()[0];
        FRONT_END_OP_CONVERSION_CHECK(rows.is_static(), "MoE needs a static number of tokens in a static graph");
        n_rows = rows.get_length();
        n_pad = context.get_static_n_tokens() - n_rows;
    }
    if (n_pad > 0) {
        auto pad = [&](const ov::Output<ov::Node> & input) {
            return std::make_shared<ov::op::v12::Pad>(
                input, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {0, 0}),
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {n_pad, int64_t{0}}),
                ov::op::v0::Constant::create(input.get_element_type(), ov::Shape{}, {0.0f}), ov::op::PadMode::CONSTANT);
        };
        x_2d = pad(x_2d);
        probs_2d = pad(probs_2d);
    }

    // Router
    auto [topk, scores] = routed(probs_2d);
    auto zeros = std::make_shared<ov::op::v3::Broadcast>(
        ov::op::v0::Constant::create(scores.get_element_type(), ov::Shape{}, {0.0f}),
        std::make_shared<ov::op::v3::ShapeOf>(probs_2d, ov::element::i32), ov::op::BroadcastType::NUMPY);
    auto scatter = std::make_shared<ov::op::v12::ScatterElementsUpdate>(zeros, topk->output(1), scores,
                                                                        const_i32_scalar(1));
    auto transposed = std::make_shared<ov::op::v1::Transpose>(scatter, const_i32({1, 0}));
    auto reshaped = std::make_shared<ov::op::v1::Reshape>(transposed, const_i32({static_cast<int32_t>(n_expert), 1, -1}),
                                                          false);
    auto router_scores = std::make_shared<ov::op::v0::Unsqueeze>(reshaped, const_i32_scalar(3));

    // Experts
    auto tiled = std::make_shared<ov::op::v0::Tile>(x_2d, const_i32({static_cast<int32_t>(n_expert), 1}));
    auto expert_in = std::make_shared<ov::op::v1::Reshape>(
        tiled, const_i32({static_cast<int32_t>(n_expert), -1, static_cast<int32_t>(n_embd)}), false);
    auto gate_out = std::make_shared<ov::op::v0::MatMul>(expert_in, gate_w, false, true);
    auto activated = std::make_shared<ov::op::v4::Swish>(gate_out);
    auto up_out = std::make_shared<ov::op::v0::MatMul>(expert_in, up_w, false, true);
    auto merged = std::make_shared<ov::op::v1::Multiply>(activated, up_out);
    auto down_out = std::make_shared<ov::op::v0::MatMul>(merged, down_w, false, true);
    auto expert_out = std::make_shared<ov::op::v1::Reshape>(
        down_out, const_i32({static_cast<int32_t>(n_expert), 1, -1, static_cast<int32_t>(n_embd)}), false);
    auto weighted = std::make_shared<ov::op::v1::Multiply>(expert_out, router_scores);
    ov::Output<ov::Node> reduced = std::make_shared<ov::op::v1::ReduceSum>(weighted, const_i32({0}), false);
    if (n_pad > 0) {
        // [1, tokens, n_embd]: keep the rows of the block
        reduced = std::make_shared<ov::op::v8::Slice>(
            reduced, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {n_rows}),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}));
    }

    // ggml [n_embd, n_tokens] -> OV [1, 1, n_tokens, n_embd]
    ov::Output<ov::Node> result = std::make_shared<ov::op::v1::Reshape>(
        reduced, const_i32({1, 1, -1, static_cast<int32_t>(n_embd)}), false);
    if (result.get_element_type() != context.get_output_type()) {
        result = std::make_shared<ov::op::v0::Convert>(result, context.get_output_type());
    }
    return rename_outputs_with_suffix({result}, context.get_name());
}

}  // namespace op
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
