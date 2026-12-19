#include "../node_context.h"
#include "../op_table.h"
#include "../utils.h"
#include "ggml-openvino/ggml-openvino-extra.h"

#include <cstring>
#include <memory>
#include <openvino/op/abs.hpp>
#include <openvino/op/add.hpp>
#include <openvino/op/ceiling.hpp>
#include <openvino/op/clamp.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/convert.hpp>
#include <openvino/op/exp.hpp>
#include <openvino/op/floor.hpp>
#include <openvino/op/gelu.hpp>
#include <openvino/op/greater.hpp>
#include <openvino/op/hard_sigmoid.hpp>
#include <openvino/op/less.hpp>
#include <openvino/op/less_eq.hpp>
#include <openvino/op/log.hpp>
#include <openvino/op/minimum.hpp>
#include <openvino/op/multiply.hpp>
#include <openvino/op/negative.hpp>
#include <openvino/op/relu.hpp>
#include <openvino/op/round.hpp>
#include <openvino/op/select.hpp>
#include <openvino/op/sigmoid.hpp>
#include <openvino/op/softplus.hpp>
#include <openvino/op/subtract.hpp>

namespace ov {
namespace frontend {
namespace ggml {
namespace op {

namespace {

// expm1(x), accurate near 0 like expm1f in the ggml reference: exp(x) - 1 loses the digits of a small x, so |x| <= 0.5 uses the Taylor series (as the Metal backend does).
ov::Output<ov::Node> expm1_accurate(const ov::Output<ov::Node> & x) {
    const auto type = x.get_element_type();
    auto c = [&](float v) { return ov::op::v0::Constant::create(type, ov::Shape{}, {v}); };
    ov::Output<ov::Node> p = c(1.0f / 40320.0f);
    for (float k : {1.0f / 5040.0f, 1.0f / 720.0f, 1.0f / 120.0f, 1.0f / 24.0f, 1.0f / 6.0f, 0.5f, 1.0f}) {
        p = std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::Multiply>(p, x), c(k));
    }
    auto series = std::make_shared<ov::op::v1::Multiply>(x, p);
    auto direct = std::make_shared<ov::op::v1::Subtract>(std::make_shared<ov::op::v0::Exp>(x), c(1.0f));
    auto small = std::make_shared<ov::op::v1::LessEqual>(std::make_shared<ov::op::v0::Abs>(x), c(0.5f));
    return std::make_shared<ov::op::v1::Select>(small, series, direct);
}

}  // namespace

OutputVector translate_unary_gelu(const NodeContext & context) {
    num_inputs_check(context, 1, 1);
    auto input = process_view_input_new(context, 0);
    auto res = std::make_shared<ov::op::v7::Gelu>(input, ov::op::GeluApproximationMode::TANH);
    return rename_outputs_with_suffix({res}, context.get_name());
}

OutputVector translate_unary_gelu_erf(const NodeContext & context) {
    num_inputs_check(context, 1, 1);
    auto input = process_view_input_new(context, 0);
    auto res = std::make_shared<ov::op::v7::Gelu>(input, ov::op::GeluApproximationMode::ERF);
    return rename_outputs_with_suffix({res}, context.get_name());
}

OutputVector translate_unary_gelu_quick(const NodeContext & context) {
    num_inputs_check(context, 1, 1);
    auto input = process_view_input_new(context, 0);
    auto scale = ov::op::v0::Constant::create(input.get_element_type(), ov::Shape{}, {1.702f});
    auto mul = std::make_shared<ov::op::v1::Multiply>(input, scale);
    auto sig = std::make_shared<ov::op::v0::Sigmoid>(mul);
    auto res = std::make_shared<ov::op::v1::Multiply>(input, sig);
    return rename_outputs_with_suffix({res}, context.get_name());
}

OutputVector translate_unary_elu(const NodeContext & context) {
    num_inputs_check(context, 1, 1);
    // compute in f32 like the ggml reference (NPU cannot take the f32 path)
    auto input = process_view_input_new(context, 0);
    const auto type = ggml_openvino_is_npu() ? input.get_element_type() : ov::element::f32;
    ov::Output<ov::Node> x = input;
    if (type != input.get_element_type()) {
        x = std::make_shared<ov::op::v0::Convert>(input, type);
    }
    auto zero = ov::op::v0::Constant::create(type, ov::Shape{}, {0.0f});
    ov::Output<ov::Node> res =
        std::make_shared<ov::op::v1::Select>(std::make_shared<ov::op::v1::Greater>(x, zero), x, expm1_accurate(x));
    if (type != input.get_element_type()) {
        res = std::make_shared<ov::op::v0::Convert>(res, input.get_element_type());
    }
    return rename_outputs_with_suffix({res}, context.get_name());
}

OutputVector translate_unary_hardsigmoid(const NodeContext & context) {
    num_inputs_check(context, 1, 1);
    // compute in f32 like the ggml reference: 1/6 is not exact in f16/bf16 (NPU cannot take the f32 path)
    auto input = process_view_input_new(context, 0);
    const auto type = ggml_openvino_is_npu() ? input.get_element_type() : ov::element::f32;
    ov::Output<ov::Node> x = input;
    if (type != input.get_element_type()) {
        x = std::make_shared<ov::op::v0::Convert>(input, type);
    }
    auto alpha = ov::op::v0::Constant::create(type, ov::Shape{}, {1.0f / 6.0f});
    auto beta = ov::op::v0::Constant::create(type, ov::Shape{}, {0.5f});
    ov::Output<ov::Node> res = std::make_shared<ov::op::v0::HardSigmoid>(x, alpha, beta);
    if (type != input.get_element_type()) {
        res = std::make_shared<ov::op::v0::Convert>(res, input.get_element_type());
    }
    return rename_outputs_with_suffix({res}, context.get_name());
}

OutputVector translate_unary_step(const NodeContext & context) {
    num_inputs_check(context, 1, 1);
    auto input = process_view_input_new(context, 0);
    auto zero = ov::op::v0::Constant::create(input.get_element_type(), ov::Shape{}, {0.0f});
    auto cond = std::make_shared<ov::op::v1::Greater>(input, zero);
    auto res = std::make_shared<ov::op::v0::Convert>(cond, input.get_element_type());
    return rename_outputs_with_suffix({res}, context.get_name());
}

OutputVector translate_unary_round(const NodeContext & context) {
    num_inputs_check(context, 1, 1);
    auto input = process_view_input_new(context, 0);
    auto res = std::make_shared<ov::op::v5::Round>(input, ov::op::v5::Round::RoundMode::HALF_AWAY_FROM_ZERO);
    return rename_outputs_with_suffix({res}, context.get_name());
}

OutputVector translate_unary_expm1(const NodeContext & context) {
    num_inputs_check(context, 1, 1);
    // compute in f32 like the ggml reference: exp(x) - 1 in f16 loses the small-x digits (NPU cannot take the f32 path)
    auto input = process_view_input_new(context, 0);
    const auto type = ggml_openvino_is_npu() ? input.get_element_type() : ov::element::f32;
    ov::Output<ov::Node> x = input;
    if (type != input.get_element_type()) {
        x = std::make_shared<ov::op::v0::Convert>(input, type);
    }
    auto exp = std::make_shared<ov::op::v0::Exp>(x);
    auto one = ov::op::v0::Constant::create(type, ov::Shape{}, {1.0f});
    ov::Output<ov::Node> res = std::make_shared<ov::op::v1::Subtract>(exp, one);
    if (type != input.get_element_type()) {
        res = std::make_shared<ov::op::v0::Convert>(res, input.get_element_type());
    }
    return rename_outputs_with_suffix({res}, context.get_name());
}

OutputVector translate_unary_trunc(const NodeContext & context) {
    num_inputs_check(context, 1, 1);
    auto input = process_view_input_new(context, 0);
    auto zero = ov::op::v0::Constant::create(input.get_element_type(), ov::Shape{}, {0.0f});
    auto res = std::make_shared<ov::op::v1::Select>(std::make_shared<ov::op::v1::Less>(input, zero),
                                                    std::make_shared<ov::op::v0::Ceiling>(input),
                                                    std::make_shared<ov::op::v0::Floor>(input));
    return rename_outputs_with_suffix({res}, context.get_name());
}

OutputVector translate_unary_xielu(const NodeContext & context) {
    num_inputs_check(context, 1, 1);
    // op_params: [1] alpha_n, [2] alpha_p, [3] beta, [4] eps
    float params[4];
    std::memcpy(params, context.get_output_op_params() + 1, sizeof(params));
    const float alpha_n = params[0];
    const float alpha_p = params[1];
    const float beta = params[2];
    const float eps = params[3];

    // compute in f32 like the ggml reference (NPU cannot take the f32 path)
    auto input = process_view_input_new(context, 0);
    const auto type = ggml_openvino_is_npu() ? input.get_element_type() : ov::element::f32;
    ov::Output<ov::Node> x = input;
    if (type != input.get_element_type()) {
        x = std::make_shared<ov::op::v0::Convert>(input, type);
    }
    auto c = [&](float v) {
        return ov::op::v0::Constant::create(type, ov::Shape{}, {v});
    };

    // x > 0: alpha_p * x * x + beta * x, else: (expm1(min(x, eps)) - x) * alpha_n + beta * x
    auto beta_x = std::make_shared<ov::op::v1::Multiply>(x, c(beta));
    auto pos = std::make_shared<ov::op::v1::Add>(
        std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v1::Multiply>(x, c(alpha_p)), x), beta_x);
    auto em1 = expm1_accurate(std::make_shared<ov::op::v1::Minimum>(x, c(eps)));
    auto neg = std::make_shared<ov::op::v1::Add>(
        std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v1::Subtract>(em1, x), c(alpha_n)), beta_x);
    ov::Output<ov::Node> res =
        std::make_shared<ov::op::v1::Select>(std::make_shared<ov::op::v1::Greater>(x, c(0.0f)), pos, neg);
    if (type != input.get_element_type()) {
        res = std::make_shared<ov::op::v0::Convert>(res, input.get_element_type());
    }
    return rename_outputs_with_suffix({res}, context.get_name());
}

OutputVector translate_unary_softplus(const NodeContext & context) {
    num_inputs_check(context, 1, 1);

    if (ggml_openvino_getenv_int("GGML_OPENVINO_NATIVE_SOFTPLUS") != 0) {
        return translate_1to1_match_1_input<ov::op::v4::SoftPlus>(context);
    }

    auto input = process_view_input_new(context, 0);
    const auto element_type = input.get_element_type();
    auto one = ov::op::v0::Constant::create(element_type, ov::Shape{}, {1.0f});

    auto positive = std::make_shared<ov::op::v0::Relu>(input);
    auto abs = std::make_shared<ov::op::v0::Abs>(input);
    auto neg_abs = std::make_shared<ov::op::v0::Negative>(abs);
    auto y = std::make_shared<ov::op::v0::Exp>(neg_abs);
    // log1p(y) for y in (0, 1]. log(1 + y) loses a small y to rounding in 1 + y (all of it below x = -16 in f32),
    // so y < 0.01 takes the series y - y^2/2 + y^3/3 - y^4/4, whose relative error there is below 2e-9.
    auto c = [&](float v) {
        return ov::op::v0::Constant::create(element_type, ov::Shape{}, {v});
    };
    std::shared_ptr<ov::Node> series = std::make_shared<ov::op::v1::Multiply>(y, c(0.25f));
    series = std::make_shared<ov::op::v1::Subtract>(c(1.0f / 3), series);
    series = std::make_shared<ov::op::v1::Subtract>(c(0.5f), std::make_shared<ov::op::v1::Multiply>(y, series));
    series = std::make_shared<ov::op::v1::Subtract>(one, std::make_shared<ov::op::v1::Multiply>(y, series));
    series = std::make_shared<ov::op::v1::Multiply>(y, series);
    auto log_direct = std::make_shared<ov::op::v0::Log>(std::make_shared<ov::op::v1::Add>(one, y));
    auto small = std::make_shared<ov::op::v1::Less>(y, c(0.01f));
    auto log_term = std::make_shared<ov::op::v1::Select>(small, series, log_direct);
    auto res = std::make_shared<ov::op::v1::Add>(positive, log_term);

    return rename_outputs_with_suffix({res}, context.get_name());
}

}  // namespace op
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
