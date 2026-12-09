#include "../op_table.h"
#include "../utils.h"

#include <openvino/op/constant.hpp>
#include <openvino/op/multiply.hpp>
#include <openvino/op/reshape.hpp>
#include <openvino/op/shape_of.hpp>

namespace ov::frontend::ggml::op {

OutputVector translate_mul(const NodeContext & context) {
    if (context.get_op_case() != 1) {
        return translate_1to1_match_2_inputs<ov::op::v1::Multiply>(context);
    }

    num_inputs_check(context, 2, 2);
    auto norm = process_view_input_new(context, 0);
    auto weight = process_view_input_new(context, 1);
    if (weight.get_element_type() != norm.get_element_type()) {
        weight = std::make_shared<ov::op::v0::Convert>(weight, ov::element::f32);
        norm = std::make_shared<ov::op::v0::Convert>(norm, ov::element::f32);
    }

    // The GPU RMS kernel shares one weight vector across rows. Apply weights with the groups flattened.
    const auto weight_shape = context.get_input_shape(1).to_shape();
    const auto width = static_cast<int64_t>(weight_shape[2] * weight_shape[3]);
    auto norm_shape = ov::op::v0::Constant::create<int64_t>(ov::element::i64, {4}, {1, 1, -1, width});
    auto flat_weight_shape = ov::op::v0::Constant::create<int64_t>(ov::element::i64, {4}, {1, 1, 1, width});
    auto flat_norm = std::make_shared<ov::op::v1::Reshape>(norm, norm_shape, false);
    auto flat_weight = std::make_shared<ov::op::v1::Reshape>(weight, flat_weight_shape, false);
    ov::Output<ov::Node> output = std::make_shared<ov::op::v1::Multiply>(flat_norm, flat_weight);
    if (output.get_element_type() != context.get_output_type()) {
        output = std::make_shared<ov::op::v0::Convert>(output, context.get_output_type());
    }
    auto shape = std::make_shared<ov::op::v3::ShapeOf>(norm);
    return rename_outputs_with_suffix({std::make_shared<ov::op::v1::Reshape>(output, shape, false)}, context.get_name());
}

}  // namespace ov::frontend::ggml::op
