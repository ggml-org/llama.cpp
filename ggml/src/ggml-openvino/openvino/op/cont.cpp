
#include "../node_context.h"
#include "../op_table.h"
#include "../utils.h"

#include <cstdint>
#include <memory>
#include <openvino/op/convert.hpp>
#include <openvino/op/reshape.hpp>
#include <vector>

namespace ov {
namespace frontend {
namespace ggml {
namespace op {

OutputVector translate_cont(const NodeContext & context) {
    num_inputs_check(context, 1, 1);

    auto src_shape = context.get_input_shape(0).to_shape();
    auto dst_shape = context.get_output_shape().to_shape();
    auto input = process_view_input_new(context, 0);

    auto ensure_type = [&](ov::Output<Node> v) {
        if (context.get_output_type().is_static() && v.get_element_type() != context.get_output_type()) {
            return ov::Output<Node>(std::make_shared<ov::op::v0::Convert>(v, context.get_output_type()));
        }
        return v;
    };

    if (context.has_input("vision_shape_" + context.get_name())) {
        // CONT without a layout change already has its runtime shape. Return the input unchanged and do not rename it:
        // the input can be a model Parameter, whose name binds it to its ggml tensor.
        if (src_shape == dst_shape) {
            if (input.get_element_type() == context.get_output_type()) {
                return {input};
            }
            return rename_outputs_with_suffix({ensure_type(input)}, context.get_name());
        }
        auto target = vision_reshape_target(context);
        return rename_outputs_with_suffix({std::make_shared<ov::op::v1::Reshape>(ensure_type(input), target, false)},
                                          context.get_name());
    }

    // A shape-preserving copy of a recurrent view keeps the runtime sequence and token axes.
    if (!context.is_static() && !context.is_stateful() && context.get_view_input_size(0) > 0 &&
        src_shape == dst_shape && input.get_partial_shape().compatible(dst_shape)) {
        if (input.get_element_type() == context.get_output_type()) {
            return {input};
        }
        return rename_outputs_with_suffix({ensure_type(input)}, context.get_name());
    }

    std::vector<int64_t> target_shape(dst_shape.begin(), dst_shape.end());
    if (context.get_op_dynamic_dim() != -1) {
        target_shape[3 - context.get_op_dynamic_dim()] = -1;
    } else if (src_shape != dst_shape && dst_shape.size() == 4 && src_shape.size() == 4 &&
               input.get_partial_shape().rank().is_static() && input.get_partial_shape().rank().get_length() == 4 &&
               input.get_partial_shape()[2].is_static() && input.get_partial_shape()[3].is_static() &&
               dst_shape[0] == 1 && dst_shape[1] == 1 && dst_shape[3] > 0 &&
               src_shape[0] * src_shape[1] == dst_shape[2] && src_shape[2] * src_shape[3] == dst_shape[3]) {
        // [a, b, c, d] -> [1, 1, a * b, c * d]: a and b can be dynamic in the model
        target_shape[2] = -1;
    }

    input = ensure_type(input);

    ov::Output<Node> res;
    res = std::make_shared<ov::op::v1::Reshape>(
        input, ov::op::v0::Constant::create(ov::element::i64, {target_shape.size()}, target_shape), false);

    return rename_outputs_with_suffix({res}, context.get_name());
}

}  // namespace op
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
