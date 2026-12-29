
#include "../node_context.h"
#include "../op_table.h"
#include "../utils.h"

#include <memory>
#include <openvino/op/convert.hpp>
#include <openvino/op/reshape.hpp>
#include <openvino/op/slice.hpp>

namespace ov {
namespace frontend {
namespace ggml {
namespace op {

OutputVector translate_cont(const NodeContext & context) {
    num_inputs_check(context, 1, 1);

    auto src_shape = context.get_input_shape(0).to_shape();
    auto dst_shape = context.get_output_shape().to_shape();
    auto input = process_view_input_new(context, 0);

    if (context.has_input("vision_shape_" + context.get_name())) {
        // CONT without a layout change already has its runtime shape. Return the input unchanged and do not rename it:
        // the input can be a model Parameter, whose name binds it to its ggml tensor.
        if (src_shape == dst_shape) {
            return {input};
        }
        auto target = vision_reshape_target(context);
        return rename_outputs_with_suffix({std::make_shared<ov::op::v1::Reshape>(input, target, false)}, context.get_name());
    }

    // A shape-preserving copy of a recurrent view keeps the runtime sequence and token axes.
    if (!context.is_static() && !context.is_stateful() && context.get_view_input_size(0) > 0 &&
        src_shape == dst_shape && input.get_partial_shape().compatible(dst_shape)) {
        return {input};
    }

    if (context.get_op_dynamic_dim() != -1) {
        dst_shape[3 - context.get_op_dynamic_dim()] = -1;
    }

    if (input.get_element_type() != context.get_output_type()) {
        input = std::make_shared<ov::op::v0::Convert>(input, context.get_output_type());
    }

    ov::Output<Node> res;
    res = std::make_shared<ov::op::v1::Reshape>(
        input, ov::op::v0::Constant::create(ov::element::i64, {dst_shape.size()}, dst_shape), false);

    return rename_outputs_with_suffix({res}, context.get_name());
}

}  // namespace op
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
