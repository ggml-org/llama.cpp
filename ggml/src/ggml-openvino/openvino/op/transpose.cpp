#include "../node_context.h"
#include "../op_table.h"
#include "../utils.h"

#include <openvino/op/transpose.hpp>
#include <openvino/op/unsqueeze.hpp>

namespace ov {
namespace frontend {
namespace ggml {
namespace op {

OutputVector translate_transpose(const NodeContext & context) {
    num_inputs_check(context, 1, 1);

    // Compute permute order from input/output shape and stride information
    // so it adapts to different input and output layouts.
    auto input_stride = context.get_input_stride(0);
    auto output_stride = context.get_output_stride();

    // Compute permute order by matching output and input stride rankings.
    // Build <stride, dim_index> pairs.
    std::vector<std::pair<size_t, int>> output_stride_dims;
    std::vector<std::pair<size_t, int>> input_stride_dims;

    for (int i = 0; i < 4; ++i) {
        output_stride_dims.push_back({output_stride[i], i});
        input_stride_dims.push_back({input_stride[i], i});
    }

    // Sort by stride in descending order.
    std::sort(output_stride_dims.rbegin(), output_stride_dims.rend());
    std::sort(input_stride_dims.rbegin(), input_stride_dims.rend());

    // Build permute order.
    std::vector<int64_t> permute_order(4);
    for (int i = 0; i < 4; ++i) {
        int output_dim = output_stride_dims[i].second;
        int input_dim = input_stride_dims[i].second;
        permute_order[output_dim] = input_dim;
    }

    auto input = process_view_input_new(context, 0);

    // 2D weight Constants (e.g. Gemma 3 mm.input_projection.weight) and rank-3 stateful tensors have
    // rank < 4; drop the leading identity axes from the 4D ggml permute_order to match input rank.
    // When the permute moves a leading axis, unsqueeze the input to 4D instead.
    std::vector<int64_t> order = permute_order;
    const auto in_rank = input.get_partial_shape().rank();
    if (in_rank.is_static() && in_rank.get_length() < 4) {
        const int64_t r = in_rank.get_length();
        const int64_t shift = 4 - r;
        bool leading_identity = true;
        for (int64_t i = 0; i < shift; ++i) {
            leading_identity = leading_identity && permute_order[static_cast<size_t>(i)] == i;
        }
        if (leading_identity) {
            order.resize(static_cast<size_t>(r));
            for (int64_t i = 0; i < r; ++i) {
                order[static_cast<size_t>(i)] = permute_order[static_cast<size_t>(i + shift)] - shift;
            }
        } else {
            std::vector<int64_t> axes(static_cast<size_t>(shift));
            for (int64_t i = 0; i < shift; ++i) {
                axes[static_cast<size_t>(i)] = i;
            }
            input = std::make_shared<ov::op::v0::Unsqueeze>(
                input, ov::op::v0::Constant::create(ov::element::i64, {axes.size()}, axes));
        }
    }

    auto res = std::make_shared<ov::op::v1::Transpose>(
        input, ov::op::v0::Constant::create(ov::element::i64, {order.size()}, order));
    return rename_outputs_with_suffix({res}, context.get_name());
}

}  // namespace op
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
