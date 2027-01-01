#include "../node_context.h"
#include "../op_table.h"
#include "../utils.h"

#include <numeric>
#include <openvino/op/constant.hpp>
#include <openvino/op/transpose.hpp>
#include <vector>

namespace ov {
namespace frontend {
namespace ggml {
namespace op {

OutputVector translate_transpose(const NodeContext & context) {
    num_inputs_check(context, 1, 1);

    auto input = process_view_input_new(context, 0);

    // ggml_transpose swaps dims 0 and 1, the last two axes. A quantized 2D weight Constant has rank 2.
    std::vector<int64_t> order(input.get_partial_shape().rank().get_length());
    std::iota(order.begin(), order.end(), 0);
    std::swap(order[order.size() - 1], order[order.size() - 2]);

    auto res = std::make_shared<ov::op::v1::Transpose>(
        input, ov::op::v0::Constant::create(ov::element::i64, {order.size()}, order));
    return rename_outputs_with_suffix({res}, context.get_name());
}

}  // namespace op
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
