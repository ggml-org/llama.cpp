#include "../node_context.h"
#include "../op_table.h"
#include "../utils.h"

#include <memory>
#include <openvino/op/constant.hpp>
#include <openvino/op/greater.hpp>
#include <openvino/op/multiply.hpp>
#include <openvino/op/select.hpp>

namespace ov {
namespace frontend {
namespace ggml {
namespace op {

OutputVector translate_glu_reglu(const NodeContext & context) {
    auto [src0, src1] = get_glu_inputs(context);
    // x > 0 ? x * g : 0, like the ggml reference (Relu(x) * g gives NaN for x <= 0 and an infinite g)
    auto zero = ov::op::v0::Constant::create(src0.get_element_type(), ov::Shape{}, {0.0f});
    auto prod = std::make_shared<ov::op::v1::Multiply>(src0, src1);
    auto res = std::make_shared<ov::op::v1::Select>(std::make_shared<ov::op::v1::Greater>(src0, zero), prod, zero);
    return rename_outputs_with_suffix({res}, context.get_name());
}

}  // namespace op
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
