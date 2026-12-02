#include "../node_context.h"
#include "../op_table.h"
#include "../utils.h"

#include <openvino/op/constant.hpp>
#include <openvino/op/group_conv.hpp>
#include <openvino/op/reshape.hpp>
#include <openvino/op/squeeze.hpp>
#include <openvino/op/transpose.hpp>
#include <openvino/op/unsqueeze.hpp>

namespace ov {
namespace frontend {
namespace ggml {
namespace op {

OutputVector translate_ssm_conv(const NodeContext & context) {
    num_inputs_check(context, 2, 2);

    auto sx = context.get_input(0);                         // conv state + input: OV shape [1, n_s, d_inner, ncs]
    auto c = context.get_input(1);                          // conv1d weight:      OV shape [1, 1, d_inner, d_conv]

    auto sx_shape = context.get_input_shape(0).to_shape();  // [1, n_s, d_inner, ncs]
    auto c_shape = context.get_input_shape(1).to_shape();   // [1, 1, d_inner, d_conv]

    int64_t d_inner = sx_shape[2];
    int64_t d_conv = c_shape[3];

    // The stateful graph can deliver sx without the leading batch axis, [n_s, d_inner, ncs].
    const auto sx_rank = sx.get_partial_shape().rank();
    FRONT_END_OP_CONVERSION_CHECK(sx_rank.is_static() && (sx_rank.get_length() == 3 || sx_rank.get_length() == 4),
                                  "SSM_CONV expects a rank-3 or rank-4 input, got ", sx.get_partial_shape());
    const bool sx_has_batch_axis = sx_rank.get_length() == 4;

    // The depthwise conv is expressed as a 2D GroupConvolution with a unit H dim: the GPU plugin
    // (OV 2026.4, ACCURACY mode) fails to compile the 1D form ("Weights/ifm mismatch") when its
    // input comes from RMSNorm -> Transpose -> Concat.
    // Transpose sx from [1, n_s, d_inner, ncs] (or unsqueeze it from [n_s, d_inner, ncs]) to [n_s, d_inner, 1, ncs]
    ov::Output<ov::Node> sx_reshaped;
    if (sx_has_batch_axis) {
        auto sx_perm = ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{1, 2, 0, 3});
        sx_reshaped = std::make_shared<ov::op::v1::Transpose>(sx, sx_perm);
    } else {
        sx_reshaped =
            std::make_shared<ov::op::v0::Unsqueeze>(sx, ov::op::v0::Constant::create(ov::element::i64, {1}, {2}));
    }

    // Reshape c from [1, 1, d_inner, d_conv] to [d_inner, 1, 1, 1, d_conv]
    // GroupConvolution filter: [groups, out_channels/groups, in_channels/groups, kH, kW]
    auto c_new_shape =
        ov::op::v0::Constant::create(ov::element::i64, {5}, std::vector<int64_t>{d_inner, 1, 1, 1, d_conv});
    auto c_reshaped = std::make_shared<ov::op::v1::Reshape>(c, c_new_shape, false);

    // Depthwise convolution: groups=d_inner, stride=1, no padding, no dilation
    // Input: [n_s, d_inner, 1, ncs], Filter: [d_inner, 1, 1, 1, d_conv]
    // Output: [n_s, d_inner, 1, n_t]
    auto conv = std::make_shared<ov::op::v1::GroupConvolution>(sx_reshaped, c_reshaped, ov::Strides{1, 1},
                                                               ov::CoordinateDiff{0, 0}, ov::CoordinateDiff{0, 0},
                                                               ov::Strides{1, 1});

    // Transpose from [n_s, d_inner, 1, n_t] to output shape [1, n_s, n_t, d_inner]
    auto perm = ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{2, 0, 3, 1});
    ov::Output<ov::Node> res = std::make_shared<ov::op::v1::Transpose>(conv, perm);
    // Drop the batch axis again if the input had none, so the output rank matches the input's.
    if (!sx_has_batch_axis) {
        res = std::make_shared<ov::op::v0::Squeeze>(res, ov::op::v0::Constant::create(ov::element::i64, {1}, {0}));
    }

    return rename_outputs_with_suffix({res}, context.get_name());
}

}  // namespace op
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
