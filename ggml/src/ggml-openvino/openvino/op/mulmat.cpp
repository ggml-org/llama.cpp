#include "../node_context.h"
#include "../op_table.h"
#include "../utils.h"
#include "ggml-openvino/ggml-openvino-extra.h"
#include "ggml.h"

#include <cstdint>
#include <memory>
#include <openvino/core/node.hpp>
#include <openvino/core/node_output.hpp>
#include <openvino/op/add.hpp>
#include <openvino/op/broadcast.hpp>
#include <openvino/op/concat.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/convert.hpp>
#include <openvino/op/matmul.hpp>
#include <openvino/op/maximum.hpp>
#include <openvino/op/reduce_sum.hpp>
#include <openvino/op/reshape.hpp>
#include <openvino/op/scaled_dot_product_attention.hpp>
#include <openvino/op/slice.hpp>
#include <openvino/op/transpose.hpp>
#include <openvino/op/unsqueeze.hpp>
#include <openvino/op/util/op_types.hpp>
#include <openvino/op/util/precision_sensitive_attribute.hpp>
#include <vector>

namespace ov {
namespace frontend {
namespace ggml {
namespace op {

OutputVector translate_mulmat(const NodeContext & context) {
    num_inputs_check(context, 2, 2);

    int op_case = context.get_op_case();

    if (op_case == 5) {
        // Fused -nfa attention: MUL_MAT(K, Q) -> SOFT_MAX -> MUL_MAT(V, probs) lowered to SDPA.
        auto info = context.get_fused_sdpa_info();
        FRONT_END_OP_CONVERSION_CHECK(info.has_value(), "Missing fused SDPA metadata for MUL_MAT op_case 5");

        auto q = convert_q_to_f16(context.get_input(info->q_name));

        ov::Output<ov::Node> k;
        ov::Output<ov::Node> v;
        if (info->k_flat_kv.has_value() && info->v_flat_kv.has_value()) {
            ov::Output<ov::Node> shared_perm;
            ov::Output<ov::Node> shared_split_lengths;
            if (info->k_flat_kv->is_self && context.is_static()) {
                shared_perm = ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3});
            } else if (info->k_flat_kv->is_self && !context.is_static()) {
                shared_split_lengths = std::make_shared<ov::op::v0::Concat>(
                    ov::OutputVector{context.get_input("attention_size"),
                                     ov::op::v0::Constant::create(ov::element::i64, {1}, {-1})},
                    0);
            }
            k = read_flat_kv_tensor(context, *info->k_flat_kv, shared_perm, shared_split_lengths);
            v = read_flat_kv_tensor(context, *info->v_flat_kv, shared_perm, shared_split_lengths);
            if (k.get_element_type() != ov::element::f16) {
                k = std::make_shared<ov::op::v0::Convert>(k, ov::element::f16);
            }
            if (v.get_element_type() != ov::element::f16) {
                v = std::make_shared<ov::op::v0::Convert>(v, ov::element::f16);
            }
        } else {
            k = context.get_input(info->k_name);
            if (k.get_element_type() != ov::element::f16) {
                k = std::make_shared<ov::op::v0::Convert>(k, ov::element::f16);
            }
            auto v_raw = context.get_input(info->v_name);
            if (info->v_is_transposed) {
                ov::Output<ov::Node> v_cur = v_raw;
                if (auto conv = ov::as_type_ptr<ov::op::v0::Convert>(v_cur.get_node_shared_ptr())) {
                    v_cur = conv->input_value(0);
                }
                bool unwrapped = false;
                if (auto tr = ov::as_type_ptr<ov::op::v1::Transpose>(v_cur.get_node_shared_ptr())) {
                    if (auto perm_c = ov::as_type_ptr<ov::op::v0::Constant>(tr->input_value(1).get_node_shared_ptr());
                        perm_c && perm_c->cast_vector<int64_t>() == std::vector<int64_t>{0, 2, 3, 1}) {
                        ov::Output<ov::Node> v_in = tr->input_value(0);
                        if (v_in.get_element_type() != ov::element::f16) {
                            v_in = std::make_shared<ov::op::v0::Convert>(v_in, ov::element::f16);
                        }
                        v = std::make_shared<ov::op::v1::Transpose>(
                            v_in, ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3}));
                        unwrapped = true;
                    }
                }
                if (!unwrapped) {
                    if (v_raw.get_element_type() != ov::element::f16) {
                        v_raw = std::make_shared<ov::op::v0::Convert>(v_raw, ov::element::f16);
                    }
                    v = std::make_shared<ov::op::v1::Transpose>(
                        v_raw, ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 1, 3, 2}));
                }
            } else {
                v = v_raw.get_element_type() == ov::element::f16 ?
                        v_raw :
                        std::make_shared<ov::op::v0::Convert>(v_raw, ov::element::f16);
            }
        }

        auto scale_node =
            std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{}, std::vector<float>{info->scale});
        ov::Output<ov::Node> mask;
        if (!info->mask_name.empty()) {
            const std::string mask_key = "__fused_sdpa_mask_f16_" + info->mask_name;
            if (context.has_input(mask_key)) {
                mask = context.get_input(mask_key);
            } else {
                mask = context.get_input(info->mask_name);
                if (mask.get_element_type() != ov::element::f16) {
                    mask = std::make_shared<ov::op::v0::Convert>(mask, ov::element::f16);
                }
                if (ggml_openvino_is_gpu() && !context.is_stateful() && ggml_openvino_shape_from_mask_enabled()) {
                    mask = std::make_shared<ov::op::v1::Maximum>(
                        mask, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, std::vector<float>{-30000.0f}));
                }
                context.put_shared(mask_key, mask);
            }
        } else {
            mask = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {0.0f});
        }

        ov::Output<ov::Node> res =
            std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, k, v, mask, scale_node, /*causal=*/false);
        if (!info->output_f16 && res.get_element_type() != context.get_output_type()) {
            res = std::make_shared<ov::op::v0::Convert>(res, context.get_output_type());
        }
        return rename_outputs_with_suffix({res}, context.get_name());
    }

    if (op_case == 3 || op_case == 4) {
        // Unfused flat-KV K (op_case 3, transpose_b=true) or token-major V (op_case 4, transpose_b=false) read.
        auto kv_info = context.get_flat_kv_node_info(0);
        FRONT_END_OP_CONVERSION_CHECK(kv_info.has_value(), "Missing flat KV slice metadata for MUL_MAT op_case ",
                                      op_case);
        ov::Output<ov::Node> B_kv = read_flat_kv_tensor(context, *kv_info);
        ov::Output<ov::Node> A_kv = process_view_input_new(context, 1);
        if (A_kv.get_element_type() != B_kv.get_element_type()) {
            B_kv = std::make_shared<ov::op::v0::Convert>(B_kv, A_kv.get_element_type());
        }
        ov::Output<ov::Node> res = std::make_shared<ov::op::v0::MatMul>(A_kv, B_kv, false, op_case == 3);
        if (res.get_element_type() != context.get_output_type()) {
            res = std::make_shared<ov::op::v0::Convert>(res, context.get_output_type());
        }
        return rename_outputs_with_suffix({res}, context.get_name());
    }

    ov::Output<ov::Node> B = process_view_input_new(context, 0);
    ov::Output<ov::Node> A = process_view_input_new(context, 1);
    auto B_shape = context.get_input_shape(0).to_shape();
    const auto & B_info = B.get_node()->get_rt_info();
    // Only the weight node itself carries the zero-point correction (see extract_quantized_weights). A Slice or Reshape of the weight (a VIEW) has none and keeps the integer zero point.
    const auto zp_correction_it = B_info.find(GGML_OV_ZP_CORRECTION);
    const auto zp_correction = zp_correction_it != B_info.end() ?
                                   zp_correction_it->second.as<std::shared_ptr<ov::Node>>() :
                                   std::shared_ptr<ov::Node>();
    // the stateful V cache with `-fa off` is not transposed (see permute)
    bool transpose_b = B_info.count(GGML_OV_V_TOKEN_MAJOR) == 0;

    // Workaround for an OpenVINO GPU TransposeFusion defect: TransposeMatMulMatcher checks
    // oneDNN's fusable-order whitelist before composing transpose_b=true, so {2,0,1,3} and
    // {3,0,1,2} pass the check and then fail gemm_onednn with swapped order {2,0,3,1}/{3,0,2,1}.
    // Fold transpose_b into the Transpose so TransposeFusion sees the composed order directly.
    // Remove this when TransposeMatMulMatcher checks the composed order.
    if (transpose_b && !zp_correction && ggml_openvino_is_gpu()) {
        ov::Output<ov::Node> b_cur = B;
        if (auto * reshape = ov::as_type<ov::op::v1::Reshape>(b_cur.get_node())) {
            const auto in_ps = reshape->get_input_partial_shape(0);
            const auto out_ps = reshape->get_output_partial_shape(0);
            if (in_ps.is_static() && out_ps.is_static() && in_ps == out_ps) {
                b_cur = reshape->input_value(0);
            }
        }
        if (auto * tr = ov::as_type<ov::op::v1::Transpose>(b_cur.get_node())) {
            if (auto * order_const = ov::as_type<ov::op::v0::Constant>(tr->get_input_node_ptr(1))) {
                auto order = order_const->cast_vector<int64_t>();
                if (order == std::vector<int64_t>{2, 0, 1, 3} || order == std::vector<int64_t>{3, 0, 1, 2}) {
                    std::swap(order[2], order[3]);
                    // The batch expansion below must reshape B with the folded matrix axes.
                    std::swap(B_shape[2], B_shape[3]);
                    B = std::make_shared<ov::op::v1::Transpose>(
                        tr->input_value(0),
                        ov::op::v0::Constant::create(ov::element::i64, {order.size()}, order));
                    transpose_b = false;
                }
            }
        }
    }

    // MUL_MAT stores the minimum src1 precision in op_params[3].
    const auto * params = context.get_output_op_params();
    const bool preserve_f32 = params != nullptr && params[3] == GGML_PREC_F32;
    if (preserve_f32) {
        if (A.get_element_type() != ov::element::f32) {
            A = std::make_shared<ov::op::v0::Convert>(A, ov::element::f32);
        }
        if (B.get_element_type() != ov::element::f32) {
            B = std::make_shared<ov::op::v0::Convert>(B, ov::element::f32);
        }
    } else if (A.get_element_type() != B.get_element_type()) {
        B = std::make_shared<ov::op::v0::Convert>(B, context.get_input_type(1));
    }

    auto make_matmul = [&](const ov::Output<ov::Node> & a, const ov::Output<ov::Node> & b) {
        auto node = std::make_shared<ov::op::v0::MatMul>(a, b, false, transpose_b);
        if (preserve_f32) {
            // Keep this MatMul and its input layout/conversion paths in F32; other branches keep their precision.
            ov::disable_conversion(node, ov::element::f16);
            ov::disable_conversion(node, ov::element::bf16);
            ov::mark_as_precision_sensitive(node->input(0));
            ov::mark_as_precision_sensitive(node->input(1));
        }
        return node;
    };

    auto A_shape = context.get_input_shape(1).to_shape();
    int64_t A_batch = A_shape[1];
    int64_t B_batch = B_shape[1];

    // ggml_can_mul_mat: the batch of src1 (A) is a multiple of the batch of src0 (B)
    const int64_t factor = A_batch / B_batch;
    if (factor > 1 && B_batch > 1 && A_shape[0] == B_shape[0]) {
        // B is shared by groups of factor consecutive A matrices (grouped-query attention with `-fa off`: K and V
        // have fewer heads than Q and KQ). Stack each group along the rows of A instead of repeating B, which would
        // copy the whole K or V cache factor times per layer and token:
        //   A [n, A_batch, rows, k] -> [n, B_batch, factor * rows, k] (a pure reshape: the group is adjacent)
        //   A x B^T [n, B_batch, factor * rows, cols] -> [n, A_batch, rows, cols]
        // The zeros copy the input dimensions (special_zero), which may be dynamic.
        ov::Output<Node> A_grouped = std::make_shared<ov::op::v1::Reshape>(
            A, ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{0, B_batch, -1, 0}), true);
        // A is often a Reshape of the grouped scores (see softmax): take them directly. With one Reshape less, the
        // OpenVINO SDPAFusion can match the attention
        const auto * A_reshape = ov::as_type<ov::op::v1::Reshape>(A.get_node());
        const auto * A_target =
            A_reshape != nullptr ? ov::as_type<ov::op::v0::Constant>(A_reshape->get_input_node_ptr(1)) : nullptr;
        if (context.is_stateful() && A_target != nullptr && A_reshape->get_special_zero() &&
            A_target->cast_vector<int64_t>() == std::vector<int64_t>{0, A_batch, -1, 0} &&
            A_reshape->get_input_partial_shape(0)[1] == B_batch) {
            A_grouped = A_reshape->input_value(0);
        }
        ov::Output<Node> res = make_matmul(A_grouped, B);
        res = std::make_shared<ov::op::v1::Reshape>(
            res, ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{0, A_batch, -1, 0}), true);
        // lets SOFT_MAX work on the grouped scores (see softmax)
        res.get_node()->get_rt_info()[GGML_OV_GROUPED_ROWS] = factor;
        const auto output_type = context.get_output_type();
        if (res.get_element_type() != output_type) {
            res = std::make_shared<ov::op::v0::Convert>(res, output_type);
        }
        return rename_outputs_with_suffix({res}, context.get_name());
    }
    if (factor > 1 && B_batch > 1) {
        auto unsqueeze_axes = ov::op::v0::Constant::create(ov::element::i64, Shape{}, {2});
        auto B_unsqueezed = std::make_shared<ov::op::v0::Unsqueeze>(B, unsqueeze_axes);

        auto broadcast_shape = ov::op::v0::Constant::create(
            ov::element::i64, {5}, {(int64_t) 1, (int64_t) 1, factor, (int64_t) 1, (int64_t) 1});
        auto new_B_shape = ov::op::v0::Constant::create(ov::element::i64, {4},
                                                        {(int64_t) 0, A_batch, (int64_t) -1, (int64_t) B_shape[3]});
        if (op_case == 2) {
            new_B_shape = ov::op::v0::Constant::create(ov::element::i64, {4},
                                                       {(int64_t) 0, A_batch, (int64_t) B_shape[2], (int64_t) -1});
        }

        auto B_broadcasted = std::make_shared<ov::op::v3::Broadcast>(B_unsqueezed, broadcast_shape,
                                                                     ov::op::BroadcastType::BIDIRECTIONAL);
        B = std::make_shared<ov::op::v1::Reshape>(B_broadcasted, new_B_shape, true);
    }

    ov::Output<Node> res = make_matmul(A, B);

    if (zp_correction && transpose_b && A.get_partial_shape().rank().is_static()) {
        // The weight has a rounded integer zero point: add back the rounding error of each group times the sum of A over the group, (A grouped and summed) x correction^T (see extract_quantized_weights).
        const auto groups = static_cast<int64_t>(zp_correction->get_output_shape(0).back());
        std::vector<int64_t> grouped(A.get_partial_shape().rank().get_length() - 1, 0);
        const int64_t axis = static_cast<int64_t>(grouped.size()) + 1;
        grouped.push_back(groups);
        grouped.push_back(-1);
        auto A_grouped = std::make_shared<ov::op::v1::Reshape>(
            A, ov::op::v0::Constant::create(ov::element::i64, {grouped.size()}, grouped), true);
        auto A_sums = std::make_shared<ov::op::v1::ReduceSum>(
            A_grouped, ov::op::v0::Constant::create(ov::element::i64, {}, {axis}), false);
        ov::Output<Node> correction = zp_correction;
        if (correction.get_element_type() != A.get_element_type()) {
            correction = std::make_shared<ov::op::v0::Convert>(correction, A.get_element_type());
        }
        res = std::make_shared<ov::op::v1::Add>(res, make_matmul(A_sums, correction));
    }

    const auto output_type = context.get_output_type();
    if (res.get_element_type() != output_type) {
        res = std::make_shared<ov::op::v0::Convert>(res, output_type);
    }

    return rename_outputs_with_suffix({res}, context.get_name());
}

}  // namespace op
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
