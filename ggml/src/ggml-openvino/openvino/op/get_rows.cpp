#include "../node_context.h"
#include "../op_table.h"
#include "../utils.h"

#include "ggml-openvino/ggml-openvino-extra.h"

#include <climits>
#include <openvino/core/node.hpp>
#include <openvino/core/node_output.hpp>
#include <openvino/op/add.hpp>
#include <openvino/op/broadcast.hpp>
#include <openvino/op/concat.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/convert.hpp>
#include <openvino/op/gather.hpp>
#include <openvino/op/reshape.hpp>
#include <openvino/op/shape_of.hpp>
#include <openvino/op/slice.hpp>
#include <openvino/op/tile.hpp>
#include <openvino/op/unsqueeze.hpp>
#include <optional>

namespace ov {
namespace frontend {
namespace ggml {
namespace op {

namespace {

// Source of a 4-D Tile that repeats one slice along axis 1 only (ggml_repeat_4d of a single token)
std::optional<ov::Output<ov::Node>> get_batch_tile_source(const ov::Output<ov::Node> & data) {
    auto tile = ov::as_type_ptr<ov::op::v0::Tile>(data.get_node_shared_ptr());
    if (!tile) {
        return std::nullopt;
    }
    auto repeats = ov::as_type_ptr<ov::op::v0::Constant>(tile->get_input_node_shared_ptr(1));
    const auto & source_shape = tile->get_input_partial_shape(0);
    if (!repeats || source_shape.rank() != 4 || !source_shape[1].is_static() || source_shape[1].get_length() != 1) {
        return std::nullopt;
    }
    const auto counts = repeats->cast_vector<int64_t>();
    if (counts.size() != 4 || counts[0] != 1 || counts[2] != 1 || counts[3] != 1) {
        return std::nullopt;
    }
    return tile->input_value(0);
}

}  // namespace

OutputVector translate_get_rows(const NodeContext & context) {
    num_inputs_check(context, 2, 2);

    // Rows gathered on the host (GGML_OPENVINO_NPU_HOST_GATHER) arrive as a [1, 1, n_tokens, row] input.
    const std::string host_rows = "ggml_host_rows_" + context.get_name();
    if (context.has_input(host_rows)) {
        // Not renamed: the output is the Parameter itself, whose name binds the input at runtime.
        return {context.get_input(host_rows)};
    }

    Output<Node> res;
    Output<Node> data;
    int64_t row_offset = 0;
    if (context.get_view_input_size(0) > 0 && context.get_input(0).get_partial_shape().rank() == 2) {
        // A row range view over a 2D weight Constant folds into the gather indices,
        // which keeps the dequantization subgraph intact for the plugins.
        const auto view_shape = context.get_view_input_ggml_shape(0, 0);
        const auto view_stride = context.get_view_input_stride(0, 0);
        const size_t view_offset = context.get_view_input_offset(0, 0);
        const size_t row_bytes = view_stride[2];
        data = context.get_input(0);
        FRONT_END_OP_CONVERSION_CHECK(row_bytes > 0 && view_offset % row_bytes == 0 &&
                                          data.get_partial_shape()[1].compatible(view_shape[3]),
                                      "GET_ROWS: view over a weight must be a row range");
        row_offset = static_cast<int64_t>(view_offset / row_bytes);
    } else if (context.get_view_input_size(0) > 0) {
        data = process_view_input_new(context, 0);
    } else {
        // gemma-4 gathers the mask rows of its output tokens for the KV-shared layers
        data = get_kq_mask_input(context, 0);
    }

    auto op_case = context.get_op_case();
    ov::Output<ov::Node> indices;
    if ((op_case == 1 || op_case == 2) && context.has_input("s_copy_active_slot_len")) {
        // Recurrent state reorder (inp->s_copy): slice the active (op_case 1) or extra (op_case 2)
        // segment from the s_copy index list at runtime, instead of baking the static view offset,
        // so the cached IR works for any number of active sequences.
        auto s_copy = context.get_input(1);
        auto len = context.get_input("s_copy_active_slot_len");
        auto step = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
        auto axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {3});
        if (op_case == 1) {
            auto begin = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
            indices = std::make_shared<ov::op::v8::Slice>(s_copy, begin, len, step, axis);
        } else {
            auto end = ov::op::v0::Constant::create(ov::element::i64, {1}, {INT_MAX});
            indices = std::make_shared<ov::op::v8::Slice>(s_copy, len, end, step, axis);
        }
    } else if (op_case == 3) {
        // every s_copy row, also when the VIEW is empty (ggml-decoder.cpp, is_rs_cache_gather)
        indices = context.get_input(1);
    } else {
        indices = process_view_input_new(context, 1);
    }

    if (op_case == 5) {
        // data [b3, b2, rows, row_size], indices [b3, b2, k]: one gather per (b3, b2) batch. The leading dims reach
        // here in either layout (stateful models merge b3 into b2), so restore them from the static inner dims
        const auto data_shape = context.get_input_shape(0);
        const auto indices_shape = context.get_input_shape(1);
        data = std::make_shared<ov::op::v1::Reshape>(
            data,
            ov::op::v0::Constant::create(ov::element::i64, {4},
                                         {(int64_t) -1, data_shape[1].get_length(), data_shape[2].get_length(),
                                          data_shape[3].get_length()}),
            false);
        indices = std::make_shared<ov::op::v1::Reshape>(
            indices,
            ov::op::v0::Constant::create(ov::element::i64, {3},
                                         {(int64_t) -1, indices_shape[2].get_length(), indices_shape[3].get_length()}),
            false);
        auto axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {2});
        res = std::make_shared<ov::op::v8::Gather>(data, indices, axis, 2);
        if (res.get_element_type() != context.get_output_type()) {
            res = std::make_shared<ov::op::v0::Convert>(res, context.get_output_type());
        }
        return rename_outputs_with_suffix({res}, context.get_name());
    }

    // data[1,b,x,y] ind[1,1,b,x'] test-backend-ops case
    // data[x,y] ind[1,1,1,x'] normal case
    // Drop the leading dims down to [b,x']. Stateful models drop one rank, so a hardcoded
    // {0,1} would also strip the batch dim whenever b == 1 (every decode step).
    const auto indices_rank = indices.get_partial_shape().rank();
    FRONT_END_OP_CONVERSION_CHECK(indices_rank.is_static(), "Expected static rank for GET_ROWS indices");
    if (indices_rank.get_length() > 2) {
        // Keep zero-token batches: GPU Squeeze-to-Reshape can treat a zero dimension as a copy marker.
        indices = std::make_shared<ov::op::v1::Reshape>(
            indices, get_dimensions(std::make_shared<ov::op::v3::ShapeOf>(indices),
                                    {int(indices_rank.get_length() - 2), int(indices_rank.get_length() - 1)}), false);
    }
    if (row_offset != 0) {
        indices = std::make_shared<ov::op::v1::Add>(
            indices, ov::op::v0::Constant::create(indices.get_element_type(), {}, {row_offset}));
    }
    if (data.get_partial_shape().rank() == 4) {
        if (!(data.get_partial_shape()[1].is_dynamic()) && data.get_partial_shape()[1].get_length() == 1) {
            // Work-around for a bug in ov cpu plugin for test-backend-ops
            data = std::make_shared<ov::op::v1::Reshape>(
                data, get_dimensions(data.get_node_shared_ptr(), {2, 3}), false);
            const auto & data_shape = data.get_partial_shape();
            if (op_case == 1 && context.is_static() && !context.is_prefill() &&
                ggml_openvino_npu_decode_lean_state_enabled() && data_shape.rank() == 2 && data_shape[0].is_static() &&
                data_shape[0].get_length() == 1) {
                // Recurrent state of a one-slot cache: the only row is the one to read, whatever the index
                auto axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
                res = std::make_shared<ov::op::v0::Unsqueeze>(data, axis);
            } else {
                auto axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {0});
                res = std::make_shared<ov::op::v8::Gather>(data, indices, axis);
            }
        } else {
            auto axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {1});
            const auto data_4d = data;
            data = std::make_shared<ov::op::v1::Reshape>(
                data, get_dimensions(data.get_node_shared_ptr(), {1, 2, 3}), false);
            // data: [batch, rows, ...], indices: [batch, n] - this is a batched gather
            // (batch_dims=1) along the rows axis. The data and indices batch dims are
            // logically equal (both == n_tokens) but reach this node through independent
            // reshapes, so the GPU plugin's gather shape inference cannot prove
            // data.shape[0] == indices.shape[0] and rejects the node. We must tie both
            // batch dims to the SAME value, and crucially that value must stay DYNAMIC.
            const auto data_ps = data.get_partial_shape();
            const auto idx_ps = indices.get_partial_shape();
            const bool data_batch_static = data_ps.rank().is_static() && data_ps[0].is_static();
            const bool idx_batch_dynamic = idx_ps.rank().is_dynamic() || idx_ps[0].is_dynamic();

            if (data_batch_static && idx_batch_dynamic) {
                // MoE per-expert-scale path: `data` is a statically-tiled REPEAT
                // (ggml_repeat_4d(scale, 1, n_expert, n_tokens, 1)) whose batch dim is a
                // compile-time-constant n_tokens, and every batch slice is IDENTICAL (it was
                // tiled from a single [1, n_expert, 1] scale). `indices` (selected_experts)
                // carries the genuinely dynamic token dim. Broadcasting indices up to the
                // static data batch (the naive fix) would freeze the token dim to the
                // captured prefill length, and that static value then flows through the
                // gather into the residual stream, making every following decoder layer
                // static -> triggers the GPU in-place-concat KV-cache corruption (only
                // layer 0 stays dynamic). A static->dynamic Broadcast cannot expand, so
                // instead collapse the redundant data batch to 1 and broadcast 1->dynamic to
                // match the indices batch. Mathematically identical (the slices are equal),
                // and the whole graph stays dynamic.
                // Take the slice before the tiling: the tiled batch is empty in a ubatch without outputs (gemma-4)
                ov::Output<ov::Node> data_b1;
                if (auto source = get_batch_tile_source(data_4d)) {
                    data_b1 = std::make_shared<ov::op::v1::Reshape>(
                        *source, get_dimensions(std::make_shared<ov::op::v3::ShapeOf>(*source), {1, 2, 3}), false);
                } else {
                    auto zero = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
                    auto one = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
                    auto axis0 = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
                    data_b1 = std::make_shared<ov::op::v8::Slice>(data, zero, one, one, axis0);  // [1, rows, ...]
                }

                auto idx_shape = std::make_shared<ov::op::v3::ShapeOf>(indices, ov::element::i64);
                auto idx_batch = get_dimensions(idx_shape, {0});  // [batch] (dynamic)
                auto data_b1_shape = std::make_shared<ov::op::v3::ShapeOf>(data_b1, ov::element::i64);
                const auto rank = data_ps.rank().get_length();
                std::vector<int> rest_axes;
                for (int a = 1; a < rank; ++a) {
                    rest_axes.push_back(a);
                }
                auto data_rest = get_dimensions(data_b1_shape, rest_axes);  // [rows, ...]
                auto data_target = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{idx_batch, data_rest}, 0);
                data =
                    std::make_shared<ov::op::v3::Broadcast>(data_b1, data_target, ov::op::BroadcastType::BIDIRECTIONAL);
                res = std::make_shared<ov::op::v8::Gather>(data, indices, axis, 1);
            } else {
                // General case: tie the indices batch to the data batch (the data batch is
                // already dynamic, e.g. the routing-weights gather whose data comes from the
                // activations). Broadcast indices to [data_batch, indices_n].
                auto data_shape = std::make_shared<ov::op::v3::ShapeOf>(data, ov::element::i64);
                auto data_batch = get_dimensions(data_shape, {0});  // [batch]
                auto idx_shape = std::make_shared<ov::op::v3::ShapeOf>(indices, ov::element::i64);
                auto idx_n = get_dimensions(idx_shape, {1});  // [n]
                auto idx_target = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{data_batch, idx_n}, 0);
                indices = std::make_shared<ov::op::v3::Broadcast>(indices, idx_target,
                                                                  ov::op::BroadcastType::BIDIRECTIONAL);
                res = std::make_shared<ov::op::v8::Gather>(data, indices, axis, 1);
            }
        }
    } else if (context.is_stateful() && data.get_partial_shape().rank() == 3) {
        auto axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {1});
        res = std::make_shared<ov::op::v8::Gather>(data, indices, axis, 1);
    } else {
        // For a tied embedding the same weight also feeds the lm_head matmul: gather the packed rows and dequantize those, so the dequantized table does not get a second consumer that forces it to be materialized in full.
        // The same holds for a 2-bit u2 table, which the plugins do not gather correctly in compressed form.
        if (auto compressed = gather_compressed_rows(data, indices)) {
            res = compressed;
        } else {
            auto axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {0});
            res = std::make_shared<ov::op::v8::Gather>(data, indices, axis);
        }
    }

    if (res.get_element_type() != context.get_output_type()) {
        res = std::make_shared<ov::op::v0::Convert>(res, context.get_output_type());
    }
    if (!(context.is_stateful())) {
        res = std::make_shared<ov::op::v0::Unsqueeze>(res, ov::op::v0::Constant::create(ov::element::i64, {1}, {0}));
    }
    return rename_outputs_with_suffix({res}, context.get_name());
}

}  // namespace op
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
