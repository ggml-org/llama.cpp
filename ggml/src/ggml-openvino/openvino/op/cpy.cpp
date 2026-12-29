#include "../node_context.h"
#include "../op_table.h"
#include "../utils.h"
#include "ggml-openvino/ggml-openvino-extra.h"

#include <climits>
#include <cstdint>
#include <memory>
#include <numeric>
#include <openvino/core/shape.hpp>
#include <openvino/frontend/exception.hpp>
#include <openvino/op/add.hpp>
#include <openvino/op/concat.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/convert.hpp>
#include <openvino/op/divide.hpp>
#include <openvino/op/gather.hpp>
#include <openvino/op/mod.hpp>
#include <openvino/op/multiply.hpp>
#include <openvino/op/negative.hpp>
#include <openvino/op/range.hpp>
#include <openvino/op/reshape.hpp>
#include <openvino/op/scatter_update.hpp>
#include <openvino/op/shape_of.hpp>
#include <openvino/op/slice.hpp>
#include <openvino/op/squeeze.hpp>
#include <openvino/op/subtract.hpp>
#include <openvino/op/transpose.hpp>
#include <openvino/op/unsqueeze.hpp>
#include <vector>

namespace ov {
namespace frontend {
namespace ggml {
namespace op {

static Output<Node> cpy_buffer(const NodeContext & context) {
    // A static VIEW can already be a Slice. The write offset is relative to the original buffer.
    const auto name = context.get_inplace_op_src();
    return context.has_input(name) ? context.get_input(name) : context.get_input(1);
}

static Output<Node> scatter_cpy(const Output<Node> & base, const Output<Node> & data,
                                const Output<Node> & begin, const Output<Node> & end) {
    auto indices = std::make_shared<ov::op::v4::Range>(
        std::make_shared<ov::op::v0::Squeeze>(begin), std::make_shared<ov::op::v0::Squeeze>(end),
        ov::op::v0::Constant::create(ov::element::i64, {}, {1}), ov::element::i64);
    auto axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {3});
    return std::make_shared<ov::op::v3::ScatterUpdate>(base, indices, data, axis);
}

static OutputVector cpy_buffer_outputs(const NodeContext & context, const Output<Node> & data,
                                       const Output<Node> & updated) {
    if (context.get_output_names().size() == 1) {
        return rename_outputs_with_suffix({updated}, context.get_name());
    }

    // Readers of CPY see the converted block in the destination view's shape, not the full buffer.
    const auto shape = context.get_output_shape().to_shape();
    auto block = std::make_shared<ov::op::v1::Reshape>(
        data, ov::op::v0::Constant::create(ov::element::i64, {shape.size()}, shape), false);
    return rename_outputs_with_suffix({block, updated}, context.get_name());
}

// GGML_OPENVINO_NPU_DECODE_LEAN_STATE: a state write that covers the whole cache (one slot) is the source itself
static bool lean_state_write_is_whole(const NodeContext & context,
                                      const ov::Output<ov::Node> & src,
                                      const ov::Output<ov::Node> & base) {
    return is_lean_state_decode(context) && src.get_partial_shape().is_static() &&
           base.get_partial_shape().is_static() && src.get_shape() == base.get_shape();
}

OutputVector translate_cpy(const NodeContext & context) {
    auto op_case = context.get_op_case();

    if (op_case == 7) {
        // Per-layer scratch flat KV buffer write (e.g. Whisper encoder kv_pad): keep [1, 1, n_ctx, n_state] directly.
        auto src = process_view_input_new(context, 0);
        if (src.get_element_type() != context.get_output_type()) {
            src = std::make_shared<ov::op::v0::Convert>(src, context.get_output_type());
        }
        return rename_outputs_with_suffix({src}, context.get_name());
    }

    auto prepare_flat_kv_src = [&](const ov::Output<ov::Node> & raw_input,
                                   const FlatKvNodeInfo & info) -> ov::Output<ov::Node> {
        auto src = raw_input;
        if (info.is_transposed_v) {
            if (auto tr = ov::as_type_ptr<ov::op::v1::Transpose>(src.get_node_shared_ptr())) {
                src = tr->input_value(0);
                if (auto rs = ov::as_type_ptr<ov::op::v1::Reshape>(src.get_node_shared_ptr());
                    rs && rs->get_input_partial_shape(0) == rs->get_output_partial_shape(0)) {
                    src = rs->input_value(0);
                }
            } else {
                src = std::make_shared<ov::op::v1::Transpose>(
                    src, ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 1, 3, 2}));
            }
        }
        if (src.get_element_type() != context.get_output_type()) {
            src = std::make_shared<ov::op::v0::Convert>(src, context.get_output_type());
        }
        return src;
    };

    if (op_case == 8) {
        // Per-layer 4-D virtual slice write into a flat multi-layer self-attention KV buffer (e.g. Whisper kv_self).
        // Static NPU mode outputs the new KV rows directly for host writeback (avoiding SHAVE ScatterUpdate).
        // Dynamic GPU mode emits ScatterUpdate(past, kv_write_indices, [1, -1, n_heads, head_size], {1}) for StatelessKVFusion.
        auto info = context.get_flat_kv_node_info(-1);
        FRONT_END_OP_CONVERSION_CHECK(info.has_value(), "Missing flat KV slice metadata for CPY op_case 8");
        auto src = prepare_flat_kv_src(process_view_input_new(context, 0), *info);
        auto data_4d = std::make_shared<ov::op::v1::Reshape>(
            src,
            ov::op::v0::Constant::create(ov::element::i64, {4},
                                         std::vector<int64_t>{1, -1, info->n_heads, info->head_size}),
            false);
        if (context.is_static() && !info->write_port_name.empty()) {
            data_4d->set_friendly_name(info->write_port_name);
            return {data_4d};
        }
        auto past = context.get_input(info->port_name);
        auto indices = context.get_input("kv_write_indices");
        auto axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
        auto updated = std::make_shared<ov::op::v3::ScatterUpdate>(past, indices, data_4d, axis);
        updated->set_friendly_name(info->port_name);
        return {updated->output(0)};
    }

    if (op_case == 9) {
        // Write-only per-layer slice of a flat multi-layer KV buffer (e.g. Whisper cross precomputation).
        auto info = context.get_flat_kv_node_info(-1);
        FRONT_END_OP_CONVERSION_CHECK(info.has_value(), "Missing flat KV slice metadata for CPY op_case 9");
        auto input = process_view_input_new(context, 0);
        auto src = prepare_flat_kv_src(input, *info);
        if (src.get_node_shared_ptr() != input.get_node_shared_ptr()) {
            src.get_node_shared_ptr()->set_friendly_name(info->port_name);
        }
        return {src};
    }

    auto input_shape = context.get_input_shape(0);
    auto output_shape = context.get_input_shape(1);

    if (op_case == 11 || op_case == 12) {
        auto base = context.get_input(1);
        auto axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {2});
        auto zero = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
        auto one = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
        auto feature = ov::op::v0::Constant::create(ov::element::i64, {4},
            std::vector<int64_t>{1, 1, -1, output_shape[3].get_length()});
        ov::Output<ov::Node> state_part = context.get_input(0);
        if (op_case == 11) {
            auto source_rows = std::make_shared<ov::op::v8::Gather>(
                std::make_shared<ov::op::v3::ShapeOf>(context.get_input(0), ov::element::i64), axis,
                ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
            auto source_indices = std::make_shared<ov::op::v4::Range>(
                std::make_shared<ov::op::v0::Squeeze>(context.get_input("rs_src_begin_" + context.get_name())),
                std::make_shared<ov::op::v0::Squeeze>(source_rows),
                std::make_shared<ov::op::v0::Squeeze>(one), ov::element::i64);
            state_part = std::make_shared<ov::op::v8::Gather>(context.get_input(0), source_indices,
                ov::op::v0::Constant::create(ov::element::i64, {}, {2}));
        }
        auto states = std::make_shared<ov::op::v1::Reshape>(state_part, feature, false);
        auto rows =
            std::make_shared<ov::op::v8::Gather>(std::make_shared<ov::op::v3::ShapeOf>(states, ov::element::i64), axis,
                                                 ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
        auto indices = std::make_shared<ov::op::v4::Range>(
            std::make_shared<ov::op::v0::Squeeze>(zero), std::make_shared<ov::op::v0::Squeeze>(rows),
            std::make_shared<ov::op::v0::Squeeze>(one), ov::element::i64);
        auto seq_count = context.get_input("rs_seq_count_" + context.get_name());
        auto plane = std::make_shared<ov::op::v1::Divide>(indices, seq_count);
        auto sequence = std::make_shared<ov::op::v1::Mod>(indices, seq_count);
        auto slots = std::make_shared<ov::op::v1::Add>(
            std::make_shared<ov::op::v1::Multiply>(plane, context.get_input("rs_snapshot_stride_" + context.get_name())),
            std::make_shared<ov::op::v1::Add>(sequence, context.get_input("rs_slot_begin_" + context.get_name())));
        auto updated = std::make_shared<ov::op::v3::ScatterUpdate>(
            std::make_shared<ov::op::v1::Reshape>(base, feature, false), slots, states, axis);
        auto result = std::make_shared<ov::op::v1::Reshape>(
            updated, std::make_shared<ov::op::v3::ShapeOf>(base, ov::element::i64), false);
        return rename_outputs_with_suffix({result}, context.get_name());
    }

    if (op_case == 13) {
        // SSM_SCAN final-state writeback: output the written state block and the full updated cache
        auto src = process_view_input_new(context, 0);
        auto base = context.get_input(1);
        if (src.get_element_type() != context.get_output_type()) {
            src = std::make_shared<ov::op::v0::Convert>(src, context.get_output_type());
        }
        auto zero = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
        auto one = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
        auto int_max = ov::op::v0::Constant::create(ov::element::i64, {1}, {INT_MAX});
        auto axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {2});
        auto begin = context.get_input("rs_slot_begin_" + context.get_name());
        auto src_len = std::make_shared<ov::op::v8::Gather>(
            std::make_shared<ov::op::v3::ShapeOf>(src, ov::element::i64), axis,
            ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
        auto end = std::make_shared<ov::op::v1::Add>(begin, src_len);
        auto head_part = std::make_shared<ov::op::v8::Slice>(base, zero, begin, one, axis);
        auto tail_part = std::make_shared<ov::op::v8::Slice>(base, end, int_max, one, axis);
        auto updated = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{head_part, src, tail_part}, 2);
        return rename_outputs_with_suffix({src, updated}, context.get_name());
    }

    if (op_case == 4) {
        auto src = process_view_input_new(context, 0);
        auto base = cpy_buffer(context);
        const int64_t n_elems = static_cast<int64_t>(ov::shape_size(context.get_output_shape().to_shape()));

        const auto output_stride = context.get_output_stride();
        const size_t elem_size = output_stride.empty() ? context.get_output_type().size() : output_stride.back();
        FRONT_END_OP_CONVERSION_CHECK(elem_size > 0, "CPY view update has invalid element size");

        const int64_t begin_val = static_cast<int64_t>(context.get_output_op_offset() / elem_size);
        const int64_t end_val = begin_val + n_elems;

        auto flat_shape = ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{1, 1, 1, -1});
        src = std::make_shared<ov::op::v1::Reshape>(src, flat_shape, false);
        if (src.get_element_type() != context.get_output_type()) {
            src = std::make_shared<ov::op::v0::Convert>(src, context.get_output_type());
        }

        auto flat_base = std::make_shared<ov::op::v1::Reshape>(base, flat_shape, false);
        auto begin = ov::op::v0::Constant::create(ov::element::i64, {1}, {begin_val});
        auto end = ov::op::v0::Constant::create(ov::element::i64, {1}, {end_val});
        Output<Node> updated;
        if (context.get_output_names().size() == 2) {
            // On NPU a Convert shared by Concat and a graph output can leave that output zeroed.
            updated = scatter_cpy(flat_base, src, begin, end);
        } else {
            // A write without local readers needs no per-element indices.
            auto zero = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
            auto int_max = ov::op::v0::Constant::create(ov::element::i64, {1}, {INT_MAX});
            auto one = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
            auto axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {3});
            auto head_part = std::make_shared<ov::op::v8::Slice>(flat_base, zero, begin, one, axis);
            auto tail_part = std::make_shared<ov::op::v8::Slice>(flat_base, end, int_max, one, axis);
            updated = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{head_part, src, tail_part}, 3);
        }
        auto res = std::make_shared<ov::op::v1::Reshape>(
            updated, std::make_shared<ov::op::v3::ShapeOf>(base, ov::element::i64), false);
        return cpy_buffer_outputs(context, src, res);
    }

    // Recurrent state cache writeback into a slot block of the cache. Where the block starts is a
    // runtime input, so the cached model works for any kv head and active sequence count. The
    // result is the full updated cache.
    // op_case 1: gated-delta-net state, op_case 2: conv state, op_case 3: defrag remainder.
    if (op_case == 3 && context.is_static()) {
        // A statically empty remainder leaves the cache unchanged at any slot capacity.
        // NPU rejects zero-size tensors, so avoid a degenerate Slice/Concat chain.
        bool is_empty = false;
        if (input_shape.rank().is_static()) {
            for (const auto & d : input_shape) {
                if (d.is_static() && d.get_length() == 0) {
                    is_empty = true;
                    break;
                }
            }
        }
        if (is_empty) {
            return {context.get_input(1)};
        }
    }
    // op_case 10 consumes native GDN state without rollback snapshots.
    const bool direct_gdn_state = op_case == 10;
    const int writeback_case = direct_gdn_state ? 1 : op_case;
    const std::string slot_begin_name = "rs_slot_begin_" + context.get_name();
    const bool slice_assign = writeback_case >= 1 && writeback_case <= 3 &&
                              context.has_input(slot_begin_name);
    if (slice_assign) {
        const int64_t slot_axis = 2;
        auto zero = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
        auto one = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
        auto int_max = ov::op::v0::Constant::create(ov::element::i64, {1}, {INT_MAX});
        auto axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {slot_axis});
        auto feature = ov::op::v0::Constant::create(ov::element::i64, {4},
                                                    std::vector<int64_t>{1, 1, -1, output_shape[3].get_length()});

        ov::Output<ov::Node> src;
        auto begin = context.get_input(slot_begin_name);
        auto base = context.get_input(1);
        if (writeback_case == 1) {
            if (direct_gdn_state) {
                // Non-rollback GDN publishes state directly as [active_slots, heads, value_dim,
                // key_dim]. Flatten each active slot before updating the cache.
                src = std::make_shared<ov::op::v1::Reshape>(context.get_input(0), feature, false);
            } else {
                // Multi-slot rollback still consumes GGML's packed [attention | state snapshots]
                // layout. Slice the state block using the runtime source offset.
                auto src_begin = context.get_input("rs_src_begin_" + context.get_name());
                auto state_part =
                    std::make_shared<ov::op::v8::Slice>(context.get_input(0), src_begin, int_max, one, axis);
                src = std::make_shared<ov::op::v1::Reshape>(state_part, feature, false);
            }
        } else if (writeback_case == 2) {
            // conv_input is [previous conv state | new tokens]; the snapshot is the conv_kernel_size - 1
            // columns ending at the last *valid* token. Gather (rather than Slice) keeps the output
            // shape static even though the window start is a runtime value.
            auto window_size = (int64_t) input_shape[3].get_length();
            ov::Output<ov::Node> window;
            auto col_axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {3});
            const std::string src_begin_name = "rs_src_begin_" + context.get_name();
            const auto conv_input_shape = context.get_input(0).get_partial_shape();
            const bool conv_input_is_one_token_wider =
                conv_input_shape.rank().is_static() && conv_input_shape.rank().get_length() == 4 &&
                conv_input_shape[3].is_static() && conv_input_shape[3].get_length() == window_size + 1;
            if (context.has_input(src_begin_name)) {
                auto src_begin = context.get_input(src_begin_name);
                std::vector<int64_t> offsets(window_size);
                std::iota(offsets.begin(), offsets.end(), 0);
                auto indices = std::make_shared<ov::op::v1::Add>(
                    src_begin, ov::op::v0::Constant::create(ov::element::i64, {size_t(window_size)}, offsets));
                window = std::make_shared<ov::op::v8::Gather>(context.get_input(0), indices,
                    ov::op::v0::Constant::create(ov::element::i64, {}, {3}));
            } else if (context.is_static() && !context.is_prefill() && conv_input_is_one_token_wider) {
                // single-token decode: the window is always the last columns, a constant Slice
                auto window_begin = ov::op::v0::Constant::create(ov::element::i64, {1}, {-window_size});
                window =
                    std::make_shared<ov::op::v8::Slice>(context.get_input(0), window_begin, int_max, one, col_axis);
            } else if (context.has_input("chunk_valid_len")) {
                std::vector<int64_t> offsets(window_size);
                std::iota(offsets.begin(), offsets.end(), 0);
                auto indices = std::make_shared<ov::op::v1::Add>(
                    ov::op::v0::Constant::create(ov::element::i64, {(size_t) window_size}, offsets),
                    context.get_input("chunk_valid_len"));
                window = std::make_shared<ov::op::v8::Gather>(context.get_input(0), indices, col_axis);
            } else {
                auto window_begin = ov::op::v0::Constant::create(ov::element::i64, {1}, {-window_size});
                window =
                    std::make_shared<ov::op::v8::Slice>(context.get_input(0), window_begin, int_max, one, col_axis);
            }
            const auto base_shape = base.get_partial_shape();
            FRONT_END_OP_CONVERSION_CHECK(base_shape.rank().is_static() && base_shape.rank().get_length() == 4,
                                          "CPY conv state cache update requires rank-4 base cache");
            FRONT_END_OP_CONVERSION_CHECK(base_shape[3].is_static(),
                                          "CPY conv state cache update requires static feature size");
            FRONT_END_OP_CONVERSION_CHECK(input_shape.rank().is_static() && input_shape.rank().get_length() == 4 &&
                                              input_shape[2].is_static() && input_shape[3].is_static(),
                                          "CPY conv state cache update requires static source feature view");

            const int64_t full_feature_size = base_shape[3].get_length();
            FRONT_END_OP_CONVERSION_CHECK(full_feature_size > 0,
                                          "CPY conv state cache update requires a non-empty base cache feature size");
            const int64_t update_feature_size = input_shape[2].get_length() * input_shape[3].get_length();
            const auto output_stride = context.get_output_stride();
            const size_t elem_size = output_stride.empty() ? context.get_output_type().size() : output_stride.back();
            FRONT_END_OP_CONVERSION_CHECK(elem_size > 0,
                                          "CPY conv state cache update has invalid element size");
            const int64_t feature_begin = static_cast<int64_t>(context.get_output_op_offset() / elem_size) %
                                          full_feature_size;
            const int64_t feature_end = feature_begin + update_feature_size;
            FRONT_END_OP_CONVERSION_CHECK(feature_begin >= 0 && feature_end <= full_feature_size,
                                          "CPY conv state cache update feature range is out of bounds");

            auto partial_feature = ov::op::v0::Constant::create(ov::element::i64, {4},
                                                                std::vector<int64_t>{1, 1, -1, update_feature_size});
            src = std::make_shared<ov::op::v1::Reshape>(window, partial_feature, false);
            if (src.get_element_type() != context.get_output_type()) {
                src = std::make_shared<ov::op::v0::Convert>(src, context.get_output_type());
            }

            // GGML_OPENVINO_NPU_DECODE_LEAN_STATE: an update of the whole feature has no head and no tail
            const bool lean_whole_feature =
                is_lean_state_decode(context) && feature_begin == 0 && feature_end == full_feature_size;
            if (!lean_whole_feature) {
                auto src_len = std::make_shared<ov::op::v8::Gather>(
                    std::make_shared<ov::op::v3::ShapeOf>(src, ov::element::i64), axis,
                    ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
                auto slot_end = std::make_shared<ov::op::v1::Add>(begin, src_len);
                auto active_slots = std::make_shared<ov::op::v8::Slice>(base, begin, slot_end, one, axis);

                auto feature_axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {3});
                auto feature_begin_node = ov::op::v0::Constant::create(ov::element::i64, {1}, {feature_begin});
                auto feature_end_node = ov::op::v0::Constant::create(ov::element::i64, {1}, {feature_end});
                auto feature_head = std::make_shared<ov::op::v8::Slice>(active_slots, zero, feature_begin_node, one,
                                                                        feature_axis);
                auto feature_tail = std::make_shared<ov::op::v8::Slice>(active_slots, feature_end_node, int_max, one,
                                                                        feature_axis);
                src = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{feature_head, src, feature_tail}, 3);
            }
        } else {
            // op_case 3: gathered remainder rows already have the cache slot layout [1, 1, extra, feature]
            src = context.get_input(0);
            if (context.get_view_input_size(0) > 0 && !context.is_static()) {
                // build_rs gathers active and extra rows together. The remainder boundary moves
                // with the active sequences, so do not capture the first batch's VIEW offset.

                // gathered rows can be [1, rows, feature]; add the slot axis
                const auto src_rank = src.get_partial_shape().rank();
                if (src_rank.is_static() && src_rank.get_length() == 3) {
                    src = std::make_shared<ov::op::v0::Unsqueeze>(src, zero);
                }
                src = std::make_shared<ov::op::v8::Slice>(src,
                    context.get_input("rs_src_begin_" + context.get_name()), int_max, one, axis);
            } else {
                src = process_view_input_new(context, 0);
            }
        }

        if (src.get_element_type() != context.get_output_type()) {
            src = std::make_shared<ov::op::v0::Convert>(src, context.get_output_type());
        }

        if (lean_state_write_is_whole(context, src, base)) {
            return rename_outputs_with_suffix({src}, context.get_name());
        }

        auto src_len =
            std::make_shared<ov::op::v8::Gather>(std::make_shared<ov::op::v3::ShapeOf>(src, ov::element::i64), axis,
                                                 ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
        auto end = std::make_shared<ov::op::v1::Add>(begin, src_len);
        auto head_part = std::make_shared<ov::op::v8::Slice>(base, zero, begin, one, axis);
        auto tail_part = std::make_shared<ov::op::v8::Slice>(base, end, int_max, one, axis);
        auto res = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{head_part, src, tail_part}, slot_axis);
        return rename_outputs_with_suffix({res}, context.get_name());
    }

    auto input = process_view_input_new(context, 0);

    // K shift of a q8_0 / q4_0 KV cache (llama_kv_cache::build_rope_shift): the whole cache is cast to f32, rotated and copied back. The cache is i8 bytes in the ggml block layout (see GgmlOvDecoder::is_quantized_kvcache).
    const auto src_type = (ggml_type) context.get_input_ggml_type(0);
    const auto dst_type = (ggml_type) context.get_output_ggml_type();
    if (ggml_is_quantized(src_type) && context.get_input_type(0) == ov::element::i8) {
        auto res =
            std::make_shared<ov::op::v0::Convert>(dequantize_kv_rows(input, src_type), context.get_output_type());
        return rename_outputs_with_suffix({res}, context.get_name());
    }
    if (ggml_is_quantized(dst_type) && context.get_output_type() == ov::element::i8) {
        std::vector<int64_t> rows_shape;
        for (const auto & dim : context.get_output_shape()) {
            rows_shape.push_back(dim.is_static() ? dim.get_length() : -1);
        }
        rows_shape.back() = rows_shape.back() / ggml_type_size(dst_type) * ggml_blck_size(dst_type);
        auto rows = std::make_shared<ov::op::v1::Reshape>(
            input, ov::op::v0::Constant::create(ov::element::i64, {rows_shape.size()}, rows_shape), false);
        return rename_outputs_with_suffix({quantize_kv_rows(rows, dst_type)}, context.get_name());
    }

    if (op_case == 5 || op_case == 6) {
        auto dst_stride = context.get_view_input_stride(1, 0);
        size_t offset_bytes = context.get_view_input_offset(1, 0);
        auto n_state = (int64_t) context.get_input_shape(0)[3].get_length();
        auto n_state_c = ov::op::v0::Constant::create(ov::element::i64, {1}, {n_state});
        auto kv_buf = cpy_buffer(context);  // shape {1,1,1,N}

        Output<Node> token_len_per_seq;
        Output<Node> n_write_dyn;
        if (context.has_input("token_len_per_seq")) {
            token_len_per_seq = context.get_input("token_len_per_seq");
            n_write_dyn = std::make_shared<ov::op::v1::Multiply>(token_len_per_seq, n_state_c);
        } else {
            // A flat buffer can have a multi-dimensional destination view.
            const auto count = static_cast<int64_t>(ov::shape_size(context.get_output_shape().to_shape()));
            n_write_dyn = ov::op::v0::Constant::create(ov::element::i64, {1}, {count});
        }
        size_t elem_size = dst_stride[3];
        FRONT_END_OP_CONVERSION_CHECK(elem_size > 0, "CPY KV cache view update has invalid element size");
        int64_t start_elem = (int64_t) (offset_bytes / elem_size);
        // op_case 5: decoder self-attention - write offset advances each step.
        // op_case 6: encoder self-attn or cross-attn - offset fixed at compile time.
        const bool is_decoder_self_attn = (op_case == 5);
        auto ones_c = ov::op::v0::Constant::create(ov::element::i64, {3}, std::vector<int64_t>{1, 1, 1});
        auto new_shape = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{ones_c, n_write_dyn}, 0);

        auto reshaped = std::make_shared<ov::op::v1::Reshape>(input, new_shape, false);
        auto data = std::make_shared<ov::op::v0::Convert>(reshaped, context.get_output_type());
        // Indices [start_elem .. start_elem + n_write) on axis 3 of {1,1,1,N}
        // For decoder self-attention the write offset advances each step, so compute it
        // dynamically from the model inputs: start = (attention_size - token_len_per_seq) * n_state.
        // For encoder self-attn and cross-attn the offset is fixed at graph-compile time.
        ov::Output<ov::Node> start;
        const std::string write_start_name = "kv_write_start_n" + std::to_string(context.get_node_idx());
        if (is_decoder_self_attn && context.has_input(write_start_name)) {
            // the element where the batch's KV slot starts, given at run time (see add_extra_inputs)
            start = context.get_input(write_start_name);
        } else if (is_decoder_self_attn && context.has_input("attention_size") &&
                   context.has_input("token_len_per_seq")) {
            auto attention_size_in = context.get_input("attention_size");
            auto token_len_in = context.get_input("token_len_per_seq");
            auto past_tokens = std::make_shared<ov::op::v1::Subtract>(attention_size_in, token_len_in);
            auto new_start = std::make_shared<ov::op::v1::Multiply>(past_tokens, n_state_c);
            start = std::make_shared<ov::op::v1::Add>(
                new_start, ov::op::v0::Constant::create(ov::element::i64, {1}, {start_elem}));
        } else {
            start = ov::op::v0::Constant::create(ov::element::i64, {1}, {start_elem});
        }
        auto end = std::make_shared<ov::op::v1::Add>(start, n_write_dyn);
        return cpy_buffer_outputs(context, data, scatter_cpy(kv_buf, data, start, end));
    }

    if (input_shape != output_shape) {
        auto new_shape = ov::op::v0::Constant::create(
            ov::element::i64, {static_cast<size_t>(output_shape.rank().get_length())}, output_shape.to_shape());
        input = std::make_shared<ov::op::v1::Reshape>(input, new_shape, false);
    }

    ov::Output<Node> res;
    if (context.get_input_type(0) != context.get_output_type()) {
        res = std::make_shared<ov::op::v0::Convert>(input, context.get_output_type());
    } else {
        res = input;
    }

    if (res.get_node_shared_ptr() == context.get_input(0).get_node_shared_ptr()) {
        return {res};
    }

    return rename_outputs_with_suffix({res}, context.get_name());
}

}  // namespace op
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
