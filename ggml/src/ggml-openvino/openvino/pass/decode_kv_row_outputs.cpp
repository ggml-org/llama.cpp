#include "decode_kv_row_outputs.h"

#include <openvino/core/model.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/convert.hpp>
#include <openvino/op/equal.hpp>
#include <openvino/op/range.hpp>
#include <openvino/op/reshape.hpp>
#include <openvino/op/scatter_update.hpp>
#include <openvino/op/select.hpp>
#include <vector>

namespace ov {
namespace frontend {
namespace ggml {
namespace pass {

bool DecodeKvRowOutputs::run_on_model(const std::shared_ptr<ov::Model> & model) {
    bool changed = false;
    for (const auto & result : model->get_results()) {
        const auto & name = result->get_friendly_name();
        auto scatter = ov::as_type_ptr<ov::op::v3::ScatterUpdate>(result->get_input_node_shared_ptr(0));
        if (!scatter || (name.rfind("cache_k_l", 0) != 0 && name.rfind("cache_v_l", 0) != 0)) {
            continue;
        }
        const auto cache = scatter->input_value(0);
        const auto row = scatter->input_value(2);
        const auto & cache_shape = cache.get_partial_shape();
        // a [1, 1, rows, row_size] cache and one [1, 1, 1, row_size] row, so the scatter axis is 2
        if (!cache_shape.is_static() || cache_shape.size() != 4 ||
            row.get_partial_shape() != ov::PartialShape{1, 1, 1, cache_shape[3]}) {
            continue;
        }
        const int64_t rows = cache_shape[2].get_length();
        auto scalar = [](int64_t value) {
            return ov::op::v0::Constant::create(ov::element::i64, {}, {value});
        };
        auto positions = std::make_shared<ov::op::v1::Reshape>(
            std::make_shared<ov::op::v4::Range>(scalar(0), scalar(rows), scalar(1), ov::element::i64),
            ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{1, 1, rows, 1}), false);
        auto index = std::make_shared<ov::op::v0::Convert>(scatter->input_value(1), ov::element::i64);
        auto is_index = std::make_shared<ov::op::v1::Equal>(positions, index);
        scatter->output(0).replace(std::make_shared<ov::op::v1::Select>(is_index, row, cache));
        // Not the row itself: NPUW puts a Convert that feeds a Result in the group of its input, and the compile fails when the Convert is in another group (gemma-4).
        const auto row_shape =
            ov::op::v0::Constant::create(ov::element::i64, {2}, std::vector<int64_t>{1, cache_shape[3].get_length()});
        result->input(0).replace_source_output(std::make_shared<ov::op::v1::Reshape>(row, row_shape, false));
        changed = true;
    }
    return changed;
}

}  // namespace pass
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
