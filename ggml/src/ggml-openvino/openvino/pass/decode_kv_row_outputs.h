#pragma once

#include <openvino/pass/pass.hpp>

namespace ov {
namespace frontend {
namespace ggml {
namespace pass {

// The NPU runs ScatterUpdate out of place, so a decode model copies the whole KV cache to write one row.
// This pass makes each KV cache Result that a one-row ScatterUpdate feeds output only the new row.
// Attention reads Select(position == index, row, cache), which has the same values as the scatter.
// The host copies each row into its cache (write_kv_rows in utils.cpp).
class DecodeKvRowOutputs : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("ov::frontend::ggml::pass::DecodeKvRowOutputs")

    bool run_on_model(const std::shared_ptr<ov::Model> & model) override;
};

}  // namespace pass
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
