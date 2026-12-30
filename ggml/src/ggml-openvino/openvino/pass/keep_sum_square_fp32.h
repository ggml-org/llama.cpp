#pragma once

#include <openvino/pass/matcher_pass.hpp>
#include <openvino/pass/pass.hpp>

namespace ov {
namespace frontend {
namespace ggml {
namespace pass {

// GPU runs f32 graphs in f16; ReduceSum(x*x) overflows f16 (max 65504) for large rows, e.g. the
// Gemma 3n gaussian_topk std and altup magnitudes. Keep x*x -> ReduceSum [-> * k] [-> Sqrt [-> a * s / norm]]
// in f32, fenced by Converts so the f32 region does not spread to the rest of the graph.
class KeepSumSquareFP32 : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ov::frontend::ggml::pass::KeepSumSquareFP32")
    KeepSumSquareFP32();
};

// Gemma 3's residual stream exceeds the f16 range (near 3e5 in gemma-3-4b). The GPU plugin keeps it in f32 only
// where it is an Add of an Add and a post-norm, so turn get_rows(a + b) on it into get_rows(a) + get_rows(b).
class GatherResidualAddends : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("ov::frontend::ggml::pass::GatherResidualAddends")
    bool run_on_model(const std::shared_ptr<ov::Model> & model) override;
};

// The graph of a draft model (DFlash, DSpark) returns token ids as f32 and ids above 65504 overflow f16. Keep the cast
// from integer and the ops that only move data between it and a model output in f32.
class KeepTokenIdsFP32 : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("ov::frontend::ggml::pass::KeepTokenIdsFP32")
    bool run_on_model(const std::shared_ptr<ov::Model> & model) override;
};

}  // namespace pass
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
