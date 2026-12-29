#include "utils.h"

#include "ggml-impl.h"
#include "ggml-openvino/ggml-openvino-extra.h"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <ctime>
#include <memory>
#include <openvino/op/abs.hpp>
#include <openvino/op/add.hpp>
#include <openvino/op/bitwise_and.hpp>
#include <openvino/op/bitwise_right_shift.hpp>
#include <openvino/op/bucketize.hpp>
#include <openvino/op/clamp.hpp>
#include <openvino/op/concat.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/convert.hpp>
#include <openvino/op/cos.hpp>
#include <openvino/op/divide.hpp>
#include <openvino/op/equal.hpp>
#include <openvino/op/floor.hpp>
#include <openvino/op/gather.hpp>
#include <openvino/op/greater_eq.hpp>
#include <openvino/op/less.hpp>
#include <openvino/op/logical_or.hpp>
#include <openvino/op/maximum.hpp>
#include <openvino/op/multiply.hpp>
#include <openvino/op/negative.hpp>
#include <openvino/op/range.hpp>
#include <openvino/op/reduce_max.hpp>
#include <openvino/op/reduce_min.hpp>
#include <openvino/op/pad.hpp>
#include <openvino/op/reshape.hpp>
#include <openvino/op/round.hpp>
#include <openvino/op/scatter_update.hpp>
#include <openvino/op/select.hpp>
#include <openvino/op/shape_of.hpp>
#include <openvino/op/sin.hpp>
#include <openvino/op/slice.hpp>
#include <openvino/op/split.hpp>
#include <openvino/op/squeeze.hpp>
#include <openvino/op/subtract.hpp>
#include <openvino/op/transpose.hpp>
#include <openvino/op/unsqueeze.hpp>
#include <openvino/op/variadic_split.hpp>
#include <openvino/op/util/precision_sensitive_attribute.hpp>
#include <string>

namespace ov {
namespace frontend {
namespace ggml {

ov::Output<Node> vision_reshape_target(const NodeContext & context) {
    auto runtime = context.get_input("vision_shape_" + context.get_name());
    const auto pattern = context.get_vision_reshape_pattern();
    ov::OutputVector dimensions;
    for (size_t axis = 0; axis < pattern.size(); ++axis) {
        if (pattern[axis] == -2) {
            dimensions.push_back(std::make_shared<ov::op::v8::Gather>(runtime,
                ov::op::v0::Constant::create(ov::element::i64, {1}, {int64_t(axis)}),
                ov::op::v0::Constant::create(ov::element::i64, {}, {0})));
        } else {
            dimensions.push_back(ov::op::v0::Constant::create(ov::element::i64, {1}, {pattern[axis]}));
        }
    }
    return std::make_shared<ov::op::v0::Concat>(dimensions, 0);
}

std::vector<float> bilinear_antialias_projection(size_t input_size, size_t output_size, bool transpose) {
    std::vector<float> weights(input_size * output_size, 0.0f);
    const float scale = static_cast<float>(output_size) / input_size;
    const float support = std::max(1.0f, 1.0f / scale);
    const float invscale = 1.0f / support;
    for (size_t out = 0; out < output_size; ++out) {
        const float center = (static_cast<float>(out) + 0.5f) / scale;
        const auto start = static_cast<int64_t>(center - support + 0.5f);
        const auto end = static_cast<int64_t>(center + support + 0.5f);
        const size_t begin = start > 0 ? static_cast<size_t>(start) : 0;
        const size_t finish = end > 0 ? std::min<size_t>(end, input_size) : 0;
        float sum = 0.0f;
        for (size_t in = begin; in < finish; ++in) {
            const float weight = std::max(1.0f - std::abs((static_cast<float>(in) - center + 0.5f) * invscale), 0.0f);
            weights[transpose ? in * output_size + out : out * input_size + in] = weight;
            sum += weight;
        }
        if (sum > 0.0f) {
            for (size_t in = begin; in < finish; ++in) {
                weights[transpose ? in * output_size + out : out * input_size + in] /= sum;
            }
        }
    }
    return weights;
}

void num_inputs_check(const NodeContext & context, size_t min_inputs, size_t max_inputs) {
    auto input_size = context.get_input_size();
    FRONT_END_OP_CONVERSION_CHECK(input_size >= min_inputs, "Got less inputs than expected");
    FRONT_END_OP_CONVERSION_CHECK(input_size <= max_inputs, "Got more inputs than expected");
}

std::shared_ptr<ov::Node> get_dimensions(const std::shared_ptr<ov::op::v3::ShapeOf> & shape,
                                         const std::vector<int> & dims) {
    using namespace ov::op;
    const auto zero = v0::Constant::create(ov::element::i32, ov::Shape{}, {0});
    const auto dims_const = v0::Constant::create(ov::element::i32, ov::Shape{dims.size()}, dims);
    return std::make_shared<v8::Gather>(shape, dims_const, zero);
}

std::shared_ptr<ov::Node> get_dimensions(const std::shared_ptr<ov::Node> & node, const std::vector<int> & dims) {
    return get_dimensions(std::make_shared<ov::op::v3::ShapeOf>(node), dims);
}

OutputVector rename_outputs_with_suffix(const OutputVector & outputs, const std::string & suffix) {
    for (const auto & output : outputs) {
        auto node = output.get_node_shared_ptr();
        std::string name = node->get_friendly_name();
        name += "_";
        name += suffix;
        node->set_friendly_name(name);
        // Uncomment to dump every node's inferred shape (used to hunt down dynamic dims on NPU).
        // std::cout << name << "  " << output.get_partial_shape() << std::endl;
    }
    return outputs;
}

namespace {
ov::Output<ov::Node> rope_yarn_ramp_mix(int num_elements, const float corr_dims[2], float ext_factor) {
    std::vector<float> dim_ids_vec(num_elements);
    std::iota(dim_ids_vec.begin(), dim_ids_vec.end(), 0.0f);
    auto dim_ids = ov::op::v0::Constant::create(ov::element::f32, Shape{1, 1, 1, (size_t) num_elements}, dim_ids_vec);
    auto corr_low = ov::op::v0::Constant::create(ov::element::f32, Shape{1, 1, 1, 1}, {corr_dims[0]});
    auto corr_high = ov::op::v0::Constant::create(ov::element::f32, Shape{1, 1, 1, 1}, {corr_dims[1]});
    auto denom = std::make_shared<ov::op::v1::Maximum>(
        std::make_shared<ov::op::v1::Subtract>(corr_high, corr_low),
        ov::op::v0::Constant::create(ov::element::f32, Shape{1, 1, 1, 1}, {0.001f}));
    auto ramp_y =
        std::make_shared<ov::op::v1::Divide>(std::make_shared<ov::op::v1::Subtract>(dim_ids, corr_low), denom);
    auto ramp_clamped = std::make_shared<ov::op::v0::Clamp>(ramp_y, 0.0f, 1.0f);
    // rope_yarn_ramp returns (1 - clamp(y)), so invert before scaling
    auto one = ov::op::v0::Constant::create(ov::element::f32, Shape{1, 1, 1, 1}, {1.0f});
    auto ramp_inverted = std::make_shared<ov::op::v1::Subtract>(one, ramp_clamped);
    auto ext_factor_node = ov::op::v0::Constant::create(ov::element::f32, Shape{}, {ext_factor});
    auto ramp_mix = std::make_shared<ov::op::v1::Multiply>(ramp_inverted, ext_factor_node);
    return ramp_mix;
}

}  // namespace

std::pair<ov::Output<Node>, ov::Output<Node>> make_sin_cos(int32_t * rope_params,
                                                           std::shared_ptr<ov::Node> inp_pos,
                                                           std::shared_ptr<ov::Node> rope_freqs_weight,
                                                           int mode,
                                                           int64_t head_dim) {
    constexpr int TYPE_IMROPE = 2;
    constexpr int TYPE_VISION = 3;
    constexpr int TYPE_MROPE = 4;

    const bool is_imrope = (mode == TYPE_IMROPE);
    const bool is_vision = (mode == TYPE_VISION);
    const bool is_mrope = (mode == TYPE_MROPE);
    const bool is_multi = is_imrope || is_vision || is_mrope;

    if (is_multi) {
        inp_pos = std::make_shared<ov::op::v0::Convert>(inp_pos, ov::element::f32);
        auto pos_shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{5}, {0, 0, 0, 4, -1});
        inp_pos = std::make_shared<ov::op::v1::Reshape>(inp_pos, pos_shape, true);
        auto pos_transpose_shape =
            std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{5}, std::vector<int64_t>{0, 1, 2, 4, 3});
        inp_pos = std::make_shared<ov::op::v1::Transpose>(inp_pos, pos_transpose_shape);
    } else {
        inp_pos = std::make_shared<ov::op::v0::Convert>(inp_pos, ov::element::f32);
        auto pos_perm =
            std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{4}, std::vector<int64_t>{0, 3, 1, 2});
        inp_pos = std::make_shared<ov::op::v1::Transpose>(inp_pos, pos_perm);
    }

    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;
    const int n_dims = rope_params[1];
    const size_t n_dims_half = n_dims >> 1;
    const bool truncate = rope_params[3] == 0;
    const int n_ctx_orig = rope_params[4];
    memcpy(&freq_base, rope_params + 5, sizeof(float));
    memcpy(&freq_scale, rope_params + 6, sizeof(float));
    memcpy(&ext_factor, rope_params + 7, sizeof(float));
    memcpy(&attn_factor, rope_params + 8, sizeof(float));
    memcpy(&beta_fast, rope_params + 9, sizeof(float));
    memcpy(&beta_slow, rope_params + 10, sizeof(float));

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    Output<Node> theta;
    float mscale = attn_factor;
    if (is_multi) {
        const size_t num_pairs = is_vision ? (n_dims > 0 ? (size_t) n_dims : (size_t) (head_dim / 2)) : n_dims_half;
        int sections[4];
        memcpy(sections, rope_params + 11, sizeof(int) * 4);
        int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if (sect_dims <= 0) {
            sect_dims = num_pairs;
        }
        int sec_w = sections[0] + sections[1];
        int sec_e = sec_w + sections[2];
        std::vector<int64_t> gather_indices(num_pairs);
        std::vector<float> factor(num_pairs);
        for (size_t j = 0; j < num_pairs; j++) {
            int sector = j % sect_dims;
            int plane = 0;
            if (is_imrope) {
                if (sector % 3 == 1 && sector < 3 * sections[1]) {
                    plane = 1;
                } else if (sector % 3 == 2 && sector < 3 * sections[2]) {
                    plane = 2;
                } else if (sector % 3 == 0 && sector < 3 * sections[0]) {
                    plane = 0;
                } else {
                    plane = 3;
                }
                factor[j] = std::pow(theta_scale, j);
            } else if (is_vision) {
                int p_idx = 0;
                if (sector < sections[0]) {
                    plane = 0;
                    p_idx = sector;
                } else if (sector < sections[0] + sections[1]) {
                    plane = 1;
                    p_idx = sector - sections[0];
                } else if (sector < sec_w + sections[2]) {
                    plane = 2;
                    p_idx = sector - sec_w;
                } else {
                    plane = 3;
                    p_idx = sector - sec_e;
                }
                factor[j] = std::pow(theta_scale, p_idx);
            } else {
                if (sector >= sections[0] && sector < sec_w) {
                    plane = 1;
                } else if (sector >= sec_w && sector < sec_e) {
                    plane = 2;
                } else if (sector >= sec_e) {
                    plane = 3;
                } else {
                    plane = 0;
                }
                factor[j] = std::pow(theta_scale, j);
            }
            gather_indices[j] = plane;
        }
        auto gather_indices_const =
            std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{num_pairs}, gather_indices);
        auto gather_axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {4});
        inp_pos = std::make_shared<ov::op::v8::Gather>(inp_pos, gather_indices_const, gather_axis);
        Output<Node> factor_node =
            std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{num_pairs}, factor);
        if (rope_freqs_weight) {
            Output<Node> rope_factors = std::make_shared<ov::op::v8::Slice>(
                rope_freqs_weight,
                ov::op::v0::Constant::create(ov::element::i64, {1}, {0}),
                ov::op::v0::Constant::create(ov::element::i64, {1}, {(int64_t) num_pairs}),
                ov::op::v0::Constant::create(ov::element::i64, {1}, {1}),
                ov::op::v0::Constant::create(ov::element::i64, {1}, {rope_freqs_weight->get_output_partial_shape(0).rank().get_length() - 1}));
            rope_factors = std::make_shared<ov::op::v1::Reshape>(
                rope_factors,
                ov::op::v0::Constant::create(ov::element::i64, {1}, {(int64_t) num_pairs}),
                false);
            factor_node = std::make_shared<ov::op::v1::Divide>(factor_node, rope_factors);
        }
        auto theta_extrap = std::make_shared<ov::op::v1::Multiply>(inp_pos, factor_node);
        auto theta_interp = std::make_shared<ov::op::v1::Multiply>(
            theta_extrap, ov::op::v0::Constant::create(ov::element::f32, {1}, {freq_scale}));
        if (ext_factor == 0.0f) {
            theta = theta_interp;
        } else {
            float corr_dims[2];
            ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, truncate, corr_dims);
            auto ramp_mix = rope_yarn_ramp_mix(num_pairs, corr_dims, ext_factor);
            Output<Node> one = ov::op::v0::Constant::create(ov::element::f32, Shape{1, 1, 1, 1}, {1.0f});
            auto one_minus_ramp = std::make_shared<ov::op::v1::Subtract>(one, ramp_mix);
            theta = std::make_shared<ov::op::v1::Add>(
                std::make_shared<ov::op::v1::Multiply>(theta_interp, one_minus_ramp),
                std::make_shared<ov::op::v1::Multiply>(theta_extrap, ramp_mix));
            mscale *= (1.0f + 0.1f * std::log(1.0f / freq_scale));
        }
    } else {
        std::vector<float> factor(n_dims_half);
        Output<Node> freq_factors;
        float corr_dims[2];
        ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, truncate, corr_dims);
        factor[0] = 1.0f;
        for (size_t i = 1; i < factor.size(); i++) {
            factor[i] = theta_scale * factor[i - 1];
        }
        freq_factors =
            std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{1, 1, 1, factor.size()}, factor);
        if (rope_freqs_weight) {
            Output<Node> rope_factors = std::make_shared<ov::op::v8::Slice>(
                rope_freqs_weight,
                ov::op::v0::Constant::create(ov::element::i64, {1}, {0}),
                ov::op::v0::Constant::create(ov::element::i64, {1}, {(int64_t) n_dims_half}),
                ov::op::v0::Constant::create(ov::element::i64, {1}, {1}),
                ov::op::v0::Constant::create(ov::element::i64, {1}, {rope_freqs_weight->get_output_partial_shape(0).rank().get_length() - 1}));
            rope_factors = std::make_shared<ov::op::v1::Reshape>(
                rope_factors,
                ov::op::v0::Constant::create(ov::element::i64, {4}, {(int64_t) 1, (int64_t) 1, (int64_t) 1, (int64_t) n_dims_half}),
                false);
            freq_factors = std::make_shared<ov::op::v1::Divide>(freq_factors, rope_factors);
        }

        auto theta_extrap = std::make_shared<ov::op::v1::Multiply>(freq_factors, inp_pos);
        auto theta_interp = std::make_shared<ov::op::v1::Multiply>(
            theta_extrap, ov::op::v0::Constant::create(ov::element::f32, {1}, {freq_scale}));

        if (ext_factor == 0.0f) {
            theta = theta_interp;
        } else {
            auto ramp_mix = rope_yarn_ramp_mix(n_dims_half, corr_dims, ext_factor);
            Output<Node> one = ov::op::v0::Constant::create(ov::element::f32, Shape{1, 1, 1, 1}, {1.0f});
            auto one_minus_ramp = std::make_shared<ov::op::v1::Subtract>(one, ramp_mix);

            theta =
                std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::Multiply>(theta_interp, one_minus_ramp),
                                                  std::make_shared<ov::op::v1::Multiply>(theta_extrap, ramp_mix));
            mscale *= (1.0f + 0.1f * std::log(1.0f / freq_scale));
        }
    }

    // Keep the ROPE ANGLE in f32 even under INFERENCE_PRECISION_HINT=f16.
    //
    // Everything above builds theta = pos * freq_factors with a declared f32 type, but a declared
    // element type is not an execution precision: under the f16 hint the GPU plugin compresses these
    // subgraphs to f16 anyway. theta's magnitude IS the token position, so at position 6525 it lands
    // where f16 spacing is 4 and the value is not even representable. Worse, a model whose freq_base
    // and head_dim make factor[0] == 1.0 exactly feeds the raw position in as the top-frequency
    // angle, so an absolute error of 1-2 becomes an error of 1-2 RADIANS -- up to a third of a cycle. Sin/Cos of an angle wrong by radians is not approximately
    // right, it is arbitrary, and trig amplifies the error without bound.
    //
    // Measured on a large decoder-only model at inp_pos=6525, same device, f16 vs f32 execution: the
    // whole Q/K projection chain is clean at rel ~1e-4, then Cos jumps to rel 0.124 and Sin to 0.155,
    // and K right after the rotation carries rel 0.081. The error is depth-dependent because f16
    // spacing grows with magnitude: sin rel is 0.006 at position 512 and 0.16 at 6525.
    //
    // mark_as_precision_sensitive disables fp16 compression of the subgraph feeding an input, which is
    // exactly the guarantee needed. Marking Sin/Cos's input covers the whole theta chain back to the
    // Convert of inp_pos. The cost is negligible: theta is a few dozen values per token, against the
    // matmuls that dominate. The rotation itself and everything downstream stay f16.
    //
    // Off by default; GGML_OPENVINO_ROPE_SINCOS=device_f32 turns it on. It changes the RoPE of every model, it is validated on one model on the GPU only, and on an f32 path the round trip below makes cos and sin less accurate.
    const bool pin_angle = ggml_openvino_rope_sincos() == ggml_openvino_rope_sincos_mode::DEVICE_F32;

    auto cos_op = std::make_shared<ov::op::v0::Cos>(theta);
    auto sin_op = std::make_shared<ov::op::v0::Sin>(theta);
    if (pin_angle) {
        ov::mark_as_precision_sensitive(cos_op->input(0));
        ov::mark_as_precision_sensitive(sin_op->input(0));
    }
    Output<Node> cos_theta = cos_op;
    Output<Node> sin_theta = sin_op;

    if (mscale != 1.0f) {
        auto mscale_node = ov::op::v0::Constant::create(ov::element::f32, Shape{}, {mscale});

        auto cos_scaled = std::make_shared<ov::op::v1::Multiply>(cos_theta, mscale_node);
        auto sin_scaled = std::make_shared<ov::op::v1::Multiply>(sin_theta, mscale_node);
        // Mark this Constant's input too. Marking only Sin/Cos keeps those nodes f32 but leaves the
        // sibling mscale Constant to be compressed to f16, and the pass does not reconcile the pair,
        // so compilation fails with "Arguments do not have the same element type".
        if (pin_angle) {
            ov::mark_as_precision_sensitive(cos_scaled->input(1));
            ov::mark_as_precision_sensitive(sin_scaled->input(1));
        }
        cos_theta = cos_scaled;
        sin_theta = sin_scaled;
    }

    // Close the f32 island explicitly with an f16 round trip.
    //
    // ConvertPrecision does not insert the boundary Convert: with only the marking above, the f32
    // region propagates forward through the shape-only ops of the cos/sin expansion and then collides
    // with f16 data in the rotation, so the type mismatch just moves one step down the graph.
    //
    // Rounding the RESULT of the trig is harmless -- cos/sin are in [-1,1], where f16 spacing is ~6e-4,
    // the ordinary f16 cost accepted everywhere else. What must not be rounded is the ANGLE, which the
    // marking above protects. So this spends the cheap rounding to buy a type-consistent graph: the
    // chain from inp_pos through Sin/Cos stays f32, everything downstream is f16, and the transition is
    // a node we control rather than one the pass has to infer.
    //
    // Declared types are f32 on both sides at build time, so the frontend sees no type change. On an
    // f32 path (the CPU device in test-backend-ops) the two Converts still round cos and sin to f16.
    if (pin_angle) {
        auto pin_boundary = [](Output<Node> x) -> Output<Node> {
            auto down = std::make_shared<ov::op::v0::Convert>(x, ov::element::f16);
            return std::make_shared<ov::op::v0::Convert>(down, ov::element::f32);
        };
        cos_theta = pin_boundary(cos_theta);
        sin_theta = pin_boundary(sin_theta);
    }

    return std::make_pair(sin_theta, cos_theta);
}

ov::Output<ov::Node> process_view_input(const NodeContext & context, int input_index, int slice_len, int axis) {
    // Only works for VIEW operations that does a non-strided slice with optional reshape on the slice result.
    // The function only does the slice part, the reshape (if any) should be handled by the caller.
    auto input = context.get_input(input_index);
    size_t view_offset;
    std::memcpy(&view_offset, context.get_input_op_params(input_index), sizeof(view_offset));
    auto src_stride = context.get_input_stride(input_index);

    int64_t slice_start = view_offset / src_stride[3];
    int64_t slice_end = slice_start + slice_len;

    auto begin = ov::op::v0::Constant::create(ov::element::i64, {1}, {slice_start});
    auto end = ov::op::v0::Constant::create(ov::element::i64, {1}, {slice_end});
    auto stride = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
    auto axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {axis});
    auto sliced = std::make_shared<ov::op::v8::Slice>(input, begin, end, stride, axes);
    return sliced;
}

namespace {

// Gather rows of a 2-bit u2 Constant [N, K/G, G] (make_int2_weights) and unpack them to i32 codes. The GPU gather kernels have no u2 input, so gather whole rows of the packed bytes and unpack only those (LSB-first, 4 codes per byte).
std::shared_ptr<ov::Node> gather_u2_rows(const std::shared_ptr<ov::op::v0::Constant> & cnst,
                                         const ov::Output<ov::Node> & indices,
                                         size_t idx_rank) {
    const auto & shape = cnst->get_shape();
    if (shape.size() != 3 || shape[2] % 4 != 0) {
        return nullptr;
    }
    auto packed = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{shape[0], shape[1], shape[2] / 4},
                                                         cnst->get_data_ptr(), cnst);
    auto axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {0});
    auto rows = std::make_shared<ov::op::v8::Gather>(packed, indices, axis);
    auto bytes = std::make_shared<ov::op::v0::Unsqueeze>(
        std::make_shared<ov::op::v0::Convert>(rows, ov::element::i32),
        ov::op::v0::Constant::create(ov::element::i64, {1}, {-1}));
    auto shifted = std::make_shared<ov::op::v15::BitwiseRightShift>(
        bytes, ov::op::v0::Constant::create(ov::element::i32, {4}, {0, 2, 4, 6}));
    auto codes = std::make_shared<ov::op::v13::BitwiseAnd>(
        shifted, ov::op::v0::Constant::create(ov::element::i32, {}, {3}));
    std::vector<int64_t> target(idx_rank, 0);
    target.push_back(static_cast<int64_t>(shape[1]));
    target.push_back(static_cast<int64_t>(shape[2]));
    return std::make_shared<ov::op::v1::Reshape>(
        codes, ov::op::v0::Constant::create(ov::element::i64, {target.size()}, target), true);
}

// Walk a dequantization chain, gathering `indices` out of every leaf Constant that is indexed by
// the gathered axis, and rebuild the chain on top of the gathered rows. Only the node types
// make_intX_weights emits are recognized; anything else aborts the rewrite (nullptr).
std::shared_ptr<ov::Node> rebuild_on_gathered_rows(const ov::Output<ov::Node> & out,
                                                   const ov::Output<ov::Node> & indices,
                                                   int64_t rows,
                                                   size_t idx_rank,
                                                   bool & saw_compressed,
                                                   size_t depth) {
    static constexpr size_t max_depth = 8;
    if (depth > max_depth) {
        return nullptr;
    }
    auto node = out.get_node_shared_ptr();

    if (auto cnst = ov::as_type_ptr<ov::op::v0::Constant>(node)) {
        const auto & shape = cnst->get_shape();
        const auto type = cnst->get_element_type();
        if (type == ov::element::u4 || type == ov::element::i4 || type == ov::element::u8 ||
            type == ov::element::i8) {
            saw_compressed = true;
        }
        if (type == ov::element::u2) {
            saw_compressed = true;
            return static_cast<int64_t>(shape[0]) == rows ? gather_u2_rows(cnst, indices, idx_rank) : nullptr;
        }
        if (shape.empty() || static_cast<int64_t>(shape[0]) != rows) {
            // Scalar or already-broadcast operand (e.g. a single zero point): share it unchanged.
            return cnst;
        }
        auto axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {0});
        return std::make_shared<ov::op::v8::Gather>(cnst, indices, axis);
    }

    if (auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(node)) {
        // The only Reshape in the chain collapses the group axis back into the row, [N,K/G,G] ->
        // [N,K]. On gathered rows the leading N becomes the index dims, so keep those and collapse
        // whatever remains.
        const auto & ps = reshape->get_output_partial_shape(0);
        if (ps.rank().is_dynamic() || ps.rank().get_length() != 2) {
            return nullptr;
        }
        auto input = rebuild_on_gathered_rows(reshape->input_value(0), indices, rows, idx_rank,
                                              saw_compressed, depth + 1);
        if (!input) {
            return nullptr;
        }
        std::vector<int64_t> target(idx_rank, 0);
        target.push_back(-1);
        auto target_shape = ov::op::v0::Constant::create(ov::element::i64, {target.size()}, target);
        return std::make_shared<ov::op::v1::Reshape>(input, target_shape, true);
    }

    if (ov::is_type<ov::op::v0::Convert>(node) || ov::is_type<ov::op::v1::Multiply>(node) ||
        ov::is_type<ov::op::v1::Subtract>(node)) {
        ov::OutputVector args;
        args.reserve(node->get_input_size());
        for (size_t i = 0; i < node->get_input_size(); i++) {
            auto arg = rebuild_on_gathered_rows(node->input_value(i), indices, rows, idx_rank,
                                                saw_compressed, depth + 1);
            if (!arg) {
                return nullptr;
            }
            args.push_back(arg);
        }
        return node->clone_with_new_inputs(args);
    }

    return nullptr;
}

bool has_u2_leaf(const ov::Output<ov::Node> & out, size_t depth = 0) {
    auto node = out.get_node_shared_ptr();
    if (auto cnst = ov::as_type_ptr<ov::op::v0::Constant>(node)) {
        return cnst->get_element_type() == ov::element::u2;
    }
    if (depth > 8 || !(ov::is_type<ov::op::v1::Reshape>(node) || ov::is_type<ov::op::v0::Convert>(node) ||
                       ov::is_type<ov::op::v1::Multiply>(node) || ov::is_type<ov::op::v1::Subtract>(node))) {
        return false;
    }
    for (const auto & input : node->input_values()) {
        if (has_u2_leaf(input, depth + 1)) {
            return true;
        }
    }
    return false;
}

}  // namespace

std::shared_ptr<ov::Node> gather_compressed_rows(const ov::Output<ov::Node> & weights,
                                                 const ov::Output<ov::Node> & indices) {
    // Below this the dequantized table is small enough that the extra nodes are not worth it.
    static constexpr int64_t min_elements = 1 << 20;

    const auto & ps = weights.get_partial_shape();
    const auto & idx_ps = indices.get_partial_shape();
    if (ps.rank().is_dynamic() || ps.rank().get_length() != 2 || ps[0].is_dynamic() ||
        ps[1].is_dynamic() || idx_ps.rank().is_dynamic()) {
        return nullptr;
    }
    // a u2 table takes this path at any size: some GPU plugins (OpenVINO 2026.4) turn a dequantized u2 table plus Gather into GatherCompressed, which reads u2 wrongly
    if (ps[0].get_length() * ps[1].get_length() < min_elements && !has_u2_leaf(weights)) {
        return nullptr;
    }

    bool saw_compressed = false;
    auto gathered = rebuild_on_gathered_rows(weights, indices, ps[0].get_length(),
                                             idx_ps.rank().get_length(), saw_compressed, 0);
    return saw_compressed ? gathered : nullptr;
}

bool is_pruned_mask_name(const std::string & name) {
    static const std::string suffix = "_pruned";
    return name.size() > suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
}

ov::Output<ov::Node> get_kq_mask_input(const NodeContext & context, size_t input_index) {
    const auto & input_name = context.get_input_names()[input_index];
    const bool pruned = is_pruned_mask_name(input_name);
    const std::string name = pruned ? input_name.substr(0, input_name.size() - std::string("_pruned").size()) : input_name;
    const std::string sliced = name == "self_kq_mask_swa"                  ? "KQ_mask_swa_sliced" :
                               name == "self_kq_mask" || name == "KQ_mask" ? "KQ_mask_sliced" :
                                                                             std::string();
    ov::Output<ov::Node> mask;
    if (!sliced.empty() && context.has_input(sliced)) {
        mask = context.get_input(sliced);
    } else if (pruned) {
        mask = context.get_input(name);
    } else {
        return context.get_input(input_index);
    }
    if (!pruned) {
        return mask;
    }
    // gemma-4's KV-shared layers: the rows of their output tokens, gathered from the input mask (see
    // ModelParams::pruned_masks)
    auto ids = std::make_shared<ov::op::v1::Reshape>(context.get_input("inp_prune_ids"),
                                                     ov::op::v0::Constant::create(ov::element::i64, {1}, {-1}), false);
    const auto rank = mask.get_partial_shape().rank();
    FRONT_END_OP_CONVERSION_CHECK(rank.is_static() && rank.get_length() >= 2, "Expected a static mask rank");
    auto axis = ov::op::v0::Constant::create(ov::element::i64, {}, {rank.get_length() - 2});
    return std::make_shared<ov::op::v8::Gather>(mask, ids, axis);
}

ov::Output<ov::Node> process_view_input_new(const NodeContext & context, int input_index) {
    auto input = context.get_input(input_index);

    // Check if this input has view inputs
    size_t view_input_size = context.get_view_input_size(input_index);
    if (view_input_size == 0) {
        // No view inputs, return the input as is
        return input;
    }

    // A VIEW over the packed SSM_SCAN output selects one whole Concat part: y at offset 0, the
    // final state after it. The y length is token-dependent, so a static Slice of the flat
    // tensor would bake in the captured token count; return the native part instead.
    if (view_input_size == 1 && input.get_node_shared_ptr()->get_rt_info().count(GGML_OV_SSM_SCAN_PACKED)) {
        const bool is_y = context.get_view_input_offset(input_index, 0) == 0;
        auto part = input.get_node_shared_ptr()->input_value(is_y ? 0 : 1).get_node_shared_ptr()->input_value(0);
        if (is_y) {
            // y keeps its native [n_seqs, n_tokens, n_head, head_dim] layout
            return part;
        }
        // state [n_seqs, n_head, head_dim, d_state] -> view layout [1, 1, n_seqs, d_state * d_inner]
        auto n_seqs = get_dimensions(std::make_shared<ov::op::v3::ShapeOf>(part, ov::element::i64), {0});
        auto target = std::make_shared<ov::op::v0::Concat>(
            ov::OutputVector{ov::op::v0::Constant::create(ov::element::i64, {2}, {1, 1}), n_seqs,
                             ov::op::v0::Constant::create(ov::element::i64, {1}, {-1})},
            0);
        return std::make_shared<ov::op::v1::Reshape>(part, target, false);
    }

    // A translated VIEW is authoritative; packed-projection slicing applies only to its unresolved base.
    const auto view_name = context.get_view_input_name(input_index, 0);
    const auto base_name = context.get_view_input_src_name(input_index, view_input_size - 1);
    if (context.has_input(view_name) &&
        (!context.has_input(base_name) || context.get_input(view_name) != context.get_input(base_name))) {
        return input;
    }

    // The two head splits below read the view's dim 1 as heads. With one token, a plain column split (LFM2's
    // [n, n_tokens] of [3n, n_tokens]) has the same shapes and strides, so they apply only when dim 1 is not the
    // token dim.
    const bool head_split = context.get_view_input_dynamic_dim(input_index, 0) != 1;

    // Integer router views can share these strides when their row count is zero.
    // Packed projections can store query and gate in separate halves of each head.
    if (!context.is_static() && view_input_size == 1 && input.get_element_type().is_real() && head_split) {
        const auto source = context.get_view_input_src_ggml_shape(input_index, 0);
        const auto view = context.get_view_input_ggml_shape(input_index, 0);
        const auto source_stride = context.get_view_input_src_stride(input_index, 0);
        const auto view_stride = context.get_view_input_stride(input_index, 0);
        if (source.size() == 4 && view.size() == 4 && source_stride.size() == 4 && view_stride.size() == 4 &&
            source[0] == 1 && source[1] == 1 && view[0] == 1 && view[1] == source[2] &&
            view[2] > 0 && view[3] > 0 && source_stride[3] > 0 &&
            view_stride[1] == source_stride[2] && view_stride[3] == source_stride[3] &&
            view_stride[2] % source_stride[3] == 0) {
            const size_t head_width = view_stride[2] / source_stride[3];
            const auto offset = context.get_view_input_offset(input_index, 0);
            const auto source_offset = context.get_view_input_src_offset(input_index, 0);
            if (head_width > view[3] && source[3] % head_width == 0 && source[3] / head_width == view[2] &&
                offset >= source_offset && (offset - source_offset) % source_stride[3] == 0) {
                const size_t begin = (offset - source_offset) / source_stride[3];
                if (begin <= head_width - view[3]) {
                    auto heads = std::make_shared<ov::op::v1::Reshape>(input,
                        ov::op::v0::Constant::create(ov::element::i64, {4},
                            std::vector<int64_t>{1, -1, int64_t(view[2]), int64_t(head_width)}), false);
                    auto part = std::make_shared<ov::op::v8::Slice>(heads,
                        ov::op::v0::Constant::create(ov::element::i64, {1}, {begin}),
                        ov::op::v0::Constant::create(ov::element::i64, {1}, {begin + view[3]}),
                        ov::op::v0::Constant::create(ov::element::i64, {1}, {1}),
                        ov::op::v0::Constant::create(ov::element::i64, {1}, {3}));
                    return part;
                }
            }
        }
    }

    if (!context.is_static() && view_input_size == 1 && input.get_element_type().is_real() && head_split) {
        const auto source = context.get_view_input_src_ggml_shape(input_index, 0);
        const auto view = context.get_view_input_ggml_shape(input_index, 0);
        const auto source_stride = context.get_view_input_src_stride(input_index, 0);
        const auto view_stride = context.get_view_input_stride(input_index, 0);
        if (source.size() == 4 && view.size() == 4 && source_stride.size() == 4 && view_stride.size() == 4 &&
            input.get_partial_shape().rank().is_static() && input.get_partial_shape().rank().get_length() == 4 &&
            source[0] == 1 && view[0] == source[1] && view[1] == source[2] && view[3] > 0 &&
            view[2] <= source[3] / view[3] &&
            view_stride[0] == source_stride[1] && view_stride[1] == source_stride[2] &&
            view_stride[3] == source_stride[3]) {
            const auto offset = context.get_view_input_offset(input_index, 0);
            const auto source_offset = context.get_view_input_src_offset(input_index, 0);
            if (offset >= source_offset && source_stride[3] > 0 &&
                (offset - source_offset) % source_stride[3] == 0) {
                const int64_t begin = (offset - source_offset) / source_stride[3];
                const int64_t width = view[2] * view[3];
                if (begin <= int64_t(source[3]) - width) {
                    auto sliced = std::make_shared<ov::op::v8::Slice>(input,
                        ov::op::v0::Constant::create(ov::element::i64, {1}, {begin}),
                        ov::op::v0::Constant::create(ov::element::i64, {1}, {begin + width}),
                        ov::op::v0::Constant::create(ov::element::i64, {1}, {1}),
                        ov::op::v0::Constant::create(ov::element::i64, {1}, {3}));
                    auto prefix = std::make_shared<ov::op::v8::Gather>(
                        std::make_shared<ov::op::v3::ShapeOf>(input, ov::element::i64),
                        ov::op::v0::Constant::create(ov::element::i64, {2}, {1, 2}),
                        ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
                    auto shape = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{prefix,
                        ov::op::v0::Constant::create(ov::element::i64, {2},
                            std::vector<int64_t>{int64_t(view[2]), int64_t(view[3])})}, 0);
                    return std::make_shared<ov::op::v1::Reshape>(sliced, shape, false);
                }
            }
        }
    }

    // A VIEW that regroups one contiguous span of every source row, e.g. the z/x/B/C splits of the
    // fused mamba projections: [head_dim, n_head, nt, ns] over [d_in_proj, nt, ns] rows. The span
    // dims are packed and the remaining dims carry the source's outer strides, so the view is a
    // Slice of the source's innermost axis plus a Reshape.
    if (!context.is_static() && view_input_size == 1 && input.get_element_type().is_real()) {
        const auto source = context.get_view_input_src_ggml_shape(input_index, 0);
        const auto view = context.get_view_input_ggml_shape(input_index, 0);
        const auto source_stride = context.get_view_input_src_stride(input_index, 0);
        const auto view_stride = context.get_view_input_stride(input_index, 0);
        const auto in_rank = input.get_partial_shape().rank();
        const size_t nd = view.size();
        if (nd == 4 && source.size() == nd && view_stride.size() == nd && source_stride.size() == nd &&
            in_rank.is_static() && in_rank.get_length() == static_cast<int64_t>(nd) &&
            view_stride[nd - 1] == source_stride[nd - 1] && source_stride[nd - 1] > 0) {
            const size_t es = source_stride[nd - 1];
            int j = static_cast<int>(nd) - 1;
            size_t span = 1;
            while (j >= 0 && view_stride[j] == span * es) {
                span *= view[j];
                --j;
            }
            // at least two packed dims replace the source's innermost dim; a one-dim span keeps the
            // source rank and is handled by the generic paths below
            const int shift = static_cast<int>(nd) - 2 - j;
            bool matches = j >= 0 && shift >= 1;
            for (int t = 0; matches && t <= j; ++t) {
                matches = view[t] == source[t + shift] && view_stride[t] == source_stride[t + shift];
            }
            for (int t = 0; matches && t < shift; ++t) {
                matches = source[t] == 1;
            }
            const size_t offset = context.get_view_input_offset(input_index, 0);
            const size_t src_offset = context.get_view_input_src_offset(input_index, 0);
            if (matches && offset >= src_offset && (offset - src_offset) % es == 0) {
                const int64_t begin = static_cast<int64_t>((offset - src_offset) / es);
                if (begin + static_cast<int64_t>(span) <= static_cast<int64_t>(source[nd - 1])) {
                    auto sliced = std::make_shared<ov::op::v8::Slice>(
                        input, ov::op::v0::Constant::create(ov::element::i64, {1}, {begin}),
                        ov::op::v0::Constant::create(ov::element::i64, {1}, {begin + static_cast<int64_t>(span)}),
                        ov::op::v0::Constant::create(ov::element::i64, {1}, {1}),
                        ov::op::v0::Constant::create(ov::element::i64, {1}, {static_cast<int64_t>(nd) - 1}));
                    const auto view_ov_shape = context.get_view_input_ov_shape(input_index, 0);
                    std::vector<int64_t> pattern(nd);
                    size_t dynamic_dims = 0;
                    for (size_t i = 0; i < nd; ++i) {
                        if (view_ov_shape.rank().is_static() && view_ov_shape[i].is_static()) {
                            pattern[i] = view_ov_shape[i].get_length();
                        } else {
                            pattern[i] = -1;
                            ++dynamic_dims;
                        }
                    }
                    if (dynamic_dims > 1) {
                        for (size_t i = 0; i < nd; ++i) {
                            pattern[i] = static_cast<int64_t>(view[i]);
                        }
                    }
                    return std::make_shared<ov::op::v1::Reshape>(
                        sliced, ov::op::v0::Constant::create(ov::element::i64, {nd}, pattern), false);
                }
            }
        }
    }

    // A row range of a 2D weight (BERT's token type row): slice the rows of the [rows, row_size] Constant
    if (view_input_size == 1 && input.get_partial_shape().rank().is_static() &&
        input.get_partial_shape().rank().get_length() == 2 &&
        ov::is_type<ov::op::v0::Constant>(input.get_node_shared_ptr())) {
        const auto view = context.get_view_input_ggml_shape(input_index, 0);
        const auto source = context.get_view_input_src_ggml_shape(input_index, 0);
        const auto view_stride = context.get_view_input_stride(input_index, 0);
        const auto source_stride = context.get_view_input_src_stride(input_index, 0);
        const size_t offset = context.get_view_input_offset(input_index, 0);
        const size_t source_offset = context.get_view_input_src_offset(input_index, 0);
        if (view.size() == 4 && source.size() == 4 && view[0] == 1 && view[1] == 1 && view[3] == source[3] &&
            view_stride.size() == 4 && source_stride.size() == 4 && view_stride[2] == source_stride[2] &&
            source_stride[2] > 0 && offset >= source_offset && (offset - source_offset) % source_stride[2] == 0) {
            const int64_t begin = (offset - source_offset) / source_stride[2];
            if (begin + int64_t(view[2]) <= int64_t(source[2])) {
                return std::make_shared<ov::op::v8::Slice>(
                    input, ov::op::v0::Constant::create(ov::element::i64, {1}, {begin}),
                    ov::op::v0::Constant::create(ov::element::i64, {1}, {begin + int64_t(view[2])}),
                    ov::op::v0::Constant::create(ov::element::i64, {1}, {1}),
                    ov::op::v0::Constant::create(ov::element::i64, {1}, {0}));
            }
        }
    }

    // If translate_view already resolved this VIEW (produced a Slice), the input
    // will already have the expected shape - skip re-slicing.
    //
    // Two notions of "matches" are accepted per axis:
    //   - both dims static and equal, OR
    //   - both dims dynamic.
    // The dynamic case matters for the MoE expert-plane views: translate_view now emits a
    // DYNAMIC-token slice (so the token dim is not frozen). An all-static-only check would
    // see the dynamic token dim, decide the shapes "don't match", and fall through to
    // re-slice/flatten the already-resolved view (a Reshape to the full flattened
    // n_expert_used*n_embd tail, which then conflicts with the single-plane input). Treat a
    // dynamic-vs-dynamic axis as matching so the already-resolved view is reused as-is.
    //
    // A third case matters for split-model MoE fragments: translate_view resolves the
    // expert-plane view against the fragment's INPUT parameter. When the graph is split
    // the token axis of that parameter may already be concrete (static n_tokens) even
    // though get_view_input_ov_shape() still reports it as dynamic (-1). The resolved
    // view is then static [1,1,n_tokens,n_embd] while `expected` is [1,1,?,n_embd].
    // An "expected dynamic, actual static" axis is a valid concretization of the SAME
    // resolved view, so treat it as matching too. Falling through to process_single_view
    // here would re-slice/re-flatten the already-resolved single-plane view against the
    // recorded (multi-plane) source strides and emit a constant-target Reshape whose baked
    // dims no longer divide the concretized input -> "dimensions do not evenly divide".
    // A fourth case matters for stateful execution: `expected` comes from ggml metadata and is
    // always GGML_MAX_DIMS ranks, but stateful drops the leading size-1 batch dim, so the
    // resolved view is one rank lower. Compare the common trailing dims and require the
    // leading expected dims we skip to be 1. Without this the rank test below never matches on
    // the stateful path and every already-resolved MoE expert-plane view is re-sliced.
    auto expected_ov_shape = context.get_view_input_ov_shape(input_index, 0);
    auto expected_ggml_shape = context.get_view_input_ggml_shape(input_index, 0);
    auto actual_shape = input.get_partial_shape();
    if (expected_ov_shape.rank().is_static() && actual_shape.rank().is_static() &&
        expected_ov_shape.rank().get_length() >= actual_shape.rank().get_length()) {
        const int64_t n_actual = actual_shape.rank().get_length();
        const int64_t shift = expected_ov_shape.rank().get_length() - n_actual;
        bool shapes_match = true;
        for (int64_t i = 0; i < shift; ++i) {
            if (!expected_ov_shape[i].is_static() || expected_ov_shape[i].get_length() != 1) {
                shapes_match = false;
                break;
            }
        }
        for (int64_t i = 0; i < n_actual && shapes_match; ++i) {
            const auto & exp = expected_ov_shape[i + shift];
            const bool both_dynamic = exp.is_dynamic() && actual_shape[i].is_dynamic();
            const bool both_static_equal =
                exp.is_static() && actual_shape[i].is_static() && exp == actual_shape[i];
            // expected dynamic, actual static: the resolved view already carries the
            // concrete size for this fragment; reuse it rather than re-materializing,
            // but only when the concrete size matches the view's captured size (not an
            // unsliced source of a different length, e.g. Qwen3-ASR dropping pad tokens).
            const bool expected_dyn_actual_static =
                exp.is_dynamic() && actual_shape[i].is_static() &&
                expected_ggml_shape.size() == static_cast<size_t>(expected_ov_shape.rank().get_length()) &&
                actual_shape[i].get_length() == static_cast<int64_t>(expected_ggml_shape[i + shift]);
            if (!both_dynamic && !both_static_equal && !expected_dyn_actual_static) {
                shapes_match = false;
                break;
            }
        }
        if (shapes_match) {
            return input;
        }
    }

    // In static mode, use Split instead of Slice for single-dimension reductions.
    // This ensures NPUW's FOLD doesn't parametrize per-layer slice indices (which
    // would introduce dynamic shapes). A shared Split node sits outside the repeated
    // subgraph boundary; each layer receives one of its output ports.
    // The dynamic GPU path uses it too: a StridedSlice costs a full shape inference per run on GPU, a Split output does
    // not (gemma-4 slices its per-layer embeddings this way, once per layer)
    const bool dynamic_split = !context.is_static() && ggml_openvino_is_gpu();
    if ((context.is_static() || dynamic_split) && view_input_size == 1) {
        auto view_stride_v = context.get_view_input_stride(input_index, 0);
        auto view_src_stride_v = context.get_view_input_src_stride(input_index, 0);
        auto view_ggml_shape = context.get_view_input_ggml_shape(input_index, 0);
        auto view_src_ggml_shape = context.get_view_input_src_ggml_shape(input_index, 0);
        auto view_offset = context.get_view_input_offset(input_index, 0);
        auto view_src_offset = context.get_view_input_src_offset(input_index, 0);

        size_t ndims = view_ggml_shape.size();
        std::vector<int> diff_dims;
        if (view_src_ggml_shape.size() == ndims) {
            for (size_t i = 0; i < ndims; ++i) {
                if (view_ggml_shape[i] != view_src_ggml_shape[i]) {
                    diff_dims.push_back(static_cast<int>(i));
                }
            }
        }

        if (diff_dims.size() == 1) {
            int split_dim = diff_dims[0];
            int64_t num_splits = static_cast<int64_t>(view_src_ggml_shape[split_dim]);
            int64_t chunk_size = static_cast<int64_t>(view_ggml_shape[split_dim]);

            // Only apply when slicing exactly 1 element from a multi-element dimension
            if (chunk_size == 1 && num_splits > 1) {
                // Check suffix strides match (dimensions after split_dim)
                bool suffix_ok = view_stride_v.size() == view_src_stride_v.size();
                if (suffix_ok) {
                    for (size_t i = static_cast<size_t>(split_dim) + 1; i < ndims; ++i) {
                        if (view_stride_v[i] != view_src_stride_v[i]) {
                            suffix_ok = false;
                            break;
                        }
                    }
                }

                if (suffix_ok && view_src_stride_v[split_dim] > 0) {
                    size_t relative_offset = view_offset >= view_src_offset ? view_offset - view_src_offset : 0;
                    int64_t split_index = static_cast<int64_t>(relative_offset / view_src_stride_v[split_dim]);

                    // the view must be exactly one Split output: offset on a chunk boundary, the strides of all
                    // other dims with more than one element equal
                    bool exact_chunk = relative_offset % view_src_stride_v[split_dim] == 0;
                    for (size_t i = 0; i < ndims && exact_chunk; ++i) {
                        exact_chunk = i == static_cast<size_t>(split_dim) || view_ggml_shape[i] == 1 ||
                                      view_stride_v[i] == view_src_stride_v[i];
                    }
                    // num_splits is the captured source size: on a dynamic axis (e.g. the token axis of DSpark's
                    // result_norm, read one block position at a time) the graph is reused with other sizes, and
                    // each Split output would then hold several rows or the wrong one
                    const auto input_shape = input.get_partial_shape();
                    const int64_t split_axis = input_shape.rank().is_static() ?
                                                   split_dim - (int64_t) ndims + input_shape.rank().get_length() :
                                                   -1;
                    const bool split_axis_static = split_axis >= 0 && input_shape[split_axis].is_static() &&
                                                   input_shape[split_axis].get_length() == num_splits;
                    if (split_index >= 0 && split_index < num_splits &&
                        (!dynamic_split || (exact_chunk && split_axis_static))) {
                        // one Split per output port. It keeps its input alive, so only keep a weak reference to it on the input
                        auto src_node = input.get_node_shared_ptr();
                        std::string rt_key =
                            "split_dim_" + std::to_string(split_dim) + "_" + std::to_string(input.get_index());
                        auto & rt_info = src_node->get_rt_info();
                        std::shared_ptr<ov::Node> split_node;
                        if (rt_info.count(rt_key) != 0) {
                            split_node = rt_info[rt_key].as<std::weak_ptr<ov::Node>>().lock();
                        }
                        if (split_node == nullptr) {
                            const int64_t axis = dynamic_split ? split_axis : split_dim;
                            auto axis_const = ov::op::v0::Constant::create(ov::element::i64, {}, {axis});
                            split_node =
                                std::make_shared<ov::op::v1::Split>(input, axis_const, static_cast<size_t>(num_splits));
                            split_node->set_friendly_name(src_node->get_friendly_name() + "_split");
                            rt_info[rt_key] = std::weak_ptr<ov::Node>(split_node);
                        }
                        return split_node->output(static_cast<size_t>(split_index));
                    }
                }
            }
        }
    }

    // Lambda function to process a single view operation
    auto process_single_view = [is_static = context.is_static()](
                                   ov::Output<ov::Node> current, size_t view_offset,
                                   const std::vector<size_t> & view_stride, const ov::Shape & view_ggml_shape,
                                   const ov::PartialShape & view_ov_shape, const std::string & view_name,
                                   size_t view_src_offset, const std::vector<size_t> & view_src_stride,
                                   const ov::Shape & view_src_ggml_shape) -> ov::Output<ov::Node> {
        // Stateful execution drops a leading size-1 axis, so `current` can be one rank lower
        // than the ggml shape metadata (view_stride/view_ggml_shape, always GGML_MAX_DIMS
        // entries) assumes. Shift any axis index built from that metadata down by the
        // difference before using it as an OV Slice axis.
        const auto current_rank = current.get_partial_shape().rank();
        const int axis_shift = current_rank.is_static() ?
                                    static_cast<int>(view_stride.size()) - static_cast<int>(current_rank.get_length()) :
                                    0;

        auto build_reshape_pattern = [](const ov::PartialShape & target_ov_shape,
                                        const ov::Shape & target_ggml_shape) -> std::vector<int64_t> {
            const size_t ndims = target_ggml_shape.size();
            std::vector<int64_t> reshape_pattern(ndims);
            size_t dynamic_dims = 0;

            if (target_ov_shape.rank().is_static() &&
                target_ov_shape.rank().get_length() == static_cast<int64_t>(ndims)) {
                for (size_t i = 0; i < ndims; ++i) {
                    if (target_ov_shape[i].is_static()) {
                        reshape_pattern[i] = target_ov_shape[i].get_length();
                    } else {
                        reshape_pattern[i] = -1;
                        ++dynamic_dims;
                    }
                }
            } else {
                dynamic_dims = 2;
            }

            if (dynamic_dims > 1) {
                for (size_t i = 0; i < ndims; ++i) {
                    reshape_pattern[i] = static_cast<int64_t>(target_ggml_shape[i]);
                }
            }

            return reshape_pattern;
        };

        auto build_prefix_tail_reshape_pattern = [](const ov::PartialShape & target_ov_shape,
                                                    const ov::Shape & target_ggml_shape, size_t prefix_dims,
                                                    int64_t tail_dim) -> std::vector<int64_t> {
            std::vector<int64_t> reshape_pattern(prefix_dims + 1);
            size_t dynamic_dims = 0;

            if (target_ov_shape.rank().is_static() &&
                target_ov_shape.rank().get_length() == static_cast<int64_t>(target_ggml_shape.size())) {
                for (size_t i = 0; i < prefix_dims; ++i) {
                    if (target_ov_shape[i].is_static()) {
                        reshape_pattern[i] = target_ov_shape[i].get_length();
                    } else {
                        reshape_pattern[i] = -1;
                        ++dynamic_dims;
                    }
                }
            } else {
                dynamic_dims = 2;
            }

            if (dynamic_dims > 1) {
                for (size_t i = 0; i < prefix_dims; ++i) {
                    reshape_pattern[i] = static_cast<int64_t>(target_ggml_shape[i]);
                }
            }

            reshape_pattern[prefix_dims] = tail_dim;
            return reshape_pattern;
        };

        const bool same_stride = view_stride == view_src_stride;
        const bool same_ggml_shape = view_ggml_shape == view_src_ggml_shape;

        if (same_stride && same_ggml_shape) {
            return current;
        }

        if (same_stride) {
            const size_t relative_offset = view_offset >= view_src_offset ? view_offset - view_src_offset : 0;
            const size_t ndims = view_stride.size();

            std::vector<int> diff_dims;
            if (view_ggml_shape.size() == ndims && view_src_ggml_shape.size() == ndims) {
                for (size_t i = 0; i < ndims; ++i) {
                    if (view_ggml_shape[i] != view_src_ggml_shape[i]) {
                        diff_dims.push_back(static_cast<int>(i));
                    }
                }
            }

            if (diff_dims.size() == 1) {
                const int slice_dim = diff_dims[0];
                const int64_t dim_size = static_cast<int64_t>(view_src_ggml_shape[slice_dim]);

                if (view_stride[slice_dim] > 0 && relative_offset % view_stride[slice_dim] == 0) {
                    const int64_t begin_val = static_cast<int64_t>((relative_offset / view_stride[slice_dim]) %
                                                                   static_cast<size_t>(dim_size));
                    const int64_t end_val = begin_val + static_cast<int64_t>(view_ggml_shape[slice_dim]);

                    if (begin_val >= 0 && end_val <= dim_size) {
                        auto sliced = std::make_shared<ov::op::v8::Slice>(
                            current, ov::op::v0::Constant::create(ov::element::i64, {1}, {begin_val}),
                            ov::op::v0::Constant::create(ov::element::i64, {1}, {end_val}),
                            ov::op::v0::Constant::create(ov::element::i64, {1}, {1}),
                            ov::op::v0::Constant::create(ov::element::i64, {1}, {slice_dim - axis_shift}));

                        // In a static graph a rank-preserving slice (diff_dims has one entry) already has the view
                        // shape. Skip the Reshape: its target bakes the static chunk size into the token axis, which
                        // is wrong after the output-ids GET_ROWS of the last layer (1 token in the prefill graph).
                        const bool rank_kept = is_static && current_rank.is_static() &&
                                               static_cast<size_t>(current_rank.get_length()) == ndims;
                        if (view_ov_shape.is_static() && !rank_kept) {
                            auto reshaped = std::make_shared<ov::op::v1::Reshape>(
                                sliced,
                                ov::op::v0::Constant::create(ov::element::i64, {ndims}, view_ov_shape.to_shape()),
                                false);
                            reshaped->set_friendly_name(view_name);
                            return reshaped;
                        }

                        sliced->set_friendly_name(view_name);
                        return sliced;
                    }
                }

                int64_t tail_src_elems = 1;
                int64_t tail_dst_elems = 1;
                for (size_t i = slice_dim; i < ndims; ++i) {
                    tail_src_elems *= static_cast<int64_t>(view_src_ggml_shape[i]);
                    tail_dst_elems *= static_cast<int64_t>(view_ggml_shape[i]);
                }

                const size_t elem_stride = view_stride[ndims - 1];
                int64_t tail_begin = 0;
                if (elem_stride > 0) {
                    tail_begin =
                        static_cast<int64_t>((relative_offset / elem_stride) % static_cast<size_t>(tail_src_elems));
                }
                const int64_t tail_end = tail_begin + tail_dst_elems;

                if (tail_begin >= 0 && tail_end <= tail_src_elems) {
                    std::vector<int64_t> flat_shape;
                    flat_shape.reserve(slice_dim);
                    for (int i = 0; i < slice_dim; ++i) {
                        flat_shape.push_back(static_cast<int64_t>(view_src_ggml_shape[i]));
                    }
                    flat_shape.push_back(tail_src_elems);
                    const size_t flat_ndims = flat_shape.size();

                    auto flat = std::make_shared<ov::op::v1::Reshape>(
                        current, ov::op::v0::Constant::create(ov::element::i64, {flat_ndims}, flat_shape), false);

                    auto sliced = std::make_shared<ov::op::v8::Slice>(
                        flat, ov::op::v0::Constant::create(ov::element::i64, {1}, {tail_begin}),
                        ov::op::v0::Constant::create(ov::element::i64, {1}, {tail_end}),
                        ov::op::v0::Constant::create(ov::element::i64, {1}, {1}),
                        ov::op::v0::Constant::create(ov::element::i64, {1}, {slice_dim}));

                    if (view_ov_shape.is_static()) {
                        auto reshaped = std::make_shared<ov::op::v1::Reshape>(
                            sliced, ov::op::v0::Constant::create(ov::element::i64, {ndims}, view_ov_shape.to_shape()),
                            false);
                        reshaped->set_friendly_name(view_name);
                        return reshaped;
                    }

                    sliced->set_friendly_name(view_name);
                    return sliced;
                }
            }

            std::vector<int64_t> begin(ndims, 0);
            std::vector<int64_t> end(ndims, 0);
            std::vector<int64_t> step(ndims, 1);
            std::vector<int64_t> axes(ndims, 0);

            size_t remaining_offset = relative_offset;
            for (size_t i = 0; i < ndims; ++i) {
                axes[i] = static_cast<int64_t>(i);
                if (view_stride[i] > 0) {
                    begin[i] = static_cast<int64_t>(remaining_offset / view_stride[i]);
                    remaining_offset %= view_stride[i];
                }
                end[i] = begin[i] + static_cast<int64_t>(view_ggml_shape[i]);
            }

            bool in_bounds = view_src_ggml_shape.size() == ndims && view_ggml_shape.size() == ndims;
            if (in_bounds) {
                for (size_t i = 0; i < ndims; ++i) {
                    if (end[i] > static_cast<int64_t>(view_src_ggml_shape[i])) {
                        in_bounds = false;
                        break;
                    }
                }
            }

            if (in_bounds && remaining_offset == 0) {
                auto sliced = std::make_shared<ov::op::v8::Slice>(
                    current, ov::op::v0::Constant::create(ov::element::i64, {ndims}, begin),
                    ov::op::v0::Constant::create(ov::element::i64, {ndims}, end),
                    ov::op::v0::Constant::create(ov::element::i64, {ndims}, step),
                    ov::op::v0::Constant::create(ov::element::i64, {ndims}, axes));

                sliced->set_friendly_name(view_name);
                return sliced;
            }
        } else {
            bool same_rank = view_stride.size() == view_src_stride.size() &&
                             view_ggml_shape.size() == view_src_ggml_shape.size() &&
                             view_stride.size() == view_ggml_shape.size();
            const size_t relative_offset = view_offset >= view_src_offset ? view_offset - view_src_offset : 0;

            if (same_rank) {
                const size_t ndims = view_ggml_shape.size();
                std::vector<int> diff_dims;
                for (size_t i = 0; i < ndims; ++i) {
                    if (view_ggml_shape[i] != view_src_ggml_shape[i]) {
                        diff_dims.push_back(static_cast<int>(i));
                    }
                }

                if (diff_dims.size() == 1) {
                    const size_t slice_dim = static_cast<size_t>(diff_dims[0]);
                    bool suffix_stride_match = true;
                    for (size_t i = slice_dim + 1; i < ndims; ++i) {
                        if (view_stride[i] != view_src_stride[i]) {
                            suffix_stride_match = false;
                            break;
                        }
                    }

                    if (suffix_stride_match && view_src_stride[slice_dim] > 0 &&
                        relative_offset % view_src_stride[slice_dim] == 0) {
                        const int64_t begin_val = static_cast<int64_t>(relative_offset / view_src_stride[slice_dim]);
                        const int64_t end_val = begin_val + static_cast<int64_t>(view_ggml_shape[slice_dim]);
                        const int64_t dim_size = static_cast<int64_t>(view_src_ggml_shape[slice_dim]);

                        if (begin_val >= 0 && end_val <= dim_size) {
                            auto sliced = std::make_shared<ov::op::v8::Slice>(
                                current, ov::op::v0::Constant::create(ov::element::i64, {1}, {begin_val}),
                                ov::op::v0::Constant::create(ov::element::i64, {1}, {end_val}),
                                ov::op::v0::Constant::create(ov::element::i64, {1}, {1}),
                                ov::op::v0::Constant::create(ov::element::i64, {1}, {static_cast<int64_t>(slice_dim)}));
                            sliced->set_friendly_name(view_name);
                            return sliced;
                        }
                    }
                }
            }

            // A view that reads the first cells of a single-sequence cache [1, 1, cells, row] with each cell one whole
            // row, e.g. MLA's K view [1, n_kv, 1 (n_head_kv), 576]. With the cache input sliced to the cells in use,
            // this is a reshape that keeps the cell axis dynamic.
            if (same_rank && relative_offset == 0 && view_ggml_shape.size() >= 2 && view_ov_shape.rank().is_static() &&
                view_ov_shape.rank().get_length() == static_cast<int64_t>(view_ggml_shape.size()) &&
                current.get_partial_shape().rank().is_static() &&
                current.get_partial_shape().rank().get_length() == static_cast<int64_t>(view_ggml_shape.size())) {
                const size_t ndims = view_ggml_shape.size();
                const size_t row_stride = view_src_stride[ndims - 2];
                bool src_rows = view_src_stride[ndims - 1] == view_stride[ndims - 1];
                for (size_t i = 0; i + 2 < ndims && src_rows; ++i) {
                    src_rows = view_src_ggml_shape[i] == 1;
                }
                int cell_axis = -1;
                for (size_t i = 0; i < ndims && src_rows; ++i) {
                    if (view_stride[i] == row_stride && view_ov_shape[i].is_dynamic()) {
                        cell_axis = static_cast<int>(i);
                    }
                }
                bool one_row_per_cell = cell_axis >= 0;
                size_t inner_bytes = view_stride[ndims - 1];
                for (size_t i = 0; i < ndims && one_row_per_cell; ++i) {
                    if (static_cast<int>(i) < cell_axis) {
                        one_row_per_cell = view_ggml_shape[i] == 1;
                    } else if (static_cast<int>(i) > cell_axis) {
                        inner_bytes *= view_ggml_shape[i];
                    }
                }
                if (one_row_per_cell && inner_bytes == row_stride) {
                    auto reshape_pattern = build_reshape_pattern(view_ov_shape, view_ggml_shape);
                    auto reshaped = std::make_shared<ov::op::v1::Reshape>(
                        current,
                        ov::op::v0::Constant::create(ov::element::i64, {reshape_pattern.size()}, reshape_pattern),
                        false);
                    reshaped->set_friendly_name(view_name);
                    return reshaped;
                }
            }

            if (same_rank && axis_shift == 0) {
                // 1D sliding-window view (overlapping windows): expand one source axis into [n_windows, window_size]
                // using Slice + Reshape + Concat (ceil(window_size / step) contiguous chunks). Avoids materializing
                // huge Gather index constants (e.g. 2048x512 in mtmd_audio_log_mel, which triggers NPU TDR).
                // Must run before the same_num_elements plain-Reshape check because n_windows * window_size can equal
                // the padded source length (e.g. gemma4a K/V block extraction).
                const size_t ndims = view_ggml_shape.size();
                for (size_t win_axis = 1; win_axis < ndims; ++win_axis) {
                    const size_t batch_axis = win_axis - 1;
                    if (view_ggml_shape[batch_axis] <= 1 || view_src_ggml_shape[batch_axis] != 1 ||
                        view_ggml_shape[win_axis] == 0 || view_src_stride[win_axis] == 0 ||
                        view_stride[win_axis] != view_src_stride[win_axis] ||
                        view_stride[batch_axis] == 0 || view_stride[batch_axis] % view_src_stride[win_axis] != 0) {
                        continue;
                    }
                    const size_t step = view_stride[batch_axis] / view_src_stride[win_axis];
                    const size_t win_size = view_ggml_shape[win_axis];
                    const size_t n_win = view_ggml_shape[batch_axis];
                    if (step >= win_size) {
                        continue;
                    }
                    bool dims_ok = true;
                    for (size_t d = 0; d < batch_axis && dims_ok; ++d) {
                        dims_ok = (view_ggml_shape[d] == 1 && view_src_ggml_shape[d] == 1);
                    }
                    for (size_t d = win_axis + 1; d < ndims && dims_ok; ++d) {
                        dims_ok = (view_ggml_shape[d] == view_src_ggml_shape[d] &&
                                   view_stride[d] == view_src_stride[d]);
                    }
                    if (!dims_ok || relative_offset % view_src_stride[win_axis] != 0) {
                        continue;
                    }
                    const size_t start = relative_offset / view_src_stride[win_axis];
                    const size_t src_len = view_src_ggml_shape[win_axis];
                    if (start + (n_win - 1) * step + win_size <= src_len) {
                        ov::OutputVector parts;
                        std::vector<int64_t> chunk_shape(ndims);
                        for (size_t d = 0; d < ndims; ++d) {
                            chunk_shape[d] = static_cast<int64_t>(view_src_ggml_shape[d]);
                        }
                        chunk_shape[batch_axis] = static_cast<int64_t>(n_win);
                        chunk_shape[win_axis] = static_cast<int64_t>(step);
                        auto chunk_shape_const = ov::op::v0::Constant::create(ov::element::i64, {ndims}, chunk_shape);
                        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, {1},
                                                                       {static_cast<int64_t>(win_axis)});
                        auto one_const = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});

                        size_t rem = win_size;
                        size_t off = start;
                        while (rem > 0) {
                            const size_t take = std::min(rem, step);
                            const size_t need_end = off + n_win * step;
                            const size_t actual_end = std::min(need_end, src_len);
                            ov::Output<ov::Node> sl = std::make_shared<ov::op::v8::Slice>(
                                current,
                                ov::op::v0::Constant::create(ov::element::i64, {1}, {static_cast<int64_t>(off)}),
                                ov::op::v0::Constant::create(ov::element::i64, {1}, {static_cast<int64_t>(actual_end)}),
                                one_const, axis_const);
                            if (actual_end < need_end) {
                                std::vector<int64_t> pads_begin(ndims, 0);
                                std::vector<int64_t> pads_end(ndims, 0);
                                pads_end[win_axis] = static_cast<int64_t>(need_end - actual_end);
                                auto zero_val = ov::op::v0::Constant::create(current.get_element_type(), {}, {0});
                                sl = std::make_shared<ov::op::v1::Pad>(
                                    sl,
                                    ov::op::v0::Constant::create(ov::element::i64, {ndims}, pads_begin),
                                    ov::op::v0::Constant::create(ov::element::i64, {ndims}, pads_end),
                                    zero_val, ov::op::PadMode::CONSTANT);
                            }
                            ov::Output<ov::Node> rs = std::make_shared<ov::op::v1::Reshape>(sl, chunk_shape_const, false);
                            if (take < step) {
                                rs = std::make_shared<ov::op::v8::Slice>(
                                    rs,
                                    ov::op::v0::Constant::create(ov::element::i64, {1}, {0}),
                                    ov::op::v0::Constant::create(ov::element::i64, {1}, {static_cast<int64_t>(take)}),
                                    one_const, axis_const);
                            }
                            parts.push_back(rs);
                            off += take;
                            rem -= take;
                        }
                        auto concat = std::make_shared<ov::op::v0::Concat>(parts, static_cast<int64_t>(win_axis));
                        concat->set_friendly_name(view_name);
                        return concat;
                    }
                }
            }

            size_t view_elems = 1;
            size_t src_elems = 1;
            if (same_rank) {
                for (size_t i = 0; i < view_ggml_shape.size(); ++i) {
                    view_elems *= view_ggml_shape[i];
                    src_elems *= view_src_ggml_shape[i];
                }
            }

            bool same_num_elements = same_rank && view_elems == src_elems;

            if (same_rank && relative_offset == 0 && same_num_elements) {
                // Check if the view's non-1 dimensions are transposed relative to contiguous row-major
                // memory order (e.g. Qwen3-ASR's ggml_view_4d chunking [n_frames, n_mel] -> [100, n_mel, 1, n_chunks]
                // where nb[3] < nb[1]). If sorting non-1 dims by descending stride yields a contiguous layout,
                // reshape into that stride-sorted order first and then Transpose to the view's axis order.
                const size_t ndims = view_ggml_shape.size();
                bool non_monotonic_strides = false;
                size_t prev_stride = SIZE_MAX;
                for (size_t i = 0; i < ndims; ++i) {
                    if (view_ggml_shape[i] > 1) {
                        if (view_stride[i] > prev_stride) {
                            non_monotonic_strides = true;
                            break;
                        }
                        prev_stride = view_stride[i];
                    }
                }
                if (non_monotonic_strides && view_src_stride[ndims - 1] > 0) {
                    std::vector<size_t> order(ndims);
                    for (size_t i = 0; i < ndims; ++i) {
                        order[i] = i;
                    }
                    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                        const bool a1 = view_ggml_shape[a] == 1;
                        const bool b1 = view_ggml_shape[b] == 1;
                        if (a1 != b1) {
                            return a1;  // place size-1 dims first
                        }
                        return view_stride[a] > view_stride[b];
                    });
                    size_t expected_stride = view_src_stride[ndims - 1];
                    bool contiguous_when_sorted = true;
                    for (size_t k = ndims; k-- > 0;) {
                        const size_t d = order[k];
                        if (view_ggml_shape[d] > 1) {
                            if (view_stride[d] != expected_stride) {
                                contiguous_when_sorted = false;
                                break;
                            }
                            expected_stride *= view_ggml_shape[d];
                        }
                    }
                    if (contiguous_when_sorted) {
                        // Static prefill and decode can change the token count. Keep the captured shape only
                        // when it still fits the input, e.g. after a row selection that removed the padding.
                        const bool keep_captured = is_static && current.get_partial_shape().is_static() &&
                                                   ov::shape_size(current.get_shape()) == view_elems;
                        const auto base_pattern = build_reshape_pattern(view_ov_shape, view_ggml_shape);
                        std::vector<int64_t> sorted_pattern(ndims);
                        std::vector<int64_t> inv_order(ndims);
                        for (size_t k = 0; k < ndims; ++k) {
                            sorted_pattern[k] = keep_captured ? static_cast<int64_t>(view_ggml_shape[order[k]]) :
                                                                base_pattern[order[k]];
                            inv_order[order[k]] = static_cast<int64_t>(k);
                        }
                        auto reshaped = std::make_shared<ov::op::v1::Reshape>(
                            current, ov::op::v0::Constant::create(ov::element::i64, {ndims}, sorted_pattern), false);
                        auto transposed = std::make_shared<ov::op::v1::Transpose>(
                            reshaped, ov::op::v0::Constant::create(ov::element::i64, {ndims}, inv_order));
                        transposed->set_friendly_name(view_name);
                        return transposed;
                    }
                }

                auto reshape_pattern = build_reshape_pattern(view_ov_shape, view_ggml_shape);

                auto reshaped = std::make_shared<ov::op::v1::Reshape>(
                    current, ov::op::v0::Constant::create(ov::element::i64, {reshape_pattern.size()}, reshape_pattern),
                    false);
                reshaped->set_friendly_name(view_name);
                return reshaped;
            }

            if (same_rank) {
                const size_t ndims = view_ggml_shape.size();

                // Match views that can be expressed as a regular strided slice over the
                // already reconstructed source tensor, e.g. offset on one axis plus step > 1
                // on another axis.
                bool is_regular_slice = view_src_ggml_shape.size() == ndims;
                std::vector<int64_t> begin(ndims, 0);
                std::vector<int64_t> end(ndims, 0);
                std::vector<int64_t> step(ndims, 1);
                std::vector<int64_t> axes(ndims, 0);
                size_t remaining_offset = relative_offset;

                if (is_regular_slice) {
                    for (size_t i = 0; i < ndims; ++i) {
                        axes[i] = static_cast<int64_t>(i);

                        // the stride of a dim with one element is not used
                        const size_t stride = view_ggml_shape[i] == 1 ? view_src_stride[i] : view_stride[i];
                        if (view_src_stride[i] == 0 || stride == 0 || stride % view_src_stride[i] != 0) {
                            is_regular_slice = false;
                            break;
                        }

                        step[i] = static_cast<int64_t>(stride / view_src_stride[i]);
                        if (step[i] <= 0) {
                            is_regular_slice = false;
                            break;
                        }

                        begin[i] = static_cast<int64_t>(remaining_offset / view_src_stride[i]);
                        remaining_offset %= view_src_stride[i];

                        if (view_ggml_shape[i] == 0) {
                            end[i] = begin[i];
                            continue;
                        }

                        end[i] = begin[i] + step[i] * static_cast<int64_t>(view_ggml_shape[i] - 1) + 1;

                        if (begin[i] < 0 || end[i] > static_cast<int64_t>(view_src_ggml_shape[i])) {
                            is_regular_slice = false;
                            break;
                        }
                    }
                }

                if (is_regular_slice && remaining_offset == 0) {
                    auto sliced = std::make_shared<ov::op::v8::Slice>(
                        current, ov::op::v0::Constant::create(ov::element::i64, {ndims}, begin),
                        ov::op::v0::Constant::create(ov::element::i64, {ndims}, end),
                        ov::op::v0::Constant::create(ov::element::i64, {ndims}, step),
                        ov::op::v0::Constant::create(ov::element::i64, {ndims}, axes));

                    sliced->set_friendly_name(view_name);
                    return sliced;
                }

                const size_t elem_stride = view_src_stride.back();
                const bool aligned_offset = elem_stride > 0 && relative_offset % elem_stride == 0;

                if (aligned_offset) {
                    size_t suffix_start = 0;
                    size_t expected_stride = elem_stride;
                    for (int i = static_cast<int>(ndims) - 1; i >= 0; --i) {
                        if (view_stride[i] != expected_stride) {
                            suffix_start = static_cast<size_t>(i + 1);
                            break;
                        }
                        expected_stride *= view_ggml_shape[i];
                    }

                    size_t prefix_elems = 1;
                    size_t suffix_elems = 1;
                    for (size_t i = 0; i < suffix_start; ++i) {
                        prefix_elems *= view_ggml_shape[i];
                    }
                    for (size_t i = suffix_start; i < ndims; ++i) {
                        suffix_elems *= view_ggml_shape[i];
                    }

                    if (prefix_elems > 0 && src_elems % prefix_elems == 0) {
                        const size_t src_tail_elems = src_elems / prefix_elems;
                        const int64_t tail_begin = static_cast<int64_t>(relative_offset / elem_stride);
                        const int64_t tail_end = tail_begin + static_cast<int64_t>(suffix_elems);

                        if (tail_begin >= 0 && tail_end <= static_cast<int64_t>(src_tail_elems)) {
                            auto prefix_tail_pattern = build_prefix_tail_reshape_pattern(
                                view_ov_shape, view_ggml_shape, suffix_start, static_cast<int64_t>(src_tail_elems));

                            auto prefix_tail = std::make_shared<ov::op::v1::Reshape>(
                                current,
                                ov::op::v0::Constant::create(ov::element::i64, {prefix_tail_pattern.size()},
                                                             prefix_tail_pattern),
                                false);

                            ov::Output<ov::Node> selected = prefix_tail;
                            if (tail_begin != 0 || tail_end != static_cast<int64_t>(src_tail_elems)) {
                                selected = std::make_shared<ov::op::v8::Slice>(
                                    prefix_tail, ov::op::v0::Constant::create(ov::element::i64, {1}, {tail_begin}),
                                    ov::op::v0::Constant::create(ov::element::i64, {1}, {tail_end}),
                                    ov::op::v0::Constant::create(ov::element::i64, {1}, {1}),
                                    ov::op::v0::Constant::create(ov::element::i64, {1},
                                                                 {static_cast<int64_t>(suffix_start)}));
                            }

                            auto reshape_pattern = build_reshape_pattern(view_ov_shape, view_ggml_shape);
                            auto reshaped = std::make_shared<ov::op::v1::Reshape>(
                                selected,
                                ov::op::v0::Constant::create(ov::element::i64, {reshape_pattern.size()},
                                                             reshape_pattern),
                                false);
                            reshaped->set_friendly_name(view_name);
                            return reshaped;
                        }
                    }
                }
            }

            return current;
        }

        return current;
    };

    // Special case: ggml collapses VIEW-of-VIEW chains so that `view_offs` is always an
    // ABSOLUTE offset from the true root allocation, regardless of how many VIEW levels
    // are in between (see ggml_new_tensor_impl). `src[0]` is still the immediate op-graph
    // parent though, which can be a DIFFERENT (already narrowed) VIEW with the SAME ggml
    // shape as this one but a different absolute offset -- e.g. a per-layer deepstack
    // slice `view_2d(embd, n_embd, n_tokens, embd->nb[1], layer*n_embd*sizeof(float))`
    // whose src[0] ("embd") is itself already a zero-offset VIEW of the true root (the
    // padded embedding). Chaining through "embd" here would try to re-slice an already
    // 2-narrowed tensor using a root-relative offset, going out of bounds and silently
    // falling back to a no-op (returning the wrong, already-resolved sibling slice).
    // Detect this (same shape as the immediate src, but different absolute offset) and
    // re-slice directly from the untouched root using the innermost view's absolute
    // offset against the ROOT's own shape/stride instead of chaining through src[0].
    {
        auto innermost_offset = context.get_view_input_offset(input_index, 0);
        auto innermost_src_offset = context.get_view_input_src_offset(input_index, 0);
        auto innermost_shape = context.get_view_input_ggml_shape(input_index, 0);
        auto innermost_src_shape = context.get_view_input_src_ggml_shape(input_index, 0);
        if (innermost_offset != innermost_src_offset && innermost_shape == innermost_src_shape) {
            size_t root_view_idx = view_input_size - 1;
            auto root_ggml_shape = context.get_view_input_src_ggml_shape(input_index, root_view_idx);
            auto root_stride = context.get_view_input_src_stride(input_index, root_view_idx);
            auto root_offset = context.get_view_input_src_offset(input_index, root_view_idx);
            auto innermost_stride = context.get_view_input_stride(input_index, 0);
            auto innermost_ov_shape = context.get_view_input_ov_shape(input_index, 0);
            auto innermost_name = context.get_view_input_name(input_index, 0);

            return process_single_view(input, innermost_offset, innermost_stride, innermost_shape, innermost_ov_shape,
                                       innermost_name, root_offset, root_stride, root_ggml_shape);
        }
    }

    // Process views from the base tensor (last) to the current view (first)
    // Start with the base tensor
    ov::Output<ov::Node> current = input;

    // Process each view in reverse order (from base to current)
    for (int view_idx = view_input_size - 1; view_idx >= 0; view_idx--) {
        auto view_offset = context.get_view_input_offset(input_index, view_idx);
        auto view_stride = context.get_view_input_stride(input_index, view_idx);
        auto view_ggml_shape = context.get_view_input_ggml_shape(input_index, view_idx);
        auto view_ov_shape = context.get_view_input_ov_shape(input_index, view_idx);
        auto view_name = context.get_view_input_name(input_index, view_idx);

        auto view_src_offset = context.get_view_input_src_offset(input_index, view_idx);
        auto view_src_stride = context.get_view_input_src_stride(input_index, view_idx);
        auto view_src_ggml_shape = context.get_view_input_src_ggml_shape(input_index, view_idx);

        current = process_single_view(current, view_offset, view_stride, view_ggml_shape, view_ov_shape, view_name,
                                      view_src_offset, view_src_stride, view_src_ggml_shape);
    }

    return current;
}

std::pair<ov::Output<ov::Node>, ov::Output<ov::Node>> get_glu_inputs(const NodeContext & context) {
    num_inputs_check(context, 1, 2);

    ov::Output<ov::Node> src0;
    ov::Output<ov::Node> src1;
    if (context.get_input_size() == 2) {
        // Inputs may be VIEW slices of a combined gate_up tensor (MoE experts):
        // resolve them so each half has its real sliced shape, not the base tensor.
        src0 = process_view_input_new(context, 0);
        src1 = process_view_input_new(context, 1);
    } else {
        // GGML splits along ne[0] (OV last axis) using floor division: nc = ne[0] / 2.
        // Both halves are nc elements; if the dimension is odd, the last element is dropped.
        // Use Slice instead of Split to handle odd dimensions correctly.
        // Resolve a VIEW input (e.g. non-contiguous slice) to its real shape first.
        auto combined = process_view_input_new(context, 0);
        auto combined_shape = combined.get_partial_shape();
        int64_t last_dim_val = combined_shape[combined_shape.rank().get_length() - 1].get_length();
        int64_t nc = last_dim_val / 2;

        auto axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {-1});
        auto step = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
        auto start0 = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
        auto stop0 = ov::op::v0::Constant::create(ov::element::i64, {1}, {nc});
        auto start1 = ov::op::v0::Constant::create(ov::element::i64, {1}, {nc});
        auto stop1 = ov::op::v0::Constant::create(ov::element::i64, {1}, {2 * nc});

        src0 = std::make_shared<ov::op::v8::Slice>(combined, start0, stop0, step, axis);
        src1 = std::make_shared<ov::op::v8::Slice>(combined, start1, stop1, step, axis);
    }

    int32_t * params = context.get_output_op_params();
    const int32_t swapped = params[1];
    if (swapped) {
        std::swap(src0, src1);
    }

    return {src0, src1};
}

bool is_recurrent_cache_reset_case(const NodeContext & context) {
    return context.get_op_case() == 1 && context.has_input("cache_rs_reset_len");
}

bool is_lean_state_decode(const NodeContext & context) {
    return ggml_openvino_npu_decode_lean_state_enabled() && context.is_static() && !context.is_prefill();
}

OutputVector translate_recurrent_cache_reset(const NodeContext & context) {
    auto cache_rs = context.get_input(0);
    // Lean state: the host clears the rows to reset (ov_graph_compute_static). Not renamed: it can be the Parameter,
    // whose name binds the input tensor.
    if (is_lean_state_decode(context)) {
        return {cache_rs};
    }
    auto cache_rs_reset_idx = context.get_input("cache_rs_reset_idx");
    auto cache_rs_reset_len = context.get_input("cache_rs_reset_len");

    auto cache_shape = std::make_shared<ov::op::v3::ShapeOf>(cache_rs, ov::element::i64);
    auto n_slots_1d = std::make_shared<ov::op::v8::Gather>(
        cache_shape, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2}),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
    auto n_slots = std::make_shared<ov::op::v0::Squeeze>(n_slots_1d);

    auto iota = std::make_shared<ov::op::v4::Range>(
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0}), n_slots,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1}), ov::element::i64);

    auto idx_plus_len = std::make_shared<ov::op::v1::Add>(cache_rs_reset_idx, cache_rs_reset_len);
    auto less_than_idx = std::make_shared<ov::op::v1::Less>(iota, cache_rs_reset_idx);
    auto greater_equal_idx_plus_len = std::make_shared<ov::op::v1::GreaterEqual>(iota, idx_plus_len);
    auto keep_mask = std::make_shared<ov::op::v1::LogicalOr>(less_than_idx, greater_equal_idx_plus_len);
    auto keep_mask_reshape = std::make_shared<ov::op::v0::Unsqueeze>(
        keep_mask, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}));

    auto zero = ov::op::v0::Constant::create(cache_rs.get_element_type(), ov::Shape{}, {0});
    auto cleared_cache_rs = std::make_shared<ov::op::v1::Select>(keep_mask_reshape, cache_rs, zero);
    return rename_outputs_with_suffix({cleared_cache_rs}, context.get_name());
}

namespace {

ov::Output<ov::Node> i64_values(const std::vector<int64_t> & values) {
    return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{values.size()}, values);
}

ov::Output<ov::Node> f16_scalar(float value) {
    return ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {value});
}

ov::Output<ov::Node> f16_values(const std::vector<float> & values) {
    return ov::op::v0::Constant::create(ov::element::f16, ov::Shape{values.size()}, values);
}

// [begin, end) of the last axis
ov::Output<ov::Node> last_axis_slice(const ov::Output<ov::Node> & x, int64_t begin, int64_t end) {
    return std::make_shared<ov::op::v8::Slice>(x, i64_values({begin}), i64_values({end}), i64_values({1}),
                                               i64_values({-1}));
}

// The elements at the given indices of the last axis
ov::Output<ov::Node> last_axis_gather(const ov::Output<ov::Node> & x, const std::vector<int32_t> & indices) {
    return std::make_shared<ov::op::v8::Gather>(
        x, ov::op::v0::Constant::create(ov::element::i32, ov::Shape{indices.size()}, indices),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {-1}));
}

// [.., n] -> [.., n / block, block], and back for a result of the given rank
ov::Output<ov::Node> to_blocks(const ov::Output<ov::Node> & x, int64_t block) {
    std::vector<int64_t> shape(x.get_partial_shape().rank().get_length() - 1, 0);
    shape.insert(shape.end(), {-1, block});
    return std::make_shared<ov::op::v1::Reshape>(x, i64_values(shape), true);
}

ov::Output<ov::Node> from_blocks(const ov::Output<ov::Node> & x, int64_t rank) {
    std::vector<int64_t> shape(rank - 1, 0);
    shape.push_back(-1);
    return std::make_shared<ov::op::v1::Reshape>(x, i64_values(shape), true);
}

// A byte value in [0, 255] as the i8 with the same bits
ov::Output<ov::Node> to_byte(const ov::Output<ov::Node> & x) {
    auto wrapped =
        std::make_shared<ov::op::v1::Select>(std::make_shared<ov::op::v1::GreaterEqual>(x, f16_scalar(128.0f)),
                                             std::make_shared<ov::op::v1::Subtract>(x, f16_scalar(256.0f)), x);
    return std::make_shared<ov::op::v0::Convert>(wrapped, ov::element::i8);
}

// The byte value in [0, 255] of an i8, as f16
ov::Output<ov::Node> from_byte(const ov::Output<ov::Node> & x) {
    auto value = std::make_shared<ov::op::v0::Convert>(x, ov::element::f16);
    return std::make_shared<ov::op::v1::Select>(std::make_shared<ov::op::v1::Less>(value, f16_scalar(0.0f)),
                                                std::make_shared<ov::op::v1::Add>(value, f16_scalar(256.0f)), value);
}

// The f16 scale bytes by table lookup (OpenVINO has no bitcast). The bits 0 .. 0x7BFF give the finite f16 values >= 0 in ascending order, so the position of |d| among them is its bits.
constexpr int32_t F16_FINITE = 0x7C00;

// The two bytes [.., 2] of the f16 scale with magnitude m [.., 1] and the sign bit `negative` (q4_0 only)
ov::Output<ov::Node> f16_scale_bytes(const ov::Output<ov::Node> & m, const ov::Output<ov::Node> & negative = {}) {
    std::vector<float> values(F16_FINITE);
    std::vector<int8_t> bytes(4 * F16_FINITE);
    for (int32_t bits = 0; bits < F16_FINITE; bits++) {
        values[bits] = ggml_fp16_to_fp32((ggml_fp16_t) bits);
        for (int32_t sign = 0; sign < 2; sign++) {
            bytes[2 * (sign * F16_FINITE + bits)] = (int8_t) (bits & 0xFF);
            bytes[2 * (sign * F16_FINITE + bits) + 1] = (int8_t) ((bits >> 8) | (sign << 7));
        }
    }
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto magnitude = std::make_shared<ov::op::v0::Convert>(m, ov::element::f16);
    std::vector<float> bounds(values.begin() + 1, values.end());
    ov::Output<ov::Node> index =
        std::make_shared<ov::op::v3::Bucketize>(magnitude, f16_values(bounds), ov::element::i32, false);
    // a value equal to a bound can land in the bucket below (the CPU plugin): step up when the value there is smaller
    auto below = std::make_shared<ov::op::v1::Less>(
        std::make_shared<ov::op::v8::Gather>(f16_values(values), index, axis), magnitude);
    index = std::make_shared<ov::op::v1::Add>(index, std::make_shared<ov::op::v0::Convert>(below, ov::element::i32));
    if (negative.get_node_shared_ptr()) {
        index = std::make_shared<ov::op::v1::Add>(
            index, std::make_shared<ov::op::v1::Select>(
                       negative, ov::op::v0::Constant::create(ov::element::i32, {}, {F16_FINITE}),
                       ov::op::v0::Constant::create(ov::element::i32, {}, {0})));
    }
    // [.., 1] -> [.., 1, 2] -> [.., 2]
    auto pairs = ov::op::v0::Constant::create(ov::element::i8, ov::Shape{2 * (size_t) F16_FINITE, 2}, bytes);
    return std::make_shared<ov::op::v0::Squeeze>(std::make_shared<ov::op::v8::Gather>(pairs, index, axis),
                                                 i64_values({-2}));
}

// The f16 scale [.., 1] from its two bytes (i8)
ov::Output<ov::Node> f16_scale(const ov::Output<ov::Node> & lo, const ov::Output<ov::Node> & hi) {
    // by index hi * 256 + lo + 32896 of the signed bytes; Inf and NaN give 0
    std::vector<ov::float16> values(65536);
    for (int32_t index = 0; index < 65536; index++) {
        const int32_t hi = (index - 32768) >> 8, lo = index - 32896 - hi * 256;
        const int32_t bits = ((hi & 0xFF) << 8) | (lo & 0xFF);
        const bool finite = ((bits >> 10) & 31) != 31;
        values[index] = finite ? ov::float16::from_bits((uint16_t) bits) : ov::float16(0.0f);
    }
    auto as_i32 = [](const ov::Output<ov::Node> & x) {
        return std::make_shared<ov::op::v0::Convert>(x, ov::element::i32);
    };
    auto index = std::make_shared<ov::op::v1::Add>(
        std::make_shared<ov::op::v1::Multiply>(as_i32(hi), ov::op::v0::Constant::create(ov::element::i32, {}, {256})),
        std::make_shared<ov::op::v1::Add>(as_i32(lo), ov::op::v0::Constant::create(ov::element::i32, {}, {32896})));
    return std::make_shared<ov::op::v8::Gather>(
        ov::op::v0::Constant::create(ov::element::f16, ov::Shape{values.size()}, values), index,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
}

int64_t kv_block_bytes(int ggml_type) {
    return ggml_type == GGML_TYPE_Q8_0 ? 34 : 18;
}

}  // namespace

ov::Output<ov::Node> quantize_kv_rows(const ov::Output<ov::Node> & rows, int ggml_type) {
    FRONT_END_GENERAL_CHECK(ggml_type == GGML_TYPE_Q8_0 || ggml_type == GGML_TYPE_Q4_0,
                            "Unsupported quantized KV cache type");
    const int64_t rank = rows.get_partial_shape().rank().get_length();
    auto blocks = to_blocks(std::make_shared<ov::op::v0::Convert>(rows, ov::element::f16), 32);
    auto axis = i64_values({-1});
    ov::Output<ov::Node> d, scale;
    if (ggml_type == GGML_TYPE_Q8_0) {
        auto amax = std::make_shared<ov::op::v1::ReduceMax>(std::make_shared<ov::op::v0::Abs>(blocks), axis, true);
        d = std::make_shared<ov::op::v1::Multiply>(amax, f16_scalar(1.0f / 127.0f));
        scale = f16_scale_bytes(d);
    } else {
        // the value of largest magnitude, with its sign
        auto vmax = std::make_shared<ov::op::v1::ReduceMax>(blocks, axis, true);
        auto vmin = std::make_shared<ov::op::v1::ReduceMin>(blocks, axis, true);
        auto max = std::make_shared<ov::op::v1::Select>(
            std::make_shared<ov::op::v1::GreaterEqual>(vmax, std::make_shared<ov::op::v0::Negative>(vmin)), vmax, vmin);
        d = std::make_shared<ov::op::v1::Multiply>(max, f16_scalar(-1.0f / 8.0f));
        // d = -max / 8 has the sign bit when max >= 0 (a block of zeros has d = -0, as in ggml)
        scale = f16_scale_bytes(std::make_shared<ov::op::v0::Abs>(d),
                                std::make_shared<ov::op::v1::GreaterEqual>(max, f16_scalar(0.0f)));
    }
    // a block of zeros has d = 0 and all values 0 (q4_0: 8)
    auto divisor = std::make_shared<ov::op::v1::Select>(std::make_shared<ov::op::v1::Equal>(d, f16_scalar(0.0f)),
                                                        f16_scalar(1.0f), d);
    auto scaled = std::make_shared<ov::op::v1::Divide>(blocks, divisor);
    ov::Output<ov::Node> qs;
    if (ggml_type == GGML_TYPE_Q8_0) {
        auto q = std::make_shared<ov::op::v5::Round>(scaled, ov::op::v5::Round::RoundMode::HALF_AWAY_FROM_ZERO);
        qs = std::make_shared<ov::op::v0::Convert>(std::make_shared<ov::op::v0::Clamp>(q, -127.0, 127.0),
                                                   ov::element::i8);
    } else {
        // element j in the low nibble of byte j, element j + 16 in the high one
        auto q = std::make_shared<ov::op::v0::Clamp>(
            std::make_shared<ov::op::v0::Floor>(std::make_shared<ov::op::v1::Add>(scaled, f16_scalar(8.5f))), 0.0,
            15.0);
        qs = to_byte(std::make_shared<ov::op::v1::Add>(
            last_axis_slice(q, 0, 16),
            std::make_shared<ov::op::v1::Multiply>(last_axis_slice(q, 16, 32), f16_scalar(16.0f))));
    }
    return from_blocks(std::make_shared<ov::op::v0::Concat>(ov::OutputVector{scale, qs}, -1), rank);
}

ov::Output<ov::Node> dequantize_kv_rows(const ov::Output<ov::Node> & bytes,
                                        int ggml_type,
                                        const ov::Output<ov::Node> & cache,
                                        const ov::Output<ov::Node> & tokens) {
    FRONT_END_GENERAL_CHECK(ggml_type == GGML_TYPE_Q8_0 || ggml_type == GGML_TYPE_Q4_0,
                            "Unsupported quantized KV cache type");
    const auto shape = bytes.get_partial_shape();
    const int64_t rank = shape.rank().get_length();
    const int64_t block_bytes = kv_block_bytes(ggml_type);
    const int64_t n_blocks = shape[rank - 1].get_length() / block_bytes;
    // Gather with constant indices: a reshape and strided slices of the block layout are slow on dynamic shapes
    std::vector<int32_t> lo(n_blocks), hi(n_blocks);
    for (int64_t b = 0; b < n_blocks; b++) {
        lo[b] = (int32_t) (b * block_bytes);
        hi[b] = (int32_t) (b * block_bytes + 1);
    }
    // read the scales from the cache when given, so the rows are its only other reader
    auto scale_byte = [&](const std::vector<int32_t> & indices) -> ov::Output<ov::Node> {
        if (!cache.get_node_shared_ptr()) {
            return last_axis_gather(bytes, indices);
        }
        return std::make_shared<ov::op::v8::Slice>(last_axis_gather(cache, indices), i64_values({0}), tokens,
                                                   i64_values({1}), i64_values({1}));
    };
    auto d = f16_scale(scale_byte(lo), scale_byte(hi));
    ov::Output<ov::Node> q;
    if (ggml_type == GGML_TYPE_Q8_0) {
        std::vector<int32_t> qs(n_blocks * 32);
        for (int64_t j = 0; j < n_blocks * 32; j++) {
            qs[j] = (int32_t) ((j / 32) * block_bytes + 2 + j % 32);
        }
        q = std::make_shared<ov::op::v0::Convert>(last_axis_gather(bytes, qs), ov::element::f16);
    } else {
        std::vector<int32_t> qs(n_blocks * 16);
        for (int64_t j = 0; j < n_blocks * 16; j++) {
            qs[j] = (int32_t) ((j / 16) * block_bytes + 2 + j % 16);
        }
        auto packed = from_byte(last_axis_gather(bytes, qs));
        auto high = std::make_shared<ov::op::v0::Floor>(
            std::make_shared<ov::op::v1::Multiply>(packed, f16_scalar(1.0f / 16.0f)));
        auto low = std::make_shared<ov::op::v1::Subtract>(
            packed, std::make_shared<ov::op::v1::Multiply>(high, f16_scalar(16.0f)));
        auto nibbles =
            std::make_shared<ov::op::v0::Concat>(ov::OutputVector{to_blocks(low, 16), to_blocks(high, 16)}, -1);
        q = std::make_shared<ov::op::v1::Subtract>(from_blocks(nibbles, rank), f16_scalar(8.0f));
    }
    ov::Output<ov::Node> values =
        from_blocks(std::make_shared<ov::op::v1::Multiply>(
                        to_blocks(q, 32), std::make_shared<ov::op::v0::Unsqueeze>(d, i64_values({-1}))),
                    rank);
    if (rank == 4 && shape[0].is_static() && shape[2].is_static()) {
        // keep the static dims for SDPA
        values = std::make_shared<ov::op::v1::Reshape>(
            values, i64_values({shape[0].get_length(), -1, shape[2].get_length(), n_blocks * 32}), false);
    }
    return values;
}

ov::Output<ov::Node> read_flat_kv_tensor(const NodeContext & context,
                                         const FlatKvNodeInfo & info,
                                         const ov::Output<ov::Node> & shared_perm,
                                         const ov::Output<ov::Node> & shared_split_lengths) {
    if (!info.is_self && info.pre_transposed) {
        // Read-only cross-attention rows are already in attention layout [1, n_heads, n_kv, head_size].
        return context.get_input(info.port_name);
    }
    auto perm = shared_perm.get_node() ? shared_perm :
                                         ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3});
    if (info.is_self) {
        if (context.is_static()) {
            FRONT_END_OP_CONVERSION_CHECK(!info.write_port_name.empty(),
                                          "Static self-attention flat-KV slice missing append output port");
            auto kv_all = std::make_shared<ov::op::v0::Concat>(
                ov::OutputVector{context.get_input(info.port_name), context.get_input(info.write_port_name)}, 1);
            return std::make_shared<ov::op::v1::Transpose>(kv_all, perm);
        }
        if (!info.write_port_name.empty()) {
            // The input holds only the rows in use. The new rows can be inside them (beam search).
            auto rows = std::make_shared<ov::op::v3::ScatterUpdate>(
                context.get_input(info.port_name), context.get_input("kv_write_indices"),
                context.get_input(info.write_port_name), ov::op::v0::Constant::create(ov::element::i64, {1}, {1}));
            return std::make_shared<ov::op::v1::Transpose>(rows, perm);
        }
        auto split_lengths = shared_split_lengths.get_node() ?
                                 shared_split_lengths :
                                 std::make_shared<ov::op::v0::Concat>(
                                     ov::OutputVector{context.get_input("attention_size"),
                                                      ov::op::v0::Constant::create(ov::element::i64, {1}, {-1})},
                                     0);
        auto axis = ov::op::v0::Constant::create(ov::element::i64, {}, {1});
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(context.get_input(info.port_name), axis, split_lengths);
        return std::make_shared<ov::op::v1::Transpose>(split->output(0), perm);
    }
    return std::make_shared<ov::op::v1::Transpose>(context.get_input(info.port_name), perm);
}

std::pair<ov::Output<ov::Node>, ov::Output<ov::Node>> read_flat_kv_pair(const NodeContext & context,
                                                                        const FlatKvNodeInfo & k_info,
                                                                        const FlatKvNodeInfo & v_info) {
    ov::Output<ov::Node> shared_perm;
    ov::Output<ov::Node> shared_split_lengths;
    if (k_info.is_self && context.is_static()) {
        shared_perm = ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3});
    } else if (k_info.is_self && k_info.write_port_name.empty()) {
        shared_split_lengths = std::make_shared<ov::op::v0::Concat>(
            ov::OutputVector{context.get_input("attention_size"),
                             ov::op::v0::Constant::create(ov::element::i64, {1}, {-1})},
            0);
    }
    ov::Output<ov::Node> k = read_flat_kv_tensor(context, k_info, shared_perm, shared_split_lengths);
    ov::Output<ov::Node> v = read_flat_kv_tensor(context, v_info, shared_perm, shared_split_lengths);
    if (k.get_element_type() != ov::element::f16) {
        k = std::make_shared<ov::op::v0::Convert>(k, ov::element::f16);
    }
    if (v.get_element_type() != ov::element::f16) {
        v = std::make_shared<ov::op::v0::Convert>(v, ov::element::f16);
    }
    return {k, v};
}

ov::Output<ov::Node> convert_q_to_f16(const ov::Output<ov::Node> & q_raw) {
    if (auto q_t = ov::as_type_ptr<ov::op::v1::Transpose>(q_raw.get_node_shared_ptr())) {
        if (auto perm_c = ov::as_type_ptr<ov::op::v0::Constant>(q_t->input_value(1).get_node_shared_ptr())) {
            ov::Output<ov::Node> q_in = q_t->input_value(0);
            if (q_in.get_element_type() != ov::element::f16) {
                q_in = std::make_shared<ov::op::v0::Convert>(q_in, ov::element::f16);
            }
            return std::make_shared<ov::op::v1::Transpose>(q_in, std::make_shared<ov::op::v0::Constant>(*perm_c));
        }
    }
    return q_raw.get_element_type() == ov::element::f16 ?
               q_raw :
               std::make_shared<ov::op::v0::Convert>(q_raw, ov::element::f16);
}

ov::Output<ov::Node> clamp_sdpa_mask_f16(const NodeContext & context,
                                         const std::string & mask_name,
                                         const ov::Output<ov::Node> & mask_f16) {
    if (!ggml_openvino_is_gpu() || context.is_stateful() || !ggml_openvino_shape_from_mask_enabled()) {
        return mask_f16;
    }
    const std::string clamped_key = "__sdpa_mask_clamped_" + mask_name;
    if (context.has_input(clamped_key)) {
        return context.get_input(clamped_key);
    }
    ov::Output<ov::Node> clamped = std::make_shared<ov::op::v1::Maximum>(
        mask_f16, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, std::vector<float>{-30000.0f}));
    context.put_shared(clamped_key, clamped);
    return clamped;
}

}  // namespace ggml
}  // namespace frontend
}  // namespace ov
