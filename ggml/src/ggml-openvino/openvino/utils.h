#pragma once

#include "node_context.h"

#include <memory>
#include <openvino/core/node.hpp>
#include <openvino/op/convert.hpp>
#include <openvino/op/shape_of.hpp>
#include <openvino/op/slice.hpp>
#include <utility>

namespace ov {
// Runtime SDKs omit the transformation header but export this helper.
OPENVINO_API void disable_conversion(const std::shared_ptr<Node> & node, const element::Type & to);

namespace frontend {
namespace ggml {

void num_inputs_check(const NodeContext & context, size_t min_inputs, size_t max_inputs);

std::shared_ptr<ov::Node> get_dimensions(const std::shared_ptr<ov::op::v3::ShapeOf> & shape,
                                         const std::vector<int> & dims);
std::shared_ptr<ov::Node> get_dimensions(const std::shared_ptr<ov::Node> & node, const std::vector<int> & dims);

OutputVector rename_outputs_with_suffix(const OutputVector & outputs, const std::string & suffix);

std::vector<float> bilinear_antialias_projection(size_t input_size, size_t output_size, bool transpose);
ov::Output<Node> vision_reshape_target(const NodeContext & context);

std::pair<ov::Output<Node>, ov::Output<Node>> make_sin_cos(int32_t * rope_params,
                                                           std::shared_ptr<ov::Node> inp_pos,
                                                           std::shared_ptr<ov::Node> rope_freqs_weight = nullptr,
                                                           int mode = 0,
                                                           int64_t head_dim = 0);

// If `weights` is a dequantization chain from make_int{2,4,8}_weights, rebuild it with `indices` gathered from the leaf Constants, so a row lookup reads and dequantizes only the packed rows. Returns nullptr if it is not such a chain, or is too small to be worth it.
// Used for tied embeddings (a Gather of the dequantized table would give the chain a second consumer and materialize it in full) and for 2-bit u2 tables, which the plugins do not gather correctly in compressed form.
std::shared_ptr<ov::Node> gather_compressed_rows(const ov::Output<ov::Node> & weights,
                                                 const ov::Output<ov::Node> & indices);

ov::Output<ov::Node> process_view_input(const NodeContext & context, int input_index, int slice_len, int axis);

ov::Output<ov::Node> process_view_input_new(const NodeContext & context, int input_index);

// The gate and the value of a GLU op: the two inputs, or the two halves of one input, in the order given by the swapped flag
std::pair<ov::Output<ov::Node>, ov::Output<ov::Node>> get_glu_inputs(const NodeContext & context);

bool is_recurrent_cache_reset_case(const NodeContext & context);

// True in the static decode graph with GGML_OPENVINO_NPU_DECODE_LEAN_STATE
bool is_lean_state_decode(const NodeContext & context);

OutputVector translate_recurrent_cache_reset(const NodeContext & context);

// A KQ mask input. Stateful execution reads the mask parameters through the masks rebuilt from the positions (see
// add_sliced_mask_stateful); any other input, e.g. the mask rows gemma-4 gathers for its KV-shared layers, as is.
ov::Output<ov::Node> get_kq_mask_input(const NodeContext & context, size_t input_index);

// The mask of gemma-4's KV-shared layers, whose rows get_kq_mask_input() gathers from an input mask
bool is_pruned_mask_name(const std::string & name);

// Rows of a q8_0 or q4_0 KV cache in the ggml block layout, as i8 bytes [.., row bytes]. quantize_kv_rows packs f32 or f16 rows [.., n] (n a multiple of 32) into ggml q8_0 / q4_0 blocks; dequantize_kv_rows returns them as f16.
// With cache (the whole cache) and tokens (the attended count), the block scales come from the first tokens rows of cache.
ov::Output<ov::Node> quantize_kv_rows(const ov::Output<ov::Node> & rows, int ggml_type);

ov::Output<ov::Node> dequantize_kv_rows(const ov::Output<ov::Node> & bytes,
                                        int ggml_type,
                                        const ov::Output<ov::Node> & cache = {},
                                        const ov::Output<ov::Node> & tokens = {});

// Read a per-layer 4-D virtual flat-KV slice as [1, n_heads, n_kv, head_size] for SDPA / MUL_MAT.
ov::Output<ov::Node> read_flat_kv_tensor(const NodeContext & context,
                                         const FlatKvNodeInfo & info,
                                         const ov::Output<ov::Node> & shared_perm = {},
                                         const ov::Output<ov::Node> & shared_split_lengths = {});

// Read a K/V pair of per-layer 4-D virtual flat-KV slices as f16 [1, n_heads, n_kv, head_size], sharing
// transpose/split helpers across the pair.
std::pair<ov::Output<ov::Node>, ov::Output<ov::Node>> read_flat_kv_pair(const NodeContext & context,
                                                                        const FlatKvNodeInfo & k_info,
                                                                        const FlatKvNodeInfo & v_info);

// Convert Q to f16, hoisting the Convert ahead of a leading Transpose when present.
ov::Output<ov::Node> convert_q_to_f16(const ov::Output<ov::Node> & q_raw);

// Clamp an f16 SDPA mask to -30000 on stateless dynamic GPU (cached across layers via context.put_shared).
ov::Output<ov::Node> clamp_sdpa_mask_f16(const NodeContext & context,
                                         const std::string & mask_name,
                                         const ov::Output<ov::Node> & mask_f16);

// A stateless KV cache in the [1, ctx, n_heads_kv, head_size] layout (GgmlOvDecoder::is_kvcache_4d), as opposed to
// [1, n_seq, ctx, n_heads_kv * head_size]
inline bool is_kvcache_4d_shape(const ov::PartialShape & shape) {
    return shape.rank().is_static() && shape.rank().get_length() == 4 && shape[1].is_dynamic() &&
           shape[2].is_static() && shape[3].is_static();
}

// rt_info key on the Reshape that restores the heads after a grouped-query MUL_MAT (mulmat): the number of A rows
// stacked per B matrix
constexpr const char * GGML_OV_GROUPED_ROWS = "ggml_ov_grouped_rows";

// rt_info key on the stateful V cache read with `-fa off` (permute): V is [.., kv, head_size], not transposed
constexpr const char * GGML_OV_V_TOKEN_MAJOR = "ggml_ov_v_token_major";

// rt_info key on the packed SSM_SCAN output Concat [1, 1, 1, y | state]; whole-part VIEWs select one Concat input
constexpr const char * GGML_OV_SSM_SCAN_PACKED = "ggml_ov_ssm_scan_packed";

namespace op {
template <typename T> OutputVector translate_1to1_match_2_inputs(const NodeContext & context) {
    num_inputs_check(context, 2, 2);
    auto input_0 = process_view_input_new(context, 0);
    auto input_1 = process_view_input_new(context, 1);

    auto output_type = context.get_output_type();
    if (input_0.get_element_type() != input_1.get_element_type()) {
        if (input_0.get_element_type() != ov::element::f32) {
            input_0 = std::make_shared<ov::op::v0::Convert>(input_0, ov::element::f32);
        }
        if (input_1.get_element_type() != ov::element::f32) {
            input_1 = std::make_shared<ov::op::v0::Convert>(input_1, ov::element::f32);
        }
    }

    ov::Output<ov::Node> res = std::make_shared<T>(input_0, input_1);
    if (res.get_element_type() != output_type) {
        res = std::make_shared<ov::op::v0::Convert>(res, output_type);
    }
    return rename_outputs_with_suffix({res}, context.get_name());
}

template <typename T> OutputVector translate_1to1_match_1_input(const NodeContext & context) {
    num_inputs_check(context, 1, 1);
    auto input = process_view_input_new(context, 0);
    auto res = std::make_shared<T>(input);
    return rename_outputs_with_suffix({res}, context.get_name());
}
}  // namespace op

}  // namespace ggml
}  // namespace frontend
}  // namespace ov
