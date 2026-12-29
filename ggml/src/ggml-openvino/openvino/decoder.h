#pragma once

#include <cstdint>
#include <map>
#include <openvino/core/node.hpp>
#include <openvino/core/partial_shape.hpp>
#include <openvino/core/shape.hpp>
#include <openvino/frontend/decoder.hpp>
#include <optional>
#include <set>
#include <string>

namespace ov {
namespace frontend {
namespace ggml {

struct ModelInputInfo {
    element::Type type;
    PartialShape shape;
};

struct ModelExtraInputInfo {
    element::Type type;
    Shape shape;
    int64_t value;
    bool is_parameter;
    // when set, the value is read from dimension shape_axis of this model input instead of a Parameter
    std::string shape_source;
    int64_t shape_axis = -1;
    // Optional model shape for runtime controls whose allocation changes per compute.
    PartialShape parameter_shape = PartialShape::dynamic();
};

// Per-layer virtual slice metadata for flat 1-D multi-layer KV buffers (e.g. Whisper).
struct FlatKvNodeInfo {
    std::string port_name;
    int64_t n_heads = 0;
    int64_t head_size = 0;
    std::string write_port_name;   // non-empty for static append outputs (no ScatterUpdate)
    bool pre_transposed = false;   // true when read-only cross-KV is pre-transposed to [1, n_heads, n_kv, head_size]
    bool is_transposed_v = false;  // true when ggml CPY/MUL_MAT uses transposed V layout (-nfa)
    bool is_self = false;          // true for Pattern A (self-attn), false for Pattern B/C (cross-attn)
};

struct FusedSdpaInfo {
    std::string q_name;
    std::string k_name;            // tensor_map key when !k_flat_kv.has_value()
    std::string v_name;            // tensor_map key when !v_flat_kv.has_value()
    std::string mask_name;         // empty if no mask
    float scale = 1.0f;
    bool v_is_transposed = false;  // true for cacheless encoder V = CPY(PERMUTE(1,2,0,3))
    bool output_f16 = false;       // true when sole consumer chain is PERMUTE(0,2,1,3) -> CONT(F32)
    std::optional<FlatKvNodeInfo> k_flat_kv;
    std::optional<FlatKvNodeInfo> v_flat_kv;
};

class GgmlDecoder : public DecoderBase {
public:
    virtual ov::Any get_attribute(const std::string & name) const = 0;

    virtual PartialShape get_input_shape(int node_idx, const std::string & name) const = 0;

    virtual std::vector<size_t> get_input_stride(int node_idx, const std::string & name) const = 0;

    virtual size_t get_view_input_size(int node_idx, const std::string & name) const = 0;

    virtual size_t get_view_input_offset(int node_idx, const std::string & name, size_t view_index) const = 0;

    virtual size_t get_view_input_src_offset(int node_idx, const std::string & name, size_t view_index) const = 0;

    virtual std::vector<size_t> get_view_input_stride(int node_idx,
                                                      const std::string & name,
                                                      size_t view_index) const = 0;

    virtual std::vector<size_t> get_view_input_src_stride(int node_idx,
                                                          const std::string & name,
                                                          size_t view_index) const = 0;

    virtual Shape get_view_input_ggml_shape(int node_idx, const std::string & name, size_t view_index) const = 0;

    virtual Shape get_view_input_src_ggml_shape(int node_idx, const std::string & name, size_t view_index) const = 0;

    virtual PartialShape get_view_input_ov_shape(int node_idx, const std::string & name, size_t view_index) const = 0;

    virtual std::string get_view_input_name(int node_idx, const std::string & name, size_t view_index) const = 0;

    virtual std::string get_view_input_src_name(int node_idx, const std::string & name, size_t view_index) const = 0;

    virtual element::Type get_input_type(int node_idx, const std::string & name) const = 0;

    virtual size_t get_input_size() const = 0;

    virtual size_t get_input_size(int node_idx) const = 0;

    virtual void get_input_node(size_t input_port_idx,
                                std::string & producer_name,
                                std::string & producer_output_port_name,
                                size_t & producer_output_port_index) const = 0;

    virtual std::vector<std::string> get_input_names(int node_idx) const = 0;

    virtual PartialShape get_output_shape(int node_idx) const = 0;

    virtual element::Type get_output_type(const int node_idx) const = 0;

    // ggml type (enum ggml_type) of an input / the output, e.g. to tell a q8_0 KV cache from other u8 data
    virtual int get_input_ggml_type(int node_idx, const std::string & name) const = 0;

    virtual int get_output_ggml_type(int node_idx) const = 0;

    virtual std::vector<size_t> get_output_stride(int node_idx) const = 0;

    virtual int32_t * get_input_op_params(int node_idx, const std::string & name) const = 0;

    virtual int32_t * get_output_op_params(int node_idx) const = 0;

    virtual size_t get_output_op_offset(int node_idx) const = 0;

    virtual std::vector<std::string> get_output_names(int node_idx) const = 0;

    virtual std::string get_inplace_op_src(int node_idx) const = 0;

    virtual bool is_view_like_alias_of(int node_idx, const std::string & view_src_name) const = 0;

    virtual const std::string & get_op_type() const = 0;

    virtual const std::string & get_op_type(int node_idx) const = 0;

    virtual const std::string & get_op_name() const = 0;

    virtual const std::string & get_op_name(int node_idx) const = 0;

    virtual void visit_subgraph(std::function<void(std::shared_ptr<GgmlDecoder>, int node_idx)> node_visitor) const = 0;

    virtual int get_op_case(int node_idx) const = 0;

    virtual const std::map<std::string, ModelInputInfo> & get_model_inputs() const = 0;
    virtual const std::map<std::string, ModelExtraInputInfo> & get_model_extra_inputs() const = 0;
    virtual const std::map<std::string, std::shared_ptr<ov::Node>> & get_model_weights() const = 0;
    virtual std::set<std::string> get_model_output_names() const = 0;
    // KV-only prefill (GGML_OPENVINO_KV_ONLY_PREFILL): the model keeps only the cache outputs, see
    // pass::KeepCacheResults.
    virtual bool is_kv_only_outputs() const { return false; }
    // The outputs that write a KV or recurrent cache.
    virtual std::set<std::string> get_cache_output_names() const { return {}; }

    virtual int32_t * get_rope_params() const = 0;

    // KV cache size in cells (0 if unknown).
    virtual int get_ctx_size() const { return 0; }

    virtual int get_ssm_state_size() const = 0;

    virtual std::map<std::string, std::string> get_kv_param_res_names() const = 0;

    virtual bool is_static() const = 0;

    virtual bool is_stateful() const = 0;

    virtual bool is_prefill() const = 0;

    // Tokens of a static graph: the prefill chunk size or 1 for decode
    virtual int get_static_n_tokens() const = 0;

    virtual bool is_splited_model() const = 0;

    virtual int is_swa_layer(int layer) const = 0;

    virtual int32_t get_op_dynamic_dim(int node_idx) const = 0;
    virtual int32_t get_view_input_dynamic_dim(int node_idx, const std::string & name, size_t view_index) const = 0;
    virtual std::vector<int64_t> get_vision_reshape_pattern(int node_idx) const = 0;
    virtual std::optional<FlatKvNodeInfo> get_flat_kv_node_info(int node_idx, int input_idx = -1) const {
        (void) node_idx;
        (void) input_idx;
        return std::nullopt;
    }
    virtual std::optional<FusedSdpaInfo> get_fused_sdpa_info(int node_idx) const {
        (void) node_idx;
        return std::nullopt;
    }
    virtual bool is_fused_sdpa_skipped(int node_idx) const {
        (void) node_idx;
        return false;
    }
};

}  // namespace ggml
}  // namespace frontend
}  // namespace ov
