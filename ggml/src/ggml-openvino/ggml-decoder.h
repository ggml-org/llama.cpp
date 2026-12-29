#pragma once

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "openvino/decoder.h"

#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <openvino/core/partial_shape.hpp>
#include <openvino/runtime/tensor.hpp>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct ModelParams {
    int ctx = -1;
    int ctx_per_seq = -1;
    int ctx_per_seq_swa = -1;
    int n_seq = 1;
    int n_heads_kv = -1;
    // Per-layer KV head count. gemma-4 12B interleaves 8 x 256 sliding layers with 1 x 512
    // full-attention layers, so no single scalar describes every layer. Keyed by layer, not by
    // layer TYPE, because the SWA classification depends on the context size (extents tie at a
    // small -c) while the head count does not.
    std::map<int, int> n_heads_kv_per_layer;
    int head_size = -1;
    int state_size = -1;  // for SSM molels, eg qwen35
    int32_t rope_params[16] = {};
    int n_rs_slots = -1;
    bool has_rs_rollback = false;
    bool mixed_rope_params = false;
    bool is_cacheless_attn = false;
    // rows of the last node of a cacheless graph: with pooling, the length of the pooling index (cls)
    int cacheless_output_rows = -1;
    bool is_dynamic_vision = false;
    // the graph writes a transposed V cache (`-fa off`: one value element per row, tokens along the row)
    bool v_trans = false;
    // the graph has FLASH_ATTN_EXT with logit soft-capping (gemma-2)
    bool softcap_attn = false;
    std::vector<int> swa_layers;
    // The sliding-window mask tensor, identified in compute_llm_params() by grouping attention
    // layers on the mask they consume. Only used to tell the two masks apart when naming OV
    // parameters -- both carry the same tensor name. Null when the graph has a single mask.
    const ggml_tensor * swa_mask = nullptr;
    // The attention masks that are graph inputs, by identity: gemma-4's KV-shared layers also read them through
    // GET_ROWS, which must resolve to the same OV parameter as the attention ops
    std::set<const ggml_tensor *> kq_masks;
    // gemma-4's KV-shared layers attend for the output rows only (prune_shared in src/models/gemma4.cpp): llama.cpp
    // copies their mask rows from the input masks on the host into separate inputs (out_mask, out_mask_swa), and
    // gathers their activations, positions and per-layer embeddings with an index list (inp_prune_ids). The static
    // models bind the input masks per prefill chunk, so these masks are not graph inputs: each maps to the input
    // mask it copies, and the OV model gathers its rows from that mask with inp_prune_ids instead.
    std::map<const ggml_tensor *, const ggml_tensor *> pruned_masks;
    const ggml_tensor * prune_ids = nullptr;
    // the output rows among the gathered rows (inp_prune_keep)
    const ggml_tensor * prune_keep = nullptr;

    std::vector<std::string> kv_names;
    size_t kv_buffer_ctx_id = 0;

    bool same_rope_params(const ModelParams & other) const {
        return mixed_rope_params == other.mixed_rope_params &&
               memcmp(rope_params, other.rope_params, sizeof(int32_t) * 16) == 0;
    }

    // swa_layers: the masks and KV write indices of these layers are separate graph inputs
    bool can_reuse_dynamically(const ModelParams & other) const {
        return same_rope_params(other) && n_rs_slots == other.n_rs_slots && has_rs_rollback == other.has_rs_rollback &&
               swa_layers == other.swa_layers;
    }

    bool can_reuse_statically(const ModelParams & other) const {
        return same_rope_params(other) && ctx == other.ctx && n_rs_slots == other.n_rs_slots &&
               has_rs_rollback == other.has_rs_rollback && swa_layers == other.swa_layers &&
               cacheless_output_rows == other.cacheless_output_rows;
    }

    bool kv_buffer_changed(const ModelParams & other) const {
        return kv_buffer_ctx_id != other.kv_buffer_ctx_id || ctx_per_seq != other.ctx_per_seq;
    }

    // one KV head in some layer (MLA's compressed KV, MQA)
    bool has_single_kv_head() const {
        if (n_heads_kv == 1) {
            return true;
        }
        for (const auto & layer : n_heads_kv_per_layer) {
            if (layer.second == 1) {
                return true;
            }
        }
        return false;
    }
};

struct ComputeParams {
    int n_seq_active = 1;
    int seq_active_start = 0;
    int attention_size = -1;
    int attention_size_swa = -1;
    int attention_size_static = -1;  // whole-buffer fallback KV fill level (split whisper graphs)
    int n_kv = -1;                   // KV rows that the KQ mask covers, before a static graph picks its window
    int flat_kv_write_head = -1;     // shared write head for flat multi-layer self-attn KV (whisper)
    int flat_kv_write_len = -1;      // token count written at flat_kv_write_head
    // OV names of the KQ mask inputs that n_seq_active (mask->ne[3]) and attention_size(_swa) (mask->ne[0]) were read from
    std::string mask_name;
    std::string mask_swa_name;
    // Sliding window width, read back from the band of ggml's own SWA mask. ggml never passes
    // n_swa down to a backend, but fill_mask() bakes it into the mask contents, so the widest
    // unmasked row recovers it. Shorter than n_swa while the sequence is still short, which is
    // harmless: every causal pair is inside the window then anyway.
    int swa_window = -1;
    int input_len = -1;
    int token_len_per_seq = -1;
    int output_len = 1;

    int cache_rs_reset_idx = -1;
    int cache_rs_reset_len = -1;
    // A single row plan can reset multiple banks when their reset ranges agree.
    bool shared_rs_reset = true;

    // The s_copy map lists the active rows first.
    int s_copy_active_slot_len = -1;
    // First slot for each kind of writeback. -2 means its banks use different destinations.
    int64_t conv_history_slot_begin = -1;
    int64_t gdn_state_slot_begin = -1;

    // Runtime writeback offsets are refreshed per batch. Convolution SET_ROWS also supplies overlapping window counts and snapshot plane strides.
    struct RsWriteback {
        int64_t slot_begin = 0;  // first cache slot written
        int64_t src_begin = -1;  // first source column of a conv-state window
        int64_t seq_count = -1;
        int64_t snapshot_stride = -1;
        int64_t window_count = -1;
    };

    std::map<std::string, RsWriteback> rs_writebacks;
    std::map<std::string, int64_t> sampling_rows;
    std::map<std::string, int64_t> gdn_attention_rows;

    struct ReplayBatch {
        std::vector<int64_t> row_pairs;
        std::vector<int64_t> reset_rows;
        std::vector<int32_t> counts;
    };

    std::optional<ReplayBatch> replay;
    // GGML layout metadata that cannot be recovered after flattening a vision grid.
    std::map<std::string, std::vector<int64_t>> vision_shapes;
    std::map<std::string, std::vector<float>> vision_projections;
    // First cache slot of each read of the ubatch states from the cache (is_rs_cache_read), per batch.
    std::map<std::string, int64_t> rs_read_slots;
};

// defined below; declared here because GgmlOvDecoder uses it inline
std::optional<int> extract_layer_from_name(const std::string & name);

// detects the MoE expert-plane-sum ADD chain (see definition); used by supports_op too
bool is_moe_expert_sum_add(const ggml_tensor * node);

// The tensors of one MoE block (build_moe_ffn: softmax router, top-k, SwiGLU experts, weighted expert sum), found from the
// outermost ADD of the expert sum. Used to translate the block as a whole (see translate_moe_tiled).
struct moe_block {
    const ggml_tensor * probs = nullptr;  // router SOFT_MAX
    const ggml_tensor * x = nullptr;      // input of the gate and up projections
    const ggml_tensor * gate = nullptr;   // expert weights [k, m, n_expert]
    const ggml_tensor * up = nullptr;
    const ggml_tensor * down = nullptr;
    const ggml_tensor * down_out = nullptr;  // MUL_MAT_ID of the down projection, [n_embd, n_expert_used, n_tokens]
    const ggml_tensor * clamp = nullptr;     // CLAMP of the weight sum when the top-k weights are normalized
};
bool match_moe_block(const ggml_tensor * sum_add, moe_block & block);

class GgmlOvDecoder : public ov::frontend::ggml::GgmlDecoder {
public:
    static bool is_dynamic_vision_graph(const ggml_cgraph * cgraph);
    // OV order: -2 reads the runtime target; -1 infers one extent; nonnegative values are invariant.
    static std::vector<int64_t> vision_reshape_pattern(const ggml_tensor * node);
    std::vector<int64_t> get_vision_reshape_pattern(int node_idx) const override {
        return vision_reshape_pattern(m_node_info_list[node_idx].node);
    }
    static std::string get_tensor_name(const ggml_cgraph * cgraph, const ggml_tensor * tensor);
    struct NodeInfo {
        ggml_tensor * node;
        std::string node_name;
        std::string node_op_type;
        std::map<std::string, ggml_tensor *> node_inputs;
        std::map<std::string, std::vector<std::pair<std::string, ggml_tensor *>>> node_inputs_views;
        std::vector<std::string> node_inputs_names;
        int node_op_case = 0;
        void * data_addr;
    };

    const ggml_cgraph * get_cgraph() const { return m_cgraph; }

    // Graph decoder
    GgmlOvDecoder(ggml_cgraph * cgraph,
                  ModelParams & model_params,
                  ComputeParams & compute_params,
                  std::map<std::string, std::shared_ptr<ov::Node>> & model_weights,
                  bool is_static,
                  bool is_stateful = false,
                  bool model_is_splitted = false,
                  bool is_prefill = false,
                  int prefill_chunk_size = 256);

    // Naive graph decoder
    GgmlOvDecoder(ggml_cgraph * cgraph, std::map<std::string, std::shared_ptr<ov::Node>> & model_weights);

    virtual ov::Any get_attribute(const std::string & name) const override {
        return nullptr;
        GGML_UNUSED(name);
    }

    virtual ov::PartialShape get_input_shape(int node_idx, const std::string & name) const override;

    virtual std::vector<size_t> get_input_stride(int node_idx, const std::string & name) const override;

    virtual size_t get_view_input_size(int node_idx, const std::string & name) const override;

    virtual size_t get_view_input_offset(int node_idx, const std::string & name, size_t view_index) const override;

    virtual size_t get_view_input_src_offset(int node_idx, const std::string & name, size_t view_index) const override;

    virtual std::vector<size_t> get_view_input_stride(int node_idx,
                                                      const std::string & name,
                                                      size_t view_index) const override;

    virtual std::vector<size_t> get_view_input_src_stride(int node_idx,
                                                          const std::string & name,
                                                          size_t view_index) const override;

    virtual ov::Shape get_view_input_ggml_shape(int node_idx,
                                                const std::string & name,
                                                size_t view_index) const override;

    virtual ov::Shape get_view_input_src_ggml_shape(int node_idx,
                                                    const std::string & name,
                                                    size_t view_index) const override;

    virtual ov::PartialShape get_view_input_ov_shape(int node_idx,
                                                     const std::string & name,
                                                     size_t view_index) const override;

    virtual std::string get_view_input_name(int node_idx, const std::string & name, size_t view_index) const override;

    virtual std::string get_view_input_src_name(int node_idx,
                                                const std::string & name,
                                                size_t view_index) const override;

    virtual ov::element::Type get_input_type(int node_idx, const std::string & name) const override;

    virtual size_t get_input_size() const override;

    virtual size_t get_input_size(int node_idx) const override;

    virtual void get_input_node(size_t input_port_idx,
                                std::string & producer_name,
                                std::string & producer_output_port_name,
                                size_t & producer_output_port_index) const override {
        GGML_UNUSED(input_port_idx);
        GGML_UNUSED(producer_name);
        GGML_UNUSED(producer_output_port_name);
        GGML_UNUSED(producer_output_port_index);
    }

    virtual std::vector<std::string> get_input_names(int node_idx) const override;

    virtual ov::PartialShape get_output_shape(int node_idx) const override;

    virtual ov::element::Type get_output_type(int node_idx) const override;

    virtual int get_input_ggml_type(int node_idx, const std::string & name) const override;

    virtual int get_output_ggml_type(int node_idx) const override;

    virtual std::vector<size_t> get_output_stride(int node_idx) const override;

    virtual int32_t * get_input_op_params(int node_idx, const std::string & name) const override;

    virtual int32_t * get_output_op_params(int node_idx) const override;

    virtual size_t get_output_op_offset(int node_idx) const override;

    virtual std::vector<std::string> get_output_names(int node_idx) const override;

    virtual std::string get_inplace_op_src(int node_idx) const override;

    virtual bool is_view_like_alias_of(int node_idx, const std::string & view_src_name) const override;

    virtual const std::string & get_op_type() const override;

    virtual const std::string & get_op_type(int node_idx) const override;

    virtual const std::string & get_op_name() const override;

    virtual const std::string & get_op_name(int node_idx) const override;

    virtual int32_t get_op_dynamic_dim(int node_idx) const override;

    virtual int32_t get_view_input_dynamic_dim(int node_idx,
                                               const std::string & name,
                                               size_t view_index) const override;

    virtual void visit_subgraph(
        std::function<void(std::shared_ptr<GgmlDecoder>, int node_idx)> node_visitor) const override;

    ggml_tensor * get_input_ggml_tensor(const std::string & name) const {
        auto it = m_inputs.find(name);
        if (it == m_inputs.end()) {
            throw std::runtime_error("OpenVINO ggml input not found: " + name);
        }
        return it->second;
    }

    virtual int get_op_case(int node_idx) const override { return m_node_info_list[node_idx].node_op_case; }

    virtual const std::map<std::string, ov::frontend::ggml::ModelInputInfo> & get_model_inputs() const override {
        return m_model_inputs;
    }

    virtual const std::map<std::string, ov::frontend::ggml::ModelExtraInputInfo> & get_model_extra_inputs() const override {
        return m_model_extra_inputs;
    }

    virtual const std::map<std::string, std::shared_ptr<ov::Node>> & get_model_weights() const override {
        return m_model_weights;
    }

    virtual std::set<std::string> get_model_output_names() const override { return m_model_output_names; }

    virtual std::set<std::string> get_cache_output_names() const override {
        std::set<std::string> names;
        for (const auto & name : m_model_output_names) {
            if (m_flat_kv_slices.count(name) != 0 || m_flat_kv_append_outputs.count(name) != 0) {
                names.insert(name);
                continue;
            }
            const auto it = m_model_outputs.find(name);
            if (it != m_model_outputs.end() &&
                (is_kvcache(it->second, nullptr) || is_recurrent_cache(it->second))) {
                names.insert(name);
            }
        }
        return names;
    }

    virtual bool is_kv_only_outputs() const override { return m_kv_only_outputs; }

    // Convert the model with only the cache writes as outputs (GGML_OPENVINO_KV_ONLY_PREFILL); the conversion pipeline
    // then drops everything that only feeds the other outputs, see pass::KeepCacheResults.
    void set_kv_only_outputs(bool kv_only) { m_kv_only_outputs = kv_only; }

    // GET_ROWS of a large host-resident weight table by graph-input ids (GGML_OPENVINO_NPU_HOST_GATHER): its rows
    // are gathered on the host and fed through the "ggml_host_rows_<node>" input instead of an OV Gather.
    static bool is_host_gather_rows(const ggml_tensor * node);
    static constexpr const char * host_rows_prefix = "ggml_host_rows_";
    const ggml_tensor * get_host_gather_rows(const std::string & input_name) const {
        auto it = m_host_gather_rows.find(input_name);
        return it == m_host_gather_rows.end() ? nullptr : it->second;
    }

    const std::map<std::string, ggml_tensor *> & get_model_outputs() const { return m_model_outputs; }

    int get_ctx_size() const override { return m_model_params.ctx; }

    virtual int get_ctx_per_seq() const { return m_model_params.ctx_per_seq; }

    virtual int is_swa_layer(int layer) const override {
        return std::find(m_model_params.swa_layers.begin(), m_model_params.swa_layers.end(), layer) !=
               m_model_params.swa_layers.end();
    }

    // KV head count for one layer. Sliding and full layers can differ (gemma-4 12B), so callers
    // that reinterpret a KV buffer must use this and not the model-level n_heads_kv.
    int get_n_heads_kv_for_layer(int layer) const {
        auto it = m_model_params.n_heads_kv_per_layer.find(layer);
        return it != m_model_params.n_heads_kv_per_layer.end() ? it->second : m_model_params.n_heads_kv;
    }

    // Same, for a KV cache tensor: its layer comes from the leaf name (cache_k_l<N>).
    int get_n_heads_kv_for_tensor(const ggml_tensor * kv_tensor) const {
        if (auto layer = extract_layer_from_name(std::string(kv_tensor->name)); layer.has_value()) {
            return get_n_heads_kv_for_layer(layer.value());
        }
        return m_model_params.n_heads_kv;
    }

    int get_input_len() const { return m_compute_params.input_len; }

    virtual int32_t * get_rope_params() const override { return const_cast<int32_t *>(m_model_params.rope_params); }

    virtual int get_ssm_state_size() const override { return m_model_params.state_size; }

    virtual std::map<std::string, std::string> get_kv_param_res_names() const override;

    virtual bool is_static() const override { return m_is_static; }

    virtual bool is_stateful() const override { return m_is_stateful; }

    virtual bool is_prefill() const override { return m_is_prefill; }

    virtual int get_static_n_tokens() const override { return m_is_prefill ? m_prefill_chunk_size : 1; }

    virtual bool is_splited_model() const override { return m_model_is_splitted; }

    // The graph has a MoE block that translate_moe_tiled translates (found in set_input_output)
    bool has_moe_block() const { return m_has_moe_block; }

    ov::PartialShape get_graph_input_shape(const ggml_tensor * op,
                                           const ggml_tensor * input,
                                           int dynamic_dim_index = -1) const;

    static void dump_cgraph(const ggml_cgraph * cgraph, std::string & filename);

    static std::shared_ptr<ov::Node> create_weight_node(ggml_tensor * tensor, bool naive = false);

    static std::map<std::string, std::shared_ptr<ov::Node>> create_weight_nodes(ggml_cgraph * cgraph,
                                                                                bool naive = false);

    // Collect just the set of weight-tensor names referenced by the graph, without
    // building (or requantizing) any OV weight nodes. Used by topology checks like
    // is_model_splitted that only need name membership.
    static std::set<std::string> collect_weight_names(ggml_cgraph * cgraph);

    // Drops the cached weight nodes of host (non-OpenVINO) buffers, when no backend uses them any more.
    static void clear_nonov_weight_cache();

    const ggml_tensor * get_tensor_used_op(const ggml_tensor * tensor) const;
    // Same answer as get_tensor_used_op. A static (NPU) decoder answers from an index of the graph that is built with the
    // graph (constructor, update_io) and only read afterwards; every other decoder scans the graph, as before.
    const ggml_tensor * get_tensor_used_op_cached(const ggml_tensor * tensor) const;

    // True if the KV cache is a model input of shape [1, ctx, n_heads_kv, head_size] instead of
    // [1, 1, ctx, n_heads_kv * head_size]. Used for stateless GPU graphs when the cache holds one sequence, one token
    // per row, and is only written by SET_ROWS and read through views that split the rows into heads. The GPU
    // plugin can then fuse the cache write and read into StatelessKV: the new rows are written in place and attention
    // reads the cache without a copy.
    bool is_kvcache_4d(const ggml_tensor * cache) const;

    // True if the KV cache is an input of this graph in the 4-D layout (see is_kvcache_4d)
    bool is_kvcache_4d_input(const ggml_tensor * cache) const { return m_kvcache_4d.count(cache) != 0; }

    // Can the backend keep a copy of the rows of this flat KV buffer in attention layout?
    static bool can_keep_kv_heads(const ggml_tensor * buf);

    // Per-layer virtual slice description for a flat 1-D multi-layer KV buffer (e.g. Whisper).
    struct FlatKvSliceInfo {
        const ggml_tensor * base = nullptr;
        size_t byte_offset = 0;
        ov::Shape runtime_shape;
        ov::PartialShape model_shape;
        ov::element::Type type;
        bool is_input = false;
        bool is_output = false;
        bool is_static_append = false;
        bool pre_transposed = false;
        std::string output_port_name;
    };

    const std::map<std::string, FlatKvSliceInfo> & get_flat_kv_slices() const { return m_flat_kv_slices; }

    std::optional<FlatKvSliceInfo> get_flat_kv_slice(const std::string & name) const {
        auto it = m_flat_kv_slices.find(name);
        if (it == m_flat_kv_slices.end()) {
            return std::nullopt;
        }
        return it->second;
    }

    std::optional<FlatKvSliceInfo> get_flat_kv_append_slice(const std::string & output_name) const {
        auto it = m_flat_kv_append_outputs.find(output_name);
        if (it == m_flat_kv_append_outputs.end()) {
            return std::nullopt;
        }
        return get_flat_kv_slice(it->second);
    }

    virtual std::optional<ov::frontend::ggml::FlatKvNodeInfo> get_flat_kv_node_info(int node_idx,
                                                                                     int input_idx = -1) const override {
        if (input_idx == -1) {
            auto it = m_flat_kv_write_info.find(node_idx);
            return it == m_flat_kv_write_info.end() ? std::nullopt : std::optional(it->second);
        }
        auto it = m_flat_kv_read_info.find({node_idx, input_idx});
        return it == m_flat_kv_read_info.end() ? std::nullopt : std::optional(it->second);
    }

    virtual std::optional<ov::frontend::ggml::FusedSdpaInfo> get_fused_sdpa_info(int node_idx) const override {
        auto it = m_fused_sdpa_info.find(node_idx);
        return it == m_fused_sdpa_info.end() ? std::nullopt : std::optional(it->second);
    }

    virtual bool is_fused_sdpa_skipped(int node_idx) const override {
        return m_fused_sdpa_skipped_nodes.count(node_idx) != 0;
    }

    static bool is_flat_kv_transposed_v_write(const ggml_tensor * node);
    void mark_flat_kv_transposed_writes() const;

    // Reuse a cached ov::Tensor for a virtual flat-KV slice (keyed by port name and backing pointer).
    template <typename Make>
    ov::Tensor cached_kv_slice_tensor_ptr(const std::string & port_name,
                                          const void * ptr,
                                          size_t buffer_ctx_id,
                                          const ov::element::Type & type,
                                          const ov::Shape & shape,
                                          Make && make) const {
        auto & entry = m_kv_slice_tensor_cache[port_name];
        if (!entry.tensor || entry.data != ptr || entry.type != type || entry.shape != shape ||
            entry.buffer_ctx_id != buffer_ctx_id) {
            entry = {ptr, type, shape, make(), next_tensor_id(), buffer_ctx_id};
        }
        m_last_kv_tensor_id = entry.id;
        return entry.tensor;
    }

    template <typename Make>
    ov::Tensor cached_kv_slice_tensor(const std::string & port_name,
                                      const ggml_tensor * base,
                                      size_t byte_offset,
                                      size_t buffer_ctx_id,
                                      const ov::element::Type & type,
                                      const ov::Shape & shape,
                                      Make && make) const {
        const void * ptr = static_cast<const uint8_t *>(base->data) + byte_offset;
        return cached_kv_slice_tensor_ptr(port_name, ptr, buffer_ctx_id, type, shape, std::forward<Make>(make));
    }

    // True if each row of the KV cache holds one token. With `-fa off`, llama.cpp keeps the V cache transposed
    // and writes it one element per row, so its first rows do not hold the first tokens.
    bool is_kvcache_token_rows(const ggml_tensor * cache) const;

    // Reuse the KV cache ov::Tensor while pointer, type and shape stay the same (a new USM tensor costs microseconds).
    template <typename Make>
    ov::Tensor cached_kv_tensor(const ggml_tensor * kv,
                                const ov::element::Type & type,
                                const ov::Shape & shape,
                                Make && make) const {
        auto & entry = m_kv_tensor_cache[kv];
        if (!entry.tensor || entry.data != kv->data || entry.type != type || entry.shape != shape) {
            entry = {kv->data, type, shape, make(), next_tensor_id()};
        }
        m_last_kv_tensor_id = entry.id;
        return entry.tensor;
    }

    // Id of the tensor returned by the last cached_kv_tensor() call, 0 if there was no call since the last read.
    uint64_t take_last_kv_tensor_id() const { return std::exchange(m_last_kv_tensor_id, 0); }

    // Ids are never 0 and never reused: the same id means the same ov::Tensor.
    uint64_t next_tensor_id() const { return ++m_tensor_id; }

    // What one infer request port holds between inferences (dynamic GPU path).
    struct ov_port_binding {
        ov::Tensor staging;  // Backend-owned USM storage bound to this port
        void * staging_ptr = nullptr;
        size_t staging_bytes = 0;
        uint64_t staging_id = 0;
        uint64_t bound_id = 0;  // id of the tensor bound to the port, 0 if not known
        ov::Shape bound_shape;
        ov::element::Type bound_type;
    };

    // Port state of `request`, reset when the decoder runs with another request.
    std::vector<ov_port_binding> & port_bindings(bool input, size_t n, const void * request) const {
        if (m_bindings_request != request) {
            m_input_bindings.clear();
            m_output_bindings.clear();
            m_bindings_request = request;
        }
        auto & v = input ? m_input_bindings : m_output_bindings;
        if (v.size() < n) {
            v.resize(n);
        }
        return v;
    }

    std::string get_hfa_history_input_name() const;

    void clear_model_weights() { m_model_weights.clear(); }

    // The execution path supplies the structural vision classification once per compute.
    static std::pair<ModelParams, ComputeParams> compute_llm_params(ggml_cgraph * cgraph,
                                                                  bool is_static,
                                                                  bool dynamic_vision = false);

    const ModelParams & get_model_params() const { return m_model_params; }

    const ComputeParams & get_compute_params() const { return m_compute_params; }

    void set_model_params(const ModelParams & model_params) { m_model_params = model_params; }

    void set_compute_params(const ComputeParams & compute_params) { m_compute_params = compute_params; }

    // Per-request storage: scalar runtime controls are host-produced and shape inference
    // may read them. USM host allocations let the GPU consume them without tiny uploads.
    std::map<std::string, ov::Tensor> runtime_input_storage;
    std::map<std::string, ov::Tensor> runtime_input_tensors;
    std::map<std::string, ov::Tensor> runtime_output_scratch;

    // OpenVINO device that runs the graph, e.g. GPU.1
    std::string device;

    bool m_is_static = false;
    bool m_is_stateful = false;
    bool m_is_prefill = false;
    bool m_naive = false;
    int m_prefill_chunk_size = 0;
    bool m_model_is_splitted = false;  // label the cgraph is splited or not

    static ov::Shape get_shape(const ggml_tensor * tensor);
    static std::vector<size_t> get_stride(const ggml_tensor * tensor);
    static ov::element::Type get_ov_type(const ggml_tensor * tensor);
    static std::string compute_op_type(const ggml_tensor * node);
    void add_extra_inputs();

    struct FlatKvViewBinding {
        const ggml_tensor * tensor = nullptr;
        int64_t ne0 = 0;  // 0 for Pattern A reads where n_kv grows each token
        int64_t ne1 = 0;  // 0 for Pattern A reads where n_kv grows each token
        size_t nb1 = 0;
        size_t view_offs = 0;
    };
    void update_io(ggml_cgraph * cgraph);
    bool is_bound_to(const ggml_cgraph * cgraph) const;

    // An activation from another backend holds n_tokens in a shape with no dynamic dim.
    bool has_fixed_split_input(int64_t n_tokens) const;

    // Can this decoder run a graph with n_tokens tokens? The dynamic dims are read from the shapes. With one token and
    // one KV head, the head dim and the token dim have the same size and stride (MLA's reshape_3d(kv, n, 1, n_tokens)).
    bool can_run_tokens(int n_tokens) const { return !m_token_dim_ambiguous || n_tokens == 1; }

    bool is_token_dim_ambiguous() const { return m_token_dim_ambiguous; }

    static bool is_inp_tok(const ggml_tensor * tensor, const ggml_tensor * op) {
        return op->op == GGML_OP_GET_ROWS && tensor == op->src[1] && op->src[0]->op == GGML_OP_NONE;
    }

    // Gemma 4 supplies a single padding ID for the whole image batch (TAG_GEMMA4_IMG_PADDING).
    // A one-token text batch has the same shape but must still use the normal chunk layout.
    static bool is_inp_tok_broadcast(const ggml_tensor * tensor, const ggml_tensor * op) {
        return op && tensor && is_inp_tok(tensor, op) && tensor->type == GGML_TYPE_I32 &&
               op->ne[1] == 1 && ggml_nelements(tensor) == 1 && std::strcmp(op->name, "inp_per_layer_multimodal") == 0;
    }

    static bool is_inp_pos(const ggml_tensor * tensor, const ggml_tensor * op) {
        return op->op == GGML_OP_ROPE && tensor == op->src[1];
    }

    // IMROPE and VISION pack 4 stacked position planes (t/h/w/e) into inp_pos, each of length
    // n_tokens; other modes carry a single position per token.
    static int get_inp_pos_n_planes(const ggml_tensor * op) {
        const int mode = op->op_params[2];
        return (mode == GGML_ROPE_TYPE_IMROPE || mode == GGML_ROPE_TYPE_VISION || (mode & GGML_ROPE_TYPE_MROPE)) ? 4 : 1;
    }

    static bool is_inp_emb(const ggml_tensor * tensor, const ggml_tensor * op) {
        return tensor->op == GGML_OP_GET_ROWS && op->op == GGML_OP_RMS_NORM;
    }

    // Raw float input [n_embd, n_tokens]: DFlash/DSpark/EAGLE3 features into fc, or raw embd batch / EAGLE3 g-embd into RMS_NORM
    // MUL_MAT needs a weight leaf as src[0], so inp_mean (src[0] is computed) does not match
    static bool is_inp_embd_leaf(const ggml_tensor * tensor, const ggml_tensor * op) {
        if (tensor->op != GGML_OP_NONE || !(tensor->flags & GGML_TENSOR_FLAG_INPUT) || tensor->type != GGML_TYPE_F32) {
            return false;
        }
        if (op->op == GGML_OP_MUL_MAT) {
            return op->src[1] == tensor && op->src[0] != nullptr && op->src[0]->op == GGML_OP_NONE;
        }
        if (op->op == GGML_OP_VIEW) {
            // Qwen3-VL views the main embedding and DeepStack features in each wide input row.
            // Chunk the complete rows before slicing them, not the individual views.
            return op->src[0] == tensor && std::strcmp(tensor->name, "inp_embd") == 0 &&
                   ggml_is_matrix(tensor) && ggml_is_contiguous(tensor) &&
                   op->ne[1] == tensor->ne[1] && op->nb[1] == tensor->nb[1];
        }
        return (op->op == GGML_OP_RMS_NORM || op->op == GGML_OP_NORM) && op->src[0] == tensor;
    }

    // true if any node of the current graph uses tensor as a raw embd input (see is_inp_embd_leaf)
    bool has_inp_embd_leaf_use(const ggml_tensor * tensor) const;

    static bool is_activation_input(const ggml_tensor * tensor, const ggml_tensor * op) {
        if (tensor == nullptr || op == nullptr || tensor->type != GGML_TYPE_F32 || tensor->ne[2] != 1 ||
            tensor->ne[3] != 1 || (tensor->buffer != nullptr && tensor->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS)) {
            return false;
        }
        // Gemma applies per-token scaling to supplied image embeddings.
        const bool scaled_input = op->op == GGML_OP_MUL && (tensor->flags & GGML_TENSOR_FLAG_INPUT) &&
                                  is_inp_scale_rows(op->src[1], op);
        return (op->op == GGML_OP_RMS_NORM || op->op == GGML_OP_NORM || op->op == GGML_OP_L2_NORM || scaled_input) &&
               op->src[0] == tensor && (tensor->op == GGML_OP_NONE || tensor->op == GGML_OP_CPY);
    }

    // Keep the dynamic Parameter shape and split-input cache key in sync. A host token lookup
    // can feed other ops before normalization (e.g. Granite's SCALE), so identify it by its inputs.
    static bool is_dynamic_embedding_input(const ggml_tensor * tensor, const ggml_tensor * op) {
        if (!tensor || !op) {
            return false;
        }
        if (is_inp_emb(tensor, op) || is_activation_input(tensor, op)) {
            return true;
        }
        if (tensor->op != GGML_OP_GET_ROWS || tensor->type != GGML_TYPE_F32 || tensor->ne[2] != 1 || tensor->ne[3] != 1) {
            return false;
        }
        const auto * table = tensor->src[0];
        const auto * ids = tensor->src[1];
        return table && table->buffer && table->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
               ids && (ids->flags & GGML_TENSOR_FLAG_INPUT) && ids->type == GGML_TYPE_I32 && is_inp_tok(ids, tensor);
    }

    static bool is_inp_mask(const ggml_tensor * tensor, const ggml_tensor * op) {
        // a CPY of a quantized KV cache is the K shift (llama_kv_cache::build_rope_shift)
        return (op->op == GGML_OP_CPY && !is_quantized_kvcache(tensor)) ||
               (op->op == GGML_OP_FLASH_ATTN_EXT && tensor == op->src[3]) ||
               (op->op == GGML_OP_SOFT_MAX && tensor == op->src[1]);
    }

    static bool is_inp_mean(const ggml_tensor * tensor, const ggml_tensor * op) {
        return op->op == GGML_OP_MUL_MAT && tensor == op->src[1] && tensor->op == GGML_OP_NONE &&
               (tensor->flags & GGML_TENSOR_FLAG_INPUT) && tensor->type == GGML_TYPE_F32 &&
               op->src[0] != nullptr && op->src[0]->op != GGML_OP_NONE;
    }

    // per-token embedding scale [1, n_tokens] (inp->scale_rows in llama-graph.cpp)
    static bool is_inp_scale_rows(const ggml_tensor * tensor, const ggml_tensor * op) {
        return tensor && op->op == GGML_OP_MUL && tensor == op->src[1] &&
               (tensor->flags & GGML_TENSOR_FLAG_INPUT) && tensor->type == GGML_TYPE_F32 &&
               tensor->ne[0] == 1 && tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
               op->src[0]->ne[1] == tensor->ne[1] && op->src[0]->ne[2] == 1 && op->src[0]->ne[3] == 1;
    }

    // per-token attention scale [1, 1, n_tokens] of Llama 4 and Ministral 3 (build_inp_attn_scale in llama-graph.cpp), multiplied with Q [head_dim, n_head, n_tokens]. The name tells it apart from a scalar input when there is one token
    static bool is_inp_attn_scale(const ggml_tensor * tensor, const ggml_tensor * op) {
        return tensor && op->op == GGML_OP_MUL && tensor == op->src[1] && tensor->op == GGML_OP_NONE &&
               (tensor->flags & GGML_TENSOR_FLAG_INPUT) && tensor->type == GGML_TYPE_F32 && tensor->ne[0] == 1 &&
               tensor->ne[1] == 1 && tensor->ne[3] == 1 && op->src[0]->ne[2] == tensor->ne[2] &&
               std::strstr(tensor->name, "inp_attn_scale") != nullptr && !is_inp_scale_rows(tensor, op);
    }

    // ROPE frequency factors that are a weight (a leaf). Factors computed in the graph stay a regular input.
    static bool is_rope_freqs_weight(const ggml_tensor * tensor, const ggml_tensor * op) {
        return op->op == GGML_OP_ROPE && tensor == op->src[2] && tensor->op == GGML_OP_NONE;
    }

    static bool is_recurrent_cache(const ggml_tensor * tensor) {
        return tensor != nullptr && (strncmp(tensor->name, "cache_r_l", strlen("cache_r_l")) == 0 ||
                                     strncmp(tensor->name, "cache_s_l", strlen("cache_s_l")) == 0 ||
                                     strncmp(tensor->name, "cache_ple_r_l", strlen("cache_ple_r_l")) == 0 ||
                                     strncmp(tensor->name, "cache_sp", strlen("cache_sp")) == 0);
    }

    static bool is_recurrent_cache_reset(const ggml_tensor * node) {
        const bool is_scale_or_fill = node->op == GGML_OP_SCALE || node->op == GGML_OP_FILL;
        return is_scale_or_fill && node->view_src != nullptr && is_recurrent_cache(node->view_src);
    }

    // build_rs gathers the states to move into the ubatch cells from the cache: the index list is an offset-0
    // VIEW of the s_copy leaf with all its rows, or none when the states are already in place
    static bool is_rs_cache_gather(const ggml_tensor * node);

    // build_rs reads the ubatch states from the cache after the move: a whole-row VIEW of the reshaped cache.
    // The zeroed state and the move destination are views of the same shape, written by an in-place op.
    static bool is_rs_cache_read(const ggml_cgraph * cgraph, const ggml_tensor * node);

    static bool is_gdn_snapshot_writeback(const ggml_tensor * node) {
        if (!(node != nullptr && node->op == GGML_OP_CPY && node->src[0] != nullptr &&
               node->src[0]->op == GGML_OP_VIEW && node->src[0]->src[0] != nullptr &&
               node->src[0]->src[0]->op == GGML_OP_GATED_DELTA_NET && node->src[0]->src[0]->op_params[0] > 1 &&
               node->src[1] != nullptr && node->src[1]->op == GGML_OP_VIEW && node->view_src != nullptr &&
               node->src[1]->view_src == node->view_src && node->src[0]->ne[0] == node->src[1]->ne[0] &&
               node->src[1]->nb[1] > 0 && node->src[1]->nb[1] == ggml_row_size(node->type, node->ne[0]) &&
               node->src[1]->nb[2] % node->src[1]->nb[1] == 0 &&
               node->src[1]->view_offs % node->src[1]->nb[1] == 0)) {
            return false;
        }
        const auto * source = node->src[0];
        const auto * destination = node->src[1];
        const auto * packed = source->src[0];
        if (node->type != GGML_TYPE_F32 || source->type != node->type || destination->type != node->type ||
            node->view_src->type != node->type || !ggml_is_contiguous(node->view_src) ||
            packed->nb[1] == 0 || source->view_offs % packed->nb[1] != 0 ||
            source->nb[0] != sizeof(float) || destination->nb[0] != sizeof(float) ||
            source->ne[3] != 1 || destination->ne[3] != 1) {
            return false;
        }
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            if (source->ne[i] <= 0 || source->ne[i] != destination->ne[i]) {
                return false;
            }
        }
        const size_t plane_stride = destination->nb[2] / destination->nb[1];
        if (plane_stride == 0 || size_t(destination->ne[1]) > plane_stride -
            (destination->view_offs / destination->nb[1]) % plane_stride) {
            return false;
        }
        for (const auto * view : {source, destination}) {
            size_t remaining = ggml_nbytes(view == source ? packed : node->view_src);
            if (view->view_offs > remaining || remaining - view->view_offs < sizeof(float)) {
                return false;
            }
            remaining -= view->view_offs + sizeof(float);
            for (int i = 0; i < GGML_MAX_DIMS; ++i) {
                const size_t count = view->ne[i] - 1;
                if (view->nb[i] != 0 && count > remaining / view->nb[i]) {
                    return false;
                }
                remaining -= count * view->nb[i];
            }
        }
        return true;
    }

    static bool is_sampling_view(const ggml_tensor * node) {
        return node != nullptr && node->op == GGML_OP_VIEW && node->src[0] != nullptr &&
               node->src[0]->op == GGML_OP_PAD && node->ne[0] == node->src[0]->ne[0] &&
               node->ne[1] == 1 && node->ne[2] == 1 && node->ne[3] == 1;
    }

    static bool is_sampling_top_k(const ggml_tensor * node) {
        return node != nullptr && node->op == GGML_OP_TOP_K && node->src[0] != nullptr &&
               node->src[0]->op == GGML_OP_RESHAPE && is_sampling_view(node->src[0]->src[0]);
    }

    bool is_direct_gdn_view(const ggml_tensor * node) const;

    // A q8_0 or q4_0 KV cache, a view or reshape of it, or a SET_ROWS or CPY (K shift) into it. OpenVINO sees its bytes in the ggml block layout, i8 [.., row bytes]; SET_ROWS quantizes the new rows and the KV PERMUTE dequantizes the read ones.
    static bool is_quantized_kvcache(const ggml_tensor * tensor) {
        if (tensor == nullptr || (tensor->type != GGML_TYPE_Q8_0 && tensor->type != GGML_TYPE_Q4_0) ||
            (tensor->op != GGML_OP_NONE && tensor->op != GGML_OP_VIEW && tensor->op != GGML_OP_RESHAPE &&
             tensor->op != GGML_OP_SET_ROWS && tensor->op != GGML_OP_CPY)) {
            return false;
        }
        const ggml_tensor * base = tensor->view_src != nullptr ? tensor->view_src : tensor;
        return base->type == tensor->type &&
               (strncmp(base->name, "cache_k_l", 9) == 0 || strncmp(base->name, "cache_v_l", 9) == 0);
    }

    // A view of an attention KV cache (cache_k_l<N>, cache_v_l<N>, also with an SWA tag), not of a recurrent state.
    static bool is_attn_kvcache_view(const ggml_tensor * tensor) {
        const ggml_tensor * root = tensor->view_src != nullptr ? tensor->view_src : tensor;
        return strncmp(root->name, "cache_", 6) == 0 && is_kvcache(root, nullptr);
    }

    static bool is_kvcache(const ggml_tensor * tensor, const ggml_tensor * op) {
        if (tensor == nullptr || is_recurrent_cache(tensor)) {
            return false;
        }
        return (tensor->buffer != nullptr && tensor->buffer->usage == GGML_BACKEND_BUFFER_USAGE_ANY) ||
               (op != nullptr && op->op == GGML_OP_SET_ROWS && op->src[2] == tensor);
    }

    static bool is_conv_state_writeback(const ggml_tensor * node) {
        return node->op == GGML_OP_CPY && node->view_src != nullptr && is_recurrent_cache(node->view_src) &&
               node->src[0] != nullptr && node->src[0]->op == GGML_OP_VIEW && node->src[0]->src[0] != nullptr &&
               node->src[0]->src[0]->op == GGML_OP_CONCAT && node->src[1] != nullptr &&
               node->src[1]->op == GGML_OP_VIEW && node->src[1]->view_src == node->view_src;
    }

    // The final-state writeback of SSM_SCAN (K == 1): the state tail of the packed [y | state]
    // output copied into a slot block of the recurrent cache.
    static bool is_ssm_state_writeback(const ggml_tensor * node) {
        if (!(node != nullptr && node->op == GGML_OP_CPY && node->view_src != nullptr && node->src[0] != nullptr &&
              node->src[0]->op == GGML_OP_VIEW && node->src[0]->src[0] != nullptr &&
              node->src[0]->src[0]->op == GGML_OP_SSM_SCAN && node->src[0]->src[0]->op_params[0] == 1 &&
              node->src[1] != nullptr && node->src[1]->op == GGML_OP_VIEW &&
              node->src[1]->view_src == node->view_src)) {
            return false;
        }
        const auto * scan = node->src[0]->src[0];
        const auto * src = node->src[0];
        const auto * dst = node->src[1];
        if (node->type != GGML_TYPE_F32 || src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            src->ne[2] != 1 || src->ne[3] != 1) {
            return false;
        }
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            if (src->ne[i] != dst->ne[i]) {
                return false;
            }
        }
        return dst->nb[1] > 0 && dst->view_offs % dst->nb[1] == 0 &&
               src->view_offs == (size_t) ggml_nelements(scan->src[1]) * ggml_type_size(scan->type);
    }

    // build_conv_state_store writes overlapping [history, window, channel, seq] windows into newest-first rollback planes.
    // Match this layout separately from general SET_ROWS.
    static bool is_conv_state_snapshot_writeback(const ggml_tensor * node);

    // SET_ROWS into a column range of each row of a plain 2-D buffer, e.g. build_layer_inp_dev(): every enabled layer
    // input goes to view_2d(layer_inp_dev, n_embd, n_batch, nb1, col * n_embd * elem) at the batch rows of the ubatch.
    // The buffer sits in a regular device buffer, so is_kvcache() matches it: check this first
    static bool is_column_set_rows(const ggml_tensor * node) {
        if (node == nullptr || node->op != GGML_OP_SET_ROWS || node->src[2] == nullptr ||
            node->src[2]->op != GGML_OP_VIEW) {
            return false;
        }
        const ggml_tensor * dst = node->src[2];
        const ggml_tensor * buf = dst->view_src;
        return buf != nullptr && buf->op == GGML_OP_NONE && !is_recurrent_cache(buf) && buf->ne[2] == 1 &&
               buf->ne[3] == 1 && dst->ne[2] == 1 && dst->ne[3] == 1 && dst->ne[0] < buf->ne[0] &&
               dst->nb[0] == buf->nb[0] && dst->nb[1] == buf->nb[1] && dst->ne[1] == buf->ne[1];
    }

    // SET_ROWS into a KV cache, directly or through the [1, n] reshape of the transposed V cache with `-fa off`.
    // Other SET_ROWS write rows of a compute tensor, e.g. the MoE expert-group mask
    static bool is_kvcache_write(const ggml_tensor * node) {
        const ggml_tensor * dst = node->src[2];
        return dst != nullptr && is_kvcache(dst->view_src != nullptr ? dst->view_src : dst, nullptr);
    }

    // GET_ROWS batched over ggml dims 2 and 3, e.g. the MoE expert-group scores
    // ggml_get_rows(ggml_reshape_4d(groups, 1, n_exp_per_group, n_groups, n_tokens), top_groups)
    static bool is_get_rows_batched_4d(const ggml_tensor * node) {
        return node->op == GGML_OP_GET_ROWS && !ggml_is_quantized(node->src[0]->type) &&
               node->src[1]->ne[1] == node->src[0]->ne[2] && node->src[1]->ne[2] == node->src[0]->ne[3] &&
               node->src[1]->ne[3] == 1;
    }

    static bool is_kv_idx(const ggml_tensor * tensor, const ggml_tensor * op) {
        return op->op == GGML_OP_SET_ROWS && op->src[1] == tensor;
    }

    bool is_swa_mask(const ggml_tensor * tensor) const {
        return m_model_params.swa_mask != nullptr && tensor == m_model_params.swa_mask;
    }

    bool is_kq_mask(const ggml_tensor * tensor) const { return m_model_params.kq_masks.count(tensor) != 0; }

    bool is_pruned_mask(const ggml_tensor * tensor) const { return m_model_params.pruned_masks.count(tensor) != 0; }

    // A graph-input index list of GET_ROWS: out_ids, or the inp->s_copy leaf when build_rs gathers
    // every recurrent state at once.
    static bool is_get_rows_input_idx(const ggml_tensor * tensor, const ggml_tensor * op) {
        return op->op == GGML_OP_GET_ROWS && tensor == op->src[1] && op->src[0]->op != GGML_OP_NONE &&
               op->src[1]->op == GGML_OP_NONE;
    }

    // out_ids, which selects the output rows. The recurrent state gather reads a state cache instead.
    static bool is_output_idx(const ggml_tensor * tensor, const ggml_tensor * op) {
        if (!is_get_rows_input_idx(tensor, op)) {
            return false;
        }
        const ggml_tensor * data = op->src[0];
        while (data != nullptr && (data->op == GGML_OP_VIEW || data->op == GGML_OP_RESHAPE)) {
            data = data->src[0];
        }
        return !is_recurrent_cache(data);
    }

    // the state permutation index input used in SSM/DeltaNet models (inp->s_copy in llama-graph.cpp)
    static bool is_inp_s_copy(const ggml_tensor * tensor, const ggml_tensor * op) {
        return op->op == GGML_OP_GET_ROWS && tensor == op->src[1] &&
               op->src[0]->buffer->usage == GGML_BACKEND_BUFFER_USAGE_ANY;
    }

    std::string get_position_input_ov_name(const ggml_tensor * tensor) const;

private:
    void set_input_output();
    int compute_op_case(const ggml_tensor * node, int node_idx = -1) const;
    bool is_gdn_out_prescaled(const ggml_tensor * gdn) const;
    bool node_is_used_as_src(const int node_idx);
    void compute_model_inputs();
    void compute_model_outputs();
    void detect_flat_kv_patterns();
    void detect_fused_sdpa_patterns();

    // True if tensor is the inp->s_copy index leaf gathered by a recurrent state cache GET_ROWS
    // (possibly through a VIEW), so it gets a dynamic [1,1,1,-1] graph-input shape.
    bool is_s_copy_leaf(const ggml_tensor * tensor) const;

    // An operand of an elementwise op that another backend computed for this split (not a weight, a graph input or a node of m_cgraph).
    bool is_split_activation_input(const ggml_tensor * tensor, const ggml_tensor * op) const;

    // Infer and propagate dynamic-dimension indices for all tensors in the GGML graph.
    void compute_node_dynamic_dims();

    void validate_cgraph() const;

    ggml_cgraph * m_cgraph = nullptr;
    // the tensors of m_cgraph that this decoder points at, for is_bound_to()
    std::vector<const ggml_tensor *> m_graph_tensors;
    // flat-KV view geometry captured in detect_flat_kv_patterns() so same-arena audio_ctx/n_ctx changes rebind
    std::vector<FlatKvViewBinding> m_flat_kv_view_bindings;
    // static decoders only: the first node of m_cgraph that has a tensor as a source
    std::unordered_map<const ggml_tensor *, const ggml_tensor *> m_first_user;
    void build_first_user();
    std::map<std::string, ggml_tensor *> m_inputs;

    std::map<std::string, ov::frontend::ggml::ModelInputInfo> m_model_inputs;
    std::map<std::string, ov::frontend::ggml::ModelExtraInputInfo> m_model_extra_inputs;
    std::map<std::string, std::shared_ptr<ov::Node>> m_model_weights;
    std::map<std::string, ggml_tensor *> m_model_outputs;
    std::set<std::string> m_model_output_names;
    // The model was converted from a one-token graph of a model with one KV head, for can_run_tokens().
    bool m_token_dim_ambiguous = false;
    bool m_kv_only_outputs = false;
    std::map<std::string, const ggml_tensor *> m_host_gather_rows;
    std::vector<NodeInfo> m_node_info_list;
    std::map<ggml_tensor *, int> m_node_dynamic_dims;
    std::set<const ggml_tensor *> m_kvcache_4d;
    std::set<const ggml_tensor *> m_flat_kv_scratch_buffers;
    std::set<const ggml_tensor *> m_flat_kv_bases;
    std::vector<const ggml_tensor *> m_flat_kv_transposed_write_bases;
    std::set<int> m_flat_kv_scratch_writes;
    std::set<int> m_flat_kv_scratch_reads;
    std::map<std::string, FlatKvSliceInfo> m_flat_kv_slices;
    std::map<std::string, std::string> m_flat_kv_append_outputs;
    std::map<int, ov::frontend::ggml::FlatKvNodeInfo> m_flat_kv_write_info;
    std::map<std::pair<int, int>, ov::frontend::ggml::FlatKvNodeInfo> m_flat_kv_read_info;
    std::map<int, ov::frontend::ggml::FusedSdpaInfo> m_fused_sdpa_info;
    std::set<int> m_fused_sdpa_skipped_nodes;
    // The expert-plane VIEWs and inner ADDs of the expert sums that translate_moe_tiled replaces. They are not
    // used, and are translated as pass-throughs: building them can fail, e.g. a VIEW of the last layer whose row
    // count (the output rows) differs from the one its static shape was derived with.
    std::set<const ggml_tensor *> m_moe_tiled_replaced;
    bool m_has_moe_block = false;

    struct kv_tensor_entry {
        const void * data = nullptr;
        ov::element::Type type;
        ov::Shape shape;
        ov::Tensor tensor;
        uint64_t id = 0;
        size_t buffer_ctx_id = 0;
    };

    mutable std::map<const ggml_tensor *, kv_tensor_entry> m_kv_tensor_cache;
    mutable std::map<std::string, kv_tensor_entry> m_kv_slice_tensor_cache;
    mutable uint64_t m_tensor_id = 0;
    mutable uint64_t m_last_kv_tensor_id = 0;
    mutable std::vector<ov_port_binding> m_input_bindings;
    mutable std::vector<ov_port_binding> m_output_bindings;
    mutable const void * m_bindings_request = nullptr;

    ModelParams m_model_params;
    ComputeParams m_compute_params;
};

void print_tensor_address_map(const ggml_cgraph * cgraph);
