#pragma once

#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

#define LLAMA_MAX_SEQ 256

struct llama_cparams;

// State of a DFly2 draft context. Only the active sequences are packed into the draft graph.
struct llama_dfly_inputs {
    struct row {
        std::vector<float> hidden;               // normalized target hidden state of the last accepted token
        std::vector<std::vector<int32_t>> cells; // per draft layer, the target KV cells that the block attends to
    };

    // set once, when the draft attaches to its target
    const llama_cparams * cparams_tgt = nullptr; // rotation settings of the target layers
    std::vector<ggml_tensor *> keys;             // per draft layer, the MLA K rows of its target layer
    std::vector<ggml_tensor *> k_rot;            // per draft layer, the rotation of these rows in a quantized cache, or nullptr

    int32_t n_draft = 0; // proposals per block
    std::vector<row> rows;
};

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    bool     rs_replay;       // roll back by replaying kept tokens instead of keeping n_rs_seq snapshots
    uint32_t n_outputs_max;   // max outputs supported by the context
    uint32_t n_outputs_max_per_seq;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool embeddings_input_dev;
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_dsv4_hc_pre;
    bool fused_dsv4_hc_comb;
    bool fused_dsv4_hc_post;
    bool auto_fhc;
    bool fused_top_k_mask;   // use fused top-k sparse attention mask
    bool auto_ftkm;
    bool fused_conv_2d_dw;   // use the direct depthwise conv instead of im2col + mul_mat
    bool auto_fcdw;
    bool fused_out_prod;     // weighted sums as an outer product instead of a transposed copy and mul_mat
    bool auto_fop;
    bool fused_kv_rows;      // flash attention over K/V row lists (ggml_flash_attn_ext_rows): per-sequence cells of a unified cache, k-pool selections
    bool auto_fkvr;
    bool no_perf;
    bool op_offload;
    bool kv_unified;
    bool kv_quantized;       // quantized K or V cache: the cache may rotate Q/K/V and the attention output
    ggml_type act_type_req;  // activation type requested by the user
    ggml_type act_type;      // activation type of the graph: act_type_req if the checks pass, else F32, see resolve_act_type()
    bool pipeline_parallel;
    bool training;           // set by llama_opt_init()
    bool moe_random_routing; // benchmark only: random expert ids in the MoE GEMMs

    size_t moe_cache_size;
    float  moe_cache_cpu_share;
    size_t moe_cache_host_size;

    // CPU affinity of the threadpool that computes the CPU share of the MoE cache misses, see llama_context_params::moe_cpu_mask
    bool   moe_cpu_mask[GGML_MAX_N_THREADS] = {};
    bool   moe_cpu_strict                   = false;

    std::string kv_offload_dir; // K/V of the sparse attention layers in a mapped file in this dir, empty = off

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer
    bool embeddings_layer_inp_dev;  // write enabled layer inputs to a device buffer instead of host
    bool embeddings_layer_inp_attn; // extract the input of the layer's attention instead of the layer input
    bool embeddings_nextn_dev;      // write the unmasked h_nextn rows to a device buffer instead of host, see llama_set_embeddings_nextn_dev()

    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    llama_context * ctx_other;
    std::vector<int32_t> dfly_layers;   // sorted layers whose selected KV cells an attached DFly2 draft reads
    llama_dfly_inputs * dfly = nullptr; // owned by the DFly2 draft context

    // context whose h_nextn device buffer holds the state rows of a batch, see llama_set_ctx_state_src()
    llama_context * ctx_state_src;
};
