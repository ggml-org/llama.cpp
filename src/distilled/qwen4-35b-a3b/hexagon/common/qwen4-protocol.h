#ifndef QWEN4_PROTOCOL_H
#define QWEN4_PROTOCOL_H

#include "qwen4-35b-config.h"
#include "qwen4-trace.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_WEIGHT_DIR_MAGIC     0x51343335u
#define Q4_PROTOCOL_VERSION     1u
#define Q4_MAX_WEIGHT_SLABS     8u
#define Q4_MAX_EXP_SLABS        16u
#define Q4_MAX_NPU              4u
#define Q4_COMM_FENCE_SLOT_BYTES 128u
#define Q4_COMM_DATA_OFF        (Q4_MAX_NPU * Q4_COMM_FENCE_SLOT_BYTES)
#define Q4_MAX_OUTPUTS_PER_STEP 64u
#define Q4_MAX_MTP_DRAFT        16u

enum q4_cmd_opcode {
    Q4_CMD_STEP      = 1,
    Q4_CMD_MEM_OP    = 2,
    Q4_CMD_MTP_DRAFT = 3,
};

enum q4_step_flags {
    Q4_FLAG_FP16_HMX  = 1u << 0,
    Q4_FLAG_ASYNC_PLE = 1u << 1,
};

enum q4_mem_opcode {
    Q4_MEM_CLEAR  = 1,
    Q4_MEM_SEQ_RM = 2,
    Q4_MEM_SEQ_CP = 3,
};

enum q4_exp_mode {
    Q4_EXP_MODE_CACHE    = 0, // decode / verify (T <= 32): expert-granular LRU + doorbell
    Q4_EXP_MODE_RING     = 1, // prefill (T > 32): 2-layer double-buffer ring
    Q4_EXP_MODE_RESIDENT = 2, // all experts resident in exp_slab arenas (no doorbell / ring)
};

enum q4_status_code {
    Q4_STATUS_OK          = 0,
    Q4_STATUS_BAD_PARAM   = 1,
    Q4_STATUS_MMAP_ERR    = 2,
    Q4_STATUS_COMPUTE_ERR = 3,
};

typedef struct {
    uint64_t off;
    uint32_t size;
    uint32_t type;
    uint32_t flags;
    uint32_t ne0;
    uint32_t ne1;
    uint32_t slab_idx;
} q4_wt_desc;

// Per-layer expert blob descriptor (within expert_cache_arena slot or prefill ring)
typedef struct {
    uint32_t expert_stride; // 4KB-aligned bytes per expert [gate | up | down]
    uint32_t gate_off;
    uint32_t up_off;
    uint32_t down_off;
    uint32_t gate_type;
    uint32_t up_type;
    uint32_t down_type;
    uint32_t pad0;
} q4_exp_layout;

typedef struct {
    uint32_t      is_gdn;
    uint32_t      has_ple;
    q4_exp_layout exp;

    // Hyper-Connections (attn + ffn)
    q4_wt_desc hc_attn_norm;
    q4_wt_desc hc_attn_down_inj;
    q4_wt_desc hc_attn_up;
    q4_wt_desc hc_ffn_norm;
    q4_wt_desc hc_ffn_down_inj;
    q4_wt_desc hc_ffn_up;

    // MoE router + shared expert (pinned in hot trunk)
    q4_wt_desc ffn_gate_inp;
    q4_wt_desc ffn_gate_inp_shexp;
    q4_wt_desc ffn_gate_shexp;
    q4_wt_desc ffn_up_shexp;
    q4_wt_desc ffn_down_shexp;

    // GDN weights (is_gdn == 1)
    q4_wt_desc attn_qkv_gate;
    q4_wt_desc ssm_conv1d;
    q4_wt_desc ssm_dt_bias;
    q4_wt_desc ssm_a;
    q4_wt_desc ssm_beta_alpha;
    q4_wt_desc ssm_norm;
    q4_wt_desc ssm_out;

    // PLE dense weights (has_ple == 1, blk.1 only)
    q4_wt_desc ple_key;
    q4_wt_desc ple_value;
    q4_wt_desc ple_conv1d;
    q4_wt_desc ple_norm_key;
    q4_wt_desc ple_norm_query;
    q4_wt_desc ple_norm_conv;

    // Full-Attention + Sparse Indexer weights (is_gdn == 0)
    q4_wt_desc attn_wq;
    q4_wt_desc attn_wk;
    q4_wt_desc attn_wv;
    q4_wt_desc attn_q_norm;
    q4_wt_desc attn_k_norm;
    q4_wt_desc attn_wo;
    q4_wt_desc idx_q_proj;
    q4_wt_desc idx_k_proj;
    q4_wt_desc idx_q_norm;
    q4_wt_desc idx_k_norm;
} q4_layer_weights;

typedef struct {
    uint32_t      present;
    uint32_t      pad0;
    q4_exp_layout exp;
    q4_wt_desc    exps_pinned; // all 256 Q4_0 experts pinned in hot trunk

    q4_wt_desc enorm;
    q4_wt_desc hnorm;
    q4_wt_desc eh_proj;
    q4_wt_desc hc_head_norm;
    q4_wt_desc hc_head_down;
    q4_wt_desc hc_head_up;

    q4_layer_weights blk;
} q4_mtp_weights;

typedef struct __attribute__((aligned(128))) {
    uint32_t         magic;
    uint32_t         version;
    uint32_t         n_layer; // 8 for sliced test, 40 for full model
    uint32_t         has_ple;
    uint32_t         has_mtp;
    float            expert_weights_scale;
    q4_wt_desc       output_norm; // output_hc_norm
    q4_wt_desc       output_hc_down;
    q4_wt_desc       output_hc_up;
    q4_wt_desc       lm_head;
    q4_layer_weights layers[Q4_MAX_LAYER];
    q4_mtp_weights   mtp;
} q4_weight_dir;

// Shared-memory atomic doorbell in io_arena (separate 128B cache lines per direction)
typedef struct __attribute__((aligned(128))) {
    // Cache line 0..1: NPU -> Host expert cache request (decode/verify)
    volatile uint32_t req_seq;
    uint16_t          req_layer;
    uint16_t          req_n_unique;
    uint16_t          req_exp_ids[Q4_MAX_UNIQUE_EXPS];
    uint8_t           pad_cl0[256u - (8u + 2u * Q4_MAX_UNIQUE_EXPS)];

    // Cache line 2: NPU -> Host prefill ring consumed acks
    volatile uint32_t ring_done_seq[2];
    volatile uint32_t step_done_seq;
    volatile uint32_t ring_layer_done;
    uint8_t           pad_cl1[128u - 16u];

    // Cache line 3..5: Host -> NPU expert cache response
    volatile uint32_t hit_seq;
    volatile uint32_t miss_ready_seq;
    uint32_t          hit_mask_lo;
    uint32_t          hit_mask_hi;
    volatile uint32_t miss_ready_lo;
    volatile uint32_t miss_ready_hi;
    volatile uint32_t io_error;
    uint32_t          slot_idx[Q4_MAX_UNIQUE_EXPS]; // byte offset = slot_idx * slot_stride
    uint8_t           pad_cl2[384u - (28u + 4u * Q4_MAX_UNIQUE_EXPS)];

    // Cache line 5: Host -> NPU prefill ring ready signals
    volatile uint32_t ring_ready_seq[2];
    uint32_t          ring_layer[2];
    uint32_t          ring_unit_base[2]; // 0xFFFFFFFF = ring_arena, else base unit in exp_slab_addrs
    uint32_t          ring_unit_step[2]; // unit step per expert (1 or big_slot_units)
    uint64_t          ring_cached_mask;  // bitmask of layers already cached in exp_slab_addrs (skip ring sync)
    uint8_t           pad_cl5[128u - 40u];

    // Cache lines 6..7: Host -> NPU pre-cached full-layer base units & steps (set before step)
    uint32_t          ring_cached_unit_base[Q4_MAX_LAYER];
    uint8_t           ring_cached_unit_step[Q4_MAX_LAYER];
    uint8_t           pad_cl6[256u - 5u * Q4_MAX_LAYER];

    // Cache line 8: Host -> NPU async PLE gather completion (0 = busy, 1 = ready, 2 = error)
    volatile uint32_t ple_ready_seq;
    uint8_t           pad_cl8[128u - 4u];
} q4_exp_doorbell;

#define Q4_DB_LAYER_TOK_EMBD   0xFFFEu

typedef struct {
    int32_t  valid;
    int32_t  expected_pos0;
    int32_t  expected_last_token;
    uint32_t n_drafted;
    uint32_t n_catchup;
    uint32_t pad0;
    int32_t  tokens[Q4_MAX_MTP_DRAFT];
    float    probs[Q4_MAX_MTP_DRAFT];
    int32_t  topk_tokens[Q4_MAX_MTP_DRAFT * 16u];
    float    topk_probs[Q4_MAX_MTP_DRAFT * 16u];
} q4_mtp_draft_out;

typedef struct {
    uint32_t n_seq_max;
    uint32_t seq_kv_cap;
    uint32_t n_gdn_layers;
    uint32_t n_attn_layers;

    uint64_t conv_base_off;
    uint64_t conv_worker_bytes;
    uint64_t conv_seq_bytes;
    uint64_t conv_layer_bytes;

    uint64_t ssm_base_off;
    uint64_t ssm_seq_bytes;
    uint64_t ssm_layer_bytes;

    uint64_t snap_base_off; // GDN rollback snapshots (Q4_GDN_SNAP_SLOTS planes)
    uint64_t snap_slot_bytes;
    uint64_t snap_seq_bytes;

    uint64_t ple_conv_base_off; // blk.1 PLE conv state
    uint64_t ple_conv_seq_bytes;

    // Planar Q8_0 KV cache for full-attention layers + MTP layer
    uint64_t k_base_off;
    uint64_t v_base_off;
    uint64_t kd_base_off;
    uint64_t vd_base_off;
    uint64_t kv_slot_bytes;
    uint64_t kv_head_bytes;
    uint64_t kv_seq_bytes;
    uint64_t kv_layer_bytes;
    uint64_t kvd_slot_bytes;
    uint64_t kvd_head_bytes;
    uint64_t kvd_seq_bytes;
    uint64_t kvd_layer_bytes;

    // Sparse indexer K cache (FP16 raw + 4-pooled)
    uint64_t idx_raw_base_off;
    uint64_t idx_pool_base_off;
    uint64_t idx_raw_seq_bytes;
    uint64_t idx_pool_seq_bytes;

    // On-device h_nextn buffer [n_seq_max][Q4_GDN_SNAP_SLOTS][Q4_HC_DIM] FP16
    uint64_t h_nextn_base_off;
    uint64_t h_nextn_seq_bytes;
} q4_state_layout;

typedef struct {
    uint32_t doorbell_off;     // q4_exp_doorbell in io_arena
    uint32_t tokens_off;       // int32_t[n_tokens] in io_arena
    uint32_t pos_off;          // int32_t[n_tokens] in io_arena
    uint32_t out_rows_off;     // int32_t[n_outputs] in io_arena
    uint32_t kv_pos_off;       // int32_t[seq_kv_cap] in io_arena
    uint32_t tok_embd_in_off;  // fp16[n_tokens][Q4_N_EMBD] pre-gathered by host via O_DIRECT
    uint32_t ple_in_off;       // fp16[n_tokens][Q4_PLE_EMB_DIM] pre-gathered by host via O_DIRECT
    uint32_t logits_off;       // float[max_outputs][Q4_N_VOCAB] in io_arena
    uint32_t mtp_out_off;      // int32_t[Q4_MAX_MTP_DRAFT] + float probs in io_arena
    uint32_t stage_prof_off;   // q4_stage_prof[Q4_MAX_STAGES_PER_STEP] in io_arena
    uint32_t trace_evt_off;    // htp_trace_desc[Q4_TRACE_MAX_THREADS][max_trace_events] in io_arena
    uint32_t max_trace_events; // 0 if trace disabled
    uint32_t prefill_hist_off; // uint32_t[Q4_MAX_LAYER][Q4_N_EXPERT] routing histogram in io_arena

    // Scratch buffers in scratch_arena
    uint32_t buf_res_hc_off;   // fp16[max_ubatch][Q4_HC_DIM]
    uint32_t buf_x_in_off;     // fp16[max_ubatch][Q4_N_EMBD]
    uint32_t buf_a_off;        // fp16[max_ubatch][Q4_GDN_QKVZ_DIM]
    uint32_t buf_b_off;        // fp16[max_ubatch][Q4_GDN_D_INNER]
    uint32_t buf_c_off;        // fp16[max_ubatch][Q4_HC_DIM]
    uint32_t buf_moe_off;      // fp16[max_ubatch][Q4_N_EXPERT_USED * Q4_N_FF_EXP]
    uint32_t buf_s0_off;       // float[max_ubatch][Q4_GDN_BA_DIM]
    uint32_t kq_mask_off;      // fp16[max_q_padded][seq_kv_cap]
} q4_io_layout;

// Session-invariant configuration passed once to qwen4_htp_start()
typedef struct {
    uint32_t flags;
    uint32_t n_weight_slabs;
    uint32_t weights_is_ext;
    uint32_t pad0;
    int32_t  weights_fd[Q4_MAX_WEIGHT_SLABS];
    uint64_t weights_size[Q4_MAX_WEIGHT_SLABS];

    uint32_t exp_n_slabs;
    uint32_t exp_units_per_slab;
    uint32_t exp_slot_stride; // 4KB-aligned base unit stride in exp_slab arenas
    uint32_t exp_resident;    // 1 = all experts preloaded in exp_slab arenas
    int32_t  exp_slab_fd[Q4_MAX_EXP_SLABS];
    uint32_t exp_slab_is_ext[Q4_MAX_EXP_SLABS];
    uint64_t exp_slab_size[Q4_MAX_EXP_SLABS];

    int32_t  exp_ring_slab[2]; // slab index in exp_slab_addrs for prefill ring[0], ring[1] (-1 = disabled)
    uint64_t exp_ring_off[2];  // byte offsets of prefill ring[0], ring[1] within their slab
    uint32_t exp_layer_unit_base[Q4_MAX_EXP_LAYER];
    uint32_t exp_layer_unit_step[Q4_MAX_EXP_LAYER];

    int32_t  state_fd;
    uint32_t state_is_ext;
    uint64_t state_size;

    int32_t  scratch_fd;
    uint32_t scratch_is_ext;
    uint64_t scratch_size;

    int32_t  io_fd;
    uint32_t io_is_ext;
    uint64_t io_size;

    uint32_t n_npu;
    uint32_t rank;
    int32_t  comm_fd;
    uint32_t comm_is_ext;
    uint64_t comm_size;
    uint64_t comm_slot_bytes;

    q4_state_layout state_layout;
    q4_io_layout    io;
} q4_session_cfg;

// Per-step dynamic request sent over dspqueue
typedef struct {
    uint64_t seq_no;
    uint32_t opcode;
    uint32_t exp_mode;        // q4_exp_mode

    uint32_t n_tokens;
    uint32_t seq_id;
    uint32_t kv_slot_base;
    uint32_t n_kv_padded;
    uint32_t n_q_padded;
    uint32_t prev_max_slot;
    uint32_t n_outputs;
    uint32_t snap_enable;
    uint32_t snap_ring_idx;
    uint32_t step_flags;      // Q4_FLAG_ASYNC_PLE, etc.

    // MEM_OP fields
    uint32_t mem_op;
    int32_t  seq_src;
    int32_t  seq_dst;
    int32_t  p0;
    int32_t  p1;

    // MTP_DRAFT / MTP_ACC fields
    int32_t  mtp_last_token;
    int32_t  mtp_pos0;
    uint32_t mtp_n_draft_max;
    uint32_t mtp_top_k;
    uint32_t mtp_sample_mode;
    uint32_t mtp_n_accepted;
    float    mtp_p_min;
    uint64_t mtp_rng_seed;
} q4_step_req;

typedef struct {
    uint64_t seq_no;
    uint32_t status;
    uint32_t n_drafted;
    uint32_t n_stages;
    uint32_t pad0;
    uint64_t usecs;
    uint64_t cycles_start;
    uint64_t cycles_stop;
    uint32_t n_traces[Q4_TRACE_MAX_THREADS];
} q4_step_rsp;

#ifdef __cplusplus
}
#endif

#endif
