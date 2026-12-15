#ifndef QWEN35_PROTOCOL_H
#define QWEN35_PROTOCOL_H

#include "qwen35-4b-config.h"
#include "qwen35-trace.h"

#ifdef __cplusplus
#include "ggml.h"
#endif

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q35_WEIGHT_DIR_MAGIC     0x51333557u
#define Q35_PROTOCOL_VERSION     10u
#define Q35_MAX_WEIGHT_SLABS     16u
#define Q35_MAX_BATCH_TOKENS     32768u
#define Q35_MAX_OUTPUTS_PER_STEP 64u

enum q35_cmd_opcode {
    Q35_CMD_STEP   = 1,
    Q35_CMD_MEM_OP = 2,
};

enum q35_step_flags {
    Q35_FLAG_FP16_HMX = 1u << 0,
};

enum q35_mem_opcode {
    Q35_MEM_CLEAR   = 1,
    Q35_MEM_SEQ_RM  = 2,
    Q35_MEM_SEQ_CP  = 3,
};

enum q35_status_code {
    Q35_STATUS_OK          = 0,
    Q35_STATUS_BAD_PARAM   = 1,
    Q35_STATUS_MMAP_ERR    = 2,
    Q35_STATUS_COMPUTE_ERR = 3,
};

typedef struct {
    uint64_t off;
    uint32_t size;
    uint32_t type;
    uint32_t flags;
    uint32_t ne0;
    uint32_t ne1;
    uint32_t slab_idx;
} q35_wt_desc;

typedef struct {
    uint32_t    is_gdn;
    uint32_t    pad0;
    q35_wt_desc attn_norm;
    q35_wt_desc post_attn_norm;
    q35_wt_desc ffn_gate;
    q35_wt_desc ffn_up;
    q35_wt_desc ffn_down;

    // GDN layer weights (is_gdn == 1)
    q35_wt_desc gdn_wqkv;
    q35_wt_desc gdn_wz;
    q35_wt_desc gdn_wbeta;
    q35_wt_desc gdn_walpha;
    q35_wt_desc ssm_conv1d;
    q35_wt_desc ssm_dt_bias;
    q35_wt_desc ssm_a;
    q35_wt_desc ssm_norm;
    q35_wt_desc ssm_out;

    // Full-attention layer weights (is_gdn == 0)
    q35_wt_desc attn_wq;
    q35_wt_desc attn_wg;
    q35_wt_desc attn_wk;
    q35_wt_desc attn_wv;
    q35_wt_desc attn_q_norm;
    q35_wt_desc attn_k_norm;
    q35_wt_desc attn_wo;
} q35_layer_weights;

typedef struct __attribute__((aligned(128))) {
    uint32_t          magic;
    uint32_t          version;
    uint32_t          has_lm_head;
    uint32_t          pad0;
    q35_wt_desc       tok_embd;
    q35_wt_desc       output_norm;
    q35_wt_desc       lm_head;
    q35_layer_weights layers[Q35_N_LAYER];
} q35_weight_dir;

// By-layer state layout in extended DSP VA state_arena:
//   conv_state[24][n_seq_max][8][3][1024]       F16
//   ssm_state[24][n_seq_max][32 * 128 * 128]    F16
//   F16 KV:
//     k_cache[8][n_seq_max][4][seq_kv_cap][256] F16
//     v_cache[8][n_seq_max][4][seq_kv_cap][256] F16
//   Q8_0 planar split-scale KV:
//     k_cache[8][n_seq_max][4][seq_kv_cap][256] INT8
//     v_cache[8][n_seq_max][4][seq_kv_cap][256] INT8
//     k_d[8][n_seq_max][4][seq_kv_cap][8]       F16
//     v_d[8][n_seq_max][4][seq_kv_cap][8]       F16
typedef struct {
    uint32_t n_seq_max;
    uint32_t seq_kv_cap;
    uint32_t kv_type;
    uint32_t pad0;

    uint64_t conv_base_off;
    uint64_t conv_worker_bytes;
    uint64_t conv_seq_bytes;
    uint64_t conv_layer_bytes;

    uint64_t ssm_base_off;
    uint64_t ssm_seq_bytes;
    uint64_t ssm_layer_bytes;

    uint64_t k_base_off;
    uint64_t v_base_off;
    uint64_t kv_slot_bytes;
    uint64_t kv_head_bytes;
    uint64_t kv_seq_bytes;
    uint64_t kv_layer_bytes;

    uint64_t kd_base_off;
    uint64_t vd_base_off;
    uint64_t kvd_slot_bytes;
    uint64_t kvd_head_bytes;
    uint64_t kvd_seq_bytes;
    uint64_t kvd_layer_bytes;
} q35_state_layout;

// Layout inside 32-bit DSP VA io_arena and extended DSP VA scratch_arena (mapped once at _start)
typedef struct {
    uint32_t tokens_off;         // int32_t[n_tokens] in io_arena
    uint32_t pos_off;            // int32_t[n_tokens] in io_arena
    uint32_t pos_out_off;        // int32_t[n_outputs] in io_arena
    uint32_t out_rows_off;       // int32_t[n_outputs] slice-local row indices in io_arena
    uint32_t out_slice_off;      // int32_t[n_outputs] ubatch slice indices in io_arena
    uint32_t kv_pos_off;         // int32_t[max_slot] active seq KV positions in io_arena

    uint32_t seq_max_slot_off;   // uint32_t[n_seq_max] (for range mem_seq_cp)
    uint32_t seq_kv_pos_off;     // int32_t[n_seq_max][seq_kv_cap] (for range mem_seq_cp)

    uint32_t stage_prof_off;     // q35_stage_prof[Q35_MAX_STAGES_PER_STEP]
    uint32_t trace_evt_off;      // htp_trace_desc[Q35_TRACE_MAX_THREADS][max_trace_events]
    uint32_t logits_off;         // float[max_logits_rows][248320]
    uint32_t max_trace_events;

    uint32_t buf_h0_off;         // fp16[max_ubatch][2560] in scratch_arena (10 MiB)
    uint32_t buf_h1_off;         // fp16[max_ubatch][2560] in scratch_arena (10 MiB)
    uint32_t buf_a_off;          // fp16[max_ubatch][8192 + 4096] in scratch_arena (48 MiB)
    uint32_t buf_b_off;          // fp16[max_ubatch][4096] in scratch_arena (16 MiB)
    uint32_t buf_c_off;          // fp16[max_ubatch][4096] in scratch_arena (16 MiB)
    uint32_t buf_s0_off;         // float[max_ubatch][64]  in scratch_arena (0.5 MiB)
    uint32_t buf_s1_off;         // float[max_ubatch][64]  in scratch_arena (0.5 MiB)
    uint32_t kq_mask_off;        // fp16[max_q_padded][seq_kv_cap] in scratch_arena
} q35_io_layout;

// Session-invariant config sent once in qwen35_htp_start()
typedef struct {
    uint32_t flags;
    uint32_t n_weight_slabs;
    uint32_t weights_is_ext;
    uint32_t pad0;
    int32_t  weights_fd[Q35_MAX_WEIGHT_SLABS];
    uint64_t weights_size[Q35_MAX_WEIGHT_SLABS];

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

    q35_state_layout state_layout;
    q35_io_layout    io;
} q35_session_cfg;

// Per-step dynamic request sent over dspqueue
typedef struct {
    uint64_t seq_no;
    uint32_t opcode;
    uint32_t n_tokens;
    uint32_t seq_id;
    uint32_t kv_slot_base;
    uint32_t n_kv_padded;
    uint32_t n_q_padded;
    uint32_t prev_max_slot;
    uint32_t n_outputs;

    uint32_t mem_op;
    int32_t  seq_src;
    int32_t  seq_dst;
    int32_t  p0;
    int32_t  p1;
} q35_step_req;

typedef struct {
    uint64_t seq_no;
    uint32_t status;
    uint32_t n_stages;
    uint64_t usecs;
    uint64_t cycles_start;
    uint64_t cycles_stop;
    uint32_t n_traces[Q35_TRACE_MAX_THREADS];
} q35_step_rsp;

#ifdef __cplusplus
}
#endif

#endif
