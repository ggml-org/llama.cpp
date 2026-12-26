#pragma once

#include <cstdint>
#include <cstdlib>
#include "ggml.h"
#include "ggml-backend.h"
#include "lfm3-kkk-config.h"

namespace lfm3_kkk {

constexpr int64_t KKK_GPU_QUAD_DIM   = (KKK_POLY_DIM * (KKK_POLY_DIM + 1)) / 2; // 4656 (upper-triangular basis)
constexpr int64_t KKK_EVICT_RING_LEN = 4096;

inline bool is_pure_bf16_mode() {
    const char * v = std::getenv("KKK_PURE_BF16");
    return (v != nullptr && v[0] == '1');
}

struct GpuPolyState {
    ggml_tensor * M0     = nullptr; // F32 or BF16 [1,         head_dim, n_kv]
    ggml_tensor * M1     = nullptr; // F32 or BF16 [head_dim,  head_dim, n_kv]
    ggml_tensor * M2     = nullptr; // F32 or BF16 [quad_dim,  head_dim, n_kv]
    ggml_tensor * M2_f16 = nullptr; // F16 [quad_dim, head_dim, n_kv] (for T=1 in FP32 mode)
    ggml_tensor * Z0     = nullptr; // F32 or BF16 [1,         1,        n_kv]
    ggml_tensor * Z1     = nullptr; // F32 or BF16 [1,         head_dim, n_kv]
    ggml_tensor * Z2     = nullptr; // F32 or BF16 [1,         quad_dim, n_kv]
    ggml_tensor * Z2_f16 = nullptr; // F16 [1, quad_dim, n_kv]
};

struct GpuBeaconState {
    ggml_tensor * Z1_64       = nullptr; // F32 or BF16 [1, 64, n_kv]
    ggml_tensor * beacon_k    = nullptr; // F16 [128, 4096, n_kv]
    ggml_tensor * beacon_v    = nullptr; // F16 [128, 4096, n_kv]
    ggml_tensor * beacon_krep = nullptr; // F32 [256, 64]
    ggml_tensor * beacon_prom = nullptr; // F32 [64]
    ggml_tensor * red_vec     = nullptr; // F32 [64]
    ggml_tensor * slot_pos    = nullptr; // F32 [64]
    ggml_tensor * attn_mask   = nullptr; // F32 [4096, 1, 1, 1]
};

struct GpuLayerContext {
    int             il          = -1;
    int64_t         n_embd_head = 128;
    int64_t         n_head_il   = 16;
    int64_t         n_head_kv   = 4;
    int64_t         poly_dim    = KKK_POLY_DIM;
    bool            pure_bf16   = false;
    bool            use_ocean   = true;
    bool            use_harbor  = true;
    bool            use_beacons = true;

    ggml_tensor *   w_compress  = nullptr;
    ggml_tensor *   ocean_gate  = nullptr;
    ggml_tensor *   harbor_gate = nullptr;

    ggml_context *        ctx   = nullptr;
    ggml_backend_buffer_t buf   = nullptr;

    GpuPolyState   harbor;
    GpuPolyState   ocean;
    GpuBeaconState beacons;

    // Static eviction ring buffer from Fairway window (4096 positions)
    ggml_tensor *  evict_k       = nullptr; // F16 [128, 4, 4096]
    ggml_tensor *  evict_k_roped = nullptr; // F16 [128, 4096, 4] (RoPE precomputed during prefill)
    ggml_tensor *  evict_v      = nullptr; // F16 [128, 4, 4096]
    ggml_tensor *  evict_msys   = nullptr; // F32 [4096]
    ggml_tensor *  evict_mws    = nullptr; // F32 [4096]
    int64_t        evict_head   = 0;
    int64_t        evict_count  = 0;
    int64_t        fw_total_pos = 0;

    ggml_tensor *  tri_i        = nullptr; // I32 [4656]
    ggml_tensor *  tri_j        = nullptr; // I32 [4656]
    ggml_tensor *  tri_scale    = nullptr; // F32 [4656] (1.0 on diagonal, sqrt(2) off-diagonal)
    ggml_tensor *  iota64       = nullptr; // I32 [64]
    ggml_tensor *  anchor_pos      = nullptr; // I32 [256]
    ggml_tensor *  read_anchor_pos = nullptr; // I32 [1] (= KKK_DEFAULT_N_CTX)
    ggml_tensor *  fw_pos_ring     = nullptr; // I32 [KKK_EVICT_RING_LEN] (0..4095)
    ggml_tensor *  group_bias   = nullptr; // F32 [64]
    ggml_tensor *  head_iota16  = nullptr; // F32 [16]
    ggml_tensor *  kv_head_idx  = nullptr; // F32 [16]
    ggml_tensor *  off_bcn_2d   = nullptr; // F32 [1, 16]
    ggml_tensor *  off_kv_2d    = nullptr; // F32 [1, 16]
    ggml_tensor *  gate_oc_3d   = nullptr; // F32 [1, 16, 1]
    ggml_tensor *  gate_hb_3d   = nullptr; // F32 [1, 16, 1]

    static constexpr int64_t MAX_BATCH_TOKENS = 4096;
    ggml_tensor *  inp_m_sys    = nullptr; // F32 [4096]
    ggml_tensor *  inp_m_ws     = nullptr; // F32 [4096]

    double         harbor_seen  = 0.0;
    double         ocean_seen   = 0.0;
    double         stream_seen  = 0.0;
    bool           is_seeded    = false;
    bool           m2_dirty        = false;
    bool           harbor_m2_dirty = false;
    llama_pos      last_pos          = -1;
    llama_pos      applied_pos_start = -1;
    llama_pos      applied_pos_end   = -1;
    int64_t        applied_n_tokens  = -1;

    void init_on_device(
            int           layer_idx,
            ggml_tensor * comp_w,
            ggml_tensor * og_w,
            ggml_tensor * hg_w,
            int64_t       d_head,
            int64_t       h_q,
            int64_t       h_kv);

    void reset_session();
    void destroy();
};

GpuLayerContext * get_gpu_layer(int il);
void              register_gpu_layer(int il, ggml_tensor * comp_w, ggml_tensor * og_w, ggml_tensor * hg_w, int64_t d_head, int64_t h_q, int64_t h_kv);
void              free_all_gpu_layers();

} // namespace lfm3_kkk
