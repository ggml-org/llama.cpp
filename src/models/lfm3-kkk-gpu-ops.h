#pragma once

#include <cstdint>
#include "ggml.h"
#include "lfm3-kkk-gpu-state.h"

namespace lfm3_kkk {

ggml_tensor * build_extract_nope64(
        ggml_context * ctx0,
        ggml_tensor  * x_3d,
        int64_t        n_h,
        int64_t        n_tokens);

// Unified pass over stream evicted from Fairway:
// 1) writes evicted tokens into VRAM ring (4096 slots)
// 2) when buffered stream >= flush_min (or on force_flush at generation start)
//    updates Ocean, Beacons, and Harbor in a single contiguous stream
// 3) reads responses (out_harbor, out_ocean)
void build_eviction_single_pass(
        ggml_context *    ctx0,
        ggml_cgraph  *    gf,
        GpuLayerContext & lr,
        ggml_tensor  *    q_nope_raw,   // [128, 16, T]
        ggml_tensor  *    k_nope_raw,   // [128, 4,  T]
        ggml_tensor  *    v_cur,        // [128, 4,  T]
        ggml_tensor  *    m_sys_1d,     // [T] or nullptr
        ggml_tensor  *    m_ws_1d,      // [T] or nullptr
        int64_t           n_tokens,
        int64_t           n_ctx_win,    // 4096 (Fairway window)
        int64_t           flush_min,    // min contiguous stream length for flush (e.g. 512)
        bool              allow_state_update,
        int               n_rot,
        int               rope_type,
        int               n_ctx_orig,
        float             freq_base,
        float             freq_scale,
        ggml_tensor  *    rope_freqs,
        ggml_tensor  *&   out_harbor,
        ggml_tensor  *&   out_ocean,
        bool         &    has_beacons);

// Sparse readout of static Beacons at T = 1 via Top-K(T_eff) table
void build_beacon_topk_read(
        ggml_context *          ctx0,
        const GpuLayerContext & lr,
        ggml_tensor  *          q_nope_raw,
        ggml_tensor  *          q_roped_cur,
        int                     n_rot,
        int                     rope_type,
        int                     n_ctx_orig,
        float                   freq_base,
        float                   freq_scale,
        ggml_tensor  *          rope_freqs,
        float                   kq_scale,
        int64_t                 k_top,
        ggml_tensor  *&         out_bcn_3d,
        ggml_tensor  *&         out_alpha_3d,
        ggml_tensor  *&         out_max_logit);

} // namespace lfm3_kkk
