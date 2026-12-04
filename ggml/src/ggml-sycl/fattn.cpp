//
// MIT license
// Copyright (C) 2025 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//


#include <sycl/sycl.hpp>
#include <atomic>
#include <climits>
#include "dpct/helper.hpp"
#include "common.hpp"
#include "fattn-common.hpp"
#include "fattn-tile.hpp"
#include "fattn-vec.hpp"
#include "fattn.hpp"
#include "fattn-onednn.hpp"
#include "fattn-sparse.hpp"
#include "fattn-dpas.hpp"

// GGML_SYCL_FA_Q10_DISPATCH=1 (debug, 18 Nov 2026; read once at backend init, defined in ggml-sycl.cpp): choose the kernel
// exactly as the old build-q10 branch (fnx-b70-q) did for every FLASH_ATTN_EXT node. Differences removed:
//  - the DPAS kernel is never picked (q10 has no DPAS kernel; GGML_SYCL_FA_DPAS=0 does the same),
//  - the sticky per-device "oneDNN failed" flag is ignored (q10 retried oneDNN on every call),
//  - oneDNN is only taken with a mask and without the optimized-GEMM probe (q10 had neither check, see fattn-onednn.cpp).
// The rest of the dispatch (MKL, head size / type gates, VEC / TILE) is identical in the two trees.
extern int g_ggml_sycl_fa_q10_dispatch;

#define FATTN_VEC_CASE(D, type_K, type_V)                                                                        \
    {                                                                                                            \
        const bool type_K_okay = K->type == (type_K) || (K->type == GGML_TYPE_F32 && (type_K) == GGML_TYPE_F16); \
        const bool type_V_okay = V->type == (type_V) || (V->type == GGML_TYPE_F32 && (type_V) == GGML_TYPE_F16); \
        if (Q->ne[0] == (D) && type_K_okay && type_V_okay) {                                                     \
            ggml_sycl_flash_attn_ext_vec_case<D, type_K, type_V>(ctx, dst);                                      \
            return;                                                                                              \
        }                                                                                                        \
    }                                                                    \

#define FATTN_VEC_CASES_ALL_D(type_K, type_V) \
    FATTN_VEC_CASE( 64, type_K, type_V)       \
    FATTN_VEC_CASE(128, type_K, type_V)       \
    FATTN_VEC_CASE(256, type_K, type_V)       \
    FATTN_VEC_CASE(512, type_K, type_V)       \

static void ggml_sycl_flash_attn_ext_vec(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_tensor * Q = dst->src[0];
    ggml_tensor * K = dst->src[1];
    ggml_tensor * V = dst->src[2];

#ifdef GGML_SYCL_FA_ALL_QUANTS
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_F16)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q4_0)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q4_1)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q5_0)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q5_1)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0)
#else
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0)
#endif // GGML_SYCL_FA_ALL_QUANTS

    GGML_ABORT("Not match KV type in vec");
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE     =   0,
    BEST_FATTN_KERNEL_VEC      = 100,
    BEST_FATTN_KERNEL_DPAS     = 120, // q4_0 / q8_0 K/V decode on Xe2 XMX
    BEST_FATTN_KERNEL_ONEDNN   = 150, // oneDNN SDPA: native F16 (PR #25222)
    BEST_FATTN_KERNEL_TILE     = 200,
    BEST_FATTN_KERNEL_MKL      = 300,
};


static bool ggml_sycl_fattn_kv_type_supported(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            return true;
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
#ifndef GGML_SYCL_FA_ALL_QUANTS
            return false;
#endif // GGML_SYCL_FA_ALL_QUANTS
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

static best_fattn_kernel ggml_sycl_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
#ifndef SYCL_FLASH_ATTN
    GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// SYCL_FLASH_ATTN

    if(!g_ggml_sycl_enable_flash_attention) return BEST_FATTN_KERNEL_NONE;

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    float logit_softcap = 0.0f;
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

    // The GQA-optimized TILE variant handles a trailing partial chunk (out-of-bounds
    // checked iteration), so n_kv no longer needs to be a multiple of FATTN_KQ_STRIDE (upstream #30606).
    // GGML_SYCL_FA_TILE_GQA_PARTIAL=0 (default): the release rule, a multiple of FATTN_KQ_STRIDE is still required.
    bool gqa_opt_applies = gqa_ratio >= 2 && mask && max_bias == 0.0f &&
                           (g_ggml_sycl_fa_tile_gqa_partial || K->ne[1] % FATTN_KQ_STRIDE == 0);

    // XMX-accelerated path: oneDNN SDPA (native F16 and dequant+non-F16).
    // ONEDNN requires min 32 query tokens — short-circuit decode to avoid
    // calling _supported() on every decode FA call.
    if (Q->ne[1] >= 32 && (g_ggml_sycl_fa_q10_dispatch || !ggml_sycl_flash_attn_ext_onednn_failed(device))
        && ggml_sycl_flash_attn_ext_onednn_supported(dst)) {
        return BEST_FATTN_KERNEL_ONEDNN;
    }

    if (!ggml_sycl_fattn_kv_type_supported(K->type) || !ggml_sycl_fattn_kv_type_supported(V->type)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // MKL path: XMX-accelerated GEMM for prompt processing (all KV cache types).
    // The MKL kernel converts non-F16 K/V to F16 via to_fp16_sycl before GEMM,
    // so quantized, F16, BF16, and F32 caches all benefit from XMX acceleration.
    // Activates automatically when flash-attn is enabled (--flash-attn on or -fa)
    // and n_kv >= 1024. Falls through to TILE/VEC for ALiBi, logit softcap,
    // and mismatched batch dimensions (unsupported by the MKL kernel).
    // Set GGML_SYCL_ENABLE_MKL_FA=0 to force TILE/VEC path for A/B testing.
    // Example: GGML_SYCL_ENABLE_MKL_FA=0 llama-cli -m model.gguf -fa -ngl 99 ...
    // Note: MKL GEMM calls are incompatible with SYCL graph capture replay.
    const bool standard_shape = Q->ne[0] >= 64 && Q->ne[0] <= 512 &&
        Q->ne[0] % 64 == 0 && Q->ne[0] == V->ne[0];
    // GLM-4.7 Flash's MLA shape is already expressible by the MKL pipeline:
    // KQ GEMM uses DKQ=576 while VKQ and output use DV=512. Keep this narrow
    // until other mismatched K/V shapes have independent correctness data.
    const bool glm_mla_shape = Q->ne[0] == 576 && K->ne[0] == 576 &&
        V->ne[0] == 512 && gqa_ratio == 20 &&
        K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16;

    if (g_ggml_sycl_enable_mkl_fa == 1 && mask && !sinks && gqa_ratio >= 2 &&
        (standard_shape || glm_mla_shape) &&
        Q->ne[1] >= 32 && K->ne[1] >= 1024 &&
        max_bias == 0.0f && logit_softcap == 0.0f &&
        (Q->ne[3] == K->ne[3] || K->ne[3] == 1)) {
        // F16 K/V strides must be a multiple of ne[0]*2 (the natural row size
        // in bytes). This passes both dense (nb1 == ne0*2) and interleaved
        // (nb1 == H * ne0*2). Only pathological test strides like nb1=32 or
        // nb1=75 for ne0=40 fall through to TILE.
        bool kv_strides_ok = true;
        for (const ggml_tensor * t : {K, V}) {
            const bool glm_v_stride = glm_mla_shape && t == V &&
                V->view_src && V->nb[1] == K->nb[1];
            if (!glm_v_stride && t->type == GGML_TYPE_F16 &&
                    t->nb[1] % (t->ne[0] * 2) != 0) {
                kv_strides_ok = false;
                break;
            }
        }
        if (kv_strides_ok) {
            return BEST_FATTN_KERNEL_MKL;
        }
    }
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            // the tile kernel has DKQ 576 / DV 512 only as GQA variants with ncols2 16, 8 or 4
            // (launch_fattn_tile_switch_ncols2 aborts otherwise; upstream #33045 added such tests)
            if (!gqa_opt_applies || gqa_ratio % 4 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

#ifndef GGML_SYCL_FA_ALL_QUANTS
    if (K->type != V->type) {
        return BEST_FATTN_KERNEL_NONE;
    }
#endif // GGML_SYCL_FA_ALL_QUANTS

    if (mask && mask->ne[2] != 1) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // q4_0 / q8_0 K/V decode and small batches on Xe2: read the cache directly, no F16 copy of K and V
    if (!g_ggml_sycl_fa_q10_dispatch && ggml_sycl_flash_attn_ext_dpas_supported(device, dst)) {
        return BEST_FATTN_KERNEL_DPAS;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes.
    // BF16 is excluded: the VEC kernel has no BF16 template (it needs GGML_SYCL_FA_ALL_QUANTS for non-F16/Q4_0/Q8_0).
    const bool has_bf16 = (K->type == GGML_TYPE_BF16 || V->type == GGML_TYPE_BF16);
    const bool can_use_vector_kernel = Q->ne[0] <= 512 && Q->ne[0] % 64 == 0 && K->ne[1] % FATTN_KQ_STRIDE == 0
        && !has_bf16;

    // Fused-XMX path: oneDNN Graph SDPA (flash attention). Strictly
    // additive -- taken only when statically supported, otherwise falls through to VEC/TILE below.
    if ((g_ggml_sycl_fa_q10_dispatch || !ggml_sycl_flash_attn_ext_onednn_failed(device)) && ggml_sycl_flash_attn_ext_onednn_supported(dst)) {
        return BEST_FATTN_KERNEL_ONEDNN;
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                // BMG, D=256: single-query decode runs materially faster on the vector
                // kernel than on the GQA-optimized tile config (832 vs 1150 us at
                // kv=65536, GQA4, B70-measured; +4..+18% end-to-end tg at 8k..64k
                // context on spark2_5/qwen35 D=256 models). Other archs and head sizes
                // keep the tile dispatcher's original preference.
                const gpu_arch arch = ggml_sycl_info().devices[device].hw_info.arch;
                const bool vec_decode = (arch == gpu_arch::intel_gpu_bmg_g21 ||
                                         arch == gpu_arch::intel_gpu_bmg_g31) && Q->ne[0] == 256;
                // GGML_SYCL_FA_VEC_D256=1 only (upstream a07831a00): the release keeps the tile kernel here.
                if ((g_ggml_sycl_fa_vec_d256 && vec_decode) || !gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2) {
                // TILE is faster for quantized KV decode on Xe2 (BMG); keep VEC on untested archs
                const gpu_arch arch = ggml_sycl_info().devices[device].hw_info.arch;
                if (arch == gpu_arch::intel_gpu_bmg_g21 || arch == gpu_arch::intel_gpu_bmg_g31) {
                    return BEST_FATTN_KERNEL_TILE;
                }
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return BEST_FATTN_KERNEL_TILE;
}

bool ggml_sycl_flash_attn_ext_dec(ggml_backend_sycl_context & ctx, ggml_tensor * dst);  // fattn-dec.cpp

static void ggml_sycl_flash_attn_ext_impl(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_set_device(ctx.device);

    ggml_tensor * Q = dst->src[0];
    ggml_tensor * K = dst->src[1];
    ggml_tensor * V = dst->src[2];
    if (K && Q && K->ne[0] != Q->ne[0] && Q->ne[0] > 0 && K->ne[0] % Q->ne[0] == 0) {
        const int64_t d = Q->ne[0];
        const int64_t n_heads = (K->ne[0] * K->ne[2]) / d;
        K->ne[0] = d;
        K->ne[2] = n_heads;
    }
    if (V && Q && V->ne[0] != Q->ne[0] && Q->ne[0] > 0 && V->ne[0] % Q->ne[0] == 0) {
        const int64_t d = Q->ne[0];
        const int64_t n_heads = (V->ne[0] * V->ne[2]) / d;
        V->ne[0] = d;
        V->ne[2] = n_heads;
    }

    // sparse nodes are gathered down to n_kv_max rows and re-dispatched here
    if (ggml_sycl_flash_attn_ext_sparse(ctx, dst)) {
        return;
    }

    // small query batches with grouped-query attention: one pass over the cache per KV head
    if (ggml_sycl_flash_attn_ext_dec(ctx, dst)) {
        return;
    }

    // n_kv watchdog: log when n_kv differs from the last FA call with
    // the same D — helps detect cache-truncation issues.
    static int nkv_debug = ggml_sycl_get_env("GGML_SYCL_MKL_FA_DEBUG", 0);
    if (nkv_debug == 1) {
        const ggml_tensor * K_dbg = dst->src[1];
        const ggml_tensor * V_dbg = dst->src[2];
        static int64_t last_nkv_d256 = 0, last_nkv_d512 = 0;
        static int fa_call_seq = 0;
        fa_call_seq++;
        int64_t cur_nkv = K_dbg->ne[1];
        int Dk = (int)K_dbg->ne[0];
        const char * kname = "TILE";
        best_fattn_kernel k = ggml_sycl_get_best_fattn_kernel(ctx.device, dst);
        if (k == BEST_FATTN_KERNEL_MKL)  kname = "MKL";
        if (k == BEST_FATTN_KERNEL_ONEDNN)  kname = "ONEDNN";
        if (k == BEST_FATTN_KERNEL_VEC)  kname = "VEC";
        if (k == BEST_FATTN_KERNEL_DPAS) kname = "DPAS";
        int64_t delta = 0;
        if (Dk == 256) {
            delta = cur_nkv - last_nkv_d256;
            last_nkv_d256 = cur_nkv;
        } else if (Dk == 512) {
            delta = cur_nkv - last_nkv_d512;
            last_nkv_d512 = cur_nkv;
        }
        GGML_LOG_INFO("[FA-DISP] #%d %s D=%d n_kv=%lld delta=%lld "
                "V_ne1=%lld\n",
                fa_call_seq, kname, Dk,
                (long long)cur_nkv, (long long)delta,
                (long long)V_dbg->ne[1]);
    }

    const best_fattn_kernel fk = ggml_sycl_get_best_fattn_kernel(ggml_sycl_get_device(), dst);
    // GGML_SYCL_FA_CHECK=1: TILE and VEC are checked in launch_fattn, which knows their grid and scratch use
    if (g_ggml_sycl_fa_check && fk != BEST_FATTN_KERNEL_TILE && fk != BEST_FATTN_KERNEL_VEC) {
        ggml_sycl_fa_check(dst, nullptr, nullptr);
    }
    switch (fk) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("Not support Flash-Attention");
        case BEST_FATTN_KERNEL_ONEDNN:
            // guarded: ggml_sycl_flash_attn_ext_onednn() is only defined under GGML_SYCL_DNNL;
            // the reference must be compiled out here or the GGML_SYCL_DNNL=0 build fails to link.
#if GGML_SYCL_DNNL
            ggml_sycl_flash_attn_ext_onednn(ctx, dst);
#endif
            break;
        case BEST_FATTN_KERNEL_TILE:
            ggml_sycl_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_sycl_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_DPAS:
            ggml_sycl_flash_attn_ext_dpas(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MKL:
            ggml_sycl_flash_attn_ext_mkl(ctx, dst);
            break;
    }

    // --- Output fingerprint (GGML_SYCL_MKL_FA_DIAG=1) ---
    // Copy first 64 float output values to host for fingerprinting.
    // Compare MKL vs TILE (GGML_SYCL_ENABLE_MKL_FA=0) to detect divergence.
    // Only fingerprints the first 6 FA calls with n_kv >= 1024.
    static int fa_diag = ggml_sycl_get_env("GGML_SYCL_MKL_FA_DIAG", 0);
    static int fa_diag_count = 0;
    if (fa_diag == 1 && fa_diag_count < 6) {
        const ggml_tensor * K_diag = dst->src[1];
        const ggml_tensor * V_diag = dst->src[2];
        const ggml_tensor * Q_diag = dst->src[0];
        dpct::queue_ptr q = ctx.stream();
        if (K_diag->ne[1] >= 1024 && q->ext_oneapi_get_state() != sycl::ext::oneapi::experimental::queue_state::recording) {
            fa_diag_count++;
            float diag_buf[64];
            q->memcpy(diag_buf, dst->data, 64 * sizeof(float));
            q->wait();
            const char * kname = "???";
            best_fattn_kernel kb = ggml_sycl_get_best_fattn_kernel(ctx.device, dst);
            if (kb == BEST_FATTN_KERNEL_ONEDNN) kname = "ONEDNN";
            if (kb == BEST_FATTN_KERNEL_MKL) kname = "MKL";
            if (kb == BEST_FATTN_KERNEL_TILE) kname = "TILE";
            if (kb == BEST_FATTN_KERNEL_VEC) kname = "VEC";
            if (kb == BEST_FATTN_KERNEL_DPAS) kname = "DPAS";
            GGML_LOG_INFO("[FA-DIAG] #%d %s D=%d n_kv=%lld n_q=%lld "
                    "n_qh=%lld n_kvh=%lld K=%s V=%s "
                    "nb1=%zu nb2=%zu first 64 floats:\n",
                    fa_diag_count, kname,
                    (int)K_diag->ne[0], (long long)K_diag->ne[1],
                    (long long)Q_diag->ne[1],
                    (long long)Q_diag->ne[2], (long long)K_diag->ne[2],
                    ggml_type_name(K_diag->type),
                    ggml_type_name(V_diag->type),
                    K_diag->nb[1], K_diag->nb[2]);
            for (int i = 0; i < 64; i += 8) {
                GGML_LOG_INFO("  [%2d] %08x %08x %08x %08x %08x %08x %08x %08x\n",
                        i,
                        *(unsigned *)&diag_buf[i+0], *(unsigned *)&diag_buf[i+1],
                        *(unsigned *)&diag_buf[i+2], *(unsigned *)&diag_buf[i+3],
                        *(unsigned *)&diag_buf[i+4], *(unsigned *)&diag_buf[i+5],
                        *(unsigned *)&diag_buf[i+6], *(unsigned *)&diag_buf[i+7]);
            }
        }
    }

}

bool ggml_sycl_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    return ggml_sycl_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
}

bool ggml_sycl_flash_attn_ext_uses_onednn(int device, const ggml_tensor * dst) {
    return ggml_sycl_get_best_fattn_kernel(device, dst) == BEST_FATTN_KERNEL_ONEDNN;
}

const char * ggml_sycl_flash_attn_ext_path_name(int device, const ggml_tensor * dst) {
    switch (ggml_sycl_get_best_fattn_kernel(device, dst)) {
        case BEST_FATTN_KERNEL_NONE:   return "NONE";
        case BEST_FATTN_KERNEL_VEC:    return "VEC";
        case BEST_FATTN_KERNEL_DPAS:   return "DPAS";
        case BEST_FATTN_KERNEL_ONEDNN: return "ONEDNN";
        case BEST_FATTN_KERNEL_TILE:   return "TILE";
        case BEST_FATTN_KERNEL_MKL:    return "MKL";
    }
    return "?";
}

static uintptr_t ggml_sycl_fattn_reserve_halves(ggml_sycl_fattn_extra & extra, size_t n_halves) {
    if (n_halves == 0) {
        return 0;
    }
    extra.end = GGML_PAD(extra.end, SYCL_BUFFER_ALIGNMENT);
    const uintptr_t block = extra.end;
    extra.end += n_halves * sizeof(sycl::half);
    return block;
}

// GGML_SYCL_FA_PER_STREAM=1 (opt-in, 0 = as before): a FLASH_ATTN_EXT over several KV streams (several slots in one
// ubatch with a per-slot cache, e.g. -np 3 decoding together) runs as one call per stream on views of Q / K / V / mask /
// dst. Today such a node reserves f16 staging for the K and V of ALL streams at full depth (the tile fallback of a
// quantized cache, ggml_sycl_fattn_get_extra below), and the scheduler reserves its worst case with n_seq_max streams:
// with a q8_0 cache that is n_seq_max * n_ctx_seq * (K + V row) * 2 bytes per card, ~391 MiB per 200K slot for Flash
// Next (2 KV heads x 256, 4 attention layers per card share one buffer). Per stream it is one stream's worth, and a
// single-stream decode node can take the sparse / window paths, which need K->ne[3] == 1. The kernel can differ from
// the multi-stream call (sparse instead of dense tile, oneDNN instead of tile for a prompt), so results are not
// bit-identical to the unset path: a box test must compare answers and speed.
static bool fa_per_stream_applies(const ggml_tensor * dst) {
    static const int enabled = ggml_sycl_get_env("GGML_SYCL_FA_PER_STREAM", 0);
    if (!enabled || dst == nullptr || dst->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (!Q || !K || !V || dst->src[5] != nullptr) {
        return false;
    }
    const int64_t ns = K->ne[3];
    if (ns <= 1 || Q->ne[3] != ns || V->ne[3] != ns || dst->ne[3] != ns) {
        return false;
    }
    if (mask && mask->ne[3] != ns) {
        return false;
    }
    return true;
}

// stream <s> of a multi-stream FLASH_ATTN_EXT; d.src[] points into this struct, so it must not be moved or copied
struct fa_stream_views {
    ggml_tensor q, k, v, m, d;

    fa_stream_views(const ggml_tensor * dst, int64_t s) {
        auto slice = [s](ggml_tensor & t, const ggml_tensor * src) {
            t = *src;
            t.ne[3] = 1;
            // uintptr arithmetic: at reserve time (get_alloc_size) the data pointers are still null
            t.data = (void *) ((uintptr_t) src->data + (uintptr_t) (s * (int64_t) src->nb[3]));
            if (t.view_src != nullptr) {
                t.view_offs += (size_t) (s * (int64_t) src->nb[3]);
            }
        };
        slice(q, dst->src[0]);
        slice(k, dst->src[1]);
        slice(v, dst->src[2]);
        if (dst->src[3]) {
            slice(m, dst->src[3]);
        }
        slice(d, dst);
        d.src[0] = &q;
        d.src[1] = &k;
        d.src[2] = &v;
        d.src[3] = dst->src[3] ? &m : nullptr;
    }

    fa_stream_views(const fa_stream_views &) = delete;
    fa_stream_views & operator=(const fa_stream_views &) = delete;
};

ggml_sycl_fattn_extra ggml_sycl_fattn_get_extra(const ggml_tensor * dst) {
    if (fa_per_stream_applies(dst)) {
        // the calls run one after the other on one queue: stream s stages right after its own dst slice (over the
        // slices of the later streams, written later), so the node needs its dst plus the extra of one stream, which
        // is the layout of the last stream; a few alignments of slack cover a different padding at run time
        const fa_stream_views w(dst, dst->src[1]->ne[3] - 1);
        ggml_sycl_fattn_extra extra = ggml_sycl_fattn_get_extra(&w.d);
        extra.end += 4 * SYCL_BUFFER_ALIGNMENT;
        return extra;
    }

    ggml_sycl_fattn_extra extra;

    extra.end = (uintptr_t) dst->data + ggml_nbytes(dst);

    if (dst->op != GGML_OP_FLASH_ATTN_EXT) {
        return extra;
    }

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    if (!Q || !K || !V) {
        return extra;
    }

    const int64_t d = K->ne[0];
    const int64_t H = Q->ne[2];
    const int64_t q = Q->ne[1];

    // calculate the worst-case memory consumption across all kernels
    const bool onednn_supported = ggml_sycl_flash_attn_ext_onednn_supported(dst, /* use_shape_limit */ false);

    const bool tile_needs_K = K->type != GGML_TYPE_F16;
    const bool tile_needs_V = V->type != GGML_TYPE_F16;

    const bool V_is_K_view = V->view_src &&
        (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    size_t need_K = 0, need_V = 0, need_Q = 0, need_out = 0, need_scale = 0;
    if (onednn_supported) {
        need_Q     = (size_t) H * q * d;
        need_out   = (size_t) H * q * d;
        need_scale = 1;
        // an f16 cache is bound in place, so it needs no staging copy
        if (!ggml_sycl_fattn_onednn_binds_kv(K, V)) {
            need_K = (size_t) ggml_nelements(K);
            need_V = (size_t) ggml_nelements(V);
        }
    }
    if (tile_needs_K) {
        need_K = std::max(need_K, (size_t) ggml_nelements(K));
    }
    if (tile_needs_V) {
        need_V = std::max(need_V, (size_t) ggml_nelements(V));
    }

    extra.Q_buffer_ptr = ggml_sycl_fattn_reserve_halves(extra, need_Q);
    extra.K_buffer_ptr = ggml_sycl_fattn_reserve_halves(extra, need_K);
    extra.V_buffer_ptr = (V_is_K_view && !onednn_supported && need_V)
                       ? extra.K_buffer_ptr
                       : ggml_sycl_fattn_reserve_halves(extra, need_V);
    extra.scale_buffer_ptr = ggml_sycl_fattn_reserve_halves(extra, need_scale);
    extra.out_buffer_ptr   = ggml_sycl_fattn_reserve_halves(extra, need_out);

    return extra;
}

size_t ggml_sycl_flash_attn_ext_get_alloc_size(const ggml_tensor * dst) {
    const ggml_sycl_fattn_extra extra = ggml_sycl_fattn_get_extra(dst);
    return (size_t) (extra.end - (uintptr_t) dst->data);
}

extern std::atomic<uint64_t> g_ggml_sycl_graph_epoch;  // ggml-sycl.cpp, bumped at every graph compute
bool ggml_sycl_mask_tail_prefix(int device, const ggml_tensor * mask, int64_t * col0);  // ggml-sycl.cpp (arc/mask-tail-mem)

// first and last mask column (over the first nq rows) with any entry above -inf; lo > hi when everything is masked
static void fa_window_range(ggml_backend_sycl_context & ctx, const ggml_tensor * mask, int64_t nq, int64_t n_kv, int & lo, int & hi) {
    struct entry { const void * ptr; uint64_t epoch; int64_t nq, n_kv; int lo, hi; };
    static thread_local entry cache[GGML_SYCL_MAX_DEVICES] = {};
    const uint64_t epoch = g_ggml_sycl_graph_epoch.load(std::memory_order_relaxed);
    entry & c = cache[ctx.device];
    if (c.ptr == mask->data && c.epoch == epoch && c.nq == nq && c.n_kv == n_kv) {
        lo = c.lo;
        hi = c.hi;
        return;
    }
    dpct::queue_ptr stream = ctx.stream();
    ggml_sycl_pool_alloc<int> r(ctx.pool(), 2);
    int * d = r.get();
    stream->single_task([=]() { d[0] = INT32_MAX; d[1] = -1; });
    const sycl::half * m  = (const sycl::half *) mask->data;
    const size_t       s1 = mask->nb[1] / sizeof(sycl::half);
    constexpr int      WG = 256;
    const size_t       nc = (size_t) GGML_PAD(n_kv, (int64_t) WG);
    stream->parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) nq, nc), sycl::range<2>(1, WG)), [=](sycl::nd_item<2> it) {
        const int64_t row = (int64_t) it.get_global_id(0);
        const int64_t col = (int64_t) it.get_global_id(1);
        const bool    vis = col < n_kv && (float) m[(size_t) row * s1 + col] != -INFINITY;
        const int     mn  = sycl::reduce_over_group(it.get_group(), vis ? (int) col : INT32_MAX, sycl::minimum<int>());
        const int     mx  = sycl::reduce_over_group(it.get_group(), vis ? (int) col : -1, sycl::maximum<int>());
        if (it.get_local_id(1) == 0 && mx >= 0) {
            sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device> a0(d[0]), a1(d[1]);
            a0.fetch_min(mn);
            a1.fetch_max(mx);
        }
    });
    int h[2];
    stream->memcpy(h, d, sizeof(h)).wait();
    lo = h[0];
    hi = h[1];
    c  = { mask->data, epoch, nq, n_kv, lo, hi };
}

void ggml_sycl_flash_attn_ext(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    // GGML_SYCL_FA_PER_STREAM=1: one call per KV stream, see fa_per_stream_applies()
    if (fa_per_stream_applies(dst)) {
        const int64_t ns = dst->src[1]->ne[3];
        for (int64_t s = 0; s < ns; ++s) {
            fa_stream_views w(dst, s);
            ggml_sycl_flash_attn_ext(ctx, &w.d);
        }
        return;
    }

    static const int win = ggml_sycl_get_env("GGML_SYCL_FA_WINDOW", 1);
    ggml_tensor * Q    = dst->src[0];
    ggml_tensor * K    = dst->src[1];
    ggml_tensor * V    = dst->src[2];
    ggml_tensor * mask = dst->src[3];
    static const int win_dbg = ggml_sycl_get_env("GGML_SYCL_FA_WINDOW_DEBUG", 0);
    static int       dbg_n   = 0;
    static uint64_t  dbg_ep  = ~0ull;
    const uint64_t   ep_now  = g_ggml_sycl_graph_epoch.load(std::memory_order_relaxed);
    if (win_dbg && dbg_n < 400 && dbg_ep != ep_now && Q && K && mask && Q->ne[1] >= 32) {  // first prompt-size call per graph
        dbg_n++;
        dbg_ep = ep_now;
        int lo = -2, hi = -2;
        if (Q->ne[1] >= 32 && mask->type == GGML_TYPE_F16) {
            fa_window_range(ctx, mask, Q->ne[1], K->ne[1], lo, hi);
        }
        GGML_LOG_INFO("[FA-WIN] dev %d Q %lld x %lld x %lld  K %lld x %lld x %lld (%s)  mask %lld x %lld x %lld x %lld (%s)  p4 %d  lo %d hi %d\n",
                      ctx.device, (long long) Q->ne[0], (long long) Q->ne[1], (long long) Q->ne[2], (long long) K->ne[0],
                      (long long) K->ne[1], (long long) K->ne[2], ggml_type_name(K->type), (long long) mask->ne[0],
                      (long long) mask->ne[1], (long long) mask->ne[2], (long long) mask->ne[3], ggml_type_name(mask->type),
                      ggml_get_op_params_i32(dst, 4), lo, hi);
    }
    // 1: prompt batches (>= 32 query rows); 2: also small batches (decode, MTP verify), where the window also keeps
    // dec2 work-groups from idling on a masked range (one small kernel + one device-to-host read per graph)
    if (!win || !mask || !Q || !K || !V || (Q->ne[1] < 32 && win < 2) || mask->type != GGML_TYPE_F16 || K->ne[1] < 4096 ||
        mask->ne[0] != K->ne[1] || V->ne[1] != K->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1 || K->ne[3] != 1 ||
        V->ne[3] != 1 || ggml_get_op_params_i32(dst, 4) > 0) {
        ggml_sycl_flash_attn_ext_impl(ctx, dst);
        return;
    }
    // arc/prompt-attn: GGML_SYCL_FA_TAIL_SKIP (default 1, =0 off). Only a mask made by LLAMA_KQ_MASK_TAIL=1 can take
    // it (without that switch no FA mask is a PAD node, so the path below is unchanged): the mask is the uploaded tail
    // left-padded with lp0 zero columns, i.e. columns [0, lp0) are visible to every row, from the cells on the host.
    // Hidden columns can then only lie in [lp0, n_kv); with lp0 * 4 > 3 * n_kv the window keeps more than three
    // quarters (w0 = 0, w1 >= lp0) and compaction keeps n_kv_g >= lp0 columns, so both are certain to decline: skip
    // their mask scans and host waits and run the same kernel they would fall through to.
    {
        static const int tail_skip = ggml_sycl_get_env("GGML_SYCL_FA_TAIL_SKIP", 1);
        if (tail_skip && mask->op == GGML_OP_PAD && mask->src[0] != nullptr && ggml_get_op_params_i32(mask, 8) == 0) {
            const int32_t lp0 = ggml_get_op_params_i32(mask, 0);
            bool          other_pad = ggml_get_op_params_i32(mask, 1) != 0;
            for (int i = 2; i < 8; ++i) {
                other_pad = other_pad || ggml_get_op_params_i32(mask, i) != 0;
            }
            if (!other_pad && lp0 > 0 && (int64_t) lp0 * 4 > K->ne[1] * 3) {
                static std::atomic<int> n_log[GGML_SYCL_MAX_DEVICES] = {};  // two lines per card
                if (n_log[ctx.device]++ < 2) {
                    fprintf(stderr, "[sycl] %s: card %d: GGML_SYCL_FA_TAIL_SKIP: mask = tail padded by %d of %lld columns, window / compact skipped\n",
                                  __func__, ctx.device, lp0, (long long) K->ne[1]);
                }
                ggml_sycl_flash_attn_ext_impl(ctx, dst);
                return;
            }
        }
        // arc/mask-tail-mem: the same decision for a LLAMA_KQ_MASK_TAIL=2 mask (a full input whose first col0 columns
        // were written as one all-visible row broadcast to every row; see ggml_sycl_mask_tail_prefix)
        int64_t mt_col0 = 0;
        if (tail_skip && ggml_sycl_mask_tail_prefix(ctx.device, mask, &mt_col0) && mt_col0 > 0 && mt_col0 * 4 > K->ne[1] * 3) {
            static std::atomic<int> n_log2[GGML_SYCL_MAX_DEVICES] = {};
            if (n_log2[ctx.device]++ < 2) {
                fprintf(stderr, "[sycl] %s: card %d: GGML_SYCL_FA_TAIL_SKIP: mask tail =2, prefix of %lld of %lld columns all visible, window / compact skipped\n",
                              __func__, ctx.device, (long long) mt_col0, (long long) K->ne[1]);
            }
            ggml_sycl_flash_attn_ext_impl(ctx, dst);
            return;
        }
    }
    if (ggml_sycl_flash_attn_ext_compact(ctx, dst)) {
        return;
    }
    const int64_t n_kv = K->ne[1];
    int lo, hi;
    fa_window_range(ctx, mask, Q->ne[1], n_kv, lo, hi);
    if (lo > hi) {  // fully masked rows: leave it to the kernels
        ggml_sycl_flash_attn_ext_impl(ctx, dst);
        return;
    }
    const int64_t w0 = (int64_t) lo / 256 * 256;
    const int64_t w1 = std::min<int64_t>(n_kv, GGML_PAD((int64_t) hi + 1, 256));
    if ((w1 - w0) * 4 > n_kv * 3) {  // under a quarter hidden: not worth the views
        ggml_sycl_flash_attn_ext_impl(ctx, dst);
        return;
    }
    ggml_tensor k2 = *K, v2 = *V, m2 = *mask, d2 = *dst;
    k2.ne[1] = w1 - w0;
    k2.data  = (char *) K->data + w0 * K->nb[1];
    v2.ne[1] = w1 - w0;
    v2.data  = (char *) V->data + w0 * V->nb[1];
    m2.ne[0] = w1 - w0;
    m2.data  = (char *) mask->data + w0 * mask->nb[0];
    d2.src[1] = &k2;
    d2.src[2] = &v2;
    d2.src[3] = &m2;
    ggml_sycl_flash_attn_ext_impl(ctx, &d2);
}

void ggml_sycl_flash_attn_ext_impl_public(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_flash_attn_ext_impl(ctx, dst);
}

// ---------------------------------------------------------------------------------------------------------------
// GGML_SYCL_FA_CHECK=1 (debug, off by default; read once at backend init into g_ggml_sycl_fa_check).
// Host-side checks before every FLASH_ATTN_EXT launch, no device work. A broken precondition prints one
// "[sycl] FA_CHECK FAIL: ..." line and aborts, so the backtrace points at the faulty call and not at a GPU task that
// never completes. "need" is computed here from what each kernel itself takes (launch_fattn / the oneDNN path), not by
// ggml_sycl_fattn_get_extra(); "reserved" is the layout get_extra() hands out at run time; "alloc" is what the graph
// allocator was told when the tensor was initialised (get_alloc_size with data == NULL).
// ---------------------------------------------------------------------------------------------------------------
#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>

namespace {

struct fa_check_state {
    std::mutex                                                         mx;
    std::set<std::string>                                              keys;         // distinct shape keys
    int                                                                n_key_lines    = 0;
    int                                                                n_stream_lines = 0;
    int                                                                n_warn_lines   = 0;
    std::map<std::pair<int, std::string>, int64_t>                     last_nkv;     // (device, node name) -> n_kv
    std::unordered_map<const ggml_tensor *, std::pair<size_t, size_t>> alloc;        // dst -> {scratch bytes, total bytes}
};

fa_check_state & fa_st() {
    static fa_check_state * s = new fa_check_state();  // never destroyed: worker threads may still run at exit
    return *s;
}

std::string fa_ne(const ggml_tensor * t) {
    if (!t) {
        return "none";
    }
    return "[" + std::to_string(t->ne[0]) + "," + std::to_string(t->ne[1]) + "," + std::to_string(t->ne[2]) + "," +
           std::to_string(t->ne[3]) + "]";
}

std::string fa_nb(const ggml_tensor * t) {
    if (!t) {
        return "none";
    }
    return "[" + std::to_string(t->nb[0]) + "," + std::to_string(t->nb[1]) + "," + std::to_string(t->nb[2]) + "," +
           std::to_string(t->nb[3]) + "]";
}

const char * fa_path_name(best_fattn_kernel k) {
    switch (k) {
        case BEST_FATTN_KERNEL_NONE:   return "NONE";
        case BEST_FATTN_KERNEL_VEC:    return "VEC";
        case BEST_FATTN_KERNEL_DPAS:   return "DPAS";
        case BEST_FATTN_KERNEL_ONEDNN: return "ONEDNN";
        case BEST_FATTN_KERNEL_TILE:   return "TILE";
        case BEST_FATTN_KERNEL_MKL:    return "MKL";
    }
    return "?";
}

} // namespace

void ggml_sycl_fa_check_note_alloc(const ggml_tensor * dst) {
    ggml_tensor tmp = *dst;
    tmp.data        = nullptr;  // the allocator sizes a node before it has an address
    const size_t total   = ggml_sycl_flash_attn_ext_get_alloc_size(&tmp);
    const size_t nbytes  = ggml_nbytes(dst);
    const size_t scratch = total > nbytes ? total - nbytes : 0;
    fa_check_state & st = fa_st();
    std::lock_guard<std::mutex> lk(st.mx);
    if (st.alloc.size() > 100000) {
        st.alloc.clear();
    }
    st.alloc[dst] = { scratch, total };
}

void ggml_sycl_fa_check(const ggml_tensor * dst, const ggml_sycl_fa_check_launch * lp, int64_t * grid_out) {
    const int               device = ggml_sycl_get_device();
    const best_fattn_kernel fk     = ggml_sycl_get_best_fattn_kernel(device, dst);
    const char *            path   = fa_path_name(fk);

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    std::string fail;
    auto add_fail = [&](const std::string & s) { fail += (fail.empty() ? "" : "; ") + s; };

    // 1. dimensions
    {
        const ggml_tensor * ts[5]   = { Q, K, V, mask, dst };
        const char *        names[] = { "Q", "K", "V", "mask", "dst" };
        for (int t = 0; t < 5; ++t) {
            if (!ts[t]) {
                if (t != 3) {
                    add_fail(std::string(names[t]) + " is null");
                }
                continue;
            }
            for (int i = 0; i < 4; ++i) {
                if (ts[t]->ne[i] <= 0) {
                    add_fail(std::string(names[t]) + "->ne[" + std::to_string(i) + "] = " + std::to_string(ts[t]->ne[i]));
                }
            }
        }
    }
    if (!Q || !K || !V) {
        fprintf(stderr, "[sycl] FA_CHECK FAIL: %s (dst %s)\n", fail.c_str(), dst->name);
        fflush(stderr);
        GGML_ABORT("FA_CHECK failed: %s", fail.c_str());
    }
    const bool dims_ok = fail.empty();
    if (K->ne[1] == 0) {
        add_fail("n_kv == 0");
    }
    if (fk == BEST_FATTN_KERNEL_NONE) {
        add_fail("no flash-attention kernel for this node (the dispatcher would abort)");
    }

    // 2. scratch: what the kernel takes
    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));
    size_t need_Q = 0, need_K = 0, need_V = 0, need_scale = 0, need_out = 0;
    const bool uses_extra = fk == BEST_FATTN_KERNEL_TILE || fk == BEST_FATTN_KERNEL_VEC || fk == BEST_FATTN_KERNEL_ONEDNN;
    if (fk == BEST_FATTN_KERNEL_TILE || fk == BEST_FATTN_KERNEL_VEC) {
        // launch_fattn: an F16 copy of K / V when the kernel wants F16 and the cache is not F16; V reuses K's copy for a K view
        const bool want_K = lp ? lp->need_f16_K : true;
        const bool want_V = lp ? lp->need_f16_V : true;
        need_K = (want_K && K->type != GGML_TYPE_F16) ? (size_t) ggml_nelements(K) * sizeof(sycl::half) : 0;
        need_V = (want_V && V->type != GGML_TYPE_F16 && !V_is_K_view) ? (size_t) ggml_nelements(V) * sizeof(sycl::half) : 0;
    } else if (fk == BEST_FATTN_KERNEL_ONEDNN) {
        // fattn-onednn.cpp: dense F16 Q, a staged K / V unless an F16 cache is bound in place, the scale, the F16 output
        const size_t hqd = (size_t) Q->ne[2] * Q->ne[1] * K->ne[0] * sizeof(sycl::half);
        need_Q     = hqd;
        need_out   = hqd;
        need_scale = sizeof(sycl::half);
        if (!ggml_sycl_fattn_onednn_binds_kv(K, V)) {
            need_K = (size_t) ggml_nelements(K) * sizeof(sycl::half);
            need_V = (size_t) ggml_nelements(V) * sizeof(sycl::half);
        }
    }

    const ggml_sycl_fattn_extra extra = ggml_sycl_fattn_get_extra(dst);
    const uintptr_t out_end  = (uintptr_t) dst->data + ggml_nbytes(dst);
    const uintptr_t reserved = extra.end > out_end ? extra.end - out_end : 0;

    struct blk_t { const char * name; size_t need; uintptr_t ptr; };
    const blk_t blks[5] = { { "Q", need_Q, extra.Q_buffer_ptr },   { "K", need_K, extra.K_buffer_ptr },
                            { "V", need_V, extra.V_buffer_ptr },   { "scale", need_scale, extra.scale_buffer_ptr },
                            { "out", need_out, extra.out_buffer_ptr } };

    uintptr_t need_end = out_end;
    for (const blk_t & b : blks) {
        if (b.need > 0) {
            need_end = GGML_PAD(need_end, SYCL_BUFFER_ALIGNMENT);
            need_end += b.need;
        }
    }
    const size_t need_total = need_end - out_end;

    // each block against the room get_extra() gave it (the next block's start, or the end)
    std::set<uintptr_t> starts;
    for (const blk_t & b : blks) {
        if (b.ptr) {
            starts.insert(b.ptr);
        }
    }
    starts.insert(extra.end);
    for (const blk_t & b : blks) {
        if (b.need == 0) {
            continue;
        }
        if (b.ptr == 0) {
            if (fk == BEST_FATTN_KERNEL_TILE || fk == BEST_FATTN_KERNEL_VEC) {
                add_fail(std::string("scratch block ") + b.name + " needs " + std::to_string(b.need) + " bytes but none was reserved");
            }
            continue;  // oneDNN falls back to the pool
        }
        const auto   nx  = starts.upper_bound(b.ptr);
        const size_t cap = nx == starts.end() ? 0 : (size_t) (*nx - b.ptr);
        if (b.need > cap) {
            add_fail(std::string("scratch block ") + b.name + " needs " + std::to_string(b.need) + " bytes, room " + std::to_string(cap));
        }
        if (b.ptr % SYCL_BUFFER_ALIGNMENT != 0) {
            add_fail(std::string("scratch block ") + b.name + " is not " + std::to_string(SYCL_BUFFER_ALIGNMENT) + "-byte aligned");
        }
    }
    if (uses_extra && need_total > reserved) {
        add_fail("scratch need " + std::to_string(need_total) + " > reserved " + std::to_string(reserved));
    }

    // what the graph allocator was told at tensor init
    long long alloc_scratch = -1;
    {
        fa_check_state & st = fa_st();
        std::lock_guard<std::mutex> lk(st.mx);
        auto it = st.alloc.find(dst);
        if (it != st.alloc.end()) {
            alloc_scratch = (long long) it->second.first;
        }
    }
    if (uses_extra && alloc_scratch >= 0 && (long long) need_total > alloc_scratch) {
        add_fail("scratch need " + std::to_string(need_total) + " > the allocator's reservation " + std::to_string(alloc_scratch));
    }
    if (uses_extra && dst->buffer) {
        const uintptr_t base = (uintptr_t) ggml_backend_buffer_get_base(dst->buffer);
        const uintptr_t size = (uintptr_t) ggml_backend_buffer_get_size(dst->buffer);
        if (need_end > base + size) {
            add_fail("scratch end is " + std::to_string(need_end - (base + size)) + " bytes past the end of the buffer");
        }
    }

    // 3. grid (launch_fattn only): the same arithmetic as launch_fattn
    std::string grid = "n/a";
    int64_t     ntiles_x = 0, ntiles_z_gqa = 0, ntiles_total = 0;
    if (lp && dims_ok) {
        const int64_t gqa = K->ne[2] > 0 ? Q->ne[2] / K->ne[2] : 0;
        if (gqa < 1 || Q->ne[2] % K->ne[2] != 0) {
            add_fail("gqa ratio " + std::to_string(gqa) + " (Q heads " + std::to_string(Q->ne[2]) + ", K heads " + std::to_string(K->ne[2]) + ")");
        }
        const int64_t nsm = ggml_sycl_info().devices[device].nsm;
        const int64_t mwg = ggml_sycl_info().devices[device].max_wg_per_cu;
        if (nsm <= 0 || mwg <= 0) {
            add_fail("device " + std::to_string(device) + " has nsm=" + std::to_string(nsm) + " max_wg_per_cu=" + std::to_string(mwg));
        }
        int64_t gx = 0, gy = 1, gz = 1, pb = 1;
        if (gqa >= 1 && nsm > 0 && mwg > 0 && lp->ncols1 > 0 && lp->ncols2 > 0 && lp->nbatch_fa > 0) {
            ntiles_x     = (Q->ne[1] + lp->ncols1 - 1) / lp->ncols1;
            ntiles_z_gqa = (gqa + lp->ncols2 - 1) / lp->ncols2;
            ntiles_total = ntiles_x * ntiles_z_gqa * K->ne[2] * Q->ne[3];
            if (lp->stream_k) {
                gx = mwg * nsm;
            } else {
                const int64_t ntiles_KQ = (K->ne[1] + lp->nbatch_fa - 1) / lp->nbatch_fa;
                pb = std::min<int64_t>(mwg, ntiles_KQ);
                const int64_t blocks_per_wave = nsm * mwg;
                int64_t nwaves_best = 0, eff_best = 0;
                for (int64_t t = pb; t <= ntiles_KQ; ++t) {
                    const int64_t nblocks_total = ntiles_total * t;
                    const int64_t nwaves = (nblocks_total + blocks_per_wave - 1) / blocks_per_wave;
                    const int64_t eff    = nwaves > 0 ? 100 * nblocks_total / (nwaves * blocks_per_wave) : 0;
                    if (eff_best >= 95 && nwaves > nwaves_best) {
                        break;
                    }
                    if (eff > eff_best) {
                        nwaves_best = nwaves;
                        eff_best    = eff;
                        pb          = t;
                    }
                }
                gx = ntiles_x;
                gy = pb;
                gz = ntiles_z_gqa * K->ne[2] * Q->ne[3];
            }
        } else {
            add_fail("launch parameters ncols1=" + std::to_string(lp->ncols1) + " ncols2=" + std::to_string(lp->ncols2) + " nbatch_fa=" + std::to_string(lp->nbatch_fa));
        }
        if (grid_out) {
            grid_out[0] = gx;
            grid_out[1] = gy;
            grid_out[2] = gz;
        }
        grid = "[" + std::to_string(gx) + "," + std::to_string(gy) + "," + std::to_string(gz) + "] parallel_blocks=" + std::to_string(pb) +
               " tiles_x=" + std::to_string(ntiles_x) + " tiles_z_gqa=" + std::to_string(ntiles_z_gqa) + " tiles_total=" + std::to_string(ntiles_total) +
               " stream_k=" + std::to_string(lp->stream_k ? 1 : 0) + " ncols1=" + std::to_string(lp->ncols1) + " ncols2=" + std::to_string(lp->ncols2) +
               " nbatch_fa=" + std::to_string(lp->nbatch_fa);
        if (gx <= 0 || gy <= 0 || gz <= 0 || ntiles_total <= 0 || pb < 1) {
            add_fail("degenerate grid " + grid);
        }
    }

    // 4. what the kernels read
    long long mask_over = 0;
    int       kvmax     = 0;
    if (dims_ok) {
        if (lp) {
            // TILE / VEC index K, V by the Q stream (nb13 * sequence): no broadcast of a single K / V stream
            if (K->ne[3] != Q->ne[3] || V->ne[3] != Q->ne[3]) {
                add_fail("K/V streams " + std::to_string(K->ne[3]) + "/" + std::to_string(V->ne[3]) + " != Q streams " + std::to_string(Q->ne[3]));
            }
            kvmax = mask && K->ne[1] % FATTN_KQ_STRIDE == 0 && (Q->ne[1] >= 1024 || Q->ne[3] > 1) ? 1 : 0;
        }
        if (mask) {
            if (mask->ne[0] < K->ne[1]) {
                add_fail("mask->ne[0] " + std::to_string(mask->ne[0]) + " < n_kv " + std::to_string(K->ne[1]));
            }
            if (mask->ne[1] < Q->ne[1]) {
                add_fail("mask->ne[1] " + std::to_string(mask->ne[1]) + " < n_q " + std::to_string(Q->ne[1]));
            }
            if (lp && ntiles_x > 0) {
                // the kernels read ncols1 mask rows per tile with no row guard: rows past n_q on the last tile
                const int64_t rows    = ntiles_x * lp->ncols1;
                const int64_t seq     = (Q->ne[3] - 1) % mask->ne[3];
                const int64_t off_end = seq * (int64_t) mask->nb[3] + (rows - 1) * (int64_t) mask->nb[1] + K->ne[1] * (int64_t) sizeof(sycl::half);
                mask_over = (long long) (off_end - (int64_t) ggml_nbytes(mask));
                if (mask_over > 0 && mask->buffer) {
                    const uintptr_t base = (uintptr_t) ggml_backend_buffer_get_base(mask->buffer);
                    const uintptr_t size = (uintptr_t) ggml_backend_buffer_get_size(mask->buffer);
                    if ((uintptr_t) mask->data + off_end > base + size) {
                        add_fail("mask over-read of " + std::to_string(mask_over) + " bytes crosses the end of the mask's buffer");
                    }
                }
                if (mask_over < 0) {
                    mask_over = 0;
                }
            }
        }
    }

    // 5. print
    char head[512];
    snprintf(head, sizeof(head), "%s q=[%lld x %lld x %lld] kv=%lld ktype=%s mask=%d path=%s", dst->name, (long long) Q->ne[1], (long long) Q->ne[2],
             (long long) Q->ne[3], (long long) K->ne[1], ggml_type_name(K->type), mask ? 1 : 0, path);
    const std::string body = std::string(head) + " scratch need=" + std::to_string(need_total) + " reserved=" + std::to_string(reserved) + " grid=" + grid +
                             " alloc=" + (alloc_scratch >= 0 ? std::to_string(alloc_scratch) : std::string("na")) + " kvmax=" + std::to_string(kvmax) +
                             " mask_over=" + std::to_string(mask_over) + " dev=" + std::to_string(device);

    if (!fail.empty()) {
        fprintf(stderr, "[sycl] FA_CHECK FAIL: %s\n[sycl] FA_CHECK FAIL: node %s\n[sycl]   Q ne=%s nb=%s type=%s\n[sycl]   K ne=%s nb=%s type=%s view_offs=%zu\n"
                        "[sycl]   V ne=%s nb=%s type=%s view_offs=%zu\n[sycl]   mask ne=%s nb=%s\n[sycl]   dst ne=%s data=%p nbytes=%zu extra.end=%p\n",
                fail.c_str(), body.c_str(), fa_ne(Q).c_str(), fa_nb(Q).c_str(), ggml_type_name(Q->type), fa_ne(K).c_str(), fa_nb(K).c_str(),
                ggml_type_name(K->type), K->view_offs, fa_ne(V).c_str(), fa_nb(V).c_str(), ggml_type_name(V->type), V->view_offs, fa_ne(mask).c_str(),
                fa_nb(mask).c_str(), fa_ne(dst).c_str(), dst->data, ggml_nbytes(dst), (void *) extra.end);
        fflush(stderr);
        GGML_ABORT("FA_CHECK failed: %s", fail.c_str());
    }

    fa_check_state & st = fa_st();
    std::lock_guard<std::mutex> lk(st.mx);

    char key[256];
    snprintf(key, sizeof(key), "%lld,%lld,%lld,%lld,%d,%d,%s,%d", (long long) Q->ne[1], (long long) Q->ne[2], (long long) Q->ne[3], (long long) K->ne[1],
             (int) K->type, mask ? 1 : 0, path, device);
    if (st.n_key_lines < 60 && st.keys.insert(key).second) {
        st.n_key_lines++;
        fprintf(stderr, "[sycl] FA_CHECK: %s\n", body.c_str());
        fflush(stderr);
    }

    // a slot switch shows up as K / V with more than one stream or an n_kv that changed since the last call of this node
    const std::pair<int, std::string> nkey(device, dst->name);
    auto          it      = st.last_nkv.find(nkey);
    const bool    changed = it != st.last_nkv.end() && it->second != K->ne[1];
    const int64_t prev    = it != st.last_nkv.end() ? it->second : -1;
    if (it != st.last_nkv.end() || st.last_nkv.size() < 4096) {
        st.last_nkv[nkey] = K->ne[1];
    }
    if ((K->ne[3] > 1 || V->ne[3] > 1 || changed) && st.n_stream_lines < 200) {
        st.n_stream_lines++;
        const std::string mask_s = mask ? fa_ne(mask) + " nb=" + fa_nb(mask) : std::string("none");
        fprintf(stderr, "[sycl] FA_CHECK stream: %s dev=%d path=%s streams q=%lld k=%lld v=%lld n_kv=%lld prev_n_kv=%lld%s K ne=%s nb=%s view_offs=%zu V ne=%s nb=%s view_offs=%zu mask=%s\n",
                dst->name, device, path, (long long) Q->ne[3], (long long) K->ne[3], (long long) V->ne[3], (long long) K->ne[1], (long long) prev,
                changed ? " CHANGED" : "", fa_ne(K).c_str(), fa_nb(K).c_str(), K->view_offs, fa_ne(V).c_str(), fa_nb(V).c_str(), V->view_offs, mask_s.c_str());
        fflush(stderr);
    }
    if (mask && mask->ne[3] != 1 && mask->ne[3] != Q->ne[3] && st.n_warn_lines < 20) {
        st.n_warn_lines++;
        fprintf(stderr, "[sycl] FA_CHECK WARN: %s mask->ne[3] %lld is neither 1 nor the Q stream count %lld (kernels use sequence %% ne[3])\n", dst->name,
                (long long) mask->ne[3], (long long) Q->ne[3]);
        fflush(stderr);
    }
}

void ggml_sycl_fa_check_grid(const ggml_tensor * dst, const int64_t * predicted, int64_t x, int64_t y, int64_t z) {
    if (predicted[0] == x && predicted[1] == y && predicted[2] == z) {
        return;
    }
    fprintf(stderr, "[sycl] FA_CHECK FAIL: launch_fattn grid [%lld,%lld,%lld] differs from the checked grid [%lld,%lld,%lld] (node %s)\n", (long long) x,
            (long long) y, (long long) z, (long long) predicted[0], (long long) predicted[1], (long long) predicted[2], dst->name);
    fflush(stderr);
    GGML_ABORT("FA_CHECK failed: grid mismatch");
}
