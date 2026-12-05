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
