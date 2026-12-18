/*
 * Copyright (c) 2023-2026 The ggml authors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

// Gated delta net (GDN) operator host side. The op has one implementation per SOC; CANN_ARCH_* in
// cann_arch.h selects the branch, so only one of them is compiled.

#include "common.h"

#include "cann_arch.h"

#include "gdn.h"

#if defined(GGML_CANN_CUSTOM_KERNELS) && (defined(ASCEND_910B) || defined(ASCEND_310P))

#include "cann_utils.h"
#include "kernels/gdn/gdn_kernel.h"

#include <cstdlib>
#include <cstring>

// Escape hatch: GGML_CANN_GDN_CHUNK=0 keeps the vector kernel for every shape.
static bool gdn_chunk_enabled() {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CANN_GDN_CHUNK");
        if (v == nullptr) {
            return true;
        }
        return !(strcmp(v, "0") == 0 || strcmp(v, "off") == 0 || strcmp(v, "false") == 0 || strcmp(v, "no") == 0);
    }();
    return enabled;
}

template <typename Params>
static void gdn_set_strides(Params & p, const ggml_tensor * dst) {
    const ggml_tensor * q       = dst->src[0];
    const ggml_tensor * k       = dst->src[1];
    const ggml_tensor * v       = dst->src[2];
    const ggml_tensor * g       = dst->src[3];
    const ggml_tensor * beta    = dst->src[4];
    const ggml_tensor * state   = dst->src[5];

    p.q_s1 = ggml_cann_stride(q, 1, sizeof(float));
    p.q_s2 = ggml_cann_stride(q, 2, sizeof(float));
    p.q_s3 = ggml_cann_stride(q, 3, sizeof(float));
    p.k_s1 = ggml_cann_stride(k, 1, sizeof(float));
    p.k_s2 = ggml_cann_stride(k, 2, sizeof(float));
    p.k_s3 = ggml_cann_stride(k, 3, sizeof(float));
    p.v_s1 = ggml_cann_stride(v, 1, sizeof(float));
    p.v_s2 = ggml_cann_stride(v, 2, sizeof(float));
    p.v_s3 = ggml_cann_stride(v, 3, sizeof(float));
    p.g_s1 = ggml_cann_stride(g, 1, sizeof(float));
    p.g_s2 = ggml_cann_stride(g, 2, sizeof(float));
    p.g_s3 = ggml_cann_stride(g, 3, sizeof(float));
    p.b_s1 = ggml_cann_stride(beta, 1, sizeof(float));
    p.b_s2 = ggml_cann_stride(beta, 2, sizeof(float));
    p.b_s3 = ggml_cann_stride(beta, 3, sizeof(float));
    p.s_s3 = ggml_cann_stride(state, 3, sizeof(float));
}

static void gdn_set_pending_strides(gdn_kernel_params & p, const ggml_tensor * dst) {
    const ggml_tensor * pend_k  = dst->src[6];
    const ggml_tensor * pend_v  = dst->src[7];
    const ggml_tensor * pend_gb = dst->src[8];
    if (pend_k != nullptr) {
        p.pk_s1 = ggml_cann_stride(pend_k, 1, sizeof(float));
        p.pk_s2 = ggml_cann_stride(pend_k, 2, sizeof(float));
        p.pk_s3 = ggml_cann_stride(pend_k, 3, sizeof(float));
        p.pv_s1 = ggml_cann_stride(pend_v, 1, sizeof(float));
        p.pv_s2 = ggml_cann_stride(pend_v, 2, sizeof(float));
        p.pv_s3 = ggml_cann_stride(pend_v, 3, sizeof(float));
        p.gb_s1 = ggml_cann_stride(pend_gb, 1, sizeof(float));
        p.gb_s2 = ggml_cann_stride(pend_gb, 2, sizeof(float));
        p.gb_s3 = ggml_cann_stride(pend_gb, 3, sizeof(float));
    }
}

// AscendC launch stub: block count, reserved slot, stream, then the kernel arguments. The parameter block is passed as scalars so gcc-built host code can call it.
extern "C" uint32_t gdn_kernel(uint32_t numBlocks, uint32_t reserved, aclrtStream stream,
        void * q, void * k, void * v, void * g, void * beta, void * state,
        void * pend_k, void * pend_v, void * pend_gb, void * n_rep, void * dst,
        uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3, uint64_t p4, uint64_t p5,
        uint64_t p6, uint64_t p7, uint64_t p8, uint64_t p9, uint64_t p10, uint64_t p11,
        uint64_t p12, uint64_t p13, uint64_t p14, uint64_t p15, uint64_t p16, uint64_t p17,
        uint64_t p18, uint64_t p19, uint64_t p20, uint64_t p21, uint64_t p22, uint64_t p23,
        uint64_t p24, uint64_t p25, uint64_t p26);

#include <algorithm>
#include <cmath>
#include <vector>
#include <map>
#include <mutex>

#include "kernels/gdn/gdn_chunk_kernel.h"
#include "tiling/platform/platform_ascendc.h"
#if CANN_ARCH_910B
#include "tiling/tiling_api.h"
#else
#include "tiling/matrix/matmul_tiling.h"
#endif

namespace {

uint64_t gdn_ub_bytes() {
    static const uint64_t bytes = [] {
        uint64_t ub = 0;
        if (auto * plat = platform_ascendc::PlatformAscendCManager::GetInstance()) {
            plat->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
        }
#if CANN_ARCH_310P
        if (ub == 0) {
            ub = 248 * 1024;
        }
#endif
        return ub;
    }();
    return bytes;
}

#if CANN_ARCH_910B

uint32_t gdn_round_up(uint32_t v, uint32_t align) {
    return (v + align - 1) / align * align;
}

bool gdn_vec_tiling(uint32_t s, uint32_t pairs, uint32_t tokens, uint32_t cores, uint64_t ub_bytes,
        gdn_kernel_params & p) {
    // the padding and the buffer sizes below run in 32 bits: a head size whose padded row or state
    // block does not fit them reports no plan, and the op keeps the CPU backend
    if (s == 0 || s > UINT32_MAX - 7u || ub_bytes == 0) {
        return false;
    }
    p.s_pad = gdn_round_up(s, 8);
    if ((uint64_t) p.s_pad * s > (uint64_t) UINT32_MAX / 4u) {
        return false;
    }

    // Keep the historic split rule: short launches spread the state rows over more blocks.
    uint32_t split0 = 1;
    if (tokens >= 8 && pairs > 0 && pairs < cores) {
        const uint32_t max_split = s / 8;
        const uint32_t want      = cores / pairs;
        for (uint32_t d = 1; d <= want && d <= max_split; ++d) {
            if (max_split % d == 0) {
                split0 = d;
            }
        }
    }
    if (split0 > s) {
        split0 = s;
    }

    const uint32_t row_cap = 128;
    // Headroom for the TPipe bookkeeping and the queue headers.
    const uint64_t budget = ub_bytes > 8192 ? ub_bytes - 8192 : 0;

    for (uint32_t depth = 2; depth >= 1; --depth) {
        for (uint32_t split = split0;;) {
            const uint32_t rows_per = (s + split - 1) / split;
            for (uint32_t cr = rows_per < row_cap ? rows_per : row_cap;; cr /= 2) {
                const uint32_t cr8 = gdn_round_up(cr, 8);
                p.row_split   = split;
                p.rows_per    = rows_per;
                p.chunk_rows  = cr;
                p.queue_depth = depth;
                p.ub_state    = rows_per * p.s_pad * 4u;
                p.ub_prod     = cr * p.s_pad * 4u;
                p.ub_expg     = p.s_pad * 4u;
                p.ub_sums     = cr8 * 4u;
                p.ub_part     = cr8 * 4u;
                // one 32B block per delta value, eight values per Brcb repeat
                p.ub_delta8   = cr8 * 8u * 4u;
                // the high level reduction is only used up to 128 columns, where its scratch need is bounded by 64 columns per row
                p.ub_reduce = cr8 * 64u * 4u;
                p.ub_qk   = p.s_pad * 4u;
                p.ub_qv   = gdn_round_up(rows_per * 4u, 32u);
                p.ub_qg   = p.s_pad * 4u;
                p.ub_qq   = p.s_pad * 4u;
                p.ub_qout = cr8 * 4u;

                const uint64_t total = (uint64_t) p.ub_state + p.ub_prod + p.ub_expg + p.ub_sums +
                    p.ub_part + p.ub_delta8 + p.ub_reduce + (uint64_t) depth *
                    ((uint64_t) p.ub_qk + p.ub_qv + p.ub_qg + p.ub_qq + p.ub_qout);
                if (total <= budget) {
                    return true;
                }
                if (cr == 1) {
                    break;
                }
            }
            if (split >= s) {
                break;
            }
            split = split * 2 <= s ? split * 2 : s;
        }
    }
    return false;
}

extern "C" uint32_t gdn_chunk_kernel(uint32_t numBlocks, uint32_t reserved, aclrtStream stream,
        void * q, void * k, void * v, void * g, void * beta, void * state, void * dst,
        void * ws, void * tiling, void * sys_ws,
        uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3, uint64_t w4, uint64_t w5,
        uint64_t w6, uint64_t w7, uint64_t w8, uint64_t w9, uint64_t w10, uint64_t w11);

struct gdn_chunk_host_tiling {
    uint8_t slots[4 * GDN_CHUNK_TILING_SLOT + sizeof(gdn_chunk_rt)] = {};
    uint32_t ws_bytes = 0;
    size_t  lib_ws_bytes = 0;
    bool    ok = false;
};

bool gdn_chunk_gen_tiling(platform_ascendc::PlatformAscendC * plat, int32_t M, int32_t N, int32_t K,
        bool transA, bool transB, int32_t fixM, int32_t fixN, AscendC::tiling::TCubeTiling & tiling,
        bool f32) {
    matmul_tiling::MultiCoreMatmulTiling api(*plat);
    api.SetDim(1);
    const auto dt = f32 ? matmul_tiling::DataType::DT_FLOAT : matmul_tiling::DataType::DT_BFLOAT16;
    api.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dt, transA);
    api.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dt, transB);
    api.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    api.SetOrgShape(M, N, K);
    api.SetShape(M, N, K);
    api.EnableBias(false);
    // the L0 split is capped by the real shape: the small head sizes produce N/M below the historic 64/128
    api.SetFixSplit(fixM < M ? fixM : M, fixN < N ? fixN : N, -1);
    api.SetDoubleBuffer(true, true, false, false);
    api.SetBufferSpace(-1, -1, -1);
    if (api.GetTiling(tiling) == -1) {
        return false;
    }
    return true;
}

gdn_chunk_ws gdn_chunk_ws_make(uint32_t c, uint32_t dp) {
    const uint32_t f32 = 4, bf16 = 2;
    const uint32_t f32_cc  = c * c * f32;
    const uint32_t f32_cd  = c * dp * f32;
    const uint32_t f32_dd  = dp * dp * f32;
    const uint32_t f32_c4d = (c / 4) * dp * f32;
    const uint32_t bf_cc   = c * c * bf16;
    const uint32_t bf_cd   = c * dp * bf16;
    const uint32_t bf_c3d  = c * 3 * dp * bf16;
    const uint32_t bf_3cd  = 3 * c * dp * bf16;
    const uint32_t bf_d3d  = dp * 3 * dp * bf16;

    gdn_chunk_ws o;
    o.gkk   = 0;
    o.gqk   = o.gkk + f32_cc;        // [C,C] f32
    o.pk    = o.gqk + f32_cc;        // [C,D] f32
    o.pq    = o.pk + f32_cd;         // two [C,D] f32 output tiles
    o.u2    = o.pq + 2 * f32_cd;     // [D,D] f32
    o.q     = o.u2 + f32_dd;         // [C,3D] bf16, A [hi|lo|hi]
    o.k     = o.q + bf_c3d;          // [C,3D] bf16, A [hi|lo|hi]
    o.kb    = o.k + bf_c3d;          // [C,3D] bf16, B [hi|hi|lo]
    o.ks    = o.kb + bf_c3d;         // [3C,D] bf16, B [hi|hi|lo]
    o.m     = o.ks + bf_3cd;         // [D,3D] bf16, B [hi|hi|lo]
    o.gqkih = o.m + bf_d3d;          // [C,C] bf16, intra A hi
    o.gqkil = o.gqkih + bf_cc;       // [C,C] bf16, intra A lo
    o.dih   = o.gqkil + bf_cc;       // [C,D] bf16, intra B hi
    o.dil   = o.dih + bf_cd;         // [C,D] bf16, intra B lo
    o.ds    = o.dil + bf_cd;         // [3C,D] bf16, A [hi|lo|hi]
    o.dall  = o.ds + bf_3cd;         // [C,D] f32, solved blocks of D
    o.lf    = o.dall + f32_cd;       // [C,C] f32, full L
    o.c1    = o.lf + f32_cc;         // [C/4,D] f32
    o.qs    = o.c1 + f32_c4d;        // [C,3D] bf16, A [hi|lo|hi], q*kScaleQ*exp(c_t)
    o.end   = o.qs + bf_c3d;
    return o;
}

// Cache the Cube tilings and the vector memory layout together. Only the padded width affects them.
const gdn_chunk_host_tiling * gdn_chunk_get_tiling(uint32_t dp) {
    // the cache is shared by every context of the process, and the tiling API is not reentrant
    static std::mutex cache_mutex;
    static std::map<uint32_t, gdn_chunk_host_tiling> cache;
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto it = cache.find(dp);
    if (it != cache.end()) {
        return it->second.ok ? &it->second : nullptr;
    }
    static_assert(sizeof(AscendC::tiling::TCubeTiling) <= GDN_CHUNK_TILING_SLOT, "Cube tiling exceeds slot size");
    gdn_chunk_host_tiling out;
    auto * plat = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (!plat) {
        return nullptr;
    }
    AscendC::tiling::TCubeTiling t_gp, t_intra, t_state, t_corr;
    const int32_t c = (int32_t) GDN_CHUNK_C;
    const int32_t d = (int32_t) dp;
    // gram (C,C,3dp) and the two projections (C,dp,3dp)
    gdn_chunk_rt rt = {};
    rt.dp = dp;
    rt.ws = gdn_chunk_ws_make(c, dp);
    GGML_ASSERT(rt.ws.end <= GDN_CHUNK_WS_END);
    rt.ws_bytes = gdn_round_up(rt.ws.end, 32);

    // Each AIV holds half the state and processes half the value columns.
    const uint32_t hd = dp / 2;
    rt.ub_m   = hd * dp * 4;
    rt.ub_a   = c * hd * 4;
    rt.ub_b   = rt.ub_a;
    rt.ub_t   = rt.ub_a;
    rt.ub_g   = c * c * 4;
    rt.ub_q   = c * c / 2 * 4;
    rt.ub_hi  = c * hd * 2;
    rt.ub_lo  = rt.ub_hi;
    rt.ub_s   = 4096;
    rt.ub_acc = 16 * hd * 4;
    const uint32_t ub = rt.ub_m + rt.ub_a + rt.ub_b + rt.ub_t + rt.ub_g + rt.ub_q +
                        rt.ub_hi + rt.ub_lo + rt.ub_s + rt.ub_acc;

    out.ok = ub + 8192 <= gdn_ub_bytes() &&
             gdn_chunk_gen_tiling(plat, c, c, 3 * d, false, true, 64, 64, t_gp, false) &&
             gdn_chunk_gen_tiling(plat, c, d, c, false, false, 64, 128, t_intra, false) &&
             gdn_chunk_gen_tiling(plat, d, d, 3 * c, true, false, 128, 128, t_state, false) &&
             // 4-block solve correction: f32 operands, M = C/4
             gdn_chunk_gen_tiling(plat, c / 4, d, c, false, false, 16, 128, t_corr, true);
    if (out.ok) {
        memcpy(out.slots + 0 * GDN_CHUNK_TILING_SLOT, &t_gp, sizeof(t_gp));
        memcpy(out.slots + 1 * GDN_CHUNK_TILING_SLOT, &t_intra, sizeof(t_intra));
        memcpy(out.slots + 2 * GDN_CHUNK_TILING_SLOT, &t_state, sizeof(t_state));
        memcpy(out.slots + 3 * GDN_CHUNK_TILING_SLOT, &t_corr, sizeof(t_corr));
        memcpy(out.slots + 4 * GDN_CHUNK_TILING_SLOT, &rt, sizeof(rt));
        out.ws_bytes = rt.ws_bytes;
        out.lib_ws_bytes = plat->GetLibApiWorkSpaceSize();
    }
    it = cache.emplace(dp, out).first;
    return it->second.ok ? &it->second : nullptr;
}

// A row copy of the chunk kernel moves whole 32-byte blocks per row, so every per-row stride must be a 32-byte multiple.
bool gdn_chunk_stride_ok(const ggml_tensor * t, int dim) {
    return t->nb[0] == sizeof(float) && (t->nb[dim] % 32) == 0;
}

// The chunk kernel serves any prefill whose *features* it implements (scalar gate, one snapshot slot, no replay)
// and whose shape fits the device: the UB budget of the persistent state and the 32-byte row alignment of the
// strided copies. Every other shape, and decode, keeps the value kernel.
bool gdn_chunk_launch(ggml_backend_cann_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t s        = v->ne[0];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];
    const int64_t n_heads  = v->ne[1];
    if (q->ne[0] != s || s <= 0 || n_tokens <= 0 || n_heads <= 0 || n_seqs <= 0 || q->ne[1] <= 0) {
        return false;
    }
    // One block per (head, sequence) pair drives one AIC: the grid caps the count, and below ~16 pairs the Cube is
    // too idle for the chunk kernel to beat the value kernel at any token count (measured on 910B4).
    const uint64_t pairs = (uint64_t) n_heads * n_seqs;
    if (pairs > 1024 || pairs < 16) {
        return false;
    }
    // The tail solve skips empty row blocks, so a partial second chunk can pay off.
    const int64_t min_tokens = s == 128 ? 112 : 2 * GDN_CHUNK_C;
    if (n_tokens < min_tokens) {
        return false;
    }
    // The vector kernel is faster on 910B4 for narrow heads in this token range.
    if (n_tokens <= 1024 && (s <= 64 || (s <= 96 && pairs >= 32))) {
        return false;
    }
    // Keep the state GEMM in one Cube tile. Each AIV copies whole 32-byte blocks of BF16.
    if (s > GDN_CHUNK_MAX_DP || s % 8 != 0 || n_tokens > UINT32_MAX) {
        return false;
    }
    const gdn_chunk_host_tiling * tiling_p = gdn_chunk_get_tiling(gdn_round_up((uint32_t) s, 32));
    if (tiling_p == nullptr) {
        return false;
    }
    if (!gdn_chunk_stride_ok(q, 1) || !gdn_chunk_stride_ok(q, 2) || !gdn_chunk_stride_ok(q, 3) ||
        !gdn_chunk_stride_ok(k, 1) || !gdn_chunk_stride_ok(k, 2) || !gdn_chunk_stride_ok(k, 3) ||
        !gdn_chunk_stride_ok(v, 1) || !gdn_chunk_stride_ok(v, 2) || !gdn_chunk_stride_ok(v, 3)) {
        return false;
    }
    // g/beta: one scalar per token. The kernel copies the [C, H] gate block of a chunk in one 1-D DataCopy when the layout is the contiguous [1, H, T, B] one, which needs a 32-byte aligned sequence start; other strides fall back to per-token scalar reads.
    if (g->nb[0] != sizeof(float) || beta->nb[0] != sizeof(float) ||
        g->nb[3] % 32 != 0 || beta->nb[3] % 32 != 0 ||
        g->nb[1] > UINT32_MAX || g->nb[2] > UINT32_MAX || g->nb[3] > UINT32_MAX ||
        beta->nb[1] > UINT32_MAX || beta->nb[2] > UINT32_MAX || beta->nb[3] > UINT32_MAX) {
        return false;
    }
    // state is contiguous [s, s, H, n_seqs] (the op asserts it); the kernel walks it as rows of s
    if (state->nb[0] != sizeof(float) ||
        state->nb[1] != (size_t) s * sizeof(float) ||
        state->nb[2] != (size_t) s * s * sizeof(float) ||
        state->nb[3] != (size_t) s * s * n_heads * sizeof(float)) {
        return false;
    }
    // output: one contiguous [s*H, T*B] attention block whose rows are s*H floats, then the snapshot tail. The op
    // builds it as a 2-D [s*H, T*B + s*B] tensor, so dims 2/3 are 1 and only row contiguity is required.
    if (dst->nb[0] != sizeof(float) || dst->nb[1] != (size_t) s * n_heads * sizeof(float) ||
        dst->ne[0] != s * n_heads || dst->ne[1] < n_tokens * n_seqs ||
        dst->nb[2] != dst->nb[1] * (size_t) dst->ne[1] || dst->nb[3] != dst->nb[2]) {
        return false;
    }

    const gdn_chunk_host_tiling & tiling = *tiling_p;

    gdn_chunk_params p = {};
    p.n_heads   = (uint32_t) v->ne[1];
    p.n_k_heads = (uint32_t) q->ne[1];
    p.n_seqs    = (uint32_t) v->ne[3];
    p.s         = (uint32_t) s;
    p.n_tokens  = (uint32_t) n_tokens;
    p.n_chunks  = (p.n_tokens - 1) / GDN_CHUNK_C + 1;
    p.scale     = 1.0f / sqrtf((float) v->ne[0]);
    gdn_set_strides(p, dst);
    p.out_tok_stride = (uint32_t) (dst->nb[1] / sizeof(float));

    const uint32_t n_blocks = p.n_heads * p.n_seqs;

    ggml_cann_pool_alloc ws_alloc(ctx.pool(), (size_t) n_blocks * tiling.ws_bytes);
    ggml_cann_pool_alloc tiling_alloc(ctx.pool(), sizeof(tiling.slots));
    ggml_cann_pool_alloc sys_alloc(ctx.pool(), tiling.lib_ws_bytes > 0 ? tiling.lib_ws_bytes : 1024);

    ACL_CHECK(aclrtMemcpyAsync(tiling_alloc.get(), sizeof(tiling.slots), tiling.slots, sizeof(tiling.slots),
            ACL_MEMCPY_HOST_TO_DEVICE, ctx.stream()));

    uint64_t words[GDN_CHUNK_PARAM_WORDS] = {};
    memcpy(words, &p, sizeof(p));

    const uint32_t ret = gdn_chunk_kernel(n_blocks, 0, ctx.stream(),
            q->data, k->data, v->data, g->data, beta->data, state->data, dst->data,
            ws_alloc.get(), tiling_alloc.get(), sys_alloc.get(),
            words[0], words[1], words[2], words[3], words[4], words[5],
            words[6], words[7], words[8], words[9], words[10], words[11]);

    if (ret != 0) {
        GGML_ABORT("CANN: failed to launch gdn_chunk_kernel, ret = %u", ret);
    }
    return true;
}

#elif CANN_ARCH_310P

uint64_t gdn_ub_budget() {
    const uint64_t ub = gdn_ub_bytes();
    return ub > 16384 ? ub - 16384 : ub / 2;
}

uint32_t gdn_align8(uint32_t v) {
    return (v + 7u) & ~7u;
}

extern "C" uint32_t gdn_chunk_kernel(uint32_t numBlocks, uint32_t reserved, aclrtStream stream,
        void * q, void * k, void * v, void * g, void * beta, void * state_in,
        void * out, void * ws, void * params);

// The three Cube tilings only depend on (c, s16), so they are built once per shape with the host
// matmul tiling API. The device reads the TCubeTiling structs from the params block.
struct gdn_chunk_tiling_set {
    bool     ok = false;
    uint32_t lib_ws[3] = {};   // per-object local workspace bytes (gram, proj, out)
    uint8_t  tilings[GDN_CHUNK_TILING_BYTES] = {};
};

bool gdn_chunk_build_mm(platform_ascendc::PlatformAscendC * plat, int32_t M, int32_t N, int32_t K,
        AscendC::tiling::TCubeTiling & t, uint32_t & ws_bytes, bool fix_split) {
    using namespace matmul_tiling;
    MatmulApiTiling mm(*plat);
    mm.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16, false);
    mm.SetBType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16, true);
    mm.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT);
    mm.SetBias(false);
    mm.SetOrgShape(M, N, K);
    mm.SetShape(M, N, K);
    mm.SetBufferSpace(-1, -1, -1);
    // The original dav-m200 kernel fixed the out/state tiling to 64x64 base blocks and let the
    // library pick the gram/proj splits; keep that exact split policy (other base shapes hang).
    if (fix_split) {
        mm.SetFixSplit(64, 64, 64);
    }
    if (mm.GetTiling(t) == -1) {
        return false;
    }
    ws_bytes = (uint32_t) (2 * t.transLength);
    return ws_bytes > 0;
}

const gdn_chunk_tiling_set & gdn_chunk_get_tiling(uint32_t c, uint32_t s16) {
    static std::mutex mtx;
    static std::map<uint64_t, gdn_chunk_tiling_set> cache;
    std::lock_guard<std::mutex> lock(mtx);
    const uint64_t key = ((uint64_t) c << 32) | s16;
    auto it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }
    gdn_chunk_tiling_set t;
    platform_ascendc::PlatformAscendC * plat = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (plat != nullptr && sizeof(AscendC::tiling::TCubeTiling) <= GDN_CHUNK_TILING_SLOT) {
        AscendC::tiling::TCubeTiling gram, proj, out;
        const uint32_t max_m = c > s16 ? c : s16;
        if (gdn_chunk_build_mm(plat, (int32_t) c, (int32_t) c, (int32_t) s16, gram, t.lib_ws[0], false) &&
            gdn_chunk_build_mm(plat, (int32_t) c, (int32_t) s16, (int32_t) s16, proj, t.lib_ws[1], false) &&
            gdn_chunk_build_mm(plat, (int32_t) max_m, (int32_t) s16, (int32_t) c, out, t.lib_ws[2], true)) {
            memset(t.tilings, 0, sizeof(t.tilings));
            memcpy(t.tilings + 0 * GDN_CHUNK_TILING_SLOT, &gram, sizeof(gram));
            memcpy(t.tilings + 1 * GDN_CHUNK_TILING_SLOT, &proj, sizeof(proj));
            memcpy(t.tilings + 2 * GDN_CHUNK_TILING_SLOT, &out, sizeof(out));
            t.ok = true;
        }
    }
    return cache.emplace(key, t).first->second;
}

struct gdn_chunk_plan {
    gdn_chunk_params p = {};
    const gdn_chunk_tiling_set * tiling = nullptr;
    uint64_t out_rows = 0;
};

// Layer the per-pair workspace out of the real (c, s16) operand sizes and hand the byte offsets to
// the kernel.
void gdn_chunk_layout_ws(gdn_chunk_params & p) {
    const uint64_t c = p.c;
    const uint64_t s16 = p.s16;
    uint64_t off = 0;
    auto add = [&](uint32_t op, uint64_t bytes) {
        p.ws_off[op] = (uint32_t) off;
        off += (bytes + 31u) & ~31ull;
    };
    add(GDN_C_WS_K_HI, c * s16 * 2);
    add(GDN_C_WS_K_LO, c * s16 * 2);
    add(GDN_C_WS_Q_HI, c * s16 * 2);
    add(GDN_C_WS_Q_LO, c * s16 * 2);
    add(GDN_C_WS_M_HI, s16 * s16 * 2);
    add(GDN_C_WS_M_LO, s16 * s16 * 2);
    add(GDN_C_WS_KT_HI, s16 * c * 2);
    add(GDN_C_WS_KT_LO, s16 * c * 2);
    add(GDN_C_WS_GQK_HI, c * c * 2);
    add(GDN_C_WS_GQK_LO, c * c * 2);
    add(GDN_C_WS_D_HI, s16 * c * 2);
    add(GDN_C_WS_D_LO, s16 * c * 2);
    add(GDN_C_WS_GKK, c * c * 4);
    add(GDN_C_WS_GQK, c * c * 4);
    add(GDN_C_WS_PK, c * s16 * 4);
    add(GDN_C_WS_PQ, c * s16 * 4);
    add(GDN_C_WS_OUTI, c * s16 * 4);
    add(GDN_C_WS_U2, s16 * s16 * 4);
    add(GDN_C_WS_MF32, s16 * s16 * 4);
    p.ws_end = (uint32_t) ((off + 31u) & ~31ull);
}

bool gdn_chunk_plan_shape(const ggml_tensor * dst, gdn_chunk_plan & plan) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * v     = dst->src[2];

    const int64_t s      = v->ne[0];
    const int64_t h      = v->ne[1];
    const int64_t hk     = q->ne[1];
    const int64_t T      = v->ne[2];
    const int64_t B      = v->ne[3];

    const uint64_t pairs = (uint64_t) h * B;
    if (pairs == 0 || pairs > 0xffffffffull) {
        return false;
    }
    // The dav-m200 Matmul is only reliable for the proven 64/128-wide shape families, so the
    // operands are padded up to a multiple of 64 (64 or 128). Larger head sizes keep the vector
    // kernel, which is correct for every shape.
    if (s < 1 || s > 128) {
        return false;
    }
    const uint32_t s16 = s <= 64 ? 64u : 128u;

    const uint64_t budget = gdn_ub_budget();
    for (uint32_t c : { 64u, 32u, 16u }) {
        const gdn_chunk_tiling_set & t = gdn_chunk_get_tiling(c, s16);
        if (!t.ok) {
            continue;
        }
        gdn_chunk_params p = {};
        p.c        = c;
        p.s        = (uint32_t) s;
        p.s16      = s16;
        p.h        = (uint32_t) h;
        p.hk       = (uint32_t) hk;
        p.n_tokens = (uint32_t) T;
        p.n_seqs   = (uint32_t) B;
        p.n_chunks = (uint32_t) ((T + c - 1) / c);
        p.pairs    = (uint32_t) pairs;
        p.scale    = 1.0f / sqrtf((float) s);
        gdn_set_strides(p, dst);

        const uint64_t attn_rows = pairs * T;
        p.out_row_stride = gdn_align8(p.s);
        if (attn_rows > UINT32_MAX / p.out_row_stride || pairs * s > UINT32_MAX) {
            return false;
        }
        p.attn_rows = (uint32_t) attn_rows;
        p.state_padded = p.out_row_stride != p.s;
        p.state_base = (uint32_t) (attn_rows * p.out_row_stride);

        gdn_chunk_layout_ws(p);

        // Matmul workspaces must start on a 512-byte boundary on dav-m200.
        auto pad512 = [](uint64_t v) { return (uint32_t) ((v + 511u) & ~511ull); };
        p.ub_d     = c * s16 * sizeof(float);
        p.ub_cc    = c * c * sizeof(float);
        p.ub_f     = 32 * s16 * sizeof(float);  // 32 rows or a 4096-half split slice
        p.ub_t     = 4096 * sizeof(float);      // split scratch, mask or transpose
        p.ub_s     = pad512((24 * c + 2 * s16 + 64) * sizeof(float));
        p.mws_gram = pad512(t.lib_ws[0]);
        p.mws_proj = pad512(t.lib_ws[1]);
        p.mws_out  = pad512(t.lib_ws[2]);
        const uint64_t total = (uint64_t) p.ub_d + p.ub_cc + p.ub_f + p.ub_t + p.ub_s +
                               p.mws_gram + p.mws_proj + p.mws_out;
        if (total > budget) {
            continue;
        }

        plan.p          = p;
        plan.tiling     = &t;
        plan.out_rows   = attn_rows + pairs * s;
        return true;
    }
    return false;
}

// Attention and state rows share the same pitch. Compact only the slots written by this launch.
void gdn_compact_output(ggml_backend_cann_context & ctx, ggml_tensor * dst, void * src, uint64_t rows) {
    const size_t width = dst->src[2]->ne[0] * sizeof(float);
    const size_t pitch = gdn_align8(dst->src[2]->ne[0]) * sizeof(float);
    ACL_CHECK(aclrtMemcpy2dAsync(dst->data, width, src, pitch, width, rows, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx.stream()));
}

bool gdn_chunk_launch(ggml_backend_cann_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t s = v->ne[0];
    const int64_t tokens = v->ne[2];
    if (s < 1 || s > 128 || tokens < 64 || v->ne[1] <= 0 || v->ne[3] <= 0) {
        return false;
    }
    // Four pairs pay off on 310P3 with 128-wide heads and one or at least two full chunks.
    const uint64_t min_pairs = s == 128 && (tokens == 64 || tokens >= 128) ? 4 : 8;
    if ((uint64_t) v->ne[1] * v->ne[3] < min_pairs) {
        return false;
    }
    if (!ggml_is_contiguous(g) || !ggml_is_contiguous(beta) || !ggml_is_contiguous(state) ||
        !ggml_is_contiguous(dst)) {
        return false;
    }
    // 32-bit stride/offset limits of the kernel
    const ggml_tensor * srcs[4] = { q, k, v, state };
    for (int i = 0; i < 4; ++i) {
        if (ggml_nelements(srcs[i]) > (int64_t) UINT32_MAX) {
            return false;
        }
        for (int d = 1; d < 4; ++d) {
            if (srcs[i]->nb[d] / sizeof(float) > (int64_t) UINT32_MAX) {
                return false;
            }
        }
    }
    // dense rows of the state are required (the kernel walks [s, s] per head)
    if (state->nb[1] != (size_t) s * sizeof(float) ||
        state->nb[2] != (size_t) s * s * sizeof(float)) {
        return false;
    }
    if (dst->nb[0] != sizeof(float) || dst->nb[1] != (size_t) s * v->ne[1] * sizeof(float)) {
        return false;
    }
    if (s * v->ne[1] * v->ne[2] * v->ne[3] > (int64_t) UINT32_MAX ||
        s * s * v->ne[1] * v->ne[3] > (int64_t) UINT32_MAX) {
        return false;
    }

    gdn_chunk_plan plan;
    if (!gdn_chunk_plan_shape(dst, plan)) {
        return false;
    }
    const gdn_chunk_params & p = plan.p;

    // params block: struct + three TCubeTilings
    ggml_cann_pool_alloc par_alloc(ctx.pool(), GDN_CHUNK_PARAM_BYTES + GDN_CHUNK_TILING_BYTES);
    GGML_ASSERT(par_alloc.get() != nullptr);
    {
        std::vector<uint8_t> host(GDN_CHUNK_PARAM_BYTES + GDN_CHUNK_TILING_BYTES, 0);
        memcpy(host.data(), &p, sizeof(p));
        memcpy(host.data() + GDN_CHUNK_PARAM_BYTES, plan.tiling->tilings, GDN_CHUNK_TILING_BYTES);
        ACL_CHECK(aclrtMemcpyAsync(par_alloc.get(), host.size(), host.data(), host.size(),
                ACL_MEMCPY_HOST_TO_DEVICE, ctx.stream()));
    }

    ggml_cann_pool_alloc ws_alloc(ctx.pool(), (size_t) p.pairs * p.ws_end);
    GGML_ASSERT(ws_alloc.get() != nullptr);

    ggml_cann_pool_alloc out_alloc(ctx.pool());
    void * out_ptr = dst->data;
    if (p.out_row_stride != p.s) {
        const size_t bytes = (size_t) plan.out_rows * p.out_row_stride * sizeof(float) + 512;
        out_ptr = out_alloc.alloc(bytes);
        GGML_ASSERT(out_ptr != nullptr);
    }

    const uint32_t ret = gdn_chunk_kernel(p.pairs, 0, ctx.stream(),
            q->data, k->data, v->data, g->data, beta->data, state->data,
            out_ptr, ws_alloc.get(), par_alloc.get());
    if (ret != 0) {
        GGML_ABORT("CANN: failed to launch gdn_chunk_kernel, ret = %u", ret);
    }

    if (out_ptr != dst->data) {
        gdn_compact_output(ctx, dst, out_ptr, plan.out_rows);
    }
    return true;
}

// Tiling of the vector kernel: rows_per/chunk_rows and every UB buffer size, computed from the real
// shapes. Returns false when no row split fits the UB; the support check calls it so that a launch
// never reaches the abort below.
static bool gdn_vec_tiling(uint32_t s, uint32_t s_pad, uint32_t pairs, uint32_t n_tok_all,
        int32_t cores, uint64_t ub_budget, gdn_kernel_params & p, uint64_t & ub_used) {
    const uint32_t max_split = s >= 8 ? s / 8u : 1u;   // rows_per stays a multiple of 8

    uint32_t row_split = 1;
    // The rows of a pair are independent: split them over more blocks when there are fewer pairs
    // than vector cores and enough per-token work. Splitting duplicates the small row loads, so
    // decode (one token) is dominated by the state copy and runs better unsplit.
    if (n_tok_all >= 8 && pairs > 0 && pairs < (uint64_t) cores) {
        const uint32_t want = (uint32_t) cores / pairs;
        for (uint32_t d = 1; d <= want && d <= max_split; ++d) {
            if (max_split % d == 0) {
                row_split = d;
            }
        }
    }

    auto plan_buffers = [&](uint32_t rp, uint32_t cr, uint32_t cpad) {
        p.bytes_state      = rp * s_pad * sizeof(float);
        p.bytes_prod       = cr * s_pad * sizeof(float);
        p.bytes_expg       = s_pad * sizeof(float);
        p.bytes_g8         = 8 * sizeof(float);
        p.bytes_expg8      = 8 * sizeof(float);
        // Keep the delta tile at its tuned UB offset.
        p.bytes_sums       = 2 * cpad * sizeof(float);
        p.bytes_delta8     = cpad * 8 * sizeof(float);
        p.bytes_que_k      = s_pad * sizeof(float);
        p.bytes_que_g      = s_pad * sizeof(float);
        p.bytes_que_q      = s_pad * sizeof(float);
        p.bytes_que_v      = rp * sizeof(float);
        p.bytes_que_out    = cpad * sizeof(float);
        uint64_t total = (uint64_t) p.bytes_state + p.bytes_prod + p.bytes_expg + p.bytes_g8 +
            p.bytes_expg8 + p.bytes_sums + p.bytes_delta8 +
            2 * ((uint64_t) p.bytes_que_k + p.bytes_que_g + p.bytes_que_q + p.bytes_que_v +
                 p.bytes_que_out);
        return total;
    };

    for (;;) {
        uint32_t rows_per = row_split == 1 ? s : gdn_align8((s + row_split - 1) / row_split);
        if (rows_per > s) {
            rows_per = s;
        }

        // A chunk of whole 8-row groups keeps every output store a whole 32B block.
        uint32_t cr = rows_per;
        const uint32_t cap_rows = s_pad > 64 ? 32u : 64u;
        if (cr > cap_rows) {
            cr = cap_rows;
        }
        const uint32_t prod_cap = (uint32_t) ((96u * 1024u) / (s_pad * sizeof(float)));
        if (cr > prod_cap) {
            cr = prod_cap > 0 ? prod_cap : 1u;
        }
        if (cr >= 8) {
            cr &= ~7u;
        }
        if (cr > rows_per) {
            cr = rows_per;
        }
        const uint32_t chunk_pad = gdn_align8(cr);

        ub_used = plan_buffers(rows_per, cr, chunk_pad);
        if (ub_used <= ub_budget) {
            p.row_split  = row_split;
            p.rows_per   = rows_per;
            p.chunk_rows = cr;
            return true;
        }
        if (row_split >= max_split) {
            return false;
        }
        ++row_split;
    }
}

static bool gdn_vec_fits(uint32_t s, uint32_t h, uint32_t n_seqs, uint32_t n_tokens,
        uint32_t n_pend) {
    const uint64_t ub_budget = gdn_ub_budget();
    gdn_kernel_params p = {};
    uint64_t ub_used = 0;
    // the core count only picks the starting split; the search reaches the same minimum footprint
    return gdn_vec_tiling(s, gdn_align8(s), h * n_seqs, n_tokens + n_pend, 1, ub_budget, p, ub_used);
}

#endif

} // namespace

void ggml_cann_gated_delta_net(ggml_backend_cann_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const ggml_tensor * pend_k  = dst->src[6];
    const ggml_tensor * pend_v  = dst->src[7];
    const ggml_tensor * pend_gb = dst->src[8];
    const ggml_tensor * n_rep   = dst->src[9];

    GGML_ASSERT(q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F32 && v->type == GGML_TYPE_F32);
    GGML_ASSERT(g->type == GGML_TYPE_F32 && beta->type == GGML_TYPE_F32 && state->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const uint32_t k_snap = (uint32_t) ggml_get_op_params_i32(dst, 0);
    if (gdn_chunk_enabled() && !pend_k && !n_rep && k_snap == 1 && g->ne[0] == 1 && gdn_chunk_launch(ctx, dst)) {
        return;
    }

    gdn_kernel_params p = {};

    p.s        = (uint32_t) v->ne[0];
    p.h        = (uint32_t) v->ne[1];
    p.hk       = (uint32_t) q->ne[1];
    p.n_tokens = (uint32_t) v->ne[2];
    p.n_seqs   = (uint32_t) v->ne[3];
    p.g0       = (uint32_t) g->ne[0];
    p.k_snap   = k_snap;
    const int32_t n_pend = pend_k != nullptr ? ggml_get_op_params_i32(dst, 1) : 0;
    p.n_pend   = n_pend > 0 ? (uint32_t) n_pend : 0;
    p.keep     = (pend_k != nullptr && ggml_get_op_params_i32(dst, 2) != 0) ? 1 : 0;
    p.scale    = 1.0f / sqrtf((float) p.s);

    gdn_set_strides(p, dst);
    gdn_set_pending_strides(p, dst);

    void * out_ptr = dst->data;
    const uint32_t pairs = p.h * p.n_seqs;
    const uint32_t cores = ggml_cann_core_count(ctx.device, ACL_DEV_ATTR_VECTOR_CORE_NUM, 1);
    const uint32_t tokens = p.n_tokens + p.n_pend;
#if CANN_ARCH_910B
    GGML_ASSERT(gdn_vec_tiling(p.s, pairs, tokens, cores, gdn_ub_bytes(), p));
    const uint32_t n_launch = pairs * p.row_split;
#else
    p.s_pad = gdn_align8(p.s);
    const uint64_t attn_rows = (uint64_t) pairs * p.n_tokens;
    const uint64_t slot_rows = (uint64_t) pairs * p.s;
    const uint64_t out_rows = attn_rows + std::min(p.n_tokens, k_snap) * slot_rows;
    GGML_ASSERT(out_rows <= UINT32_MAX);
    p.attn_rows = (uint32_t) attn_rows;
    p.state_slot_rows = (uint32_t) slot_rows;

    const uint64_t ub_budget  = gdn_ub_budget();

    uint64_t ub_used = 0;
    if (!gdn_vec_tiling(p.s, p.s_pad, pairs, tokens, cores, ub_budget, p, ub_used)) {
        GGML_ABORT("CANN: gdn vector kernel tiling does not fit the UB (%llu > %llu bytes)",
                (unsigned long long) ub_used, (unsigned long long) ub_budget);
    }

    // Padded output workspace: the kernel writes rows of s_pad, the host compacts them into dst.
    ggml_cann_pool_alloc out_alloc(ctx.pool());
    if (p.s_pad != p.s) {
        const size_t bytes = (size_t) out_rows * p.s_pad * sizeof(float) + 512;
        out_ptr = out_alloc.alloc(bytes);
        GGML_ASSERT(out_ptr != nullptr);
    }

    const uint32_t n_blocks = pairs * p.row_split;

    // Cap the launch at one block per core when four or more waves would repeat Init.
    const int32_t  ai_cores  = ggml_cann_core_count(ctx.device, ACL_DEV_ATTR_AICORE_CORE_NUM, 8);
    const uint32_t n_launch  = n_blocks > (uint32_t) (3 * ai_cores) ? (uint32_t) ai_cores : n_blocks;
    p.multi_pair = n_launch < n_blocks ? 1u : 0u;
#endif

    uint64_t words[GDN_KERNEL_PARAM_WORDS] = {};
    memcpy(words, &p, sizeof(p));

    const uint32_t ret = gdn_kernel(
            n_launch, 0, ctx.stream(),
            q->data, k->data, v->data, g->data, beta->data, state->data,
            pend_k  != nullptr ? pend_k->data  : nullptr,
            pend_v  != nullptr ? pend_v->data  : nullptr,
            pend_gb != nullptr ? pend_gb->data : nullptr,
            n_rep   != nullptr ? n_rep->data   : nullptr,
            out_ptr,
            words[0], words[1], words[2], words[3], words[4], words[5],
            words[6], words[7], words[8], words[9], words[10], words[11],
            words[12], words[13], words[14], words[15], words[16], words[17], words[18],
            words[19], words[20], words[21], words[22], words[23], words[24], words[25], words[26]);

    if (ret != 0) {
        GGML_ABORT("CANN: failed to launch gdn_kernel, ret = %u", ret);
    }

#if CANN_ARCH_310P
    if (out_ptr != dst->data) {
        gdn_compact_output(ctx, dst, out_ptr, out_rows);
    }
#endif
}

bool ggml_cann_gdn_supported(const ggml_tensor * op) {
    const ggml_tensor * q     = op->src[0];
    const ggml_tensor * k     = op->src[1];
    const ggml_tensor * v     = op->src[2];
    const ggml_tensor * g     = op->src[3];
    const ggml_tensor * beta  = op->src[4];
    const ggml_tensor * state = op->src[5];

    if (op->type != GGML_TYPE_F32) {
        return false;
    }
    if (q == nullptr || k == nullptr || v == nullptr || g == nullptr || beta == nullptr ||
        state == nullptr) {
        return false;
    }
    const ggml_tensor * srcs[6] = { q, k, v, g, beta, state };
    for (int i = 0; i < 6; ++i) {
        if (srcs[i]->type != GGML_TYPE_F32) {
            return false;
        }
    }
    // the kernel carries the element strides as 32-bit words
    const auto strides32 = [](const ggml_tensor * t) {
        for (int d = 1; d < 4; ++d) {
            if (t->nb[d] / sizeof(float) > (size_t) UINT32_MAX) {
                return false;
            }
        }
        return true;
    };
    for (int i = 0; i < 6; ++i) {
#if CANN_ARCH_310P
        if (ggml_nelements(srcs[i]) > (int64_t) UINT32_MAX) {
            return false;
        }
#endif
        if (!strides32(srcs[i])) {
            return false;
        }
    }
    if (!ggml_is_contiguous_rows(q) || !ggml_is_contiguous_rows(k) ||
        !ggml_is_contiguous_rows(v)) {
        return false;
    }
    if (!ggml_is_contiguous(g) || !ggml_is_contiguous(beta) || !ggml_is_contiguous(state)) {
        return false;
    }

    const int64_t s = v->ne[0];
#if CANN_ARCH_310P
    // The vector repeat stride is 8 bits in units of 8 floats.
    if (s < 1 || s > 2040) {
        return false;
    }
#else
    if (s <= 0 || s > (int64_t) UINT32_MAX) {
        return false;
    }
#endif
    if (q->ne[0] != s || k->ne[0] != s) {
        return false;
    }
#if CANN_ARCH_310P
    if (s * v->ne[1] * v->ne[2] * v->ne[3] > (int64_t) UINT32_MAX) {
        return false;   // attention element offset
    }
    if (s * s * v->ne[1] * v->ne[3] > (int64_t) UINT32_MAX) {
        return false;   // state slot stride
    }
    // a shape whose vector tiling cannot fit the UB must fall back, not abort at launch
    const uint32_t pending_tokens = op->src[6] != nullptr ? (uint32_t) ggml_get_op_params_i32(op, 1) : 0u;
    if (!gdn_vec_fits((uint32_t) s, (uint32_t) v->ne[1], (uint32_t) v->ne[3],
            (uint32_t) v->ne[2], pending_tokens)) {
        return false;
    }
#endif
    // the kernel indexes q and k with hk from q and loops the tokens of v, so neither may be broadcast
    if (q->ne[3] != v->ne[3] || k->ne[3] != v->ne[3] || q->ne[2] != v->ne[2] || k->ne[2] != v->ne[2]) {
        return false;
    }
    if (q->ne[1] == 0 || k->ne[1] != q->ne[1] || v->ne[1] % q->ne[1] != 0) {
        return false;
    }
    if (g->ne[0] != 1 && g->ne[0] != s) {
        return false;
    }
    if (beta->ne[0] != 1) {
        return false;
    }
    // the kernel walks g and beta with the head/token/seq indices of v, and the state as [s, s, h, n_seqs]
    if (g->ne[1] != v->ne[1] || g->ne[2] != v->ne[2] || g->ne[3] != v->ne[3] ||
        beta->ne[1] != v->ne[1] || beta->ne[2] != v->ne[2] || beta->ne[3] != v->ne[3]) {
        return false;
    }
    if (state->ne[0] != s || state->ne[1] != s || state->ne[2] != v->ne[1] || state->ne[3] != v->ne[3]) {
        return false;
    }
    if (ggml_get_op_params_i32(op, 0) < 1) {
        return false;
    }

    // replay of pending tokens
    if (op->src[6] != nullptr) {
        if (op->src[7] == nullptr || op->src[8] == nullptr || op->src[9] == nullptr) {
            return false;
        }
        if (op->src[6]->type != GGML_TYPE_F32 || op->src[7]->type != GGML_TYPE_F32 ||
            op->src[8]->type != GGML_TYPE_F32 || op->src[9]->type != GGML_TYPE_I32) {
            return false;
        }
        if (!strides32(op->src[6]) || !strides32(op->src[7]) || !strides32(op->src[8])) {
            return false;
        }
        if (!ggml_is_contiguous(op->src[9])) {
            return false;
        }
        const ggml_tensor * pk    = op->src[6];
        const ggml_tensor * pv    = op->src[7];
        const ggml_tensor * pgb   = op->src[8];
        const int64_t       n_pend = ggml_get_op_params_i32(op, 1);
        if (n_pend < 0 || op->src[9]->ne[0] < v->ne[3]) {
            return false;
        }
        if (pk->nb[0] != sizeof(float) || pv->nb[0] != sizeof(float) || pgb->nb[0] != sizeof(float)) {
            return false;
        }
        if (pk->ne[1] != q->ne[1] || pk->ne[2] < n_pend || pk->ne[3] != v->ne[3]) {
            return false;
        }
        if (pv->ne[1] != v->ne[1] || pv->ne[2] < n_pend || pv->ne[3] != v->ne[3]) {
            return false;
        }
        if (pgb->ne[0] != g->ne[0] || pgb->ne[1] != v->ne[1] || pgb->ne[2] < 2 * n_pend ||
            pgb->ne[3] != v->ne[3]) {
            return false;
        }
    }
#if CANN_ARCH_910B
    // A shape that no UB plan fits must fall back to the CPU backend instead of aborting the launch.
    const uint64_t ub_bytes = gdn_ub_bytes();
    gdn_kernel_params p = {};
    if (ub_bytes > 0 && !gdn_vec_tiling((uint32_t) s, 1, 0, 1, ub_bytes, p)) {
        return false;
    }
#endif
    return true;
}

#endif // GGML_CANN_CUSTOM_KERNELS
