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

#if CANN_ARCH_910B

#include "cann_utils.h"
#include "kernels/gdn/gdn_kernel.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>

#include "kernels/gdn/gdn_chunk_kernel.h"


#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

namespace {

// UB capacity of the device: the bound the vector kernel tiling plan fits itself into
uint64_t gdn_ub_bytes() {
    platform_ascendc::PlatformAscendC * plat = platform_ascendc::PlatformAscendCManager::GetInstance();
    uint64_t ub = 0;
    if (plat != nullptr) {
        plat->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    }
    return ub;
}

// Host tiling of the vector kernel: every row split, tile row count and UB buffer byte size the kernel
// uses is derived from the actual head size and the device UB capacity, so the device code carries no
// shape constant. The same plan answers whether a shape fits the UB at all, which is what the operator
// support check asks when it has to decide between the CANN and the CPU backend.
struct gdn_vec_plan {
    bool     ok = false;
    uint32_t s_pad = 0;       // s rounded up to 8 floats: the width of every UB row
    uint32_t row_split = 0;   // blocks that split the s state rows of one (head, sequence) pair
    uint32_t rows_per = 0;    // state rows owned by one block
    uint32_t chunk_rows = 0;  // state rows of one vector pass
    uint32_t queue_depth = 0; // load buffers per queue (2, or 1 when the UB cannot hold two)

    uint32_t ub_state = 0, ub_prod = 0, ub_expg = 0, ub_sums = 0, ub_part = 0, ub_delta8 = 0;
    uint32_t ub_reduce = 0;
    uint32_t ub_qk = 0, ub_qv = 0, ub_qg = 0, ub_qq = 0, ub_qout = 0;
};

uint32_t gdn_round_up(uint32_t v, uint32_t align) {
    return (v + align - 1) / align * align;
}

// s: head size of q/k/v. pairs: number of (head, sequence) pairs of the launch, only used to keep the
// historic row split (more blocks when the pairs alone cannot fill the cores).
// tokens: total token count, ditto. cores: vector core count, ditto. ub_bytes: UB capacity of the device.
// The returned plan is ok when all buffers fit; the historic shapes are reproduced bit for bit.
gdn_vec_plan gdn_vec_plan_make(uint32_t s, uint32_t pairs, uint32_t tokens,
                               uint32_t cores, uint64_t ub_bytes) {
    gdn_vec_plan plan;
    // the padding and the buffer sizes below run in 32 bits: a head size whose padded row or state
    // block does not fit them reports no plan, and the op keeps the CPU backend
    if (s == 0 || s > UINT32_MAX - 7u || ub_bytes == 0) {
        return plan;
    }
    plan.s_pad = gdn_round_up(s, 8);
    if ((uint64_t) plan.s_pad * s > (uint64_t) UINT32_MAX / 4u) {
        return plan;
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
                gdn_vec_plan p;
                p.s_pad       = plan.s_pad;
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
                    p.ok = true;
                    return p;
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
    return plan;
}

} // namespace

// AscendC launch stub: block count, reserved slot, stream, then the kernel arguments. The parameter block is passed as scalars so gcc-built host code can call it.
extern "C" uint32_t gdn_kernel(uint32_t numBlocks, uint32_t reserved, aclrtStream stream,
        void * q, void * k, void * v, void * g, void * beta, void * state,
        void * pend_k, void * pend_v, void * pend_gb, void * n_rep, void * dst,
        void * state_out, void * fused_in,
        uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3, uint64_t p4, uint64_t p5,
        uint64_t p6, uint64_t p7, uint64_t p8, uint64_t p9, uint64_t p10, uint64_t p11,
        uint64_t p12, uint64_t p13, uint64_t p14, uint64_t p15, uint64_t p16, uint64_t p17,
        uint64_t p18, uint64_t p19, uint64_t p20, uint64_t p21, uint64_t p22, uint64_t p23,
        uint64_t p24, uint64_t p25, uint64_t p26);


namespace {

// Chunked prefill kernel (kernels/gdn/gdn_chunk_kernel.cpp): one block per (head, sequence), 64-token chunks, any head size up to GDN_CHUNK_MAX_DP, any token count (the tail chunk is masked), scalar gate (kda=0), one snapshot slot, no replay. Only the 910B branch compiles there, and every other shape keeps the value kernel below. The shape and budget constants come from the kernel header.

// AscendC launch stub of the chunk kernel, same convention as gdn_kernel above.
extern "C" uint32_t gdn_chunk_kernel(uint32_t numBlocks, uint32_t reserved, aclrtStream stream,
        void * q, void * k, void * v, void * g, void * beta, void * state, void * dst,
        void * ws, void * tiling, void * sys_ws,
        uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3, uint64_t w4, uint64_t w5,
        uint64_t w6, uint64_t w7, uint64_t w8, uint64_t w9, uint64_t w10, uint64_t w11);

struct gdn_chunk_host_tiling {
    uint8_t slots[5 * GDN_CHUNK_TILING_SLOT];   // four TCubeTilings + the gdn_chunk_rt plan slot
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

// The four cube tilings are a function of the padded head size only, so they are generated once per process and
// cached per dp. A shape whose real dims the tiling API cannot handle reports no tiling and keeps the value kernel.
const gdn_chunk_host_tiling * gdn_chunk_get_tiling(uint32_t dp) {
    // the cache is shared by every context of the process, and the tiling API is not reentrant
    static std::mutex cache_mutex;
    static std::map<uint32_t, gdn_chunk_host_tiling> cache;
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto it = cache.find(dp);
    if (it != cache.end()) {
        return it->second.ok ? &it->second : nullptr;
    }
    gdn_chunk_host_tiling out;
    auto * plat = platform_ascendc::PlatformAscendCManager::GetInstance();
    AscendC::tiling::TCubeTiling t_gp, t_intra, t_state, t_corr;
    const int32_t c = (int32_t) GDN_CHUNK_C;
    const int32_t d = (int32_t) dp;
    // gram (C,C,3dp) and the two projections (C,dp,3dp)
    out.ok = gdn_chunk_gen_tiling(plat, c, c, 3 * d, false, true, 64, 64, t_gp, false) &&
             gdn_chunk_gen_tiling(plat, c, d, c, false, false, 64, 128, t_intra, false) &&
             gdn_chunk_gen_tiling(plat, d, d, 3 * c, true, false, 128, 128, t_state, false) &&
             // 4-block solve correction: f32 operands, M = C/4
             gdn_chunk_gen_tiling(plat, c / 4, d, c, false, false, 16, 128, t_corr, true);
    if (out.ok) {
        memcpy(out.slots + 0 * GDN_CHUNK_TILING_SLOT, &t_gp, sizeof(t_gp));
        memcpy(out.slots + 1 * GDN_CHUNK_TILING_SLOT, &t_intra, sizeof(t_intra));
        memcpy(out.slots + 2 * GDN_CHUNK_TILING_SLOT, &t_state, sizeof(t_state));
        memcpy(out.slots + 3 * GDN_CHUNK_TILING_SLOT, &t_corr, sizeof(t_corr));
        out.lib_ws_bytes = plat->GetLibApiWorkSpaceSize();
    }
    it = cache.emplace(dp, out).first;
    return it->second.ok ? &it->second : nullptr;
}

// Layout helpers of the chunk kernel, host side only: the workspace offsets and the UB budget are a
// function of (c, dp) and are shipped to the device in gdn_chunk_rt.
uint32_t gdn_chunk_round_up(uint32_t v, uint32_t m) {
    return ((v + m - 1) / m) * m;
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
    o.gqk   = o.gkk + 2 * f32_cc;    // [C,C] f32, 2x slot
    o.pk    = o.gqk + 2 * f32_cc;    // [C,D] f32
    o.pq    = o.pk + f32_cd;         // [C,D] f32, O scratch parity 0
    o.oint  = o.pq + f32_cd;         // [C,D] f32, O scratch parity 1
    o.u2    = o.oint + f32_cd;       // [D,D] f32
    o.q     = o.u2 + f32_dd;         // [C,3D] bf16, A [hi|lo|hi]
    o.k     = o.q + bf_c3d;          // [C,3D] bf16, A [hi|lo|hi]
    o.kb    = o.k + bf_c3d;          // [C,3D] bf16, B [hi|hi|lo]
    o.ks    = o.kb + bf_c3d;         // [3C,D] bf16, B [hi|hi|lo]
    o.m     = o.ks + bf_3cd;         // [D,3D] bf16, B [hi|hi|lo]
    o.di    = o.m + bf_d3d;          // intra operands, separate hi/lo
    o.gqkih = o.di;                  // [C,C] bf16, intra A hi
    o.gqkil = o.gqkih + bf_cc;       // [C,C] bf16, intra A lo
    o.dih   = o.gqkil + bf_cc;       // [C,D] bf16, intra B hi
    o.dil   = o.dih + bf_cd;         // [C,D] bf16, intra B lo
    o.ds    = o.dil + bf_cd;         // [3C,D] bf16, A [hi|lo|hi]
    o.dall  = o.ds + bf_3cd;         // [C,D] f32, 2x slot, solved blocks of D
    o.lf    = o.dall + 2 * f32_cd;   // [C,C] f32, full L
    o.c1    = o.lf + f32_cc;         // [C/4,D] f32, 2x slot
    o.qs    = o.c1 + 2 * f32_c4d;    // [C,3D] bf16, A [hi|lo|hi], q*kScaleQ*exp(c_t)
    o.end   = o.qs + bf_c3d;
    return o;
}

// UB budget of the vector side, one AIV, in bytes. The state tile is the O(dp^2) term; it sets the
// largest head size the chunk kernel can carry in UB.
struct gdn_chunk_ub {
    uint32_t m, a, b, t, g, q, hi, lo, s, acc, total;
};

gdn_chunk_ub gdn_chunk_ub_make(uint32_t c, uint32_t dp) {
    const uint32_t hd = dp / 2;   // value columns per AIV
    gdn_chunk_ub u;
    u.m   = hd * dp * 4;          // persistent f32 state, its half
    u.a   = c * hd * 4;
    u.b   = u.a;
    u.t   = u.a;
    u.g   = c * c * 4;            // full L / masked Gqk
    u.q   = c * c / 2 * 4;        // masked Gqk rows of this AIV
    u.hi  = c * hd * 2;
    u.lo  = u.hi;
    u.s   = 4096;                 // scalar area (C-only)
    u.acc = 16 * hd * 4;          // solve accumulators
    u.total = u.m + u.a + u.b + u.t + u.g + u.q + u.hi + u.lo + u.s + u.acc;
    return u;
}

// Shape plan of one chunk-kernel launch.
// The kernel works on dp = round_up(s, 32) and masks everything beyond the real s, so the only shape-derived limits are the Cube tile width (dp <= GDN_CHUNK_MAX_DP), the UB budget (the persistent state tile is dp^2/2 floats per AIV) and the 32-byte alignment of the strided row copies (s % 8 == 0 keeps every op tensor row, state block and output row aligned).
// Shapes outside those limits keep the value kernel.
//
// The 32 (not 16) comes from the bf16 operand copies: a DataCopy blockLen/stride is counted in 32-byte blocks, and the per-AIV value width h_d*2 = dp bytes must be a whole number of them, i.e. dp % 32 == 0.
// The f32 copies only need dp % 16 == 0, so the bf16 side is the binding constraint.
struct gdn_chunk_plan {
    bool         ok = false;
    uint32_t     dp = 0;
    uint32_t     n_chunks = 0;
    gdn_chunk_rt rt = {};
    gdn_chunk_ws ws = {};
};

gdn_chunk_plan gdn_chunk_plan_make(int64_t s, int64_t n_tokens) {
    gdn_chunk_plan pl;
    // dp = round_up(s, 32) runs in 32 bits, so bound s before the pad can wrap; a shape outside
    // every limit falls back to the value kernel through the empty plan
    if (s <= 0 || n_tokens <= 0 || (s % 8) != 0 || s > (int64_t) UINT32_MAX - 32 ||
        n_tokens > (int64_t) UINT32_MAX) {
        return pl;
    }
    const uint32_t dp = gdn_chunk_round_up((uint32_t) s, 32);
    // One Cube tile wide: dp <= 128 keeps every GEMM of the kernel inside a single baseM x baseN tile.
    // The state update is the only [dp,dp] GEMM and the only one with a transposed A operand; above one tile (dp > 128, i.e. s > 128) its M tail rows are computed wrongly (nondeterministic, 1e-2 .. 1e-1 NMSE on 910B4 / CANN 9.2.3) and a launch with a tail chunk can hang.
    // Forcing that GEMM to a single tile (SetFixSplit(dp,dp,-1)) repairs the state but degrades the other three Matmul objects, which share the same L1/L0 budget, and single-buffering L0C does not help either; UB pressure was ruled out (padding the dp=128 plan by 50 KB of UB leaves it exact).
    // Larger head sizes therefore keep the value kernel, which is correct for any s.
    if (dp > GDN_CHUNK_MAX_DP) {
        return pl;
    }
    const gdn_chunk_ub ub = gdn_chunk_ub_make(GDN_CHUNK_C, dp);
    const uint64_t budget = gdn_ub_bytes();
    if (budget <= 8192 || (uint64_t) ub.total > budget - 8192) {
        return pl;
    }
    pl.dp = dp;
    pl.n_chunks   = (uint32_t) (((uint64_t) n_tokens + GDN_CHUNK_C - 1) / GDN_CHUNK_C);
    pl.ws         = gdn_chunk_ws_make(GDN_CHUNK_C, dp);
    GGML_ASSERT(pl.ws.end <= GDN_CHUNK_WS_END);   // the header documents this layout bound
    pl.rt.c           = GDN_CHUNK_C;
    pl.rt.dp          = dp;
    pl.rt.s           = (uint32_t) s;
    pl.rt.n_tokens    = (uint32_t) n_tokens;
    pl.rt.valid_last  = (uint32_t) ((uint64_t) n_tokens - (uint64_t) (pl.n_chunks - 1) * GDN_CHUNK_C);
    pl.rt.ws_bytes    = gdn_chunk_round_up(pl.ws.end, 32);
    pl.rt.ws          = pl.ws;
    pl.rt.ub_m   = ub.m;
    pl.rt.ub_a   = ub.a;
    pl.rt.ub_b   = ub.b;
    pl.rt.ub_t   = ub.t;
    pl.rt.ub_g   = ub.g;
    pl.rt.ub_q   = ub.q;
    pl.rt.ub_hi  = ub.hi;
    pl.rt.ub_lo  = ub.lo;
    pl.rt.ub_s   = ub.s;
    pl.rt.ub_acc = ub.acc;
    pl.ok = true;
    return pl;
}

// A row copy of the chunk kernel moves whole 32-byte blocks per row, so every per-row stride must be a 32-byte multiple.
bool gdn_chunk_stride_ok(const ggml_tensor * t, int dim) {
    return t->nb[0] == sizeof(float) && (t->nb[dim] % 32) == 0;
}

// Escape hatch: GGML_CANN_GDN_CHUNK=0 keeps the value kernel for every shape.
bool gdn_chunk_enabled() {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CANN_GDN_CHUNK");
        if (v == nullptr) {
            return true;
        }
        return !(strcmp(v, "0") == 0 || strcmp(v, "off") == 0 || strcmp(v, "false") == 0 || strcmp(v, "no") == 0);
    }();
    return enabled;
}

// The chunk kernel serves any prefill whose *features* it implements (scalar gate, one snapshot slot, no replay)
// and whose shape fits the device: the UB budget of the persistent state and the 32-byte row alignment of the
// strided copies. Every other shape, and decode, keeps the value kernel.
bool gdn_chunk_supported(const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v,
        const ggml_tensor * g, const ggml_tensor * beta, const ggml_tensor * state,
        const ggml_tensor * dst, const ggml_tensor * pend_k, uint32_t k_snap) {
    if (pend_k != nullptr || k_snap != 1) {
        return false;
    }
    if (g->ne[0] != 1) {   // kda
        return false;
    }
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
    // Token threshold from measurement (910B4, s=128, 16 pairs, f32, us per launch, chunk vs value kernel):
    //   T=1 164 vs 12, T=64 106 vs 103, T=128 165 vs 196, T=512 502 vs 749, T=1024 940 vs 1487, T=4096 3604 vs 5917.
    // One chunk is a wash and decode is a 13x loss, so the chunk kernel starts at two chunks. Kept in front of the
    // plan so that the per-token decode path rejects on two scalar compares.
    if (n_tokens < 2 * (int64_t) GDN_CHUNK_C) {
        return false;
    }
    // resource feasibility: the padded head size must fit the UB budget and the cube tiling API must be able to
    // tile the four real GEMM shapes
    const gdn_chunk_plan pl = gdn_chunk_plan_make(s, n_tokens);
    if (!pl.ok || gdn_chunk_get_tiling(pl.dp) == nullptr) {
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
    return true;
}

void ggml_cann_gdn_chunk(ggml_backend_cann_context & ctx, const ggml_tensor * dst,
        const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v, const ggml_tensor * g,
        const ggml_tensor * beta, const ggml_tensor * state) {
    const gdn_chunk_plan pl = gdn_chunk_plan_make(v->ne[0], v->ne[2]);
    GGML_ASSERT(pl.ok);
    const gdn_chunk_host_tiling * tiling_p = gdn_chunk_get_tiling(pl.dp);
    GGML_ASSERT(tiling_p != nullptr);
    const gdn_chunk_host_tiling & tiling = *tiling_p;

    gdn_chunk_params p = {};
    p.n_heads   = (uint32_t) v->ne[1];
    p.n_k_heads = (uint32_t) q->ne[1];
    p.n_seqs    = (uint32_t) v->ne[3];
    p.n_chunks  = pl.n_chunks;
    p.scale     = 1.0f / sqrtf((float) v->ne[0]);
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
    p.out_tok_stride = (uint32_t) (dst->nb[1] / sizeof(float));

    const uint32_t n_blocks = p.n_heads * p.n_seqs;

    ggml_cann_pool_alloc ws_alloc(ctx.pool(), (size_t) n_blocks * pl.rt.ws_bytes);
    ggml_cann_pool_alloc tiling_alloc(ctx.pool(), sizeof(tiling.slots));
    ggml_cann_pool_alloc sys_alloc(ctx.pool(), tiling.lib_ws_bytes > 0 ? tiling.lib_ws_bytes : 1024);

    // the per-launch plan rides in the fifth tiling slot, behind the four cached TCubeTilings
    uint8_t slots[sizeof(tiling.slots)];
    memcpy(slots, tiling.slots, sizeof(slots));
    memcpy(slots + 4 * GDN_CHUNK_TILING_SLOT, &pl.rt, sizeof(pl.rt));

    ACL_CHECK(aclrtMemcpyAsync(tiling_alloc.get(), sizeof(slots), slots, sizeof(slots),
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
}

} // namespace

static void gdn_op(ggml_backend_cann_context & ctx, ggml_tensor * dst) {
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


    const int64_t s = v->ne[0];

    gdn_kernel_params p = {};

    p.s        = (uint32_t) s;
    p.h        = (uint32_t) v->ne[1];
    p.hk       = (uint32_t) q->ne[1];
    p.n_tokens = (uint32_t) v->ne[2];
    p.n_seqs   = (uint32_t) v->ne[3];
    p.g0       = (uint32_t) g->ne[0];
    p.k_snap   = (uint32_t) ggml_get_op_params_i32(dst, 0);

    // Prefill on the chunked Cube kernel; every other shape keeps the value kernel below.
    if (gdn_chunk_enabled() && gdn_chunk_supported(q, k, v, g, beta, state, dst, pend_k, p.k_snap)) {
        ggml_cann_gdn_chunk(ctx, dst, q, k, v, g, beta, state);
        return;
    }
    const int32_t n_pend = pend_k != nullptr ? ggml_get_op_params_i32(dst, 1) : 0;
    p.n_pend   = n_pend > 0 ? (uint32_t) n_pend : 0;
    p.keep     = (pend_k != nullptr && ggml_get_op_params_i32(dst, 2) != 0) ? 1 : 0;
    p.scale    = 1.0f / sqrtf((float) s);

    // The recurrence is independent per state row, so the rows of a pair can be split over more blocks when there are fewer pairs than vector cores. The plan starts from that historic split and then shrinks the split and the vector tile until the UB holds the state block. Splitting duplicates the small row loads, so it only pays off with enough per-token work; decode (one token) is dominated by the state copy and runs better unsplit.
    const int32_t  cores          = ggml_cann_core_count(ctx.device, ACL_DEV_ATTR_VECTOR_CORE_NUM, 1);
    const uint32_t n_tokens_total = p.n_tokens + p.n_pend;
    const uint64_t ub_bytes = gdn_ub_bytes();
    const gdn_vec_plan plan = gdn_vec_plan_make((uint32_t) s, p.h * p.n_seqs, n_tokens_total,
            (uint32_t) cores, ub_bytes);
    GGML_ASSERT(plan.ok);
    p.s_pad       = plan.s_pad;
    p.row_split   = plan.row_split;
    p.rows_per    = plan.rows_per;
    p.chunk_rows  = plan.chunk_rows;
    p.queue_depth = plan.queue_depth;
    p.ub_state    = plan.ub_state;
    p.ub_prod     = plan.ub_prod;
    p.ub_expg     = plan.ub_expg;
    p.ub_sums     = plan.ub_sums;
    p.ub_part     = plan.ub_part;
    p.ub_delta8   = plan.ub_delta8;
    p.ub_reduce   = plan.ub_reduce;
    p.ub_qk       = plan.ub_qk;
    p.ub_qv       = plan.ub_qv;
    p.ub_qg       = plan.ub_qg;
    p.ub_qq       = plan.ub_qq;
    p.ub_qout     = plan.ub_qout;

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

    const uint32_t n_blocks = p.h * p.n_seqs * p.row_split;

    uint64_t words[GDN_KERNEL_PARAM_WORDS] = {};
    memcpy(words, &p, sizeof(p));

    // The state-cache and pending-row stores are not fused yet: the graph runs the cpy nodes and the
    // kernel writes the snapshot tail. A dedicated fusion implementation will fill these two args.
    const uint32_t ret = gdn_kernel(
            n_blocks, 0, ctx.stream(),
            q->data, k->data, v->data, g->data, beta->data, state->data,
            pend_k  != nullptr ? pend_k->data  : nullptr,
            pend_v  != nullptr ? pend_v->data  : nullptr,
            pend_gb != nullptr ? pend_gb->data : nullptr,
            n_rep   != nullptr ? n_rep->data   : nullptr,
            dst->data, nullptr, nullptr,
            words[0], words[1], words[2], words[3], words[4], words[5],
            words[6], words[7], words[8], words[9], words[10], words[11],
            words[12], words[13], words[14], words[15], words[16], words[17], words[18],
            words[19], words[20], words[21], words[22], words[23], words[24], words[25], words[26]);

    if (ret != 0) {
        GGML_ABORT("CANN: failed to launch gdn_kernel, ret = %u", ret);
    }
}

void ggml_cann_gated_delta_net(ggml_backend_cann_context & ctx, ggml_tensor * dst) {
    gdn_op(ctx, dst);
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
    // The kernel pads the row width to 8 floats and the host fits the state block into the UB, so any positive head size is a candidate.
    if (s <= 0 || s > (int64_t) UINT32_MAX) {
        return false;
    }
    if (q->ne[0] != s || k->ne[0] != s) {
        return false;
    }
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
    // A shape that no UB plan fits must fall back to the CPU backend instead of aborting the launch.
    const uint64_t ub_bytes = gdn_ub_bytes();
    if (ub_bytes > 0 && !gdn_vec_plan_make((uint32_t) s, 1, 0, 1, ub_bytes).ok) {
        return false;
    }
    return true;
}

#elif CANN_ARCH_310P

#include "cann_utils.h"
#include "kernels/gdn/gdn_kernel.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

#include "kernels/gdn/gdn_chunk_kernel.h"

#include "tiling/matrix/matmul_tiling.h"
#include "tiling/platform/platform_ascendc.h"

#include <mutex>


// AscendC launch stub: block count, reserved slot, stream, then the kernel arguments. On 310P the
// gdn_kernel_params block travels as scalar arguments (no per-launch H2D copy, no scalar GM reads in
// the kernel); 910B keeps the host-built GM block.
extern "C" uint32_t gdn_kernel(uint32_t numBlocks, uint32_t reserved, aclrtStream stream,
        void * q, void * k, void * v, void * g, void * beta, void * state,
        void * pend_k, void * pend_v, void * pend_gb, void * n_rep, void * dst,
        void * state_out, void * fused_in,
        uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3, uint64_t p4, uint64_t p5,
        uint64_t p6, uint64_t p7, uint64_t p8, uint64_t p9, uint64_t p10, uint64_t p11,
        uint64_t p12, uint64_t p13, uint64_t p14, uint64_t p15, uint64_t p16, uint64_t p17,
        uint64_t p18, uint64_t p19, uint64_t p20, uint64_t p21, uint64_t p22, uint64_t p23,
        uint64_t p24, uint64_t p25, uint64_t p26, uint64_t p27, uint64_t p28, uint64_t p29,
        uint64_t p30);

namespace {

// Usable UB bytes of the target. Both kernels' host tilings must fit their buffers here.
uint64_t gdn_ub_bytes() {
    static uint64_t cached = 0;
    if (cached == 0) {
        uint64_t sz = 0;
        platform_ascendc::PlatformAscendC * plat = platform_ascendc::PlatformAscendCManager::GetInstance();
        if (plat != nullptr) {
            plat->GetCoreMemSize(platform_ascendc::CoreMemType::UB, sz);
        }
        cached = sz > 0 ? sz : (uint64_t) 248 * 1024;
    }
    return cached;
}

uint32_t gdn_align8(uint32_t v) {
    return (v + 7u) & ~7u;
}

} // namespace

// Launch stub of the 310P chunked prefill kernel (kernels/gdn/gdn_chunk_kernel.cpp).
extern "C" uint32_t gdn_chunk_kernel(uint32_t numBlocks, uint32_t reserved, aclrtStream stream,
        void * q, void * k, void * v, void * g, void * beta, void * state_in,
        void * out, void * ws, void * params);

namespace {

// UB bytes kept free for the framework's reserved region.
constexpr uint32_t GDN_CHUNK_UB_RESERVE = 16384;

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

// Escape hatch for measurements and debugging: GGML_CANN_GDN_CHUNK=0 keeps the vector kernel.
bool gdn_chunk_enabled() {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CANN_GDN_CHUNK");
        if (v == nullptr) {
            return true;
        }
        return !(strcmp(v, "0") == 0 || strcmp(v, "off") == 0 || strcmp(v, "false") == 0 ||
                 strcmp(v, "no") == 0);
    }();
    return enabled;
}

struct gdn_chunk_plan {
    gdn_chunk_params p = {};
    const gdn_chunk_tiling_set * tiling = nullptr;
    uint64_t out_rows = 0;
    bool     padded_out = false;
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
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t s      = v->ne[0];
    const int64_t h      = v->ne[1];
    const int64_t hk     = q->ne[1];
    const int64_t T      = v->ne[2];
    const int64_t B      = v->ne[3];
    const int64_t K      = ggml_get_op_params_i32(dst, 0);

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

    // Measured crossover, not a shape whitelist: the chunk kernel runs one block per (sequence, head)
    // pair and 310P has 8 AI cores, so fewer than 8 pairs leaves the cube half idle and the win over
    // the sequential vector kernel shrinks to noise (measured 1.05x at 4 pairs vs 1.25x at 16 pairs).
    // Short sequences never amortise the per-chunk fixed cost (T=64 is ~0.47 ms on 4 pairs).
    if (T < 64 || pairs < 8) {
        return false;
    }

    const uint64_t ub = gdn_ub_bytes();
    const uint64_t budget = ub > GDN_CHUNK_UB_RESERVE ? ub - GDN_CHUNK_UB_RESERVE : ub / 2;

    const uint32_t c_candidates[3] = { 64u, 32u, 16u };
    for (uint32_t ci = 0; ci < 3; ++ci) {
        const uint32_t c = c_candidates[ci];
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
        p.s_s3     = ggml_cann_stride(state, 3, sizeof(float));
        p.q_s1     = ggml_cann_stride(q, 1, sizeof(float));
        p.q_s2     = ggml_cann_stride(q, 2, sizeof(float));
        p.q_s3     = ggml_cann_stride(q, 3, sizeof(float));
        p.k_s1     = ggml_cann_stride(k, 1, sizeof(float));
        p.k_s2     = ggml_cann_stride(k, 2, sizeof(float));
        p.k_s3     = ggml_cann_stride(k, 3, sizeof(float));
        p.v_s1     = ggml_cann_stride(v, 1, sizeof(float));
        p.v_s2     = ggml_cann_stride(v, 2, sizeof(float));
        p.v_s3     = ggml_cann_stride(v, 3, sizeof(float));
        p.g_s1     = ggml_cann_stride(g, 1, sizeof(float));
        p.g_s2     = ggml_cann_stride(g, 2, sizeof(float));
        p.g_s3     = ggml_cann_stride(g, 3, sizeof(float));
        p.b_s1     = ggml_cann_stride(beta, 1, sizeof(float));
        p.b_s2     = ggml_cann_stride(beta, 2, sizeof(float));
        p.b_s3     = ggml_cann_stride(beta, 3, sizeof(float));

        const bool     padded_out     = (s % 8) != 0;
        const uint32_t out_row_stride = padded_out ? (uint32_t) ((s + 7) & ~7ll) : (uint32_t) s;
        const uint64_t attn_rows      = (uint64_t) h * T * B;
        const uint32_t slot_rows      = (uint32_t) (h * B * s);

        p.out_row_stride  = out_row_stride;
        p.attn_rows       = (uint32_t) attn_rows;
        p.state_padded    = padded_out ? 1u : 0u;
        p.state_base      = padded_out ? (uint32_t) (attn_rows * out_row_stride) : (uint32_t) (attn_rows * s);
        if (attn_rows > 0xffffffffull || slot_rows > 0xffffffffull ||
            (uint64_t) attn_rows * out_row_stride > 0xffffffffull) {
            return false;
        }

        gdn_chunk_layout_ws(p);

        const uint64_t ub_d  = ((uint64_t) (c * s16 > c * c ? c * s16 : c * c)) * 4;
        const uint64_t ub_cc = (uint64_t) c * c * 4;
        // fF holds up to 32-row f32 slices; fH holds one 4096-half split slice
        const uint64_t ub_f  = std::max<uint64_t>((uint64_t) 32 * s16 * 4, 4096 * 2);
        // tF holds the c x c mask and one 4096-float split scratch; tH holds a [s16, 16] transpose
        const uint64_t ub_t  = std::max<uint64_t>(std::max<uint64_t>((uint64_t) c * c, 4096) * 4,
                                                  (uint64_t) s16 * 16 * 2);
        const uint64_t ub_s  = ((uint64_t) 24 * c + 2 * s16 + 64) * 4;
        const uint64_t total = ub_d + ub_cc + ub_f + ub_t + ub_s +
                               t.lib_ws[0] + t.lib_ws[1] + t.lib_ws[2];
        if (total > budget) {
            continue;
        }
        // every UB buffer starts on a 512B boundary: dav-m200's Matmul workspace is addressed by
        // byte offset from its base and misbehaves when that base is not 512B aligned
        auto pad512 = [](uint64_t v) { return (uint32_t) ((v + 511u) & ~511ull); };
        p.ub_d  = pad512(ub_d);
        p.ub_cc = pad512(ub_cc);
        p.ub_f  = pad512(ub_f);
        p.ub_t  = pad512(ub_t);
        p.ub_s  = pad512(ub_s);
        p.mws_gram = pad512(t.lib_ws[0]);
        p.mws_proj = pad512(t.lib_ws[1]);
        p.mws_out  = pad512(t.lib_ws[2]);

        const uint64_t written_slots = K == 1 ? 1u : (T < K ? T : K);
        plan.p          = p;
        plan.tiling     = &t;
        plan.padded_out = padded_out;
        plan.out_rows   = attn_rows + written_slots * slot_rows;
        return true;
    }
    return false;
}

// Capability gate used by the dispatcher. The final UB fit is re-checked in
// gdn_chunk_launch; a failure there falls back to the vector kernel.
bool gdn_chunk_supported(const ggml_tensor * dst) {
    if (!gdn_chunk_enabled()) {
        return false;
    }
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    if (dst->src[6] != nullptr || dst->src[9] != nullptr) {
        return false;   // replay of pending tokens
    }
    if (ggml_get_op_params_i32(dst, 0) != 1) {
        return false;   // the kernel writes the newest state slot only (k_snap == 1)
    }
    if (g->ne[0] != 1) {
        return false;   // kda = 1 (per-key-dimension gate) is not in the chunk formulation
    }
    if (!ggml_is_contiguous(g) || !ggml_is_contiguous(beta) || !ggml_is_contiguous(state) ||
        !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t s = v->ne[0];
    if (s < 1 || s > 2040) {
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
    return true;
}

bool gdn_chunk_launch(ggml_backend_cann_context & ctx, ggml_tensor * dst) {
    gdn_chunk_plan plan;
    if (!gdn_chunk_plan_shape(dst, plan)) {
        return false;
    }
    const gdn_chunk_params & p = plan.p;

    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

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
    if (plan.padded_out) {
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

    if (plan.padded_out) {
        const size_t row_bytes = (size_t) p.s * sizeof(float);
        const size_t src_pitch = (size_t) p.out_row_stride * sizeof(float);
        const uint64_t attn_rows = p.attn_rows;
        const uint64_t state_rows = plan.out_rows - attn_rows;
        if (attn_rows > 0) {
            ACL_CHECK(aclrtMemcpy2dAsync(dst->data, row_bytes, out_ptr, src_pitch, row_bytes,
                    (size_t) attn_rows, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx.stream()));
        }
        if (state_rows > 0) {
            uint8_t * dst_state = (uint8_t *) dst->data + (size_t) attn_rows * row_bytes;
            const uint8_t * src_state = (const uint8_t *) out_ptr + (size_t) attn_rows * src_pitch;
            ACL_CHECK(aclrtMemcpy2dAsync(dst_state, row_bytes, src_state, src_pitch, row_bytes,
                    (size_t) state_rows, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx.stream()));
        }
    }
    return true;
}

} // namespace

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
        p.bytes_sums       = cpad * sizeof(float);
        p.bytes_part       = cpad * sizeof(float);
        p.bytes_delta8     = cpad * 8 * sizeof(float);
        p.bytes_reduce_tmp = cr * s_pad * sizeof(float);
        p.bytes_que_k      = s_pad * sizeof(float);
        p.bytes_que_g      = s_pad * sizeof(float);
        p.bytes_que_q      = s_pad * sizeof(float);
        p.bytes_que_v      = rp * sizeof(float);
        p.bytes_que_out    = cpad * sizeof(float);
        uint64_t total = (uint64_t) p.bytes_state + p.bytes_prod + p.bytes_expg + p.bytes_g8 +
            p.bytes_expg8 + p.bytes_sums + p.bytes_part + p.bytes_delta8 + p.bytes_reduce_tmp +
            2 * ((uint64_t) p.bytes_que_k + p.bytes_que_g + p.bytes_que_q + p.bytes_que_v +
                 p.bytes_que_out);
        total -= p.bytes_reduce_tmp;   // the high level reduction does not exist on dav-m200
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
            p.chunk_pad  = chunk_pad;
            return true;
        }
        if (row_split >= max_split) {
            return false;
        }
        ++row_split;
    }
}

static void gdn_op(ggml_backend_cann_context & ctx, ggml_tensor * dst) {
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

    // Prefill with a full chunk count and the scalar gate runs 2.7x faster on the chunked kernel; the
    // sequential vector kernel keeps everything else (decode, replay, snapshots, kda=1, short/tail
    // shapes and views).
    if (gdn_chunk_supported(dst)) {
        if (gdn_chunk_launch(ctx, dst)) {
            return;
        }
    }


    const int32_t n_pend_raw = pend_k != nullptr ? ggml_get_op_params_i32(dst, 1) : 0;

    gdn_kernel_params p = {};

    const uint32_t s_u    = (uint32_t) v->ne[0];
    const uint32_t h_u    = (uint32_t) v->ne[1];
    const uint32_t hk_u   = (uint32_t) q->ne[1];
    const uint32_t T_u    = (uint32_t) v->ne[2];
    const uint32_t B_u    = (uint32_t) v->ne[3];
    const uint32_t s_pad  = gdn_align8(s_u);
    const uint32_t pairs  = h_u * B_u;

    p.s        = s_u;
    p.s_pad    = s_pad;
    p.h        = h_u;
    p.hk       = hk_u;
    p.n_tokens = T_u;
    p.n_seqs   = B_u;
    p.n_pend   = n_pend_raw > 0 ? (uint32_t) n_pend_raw : 0;
    p.keep     = (pend_k != nullptr && ggml_get_op_params_i32(dst, 2) != 0) ? 1 : 0;
    p.k_snap   = k_snap;
    p.g0       = (uint32_t) g->ne[0];
    p.scale    = 1.0f / sqrtf((float) s_u);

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

    // Output rows: the gdn output is a concatenation of rows of s floats, attention rows first and
    // one row per (slot, sequence, head, state row) after them. A row stride of s writes the tensor
    // directly; a padded stride needs a workspace plus one aclrtMemcpy2d compaction at the end.
    const bool     padded_out     = (s_u % 8u) != 0;
    const uint32_t out_row_stride = padded_out ? s_pad : s_u;
    const uint64_t attn_rows      = (uint64_t) h_u * T_u * B_u;
    const uint32_t slot_rows      = h_u * B_u * s_u;
    const uint64_t written_slots  = k_snap == 1 ? 1u : (T_u < k_snap ? T_u : k_snap);
    const uint64_t out_rows       = attn_rows + written_slots * slot_rows;
    GGML_ASSERT(attn_rows <= UINT32_MAX && slot_rows <= (uint64_t) UINT32_MAX &&
                out_rows <= (uint64_t) UINT32_MAX);

    p.out_row_stride   = out_row_stride;
    p.attn_rows        = (uint32_t) attn_rows;
    p.state_slot_rows  = slot_rows;
    p.state_padded     = padded_out ? 1u : 0u;
    if (padded_out) {
        p.state_base       = (uint32_t) (attn_rows * out_row_stride);
        p.state_slot_elems = slot_rows * out_row_stride;
    } else {
        p.state_base       = (uint32_t) (attn_rows * s_u);
        p.state_slot_elems = s_u * s_u * h_u * B_u;
    }

    // Tiling: rows_per rows per block, chunk_rows rows per vector pass, and every UB buffer size.
    // The state tile of one block must fit the UB, so large head sizes are split over more blocks.
    const int32_t  cores      = ggml_cann_core_count(ctx.device, ACL_DEV_ATTR_VECTOR_CORE_NUM, 1);
    const uint32_t n_tok_all  = p.n_tokens + p.n_pend;
    const uint64_t ub_budget  = gdn_ub_bytes() > 16384 ? gdn_ub_bytes() - 16384 : gdn_ub_bytes() / 2;

    uint64_t ub_used = 0;
    if (!gdn_vec_tiling(s_u, s_pad, (uint32_t) pairs, n_tok_all, cores, ub_budget, p, ub_used)) {
        GGML_ABORT("CANN: gdn vector kernel tiling does not fit the UB (%llu > %llu bytes)",
                (unsigned long long) ub_used, (unsigned long long) ub_budget);
    }

    // Padded output workspace: the kernel writes rows of s_pad, the host compacts them into dst.
    ggml_cann_pool_alloc out_alloc(ctx.pool());
    void * out_ptr = dst->data;
    if (padded_out) {
        const size_t bytes = (size_t) out_rows * out_row_stride * sizeof(float) + 512;
        out_ptr = out_alloc.alloc(bytes);
        GGML_ASSERT(out_ptr != nullptr);
    }

    const uint32_t n_blocks = p.h * p.n_seqs * p.row_split;

    // The runtime re-runs the kernel entry, Init included, once per scheduled block wave. With four
    // or more waves one block per core amortizes that Init (measured on 310P at T=1: 32 pair
    // blocks 39.6 us uncapped vs 34.2 us at one block per core); with fewer waves the per-pair
    // work of one block outweighs it (16 pair blocks 13.9 us uncapped). multi_pair tells the kernel
    // to drain the previous pair between pairs, which only a capped launch needs.
    const int32_t  ai_cores  = ggml_cann_core_count(ctx.device, ACL_DEV_ATTR_AICORE_CORE_NUM, 8);
    const uint32_t n_launch  = n_blocks > (uint32_t) (3 * ai_cores) ? (uint32_t) ai_cores : n_blocks;
    p.multi_pair = n_launch < n_blocks ? 1u : 0u;

    GGML_ASSERT(sizeof(p) == GDN_KERNEL_PARAM_WORDS * sizeof(uint64_t));
    uint64_t words[GDN_KERNEL_PARAM_WORDS] = {};
    memcpy(words, &p, sizeof(p));
    const uint32_t ret = gdn_kernel(
            n_launch, 0, ctx.stream(),
            q->data, k->data, v->data, g->data, beta->data, state->data,
            pend_k  != nullptr ? pend_k->data  : nullptr,
            pend_v  != nullptr ? pend_v->data  : nullptr,
            pend_gb != nullptr ? pend_gb->data : nullptr,
            n_rep   != nullptr ? n_rep->data   : nullptr,
            // The state-cache and pending-row stores are not fused yet: the graph runs the cpy nodes
            // and the kernel writes the snapshot tail. A dedicated fusion implementation will fill
            // these two args.
            out_ptr, nullptr, nullptr,
            words[0], words[1], words[2], words[3], words[4], words[5],
            words[6], words[7], words[8], words[9], words[10], words[11],
            words[12], words[13], words[14], words[15], words[16], words[17],
            words[18], words[19], words[20], words[21], words[22], words[23],
            words[24], words[25], words[26], words[27], words[28], words[29], words[30]);

    if (ret != 0) {
        GGML_ABORT("CANN: failed to launch gdn_kernel, ret = %u", ret);
    }

    if (padded_out) {
        // Compact the padded rows of the workspace into rows of s floats. The attention rows go to
        // the gdn output, the state rows to its snapshot tail.
        const size_t row_bytes = (size_t) s_u * sizeof(float);
        const size_t src_pitch = (size_t) out_row_stride * sizeof(float);
        if (attn_rows > 0) {
            ACL_CHECK(aclrtMemcpy2dAsync(dst->data, row_bytes, out_ptr, src_pitch, row_bytes,
                    (size_t) attn_rows, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx.stream()));
        }
        const uint8_t * state_src = (const uint8_t *) out_ptr + (size_t) attn_rows * src_pitch;
        uint8_t * dst_state = (uint8_t *) dst->data + (size_t) attn_rows * row_bytes;
        ACL_CHECK(aclrtMemcpy2dAsync(dst_state, row_bytes, state_src, src_pitch, row_bytes,
                (size_t) (written_slots * slot_rows), ACL_MEMCPY_DEVICE_TO_DEVICE, ctx.stream()));
    }
}


static bool gdn_vec_fits(uint32_t s, uint32_t h, uint32_t n_seqs, uint32_t n_tokens,
        uint32_t n_pend) {
    const uint64_t ub_budget = gdn_ub_bytes() > 16384 ? gdn_ub_bytes() - 16384 : gdn_ub_bytes() / 2;
    gdn_kernel_params p = {};
    uint64_t ub_used = 0;
    // the core count only picks the starting split; the search reaches the same minimum footprint
    return gdn_vec_tiling(s, gdn_align8(s), h * n_seqs, n_tokens + n_pend, 1, ub_budget, p, ub_used);
}

void ggml_cann_gated_delta_net(ggml_backend_cann_context & ctx, ggml_tensor * dst) {
    gdn_op(ctx, dst);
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
    if (!ggml_is_contiguous_rows(q) || !ggml_is_contiguous_rows(k) ||
        !ggml_is_contiguous_rows(v)) {
        return false;
    }
    if (!ggml_is_contiguous(g) || !ggml_is_contiguous(beta) || !ggml_is_contiguous(state)) {
        return false;
    }

    // Any positive head size is supported. The only hard limits come from the kernel
    // instruction formats: the vector repeat strides are 8 bits wide, and every input
    // offset is kept in 32 bits.
    const int64_t s = v->ne[0];
    if (s < 1 || s > 2040) {
        return false;
    }
    if (q->ne[0] != s || k->ne[0] != s) {
        return false;
    }
    for (int i = 0; i < 6; ++i) {
        if (ggml_nelements(srcs[i]) > (int64_t) UINT32_MAX) {
            return false;
        }
        for (int d = 1; d < 4; ++d) {
            if (srcs[i]->nb[d] / sizeof(float) > (int64_t) UINT32_MAX) {
                return false;
            }
        }
    }
    if (s * v->ne[1] * v->ne[2] * v->ne[3] > (int64_t) UINT32_MAX) {
        return false;   // attention element offset
    }
    if (s * s * v->ne[1] * v->ne[3] > (int64_t) UINT32_MAX) {
        return false;   // state slot stride
    }
    // a shape whose vector tiling cannot fit the UB must fall back, not abort at launch
    const uint32_t n_pend = op->src[6] != nullptr ? (uint32_t) ggml_get_op_params_i32(op, 1) : 0u;
    if (!gdn_vec_fits((uint32_t) s, (uint32_t) v->ne[1], (uint32_t) v->ne[3],
            (uint32_t) v->ne[2], n_pend)) {
        return false;
    }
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
        if (!ggml_is_contiguous(op->src[9])) {
            return false;
        }
        const ggml_tensor * pk     = op->src[6];
        const ggml_tensor * pv     = op->src[7];
        const ggml_tensor * pgb    = op->src[8];
        const int64_t       n_pend = ggml_get_op_params_i32(op, 1);
        if (n_pend < 0 || op->src[9]->ne[0] < v->ne[3]) {
            return false;
        }
        if (pk->nb[0] != sizeof(float) || pv->nb[0] != sizeof(float) || pgb->nb[0] != sizeof(float)) {
            return false;
        }
        // the kernel carries these strides as 32-bit words
        for (int i = 6; i < 9; ++i) {
            for (int d = 1; d < 4; ++d) {
                if (op->src[i]->nb[d] / sizeof(float) > (int64_t) UINT32_MAX) {
                    return false;
                }
            }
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
    return true;
}

#endif

#endif // GGML_CANN_CUSTOM_KERNELS
