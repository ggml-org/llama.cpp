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

#include "common.h"

#include "gdn.h"

#if defined(GGML_CANN_CUSTOM_KERNELS) && (defined(ASCEND_910B) || defined(ASCEND_310P))

#include "cann_utils.h"
#include "kernels/gdn_kernel.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(ASCEND_310P)
#include "kernels/gdn_chunk310p.h"

#include "tiling/matrix/matmul_tiling.h"
#include "tiling/platform/platform_ascendc.h"

#include <mutex>
#endif

#if defined(ASCEND_910B)
#include "kernels/gdn_chunk_kernel.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#endif

// AscendC launch stub: block count, reserved slot, stream, then the kernel arguments. The parameter block is passed as scalars so gcc-built host code can call it.
extern "C" uint32_t gdn_kernel(uint32_t numBlocks, uint32_t reserved, aclrtStream stream,
        void * q, void * k, void * v, void * g, void * beta, void * state,
        void * pend_k, void * pend_v, void * pend_gb, void * n_rep, void * dst, void * state_out,
        uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3, uint64_t p4, uint64_t p5,
        uint64_t p6, uint64_t p7, uint64_t p8, uint64_t p9, uint64_t p10, uint64_t p11,
        uint64_t p12, uint64_t p13, uint64_t p14, uint64_t p15, uint64_t p16, uint64_t p17,
        uint64_t p18);

#if defined(ASCEND_310P)
// Launch stub of the 310P chunked prefill kernel (kernels/gdn_chunk310p.cpp).
extern "C" uint32_t gdn_chunk_kernel(uint32_t numBlocks, uint32_t reserved, aclrtStream stream,
        void * q, void * k, void * v, void * g, void * beta, void * state_in,
        void * out, void * state_out, void * ws, void * tiling,
        uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3, uint64_t p4, uint64_t p5);

namespace {

// Tilings of the three matmul shape families of the chunk kernel. The shapes are
// fixed (C=64, S_v=128), so they are built once per process with the same host
// tiling API the standalone prototype used. The device reads the three
// TCubeTiling structs from the front of the workspace.
uint8_t gdn_chunk_tiling[GDN_CHUNK_TILING_BYTES];

bool gdn_chunk_tiling_ready() {
    static std::once_flag once;
    static bool           ok = false;
    std::call_once(once, [] {
        using namespace matmul_tiling;
        platform_ascendc::PlatformAscendC * plat = platform_ascendc::PlatformAscendCManager::GetInstance();
        if (plat == nullptr) {
            return;
        }
        const size_t tiling_size = sizeof(AscendC::tiling::TCubeTiling);
        if (tiling_size > 256) {
            return;
        }
        auto build = [&](int M, int N, int K, int fixM, int fixN, int fixK,
                         AscendC::tiling::TCubeTiling & tiling) {
            MatmulApiTiling mm(*plat);
            mm.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16, false);
            mm.SetBType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16, true);
            mm.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT);
            mm.SetBias(false);
            mm.SetOrgShape(M, N, K);
            mm.SetShape(M, N, K);
            mm.SetBufferSpace(-1, -1, -1);
            if (fixM > 0 || fixN > 0 || fixK > 0) {
                mm.SetFixSplit(fixM, fixN, fixK);
            }
            return mm.GetTiling(tiling) != -1;
        };
        AscendC::tiling::TCubeTiling gram, proj, out;
        // gram 64x64x128, proj 64x128x128, out/state 128x128x64 (64x64 base tiles)
        if (!build(64, 64, 128, -1, -1, -1, gram) || !build(64, 128, 128, -1, -1, -1, proj) ||
            !build(128, 128, 64, 64, 64, 64, out)) {
            return;
        }
        memset(gdn_chunk_tiling, 0, sizeof(gdn_chunk_tiling));
        memcpy(gdn_chunk_tiling, &gram, tiling_size);
        memcpy(gdn_chunk_tiling + 256, &proj, tiling_size);
        memcpy(gdn_chunk_tiling + 512, &out, tiling_size);
        ok = true;
    });
    return ok;
}

// The chunked path serves the scalar-gate prefill: no replay, no snapshots,
// one-shot state write, a full 64-token chunk count, and the plain contiguous
// [S,H,T,B] layouts. Everything else keeps the sequential vector kernel.
bool gdn_chunk_supported(const ggml_tensor * dst) {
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
    // keep is only meaningful together with a replay (and the op asserts it is
    // false otherwise), so the replay check above already excludes it.
    if (g->ne[0] != 1) {
        return false;   // kda = 1 (per-key-dimension gate) is not in the chunk formulation
    }

    const int64_t s = v->ne[0];
    const int64_t h = v->ne[1];
    const int64_t hk = q->ne[1];
    const int64_t T = v->ne[2];
    const int64_t B = v->ne[3];
    if (s != 128 || hk <= 0 || h % hk != 0) {
        return false;
    }
    if (T < 64 || T % 64 != 0) {
        return false;   // the persistent chunk loop has no partial-chunk tail
    }
    if (h * B < 8) {
        return false;   // one block per (sequence, head) pair; below 8 the vector kernel wins
    }
    if (!ggml_is_contiguous(g) || !ggml_is_contiguous(beta) || !ggml_is_contiguous(state) ||
        !ggml_is_contiguous(dst)) {
        return false;
    }
    // row-contiguous q/k/v with the dense [S,H,T,B] strides the kernel addresses
    if (q->nb[0] != sizeof(float) || q->nb[1] != (size_t) s * sizeof(float) ||
        q->nb[2] != (size_t) s * hk * sizeof(float) || q->nb[3] != (size_t) s * hk * T * sizeof(float)) {
        return false;
    }
    if (k->nb[0] != sizeof(float) || k->nb[1] != (size_t) s * sizeof(float) ||
        k->nb[2] != (size_t) s * hk * sizeof(float) || k->nb[3] != (size_t) s * hk * T * sizeof(float)) {
        return false;
    }
    if (v->nb[0] != sizeof(float) || v->nb[1] != (size_t) s * sizeof(float) ||
        v->nb[2] != (size_t) s * h * sizeof(float) || v->nb[3] != (size_t) s * h * T * sizeof(float)) {
        return false;
    }
    if (g->nb[1] != sizeof(float) || g->nb[2] != (size_t) h * sizeof(float)) {
        return false;
    }
    if (beta->nb[1] != sizeof(float) || beta->nb[2] != (size_t) h * sizeof(float)) {
        return false;
    }
    if (state->nb[1] != (size_t) s * sizeof(float) || state->nb[2] != (size_t) s * s * sizeof(float)) {
        return false;
    }
    // the gdn output packs [S*H, T*B] attention scores in front of the state tail
    if (dst->nb[0] != sizeof(float) || dst->nb[1] != (size_t) s * h * sizeof(float) ||
        dst->ne[0] != s * h || dst->ne[1] < T * B) {
        return false;
    }
    return gdn_chunk_tiling_ready();
}

bool gdn_chunk_launch(ggml_backend_cann_context & ctx, ggml_tensor * dst, void * state_out) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t s = v->ne[0];
    const int64_t h = v->ne[1];
    const int64_t hk = q->ne[1];
    const int64_t T = v->ne[2];
    const int64_t B = v->ne[3];
    const uint32_t pairs = (uint32_t) (h * B);

    gdn_chunk_params p = {};
    p.s        = (uint32_t) s;
    p.h        = (uint32_t) h;
    p.hk       = (uint32_t) hk;
    p.n_tokens = (uint32_t) T;
    p.n_seqs   = (uint32_t) B;
    p.n_chunks = (uint32_t) (T / 64);
    p.pairs    = pairs;
    p.scale    = 1.0f / sqrtf((float) s);

    uint64_t words[GDN_CHUNK_PARAM_WORDS] = {};
    memcpy(words, &p, sizeof(p));

    // One allocation: [tiling][per-pair workspace], 512-byte aligned so every
    // per-pair region stays aligned for the matmul operands.
    const size_t bytes = (size_t) GDN_CHUNK_TILING_BYTES + (size_t) pairs * GDN_CHUNK_WS_HEAD_BYTES + 512;
    ggml_cann_pool_alloc ws_alloc(ctx.pool());
    uint8_t * base = (uint8_t *) ws_alloc.alloc(bytes);
    if (base == nullptr) {
        return false;
    }
    uint8_t * tiling_dst = (uint8_t *) (((uintptr_t) base + 511) & ~(uintptr_t) 511);
    uint8_t * ws         = tiling_dst + GDN_CHUNK_TILING_BYTES;

    ACL_CHECK(aclrtMemcpyAsync(tiling_dst, GDN_CHUNK_TILING_BYTES, gdn_chunk_tiling, GDN_CHUNK_TILING_BYTES,
            ACL_MEMCPY_HOST_TO_DEVICE, ctx.stream()));

    // Without the fused cache the newest state slot sits in the gdn output tail.
    void * state_dst = state_out != nullptr
        ? state_out
        : (uint8_t *) dst->data + (size_t) s * h * T * B * sizeof(float);

    const uint32_t ret = gdn_chunk_kernel(pairs, 0, ctx.stream(),
            q->data, k->data, v->data, g->data, beta->data, state->data,
            dst->data, state_dst, ws, tiling_dst,
            words[0], words[1], words[2], words[3], words[4], words[5]);
    if (ret != 0) {
        GGML_ABORT("CANN: failed to launch gdn_chunk_kernel, ret = %u", ret);
    }
    return true;
}

} // namespace
#endif // ASCEND_310P

#if defined(ASCEND_910B)
namespace {

// Chunked prefill kernel (kernels/gdn_chunk_kernel.cpp): one block per (head, sequence), 64-token
// chunks, d=128, scalar gate (kda=0), one snapshot slot, no replay. Only the 910B build compiles
// the kernel, and every other shape keeps the value kernel below.
constexpr uint32_t GDN_CHUNK_C         = 64;
constexpr uint32_t GDN_CHUNK_D         = 128;
constexpr uint32_t GDN_CHUNK_WS_END    = 770048;  // per-block workspace bytes, must match the kernel
constexpr uint32_t GDN_CHUNK_TILING_SLOT = 1024;

// AscendC launch stub of the chunk kernel, same convention as gdn_kernel above.
extern "C" uint32_t gdn_chunk_kernel(uint32_t numBlocks, uint32_t reserved, aclrtStream stream,
        void * q, void * k, void * v, void * g, void * beta, void * state, void * dst,
        void * state_out, void * ws, void * tiling, void * sys_ws,
        uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3, uint64_t w4, uint64_t w5,
        uint64_t w6, uint64_t w7, uint64_t w8, uint64_t w9, uint64_t w10, uint64_t w11);

struct gdn_chunk_host_tiling {
    uint8_t slots[4 * GDN_CHUNK_TILING_SLOT];
    size_t  lib_ws_bytes = 0;
};

void gdn_chunk_gen_tiling(platform_ascendc::PlatformAscendC * plat, int32_t M, int32_t N, int32_t K,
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
    api.SetFixSplit(fixM, fixN, -1);
    api.SetDoubleBuffer(true, true, false, false);
    api.SetBufferSpace(-1, -1, -1);
    GGML_ASSERT(api.GetTiling(tiling) != -1);
    tiling.dbL0C = 1;
}

// The four cube tilings depend only on the platform, so they are generated once per process.
const gdn_chunk_host_tiling & gdn_chunk_get_tiling() {
    static const gdn_chunk_host_tiling t = [] {
        gdn_chunk_host_tiling out;
        auto * plat = platform_ascendc::PlatformAscendCManager::GetInstance();
        AscendC::tiling::TCubeTiling t_gp, t_intra, t_state, t_corr;
        gdn_chunk_gen_tiling(plat, GDN_CHUNK_C, GDN_CHUNK_D, 3 * GDN_CHUNK_D, false, true, 64, 64, t_gp, false);
        gdn_chunk_gen_tiling(plat, GDN_CHUNK_C, GDN_CHUNK_D, GDN_CHUNK_C, false, false, 64, 128, t_intra, false);
        gdn_chunk_gen_tiling(plat, GDN_CHUNK_D, GDN_CHUNK_D, 3 * GDN_CHUNK_C, true, false, 128, 128, t_state, false);
        // 4-block solve correction: f32 operands, M = C/4
        gdn_chunk_gen_tiling(plat, GDN_CHUNK_C / 4, GDN_CHUNK_D, GDN_CHUNK_C, false, false, 16, 128, t_corr, true);
        memcpy(out.slots + 0 * GDN_CHUNK_TILING_SLOT, &t_gp, sizeof(t_gp));
        memcpy(out.slots + 1 * GDN_CHUNK_TILING_SLOT, &t_intra, sizeof(t_intra));
        memcpy(out.slots + 2 * GDN_CHUNK_TILING_SLOT, &t_state, sizeof(t_state));
        memcpy(out.slots + 3 * GDN_CHUNK_TILING_SLOT, &t_corr, sizeof(t_corr));
        out.lib_ws_bytes = plat->GetLibApiWorkSpaceSize();
        return out;
    }();
    return t;
}

// A row copy of the chunk kernel moves 64 floats per row with 32-byte DataCopy blocks, so every
// per-row stride must be a 32-byte multiple.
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

// The chunk kernel serves the prefill of the decoder-shaped GDN only; everything else (decode,
// replay, keep, KDA, snapshots, other head sizes, unaligned views) keeps the value kernel.
bool gdn_chunk_supported(const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v,
        const ggml_tensor * g, const ggml_tensor * beta, const ggml_tensor * state,
        const ggml_tensor * dst, const ggml_tensor * pend_k, uint32_t k_snap) {
    if (pend_k != nullptr || k_snap != 1) {
        return false;
    }
    if (v->ne[0] != GDN_CHUNK_D || q->ne[0] != GDN_CHUNK_D) {
        return false;
    }
    if (g->ne[0] != 1) {   // kda
        return false;
    }
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];
    const int64_t n_heads  = v->ne[1];
    if (n_tokens < GDN_CHUNK_C || (n_tokens % GDN_CHUNK_C) != 0) {
        return false;
    }
    // One block per (head, sequence) pair drives one AIC; below ~16 pairs the Cube is too idle and
    // the value kernel (which also splits state rows across cores) is faster at every token count.
    if (n_heads <= 0 || n_seqs <= 0 || q->ne[1] <= 0 || (uint64_t) n_heads * n_seqs > 1024 ||
        (uint64_t) n_heads * n_seqs < 16) {
        return false;
    }
    if (!gdn_chunk_stride_ok(q, 1) || !gdn_chunk_stride_ok(q, 2) || !gdn_chunk_stride_ok(q, 3) ||
        !gdn_chunk_stride_ok(k, 1) || !gdn_chunk_stride_ok(k, 2) || !gdn_chunk_stride_ok(k, 3) ||
        !gdn_chunk_stride_ok(v, 1) || !gdn_chunk_stride_ok(v, 2) || !gdn_chunk_stride_ok(v, 3)) {
        return false;
    }
    // g/beta: one scalar per token. The kernel copies the [C, H] gate block of a chunk in one
    // 1-D DataCopy when the layout is the contiguous [1, H, T, B] one, which needs a 32-byte
    // aligned sequence start; other strides fall back to per-token scalar reads.
    if (g->nb[0] != sizeof(float) || beta->nb[0] != sizeof(float) ||
        g->nb[3] % 32 != 0 || beta->nb[3] % 32 != 0 ||
        g->nb[1] > UINT32_MAX || g->nb[2] > UINT32_MAX || g->nb[3] > UINT32_MAX ||
        beta->nb[1] > UINT32_MAX || beta->nb[2] > UINT32_MAX || beta->nb[3] > UINT32_MAX) {
        return false;
    }
    // state is contiguous [S, S, H, n_seqs] (the op asserts it); the kernel walks it as rows of S
    if (state->nb[1] != (size_t) GDN_CHUNK_D * sizeof(float) ||
        state->nb[2] != (size_t) GDN_CHUNK_D * GDN_CHUNK_D * sizeof(float) ||
        state->nb[3] != (size_t) GDN_CHUNK_D * GDN_CHUNK_D * n_heads * sizeof(float)) {
        return false;
    }
    // output: attention rows of S*H floats, which is what the value kernel assumes too
    if (dst->nb[0] != sizeof(float) || dst->nb[1] != (size_t) GDN_CHUNK_D * n_heads * sizeof(float)) {
        return false;
    }
    return true;
}

void ggml_cann_gdn_chunk(ggml_backend_cann_context & ctx, const ggml_tensor * dst,
        const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v, const ggml_tensor * g,
        const ggml_tensor * beta, const ggml_tensor * state, void * state_out) {
    const gdn_chunk_host_tiling & tiling = gdn_chunk_get_tiling();

    gdn_chunk_params p = {};
    p.n_heads   = (uint32_t) v->ne[1];
    p.n_k_heads = (uint32_t) q->ne[1];
    p.n_seqs    = (uint32_t) v->ne[3];
    p.n_chunks  = (uint32_t) (v->ne[2] / GDN_CHUNK_C);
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

    ggml_cann_pool_alloc ws_alloc(ctx.pool(), (size_t) n_blocks * GDN_CHUNK_WS_END);
    ggml_cann_pool_alloc tiling_alloc(ctx.pool(), sizeof(tiling.slots));
    ggml_cann_pool_alloc sys_alloc(ctx.pool(), tiling.lib_ws_bytes > 0 ? tiling.lib_ws_bytes : 1024);

    ACL_CHECK(aclrtMemcpyAsync(tiling_alloc.get(), sizeof(tiling.slots), tiling.slots, sizeof(tiling.slots),
            ACL_MEMCPY_HOST_TO_DEVICE, ctx.stream()));

    uint64_t words[GDN_CHUNK_PARAM_WORDS] = {};
    memcpy(words, &p, sizeof(p));

    const uint32_t ret = gdn_chunk_kernel(n_blocks, 0, ctx.stream(),
            q->data, k->data, v->data, g->data, beta->data, state->data, dst->data, state_out,
            ws_alloc.get(), tiling_alloc.get(), sys_alloc.get(),
            words[0], words[1], words[2], words[3], words[4], words[5],
            words[6], words[7], words[8], words[9], words[10], words[11]);

    if (ret != 0) {
        GGML_ABORT("CANN: failed to launch gdn_chunk_kernel, ret = %u", ret);
    }
}

} // namespace
#endif // ASCEND_910B

void ggml_cann_gated_delta_net_fused(ggml_backend_cann_context & ctx, ggml_tensor * dst,
        void * state_out, int64_t slot_stride) {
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

#if defined(ASCEND_310P)
    // Prefill with a full chunk count and the scalar gate runs 2.7x faster on the
    // chunked kernel; the sequential vector kernel keeps everything else
    // (decode, replay, snapshots, kda=1, short/tail shapes and views).
    if (gdn_chunk_supported(dst)) {
        if (gdn_chunk_launch(ctx, dst, state_out)) {
            return;
        }
    }
#endif

    const int64_t s = v->ne[0];

    gdn_kernel_params p = {};

    p.s        = (uint32_t) s;
    p.h        = (uint32_t) v->ne[1];
    p.hk       = (uint32_t) q->ne[1];
    p.n_tokens = (uint32_t) v->ne[2];
    p.n_seqs   = (uint32_t) v->ne[3];
    p.g0       = (uint32_t) g->ne[0];
    p.k_snap   = (uint32_t) ggml_get_op_params_i32(dst, 0);

#if defined(ASCEND_910B)
    // Prefill on the chunked Cube kernel; every other shape keeps the value kernel below.
    if (gdn_chunk_enabled() && gdn_chunk_supported(q, k, v, g, beta, state, dst, pend_k, p.k_snap)) {
        ggml_cann_gdn_chunk(ctx, dst, q, k, v, g, beta, state, state_out);
        return;
    }
#endif
    const int32_t n_pend = pend_k != nullptr ? ggml_get_op_params_i32(dst, 1) : 0;
    p.n_pend   = n_pend > 0 ? (uint32_t) n_pend : 0;
    p.keep     = (pend_k != nullptr && ggml_get_op_params_i32(dst, 2) != 0) ? 1 : 0;
    p.scale    = 1.0f / sqrtf((float) s);
    GGML_ASSERT(slot_stride >= 0 && slot_stride <= (int64_t) UINT32_MAX);
    p.dst_slot_stride = (uint32_t) slot_stride;

    // The recurrence is independent per state row, so the rows of a pair can be split over more blocks when there are fewer pairs than vector cores. row_split divides s / 8, so each block keeps a multiple of 8 rows.
    const uint32_t pairs = p.h * p.n_seqs;
    p.row_split = 1;
    const int32_t cores = ggml_cann_core_count(ctx.device, ACL_DEV_ATTR_VECTOR_CORE_NUM, 1);
    // Splitting duplicates the small row loads, so it only pays off with enough per-token work; decode (one token) is dominated by the state copy and runs better unsplit.
    const uint32_t n_tokens_total = p.n_tokens + p.n_pend;
    if (n_tokens_total >= 8 && pairs > 0 && pairs < (uint32_t) cores) {
        const uint32_t max_split = (uint32_t) s / 8;
        // keep all blocks in a single scheduling wave
        const uint32_t want      = (uint32_t) cores / pairs;
        for (uint32_t d = 1; d <= want && d <= max_split; ++d) {
            if (max_split % d == 0) {
                p.row_split = d;
            }
        }
    }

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

    const uint32_t ret = gdn_kernel(
            n_blocks, 0, ctx.stream(),
            q->data, k->data, v->data, g->data, beta->data, state->data,
            pend_k  != nullptr ? pend_k->data  : nullptr,
            pend_v  != nullptr ? pend_v->data  : nullptr,
            pend_gb != nullptr ? pend_gb->data : nullptr,
            n_rep   != nullptr ? n_rep->data   : nullptr,
            dst->data, state_out,
            words[0], words[1], words[2], words[3], words[4], words[5],
            words[6], words[7], words[8], words[9], words[10], words[11],
            words[12], words[13], words[14], words[15], words[16], words[17],
            words[18]);

    if (ret != 0) {
        GGML_ABORT("CANN: failed to launch gdn_kernel, ret = %u", ret);
    }
}

void ggml_cann_gated_delta_net(ggml_backend_cann_context & ctx, ggml_tensor * dst) {
    ggml_cann_gated_delta_net_fused(ctx, dst, nullptr, 0);
}

#endif // ASCEND_910B || ASCEND_310P
