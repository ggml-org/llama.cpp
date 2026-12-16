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

// Chunked GDN prefill kernel for Ascend310P3 (dav-m200). Only built for 310P
// (kernels/CMakeLists.txt) and only launched from kernels/gdn.cpp for the
// scalar-gate prefill shapes the chunk formulation supports.
//
// One combined-AICORE kernel (dav-m200 has no MIX / cross-core flags). One block
// per (sequence, value head) pair; the block loops over n_chunks chunk-steps in
// one launch and carries the recurrent state M = S^T in f32 through the loop.
//
// Chunk math (kda=0 scalar gate, C=64 tokens, d=S_v=128):
//   c_t = cumsum(g)                       (<= 0)
//   dec[t][r] = exp(min(c_t - c_r, 0))    (<= 1, f32)
//   G_kk[t][r] = k_t . k_r                (raw Gram, Cube)
//   G_qk[t][r] = q_t . k_r * scale
//   L[t][p]   = dec[t][p] * G_kk[t][p] * [p < t]
//   Gqk_d[t][r] = dec[t][r] * G_qk[t][r] * [r <= t]
//   P_k[t][j] = sum_i k_t[i] M[j][i]      (raw K)
//   P_q[t][j] = sum_i q_t[i] M[j][i] * scale
//   Delta[t]  = beta_t*(v_t - exp(c_t)*P_k[t])
//   D         = (I + L)^-1 Delta          (Vector forward substitution, f32)
//   K'[r]     = exp(c_C - c_r) * k_r      (<= k_r)
//   OUT[t]    = exp(c_t)*P_q[t] + sum_{r<=t} Gqk_d[t][r] D[r]
//   M_new     = exp(c_C)*M + sum_r D[r] (x) K'[r]
//
// Span robustness (why this form and not the exp(c_t-c_C) one): the decay is
// applied per element in f32 before the f16 split -- the same form the solve's L
// matrix uses -- and exp(c_C-c_r) is folded into K'. Every f16 operand (K,
// Q*scale, M, Gqk_d, D, K') is bounded by an O(1) value for any per-chunk log
// gate span. The earlier factorisation (raw G_qk, exp(c_C-c_r) on D,
// exp(c_t-c_C) on the GEMM output) holds only while the span stays inside the
// f16 range (~10) and produced inf*0 = NaN on the perf sweep's -20 gate.
//
// NT-only Cube form (dav-m200: no transA, transB=0 broken for N>64):
//   GEMM1 G_kk  = K   * K^T   (64,64,128)   mmGram
//   GEMM2 G_qk  = Q   * K^T   (64,64,128)   mmGram
//   GEMM3 P_k   = K   * M^T   (64,128,128)  mmProj
//   GEMM4 P_q   = Q   * M^T   (64,128,128)  mmProj
//   GEMM6 OUTi  = Gqk_d * D^T (64,128,64)   mmOut
//   GEMM7 U2    = D^T * K'^T  (128,128,64)  mmOut
// (GEMM5, the solve GEMM, is the Vector forward substitution.)
//
// Operands f16 hi/lo, 3 accumulating IterateAll passes into f32 GM (AtomicAdd).
// Every GEMM re-issues SetOrgShape/SetSingleShape/SetTensorA/SetTensorB before
// IterateAll; each of the 3 Matmul objects owns a private SetLocalWorkspace.
#include "kernel_operator.h"
#include "adv_api/matmul/matmul_intf.h"

#include "gdn_chunk310p.h"

using namespace AscendC;

namespace {

constexpr int32_t C = 64;    // chunk length (tokens)
constexpr int32_t D = 128;   // S_v == head dim

// ---- per-pair GM workspace layout (bytes) -------------------------------
constexpr uint32_t OFF_K_HI = 0;             // [C,D] f16 16K
constexpr uint32_t OFF_K_LO = 16384;
constexpr uint32_t OFF_Q_HI = 32768;         // [C,D] f16 16K
constexpr uint32_t OFF_Q_LO = 49152;
constexpr uint32_t OFF_M_HI = 65536;         // [D,D] f16 32K
constexpr uint32_t OFF_M_LO = 98304;
constexpr uint32_t OFF_KT_HI = 131072;       // [D,C] f16 16K  (K'^T for GEMM7)
constexpr uint32_t OFF_KT_LO = 147456;
constexpr uint32_t OFF_GQK_HI = 163840;      // [C,C] f16  8K  (decayed, masked G_qk)
constexpr uint32_t OFF_GQK_LO = 172032;
constexpr uint32_t OFF_D_HI = 180224;        // [D,C] f16 16K  (D^T, unscaled)
constexpr uint32_t OFF_D_LO = 196608;
// cube results (f32); {Gkk,Gqk,Pk,Pq} unioned with {OUTi,U2}
constexpr uint32_t OFF_GKK = 212992;         // [C,C] f32 16K
constexpr uint32_t OFF_GQK = OFF_GKK + 16384;   // [C,C] f32 16K
constexpr uint32_t OFF_PK = OFF_GKK + 32768;    // [C,D] f32 32K
constexpr uint32_t OFF_PQ = OFF_GKK + 65536;    // [C,D] f32 32K  (live until phase C)
constexpr uint32_t OFF_OUTI = OFF_GKK;          // alias of Gkk+Gqk (dead) 32K
constexpr uint32_t OFF_U2 = OFF_GKK + 98304;    // fresh 64K, must not touch Pq
constexpr uint32_t OFF_MF32 = OFF_GKK + 163840; // [D,D] f32 64K persistent state

static_assert(OFF_MF32 + D * D * 4 <= GDN_CHUNK_WS_HEAD_BYTES, "workspace layout exceeds the per-pair region");

using AType = MatmulType<TPosition::GM, CubeFormat::ND, half, false>;
using BType = MatmulType<TPosition::GM, CubeFormat::ND, half, true>;
using CType = MatmulType<TPosition::GM, CubeFormat::ND, float>;

__aicore__ inline void CopyTiling(TCubeTiling &dst, const __gm__ uint8_t *src)
{
    const __gm__ uint32_t *s = reinterpret_cast<const __gm__ uint32_t *>(src);
    uint32_t *d = reinterpret_cast<uint32_t *>(&dst);
    for (uint32_t i = 0; i < sizeof(TCubeTiling) / sizeof(uint32_t); ++i) {
        d[i] = s[i];
    }
}

// Transpose [64,128] f16 -> [128,64] with nchwconv (16x16 blocks); 4 calls of repeat=8.
__aicore__ inline void TransposeF16_64x128(const LocalTensor<half> &dst, const LocalTensor<half> &src)
{
    for (int32_t rb = 0; rb < 4; ++rb) {
        LocalTensor<half> srcList[16];
        LocalTensor<half> dstList[16];
        for (int32_t i = 0; i < 16; ++i) {
            srcList[i] = src[(rb * 16 + i) * 128];
        }
        for (int32_t j = 0; j < 16; ++j) {
            dstList[j] = dst[rb * 16 + j * 64];
        }
        TransDataTo5HDParams p;
        p.repeatTimes = 8;
        p.srcRepStride = 1;   // 32B = 16 halves along the source row
        p.dstRepStride = 64;  // 16 dst rows x 64 halves = 2048B = 64 blocks
        p.dstHighHalf = false;
        p.srcHighHalf = false;
        TransDataTo5HD<half>(dstList, srcList, p);
    }
}

} // namespace

extern "C" __global__ __aicore__ void gdn_chunk_kernel(
    GM_ADDR qGm, GM_ADDR kGm, GM_ADDR vGm, GM_ADDR gGm, GM_ADDR betaGm,
    GM_ADDR stateInGm, GM_ADDR outGm, GM_ADDR stateOutGm, GM_ADDR wsGm, GM_ADDR tilingGm,
    uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3, uint64_t p4, uint64_t p5)
{
    // 310P only accepts the combined AI Core task type
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AICORE);

    gdn_chunk_params params;
    const uint64_t words[GDN_CHUNK_PARAM_WORDS] = { p0, p1, p2, p3, p4, p5 };
    __builtin_memcpy(&params, words, sizeof(params));

    const uint32_t pair = (uint32_t) GetBlockIdx();
    if (pair >= params.pairs) {
        return;
    }
    const uint32_t h   = params.h;
    const uint32_t hk  = params.hk;
    const uint32_t T   = params.n_tokens;
    const uint32_t nCh = params.n_chunks;
    const uint32_t head = pair % h;
    const uint32_t seq  = pair / h;
    const uint32_t hkh  = head % hk;

    // element offsets of this pair; the host only dispatches contiguous layouts
    const uint64_t qkBase    = (uint64_t) seq * (D * hk * T) + (uint64_t) hkh * D;
    const uint64_t qkStride  = (uint64_t) D * hk;
    const uint64_t vBase     = (uint64_t) seq * (D * h * T) + (uint64_t) head * D;
    const uint64_t vStride   = (uint64_t) D * h;
    const uint64_t gBase     = (uint64_t) seq * (h * T) + head;
    const uint64_t outBase   = (uint64_t) seq * (T * h * D) + (uint64_t) head * D;
    const uint64_t stateBase = (uint64_t) seq * (D * D * h) + (uint64_t) head * D * D;

    TCubeTiling tGram, tProj, tOut;
    CopyTiling(tGram, tilingGm);
    CopyTiling(tProj, tilingGm + 256);
    CopyTiling(tOut, tilingGm + 512);

    TPipe pipe;
    TBuf<TPosition::VECCALC> bufD, bufCC, bufF, bufT, bufS;
    TBuf<TPosition::VECCALC> wsGram, wsProj, wsOut;
    pipe.InitBuffer(bufD, 32 * 1024);
    pipe.InitBuffer(bufCC, 16 * 1024);
    pipe.InitBuffer(bufF, 16 * 1024);
    pipe.InitBuffer(bufT, 16 * 1024);
    pipe.InitBuffer(bufS, 8 * 1024);
    // One private SetLocalWorkspace region per Matmul object: sharing one region
    // across objects corrupts the previous object's in-flight L0C->GM copy-out.
    pipe.InitBuffer(wsGram, 32 * 1024);   // gram 2 x transLen(16K)
    pipe.InitBuffer(wsProj, 64 * 1024);   // proj 2 x transLen(32K)
    pipe.InitBuffer(wsOut, 32 * 1024);    // out  2 x transLen(16K)
    // total 128 KB Matmul + 88 KB vector = 216 KB of 248 KB usable

    LocalTensor<float> dF = bufD.Get<float>();       // 8192
    LocalTensor<float> ccF = bufCC.Get<float>();     // 4096
    LocalTensor<half> fH = bufF.Get<half>();         // 8192
    LocalTensor<float> fF = bufF.Get<float>();       // 4096 (alias of fH)
    LocalTensor<float> tF = bufT.Get<float>();       // 4096
    LocalTensor<half> tH = bufT.Get<half>();         // 8192 (alias of tF)
    LocalTensor<float> sF = bufS.Get<float>();       // 2048

    LocalTensor<float> cVec = sF[0];        // c_t
    LocalTensor<float> expVec = sF[64];     // exp(c_t)
    LocalTensor<float> rVec = sF[192];      // exp(c_C - c_t)
    LocalTensor<float> betaVec = sF[256];   // beta_t
    LocalTensor<float> gTile = sF[512];     // [C,8] strided g load
    LocalTensor<float> bTile = sF[1024];    // [C,8] strided beta load

    Matmul<AType, BType, CType, CType> mmGram;
    Matmul<AType, BType, CType, CType> mmProj;
    Matmul<AType, BType, CType, CType> mmOut;
    mmGram.SetSubBlockIdx(0);
    mmProj.SetSubBlockIdx(0);
    mmOut.SetSubBlockIdx(0);
    mmGram.Init(&tGram, &pipe);
    mmProj.Init(&tProj, &pipe);
    mmOut.Init(&tOut, &pipe);
    mmGram.SetLocalWorkspace(wsGram.Get<uint8_t>());
    mmProj.SetLocalWorkspace(wsProj.Get<uint8_t>());
    mmOut.SetLocalWorkspace(wsOut.Get<uint8_t>());

    // ---- global tensors ----
    __gm__ uint8_t *ws = wsGm + static_cast<uint64_t>(pair) * GDN_CHUNK_WS_HEAD_BYTES;
    auto setHalf = [&](GlobalTensor<half> &t, uint32_t off, uint32_t n) __aicore__ {
        t.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(ws + off), n);
    };
    auto setFloat = [&](GlobalTensor<float> &t, uint32_t off, uint32_t n) __aicore__ {
        t.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ws + off), n);
    };
    GlobalTensor<half> gKhi, gKlo, gQhi, gQlo, gMhi, gMlo, gKthi, gKtlo, gGqkhi, gGqklo, gDhi, gDlo;
    GlobalTensor<float> gGkk, gGqk, gPk, gPq, gOuti, gU2, gMf32;
    setHalf(gKhi, OFF_K_HI, C * D); setHalf(gKlo, OFF_K_LO, C * D);
    setHalf(gQhi, OFF_Q_HI, C * D); setHalf(gQlo, OFF_Q_LO, C * D);
    setHalf(gMhi, OFF_M_HI, D * D); setHalf(gMlo, OFF_M_LO, D * D);
    setHalf(gKthi, OFF_KT_HI, D * C); setHalf(gKtlo, OFF_KT_LO, D * C);
    setHalf(gGqkhi, OFF_GQK_HI, C * C); setHalf(gGqklo, OFF_GQK_LO, C * C);
    setHalf(gDhi, OFF_D_HI, D * C); setHalf(gDlo, OFF_D_LO, D * C);
    setFloat(gGkk, OFF_GKK, C * C); setFloat(gGqk, OFF_GQK, C * C);
    setFloat(gPk, OFF_PK, C * D); setFloat(gPq, OFF_PQ, C * D);
    setFloat(gOuti, OFF_OUTI, C * D); setFloat(gU2, OFF_U2, D * D);
    setFloat(gMf32, OFF_MF32, D * D);

    GlobalTensor<float> gQ, gK, gV, gG, gBeta, gOut, gStateIn, gStateOut;
    gStateIn.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(stateInGm), (uint64_t) D * D * h * params.n_seqs);
    gStateOut.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(stateOutGm), (uint64_t) D * D * h * params.n_seqs);
    gQ.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(qGm), (uint64_t) D * hk * T * params.n_seqs);
    gK.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(kGm), (uint64_t) D * hk * T * params.n_seqs);
    gV.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(vGm), (uint64_t) D * h * T * params.n_seqs);
    gOut.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outGm), (uint64_t) D * h * T * params.n_seqs);
    gG.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gGm), (uint64_t) h * T * params.n_seqs);
    gBeta.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(betaGm), (uint64_t) h * T * params.n_seqs);

    const float scale = params.scale;

    auto copyInRows = [&](const LocalTensor<float> &dst, const GlobalTensor<float> &src, uint64_t base,
                          uint64_t stride, uint32_t t0, uint32_t rows, uint32_t dstOff) __aicore__ {
        DataCopyParams p(static_cast<uint16_t>(rows), static_cast<uint16_t>(D * 4 / 32),
            static_cast<uint16_t>((stride - D) * 4 / 32), 0);
        DataCopy(dst[dstOff], src[base + (uint64_t) t0 * stride], p);
    };
    auto copyOutRows = [&](const GlobalTensor<float> &dst, const LocalTensor<float> &src, uint32_t t0,
                           uint32_t rows, uint32_t srcOff) __aicore__ {
        DataCopyParams p(static_cast<uint16_t>(rows), static_cast<uint16_t>(D * 4 / 32), 0,
            static_cast<uint16_t>((vStride - D) * 4 / 32));
        DataCopy(dst[outBase + (uint64_t) t0 * vStride], src[srcOff], p);
    };
    // f32 [nElems] -> f16 hi in fH / lo in fH; nElems <= 4096 (f32 scratch = tF)
    // NOTE: every V->MTE3 edge below is a PipeBarrier<PIPE_ALL>. On dav-m200 a
    // PipeBarrier<PIPE_V> only drains the vector pipe, so the MTE3 read of the
    // same UB buffer races the vector writes.
    auto splitOne = [&](const LocalTensor<float> &src, uint32_t srcOff, const GlobalTensor<half> &dstHi,
                        const GlobalTensor<half> &dstLo, uint32_t n, const LocalTensor<float> &scratch) __aicore__ {
        Cast(fH, src[srcOff], RoundMode::CAST_NONE, static_cast<int32_t>(n));
        PipeBarrier<PIPE_ALL>();                 // V write -> MTE3 read
        DataCopy(dstHi, fH, n);
        PipeBarrier<PIPE_ALL>();                 // MTE3 read -> V write of fH
        Cast(scratch, fH, RoundMode::CAST_NONE, static_cast<int32_t>(n));
        Sub(scratch, src[srcOff], scratch, static_cast<int32_t>(n));
        Cast(fH, scratch, RoundMode::CAST_NONE, static_cast<int32_t>(n));
        PipeBarrier<PIPE_ALL>();                 // V write -> MTE3 read
        DataCopy(dstLo, fH, n);
        PipeBarrier<PIPE_ALL>();                 // MTE3 read -> caller's next V write
    };
    // full [64,128] f32 tile -> hi/lo f16 (+ transposed copies)
    auto splitFull = [&](const LocalTensor<float> &src, const GlobalTensor<half> &dstHi,
                         const GlobalTensor<half> &dstLo, bool trans, const GlobalTensor<half> &dstHiT,
                         const GlobalTensor<half> &dstLoT) __aicore__ {
        Cast(fH, src, RoundMode::CAST_NONE, 4096);
        Cast(fH[4096], src[4096], RoundMode::CAST_NONE, 4096);
        PipeBarrier<PIPE_ALL>();                 // V write -> MTE3 read
        DataCopy(dstHi, fH, 8192);
        if (trans) {
            PipeBarrier<PIPE_ALL>();             // MTE3 read -> V read (transpose) of fH
            TransposeF16_64x128(tH, fH);
            PipeBarrier<PIPE_ALL>();             // V write -> MTE3 read
            DataCopy(dstHiT, tH, 8192);
        }
        PipeBarrier<PIPE_ALL>();                 // MTE3 reads of fH done -> V overwrites fH
        Cast(tF, fH, RoundMode::CAST_NONE, 4096);
        Sub(tF, src, tF, 4096);
        Cast(fH, tF, RoundMode::CAST_NONE, 4096);
        Cast(tF, fH[4096], RoundMode::CAST_NONE, 4096); // NB: fH[4096..] still holds hi
        Sub(tF, src[4096], tF, 4096);
        Cast(fH[4096], tF, RoundMode::CAST_NONE, 4096);
        PipeBarrier<PIPE_ALL>();                 // V write -> MTE3 read
        DataCopy(dstLo, fH, 8192);
        if (trans) {
            PipeBarrier<PIPE_ALL>();             // MTE3 read -> V read (transpose) of fH
            TransposeF16_64x128(tH, fH);
            PipeBarrier<PIPE_ALL>();             // V write -> MTE3 read
            DataCopy(dstLoT, tH, 8192);
        }
        PipeBarrier<PIPE_ALL>();
    };
    // f32 [64,128] tile -> transposed [128,64] f16 hi/lo only (no plain copy)
    auto splitTrans = [&](const LocalTensor<float> &src, const GlobalTensor<half> &dstHiT,
                          const GlobalTensor<half> &dstLoT) __aicore__ {
        Cast(fH, src, RoundMode::CAST_NONE, 4096);
        Cast(fH[4096], src[4096], RoundMode::CAST_NONE, 4096);
        PipeBarrier<PIPE_ALL>();                 // V write -> V read (transpose)
        TransposeF16_64x128(tH, fH);
        PipeBarrier<PIPE_ALL>();                 // V write -> MTE3 read
        DataCopy(dstHiT, tH, 8192);
        PipeBarrier<PIPE_ALL>();                 // MTE3 read -> V overwrite of tF/tH
        Cast(tF, fH, RoundMode::CAST_NONE, 4096);
        Sub(tF, src, tF, 4096);
        Cast(fH, tF, RoundMode::CAST_NONE, 4096);
        Cast(tF, fH[4096], RoundMode::CAST_NONE, 4096); // NB: fH[4096..] still holds hi
        Sub(tF, src[4096], tF, 4096);
        Cast(fH[4096], tF, RoundMode::CAST_NONE, 4096);
        PipeBarrier<PIPE_ALL>();                 // V write -> V read (transpose)
        TransposeF16_64x128(tH, fH);
        PipeBarrier<PIPE_ALL>();                 // V write -> MTE3 read
        DataCopy(dstLoT, tH, 8192);
        PipeBarrier<PIPE_ALL>();
    };
    auto buildRowTile = [&](const LocalTensor<float> &vec, uint32_t t0, uint32_t rows) __aicore__ {
        for (uint32_t i = 0; i < rows; ++i) {
            Duplicate(tF[i * D], vec.GetValue(t0 + i), D);
        }
    };
    auto buildTri = [&](const LocalTensor<float> &dst, bool inclusive) __aicore__ {
        Duplicate(dst, 0.0f, C * C);
        for (int32_t t = 0; t < C; ++t) {
            Duplicate(dst[t * C], 1.0f, inclusive ? (t + 1) : t);
        }
    };

    // One GEMM = 3 accumulating hi/lo passes. A full pipe barrier before every
    // IterateAll serialises the passes (the 310P multi-IterateAll workspace race).
    auto gemm3 = [&](auto &mm, const GlobalTensor<half> &aHi, const GlobalTensor<half> &aLo,
                     const GlobalTensor<half> &bHi, const GlobalTensor<half> &bLo, const GlobalTensor<float> &c,
                     int32_t M, int32_t N, int32_t K) __aicore__ {
        PipeBarrier<PIPE_ALL>();
        mm.SetOrgShape(M, N, K);
        mm.SetSingleShape(M, N, K);
        mm.SetTensorA(aHi, false); mm.SetTensorB(bHi, true); mm.IterateAll(c, 0);
        PipeBarrier<PIPE_ALL>();
        mm.SetTensorA(aLo, false); mm.SetTensorB(bHi, true); mm.IterateAll(c, 1);
        PipeBarrier<PIPE_ALL>();
        mm.SetTensorA(aHi, false); mm.SetTensorB(bLo, true); mm.IterateAll(c, 1);
    };

    PipeBarrier<PIPE_ALL>();
    for (uint32_t ch = 0; ch < nCh; ++ch) {
        const uint32_t t0 = ch * C;

        // ================= Vector phase A: per-token vectors =================
        {
            // The gate/beta column of 64 tokens is loaded as one strided tile when
            // the 8-head window [head&~7, +8) stays inside the head row (h % 8 == 0);
            // otherwise it is read token by token.
            float acc = 0.0f;
            if ((h & 7u) == 0) {
                const uint32_t hoff = head & ~7u;
                const uint32_t eoff = head & 7u;
                DataCopyParams pg(static_cast<uint16_t>(C), 1,
                    static_cast<uint16_t>((static_cast<int32_t>(h) - 8) * 4 / 32), 0);
                DataCopy(gTile, gG[gBase - head + hoff + (uint64_t) h * t0], pg);
                DataCopy(bTile, gBeta[gBase - head + hoff + (uint64_t) h * t0], pg);
                PipeBarrier<PIPE_ALL>();
                for (int32_t t = 0; t < C; ++t) {
                    acc += gTile.GetValue(t * 8 + eoff);
                    cVec.SetValue(t, acc);
                    betaVec.SetValue(t, bTile.GetValue(t * 8 + eoff));
                }
            } else {
                for (int32_t t = 0; t < C; ++t) {
                    acc += gG.GetValue(gBase + (uint64_t) (t0 + t) * h);
                    cVec.SetValue(t, acc);
                    betaVec.SetValue(t, gBeta.GetValue(gBase + (uint64_t) (t0 + t) * h));
                }
            }
            PipeBarrier<PIPE_ALL>();
            const float cLast = cVec.GetValue(C - 1);
            Exp(expVec, cVec, C);
            Adds(rVec, cVec, -cLast, C);
            Muls(rVec, rVec, -1.0f, C);
            Exp(rVec, rVec, C);
            PipeBarrier<PIPE_ALL>();
        }

        // ================= operand splits: K, Q, M ===========================
        {
            copyInRows(dF, gK, qkBase, qkStride, t0, C, 0);
            PipeBarrier<PIPE_ALL>();
            // K raw for GEMM1/GEMM3, and K' = exp(c_C-c_r)*K for the state GEMM7,
            // so the state's per-row decay rides on K instead of on D. Both the
            // raw K and K' operands are bounded by |k|.
            splitFull(dF, gKhi, gKlo, false, gKhi, gKlo);
            PipeBarrier<PIPE_ALL>();
            for (int32_t t = 0; t < C; ++t) {
                Muls(dF[t * D], dF[t * D], rVec.GetValue(t), D);   // K' row r *= exp(c_C-c_r)
            }
            PipeBarrier<PIPE_ALL>();
            splitTrans(dF, gKthi, gKtlo);
            PipeBarrier<PIPE_ALL>();

            copyInRows(dF, gQ, qkBase, qkStride, t0, C, 0);
            PipeBarrier<PIPE_ALL>();
            Muls(dF, dF, scale, C * D);
            PipeBarrier<PIPE_V>();
            splitFull(dF, gQhi, gQlo, false, gQhi, gQlo);
            PipeBarrier<PIPE_ALL>();

            for (uint32_t s = 0; s < 4; ++s) {
                const uint32_t off = s * 32 * D;
                if (ch == 0) {
                    DataCopy(dF, gStateIn[stateBase + off], 32 * D);
                } else {
                    DataCopy(dF, gMf32[off], 32 * D);
                }
                PipeBarrier<PIPE_ALL>();
                splitOne(dF, 0, gMhi[off], gMlo[off], 32 * D, tF);
                PipeBarrier<PIPE_ALL>();
            }
        }

        // ================= Cube phase 1: grams + projections =================
        {
            gemm3(mmGram, gKhi, gKlo, gKhi, gKlo, gGkk, C, C, D);
            gemm3(mmGram, gQhi, gQlo, gKhi, gKlo, gGqk, C, C, D);
            gemm3(mmProj, gKhi, gKlo, gMhi, gMlo, gPk, C, D, D);
            gemm3(mmProj, gQhi, gQlo, gMhi, gMlo, gPq, C, D, D);
        }
        PipeBarrier<PIPE_ALL>();

        // ================= Vector phase B: masks, Delta, solve, operands =====
        {
            // dec tile: dF = exp(min(c_t - c_r, 0)); then masked by strict triangle -> tF
            {
                // tF[t][r] = c_r : one repeat-broadcast of the 64-element c vector
                UnaryRepeatParams up;
                up.dstBlkStride = 1;
                up.srcBlkStride = 1;
                up.dstRepStride = 8;   // 8 blocks = 64 f32 = one row
                up.srcRepStride = 0;   // same 64 elements every repeat
                Adds(tF, cVec, 0.0f, static_cast<uint64_t>(C), static_cast<uint8_t>(C), up);
            }
            for (int32_t t = 0; t < C; ++t) {
                Duplicate(dF[t * C], cVec.GetValue(t), C);    // dF[t][r] = c_t
            }
            PipeBarrier<PIPE_V>();
            Sub(dF, dF, tF, C * C);
            Mins(dF, dF, 0.0f, C * C);
            Exp(dF, dF, C * C);
            buildTri(tF, false);
            PipeBarrier<PIPE_V>();
            Mul(tF, dF, tF, C * C);                           // dec_strict

            // L = dec_strict .* G_kk  -> ccF (kept through the solve)
            DataCopy(ccF, gGkk, C * C);
            PipeBarrier<PIPE_ALL>();
            Mul(ccF, ccF, tF, C * C);
            PipeBarrier<PIPE_ALL>();     // V read of tF done -> V overwrites tF

            // Gqk_d = dec_incl .* G_qk -> tF, then hi/lo f16. The decay is applied
            // per element in f32 before the split, so every operand of the
            // intra-chunk GEMM stays <= |G_qk| for any per-chunk gate span.
            buildTri(tF, true);
            PipeBarrier<PIPE_V>();
            Mul(dF, dF, tF, C * C);      // dF = dec_incl
            PipeBarrier<PIPE_ALL>();     // V read of the mask done -> MTE2 overwrites tF
            DataCopy(tF, gGqk, C * C);
            PipeBarrier<PIPE_ALL>();
            Mul(tF, tF, dF, C * C);      // tF = Gqk_d
            PipeBarrier<PIPE_ALL>();
            splitOne(tF, 0, gGqkhi, gGqklo, C * C, dF);
            PipeBarrier<PIPE_ALL>();

            // Delta = V - exp(c_t) * P_k (4 slices of 16 rows)
            for (uint32_t s = 0; s < 4; ++s) {
                const uint32_t roff = s * 16 * D;
                copyInRows(dF, gV, vBase, vStride, t0 + s * 16, 16, roff);
                DataCopy(fF, gPk[roff], 16 * D);
                PipeBarrier<PIPE_ALL>();
                buildRowTile(expVec, s * 16, 16);
                PipeBarrier<PIPE_V>();
                Mul(fF, fF, tF, 16 * D);
                Sub(dF[roff], dF[roff], fF, 16 * D);
                PipeBarrier<PIPE_ALL>();     // V reads dF done -> next MTE2 overwrites dF
            }
            PipeBarrier<PIPE_ALL>();

            // solve D = (I+L)^-1 Delta, per-row beta
            for (int32_t t = 0; t < C; ++t) {
                for (int32_t p = 0; p < t; ++p) {
                    const float coef = ccF.GetValue(t * C + p);
                    Axpy(dF[t * D], dF[p * D], -coef, D);
                }
                Muls(dF[t * D], dF[t * D], betaVec.GetValue(t), D);
            }
            PipeBarrier<PIPE_ALL>();
            // D^T for both the intra-chunk GEMM (B operand) and the state GEMM
            // (A operand). D is used unscaled: the per-row exp(c_C-c_r) decay is
            // carried by K' instead.
            splitTrans(dF, gDhi, gDlo);
            PipeBarrier<PIPE_ALL>();
        }

        // ================= Cube phase 2: intra-out + state update ============
        {
            gemm3(mmOut, gGqkhi, gGqklo, gDhi, gDlo, gOuti, C, D, C);
            gemm3(mmOut, gDhi, gDlo, gKthi, gKtlo, gU2, D, D, C);
        }
        PipeBarrier<PIPE_ALL>();

        // ================= Vector phase C: OUT and state update ==============
        {
            for (uint32_t s = 0; s < 4; ++s) {
                const uint32_t roff = s * 16 * D;
                DataCopy(dF, gPq[roff], 16 * D);
                DataCopy(fF, gOuti[roff], 16 * D);
                PipeBarrier<PIPE_ALL>();
                buildRowTile(expVec, s * 16, 16);
                PipeBarrier<PIPE_V>();
                Mul(dF, dF, tF, 16 * D);
                Add(dF, dF, fF, 16 * D);     // + already-decayed intra-chunk GEMM
                PipeBarrier<PIPE_ALL>();     // V write -> MTE3 read
                copyOutRows(gOut, dF, t0 + s * 16, 16, 0);
                PipeBarrier<PIPE_ALL>();
            }
            const float eC = expVec.GetValue(C - 1);
            for (uint32_t s = 0; s < 4; ++s) {
                const uint32_t off = s * 32 * D;
                DataCopy(dF, gU2[off], 32 * D);
                // chunk 0: the recurrent state still lives in the operator input
                // (gMf32 is only written by this kernel from chunk 0 onwards).
                if (ch == 0) {
                    DataCopy(fF, gStateIn[stateBase + off], 32 * D);
                } else {
                    DataCopy(fF, gMf32[off], 32 * D);
                }
                PipeBarrier<PIPE_ALL>();
                Muls(fF, fF, eC, 32 * D);
                Add(dF, dF, fF, 32 * D);
                PipeBarrier<PIPE_ALL>();     // V write -> MTE3 read
                DataCopy(gMf32[off], dF, 32 * D);
                splitOne(dF, 0, gMhi[off], gMlo[off], 32 * D, tF);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

    // ---- final state out ----
    for (uint32_t s = 0; s < 4; ++s) {
        const uint32_t off = s * 32 * D;
        DataCopy(dF, gMf32[off], 32 * D);
        PipeBarrier<PIPE_ALL>();
        DataCopy(gStateOut[stateBase + off], dF, 32 * D);
        PipeBarrier<PIPE_ALL>();
    }
    mmGram.End();
    mmProj.End();
    mmOut.End();
}
