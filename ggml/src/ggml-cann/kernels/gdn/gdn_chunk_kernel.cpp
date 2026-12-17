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

// Chunked GDN prefill kernel. One launch runs every 64-token chunk of one (head, sequence) pair; the 910B branch uses the MIX Cube/Vector cores, the 310P branch the combined AI core. CANN_ARCH_* in cann_arch.h selects the branch, so only one of them is compiled.
#include "kernel_operator.h"
#include "../../cann_arch.h"
#include "gdn_chunk_kernel.h"

#if CANN_ARCH_910B

// Chunked gated delta net (GDN) prefill kernel for dav-2201 (910B).
//
// One __mix__(1,2) launch runs every 64-token chunk of one (head, sequence) pair: the AIC runs the GEMMs on the Cube, the two AIVs split the value dimension (64 columns each) and run the decay masks, the triangular solve and the state update. The recurrent state stays in UB (f32) across chunks. Differences from the value kernel:
//
//   - strided q/k/v/g/beta input addressing: the op tensors are [S, H, T, n_seqs] views, so a (head, sequence) pair is not contiguous. g/beta are scalar-per-token and read with a strided DataCopyPad (the value kernel reads them one scalar at a time).
//   - O layout: the op packs the attention scores as [token][head][S], while the kernel produces a [64, S] tile per chunk. The Cube accumulates O in a per-block double-buffered f32 scratch tile and the AIVs copy chunk n-2's tile into the packed layout during phase 0 of chunk n, off the critical chain (the scratch parity cannot collide with the chunk being produced).
//   - the Gqk inclusive-lower mask is built in-kernel, and the final state is written to the snapshot tail of dst.
//
// Math (per chunk, C=64 tokens, d=128), identical to the value kernel:
//   c_t = cumsum(g), A_t = exp(c_t)
//   L[t,r]   = beta_t * exp(c_t-c_r) * (k_t.k_r)      r < t
//   Gqk[t,r] =             exp(c_t-c_r) * (q_t.k_r)   r <= t
//   Pk = A_t (K M^T), Pq = A_t (Q M^T);  Delta = beta (V - Pk)
//   (I+L) D = Delta (4-block forward substitution on the vector unit, f32 Cube corrections)
//   O = Pq + Gqk D ;  M <- exp(c_C) M + D^T Ks,  Ks = k exp(c_C-c_t)
//
// Flags (cross-core, 0x2 mode): AIV->AIC is the AND of both AIVs, AIC->AIV is a broadcast.
//   7 V0 done   8 grams done   9 D+Gqk written   10 state GEMM done   11 block solved
//   12 correction ready   13 projections done   14 intra done (O tile final)
// Flag 7 must be preceded by a PipeBarrier<PIPE_ALL>: a PIPE_MTE3 set does not order pending MTE3 writes on this part. Nothing may be set for chunk n+1 while chunk n's flag is in flight.

#define ASCENDC_CUBE_ONLY
#include "lib/matmul_intf.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t C = 64;    // chunk tokens
constexpr uint32_t D = 128;   // S_v
constexpr uint32_t H_D = 64;  // value columns per AIV
constexpr uint32_t E_CD = C * D;
constexpr uint32_t E_CC = C * C;
constexpr uint32_t E_MH = D * D / 2;  // half state
constexpr uint32_t E_CH = C * H_D;    // half tile

constexpr uint32_t K3D = 3 * D;  // 384, GEMM K for gram/proj (hi/lo K-concat)
constexpr uint32_t K3C = 3 * C;  // 192, GEMM K for intra/state

// per-block GM workspace (bytes). The f32 gram and solve scratch keep a 2x tile slot.
constexpr uint32_t SZ_F32  = sizeof(float);
constexpr uint32_t SZ_BF16 = sizeof(bfloat16_t);
constexpr uint32_t SZ_F32_CC  = C * C * SZ_F32;
constexpr uint32_t SZ_F32_CD  = C * D * SZ_F32;
constexpr uint32_t SZ_F32_DD  = D * D * SZ_F32;
constexpr uint32_t SZ_F32_C4D = (C / 4) * D * SZ_F32;
constexpr uint32_t SZ_BF16_CC  = C * C * SZ_BF16;
constexpr uint32_t SZ_BF16_CD  = C * D * SZ_BF16;
constexpr uint32_t SZ_BF16_C3D = C * K3D * SZ_BF16;
constexpr uint32_t SZ_BF16_3CD = K3C * D * SZ_BF16;
constexpr uint32_t SZ_BF16_D3D = D * K3D * SZ_BF16;

constexpr uint32_t WS_GKK   = 0;
constexpr uint32_t WS_GQK   = WS_GKK + 2 * SZ_F32_CC;   // [C,C] f32, 2x slot
constexpr uint32_t WS_PK    = WS_GQK + 2 * SZ_F32_CC;   // [C,D] f32
constexpr uint32_t WS_PQ    = WS_PK + SZ_F32_CD;        // [C,D] f32, O scratch parity 0
constexpr uint32_t WS_OINT  = WS_PQ + SZ_F32_CD;        // [C,D] f32, O scratch parity 1
constexpr uint32_t WS_U2    = WS_OINT + SZ_F32_CD;      // [D,D] f32
constexpr uint32_t WS_Q     = WS_U2 + SZ_F32_DD;        // [C,3D] bf16, A [hi|lo|hi]
constexpr uint32_t WS_K     = WS_Q + SZ_BF16_C3D;       // [C,3D] bf16, A [hi|lo|hi]
constexpr uint32_t WS_KB    = WS_K + SZ_BF16_C3D;       // [C,3D] bf16, B [hi|hi|lo]
constexpr uint32_t WS_KS    = WS_KB + SZ_BF16_C3D;      // [3C,D] bf16, B [hi|hi|lo]
constexpr uint32_t WS_M     = WS_KS + SZ_BF16_3CD;      // [D,3D] bf16, B [hi|hi|lo]
constexpr uint32_t WS_DI    = WS_M + SZ_BF16_D3D;       // intra operands, separate hi/lo
constexpr uint32_t WS_GQKIH = WS_DI;                    // [C,C] bf16, intra A hi
constexpr uint32_t WS_GQKIL = WS_GQKIH + SZ_BF16_CC;    // [C,C] bf16, intra A lo
constexpr uint32_t WS_DIH   = WS_GQKIL + SZ_BF16_CC;    // [C,D] bf16, intra B hi
constexpr uint32_t WS_DIL   = WS_DIH + SZ_BF16_CD;      // [C,D] bf16, intra B lo
constexpr uint32_t WS_DS    = WS_DIL + SZ_BF16_CD;      // [3C,D] bf16, A [hi|lo|hi]
constexpr uint32_t WS_DALL  = WS_DS + SZ_BF16_3CD;      // [C,D] f32, 2x slot, solved blocks of D
constexpr uint32_t WS_LF    = WS_DALL + 2 * SZ_F32_CD;  // [C,C] f32, full L
constexpr uint32_t WS_C1    = WS_LF + SZ_F32_CC;        // [C/4,D] f32, 2x slot
constexpr uint32_t WS_QS    = WS_C1 + 2 * SZ_F32_C4D;   // [C,3D] bf16, A [hi|lo|hi], q*kScaleQ*exp(c_t)
constexpr uint32_t WS_END   = WS_QS + SZ_BF16_C3D;

static_assert(WS_END == GDN_CHUNK_WS_END, "gdn chunk workspace layout does not match the host allocation");

constexpr float kScaleQ = 0.08838834764831845f;  // 1/sqrt(128)

constexpr uint32_t TILING_SLOT = 1024;
constexpr uint32_t T_GP = 0, T_INTRA = 1, T_STATE = 2, T_CORR = 3;

// UB small-area layout (floats), 1024 floats total
constexpr uint32_t SS_G = 0, SS_C = 64, SS_A = 128, SS_BETA = 192, SS_F = 256, SS_ROW = 320,
                   SS_ROW2 = 384, SS_ACC = 448;   // 448 + 4*64 = 704

__aicore__ inline void CopyTiling(TCubeTiling* tiling, __gm__ uint8_t* tilingGM)
{
    uint32_t* ptr = reinterpret_cast<uint32_t*>(tiling);
    auto tiling32 = reinterpret_cast<__gm__ uint32_t*>(tilingGM);
    for (uint32_t i = 0; i < sizeof(TCubeTiling) / sizeof(uint32_t); i++, ptr++) {
        *ptr = *(tiling32 + i);
    }
}

// f32 -> bf16 hi/lo split (round-to-nearest-even)
__aicore__ inline void SplitHiLo(const LocalTensor<bfloat16_t>& hi, const LocalTensor<bfloat16_t>& lo,
                                 const LocalTensor<float>& src, const LocalTensor<float>& tmp, uint32_t n)
{
    Cast(hi, src, RoundMode::CAST_RINT, n);
    Cast(tmp, hi, RoundMode::CAST_NONE, n);
    Sub(tmp, src, tmp, n);
    Cast(lo, tmp, RoundMode::CAST_RINT, n);
}

// ---------------------------------------------------------------------------
// Cube side: full-width operands written by both AIVs
// ---------------------------------------------------------------------------
using MmIn = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bfloat16_t>;
using MmOut = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>;
using MmObj = Matmul<MmIn, MmIn, MmOut>;
// f32 operands for the 4-block solve correction: no hi/lo split and more accurate than the bf16 hi/lo 3-pass it replaces
using MmInF = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>;
using MmObjF = Matmul<MmInF, MmInF, MmOut>;

template <typename MM>
__aicore__ inline void GemmF1(MM& mm, int32_t orgM, int32_t orgN, int32_t orgK,
                              const GlobalTensor<float>& a, const GlobalTensor<float>& b,
                              const GlobalTensor<float>& cg, bool ta, bool tb)
{
    mm.SetOrgShape(orgM, orgN, orgK, orgK);
    mm.SetTail(orgM, orgN, orgK);
    mm.SetTensorA(a, ta);
    mm.SetTensorB(b, tb);
    mm.IterateAll(cg, 0);
}

// one IterateAll: hi*hi + lo*hi + hi*lo, from K-concatenated operands
template <typename MM>
__aicore__ inline void Gemm1(MM& mm, int32_t orgM, int32_t orgN, int32_t orgK,
                             const GlobalTensor<bfloat16_t>& a, const GlobalTensor<bfloat16_t>& b,
                             const GlobalTensor<float>& cg, bool ta, bool tb)
{
    mm.SetOrgShape(orgM, orgN, orgK, orgK);
    mm.SetTail(orgM, orgN, orgK);
    mm.SetTensorA(a, ta);
    mm.SetTensorB(b, tb);
    mm.IterateAll(cg, 0);
}

// three accumulating IterateAlls: hi*hi + lo*hi + hi*lo added on top of what the C tile already holds in GM (the projection already wrote O's Pq term there)
template <typename MM>
__aicore__ inline void Gemm3A(MM& mm, int32_t orgM, int32_t orgN, int32_t orgK,
                              const GlobalTensor<bfloat16_t>& ah, const GlobalTensor<bfloat16_t>& al,
                              const GlobalTensor<bfloat16_t>& bh, const GlobalTensor<bfloat16_t>& bl,
                              const GlobalTensor<float>& cg, bool ta, bool tb)
{
    mm.SetOrgShape(orgM, orgN, orgK, orgK);
    mm.SetTail(orgM, orgN, orgK);
    mm.SetTensorA(ah, ta);
    mm.SetTensorB(bh, tb);
    mm.IterateAll(cg, 1);
    mm.SetOrgShape(orgM, orgN, orgK, orgK);
    mm.SetTail(orgM, orgN, orgK);
    mm.SetTensorA(al, ta);
    mm.SetTensorB(bh, tb);
    mm.IterateAll(cg, 1);
    mm.SetOrgShape(orgM, orgN, orgK, orgK);
    mm.SetTail(orgM, orgN, orgK);
    mm.SetTensorA(ah, ta);
    mm.SetTensorB(bl, tb);
    mm.IterateAll(cg, 1);
}

__aicore__ inline void RunCube(__gm__ uint8_t* wh, __gm__ uint8_t* tilingGm, uint32_t nChunks,
                               AscendC::TPipe* pipe)
{
    TCubeTiling tGP, tIntra, tState, tCorr;
    CopyTiling(&tGP, tilingGm + T_GP * TILING_SLOT);
    CopyTiling(&tIntra, tilingGm + T_INTRA * TILING_SLOT);
    CopyTiling(&tState, tilingGm + T_STATE * TILING_SLOT);
    CopyTiling(&tCorr, tilingGm + T_CORR * TILING_SLOT);

    MmObj mmGP, mmIntra, mmState;
    MmObjF mmCorr;
    REGIST_MATMUL_OBJ(pipe, GetSysWorkSpacePtr(), mmState, &tState, mmIntra, &tIntra, mmGP, &tGP, mmCorr,
                      &tCorr);
    mmGP.SetOrgShape(C, D, K3D, K3D);
    mmIntra.SetOrgShape(C, D, C, C);
    mmState.SetOrgShape(D, D, K3C, K3C);
    mmCorr.SetOrgShape(C / 4, D, C, C);

    auto asBf = [](__gm__ uint8_t* p) { return reinterpret_cast<__gm__ bfloat16_t*>(p); };

    GlobalTensor<bfloat16_t> qOp, qsOp, kOp, kOpB, ksOp, mOp, dOpS;
    GlobalTensor<bfloat16_t> gqkIh, gqkIl, dIh, dIl;
    GlobalTensor<float> dAll, lf;
    GlobalTensor<float> gkk, gqk, pk, u2, c1;
    qOp.SetGlobalBuffer(asBf(wh + WS_Q), C * K3D);
    qsOp.SetGlobalBuffer(asBf(wh + WS_QS), C * K3D);
    kOp.SetGlobalBuffer(asBf(wh + WS_K), C * K3D);
    kOpB.SetGlobalBuffer(asBf(wh + WS_KB), C * K3D);
    ksOp.SetGlobalBuffer(asBf(wh + WS_KS), K3C * D);
    mOp.SetGlobalBuffer(asBf(wh + WS_M), D * K3D);
    gqkIh.SetGlobalBuffer(asBf(wh + WS_GQKIH), E_CC);
    gqkIl.SetGlobalBuffer(asBf(wh + WS_GQKIL), E_CC);
    dIh.SetGlobalBuffer(asBf(wh + WS_DIH), E_CD);
    dIl.SetGlobalBuffer(asBf(wh + WS_DIL), E_CD);
    dOpS.SetGlobalBuffer(asBf(wh + WS_DS), K3C * D);
    dAll.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + WS_DALL), E_CD);
    lf.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + WS_LF), E_CC);
    c1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + WS_C1), (C / 4) * D);
    gkk.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + WS_GKK), E_CC);
    gqk.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + WS_GQK), E_CC);
    pk.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + WS_PK), E_CD);
    u2.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + WS_U2), D * D);
    // O scratch, double buffered by chunk parity (parity 0 at WS_PQ, parity 1 at WS_OINT)
    GlobalTensor<float> oScr;
    oScr.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + WS_PQ), 2 * E_CD);

    for (uint32_t n = 0; n < nChunks; ++n) {
        CrossCoreWaitFlag<0x2>(7);   // V0 done on BOTH AIVs: operands ready
        Gemm1(mmGP, C, C, K3D, kOp, kOpB, gkk, false, true);
        Gemm1(mmGP, C, C, K3D, qOp, kOpB, gqk, false, true);
        CrossCoreSetFlag<0x2, PIPE_FIX>(8);   // grams done: L / Gqk masks can start
        // the Q projection uses the exp(c_t)-scaled q layout and writes O's first term straight into the scratch tile (parity of the chunk), so O needs no vector work and no pq round trip
        GlobalTensor<float> oT = oScr[(n & 1u) * E_CD];
        Gemm1(mmGP, C, D, K3D, kOp, mOp, pk, false, true);
        Gemm1(mmGP, C, D, K3D, qsOp, mOp, oT, false, true);
        CrossCoreSetFlag<0x2, PIPE_FIX>(13);  // projections done: Delta can start
        // three correction rounds for the 4-block solve: c1 = L[rows of block b+1, 0:C] * dAll[0:C] with one f32 IterateAll; dAll's unsolved rows are zero so this is exactly sum_{j<=b} L_{b+1,j} D_j.
        CrossCoreWaitFlag<0x2>(11);  // block b solved + written to dAll
        GemmF1(mmCorr, C / 4, D, C, lf[(C / 4) * C], dAll, c1, false, false);
        CrossCoreSetFlag<0x2, PIPE_FIX>(12);
        CrossCoreWaitFlag<0x2>(11);
        GemmF1(mmCorr, C / 4, D, C, lf[(2 * C / 4) * C], dAll, c1, false, false);
        CrossCoreSetFlag<0x2, PIPE_FIX>(12);
        CrossCoreWaitFlag<0x2>(11);
        GemmF1(mmCorr, C / 4, D, C, lf[(3 * C / 4) * C], dAll, c1, false, false);
        CrossCoreSetFlag<0x2, PIPE_FIX>(12);
        CrossCoreWaitFlag<0x2>(9);   // V1 done on BOTH AIVs: masked Gqk + D ready
        // state GEMM FIRST so the M update (the chain) does not wait for the intra (pure output)
        Gemm1(mmState, D, D, K3C, dOpS, ksOp, u2, true, false);
        CrossCoreSetFlag<0x2, PIPE_FIX>(10);  // state done: M update can start
        Gemm3A(mmIntra, C, D, C, gqkIh, gqkIl, dIh, dIl, oT, false, false);
        CrossCoreSetFlag<0x2, PIPE_FIX>(14);  // intra done: O tile final in the scratch
    }
    mmGP.End();
    mmIntra.End();
    mmState.End();
    mmCorr.End();
}

// ---------------------------------------------------------------------------
// Vector side, value-dim split: this AIV owns value columns [sub*64, sub*64+64)
// ---------------------------------------------------------------------------
class GdnVec {
public:
    __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR m0,
                                GM_ADDR o, GM_ADDR m1, __gm__ uint8_t* wsBlock, uint32_t sub, uint32_t h,
                                const gdn_chunk_params& p, AscendC::TPipe* pipe);
    __aicore__ inline void Phase0(uint32_t n);
    __aicore__ inline void Phase1(uint32_t n);
    __aicore__ inline void Phase2(uint32_t n);
    __aicore__ inline void Finish();

private:
    __aicore__ inline void SyncVtoS(int32_t id) { SetFlag<HardEvent::V_S>(id); WaitFlag<HardEvent::V_S>(id); }
    __aicore__ inline void SyncStoV(int32_t id) { SetFlag<HardEvent::S_V>(id); WaitFlag<HardEvent::S_V>(id); }
    __aicore__ inline void SyncMte2toV(int32_t id)
    {
        SetFlag<HardEvent::MTE2_V>(id);
        WaitFlag<HardEvent::MTE2_V>(id);
    }
    __aicore__ inline void SyncVtoMte3(int32_t id)
    {
        SetFlag<HardEvent::V_MTE3>(id);
        WaitFlag<HardEvent::V_MTE3>(id);
    }
    __aicore__ inline void SyncVtoMte2(int32_t id)
    {
        SetFlag<HardEvent::V_MTE2>(id);
        WaitFlag<HardEvent::V_MTE2>(id);
    }
    __aicore__ inline void SyncMte3toV(int32_t id)
    {
        SetFlag<HardEvent::MTE3_V>(id);
        WaitFlag<HardEvent::MTE3_V>(id);
    }

    // strided [rows, D] GM -> [rows, H_D] UB, columns [c0, c0+H_D)
    __aicore__ inline void CopyInColsF32S(const LocalTensor<float>& ub, const GlobalTensor<float>& gm,
                                          uint64_t row_off, uint32_t c0, uint32_t rows, uint32_t row_stride)
    {
        DataCopyParams p;
        p.blockCount = (uint16_t) rows;
        p.blockLen   = (uint16_t) (H_D * 4 / 32);
        p.srcStride  = (uint16_t) ((row_stride - H_D) * 4 / 32);
        p.dstStride  = 0;
        DataCopy(ub, gm[row_off + c0], p);
    }
    // strided [rows, H_D] UB -> [rows, ...] GM, columns [c0, c0+H_D)
    __aicore__ inline void CopyOutColsF32S(const GlobalTensor<float>& gm, const LocalTensor<float>& ub,
                                           uint64_t row_off, uint32_t c0, uint32_t rows, uint32_t row_stride)
    {
        DataCopyParams p;
        p.blockCount = (uint16_t) rows;
        p.blockLen   = (uint16_t) (H_D * 4 / 32);
        p.srcStride  = 0;
        p.dstStride  = (uint16_t) ((row_stride - H_D) * 4 / 32);
        DataCopy(gm[row_off + c0], ub, p);
    }
    // [C,D] f32 GM tile -> [C,H_D] UB, columns [c0, c0+H_D) (workspace tiles are contiguous rows)
    __aicore__ inline void CopyInColsF32(const LocalTensor<float>& ub, const GlobalTensor<float>& gm,
                                         uint64_t row_off, uint32_t c0)
    {
        CopyInColsF32S(ub, gm, row_off, c0, C, D);
    }
    __aicore__ inline void CopyOutColsF32(const GlobalTensor<float>& gm, const LocalTensor<float>& ub,
                                          uint64_t row_off, uint32_t c0)
    {
        CopyOutColsF32S(gm, ub, row_off, c0, C, D);
    }
    // [rows,H_D] UB f32 -> [C,D] f32 GM rows [r0,r0+rows), columns [c0, c0+H_D)
    __aicore__ inline void CopyOutColsF32N(const GlobalTensor<float>& gm, const LocalTensor<float>& ub,
                                           uint32_t c0, uint32_t r0, uint32_t rows)
    {
        CopyOutColsF32S(gm, ub, (uint64_t) r0 * D, c0, rows, D);
    }
    // [C,D] f32 GM rows [r0,r0+rows), columns [c0,c0+H_D) -> [rows,H_D] UB
    __aicore__ inline void CopyInColsF32N(const LocalTensor<float>& ub, const GlobalTensor<float>& gm,
                                          uint32_t c0, uint32_t r0, uint32_t rows)
    {
        CopyInColsF32S(ub, gm, (uint64_t) r0 * D, c0, rows, D);
    }
    // [C,H_D] UB bf16 -> [C,D] bf16 GM, columns [c0, c0+H_D)
    __aicore__ inline void CopyOutColsBf(const GlobalTensor<bfloat16_t>& gm, const LocalTensor<bfloat16_t>& ub,
                                         uint32_t c0)
    {
        DataCopyParams p;
        p.blockCount = (uint16_t) C;
        p.blockLen   = (uint16_t) (H_D * 2 / 32);
        p.srcStride  = 0;
        p.dstStride  = (uint16_t) ((D - H_D) * 2 / 32);
        DataCopy(gm[c0], ub, p);
    }
    // [C,H_D] UB bf16 -> K-concatenated [C,3D] GM, columns [c0,c0+H_D) of each segment.
    // A operands are [hi|lo|hi], B operands [hi|hi|lo]: position i multiplies A_i*B_i, so the three products are hi*hi, lo*hi, hi*lo.
    __aicore__ inline void CopyOutRow3(const GlobalTensor<bfloat16_t>& gm, const LocalTensor<bfloat16_t>& hi,
                                       const LocalTensor<bfloat16_t>& lo, uint32_t c0, bool seg0Hi, bool seg1Hi,
                                       bool seg2Hi)
    {
        DataCopyParams p;
        p.blockCount = (uint16_t) C;
        p.blockLen   = (uint16_t) (H_D * 2 / 32);
        p.srcStride  = 0;
        p.dstStride  = (uint16_t) ((K3D - H_D) * 2 / 32);
        DataCopy(gm[c0], seg0Hi ? hi : lo, p);
        DataCopy(gm[D + c0], seg1Hi ? hi : lo, p);
        DataCopy(gm[2 * D + c0], seg2Hi ? hi : lo, p);
    }
    // [C,H_D] UB bf16 -> [3C,D] GM (row blocks), columns [c0,c0+H_D)
    __aicore__ inline void CopyOutBlock3(const GlobalTensor<bfloat16_t>& gm, const LocalTensor<bfloat16_t>& hi,
                                         const LocalTensor<bfloat16_t>& lo, uint32_t c0, bool seg0Hi, bool seg1Hi,
                                         bool seg2Hi)
    {
        DataCopyParams p;
        p.blockCount = (uint16_t) C;
        p.blockLen   = (uint16_t) (H_D * 2 / 32);
        p.srcStride  = 0;
        p.dstStride  = (uint16_t) ((D - H_D) * 2 / 32);
        DataCopy(gm[c0], seg0Hi ? hi : lo, p);
        DataCopy(gm[C * D + c0], seg1Hi ? hi : lo, p);
        DataCopy(gm[2 * C * D + c0], seg2Hi ? hi : lo, p);
    }
    // copy this AIV's columns of chunk m's O scratch tile into the packed gdn output rows.
    // The caller guarantees chunk m's intra is done and that the Cube will not reuse the tile before the flush (the scratch is double buffered by chunk parity).
    __aicore__ inline void FlushO(uint32_t m)
    {
        CopyInColsF32(T_, oScrG_, (uint64_t) (m & 1u) * E_CD, c0_);
        SyncMte2toV(0);
        SyncVtoMte3(0);
        CopyOutColsF32S(oG_, T_, (uint64_t) m * C * out_tok_stride_, c0_, C, out_tok_stride_);
        SyncMte3toV(0);   // T_ is reused by the vector unit later
    }
    // forward substitution on rows [t0,t1) of A_ (this AIV's value columns), coefficients in G_
    __aicore__ inline void SolveRows(uint32_t t0, uint32_t t1)
    {
        for (uint32_t t = t0; t < t1; ++t) {
            Adds(SAcc_, A_[t * H_D], 0.0f, H_D);            // acc0 = Delta_t
            Duplicate(SAcc_[H_D], 0.0f, H_D);               // acc1 = 0
            uint32_t p = t0;
            for (; p + 8u <= t; p += 8u) {
                float co[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) co[j] = G_.GetValue(t * C + p + (uint32_t) j);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    Axpy(SAcc_[((p + (uint32_t) j) & 1u) * H_D], A_[(p + (uint32_t) j) * H_D], -co[j], H_D);
                }
            }
            for (; p < t; ++p) {
                const float c1 = G_.GetValue(t * C + p);
                Axpy(SAcc_[(p & 1u) * H_D], A_[p * H_D], -c1, H_D);
            }
            Add(A_[t * H_D], SAcc_, SAcc_[H_D], H_D);
        }
    }

    uint32_t nChunks_, sub_, c0_;
    uint32_t nHeads_, h_;
    uint32_t q_s2_, k_s2_, v_s2_, g_s2_, b_s2_, out_tok_stride_;
    uint32_t g_s1_, b_s1_;
    AscendC::TPipe* pipe_;
    TBuf<TPosition::VECCALC> bufM_, bufA_, bufB_, bufT_, bufG_, bufQ_, bufHi_, bufLo_, bufS_, bufAcc_;
    LocalTensor<float> Mf_, A_, B_, T_, G_, Q_, SG_, SC_, SA_, SBeta_, SF_, SRow_, SRow2_, SAcc_;
    LocalTensor<bfloat16_t> Hi_, Lo_;
    GlobalTensor<float> qG_, kG_, vG_, gG_, betaG_, m0G_, oG_, m1G_, oScrG_;
    GlobalTensor<float> gkkG_, gqkG_, pkG_, u2G_;
    GlobalTensor<bfloat16_t> qOpG_, qsOpG_, kOpG_, kOpBG_, ksOpG_, mOpG_, dOpSG_;
    GlobalTensor<bfloat16_t> gqkIhG_, gqkIlG_, dIhG_, dIlG_;
    GlobalTensor<float> dAllG_, lfG_, c1G_;
};

__aicore__ inline void GdnVec::Init(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR m0,
                                    GM_ADDR o, GM_ADDR m1, __gm__ uint8_t* wsBlock, uint32_t sub, uint32_t h,
                                    const gdn_chunk_params& p, AscendC::TPipe* pipe)
{
    sub_ = sub;
    c0_  = sub * H_D;
    nChunks_ = p.n_chunks;
    nHeads_ = p.n_heads;
    h_ = h;
    g_s1_ = p.g_s1;
    b_s1_ = p.b_s1;
    q_s2_ = p.q_s2;
    k_s2_ = p.k_s2;
    v_s2_ = p.v_s2;
    g_s2_ = p.g_s2;
    b_s2_ = p.b_s2;
    out_tok_stride_ = p.out_tok_stride;
    pipe_ = pipe;

    qG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(q), (uint64_t) 1 << 31);
    kG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(k), (uint64_t) 1 << 31);
    vG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(v), (uint64_t) 1 << 31);
    gG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g), (uint64_t) 1 << 31);
    betaG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta), (uint64_t) 1 << 31);
    m0G_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(m0), D * D);
    oG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(o), (uint64_t) 1 << 31);
    m1G_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(m1), D * D);
    oScrG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsBlock + WS_PQ), 2 * E_CD);

    __gm__ uint8_t* wh = wsBlock;
    auto asBf = [](__gm__ uint8_t* q) { return reinterpret_cast<__gm__ bfloat16_t*>(q); };
    gkkG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + WS_GKK), E_CC);
    gqkG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + WS_GQK), E_CC);
    pkG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + WS_PK), E_CD);
    u2G_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + WS_U2), D * D);
    qOpG_.SetGlobalBuffer(asBf(wh + WS_Q), C * K3D);
    qsOpG_.SetGlobalBuffer(asBf(wh + WS_QS), C * K3D);
    kOpG_.SetGlobalBuffer(asBf(wh + WS_K), C * K3D);
    kOpBG_.SetGlobalBuffer(asBf(wh + WS_KB), C * K3D);
    ksOpG_.SetGlobalBuffer(asBf(wh + WS_KS), K3C * D);
    mOpG_.SetGlobalBuffer(asBf(wh + WS_M), D * K3D);
    gqkIhG_.SetGlobalBuffer(asBf(wh + WS_GQKIH), E_CC);
    gqkIlG_.SetGlobalBuffer(asBf(wh + WS_GQKIL), E_CC);
    dIhG_.SetGlobalBuffer(asBf(wh + WS_DIH), E_CD);
    dIlG_.SetGlobalBuffer(asBf(wh + WS_DIL), E_CD);
    dAllG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + WS_DALL), E_CD);
    lfG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + WS_LF), E_CC);
    c1G_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + WS_C1), (C / 4) * D);
    dOpSG_.SetGlobalBuffer(asBf(wh + WS_DS), K3C * D);

    pipe->InitBuffer(bufM_, E_MH * sizeof(float));         // 32K  persistent state (its half)
    pipe->InitBuffer(bufA_, E_CH * sizeof(float));         // 16K
    pipe->InitBuffer(bufB_, E_CH * sizeof(float));         // 16K
    pipe->InitBuffer(bufT_, E_CH * sizeof(float));         // 16K scratch / O staging
    pipe->InitBuffer(bufG_, E_CC * sizeof(float));         // 16K full L / masked Gqk
    pipe->InitBuffer(bufQ_, E_CC / 2 * sizeof(float));     // 8K  masked Gqk rows of this AIV
    pipe->InitBuffer(bufHi_, E_CH * sizeof(bfloat16_t));   // 8K
    pipe->InitBuffer(bufLo_, E_CH * sizeof(bfloat16_t));   // 8K
    pipe->InitBuffer(bufS_, 4096);                         // 4K scalars
    pipe->InitBuffer(bufAcc_, 16 * H_D * sizeof(float));   // 4K solve accumulators
    Mf_ = bufM_.Get<float>();
    A_ = bufA_.Get<float>();
    B_ = bufB_.Get<float>();
    T_ = bufT_.Get<float>();
    G_ = bufG_.Get<float>();
    Q_ = bufQ_.Get<float>();
    Hi_ = bufHi_.Get<bfloat16_t>();
    Lo_ = bufLo_.Get<bfloat16_t>();
    LocalTensor<float> s = bufS_.Get<float>();
    SG_ = s[SS_G];
    SC_ = s[SS_C];
    SA_ = s[SS_A];
    SBeta_ = s[SS_BETA];
    SF_ = s[SS_F];
    SRow_ = s[SS_ROW];
    SRow2_ = s[SS_ROW2];
    SAcc_ = bufAcc_.Get<float>();

    // persistent state: load this AIV's rows [c0_, c0_+H_D) of M0 (value dim = M rows)
    DataCopy(Mf_, m0G_[c0_ * D], E_MH);
    SyncMte2toV(0);
}

// V0: cumsum, decay factors, q/k/ks hi-lo and state hi-lo operand prep -> GM
__aicore__ inline void GdnVec::Phase0(uint32_t n)
{
    // gate and beta are one scalar per token; in the op layout [1, H, T, B] the C values of a chunk are strided by the head count. When that layout is the contiguous one (g_s1 == 1, g_s2 == H)
    // the whole [C, H] block is one contiguous copy and this head's column is extracted in UB; the per-token global scalar reads are the fallback for other strides.
    const bool gate_blk = g_s1_ == 1u && b_s1_ == 1u && g_s2_ == nHeads_ && b_s2_ == nHeads_ &&
                          C * nHeads_ <= E_CC;
    if (gate_blk) {
        // T_ and G_ are free until the hi/lo splits below
        DataCopy(T_, gG_[(uint64_t) n * C * g_s2_], C * nHeads_);
        DataCopy(G_, betaG_[(uint64_t) n * C * b_s2_], C * nHeads_);
    }
    CopyInColsF32S(A_, qG_, (uint64_t) n * C * q_s2_, c0_, C, q_s2_);
    CopyInColsF32S(B_, kG_, (uint64_t) n * C * k_s2_, c0_, C, k_s2_);

    // scalar prefix sum (64 iterations), 8 values preloaded per step so the UB read latency is pipelined instead of exposed on the serial accumulator chain
    SetFlag<HardEvent::MTE2_S>(0);
    WaitFlag<HardEvent::MTE2_S>(0);
    if (gate_blk) {
        for (uint32_t t = 0; t < C; ++t) {
            SG_.SetValue(t, T_.GetValue(t * nHeads_ + h_));
            SBeta_.SetValue(t, G_.GetValue(t * nHeads_ + h_));
        }
    } else {
        for (uint32_t t = 0; t < C; ++t) {
            SG_.SetValue(t, gG_.GetValue((uint64_t) n * C * g_s2_ + (uint64_t) t * g_s2_ +
                                         (uint64_t) h_ * g_s1_));
            SBeta_.SetValue(t, betaG_.GetValue((uint64_t) n * C * b_s2_ + (uint64_t) t * b_s2_ +
                                               (uint64_t) h_ * b_s1_));
        }
    }
    float acc = 0.0f;
    for (uint32_t t = 0; t < C; t += 8) {
        float gv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) gv[j] = SG_.GetValue(t + (uint32_t) j);
#pragma unroll
        for (int j = 0; j < 8; ++j) { acc += gv[j]; SC_.SetValue(t + (uint32_t) j, acc); }
    }
    const float cC = acc;
    SyncStoV(0);
    Duplicate(SF_, cC, C);
    Sub(SF_, SF_, SC_, C);                      // c_C - c_t <= 0
    Exp(SA_, SC_, C);   // A_t = exp(c_t)
    Exp(SF_, SF_, C);   // exp(c_C - c_t)

    // k -> hi/lo first (k is in B_), using T_ as the f32 scratch so k survives for ks
    SyncMte2toV(0);
    SyncMte3toV(0);   // T_ was the O staging buffer (FlushO above)
    SplitHiLo(Hi_, Lo_, B_, T_, E_CH);
    SyncVtoMte3(0);
    CopyOutRow3(kOpG_, Hi_, Lo_, c0_, true, false, true);    // gram/proj A
    CopyOutRow3(kOpBG_, Hi_, Lo_, c0_, true, true, false);   // gram B
    // q (pre-scaled) -> hi/lo, from A_
    SyncMte3toV(0);
    Muls(A_, A_, kScaleQ, E_CH);
    SplitHiLo(Hi_, Lo_, A_, T_, E_CH);
    SyncVtoMte3(0);
    CopyOutRow3(qOpG_, Hi_, Lo_, c0_, true, false, true);
    // second q layout, row-scaled by exp(c_t): the projection GEMM reads this and emits exp(c_t)*Pq straight into the O scratch tile
    SyncMte3toV(0);   // Hi_/Lo_ are still being read by the qOp copy-out above
    SyncVtoS(0);      // SA_ (exp(c_t)) is vector-written
    for (uint32_t t = 0; t < C; t += 8) {
        float at[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) at[j] = SA_.GetValue(t + (uint32_t) j);
#pragma unroll
        for (int j = 0; j < 8; ++j) Muls(A_[(t + (uint32_t) j) * H_D], A_[(t + (uint32_t) j) * H_D], at[j], H_D);
    }
    SplitHiLo(Hi_, Lo_, A_, T_, E_CH);   // T_ is free here (k already split, A_ is the source)
    SyncVtoMte3(0);
    CopyOutRow3(qsOpG_, Hi_, Lo_, c0_, true, false, true);
    // ks = k * exp(c_C - c_t) -> hi/lo ; B_ still holds k
    SyncMte3toV(0);
    SyncVtoS(0);   // SF_ was written by the vector Exp above
    for (uint32_t t = 0; t < C; t += 8) {
        float fv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) fv[j] = SF_.GetValue(t + (uint32_t) j);
#pragma unroll
        for (int j = 0; j < 8; ++j) Muls(T_[(t + (uint32_t) j) * H_D], B_[(t + (uint32_t) j) * H_D], fv[j], H_D);
    }
    SplitHiLo(Hi_, Lo_, T_, A_, E_CH);
    SyncVtoMte3(0);
    CopyOutBlock3(ksOpG_, Hi_, Lo_, c0_, true, true, false);

    // state -> hi/lo. Mf_ is this AIV's [H_D, D] rows, written contiguously into the [D,D] tile.
    SyncMte3toV(0);
    for (uint32_t q = 0; q < 2; ++q) {
        SplitHiLo(Hi_, Lo_, Mf_[q * (E_MH / 2)], T_, E_MH / 2);
        SyncVtoMte3(0);
        // rows are full K3D-wide: [hi|hi|lo] per row, 32 rows of D per segment
        DataCopyParams p;
        p.blockCount = 32;
        p.blockLen   = (uint16_t) (D * 2 / 32);
        p.srcStride  = 0;
        p.dstStride  = (uint16_t) ((K3D - D) * 2 / 32);
        const uint32_t base = (c0_ + q * 32) * K3D;
        DataCopy(mOpG_[base], Hi_, p);
        DataCopy(mOpG_[base + D], Hi_, p);
        DataCopy(mOpG_[base + 2 * D], Lo_, p);
        SyncMte3toV(0);
    }
    SyncVtoMte3(0);
}

// V1: masks, Delta, forward substitution D = (I+L)^-1 Delta, D & Gqk hi/lo -> GM
__aicore__ inline void GdnVec::Phase1(uint32_t n)
{
    CopyInColsF32S(A_, vG_, (uint64_t) n * C * v_s2_, c0_, C, v_s2_);   // V columns (Cube-independent)
    CrossCoreWaitFlag<0x2>(8);                 // grams done on the Cube: Gkk / Gqk valid
    DataCopy(G_, gkkG_, E_CC);                 // raw K K^T (full)
    SyncMte2toV(0);

    // L = beta_t * exp(min(c_t-c_r,0)) * Gkk, in place. Upper triangle left dirty: unread.
    // Runs while the Cube computes the projections.
    for (uint32_t t = 0; t < C; t += 8) {
        float ct[8], bt[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) { ct[j] = SC_.GetValue(t + (uint32_t) j); bt[j] = SBeta_.GetValue(t + (uint32_t) j); }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            Duplicate(SRow_, ct[j], C);
            Sub(SRow_, SRow_, SC_, C);
            Mins(SRow_, SRow_, 0.0f, C);   // r > t -> 0 -> exp = 1 (dirty but unread); avoids overflow
            Exp(SRow_, SRow_, C);
            Muls(SRow_, SRow_, bt[j], C);
            Mul(G_[(t + (uint32_t) j) * C], G_[(t + (uint32_t) j) * C], SRow_, C);
        }
    }

    // Gqk masked (inclusive lower) -> hi/lo, rows [32*sub, 32*sub+32) of this AIV only.
    SyncMte3toV(0);
    const uint32_t r0 = sub_ * (C / 2);
    DataCopy(Q_, gqkG_[r0 * C], E_CC / 2);   // rows r0..r0+31, full C wide -> contiguous
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    for (uint32_t t = 0; t < C / 2; t += 8) {
        float ct[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) ct[j] = SC_.GetValue(r0 + t + (uint32_t) j);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t tt = r0 + t + (uint32_t) j;
            Duplicate(SRow_, ct[j], C);
            Sub(SRow_, SRow_, SC_, C);
            Mins(SRow_, SRow_, 0.0f, C);
            Exp(SRow_, SRow_, C);
            // inclusive-lower mask, built here instead of loaded from GM. Both writes start at the buffer base: a vector destination address must be 32-byte aligned.
            Duplicate(SRow2_, 0.0f, C);
            Duplicate(SRow2_, 1.0f, tt + 1);
            Mul(SRow_, SRow_, SRow2_, C);
            Mul(Q_[(t + (uint32_t) j) * C], Q_[(t + (uint32_t) j) * C], SRow_, C);
        }
    }
    SplitHiLo(Hi_, Lo_, Q_, T_, E_CC / 2);
    // chunk n-1's intra reads gqkIh/gqkIl/dIh/dIl until flag 14; by the time the AIV gets here the intra is long done (it was signalled ~8 us earlier), so this never stalls.
    if (n > 0) CrossCoreWaitFlag<0x2>(14);
    SyncVtoMte3(0);
    DataCopy(gqkIhG_[r0 * C], Hi_, E_CC / 2);   // rows [r0, r0+32) of [C,C]
    DataCopy(gqkIlG_[r0 * C], Lo_, E_CC / 2);
    SyncVtoMte3(0);

    // Delta = beta_t * (v_t - exp(c_t) Pk_t)  -> A_ ; B_ holds Pk (freed after)
    CrossCoreWaitFlag<0x2>(13);                // projections done on the Cube
    CopyInColsF32(B_, pkG_, 0, c0_);           // Pk columns
    SyncMte2toV(0);
    SyncVtoS(0);   // SA_ (exp(c_t)) is vector-written
    for (uint32_t t = 0; t < C; t += 8) {
        float at[8], bt[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) { at[j] = SA_.GetValue(t + (uint32_t) j); bt[j] = SBeta_.GetValue(t + (uint32_t) j); }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t tt = t + (uint32_t) j;
            Muls(B_[tt * H_D], B_[tt * H_D], at[j], H_D);
            Sub(A_[tt * H_D], A_[tt * H_D], B_[tt * H_D], H_D);
            Muls(A_[tt * H_D], A_[tt * H_D], bt[j], H_D);
        }
    }

    // 4-block solve: 16-row blocks, 4 x 120 = 480 Axpy, with three correction rounds on the Cube in f32 (one IterateAll each, no hi/lo split, no bf16 copy-out).
    // dAll rows 16..63 must be zero before round 0 (they are rewritten every chunk)
    SyncMte3toV(0);
    Duplicate(T_, 0.0f, (C - C / 4) * H_D);
    SyncVtoMte3(0);
    CopyOutColsF32N(dAllG_, T_, c0_, C / 4, C - C / 4);
    // full f32 L for the correction A operand (one AIV writes it; both compute the same L)
    if (sub_ == 1) DataCopy(lfG_, G_, E_CC);
    SyncVtoS(1);
    for (uint32_t b = 0; b < 4; ++b) {
        const uint32_t r0b = (C / 4) * b;
        SolveRows(r0b, r0b + C / 4);
        if (b + 1 < 4) {
            SyncVtoMte3(0);
            CopyOutColsF32N(dAllG_, A_[r0b * H_D], c0_, r0b, C / 4);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(11);   // block b solved + dAll written
            CrossCoreWaitFlag<0x2>(12);             // c1 = L_{b+1} * dAll ready
            CopyInColsF32N(T_, c1G_, c0_, 0, C / 4);
            SyncMte2toV(0);
            Sub(A_[(r0b + C / 4) * H_D], A_[(r0b + C / 4) * H_D], T_, (C / 4) * H_D);
            SyncVtoS(1);
        }
    }

    // D -> bf16 hi/lo (T_ is free: it was the ks/K scratch)
    SyncMte3toV(0);
    SplitHiLo(Hi_, Lo_, A_, T_, E_CH);
    SyncVtoMte3(0);
    CopyOutColsBf(dIhG_, Hi_, c0_);                                   // intra B hi
    CopyOutColsBf(dIlG_, Lo_, c0_);                                   // intra B lo
    CopyOutBlock3(dOpSG_, Hi_, Lo_, c0_, true, false, true);          // state A: [hi|lo|hi]
    SyncVtoMte3(0);
}

// V2: M <- exp(c_C) M + U2 in UB (this AIV's rows). O is produced entirely on the Cube, so this is the only vector work left in the chunk; it waits on the state GEMM flag, not on the intra.
__aicore__ inline void GdnVec::Phase2(uint32_t n)
{
    // Flush chunk n-1's O tile. The tile is final: phase 1 of this chunk waited for flag 8, which the Cube sets only after chunk n-1's intra. Its parity differs from chunk n's, and the next Cube write to that parity (chunk n+1) happens after flag 7 of n+1, which is behind this chunk's full-pipe barrier. Issued before the state-GEMM wait, so it costs nothing.
    if (n >= 1) {
        SyncVtoMte2(0);   // T_ was read by the vector unit in phase 1
        FlushO(n - 1);
    }
    CrossCoreWaitFlag<0x2>(10);   // state GEMM done
    const float aC = SA_.GetValue(C - 1);
    for (uint32_t q = 0; q < 2; ++q) {
        DataCopy(A_, u2G_[c0_ * D + q * (E_MH / 2)], E_MH / 2);
        SyncMte2toV(0);
        Muls(Mf_[q * (E_MH / 2)], Mf_[q * (E_MH / 2)], aC, E_MH / 2);   // exp(c_C) * M
        Add(Mf_[q * (E_MH / 2)], Mf_[q * (E_MH / 2)], A_, E_MH / 2);    // + D^T Ks
        SyncVtoMte2(0);   // next chunk reloads A_
    }
}

__aicore__ inline void GdnVec::Finish()
{
    // The last chunk's O tile was not flushed by a successor. Flag 14 is pending for it (every earlier chunk's was consumed in phase 1), and it implies every earlier intra finished.
    if (nChunks_ > 0) {
        CrossCoreWaitFlag<0x2>(14);
        SyncVtoMte2(0);   // T_ was read by the vector unit in phase 1/2
        FlushO(nChunks_ - 1);
    }
    PipeBarrier<PIPE_ALL>();
    DataCopy(m1G_[c0_ * D], Mf_, E_MH);
    PipeBarrier<PIPE_ALL>();
}

} // namespace

// ---------------------------------------------------------------------------
// Fused MIX kernel: persistent over chunks, 1 AIC : 2 AIV, one block per (head, sequence)
// ---------------------------------------------------------------------------
extern "C" __global__ __mix__(1, 2) void gdn_chunk_kernel(
    GM_ADDR qGm, GM_ADDR kGm, GM_ADDR vGm, GM_ADDR gGm, GM_ADDR betaGm, GM_ADDR stateGm,
    GM_ADDR dstGm, GM_ADDR wsGm, GM_ADDR tilingGm,
    __gm__ uint8_t* __kfc_workspace__ workspace,
    uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3, uint64_t w4, uint64_t w5,
    uint64_t w6, uint64_t w7, uint64_t w8, uint64_t w9, uint64_t w10, uint64_t w11)
{
    const uint64_t words[GDN_CHUNK_PARAM_WORDS] = {
        w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11
    };
    gdn_chunk_params p;
    __builtin_memcpy(&p, words, sizeof(p));

    uint32_t blk;
    if ASCEND_IS_AIC {
        blk = (uint32_t) GetBlockIdx();
    } else {
        blk = (uint32_t) GetBlockIdx() >> 1;   // AIV blockIdx = 2*logicCore + sub
    }
    if (blk >= p.n_heads * p.n_seqs) {
        return;
    }
    const uint32_t h   = blk % p.n_heads;
    const uint32_t seq = blk / p.n_heads;
    const uint32_t qh  = h % p.n_k_heads;

    __gm__ uint8_t* wsBlock = wsGm + (uint64_t) blk * WS_END;

    AscendC::TPipe pipe;
    if ASCEND_IS_AIC {
        RunCube(wsBlock, tilingGm, p.n_chunks, &pipe);
        return;
    }
    if ASCEND_IS_AIV {
        const uint32_t T = p.n_chunks * C;
        GM_ADDR qb = qGm + (uint64_t) (seq * p.q_s3 + qh * p.q_s1) * sizeof(float);
        GM_ADDR kb = kGm + (uint64_t) (seq * p.k_s3 + qh * p.k_s1) * sizeof(float);
        GM_ADDR vb = vGm + (uint64_t) (seq * p.v_s3 + h * p.v_s1) * sizeof(float);
        // g/beta bases stay at the sequence start (no head offset): the [C, H] gate block is copied with a 1-D DataCopy, which needs a 32-byte aligned global address. The fallback scalar reads add the head offset themselves.
        GM_ADDR gb = gGm + (uint64_t) (seq * p.g_s3) * sizeof(float);
        GM_ADDR bb = betaGm + (uint64_t) (seq * p.b_s3) * sizeof(float);
        GM_ADDR mb = stateGm + (uint64_t) (seq * p.s_s3 + h * D * D) * sizeof(float);
        GM_ADDR ob = dstGm + (uint64_t) (seq * T * p.out_tok_stride + h * D) * sizeof(float);
        // the final state goes to the snapshot tail of dst
        const uint64_t attn_elems = (uint64_t) D * p.n_heads * T * p.n_seqs;
        GM_ADDR sb = dstGm + (attn_elems + (uint64_t) (seq * p.n_heads + h) * D * D) * sizeof(float);

        AscendC::TPipe pipe;
        const uint32_t sub = (uint32_t) GetSubBlockIdx();
        GdnVec vec;
        vec.Init(qb, kb, vb, gb, bb, mb, ob, sb, wsBlock, sub, h, p, &pipe);
        for (uint32_t n = 0; n < p.n_chunks; ++n) {
            vec.Phase0(n);
            PipeBarrier<PIPE_ALL>();
            CrossCoreSetFlag<0x2, PIPE_MTE3>(7);
            vec.Phase1(n);
            // flag 9 is set on PIPE_MTE3 and every D operand copy-out above is preceded by a V->MTE3 sync, so the full-pipe drain is not needed (the flag-7 one is).
            CrossCoreSetFlag<0x2, PIPE_MTE3>(9);
            vec.Phase2(n);
        }
        vec.Finish();
    }
}

#elif CANN_ARCH_310P

// Chunked GDN prefill kernel for dav-m200 (310P). Launched from kernels/gdn.cpp only for the scalar-gate prefill shapes the chunk formulation supports.
//
// One combined-AICORE kernel (dav-m200 has no MIX / cross-core flags). One block per (sequence, value head) pair; the block loops over n_chunks chunk-steps in one launch and carries the recurrent state M = S^T in f32 through the loop.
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
// Span robustness (why this form and not the exp(c_t-c_C) one): the decay is applied per element in f32 before the f16 split -- the same form the solve's L matrix uses -- and exp(c_C-c_r) is folded into K'. Every f16 operand (K, Q*scale, M, Gqk_d, D, K') is bounded by an O(1) value for any per-chunk log gate span. The earlier factorisation (raw G_qk, exp(c_C-c_r) on D, exp(c_t-c_C) on the GEMM output) holds only while the span stays inside the f16 range (~10) and produced inf*0 = NaN on the perf sweep's -20 gate.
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
// Every GEMM re-issues SetOrgShape/SetSingleShape/SetTensorA/SetTensorB before IterateAll; each of the 3 Matmul objects owns a private SetLocalWorkspace.
#include "adv_api/matmul/matmul_intf.h"
using namespace AscendC;

namespace {

constexpr int32_t C = 64;    // chunk length (tokens)
constexpr int32_t D = 128;   // S_v == head dim

// ---- per-pair GM workspace layout (bytes) -------------------------------
constexpr uint32_t SZ_F16 = sizeof(half);
constexpr uint32_t SZ_F32 = sizeof(float);
constexpr uint32_t SZ_F16_CC = C * C * SZ_F16;
constexpr uint32_t SZ_F16_CD = C * D * SZ_F16;
constexpr uint32_t SZ_F16_DD = D * D * SZ_F16;
constexpr uint32_t SZ_F32_CC = C * C * SZ_F32;
constexpr uint32_t SZ_F32_CD = C * D * SZ_F32;
constexpr uint32_t SZ_F32_DD = D * D * SZ_F32;

constexpr uint32_t OFF_K_HI = 0;
constexpr uint32_t OFF_K_LO = OFF_K_HI + SZ_F16_CD;
constexpr uint32_t OFF_Q_HI = OFF_K_LO + SZ_F16_CD;
constexpr uint32_t OFF_Q_LO = OFF_Q_HI + SZ_F16_CD;
constexpr uint32_t OFF_M_HI = OFF_Q_LO + SZ_F16_CD;
constexpr uint32_t OFF_M_LO = OFF_M_HI + SZ_F16_DD;
constexpr uint32_t OFF_KT_HI = OFF_M_LO + SZ_F16_DD;    // K'^T for GEMM7
constexpr uint32_t OFF_KT_LO = OFF_KT_HI + SZ_F16_CD;
constexpr uint32_t OFF_GQK_HI = OFF_KT_LO + SZ_F16_CD;  // decayed, masked G_qk
constexpr uint32_t OFF_GQK_LO = OFF_GQK_HI + SZ_F16_CC;
constexpr uint32_t OFF_D_HI = OFF_GQK_LO + SZ_F16_CC;   // D^T, unscaled
constexpr uint32_t OFF_D_LO = OFF_D_HI + SZ_F16_CD;
// cube results (f32); {Gkk,Gqk,Pk,Pq} unioned with {OUTi,U2}
constexpr uint32_t OFF_GKK = OFF_D_LO + SZ_F16_CD;
constexpr uint32_t OFF_GQK = OFF_GKK + SZ_F32_CC;
constexpr uint32_t OFF_PK = OFF_GQK + SZ_F32_CC;
constexpr uint32_t OFF_PQ = OFF_PK + SZ_F32_CD;   // live until phase C
constexpr uint32_t OFF_OUTI = OFF_GKK;            // alias of Gkk+Gqk (dead)
constexpr uint32_t OFF_U2 = OFF_PQ + SZ_F32_CD;
constexpr uint32_t OFF_MF32 = OFF_U2 + SZ_F32_DD; // persistent state

static_assert(OFF_MF32 + SZ_F32_DD == GDN_CHUNK_WS_HEAD_BYTES, "workspace layout does not match the host allocation");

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
    GM_ADDR stateInGm, GM_ADDR outGm, GM_ADDR wsGm, GM_ADDR tilingGm,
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
    // One private SetLocalWorkspace region per Matmul object: sharing one region across objects corrupts the previous object's in-flight L0C->GM copy-out.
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
    // the final state goes to the snapshot tail of the output
    gStateOut.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outGm) + (uint64_t) D * h * T * params.n_seqs,
            (uint64_t) D * D * h * params.n_seqs);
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
    // NOTE: every V->MTE3 edge below is a PipeBarrier<PIPE_ALL>. On dav-m200 a PipeBarrier<PIPE_V> only drains the vector pipe, so the MTE3 read of the same UB buffer races the vector writes.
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

    // One GEMM = 3 accumulating hi/lo passes. A full pipe barrier before every IterateAll serialises the passes (the 310P multi-IterateAll workspace race).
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
            // The gate/beta column of 64 tokens is loaded as one strided tile when the 8-head window [head&~7, +8) stays inside the head row (h % 8 == 0);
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
            // K raw for GEMM1/GEMM3, and K' = exp(c_C-c_r)*K for the state GEMM7, so the state's per-row decay rides on K instead of on D. Both the raw K and K' operands are bounded by |k|.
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

            // Gqk_d = dec_incl .* G_qk -> tF, then hi/lo f16. The decay is applied per element in f32 before the split, so every operand of the intra-chunk GEMM stays <= |G_qk| for any per-chunk gate span.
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
            // D^T for both the intra-chunk GEMM (B operand) and the state GEMM (A operand). D is used unscaled: the per-row exp(c_C-c_r) decay is carried by K' instead.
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
                // chunk 0: the recurrent state still lives in the operator input (gMf32 is only written by this kernel from chunk 0 onwards).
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

#endif
