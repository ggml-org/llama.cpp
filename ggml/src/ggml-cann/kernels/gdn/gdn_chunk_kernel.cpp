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

// Each block processes all chunks of one (head, sequence) pair.

#include "../../cann_arch.h"

#if CANN_ARCH_910B
// Chunked GDN prefill kernel. One launch runs every 64-token chunk of one (head, sequence) pair; the 910B branch uses the MIX Cube/Vector cores, the 310P branch the combined AI core. CANN_ARCH_* in cann_arch.h selects the branch, so only one of them is compiled.
#include "kernel_operator.h"
#include "gdn_chunk_kernel.h"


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

constexpr uint32_t C = GDN_CHUNK_C;
constexpr uint32_t E_CC = C * C;
constexpr uint32_t K3C = 3 * C;  // 192, GEMM K for intra/state

// The head size is a runtime value here: dp = round_up(s, 32) is the padded width every tile works on, h_d = dp/2
// is the value-column half of one AIV. The workspace offsets and the UB sizes are computed on the host
// from the real shape and passed in gdn_chunk_rt; nothing below assumes a particular s.

constexpr uint32_t TILING_SLOT = 1024;
constexpr uint32_t T_GP = 0, T_INTRA = 1, T_STATE = 2, T_CORR = 3;
constexpr uint32_t GDN_CHUNK_RT_SLOT = 4;   // gdn_chunk_rt, behind the four TCubeTilings

// UB small-area layout (floats), 1024 floats total
constexpr uint32_t SS_G = 0, SS_C = 64, SS_A = 128, SS_BETA = 192, SS_F = 256, SS_ROW = 320,
                   SS_ROW2 = 384;

__aicore__ inline void CopyTiling(TCubeTiling* tiling, __gm__ uint8_t* tilingGM)
{
    uint32_t* ptr = reinterpret_cast<uint32_t*>(tiling);
    auto tiling32 = reinterpret_cast<__gm__ uint32_t*>(tilingGM);
    for (uint32_t i = 0; i < sizeof(TCubeTiling) / sizeof(uint32_t); i++, ptr++) {
        *ptr = *(tiling32 + i);
    }
}

__aicore__ inline void CopyRt(gdn_chunk_rt* rt, __gm__ uint8_t* rtGM)
{
    uint32_t* ptr = reinterpret_cast<uint32_t*>(rt);
    auto src32 = reinterpret_cast<__gm__ uint32_t*>(rtGM);
    for (uint32_t i = 0; i < sizeof(gdn_chunk_rt) / sizeof(uint32_t); i++, ptr++) {
        *ptr = *(src32 + i);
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

template <typename MM, typename T>
__aicore__ inline void Gemm(MM & mm, int32_t m, int32_t n, int32_t k,
        const GlobalTensor<T> & a, const GlobalTensor<T> & b, const GlobalTensor<float> & c,
        bool transpose_b, uint8_t accumulate = 0) {
    mm.SetOrgShape(m, n, k, k);
    mm.SetTail(m, n, k);
    mm.SetTensorA(a, false);
    mm.SetTensorB(b, transpose_b);
    mm.IterateAll(c, accumulate);
}

__aicore__ inline void RunCube(__gm__ uint8_t* wh, __gm__ uint8_t* tilingGm, uint32_t nChunks,
                               const gdn_chunk_rt& rt, AscendC::TPipe* pipe)
{
    TCubeTiling tGP, tIntra, tState, tCorr;
    CopyTiling(&tGP, tilingGm + T_GP * TILING_SLOT);
    CopyTiling(&tIntra, tilingGm + T_INTRA * TILING_SLOT);
    CopyTiling(&tState, tilingGm + T_STATE * TILING_SLOT);
    CopyTiling(&tCorr, tilingGm + T_CORR * TILING_SLOT);

    const uint32_t dp   = rt.dp;
    const uint32_t k3d  = 3 * dp;
    const uint32_t e_cd = C * dp;
    const gdn_chunk_ws & ws = rt.ws;

    MmObj mmGP, mmIntra, mmState;
    MmObjF mmCorr;
    REGIST_MATMUL_OBJ(pipe, GetSysWorkSpacePtr(), mmState, &tState, mmIntra, &tIntra, mmGP, &tGP, mmCorr,
                      &tCorr);
    mmGP.SetOrgShape(C, dp, k3d, k3d);
    mmIntra.SetOrgShape(C, dp, C, C);
    mmState.SetOrgShape(dp, dp, K3C, K3C);
    mmCorr.SetOrgShape(C / 4, dp, C, C);

    auto asBf = [](__gm__ uint8_t* p) { return reinterpret_cast<__gm__ bfloat16_t*>(p); };

    GlobalTensor<bfloat16_t> qOp, qsOp, kOp, kOpB, ksOp, mOp, dOpS;
    GlobalTensor<bfloat16_t> gqkIh, gqkIl, dIh, dIl;
    GlobalTensor<float> dAll, lf;
    GlobalTensor<float> gkk, gqk, pk, u2, c1;
    qOp.SetGlobalBuffer(asBf(wh + ws.q), C * k3d);
    qsOp.SetGlobalBuffer(asBf(wh + ws.qs), C * k3d);
    kOp.SetGlobalBuffer(asBf(wh + ws.k), C * k3d);
    kOpB.SetGlobalBuffer(asBf(wh + ws.kb), C * k3d);
    ksOp.SetGlobalBuffer(asBf(wh + ws.ks), K3C * dp);
    mOp.SetGlobalBuffer(asBf(wh + ws.m), dp * k3d);
    gqkIh.SetGlobalBuffer(asBf(wh + ws.gqkih), E_CC);
    gqkIl.SetGlobalBuffer(asBf(wh + ws.gqkil), E_CC);
    dIh.SetGlobalBuffer(asBf(wh + ws.dih), e_cd);
    dIl.SetGlobalBuffer(asBf(wh + ws.dil), e_cd);
    dOpS.SetGlobalBuffer(asBf(wh + ws.ds), K3C * dp);
    dAll.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + ws.dall), e_cd);
    lf.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + ws.lf), E_CC);
    c1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + ws.c1), (C / 4) * dp);
    gkk.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + ws.gkk), E_CC);
    gqk.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + ws.gqk), E_CC);
    pk.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + ws.pk), e_cd);
    u2.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + ws.u2), dp * dp);
    // O scratch, double buffered by chunk parity starting at ws.pq
    GlobalTensor<float> oScr;
    oScr.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + ws.pq), 2 * e_cd);

    for (uint32_t n = 0; n < nChunks; ++n) {
        CrossCoreWaitFlag<0x2>(7);   // V0 done on BOTH AIVs: operands ready
        Gemm(mmGP, C, C, k3d, kOp, kOpB, gkk, true);
        Gemm(mmGP, C, C, k3d, qOp, kOpB, gqk, true);
        CrossCoreSetFlag<0x2, PIPE_FIX>(8);   // grams done: L / Gqk masks can start
        // the Q projection uses the exp(c_t)-scaled q layout and writes O's first term straight into the scratch tile (parity of the chunk), so O needs no vector work and no pq round trip
        GlobalTensor<float> oT = oScr[(n & 1u) * e_cd];
        Gemm(mmGP, C, dp, k3d, kOp, mOp, pk, true);
        Gemm(mmGP, C, dp, k3d, qsOp, mOp, oT, true);
        CrossCoreSetFlag<0x2, PIPE_FIX>(13);  // projections done: Delta can start
        const uint32_t rows = n + 1 == nChunks ? rt.valid_last : C;
        for (uint32_t row = C / 4; row < rows; row += C / 4) {
            CrossCoreWaitFlag<0x2>(11);
            Gemm(mmCorr, C / 4, dp, C, lf[row * C], dAll, c1, false);
            CrossCoreSetFlag<0x2, PIPE_FIX>(12);
        }
        CrossCoreWaitFlag<0x2>(9);   // V1 done on BOTH AIVs: masked Gqk + D ready
        // state GEMM FIRST so the M update (the chain) does not wait for the intra (pure output)
        mmState.SetOrgShape(dp, dp, K3C, K3C);
        mmState.SetTail(dp, dp, K3C);
        mmState.SetTensorA(dOpS, true);
        mmState.SetTensorB(ksOp, false);
        mmState.IterateAll(u2, 0);
        CrossCoreSetFlag<0x2, PIPE_FIX>(10);  // state done: M update can start
        Gemm(mmIntra, C, dp, C, gqkIh, dIh, oT, false, 1);
        Gemm(mmIntra, C, dp, C, gqkIl, dIh, oT, false, 1);
        Gemm(mmIntra, C, dp, C, gqkIh, dIl, oT, false, 1);
        CrossCoreSetFlag<0x2, PIPE_FIX>(14);  // intra done: O tile final in the scratch
    }
    // both AIVs of this block are done writing (state store included) before the AIC leaves
    CrossCoreWaitFlag<0x2>(15);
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
                                const gdn_chunk_params& p, const gdn_chunk_rt& rt, AscendC::TPipe* pipe);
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

    // valid value columns of a tile that starts at column c0 of an op tensor (real head size s)
    __aicore__ inline uint32_t ColsAt(uint32_t c0) const
    {
        if (c0 >= s_) {
            return 0;
        }
        const uint32_t left = s_ - c0;
        return left < h_d_ ? left : h_d_;
    }
    __aicore__ inline uint32_t ColsHere() const { return ColsAt(c0_); }
    // valid token rows of chunk n: the last chunk may be shorter than the C-row tile
    __aicore__ inline uint32_t RowsHere(uint32_t n) const
    {
        return (n + 1u == nChunks_) ? valid_last_ : C;
    }

    // strided [rows, s] op tensor -> [rows, h_d] UB, columns [c0, c0+h_d). The columns past s and the rows past
    // `rows` are zeroed, so the padded lanes of the tile contribute nothing to any GEMM or reduction.
    __aicore__ inline void CopyInColsF32S(const LocalTensor<float>& ub, const GlobalTensor<float>& gm,
                                          uint64_t row_off, uint32_t c0, uint32_t rows, uint32_t row_stride)
    {
        const uint32_t vc = ColsAt(c0);
        if (vc < h_d_) {
            SyncVtoMte2(0);
            Duplicate(ub, 0.0f, C * h_d_);
            SyncVtoMte2(0);
        }
        if (vc > 0) {
            DataCopyParams p;
            p.blockCount = (uint16_t) rows;
            p.blockLen   = (uint16_t) (vc * 4 / 32);
            p.srcStride  = (uint16_t) ((row_stride - vc) * 4 / 32);
            p.dstStride  = (uint16_t) ((h_d_ - vc) * 4 / 32);
            DataCopy(ub, gm[row_off + c0], p);
        }
        if (rows < C) {
            SyncMte2toV(0);
            Duplicate(ub[rows * h_d_], 0.0f, (C - rows) * h_d_);
            SyncVtoMte2(0);
        }
    }
    // strided [rows, h_d] UB -> [rows, s] op tensor, columns [c0, c0+h_d)
    __aicore__ inline void CopyOutColsF32S(const GlobalTensor<float>& gm, const LocalTensor<float>& ub,
                                           uint64_t row_off, uint32_t c0, uint32_t rows, uint32_t row_stride)
    {
        const uint32_t vc = ColsAt(c0);
        if (vc == 0 || rows == 0) {
            return;
        }
        DataCopyParams p;
        p.blockCount = (uint16_t) rows;
        p.blockLen   = (uint16_t) (vc * 4 / 32);
        p.srcStride  = (uint16_t) ((h_d_ - vc) * 4 / 32);
        p.dstStride  = (uint16_t) ((row_stride - vc) * 4 / 32);
        DataCopy(gm[row_off + c0], ub, p);
    }
    // [C,dp] f32 workspace tile -> [C,h_d] UB, columns [c0, c0+h_d) (workspace tiles are fully valid)
    __aicore__ inline void CopyInColsF32(const LocalTensor<float>& ub, const GlobalTensor<float>& gm,
                                         uint64_t row_off, uint32_t c0)
    {
        DataCopyParams p;
        p.blockCount = (uint16_t) C;
        p.blockLen   = (uint16_t) (h_d_ * 4 / 32);
        p.srcStride  = (uint16_t) ((dp_ - h_d_) * 4 / 32);
        p.dstStride  = 0;
        DataCopy(ub, gm[row_off + c0], p);
    }
    __aicore__ inline void CopyOutColsF32(const GlobalTensor<float>& gm, const LocalTensor<float>& ub,
                                          uint64_t row_off, uint32_t c0)
    {
        DataCopyParams p;
        p.blockCount = (uint16_t) C;
        p.blockLen   = (uint16_t) (h_d_ * 4 / 32);
        p.srcStride  = 0;
        p.dstStride  = (uint16_t) ((dp_ - h_d_) * 4 / 32);
        DataCopy(gm[row_off + c0], ub, p);
    }
    // [rows,h_d] UB f32 -> [C,dp] f32 workspace rows [r0,r0+rows), columns [c0, c0+h_d)
    __aicore__ inline void CopyOutColsF32N(const GlobalTensor<float>& gm, const LocalTensor<float>& ub,
                                           uint32_t c0, uint32_t r0, uint32_t rows)
    {
        DataCopyParams p;
        p.blockCount = (uint16_t) rows;
        p.blockLen   = (uint16_t) (h_d_ * 4 / 32);
        p.srcStride  = 0;
        p.dstStride  = (uint16_t) ((dp_ - h_d_) * 4 / 32);
        DataCopy(gm[(uint64_t) r0 * dp_ + c0], ub, p);
    }
    // [C,dp] f32 workspace rows [r0,r0+rows), columns [c0,c0+h_d) -> [rows,h_d] UB
    __aicore__ inline void CopyInColsF32N(const LocalTensor<float>& ub, const GlobalTensor<float>& gm,
                                          uint32_t c0, uint32_t r0, uint32_t rows)
    {
        DataCopyParams p;
        p.blockCount = (uint16_t) rows;
        p.blockLen   = (uint16_t) (h_d_ * 4 / 32);
        p.srcStride  = (uint16_t) ((dp_ - h_d_) * 4 / 32);
        p.dstStride  = 0;
        DataCopy(ub, gm[(uint64_t) r0 * dp_ + c0], p);
    }
    // [C,h_d] UB bf16 -> [C,dp] bf16 workspace, columns [c0, c0+h_d)
    __aicore__ inline void CopyOutColsBf(const GlobalTensor<bfloat16_t>& gm, const LocalTensor<bfloat16_t>& ub,
                                         uint32_t c0)
    {
        DataCopyParams p;
        p.blockCount = (uint16_t) C;
        p.blockLen   = (uint16_t) (h_d_ * 2 / 32);
        p.srcStride  = 0;
        p.dstStride  = (uint16_t) ((dp_ - h_d_) * 2 / 32);
        DataCopy(gm[c0], ub, p);
    }
    // [C,h_d] UB bf16 -> K-concatenated [C,3dp] workspace, columns [c0,c0+h_d) of each segment.
    // A operands are [hi|lo|hi], B operands [hi|hi|lo]: position i multiplies A_i*B_i, so the three products are hi*hi, lo*hi, hi*lo.
    __aicore__ inline void CopyOutRow3(const GlobalTensor<bfloat16_t>& gm, const LocalTensor<bfloat16_t>& hi,
                                       const LocalTensor<bfloat16_t>& lo, uint32_t c0, bool seg0Hi, bool seg1Hi,
                                       bool seg2Hi)
    {
        DataCopyParams p;
        p.blockCount = (uint16_t) C;
        p.blockLen   = (uint16_t) (h_d_ * 2 / 32);
        p.srcStride  = 0;
        p.dstStride  = (uint16_t) ((k3d_ - h_d_) * 2 / 32);
        DataCopy(gm[c0], seg0Hi ? hi : lo, p);
        DataCopy(gm[dp_ + c0], seg1Hi ? hi : lo, p);
        DataCopy(gm[2 * dp_ + c0], seg2Hi ? hi : lo, p);
    }
    // [C,h_d] UB bf16 -> [3C,dp] workspace (row blocks), columns [c0,c0+h_d)
    __aicore__ inline void CopyOutBlock3(const GlobalTensor<bfloat16_t>& gm, const LocalTensor<bfloat16_t>& hi,
                                         const LocalTensor<bfloat16_t>& lo, uint32_t c0, bool seg0Hi, bool seg1Hi,
                                         bool seg2Hi)
    {
        DataCopyParams p;
        p.blockCount = (uint16_t) C;
        p.blockLen   = (uint16_t) (h_d_ * 2 / 32);
        p.srcStride  = 0;
        p.dstStride  = (uint16_t) ((dp_ - h_d_) * 2 / 32);
        DataCopy(gm[c0], seg0Hi ? hi : lo, p);
        DataCopy(gm[(uint64_t) C * dp_ + c0], seg1Hi ? hi : lo, p);
        DataCopy(gm[(uint64_t) 2 * C * dp_ + c0], seg2Hi ? hi : lo, p);
    }
    // copy this AIV's columns of chunk m's O scratch tile into the packed gdn output rows.
    // The caller guarantees chunk m's intra is done and that the Cube will not reuse the tile before the flush (the scratch is double buffered by chunk parity).
    __aicore__ inline void FlushO(uint32_t m)
    {
        CopyInColsF32(T_, oScrG_, (uint64_t) (m & 1u) * e_cd_, c0_);
        SyncMte2toV(0);
        SyncVtoMte3(0);
        CopyOutColsF32S(oG_, T_, (uint64_t) m * C * out_tok_stride_, c0_, RowsHere(m), out_tok_stride_);
        SyncMte3toV(0);   // T_ is reused by the vector unit later
    }
    // forward substitution on rows [t0,t1) of A_ (this AIV's value columns), coefficients in G_
    __aicore__ inline void SolveRows(uint32_t t0, uint32_t t1)
    {
        for (uint32_t t = t0; t < t1; ++t) {
            Adds(SAcc_, A_[t * h_d_], 0.0f, h_d_);            // acc0 = Delta_t
            Duplicate(SAcc_[h_d_], 0.0f, h_d_);               // acc1 = 0
            uint32_t p = t0;
            for (; p + 8u <= t; p += 8u) {
                float co[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) co[j] = G_.GetValue(t * C + p + (uint32_t) j);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    Axpy(SAcc_[((p + (uint32_t) j) & 1u) * h_d_], A_[(p + (uint32_t) j) * h_d_], -co[j], h_d_);
                }
            }
            for (; p < t; ++p) {
                const float c1 = G_.GetValue(t * C + p);
                Axpy(SAcc_[(p & 1u) * h_d_], A_[p * h_d_], -c1, h_d_);
            }
            Add(A_[t * h_d_], SAcc_, SAcc_[h_d_], h_d_);
        }
    }

    uint32_t nChunks_, sub_, c0_;
    uint32_t nHeads_, h_;
    uint32_t q_s2_, k_s2_, v_s2_, g_s2_, b_s2_, out_tok_stride_;
    uint32_t g_s1_, b_s1_;
    // runtime shape: real head size, padded head size, per-AIV value width and the derived tile sizes
    uint32_t s_, dp_, h_d_, k3d_, e_cd_, e_ch_, valid_last_;
    float scale_;
    gdn_chunk_ws ws_;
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
                                    const gdn_chunk_params& p, const gdn_chunk_rt& rt, AscendC::TPipe* pipe)
{
    sub_ = sub;
    s_ = rt.s;
    dp_ = rt.dp;
    h_d_ = dp_ / 2;
    k3d_ = 3 * dp_;
    e_cd_ = C * dp_;
    e_ch_ = C * h_d_;
    valid_last_ = rt.valid_last;
    scale_ = p.scale;
    ws_ = rt.ws;
    c0_  = sub * h_d_;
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
    m0G_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(m0), (uint64_t) s_ * s_);
    oG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(o), (uint64_t) 1 << 31);
    m1G_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(m1), (uint64_t) s_ * s_);
    oScrG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsBlock + ws_.pq), 2 * e_cd_);

    __gm__ uint8_t* wh = wsBlock;
    auto asBf = [](__gm__ uint8_t* q) { return reinterpret_cast<__gm__ bfloat16_t*>(q); };
    gkkG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + ws_.gkk), E_CC);
    gqkG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + ws_.gqk), E_CC);
    pkG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + ws_.pk), e_cd_);
    u2G_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + ws_.u2), dp_ * dp_);
    qOpG_.SetGlobalBuffer(asBf(wh + ws_.q), C * k3d_);
    qsOpG_.SetGlobalBuffer(asBf(wh + ws_.qs), C * k3d_);
    kOpG_.SetGlobalBuffer(asBf(wh + ws_.k), C * k3d_);
    kOpBG_.SetGlobalBuffer(asBf(wh + ws_.kb), C * k3d_);
    ksOpG_.SetGlobalBuffer(asBf(wh + ws_.ks), K3C * dp_);
    mOpG_.SetGlobalBuffer(asBf(wh + ws_.m), dp_ * k3d_);
    gqkIhG_.SetGlobalBuffer(asBf(wh + ws_.gqkih), E_CC);
    gqkIlG_.SetGlobalBuffer(asBf(wh + ws_.gqkil), E_CC);
    dIhG_.SetGlobalBuffer(asBf(wh + ws_.dih), e_cd_);
    dIlG_.SetGlobalBuffer(asBf(wh + ws_.dil), e_cd_);
    dAllG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + ws_.dall), e_cd_);
    lfG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + ws_.lf), E_CC);
    c1G_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + ws_.c1), (C / 4) * dp_);
    dOpSG_.SetGlobalBuffer(asBf(wh + ws_.ds), K3C * dp_);

    pipe->InitBuffer(bufM_, rt.ub_m);      // persistent state (its half)
    pipe->InitBuffer(bufA_, rt.ub_a);
    pipe->InitBuffer(bufB_, rt.ub_b);
    pipe->InitBuffer(bufT_, rt.ub_t);      // scratch / O staging
    pipe->InitBuffer(bufG_, rt.ub_g);      // full L / masked Gqk
    pipe->InitBuffer(bufQ_, rt.ub_q);      // masked Gqk rows of this AIV
    pipe->InitBuffer(bufHi_, rt.ub_hi);
    pipe->InitBuffer(bufLo_, rt.ub_lo);
    pipe->InitBuffer(bufS_, rt.ub_s);      // scalars
    pipe->InitBuffer(bufAcc_, rt.ub_acc);  // solve accumulators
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

    // persistent state: this AIV's rows [c0_, c0_+h_d_) of M0 (value dim = M rows). M0 is a [s,s] row-major tile
    // with row stride s; the columns past s and the rows past s are zero, so the padded lanes stay inert.
    const uint32_t srows = ColsAt(c0_);
    if (s_ == dp_ && srows == h_d_) {
        DataCopy(Mf_, m0G_[(uint64_t) c0_ * s_], h_d_ * dp_);
    } else {
        Duplicate(Mf_, 0.0f, h_d_ * dp_);
        SyncVtoMte2(0);
        if (srows > 0) {
            DataCopyParams p;
            p.blockCount = (uint16_t) srows;
            p.blockLen   = (uint16_t) (s_ * 4 / 32);
            p.srcStride  = 0;
            p.dstStride  = (uint16_t) ((dp_ - s_) * 4 / 32);
            DataCopy(Mf_, m0G_[(uint64_t) c0_ * s_], p);
        }
    }
    SyncMte2toV(0);
}

// V0: cumsum, decay factors, q/k/ks hi-lo and state hi-lo operand prep -> GM
__aicore__ inline void GdnVec::Phase0(uint32_t n)
{
    const uint32_t rows = RowsHere(n);
    const uint32_t gate_count = rows * nHeads_;
    // Stage contiguous gate rows only when the transfer fits the aligned scratch buffers.
    const bool gate_blk = g_s1_ == 1u && b_s1_ == 1u && g_s2_ == nHeads_ && b_s2_ == nHeads_ &&
                          (gate_count & 7u) == 0 && gate_count <= e_ch_ && gate_count <= E_CC;
    if (gate_blk) {
        DataCopy(T_, gG_[(uint64_t) n * C * g_s2_], gate_count);
        DataCopy(G_, betaG_[(uint64_t) n * C * b_s2_], gate_count);
    }
    CopyInColsF32S(A_, qG_, (uint64_t) n * C * q_s2_, c0_, rows, q_s2_);
    CopyInColsF32S(B_, kG_, (uint64_t) n * C * k_s2_, c0_, rows, k_s2_);

    // scalar prefix sum (64 iterations), 8 values preloaded per step so the UB read latency is pipelined instead of exposed on the serial accumulator chain
    SetFlag<HardEvent::MTE2_S>(0);
    WaitFlag<HardEvent::MTE2_S>(0);
    if (gate_blk) {
        for (uint32_t t = 0; t < rows; ++t) {
            SG_.SetValue(t, T_.GetValue(t * nHeads_ + h_));
            SBeta_.SetValue(t, G_.GetValue(t * nHeads_ + h_));
        }
    } else {
        for (uint32_t t = 0; t < rows; ++t) {
            SG_.SetValue(t, gG_.GetValue((uint64_t) (n * C + t) * g_s2_ + (uint64_t) h_ * g_s1_));
            SBeta_.SetValue(t, betaG_.GetValue((uint64_t) (n * C + t) * b_s2_ + (uint64_t) h_ * b_s1_));
        }
    }
    for (uint32_t t = rows; t < C; ++t) {
        SG_.SetValue(t, 0.0f);
        SBeta_.SetValue(t, 0.0f);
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
    SplitHiLo(Hi_, Lo_, B_, T_, e_ch_);
    SyncVtoMte3(0);
    CopyOutRow3(kOpG_, Hi_, Lo_, c0_, true, false, true);    // gram/proj A
    CopyOutRow3(kOpBG_, Hi_, Lo_, c0_, true, true, false);   // gram B
    // q (pre-scaled) -> hi/lo, from A_
    SyncMte3toV(0);
    Muls(A_, A_, scale_, e_ch_);
    SplitHiLo(Hi_, Lo_, A_, T_, e_ch_);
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
        for (int j = 0; j < 8; ++j) Muls(A_[(t + (uint32_t) j) * h_d_], A_[(t + (uint32_t) j) * h_d_], at[j], h_d_);
    }
    SplitHiLo(Hi_, Lo_, A_, T_, e_ch_);   // T_ is free here (k already split, A_ is the source)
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
        for (int j = 0; j < 8; ++j) Muls(T_[(t + (uint32_t) j) * h_d_], B_[(t + (uint32_t) j) * h_d_], fv[j], h_d_);
    }
    SplitHiLo(Hi_, Lo_, T_, A_, e_ch_);
    SyncVtoMte3(0);
    CopyOutBlock3(ksOpG_, Hi_, Lo_, c0_, true, true, false);

    // state -> hi/lo. Mf_ is this AIV's [h_d_, dp_] tile, written row by row into the [dp_,3dp_] operand. The
    // staging pass is 32 rows (the largest tile that fits in Hi_/Lo_), so every h_d_ is covered.
    SyncMte3toV(0);
    for (uint32_t r0 = 0; r0 < h_d_; r0 += 32) {
        const uint32_t nr = (h_d_ - r0) < 32 ? (h_d_ - r0) : 32;
        SplitHiLo(Hi_, Lo_, Mf_[r0 * dp_], T_, nr * dp_);
        SyncVtoMte3(0);
        // rows are full k3d_-wide: [hi|hi|lo] per row, dp_ columns per segment
        DataCopyParams p;
        p.blockCount = (uint16_t) nr;
        p.blockLen   = (uint16_t) (dp_ * 2 / 32);
        p.srcStride  = 0;
        p.dstStride  = (uint16_t) ((k3d_ - dp_) * 2 / 32);
        const uint32_t base = (c0_ + r0) * k3d_;
        DataCopy(mOpG_[base], Hi_, p);
        DataCopy(mOpG_[base + dp_], Hi_, p);
        DataCopy(mOpG_[base + 2 * dp_], Lo_, p);
        SyncMte3toV(0);
    }
    SyncVtoMte3(0);
}

// V1: masks, Delta, forward substitution D = (I+L)^-1 Delta, D & Gqk hi/lo -> GM
__aicore__ inline void GdnVec::Phase1(uint32_t n)
{
    const uint32_t rows = RowsHere(n);
    const uint32_t rows8 = (rows + 7u) & ~7u;
    CopyInColsF32S(A_, vG_, (uint64_t) n * C * v_s2_, c0_, rows, v_s2_);   // V columns (Cube-independent)
    CrossCoreWaitFlag<0x2>(8);                 // grams done on the Cube: Gkk / Gqk valid
    DataCopy(G_, gkkG_, E_CC);                 // raw K K^T (full)
    SyncMte2toV(0);

    // L = beta_t * exp(min(c_t-c_r,0)) * Gkk, in place. Upper triangle left dirty: unread.
    // Runs while the Cube computes the projections.
    for (uint32_t t = 0; t < rows8; t += 8) {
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
    for (uint32_t t = 0; t < C / 2 && r0 + t < rows8; t += 8) {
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
    // chunk n-1's intra reads gqkIh/gqkIl/dIh/dIl until flag 14; by the time the AIV gets here the intra is long done (it was signalled ~8 us earlier), so this never stalls.
    if (n > 0) CrossCoreWaitFlag<0x2>(14);
    // hi/lo split + GM write in row blocks of the [C,C] Gqk rows: Hi_/Lo_/T_ hold h_d_ rows of C values, so a small
    // padded head size needs more than one pass (32 rows per pass from dp_ >= 64 on, the whole AIV tile)
    const uint32_t nr = h_d_ < (C / 2) ? h_d_ : (C / 2);
    for (uint32_t rr = 0; rr < C / 2; rr += nr) {
        SplitHiLo(Hi_, Lo_, Q_[rr * C], T_, nr * C);
        SyncVtoMte3(0);
        DataCopy(gqkIhG_[(uint64_t) (r0 + rr) * C], Hi_, nr * C);   // rows [r0+rr, r0+rr+nr) of [C,C]
        DataCopy(gqkIlG_[(uint64_t) (r0 + rr) * C], Lo_, nr * C);
        SyncMte3toV(0);   // Hi_/Lo_ are rewritten by the next pass
    }

    // Delta = beta_t * (v_t - exp(c_t) Pk_t)  -> A_ ; B_ holds Pk (freed after)
    CrossCoreWaitFlag<0x2>(13);                // projections done on the Cube
    CopyInColsF32(B_, pkG_, 0, c0_);           // Pk columns
    SyncMte2toV(0);
    SyncVtoS(0);   // SA_ (exp(c_t)) is vector-written
    for (uint32_t t = 0; t < rows8; t += 8) {
        float at[8], bt[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) { at[j] = SA_.GetValue(t + (uint32_t) j); bt[j] = SBeta_.GetValue(t + (uint32_t) j); }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t tt = t + (uint32_t) j;
            Muls(B_[tt * h_d_], B_[tt * h_d_], at[j], h_d_);
            Sub(A_[tt * h_d_], A_[tt * h_d_], B_[tt * h_d_], h_d_);
            Muls(A_[tt * h_d_], A_[tt * h_d_], bt[j], h_d_);
        }
    }

    constexpr uint32_t solve_rows = C / 4;
    if (rows > solve_rows) {
        // The Cube reads the full D tile. Zero the rows awaiting their solve.
        SyncMte3toV(0);
        Duplicate(T_, 0.0f, (C - solve_rows) * h_d_);
        SyncVtoMte3(0);
        CopyOutColsF32N(dAllG_, T_, c0_, solve_rows, C - solve_rows);
        if (sub_ == 1) DataCopy(lfG_, G_, E_CC);
    }
    SyncVtoS(1);
    for (uint32_t row = 0; row < rows; row += solve_rows) {
        const uint32_t next = row + solve_rows;
        SolveRows(row, next < rows ? next : rows);
        if (next < rows) {
            SyncVtoMte3(0);
            CopyOutColsF32N(dAllG_, A_[row * h_d_], c0_, row, solve_rows);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(11);
            CrossCoreWaitFlag<0x2>(12);
            CopyInColsF32N(T_, c1G_, c0_, 0, solve_rows);
            SyncMte2toV(0);
            Sub(A_[next * h_d_], A_[next * h_d_], T_, solve_rows * h_d_);
            SyncVtoS(1);
        }
    }
    if (rows < C) {
        Duplicate(A_[rows * h_d_], 0.0f, (C - rows) * h_d_);
    }

    // D -> bf16 hi/lo (T_ is free: it was the ks/K scratch)
    SyncMte3toV(0);
    SplitHiLo(Hi_, Lo_, A_, T_, e_ch_);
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
    // U2 is the [dp_,dp_] state-GEMM tile ([value][key], the same convention as Mf_); this AIV adds its value rows
    // [c0_, c0_+h_d_), all dp_ key columns, on top of the decayed state. Rows are contiguous in u2, and 32 rows of
    // dp_ floats are exactly A_'s size (C/2 * dp_ = 32 * dp_ floats).
    for (uint32_t r0 = 0; r0 < h_d_; r0 += 32) {
        const uint32_t nr = (h_d_ - r0) < 32 ? (h_d_ - r0) : 32;
        DataCopy(A_, u2G_[(uint64_t) (c0_ + r0) * dp_], nr * dp_);
        SyncMte2toV(0);
        Muls(Mf_[r0 * dp_], Mf_[r0 * dp_], aC, nr * dp_);        // exp(c_C) * M
        Add(Mf_[r0 * dp_], Mf_[r0 * dp_], A_, nr * dp_);         // + D^T Ks
        SyncVtoMte2(0);   // next pass reloads A_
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
    // final state: this AIV's rows [c0_, c0_+h_d_) of the [s,s] tile, the padded columns past s are dropped
    const uint32_t srows = ColsAt(c0_);
    if (s_ == dp_ && srows == h_d_) {
        DataCopy(m1G_[(uint64_t) c0_ * s_], Mf_, h_d_ * dp_);
    } else if (srows > 0) {
        DataCopyParams p;
        p.blockCount = (uint16_t) srows;
        p.blockLen   = (uint16_t) (s_ * 4 / 32);
        p.srcStride  = (uint16_t) ((dp_ - s_) * 4 / 32);
        p.dstStride  = 0;
        DataCopy(m1G_[(uint64_t) c0_ * s_], Mf_, p);
    }
    PipeBarrier<PIPE_ALL>();
    // The AIC must not leave the kernel before both AIVs finished their last GM writes: the block is not torn down
    // while a core is still inside, and the state store above is the last thing either AIV writes.
    CrossCoreSetFlag<0x2, PIPE_MTE3>(15);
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
    gdn_chunk_rt rt;
    CopyRt(&rt, tilingGm + GDN_CHUNK_RT_SLOT * TILING_SLOT);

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

    __gm__ uint8_t* wsBlock = wsGm + (uint64_t) blk * rt.ws_bytes;

    AscendC::TPipe pipe;
    if ASCEND_IS_AIC {
        RunCube(wsBlock, tilingGm, p.n_chunks, rt, &pipe);
        return;
    }
    if ASCEND_IS_AIV {
        const uint32_t ss = rt.s;            // real head size
        const uint32_t T  = rt.n_tokens;     // real tokens per sequence (n_chunks covers them)
        GM_ADDR qb = qGm + (uint64_t) (seq * p.q_s3 + qh * p.q_s1) * sizeof(float);
        GM_ADDR kb = kGm + (uint64_t) (seq * p.k_s3 + qh * p.k_s1) * sizeof(float);
        GM_ADDR vb = vGm + (uint64_t) (seq * p.v_s3 + h * p.v_s1) * sizeof(float);
        // g/beta bases stay at the sequence start (no head offset): the [C, H] gate block is copied with a 1-D DataCopy, which needs a 32-byte aligned global address. The fallback scalar reads add the head offset themselves.
        GM_ADDR gb = gGm + (uint64_t) (seq * p.g_s3) * sizeof(float);
        GM_ADDR bb = betaGm + (uint64_t) (seq * p.b_s3) * sizeof(float);
        GM_ADDR mb = stateGm + (uint64_t) (seq * p.s_s3 + (uint64_t) h * ss * ss) * sizeof(float);
        GM_ADDR ob = dstGm + (uint64_t) (seq * T * p.out_tok_stride + (uint64_t) h * ss) * sizeof(float);
        // the final state goes to the snapshot tail of dst
        const uint64_t attn_elems = (uint64_t) ss * p.n_heads * T * p.n_seqs;
        GM_ADDR sb = dstGm + (attn_elems + (uint64_t) (seq * p.n_heads + h) * ss * ss) * sizeof(float);

        AscendC::TPipe pipe;
        const uint32_t sub = (uint32_t) GetSubBlockIdx();
        GdnVec vec;
        vec.Init(qb, kb, vb, gb, bb, mb, ob, sb, wsBlock, sub, h, p, rt, &pipe);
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
// 310P chunked gated delta net. Each block advances one independent (sequence, value head)
// through all token tiles and retains its FP32 state in UB between tiles.

#include "kernel_operator.h"
#include "gdn_chunk_kernel.h"

using namespace AscendC;

namespace {

constexpr uint32_t C  = GDN_CHUNK_C;
constexpr uint32_t R  = 32; // rows per Cube tile
constexpr uint32_t CC = C * C;

template <HardEvent E>
__aicore__ inline void fence() {
    const event_t id = static_cast<event_t>(GetTPipePtr()->FetchEventID(E));
    SetFlag<E>(id);
    WaitFlag<E>(id);
}

// Input and output views are row-major in UB. One fractal is 16 x 16 elements.
template <uint32_t D>
class GdnCube {
    static constexpr uint32_t F = 16;
    static constexpr uint32_t plane = R * D;
    TBuf<TPosition::A1> a1;
    TBuf<TPosition::B1> b1;
    TBuf<TPosition::A2> a2;
    TBuf<TPosition::B2> b2;
    TBuf<TPosition::CO1> c1;
    TBuf<TPosition::VECCALC> packed, work;

    __aicore__ inline void stage(LocalTensor<float> x, LocalTensor<half> l1,
                                 uint32_t rows, uint32_t cols) {
        const uint32_t count = rows * cols;
        auto h = packed.Get<half>();
        auto err = work.Get<float>();
        PipeBarrier<PIPE_V>();
        Cast(h, x, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Cast(err, h, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Sub(err, x, err, count);
        PipeBarrier<PIPE_V>();
        Cast(h[plane], err, RoundMode::CAST_NONE, count);

        fence<HardEvent::V_MTE3>();
        fence<HardEvent::MTE1_MTE3>();
        const uint16_t gap = static_cast<uint16_t>(cols / F - 1);
        for (uint32_t s = 0; s < 2; ++s) {
            for (uint32_t j = 0; j < cols / F; ++j) {
                DataCopy(l1[s * plane + j * rows * F], h[s * plane + j * F],
                         {static_cast<uint16_t>(rows), 1, gap, 0});
            }
        }
        fence<HardEvent::MTE3_V>();
        fence<HardEvent::MTE3_MTE1>();
    }

    // Each output row of fractals gathers a row or a column of the staged operand.
    __aicore__ inline void load(LocalTensor<half> l0, LocalTensor<half> l1,
                                uint32_t rows, uint32_t cols, bool swap, bool transpose) {
        fence<HardEvent::M_MTE1>();
        const uint32_t nr = rows / F;
        const uint32_t nc = cols / F;
        for (uint32_t s = 0; s < 2; ++s) {
            LoadData2dParams spec(0, static_cast<uint16_t>(nc),
                                  static_cast<uint16_t>(swap ? 1 : nr), 0, 0, transpose, 0);
            for (uint32_t i = 0; i < nr; ++i) {
                const uint32_t dst = s * plane + i * nc * (F * F);
                const uint32_t src = s * plane + (swap ? i * nc : i) * (F * F);
                LoadData(l0[dst], l1[src], spec);
            }
        }
        fence<HardEvent::MTE1_M>();
    }

    __aicore__ inline void read_nz(LocalTensor<float> dst, uint32_t m, uint32_t n) {
        DataCopyEnhancedParams params;
        params.blockMode = BlockMode::BLOCK_MODE_MATRIX;
        fence<HardEvent::M_V>();
        DataCopy(dst, c1.Get<float>(), {static_cast<uint16_t>(n / F),
                                       static_cast<uint16_t>(m / F), 0, 0}, params);
        PipeBarrier<PIPE_V>();
        fence<HardEvent::V_M>();
    }

public:
    __aicore__ inline void init(TPipe & pipe) {
        pipe.InitBuffer(a1, 2 * plane * sizeof(half));
        pipe.InitBuffer(b1, 2 * plane * sizeof(half));
        pipe.InitBuffer(a2, 2 * plane * sizeof(half));
        pipe.InitBuffer(b2, 2 * plane * sizeof(half));
        pipe.InitBuffer(c1, plane * sizeof(float));
        pipe.InitBuffer(packed, 2 * plane * sizeof(half));
        pipe.InitBuffer(work, plane * sizeof(float));
    }

    __aicore__ inline void left(LocalTensor<float> x, uint32_t m, uint32_t k, bool transposed) {
        stage(x, a1.Get<half>(), transposed ? k : m, transposed ? m : k);
        load(a2.Get<half>(), a1.Get<half>(), m, k, transposed, transposed);
    }

    __aicore__ inline void right(LocalTensor<float> x, uint32_t k, uint32_t n, bool transposed) {
        stage(x, b1.Get<half>(), transposed ? n : k, transposed ? k : n);
        load(b2.Get<half>(), b1.Get<half>(), k, n, transposed, !transposed);
    }

    __aicore__ inline void product(LocalTensor<float> dst, uint16_t m, uint16_t n, uint16_t k,
                                   uint32_t stride, uint32_t first_row = 0) {
        const uint32_t aoff = first_row * k;
        auto a = a2.Get<half>();
        auto b = b2.Get<half>();
        auto c = c1.Get<float>();
        auto nz = work.Get<float>();
        // Split each operand into two half planes. Keep the leading product and both cross terms in FP32.
        MmadParams start(m, n, k, 0, false, true);
        MmadParams accum(m, n, k, 0, false, false);
        Mmad(c, a[aoff + plane], b, start);
        PipeBarrier<PIPE_M>();
        Mmad(c, a[aoff], b[plane], accum);
        PipeBarrier<PIPE_M>();
        Mmad(c, a[aoff], b, accum);
        read_nz(nz, m, n);
        for (uint32_t j = 0; j < n / F; ++j) {
            Muls(dst[j * F], nz[j * m * F], 1.0f, static_cast<uint64_t>(F),
                 static_cast<uint8_t>(m), {1, 1, static_cast<uint8_t>(stride / 8), 2});
        }
        PipeBarrier<PIPE_V>();
    }
};

template <uint32_t D>
class KernelGdnChunk {
    static_assert(D % R == 0 && 2 * C == R, "incomplete state or projection tile");
    static constexpr uint32_t CD = C * D;
    GdnCube<D> cube;
    TBuf<TPosition::VECCALC> state, y, project, gram, values, tile, coeff;
    GlobalTensor<float> q, k, v_in, gate, beta, output;
    gdn_chunk_params p;

    // For d_i = exp(sum_{t<=i} g_t), solve
    // z_i = beta_i * (v_i - d_i S_in k_i - sum_{j<i} exp(log d_i - log d_j) (k_i . k_j) z_j).
    // The gate differences are evaluated directly in log space, avoiding division by small d_j.
    __aicore__ inline void solve(uint64_t base, uint32_t valid) {
        auto decay = coeff.Get<float>();
        auto weights = decay[C];
        auto anchors = gram.Get<float>();
        auto attention = anchors[CC];
        auto z = project.Get<float>();
        auto v = values.Get<float>();
        auto tmp = tile.Get<float>();

        // Only form differences in the causal triangle. Mask unused entries after Exp.
        fence<HardEvent::V_S>();
        float sum = 0.0f;
        for (uint32_t i = 0; i < C; ++i) {
            if (i < valid) {
                sum += gate.GetValue((base + i) * p.g_s2);
            }
            decay.SetValue(i, sum);
            for (uint32_t j = 0; j < C; ++j) {
                const float diff = (i < valid && j < i) ? sum - decay.GetValue(j) : 0.0f;
                weights.SetValue(i * C + j, diff);
            }
        }
        fence<HardEvent::S_V>();
        Exp(decay, decay, C);
        Exp(weights, weights, CC);
        fence<HardEvent::V_S>();
        for (uint32_t i = 0; i < C; ++i) {
            for (uint32_t j = (i < valid ? i + 1 : 0); j < C; ++j) {
                weights.SetValue(i * C + j, 0.0f);
            }
        }
        fence<HardEvent::S_V>();
        Mul(anchors, anchors, weights, CC);
        Mul(attention, attention, weights, CC);
        PipeBarrier<PIPE_V>();
        fence<HardEvent::V_S>();

        // Solve with the current state projection. Each row depends on solved rows only.
        for (uint32_t i = 0; i < valid; ++i) {
            const uint32_t row = i * D;
            const float d = decay.GetValue(i);
            const float b = beta.GetValue((base + i) * p.b_s2);
            Muls(z[row + CD], z[row + CD], d, D);
            Muls(z[row], z[row], -d, D);
            PipeBarrier<PIPE_V>();
            Add(z[row], v[row], z[row], D);
            PipeBarrier<PIPE_V>();
            Muls(z[row], z[row], b, D);
            PipeBarrier<PIPE_V>();
            for (uint32_t j = 0; j < i; ++j) {
                const float a = anchors.GetValue(i * C + j);
                Muls(tmp, z[j * D], -b * a, D);
                PipeBarrier<PIPE_V>();
                Add(z[row], z[row], tmp, D);
                PipeBarrier<PIPE_V>();
            }
        }
        if (valid < C) {
            Duplicate(z[valid * D], 0.0f, (C - valid) * D);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void gather(LocalTensor<float> dst, GlobalTensor<float> src,
                                  uint64_t base, uint32_t stride, uint16_t valid) {
        DataCopy(dst, src[base * stride], {valid, D / 8, static_cast<uint16_t>((stride - D) / 8), 0});
    }

    __aicore__ inline void block(uint64_t base, uint16_t valid) {
        auto m = state.Get<float>();
        auto kq = y.Get<float>();
        auto pr = project.Get<float>();
        auto dots = gram.Get<float>();
        auto v = values.Get<float>();
        auto c = coeff.Get<float>();
        auto scratch = tile.Get<float>();

        gather(kq, k, base, p.k_s2, valid);
        gather(kq[CD], q, base, p.q_s2, valid);
        gather(v, v_in, base, p.v_s2, valid);
        fence<HardEvent::MTE2_V>();
        if (valid < C) {
            Duplicate(kq[valid * D], 0.0f, (C - valid) * D);
            Duplicate(kq[CD + valid * D], 0.0f, (C - valid) * D);
            PipeBarrier<PIPE_V>();
        }

        // Project [K; Q] onto the block keys and the incoming state, laid out as [value, key].
        for (uint32_t i = 0; i < 2 * C; i += R) {
            cube.left(kq[i * D], R, D, false);
            cube.right(kq, D, C, true);
            cube.product(dots[i * C], R, C, D, C);
            for (uint32_t row = 0; row < D; row += R) {
                cube.right(m[row * D], D, R, true);
                cube.product(pr[i * D + row], R, R, D, D);
            }
        }
        solve(base, valid);

        // y_i = scale * (d_i S_in q_i + sum_{j<=i} exp(log d_i - log d_j) (q_i . k_j) z_j).
        cube.left(dots[CC], C, C, false);
        cube.right(pr, C, D, false);
        cube.product(v, C, D, C, D);
        Add(v, v, pr[CD], valid * D);
        PipeBarrier<PIPE_V>();
        Muls(v, v, p.scale, valid * D);
        fence<HardEvent::V_MTE3>();
        DataCopy(output[base * p.h * D], v, {valid, D / 8, 0, static_cast<uint16_t>((p.h - 1) * (D / 8))});
        fence<HardEvent::MTE3_V>();

        // Update the FP32 state once per block, using the decay at the last real token.
        auto w = c[C + (valid - 1) * C];
        const float end_decay = c.GetValue(valid - 1);
        for (uint32_t i = 0; i < valid; ++i) {
            const float weight = w.GetValue(i);
            Muls(pr[i * D], pr[i * D], weight, D);
        }
        PipeBarrier<PIPE_V>();
        cube.left(pr, D, C, true);
        cube.right(kq, C, D, false);
        for (uint32_t row = 0; row < D; row += R) {
            Muls(m[row * D], m[row * D], end_decay, R * D);
            PipeBarrier<PIPE_V>();
            cube.product(scratch, R, D, C, D, row);
            Add(m[row * D], m[row * D], scratch, R * D);
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_ALL>();
    }

public:
    __aicore__ inline void run(TPipe & pipe, GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR g, GM_ADDR b,
                              GM_ADDR initial, GM_ADDR dst, const gdn_chunk_params & params) {
        p = params;
        const uint64_t pair = GetBlockIdx();
        const uint64_t seq  = pair / p.h;
        const uint64_t head = pair % p.h;
        const uint64_t hk   = head % p.hk;
        q.SetGlobalBuffer((__gm__ float *) query + seq * p.q_s3 + hk * p.q_s1);
        k.SetGlobalBuffer((__gm__ float *) key   + seq * p.k_s3 + hk * p.k_s1);
        v_in.SetGlobalBuffer((__gm__ float *) value + seq * p.v_s3 + head * p.v_s1);
        gate.SetGlobalBuffer((__gm__ float *) g + seq * p.g_s3 + head * p.g_s1);
        beta.SetGlobalBuffer((__gm__ float *) b + seq * p.b_s3 + head * p.b_s1);
        output.SetGlobalBuffer((__gm__ float *) dst + (seq * p.n_tokens * p.h + head) * D);
        GlobalTensor<float> src, last;
        src.SetGlobalBuffer((__gm__ float *) initial + seq * p.s_s3 + head * D * D);
        const uint64_t scores = uint64_t(p.n_seqs) * p.n_tokens * p.h * D;
        __gm__ float * states = (__gm__ float *) dst + scores;
        last.SetGlobalBuffer(states + pair * D * D);

        cube.init(pipe);
        pipe.InitBuffer(state, D * D * sizeof(float));
        pipe.InitBuffer(y, 2 * CD * sizeof(float));
        pipe.InitBuffer(project, 2 * CD * sizeof(float));
        pipe.InitBuffer(gram, 2 * CC * sizeof(float));
        pipe.InitBuffer(values, CD * sizeof(float));
        pipe.InitBuffer(tile, R * D * sizeof(float));
        pipe.InitBuffer(coeff, (C + CC) * sizeof(float));

        DataCopy(state.Get<float>(), src, D * D);
        fence<HardEvent::MTE2_V>();
        for (uint64_t base = 0; base < p.n_tokens; base += C) {
            block(base, static_cast<uint16_t>(p.n_tokens - base < C ? p.n_tokens - base : C));
        }
        fence<HardEvent::V_MTE3>();
        DataCopy(last, state.Get<float>(), D * D);
        PipeBarrier<PIPE_ALL>();
    }
};

} // namespace

extern "C" __global__ __aicore__ void gdn_chunk_kernel(
        GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR state,
        GM_ADDR dst,
        uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3, uint64_t p4, uint64_t p5,
        uint64_t p6, uint64_t p7, uint64_t p8, uint64_t p9, uint64_t p10) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AICORE);
    const uint64_t words[GDN_CHUNK_PARAM_WORDS] = {
        p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10
    };
    gdn_chunk_params params;
    __builtin_memcpy(&params, words, sizeof(params));

    TPipe pipe;
    if (params.s == GDN_CHUNK_D_LARGE) {
        KernelGdnChunk<GDN_CHUNK_D_LARGE> op;
        op.run(pipe, q, k, v, g, beta, state, dst, params);
    } else {
        KernelGdnChunk<GDN_CHUNK_D_SMALL> op;
        op.run(pipe, q, k, v, g, beta, state, dst, params);
    }
}

#endif
