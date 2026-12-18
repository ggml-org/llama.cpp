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

// Chunked GDN prefill kernel. One launch runs every 64-token chunk of one (head, sequence) pair; the
// 910B branch uses the MIX Cube/Vector cores, the 310P branch the combined AI core. The op has one
// implementation per SOC (see CANN_ARCH_* in cann_arch.h); only one of the branches below is
// compiled.

#include "../../cann_arch.h"

#if CANN_ARCH_910B
// Chunked GDN prefill kernel. One launch runs every 64-token chunk of one (head, sequence) pair; the 910B branch uses the MIX Cube/Vector cores, the 310P branch the combined AI core. CANN_ARCH_* in cann_arch.h selects the branch, so only one of them is compiled.
#include "kernel_operator.h"
#include "../../cann_arch.h"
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

constexpr uint32_t C = 64;      // chunk tokens (kernel tile; a shorter last chunk is masked, not rejected)
constexpr uint32_t E_CC = C * C;
constexpr uint32_t K3C = 3 * C;  // 192, GEMM K for intra/state
constexpr uint32_t SZ_F32_CC  = E_CC * sizeof(float);
constexpr uint32_t SZ_BF16_CC = E_CC * sizeof(bfloat16_t);

// The head size is a runtime value here: dp = round_up(s, 32) is the padded width every tile works on, h_d = dp/2
// is the value-column half of one AIV. The workspace offsets and the UB sizes are computed on the host
// from the real shape and passed in gdn_chunk_rt; nothing below assumes a particular s.

constexpr uint32_t TILING_SLOT = 1024;
constexpr uint32_t T_GP = 0, T_INTRA = 1, T_STATE = 2, T_CORR = 3;
constexpr uint32_t GDN_CHUNK_RT_SLOT = 4;   // gdn_chunk_rt, behind the four TCubeTilings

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
    // O scratch, double buffered by chunk parity (parity 0 at ws.pq, parity 1 at ws.oint)
    GlobalTensor<float> oScr;
    oScr.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + ws.pq), 2 * e_cd);

    for (uint32_t n = 0; n < nChunks; ++n) {
        CrossCoreWaitFlag<0x2>(7);   // V0 done on BOTH AIVs: operands ready
        Gemm1(mmGP, C, C, k3d, kOp, kOpB, gkk, false, true);
        Gemm1(mmGP, C, C, k3d, qOp, kOpB, gqk, false, true);
        CrossCoreSetFlag<0x2, PIPE_FIX>(8);   // grams done: L / Gqk masks can start
        // the Q projection uses the exp(c_t)-scaled q layout and writes O's first term straight into the scratch tile (parity of the chunk), so O needs no vector work and no pq round trip
        GlobalTensor<float> oT = oScr[(n & 1u) * e_cd];
        Gemm1(mmGP, C, dp, k3d, kOp, mOp, pk, false, true);
        Gemm1(mmGP, C, dp, k3d, qsOp, mOp, oT, false, true);
        CrossCoreSetFlag<0x2, PIPE_FIX>(13);  // projections done: Delta can start
        // three correction rounds for the 4-block solve: c1 = L[rows of block b+1, 0:C] * dAll[0:C] with one f32 IterateAll; dAll's unsolved rows are zero so this is exactly sum_{j<=b} L_{b+1,j} D_j.
        CrossCoreWaitFlag<0x2>(11);  // block b solved + written to dAll
        GemmF1(mmCorr, C / 4, dp, C, lf[(C / 4) * C], dAll, c1, false, false);
        CrossCoreSetFlag<0x2, PIPE_FIX>(12);
        CrossCoreWaitFlag<0x2>(11);
        GemmF1(mmCorr, C / 4, dp, C, lf[(2 * C / 4) * C], dAll, c1, false, false);
        CrossCoreSetFlag<0x2, PIPE_FIX>(12);
        CrossCoreWaitFlag<0x2>(11);
        GemmF1(mmCorr, C / 4, dp, C, lf[(3 * C / 4) * C], dAll, c1, false, false);
        CrossCoreSetFlag<0x2, PIPE_FIX>(12);
        CrossCoreWaitFlag<0x2>(9);   // V1 done on BOTH AIVs: masked Gqk + D ready
        // state GEMM FIRST so the M update (the chain) does not wait for the intra (pure output)
        Gemm1(mmState, dp, dp, K3C, dOpS, ksOp, u2, true, false);
        CrossCoreSetFlag<0x2, PIPE_FIX>(10);  // state done: M update can start
        Gemm3A(mmIntra, C, dp, C, gqkIh, gqkIl, dIh, dIl, oT, false, false);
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
    uint32_t s_, dp_, h_d_, k3d_, e_cd_, e_ch_, e_mh_, valid_last_, nTokens_;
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
    e_mh_ = h_d_ * dp_;
    valid_last_ = rt.valid_last;
    nTokens_ = rt.n_tokens;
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
    // gate and beta are one scalar per token; in the op layout [1, H, T, B] the C values of a chunk are strided by the head count. When that layout is the contiguous one (g_s1 == 1, g_s2 == H)
    // the whole [C, H] block is one contiguous copy and this head's column is extracted in UB; the per-token global scalar reads are the fallback for other strides.
    const uint32_t rows = RowsHere(n);
    // the 1-D gate block copy moves C*n_heads floats, a 32-byte multiple for every head count; a short last chunk
    // keeps the per-token scalar path instead, because its row count need not be a 32-byte multiple
    // the block copy stages C*n_heads values in T_ (e_ch_ floats) and G_ (E_CC floats); a narrow head size or a large
    // head count can exceed the smaller of the two, and then the per-token scalar path is used instead
    const bool gate_blk = rows == C && g_s1_ == 1u && b_s1_ == 1u && g_s2_ == nHeads_ &&
                          b_s2_ == nHeads_ && C * nHeads_ <= e_ch_ && C * nHeads_ <= E_CC;
    if (gate_blk) {
        // T_ and G_ are free until the hi/lo splits below
        DataCopy(T_, gG_[(uint64_t) n * C * g_s2_], C * nHeads_);
        DataCopy(G_, betaG_[(uint64_t) n * C * b_s2_], C * nHeads_);
    }
    CopyInColsF32S(A_, qG_, (uint64_t) n * C * q_s2_, c0_, rows, q_s2_);
    CopyInColsF32S(B_, kG_, (uint64_t) n * C * k_s2_, c0_, rows, k_s2_);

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
            // rows past the last valid token of a short chunk see a zero gate and zero beta, so the cumulative
            // decay of the chunk lands on the real last token and the padded rows contribute nothing
            const bool ok = t < rows;
            const float gv = ok ? gG_.GetValue((uint64_t) n * C * g_s2_ + (uint64_t) t * g_s2_ +
                                               (uint64_t) h_ * g_s1_) : 0.0f;
            const float bv = ok ? betaG_.GetValue((uint64_t) n * C * b_s2_ + (uint64_t) t * b_s2_ +
                                                  (uint64_t) h_ * b_s1_) : 0.0f;
            SG_.SetValue(t, gv);
            SBeta_.SetValue(t, bv);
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
    CopyInColsF32S(A_, vG_, (uint64_t) n * C * v_s2_, c0_, RowsHere(n), v_s2_);   // V columns (Cube-independent)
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
    for (uint32_t t = 0; t < C; t += 8) {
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

    // 4-block solve: 16-row blocks, 4 x 120 = 480 Axpy, with three correction rounds on the Cube in f32 (one IterateAll each, no hi/lo split, no bf16 copy-out).
    // dAll rows 16..63 must be zero before round 0 (they are rewritten every chunk)
    SyncMte3toV(0);
    Duplicate(T_, 0.0f, (C - C / 4) * h_d_);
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
            CopyOutColsF32N(dAllG_, A_[r0b * h_d_], c0_, r0b, C / 4);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(11);   // block b solved + dAll written
            CrossCoreWaitFlag<0x2>(12);             // c1 = L_{b+1} * dAll ready
            CopyInColsF32N(T_, c1G_, c0_, 0, C / 4);
            SyncMte2toV(0);
            Sub(A_[(r0b + C / 4) * h_d_], A_[(r0b + C / 4) * h_d_], T_, (C / 4) * h_d_);
            SyncVtoS(1);
        }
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
// Chunked GDN prefill kernel. One launch runs every 64-token chunk of one (head, sequence) pair; the 910B branch uses the MIX Cube/Vector cores, the 310P branch the combined AI core. CANN_ARCH_* in cann_arch.h selects the branch, so only one of them is compiled.
#include "kernel_operator.h"
#include "../../cann_arch.h"
#include "gdn_chunk_kernel.h"


// Rows of a [s16, s16] f32 tile handled per pass. The device picks the largest value <= 32 that
// keeps one pass inside dF (max(c*s16, c*c) floats); the host sizes fF for 32 rows. 32 rows is
// 16 KB at s16 == 128 and halves the number of state/cast passes at the perf shapes.





// Chunked GDN prefill kernel for dav-m200 (310P). One combined-AICORE block per (sequence, value
// head) pair; the block loops over ceil(T/c) chunks in one launch and carries the recurrent state
// M = S^T in f32 through the loop.
//
// The kernel is shape-generic: the host computes the chunk length c, the f16 alignment s16 =
// align_up(s,16), the three TCubeTilings, the per-pair workspace layout and every UB buffer size,
// and passes them in gdn_chunk_params. Math per chunk of `rows` real tokens (identical to the
// sequential kernel):
//   c_t = cumsum(g), A_t = exp(c_t)
//   L[t,r]   = exp(min(c_t-c_r,0)) (k_t.k_r)  [r < t]      (beta applied to the solved rows)
//   Gqk_d[t,r]= exp(min(c_t-c_r,0)) (q_t.k_r) [r <= t]
//   Pk = A_t (K M^T), Pq = A_t (Q M^T);  Delta = beta (V - Pk)
//   (I+L) D = Delta (vector forward substitution, f32)
//   O = Pq + Gqk D ;  M <- exp(c_C) M + D^T Ks,  Ks = k exp(c_C-c_t)
//
// All Cube GEMMs keep aligned shapes (M is c or s16, N is c or s16, K is c or s16) because the
// padded lanes are zeroed: K/Q columns >= s are masked to zero, and for a tail chunk the operand
// rows >= rows are zeroed before the transposes, so the K dimension padding of the intra/state
// GEMMs contributes exactly zero. The vector phases process only the real `rows` rows.
//
// NT-only Cube form (dav-m200: no transA, transB=0 broken for N>64), f16 hi/lo operands with three
// accumulating IterateAll passes into f32 GM:
//   GEMM1 G_kk = K   * K^T   (c, c, s16)
//   GEMM2 G_qk = Q   * K^T   (c, c, s16)
//   GEMM3 P_k  = K   * M^T   (c, s16, s16)
//   GEMM4 P_q  = Q   * M^T   (c, s16, s16)
//   GEMM5 OUTi = Gqk_d * D^T (c, s16, c)
//   GEMM6 U2   = D^T * K'^T  (s16, s16, c)
#include "adv_api/matmul/matmul_intf.h"
using namespace AscendC;

namespace {

constexpr uint32_t TILING_SLOT = GDN_CHUNK_TILING_SLOT;
constexpr uint32_t T_GP = 0, T_PROJ = 1, T_OUT = 2;

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

__aicore__ inline void CopyTiling(TCubeTiling & dst, const __gm__ uint8_t * src) {
    const __gm__ uint32_t * s = reinterpret_cast<const __gm__ uint32_t *>(src);
    uint32_t *              d = reinterpret_cast<uint32_t *>(&dst);
    for (uint32_t i = 0; i < sizeof(TCubeTiling) / sizeof(uint32_t); ++i) {
        d[i] = s[i];
    }
}

// one row of `count` floats from GM to a 32B aligned UB slot (count-mode tail for dav-m200)
__aicore__ inline void CopyRowIn(const LocalTensor<float> & dst, uint32_t dst_off,
        const GlobalTensor<float> & src, uint64_t gm_off, uint32_t count) {
    const uint32_t blocks = count / 8u;
    if (blocks > 0) {
        DataCopyParams p((uint16_t) 1, (uint16_t) blocks, (uint16_t) 0, (uint16_t) 0);
        DataCopy(dst[dst_off], src[gm_off], p);
    }
    for (uint32_t i = blocks * 8u; i < count; ++i) {
        dst.SetValue((int32_t) (dst_off + i), src.GetValue((int32_t) (gm_off + i)));
    }
}

// one row of `count` floats from a UB slot to GM
__aicore__ inline void CopyRowOut(GlobalTensor<float> dst, uint64_t gm_off, const LocalTensor<float> & src,
        uint32_t src_off, uint32_t count) {
    const uint32_t blocks = count / 8u;
    if (blocks > 0) {
        DataCopyParams p((uint16_t) 1, (uint16_t) blocks, (uint16_t) 0, (uint16_t) 0);
        DataCopy(dst[gm_off], src[src_off], p);
    }
    for (uint32_t i = blocks * 8u; i < count; ++i) {
        dst.SetValue((int32_t) (gm_off + i), src.GetValue((int32_t) (src_off + i)));
    }
}

using AType = MatmulType<TPosition::GM, CubeFormat::ND, half, false>;
using BType = MatmulType<TPosition::GM, CubeFormat::ND, half, true>;
using CType = MatmulType<TPosition::GM, CubeFormat::ND, float>;
using MmObj = Matmul<AType, BType, CType, CType>;

// The three Cube objects are large; keeping them in their own holder (constructed in the kernel
// stub and passed by reference) keeps every function's stack frame under the dav-m200 limit.
struct GdnCube {
    MmObj       gram;
    MmObj       proj;
    MmObj       out;
    TCubeTiling t_gram;
    TCubeTiling t_proj;
    TCubeTiling t_out;

    __aicore__ __attribute__((noinline)) void Init(AscendC::TPipe * pipe, const __gm__ uint8_t * tiling_gm,
            const LocalTensor<uint8_t> & ws_gram, const LocalTensor<uint8_t> & ws_proj,
            const LocalTensor<uint8_t> & ws_out) {
        CopyTiling(t_gram, tiling_gm + T_GP * TILING_SLOT);
        CopyTiling(t_proj, tiling_gm + T_PROJ * TILING_SLOT);
        CopyTiling(t_out, tiling_gm + T_OUT * TILING_SLOT);
        gram.SetSubBlockIdx(0);
        proj.SetSubBlockIdx(0);
        out.SetSubBlockIdx(0);
        gram.Init(&t_gram, pipe);
        proj.Init(&t_proj, pipe);
        out.Init(&t_out, pipe);
        // One private local workspace per Matmul object: sharing one region across objects corrupts
        // the previous object's in-flight L0C->GM copy-out.
        gram.SetLocalWorkspace(ws_gram);
        proj.SetLocalWorkspace(ws_proj);
        out.SetLocalWorkspace(ws_out);
    }

    __aicore__ inline void Gemm3(MmObj & mm, const GlobalTensor<half> & aHi, const GlobalTensor<half> & aLo,
            const GlobalTensor<half> & bHi, const GlobalTensor<half> & bLo, const GlobalTensor<float> & c,
            int32_t M, int32_t N, int32_t K) {
        PipeBarrier<PIPE_ALL>();
        mm.SetOrgShape(M, N, K);
        mm.SetSingleShape(M, N, K);
        mm.SetTensorA(aHi, false);
        mm.SetTensorB(bHi, true);
        mm.IterateAll(c, 0);
        PipeBarrier<PIPE_ALL>();
        mm.SetTensorA(aLo, false);
        mm.SetTensorB(bHi, true);
        mm.IterateAll(c, 1);
        PipeBarrier<PIPE_ALL>();
        mm.SetTensorA(aHi, false);
        mm.SetTensorB(bLo, true);
        mm.IterateAll(c, 1);
        // dav-m200: PIPE_ALL does not cover the fixpipe (SUPPORTED_PIPE for __NPU_ARCH__ == 2002
        // lists S/V/M/MTE1/MTE2/MTE3), so the L0C -> GM copy-out of the last pass can still be in
        // flight when the vector side reads the result. Park the fixpipe explicitly.
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void End() {
        gram.End();
        proj.End();
        out.End();
    }
};

class GdnChunk310 {
public:
    __aicore__ inline GdnChunk310() = default;

    __aicore__ __attribute__((noinline)) void Init(GM_ADDR qGm, GM_ADDR kGm, GM_ADDR vGm, GM_ADDR gGm,
            GM_ADDR betaGm, GM_ADDR stateInGm, GM_ADDR outGm, GM_ADDR wsGm, GM_ADDR paramsGm,
            GdnCube & cube_in) {
        GdnLoadParams(params, paramsGm);
        cube = &cube_in;

        // Largest state-pass height that fits the dF tile for this (c, s16); capped at 32 so the
        // host's ub_f sizing covers it. dF holds max(c*s16, c*c) floats.
        const uint32_t d_elems = params.c * params.s16 > params.c * params.c ?
                params.c * params.s16 : params.c * params.c;
        rowsTile = d_elems / params.s16;
        if (rowsTile > 32u) {
            rowsTile = 32u;
        }
        if (rowsTile == 0u) {
            rowsTile = 1u;
        }

        pair = (uint32_t) GetBlockIdx();
        head = pair % params.h;
        seq  = pair / params.h;
        hkh  = head % params.hk;

        qBase     = (uint64_t) seq * params.q_s3 + (uint64_t) hkh * params.q_s1;
        kBase     = (uint64_t) seq * params.k_s3 + (uint64_t) hkh * params.k_s1;
        vBase     = (uint64_t) seq * params.v_s3 + (uint64_t) head * params.v_s1;
        gBase     = (uint64_t) seq * params.g_s3 + (uint64_t) head * params.g_s1;
        bBase     = (uint64_t) seq * params.b_s3 + (uint64_t) head * params.b_s1;
        stateBase = (uint64_t) seq * params.s_s3 + (uint64_t) head * params.s * params.s;
        outBaseRow = (uint64_t) seq * params.n_tokens * params.h + head;

        __gm__ uint8_t * ws = wsGm + (uint64_t) pair * params.ws_end;
        auto asHalf = [](__gm__ uint8_t * p) { return reinterpret_cast<__gm__ half *>(p); };
        gKhi.SetGlobalBuffer(asHalf(ws + params.ws_off[GDN_C_WS_K_HI]), params.c * params.s16);
        gKlo.SetGlobalBuffer(asHalf(ws + params.ws_off[GDN_C_WS_K_LO]), params.c * params.s16);
        gQhi.SetGlobalBuffer(asHalf(ws + params.ws_off[GDN_C_WS_Q_HI]), params.c * params.s16);
        gQlo.SetGlobalBuffer(asHalf(ws + params.ws_off[GDN_C_WS_Q_LO]), params.c * params.s16);
        gMhi.SetGlobalBuffer(asHalf(ws + params.ws_off[GDN_C_WS_M_HI]), params.s16 * params.s16);
        gMlo.SetGlobalBuffer(asHalf(ws + params.ws_off[GDN_C_WS_M_LO]), params.s16 * params.s16);
        gKthi.SetGlobalBuffer(asHalf(ws + params.ws_off[GDN_C_WS_KT_HI]), params.s16 * params.c);
        gKtlo.SetGlobalBuffer(asHalf(ws + params.ws_off[GDN_C_WS_KT_LO]), params.s16 * params.c);
        gGqkhi.SetGlobalBuffer(asHalf(ws + params.ws_off[GDN_C_WS_GQK_HI]), params.c * params.c);
        gGqklo.SetGlobalBuffer(asHalf(ws + params.ws_off[GDN_C_WS_GQK_LO]), params.c * params.c);
        gDhi.SetGlobalBuffer(asHalf(ws + params.ws_off[GDN_C_WS_D_HI]), params.s16 * params.c);
        gDlo.SetGlobalBuffer(asHalf(ws + params.ws_off[GDN_C_WS_D_LO]), params.s16 * params.c);

        auto asFloat = [](__gm__ uint8_t * p) { return reinterpret_cast<__gm__ float *>(p); };
        gGkk.SetGlobalBuffer(asFloat(ws + params.ws_off[GDN_C_WS_GKK]), params.c * params.c);
        gGqk.SetGlobalBuffer(asFloat(ws + params.ws_off[GDN_C_WS_GQK]), params.c * params.c);
        gPk.SetGlobalBuffer(asFloat(ws + params.ws_off[GDN_C_WS_PK]), params.c * params.s16);
        gPq.SetGlobalBuffer(asFloat(ws + params.ws_off[GDN_C_WS_PQ]), params.c * params.s16);
        gOuti.SetGlobalBuffer(asFloat(ws + params.ws_off[GDN_C_WS_OUTI]), params.c * params.s16);
        gU2.SetGlobalBuffer(asFloat(ws + params.ws_off[GDN_C_WS_U2]), params.s16 * params.s16);
        gMf32.SetGlobalBuffer(asFloat(ws + params.ws_off[GDN_C_WS_MF32]), params.s16 * params.s16);

        gQ.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(qGm), (uint64_t) 1 << 31);
        gK.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(kGm), (uint64_t) 1 << 31);
        gV.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(vGm), (uint64_t) 1 << 31);
        gG.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gGm), (uint64_t) 1 << 31);
        gBeta.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(betaGm), (uint64_t) 1 << 31);
        gStateIn.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(stateInGm), (uint64_t) 1 << 31);
        gOut.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outGm), (uint64_t) 1 << 31);

        pipe.InitBuffer(bufD, params.ub_d);
        pipe.InitBuffer(bufCC, params.ub_cc);
        pipe.InitBuffer(bufF, params.ub_f);
        pipe.InitBuffer(bufT, params.ub_t);
        pipe.InitBuffer(bufS, params.ub_s);
        pipe.InitBuffer(wsGram, params.mws_gram);
        pipe.InitBuffer(wsProj, params.mws_proj);
        pipe.InitBuffer(wsOut, params.mws_out);

        dF  = bufD.Get<float>();
        ccF = bufCC.Get<float>();
        fF  = bufF.Get<float>();
        fH  = bufF.Get<half>();
        tF  = bufT.Get<float>();
        tH  = bufT.Get<half>();
        sF  = bufS.Get<float>();

        const uint32_t c = params.c;
        cVec    = sF[0];
        expVec  = sF[c];
        rVec    = sF[2 * c];
        betaVec = sF[3 * c];
        maskRow = sF[4 * c];
        gTile   = sF[4 * c + params.s16];
        bTile   = sF[4 * c + params.s16 + 8 * c];

        // columns >= s are masked away everywhere; build the 1/0 row once
        Duplicate(maskRow, 0.0f, (int32_t) params.s16);
        Duplicate(maskRow, 1.0f, (int32_t) params.s);
        PipeBarrier<PIPE_ALL>();

        cube->Init(&pipe, paramsGm + GDN_CHUNK_PARAM_BYTES, wsGram.Get<uint8_t>(),
                wsProj.Get<uint8_t>(), wsOut.Get<uint8_t>());
    }

    __aicore__ __attribute__((noinline)) void Process() {
        InitState();
        for (uint32_t n = 0; n < params.n_chunks; ++n) {
            const uint32_t t0   = n * params.c;
            const uint32_t rows = MinU32(params.c, params.n_tokens - t0);
            PhaseA(rows, t0);
            LoadOperands(rows, t0);
            PipeBarrier<PIPE_ALL>();
            Cube1();
            PhaseB(rows, t0);
            PipeBarrier<PIPE_ALL>();
            Cube2();
            PhaseC(rows, t0);
        }
        FinalState();
        cube->End();
    }

private:
    __aicore__ inline void GdnLoadParams(gdn_chunk_params & p, GM_ADDR src) {
        __gm__ uint32_t * w = reinterpret_cast<__gm__ uint32_t *>(src);
        uint32_t *        d = reinterpret_cast<uint32_t *>(&p);
        for (uint32_t i = 0; i < sizeof(gdn_chunk_params) / sizeof(uint32_t); ++i) {
            d[i] = w[i];
        }
    }

    __aicore__ inline void RowMul(const LocalTensor<float> & dst, const LocalTensor<float> & src0,
            const LocalTensor<float> & row, uint32_t rows, uint32_t cols, uint32_t stride) {
        const uint8_t st = (uint8_t) (stride / 8u);
        for (uint32_t off = 0; off < cols; off += 64) {
            const uint32_t m = MinU32(cols - off, 64);
            BinaryRepeatParams rp(1, 1, 1, st, st, 0);
            Mul(dst[off], src0[off], row[off], (uint64_t) m, (uint8_t) rows, rp);
        }
    }

    __aicore__ inline void RowMuls(const LocalTensor<float> & dst, const LocalTensor<float> & src, float v,
            uint32_t rows, uint32_t cols, uint32_t stride) {
        const uint8_t st = (uint8_t) (stride / 8u);
        for (uint32_t off = 0; off < cols; off += 64) {
            const uint32_t m = MinU32(cols - off, 64);
            UnaryRepeatParams up(1, 1, st, st);
            Muls(dst[off], src[off], v, (uint64_t) m, (uint8_t) rows, up);
        }
    }

    __aicore__ inline void RowAdd(const LocalTensor<float> & dst, const LocalTensor<float> & src0,
            const LocalTensor<float> & src1, uint32_t rows, uint32_t cols, uint32_t stride) {
        const uint8_t st = (uint8_t) (stride / 8u);
        for (uint32_t off = 0; off < cols; off += 64) {
            const uint32_t m = MinU32(cols - off, 64);
            BinaryRepeatParams rp(1, 1, 1, st, st, st);
            Add(dst[off], src0[off], src1[off], (uint64_t) m, (uint8_t) rows, rp);
        }
    }

    // f32 contiguous tile -> f16 hi/lo; processed in 4K-element slices so the f16 and scratch
    // regions stay small (the host sizes the UB for one slice, not for the whole tile)
    __aicore__ __attribute__((noinline)) void SplitOne(const LocalTensor<float> & src, uint32_t src_off,
            const GlobalTensor<half> & dst_hi, const GlobalTensor<half> & dst_lo, uint32_t n,
            const LocalTensor<float> & scratch) {
        constexpr uint32_t SLICE = 4096;
        // A whole-tile pass (n up to the fH capacity) halves the MTE3 instruction count and the
        // barrier count: cast all hi slices into one contiguous fH tile, one copy out, then the
        // same for lo. Used by the K/Q splits at the perf shapes (n = c*s16 = 8192).
        if (n > SLICE && (n % SLICE) == 0u && n <= params.ub_f / 2u) {
            for (uint32_t off = 0; off < n; off += SLICE) {
                Cast(fH[off], src[src_off + off], RoundMode::CAST_NONE, (int32_t) SLICE);
            }
            PipeBarrier<PIPE_ALL>();                 // V write -> MTE3 read
            DataCopy(dst_hi, fH, n);
            PipeBarrier<PIPE_ALL>();                 // MTE3 read -> V write of fH
            for (uint32_t off = 0; off < n; off += SLICE) {
                Cast(scratch, fH[off], RoundMode::CAST_NONE, (int32_t) SLICE);
                Sub(scratch, src[src_off + off], scratch, (int32_t) SLICE);
                Cast(fH[off], scratch, RoundMode::CAST_NONE, (int32_t) SLICE);
            }
            PipeBarrier<PIPE_ALL>();                 // V write -> MTE3 read
            DataCopy(dst_lo, fH, n);
            PipeBarrier<PIPE_ALL>();                 // MTE3 read -> V write of fH
            return;
        }
        for (uint32_t off = 0; off < n; off += SLICE) {
            const uint32_t sz = MinU32(SLICE, n - off);
            Cast(fH, src[src_off + off], RoundMode::CAST_NONE, (int32_t) sz);
            PipeBarrier<PIPE_ALL>();                 // V write -> MTE3 read
            DataCopy(dst_hi[off], fH, sz);
            PipeBarrier<PIPE_ALL>();                 // MTE3 read -> V write of fH
            Cast(scratch, fH, RoundMode::CAST_NONE, (int32_t) sz);
            Sub(scratch, src[src_off + off], scratch, (int32_t) sz);
            Cast(fH, scratch, RoundMode::CAST_NONE, (int32_t) sz);
            PipeBarrier<PIPE_ALL>();
            DataCopy(dst_lo[off], fH, sz);
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ __attribute__((noinline)) void SplitFull(const LocalTensor<float> & src, const GlobalTensor<half> & dst_hi,
            const GlobalTensor<half> & dst_lo, uint32_t n) {
        SplitOne(src, 0, dst_hi, dst_lo, n, tF);
    }

    // f32 [c, s16] -> f16 [s16, c] transposed (row stride c), 16 source rows at a time so the f16
    // buffers only hold a [16, s16] block and its [s16, 16] transpose. The source rows >= rows must
    // be zeroed by the caller; the transposed columns >= rows are then zero, so the K padding of the
    // intra/state GEMMs contributes nothing.
    __aicore__ __attribute__((noinline)) void SplitTrans(const LocalTensor<float> & src, const GlobalTensor<half> & dst_hi,
            const GlobalTensor<half> & dst_lo, uint32_t n) {
        (void) n;
        const uint32_t s16 = params.s16;
        const uint32_t c   = params.c;
        // Whole-tile path: fH holds the full [c, s16] f32 source as f16 and tH the full [s16, c]
        // transpose, so the two operands leave as single contiguous stores (the host sizes both
        // buffers for this). That is 2 MTE3 instructions instead of 2 per 16 rows, and 2 * c/16
        // TransDataTo5HD calls instead of 2 * c/16 per 16-row group.
        const uint32_t full_blk = c * s16;
        if (params.ub_f / 2u >= full_blk && params.ub_t / 2u >= full_blk) {
            Cast(fH, src, RoundMode::CAST_NONE, (int32_t) full_blk);
            PipeBarrier<PIPE_ALL>();                 // V write -> V read (transpose)
            TransposeTile(fH, tH);
            PipeBarrier<PIPE_ALL>();                 // V write -> MTE3 read
            DataCopy(dst_hi, tH, full_blk);
            PipeBarrier<PIPE_ALL>();                 // MTE3 read -> V overwrite of tF
            constexpr uint32_t LO_SLICE = 4096;
            for (uint32_t off = 0; off < full_blk; off += LO_SLICE) {
                const uint32_t sz = MinU32(LO_SLICE, full_blk - off);
                Cast(tF, fH[off], RoundMode::CAST_NONE, (int32_t) sz);
                Sub(tF, src[off], tF, (int32_t) sz);
                Cast(fH[off], tF, RoundMode::CAST_NONE, (int32_t) sz);
            }
            PipeBarrier<PIPE_ALL>();                 // V write -> V read (transpose)
            TransposeTile(fH, tH);
            PipeBarrier<PIPE_ALL>();                 // V write -> MTE3 read
            DataCopy(dst_lo, tH, full_blk);
            PipeBarrier<PIPE_ALL>();                 // MTE3 read -> V overwrite
            return;
        }
        // 32-row blocks when fH (32*s16 halves) and the two [s16,16] transpose tiles fit; the
        // transpose itself still runs per 16 source rows. Halves the barrier count of the 16-row
        // form without changing the transposed layout.
        const uint32_t rows_blk = (c % 32u) == 0u && params.ub_f / 2u >= 32u * s16 ? 32u : 16u;
        for (uint32_t r0 = 0; r0 < c; r0 += rows_blk) {
            const uint32_t rows = MinU32(rows_blk, c - r0);
            const uint32_t blk  = rows * s16;
            const uint32_t grp  = rows / 16u;
            Cast(fH, src[r0 * s16], RoundMode::CAST_NONE, (int32_t) blk);
            PipeBarrier<PIPE_ALL>();                 // V write -> V read (transpose)
            for (uint32_t g = 0; g < grp; ++g) {
                TransposeBlock(fH[g * 16u * s16], tH[g * s16 * 16u]);
            }
            PipeBarrier<PIPE_ALL>();                 // V write -> MTE3 read
            for (uint32_t g = 0; g < grp; ++g) {
                StoreTransposed(dst_hi, tH[g * s16 * 16u], r0 / 16u + g);
            }
            PipeBarrier<PIPE_ALL>();                 // MTE3 read -> V overwrite of tF/fH
            Cast(tF, fH, RoundMode::CAST_NONE, (int32_t) blk);
            Sub(tF, src[r0 * s16], tF, (int32_t) blk);
            Cast(fH, tF, RoundMode::CAST_NONE, (int32_t) blk);
            PipeBarrier<PIPE_ALL>();                 // V write -> V read (transpose)
            for (uint32_t g = 0; g < grp; ++g) {
                TransposeBlock(fH[g * 16u * s16], tH[g * s16 * 16u]);
            }
            PipeBarrier<PIPE_ALL>();                 // V write -> MTE3 read
            for (uint32_t g = 0; g < grp; ++g) {
                StoreTransposed(dst_lo, tH[g * s16 * 16u], r0 / 16u + g);
            }
            PipeBarrier<PIPE_ALL>();                 // MTE3 read -> V overwrite
        }
    }

    // [16, s16] f16 -> [s16, 16] f16 (dst row stride 16 halves = one 32B block)
    __aicore__ __attribute__((noinline)) void TransposeBlock(const LocalTensor<half> & src, const LocalTensor<half> & dst) {
        const uint32_t s16        = params.s16;
        const uint32_t col_blocks = s16 / 16u;
        for (uint32_t cb0 = 0; cb0 < col_blocks; cb0 += 4u) {
            const uint32_t reps = MinU32(4u, col_blocks - cb0);
            LocalTensor<half> srcList[16];
            LocalTensor<half> dstList[16];
            for (uint32_t i = 0; i < 16; ++i) {
                srcList[i] = src[i * s16 + cb0 * 16u];
            }
            for (uint32_t j = 0; j < 16; ++j) {
                dstList[j] = dst[(cb0 * 16u + j) * 16u];
            }
            TransDataTo5HDParams p;
            p.repeatTimes  = (uint8_t) reps;
            p.srcRepStride = 1;    // 32B = 16 halves along the source row
            p.dstRepStride = 16;   // 16 dst rows x 16 halves = 512B = 16 blocks
            p.dstHighHalf  = false;
            p.srcHighHalf  = false;
            TransDataTo5HD<half>(dstList, srcList, p);
        }
    }

    // [c, s16] -> [s16, c] f16 whole-tile transpose, written into one contiguous tile: group g
    // holds source rows [g*16, g*16+16) and becomes dst columns [g*16, g*16+16). dstRepStride is
    // in 32B blocks: 16 dst rows * (c halves per row) / 16 halves per block = c.
    __aicore__ __attribute__((noinline)) void TransposeTile(const LocalTensor<half> & src,
            const LocalTensor<half> & dst) {
        const uint32_t s16 = params.s16;
        const uint32_t c   = params.c;
        for (uint32_t g = 0; g < c; g += 16u) {
            LocalTensor<half> srcList[16];
            LocalTensor<half> dstList[16];
            for (uint32_t i = 0; i < 16; ++i) {
                srcList[i] = src[(g + i) * s16];
            }
            for (uint32_t j = 0; j < 16; ++j) {
                dstList[j] = dst[j * c + g];
            }
            TransDataTo5HDParams p;
            p.repeatTimes  = (uint8_t) (s16 / 16u);
            p.srcRepStride = 1;
            p.dstRepStride = (uint16_t) c;
            p.dstHighHalf  = false;
            p.srcHighHalf  = false;
            TransDataTo5HD<half>(dstList, srcList, p);
        }
    }

    // store the [s16, 16] transpose block into columns [rb*16, rb*16+16) of the [s16, c] operand
    __aicore__ __attribute__((noinline)) void StoreTransposed(const GlobalTensor<half> & dst, const LocalTensor<half> & tile,
            uint32_t rb) {
        DataCopyParams p((uint16_t) params.s16, 1, (uint16_t) 0, (uint16_t) ((params.c - 16u) / 16u));
        DataCopy(dst[rb * 16u], tile, p);
    }

    // rows [0, rows) of `tile` get the strict (t > r) or inclusive (t >= r) triangular mask,
    // rows >= rows are all zero
    __aicore__ inline void BuildTri(const LocalTensor<float> & tile, bool inclusive, uint32_t rows) {
        const uint32_t c = params.c;
        Duplicate(tile, 0.0f, (int32_t) (c * c));
        for (uint32_t t = 0; t < rows; ++t) {
            Duplicate(tile[t * c], 1.0f, (int32_t) (inclusive ? (t + 1u) : t));
        }
    }

    __aicore__ inline void BuildRowTile(const LocalTensor<float> & dst, const LocalTensor<float> & vec,
            uint32_t t0, uint32_t rows, uint32_t cols) {
        for (uint32_t r = 0; r < rows; ++r) {
            Duplicate(dst[r * cols], vec.GetValue((int32_t) (t0 + r)), (int32_t) cols);
        }
    }

    // load `rows` rows of `cols` floats from GM (row stride `stride`) into a tile whose rows are
    // `dst_stride` apart
    __aicore__ inline void LoadRows(const LocalTensor<float> & dst, const GlobalTensor<float> & src,
            uint64_t base, uint32_t stride, uint32_t t0, uint32_t rows, uint32_t cols,
            uint32_t dst_stride) {
        const bool fast = (cols % 8u) == 0 && stride >= cols && dst_stride >= cols &&
                          (base % 8u) == 0 && (stride % 8u) == 0 &&
                          (uint64_t) (t0 * stride) % 8u == 0;
        if (fast) {
            // the destination rows are dst_stride apart, so the gap is (dst_stride - cols) blocks
            DataCopyParams p((uint16_t) rows, (uint16_t) (cols / 8u),
                    (uint16_t) ((stride - cols) / 8u), (uint16_t) ((dst_stride - cols) / 8u));
            DataCopy(dst, src[base + (uint64_t) t0 * stride], p);
        } else {
            for (uint32_t r = 0; r < rows; ++r) {
                CopyRowIn(dst, r * dst_stride, src, base + (uint64_t) (t0 + r) * stride, cols);
            }
        }
    }

    __aicore__ inline void ZeroRows(const LocalTensor<float> & tile, uint32_t r0, uint32_t rows_total,
            uint32_t cols) {
        if (r0 < rows_total) {
            Duplicate(tile[r0 * cols], 0.0f, (int32_t) ((rows_total - r0) * cols));
        }
    }

    // ---------------------------------------------------------------- phases
    // persistent state: the [s, s] input tile becomes M = S^T in f32 with the K padding columns
    // zeroed, so every later update can run masked and keep them zero
    __aicore__ __attribute__((noinline)) void InitState() {
        const uint32_t s   = params.s;
        const uint32_t s16 = params.s16;
        // The [s16, s16] state tile is loaded in rowsTile-row passes: the whole tile is 64 KB at
        // s16 == 128, more than the host allocates for dF, and the overflow would land in the
        // split scratch buffers.
        for (uint32_t r0 = 0; r0 < s16; r0 += rowsTile) {
            const uint32_t rg = MinU32(rowsTile, s16 - r0);
            // zero the tile first: the padding lanes must be real zeros, not masked garbage
            // (0 * inf would stay inf and poison the GEMM K padding)
            Duplicate(dF, 0.0f, (int32_t) (rg * s16));
            PipeBarrier<PIPE_ALL>();
            if (r0 < s) {
                // one strided tile copy instead of a row-at-a-time loop (falls back to per-row
                // copies inside LoadRows when s is not 32B aligned)
                LoadRows(dF, gStateIn, stateBase, s, r0, MinU32(rg, s - r0), s, s16);
            }
            PipeBarrier<PIPE_ALL>();
            if (s16 != s) {
                RowMul(dF, dF, maskRow, rg, s16, s16);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(gMf32[r0 * s16], dF, (int32_t) (rg * s16));
            // The f16 hi/lo state operands are produced here for chunk 0 and by PhaseC for every
            // later chunk, so LoadOperands never has to re-read and re-split the f32 state.
            SplitOne(dF, 0, gMhi[r0 * s16], gMlo[r0 * s16], rg * s16, tF);
            PipeBarrier<PIPE_ALL>();
        }
    }

    // per-token scalars: cumsum of the gate, exp(c_t), exp(c_C - c_t), beta
    __aicore__ __attribute__((noinline)) void PhaseA(uint32_t rows, uint32_t t0) {
        const uint32_t c = params.c;
        // the [rows, 8] tile copy needs an 8-float aligned source and an 8-aligned row stride
        const bool gate_blk = params.g_s1 == 1u && params.b_s1 == 1u && params.g_s2 == params.h &&
                              params.b_s2 == params.h && (params.h & 7u) == 0u &&
                              (gBase - head + (head & ~7u)) % 8u == 0 &&
                              (bBase - head + (head & ~7u)) % 8u == 0;
        float acc = 0.0f;
        if (gate_blk) {
            const uint32_t hoff = head & ~7u;
            const uint32_t eoff = head & 7u;
            DataCopyParams pg((uint16_t) rows, 1, (uint16_t) ((params.h - 8u) * 4u / 32u), 0);
            DataCopy(gTile, gG[gBase - head + hoff + (uint64_t) t0 * params.h], pg);
            DataCopy(bTile, gBeta[bBase - head + hoff + (uint64_t) t0 * params.h], pg);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t t = 0; t < rows; ++t) {
                acc += gTile.GetValue((int32_t) (t * 8u + eoff));
                cVec.SetValue((int32_t) t, acc);
                betaVec.SetValue((int32_t) t, bTile.GetValue((int32_t) (t * 8u + eoff)));
            }
        } else {
            for (uint32_t t = 0; t < rows; ++t) {
                acc += gG.GetValue((int32_t) (gBase + (uint64_t) (t0 + t) * params.g_s2));
                cVec.SetValue((int32_t) t, acc);
                betaVec.SetValue((int32_t) t,
                        gBeta.GetValue((int32_t) (bBase + (uint64_t) (t0 + t) * params.b_s2)));
            }
        }
        // rows >= rows are unused, but they must stay finite: they are multiplied by a zero mask
        for (uint32_t t = rows; t < c; ++t) {
            cVec.SetValue((int32_t) t, 0.0f);
            betaVec.SetValue((int32_t) t, 0.0f);
        }
        PipeBarrier<PIPE_ALL>();
        const float cLast = cVec.GetValue((int32_t) (rows - 1u));
        Exp(expVec, cVec, (int32_t) c);
        // rVec = exp(cLast - c_t): decay of every key row towards the end of the chunk
        Duplicate(rVec, cLast, (int32_t) c);
        Sub(rVec, rVec, cVec, (int32_t) c);
        Exp(rVec, rVec, (int32_t) c);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ __attribute__((noinline)) void LoadOperands(uint32_t rows, uint32_t t0) {
        const uint32_t c   = params.c;
        const uint32_t s   = params.s;
        const uint32_t s16 = params.s16;

        // A full chunk with s16 == s needs no zero-fill and no column mask: the load covers every
        // element of dF and the mask is the identity. Only the general path pays for them.
        const bool full = rows == c && s16 == s;

        // K -> gram/proj A, K' = K exp(c_C - c_t) -> state B (transposed)
        if (!full) {
            Duplicate(dF, 0.0f, (int32_t) (c * s16));
            PipeBarrier<PIPE_ALL>();
        }
        LoadRows(dF, gK, kBase, params.k_s2, t0, rows, s, s16);
        PipeBarrier<PIPE_ALL>();
        if (!full) {
            RowMul(dF, dF, maskRow, c, s16, s16);   // zero the K padding columns
            ZeroRows(dF, rows, c, s16);             // unused rows stay finite for the Cube
            PipeBarrier<PIPE_ALL>();
        }
        SplitFull(dF, gKhi, gKlo, c * s16);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t t = 0; t < rows; ++t) {
            RowMuls(dF[t * s16], dF[t * s16], rVec.GetValue((int32_t) t), 1, s, s16);
        }
        ZeroRows(dF, rows, c, s16);
        PipeBarrier<PIPE_ALL>();
        SplitTrans(dF, gKthi, gKtlo, c * s16);
        PipeBarrier<PIPE_ALL>();

        // Q * scale -> gram/proj A
        if (!full) {
            Duplicate(dF, 0.0f, (int32_t) (c * s16));
            PipeBarrier<PIPE_ALL>();
        }
        LoadRows(dF, gQ, qBase, params.q_s2, t0, rows, s, s16);
        PipeBarrier<PIPE_ALL>();
        if (!full) {
            RowMul(dF, dF, maskRow, c, s16, s16);
            ZeroRows(dF, rows, c, s16);
        }
        Muls(dF, dF, params.scale, (int32_t) (c * s16));
        if (!full) {
            PipeBarrier<PIPE_ALL>();
        }
        SplitFull(dF, gQhi, gQlo, c * s16);
        PipeBarrier<PIPE_ALL>();

        // M state: the f32 tile (gMf32) and its f16 hi/lo projection operands are maintained by
        // InitState (chunk 0) and PhaseC (every later chunk), exactly once per state update.
    }

    __aicore__ __attribute__((noinline)) void Cube1() {
        const int32_t c   = (int32_t) params.c;
        const int32_t s16 = (int32_t) params.s16;
        cube->Gemm3(cube->gram, gKhi, gKlo, gKhi, gKlo, gGkk, c, c, s16);
        cube->Gemm3(cube->gram, gQhi, gQlo, gKhi, gKlo, gGqk, c, c, s16);
        cube->Gemm3(cube->proj, gKhi, gKlo, gMhi, gMlo, gPk, c, s16, s16);
        cube->Gemm3(cube->proj, gQhi, gQlo, gMhi, gMlo, gPq, c, s16, s16);
    }

    __aicore__ __attribute__((noinline)) void PhaseB(uint32_t rows, uint32_t t0) {
        const uint32_t c   = params.c;
        const uint32_t s   = params.s;
        const uint32_t s16 = params.s16;

        // dec[t][r] = exp(min(c_t - c_r, 0)) over the whole c x c tile
        UnaryRepeatParams up;
        up.dstBlkStride = 1;
        up.srcBlkStride = 1;
        up.dstRepStride = (uint8_t) (c / 8u);
        up.srcRepStride = 0;
        Adds(tF, cVec, 0.0f, (uint64_t) c, (uint8_t) c, up);
        for (uint32_t t = 0; t < c; ++t) {
            Duplicate(dF[t * c], cVec.GetValue((int32_t) t), (int32_t) c);
        }
        PipeBarrier<PIPE_V>();
        Sub(dF, dF, tF, (int32_t) (c * c));
        Mins(dF, dF, 0.0f, (int32_t) (c * c));
        Exp(dF, dF, (int32_t) (c * c));
        BuildTri(tF, false, rows);
        PipeBarrier<PIPE_V>();
        Mul(tF, dF, tF, (int32_t) (c * c));      // dec_strict

        // L = dec_strict .* G_kk
        DataCopy(ccF, gGkk, (int32_t) (c * c));
        PipeBarrier<PIPE_ALL>();
        Mul(ccF, ccF, tF, (int32_t) (c * c));
        PipeBarrier<PIPE_ALL>();

        // Gqk_d = dec_incl .* G_qk
        BuildTri(tF, true, rows);
        PipeBarrier<PIPE_V>();
        Mul(dF, dF, tF, (int32_t) (c * c));      // dec_incl
        PipeBarrier<PIPE_ALL>();
        DataCopy(tF, gGqk, (int32_t) (c * c));
        PipeBarrier<PIPE_ALL>();
        Mul(tF, tF, dF, (int32_t) (c * c));
        PipeBarrier<PIPE_ALL>();
        SplitOne(tF, 0, gGqkhi, gGqklo, c * c, dF);
        PipeBarrier<PIPE_ALL>();

        // Delta = V - exp(c_t) P_k  (rowsTile-row slices)
        for (uint32_t r0 = 0; r0 < rows; r0 += rowsTile) {
            const uint32_t rg = MinU32(rowsTile, rows - r0);
            LoadRows(dF[r0 * s16], gV, vBase, params.v_s2, t0 + r0, rg, s, s16);
            DataCopy(fF, gPk[r0 * s16], (int32_t) (rg * s16));
            PipeBarrier<PIPE_ALL>();
            BuildRowTile(tF, expVec, r0, rg, s16);
            PipeBarrier<PIPE_V>();
            Mul(fF, fF, tF, (int32_t) (rg * s16));
            Sub(dF[r0 * s16], dF[r0 * s16], fF, (int32_t) (rg * s16));
            PipeBarrier<PIPE_ALL>();
        }

        // forward substitution D = (I+L)^-1 Delta, beta applied to the solved row.
        // The Level-2 Axpy(count) does SetMaskCount + SetMask + vaxpy + ResetMask + SetMaskNorm on
        // every call, i.e. five scalar operations for one 128-element row update - the solve is
        // 2016 of those per chunk. When s is a multiple of the 64-lane repeat, the Level-0 form
        // sets the same full mask with a single SetMask and issues vaxpy with repeat = s/64, which
        // is the identical computation with a third of the scalar traffic.
        if ((s & 63u) == 0u) {
            const uint8_t ax_rep = (uint8_t) (s / 64u);
            const UnaryRepeatParams ax_rp(1, 1, 8, 8);
            // Hoist the mask out of the 2016-update loop: every update below covers whole 64-lane
            // repeats, so one full mask stays valid until the solve ends. Both intrinsics are
            // issued with isSetMask = false; nothing else in the loop touches the mask register.
            SetMaskNorm();
            SetVectorMask<float>((int32_t) 64);
            for (uint32_t t = 0; t < rows; ++t) {
                for (uint32_t p = 0; p < t; ++p) {
                    const float coef = ccF.GetValue((int32_t) (t * c + p));
                    Axpy<float, float, false>(dF[t * s16], dF[p * s16], -coef, (uint64_t) 0, ax_rep, ax_rp);
                }
                Muls<float, false>(dF[t * s16], dF[t * s16], betaVec.GetValue((int32_t) t),
                        (uint64_t) 0, ax_rep, ax_rp);
            }
        } else {
            for (uint32_t t = 0; t < rows; ++t) {
                for (uint32_t p = 0; p < t; ++p) {
                    const float coef = ccF.GetValue((int32_t) (t * c + p));
                    Axpy(dF[t * s16], dF[p * s16], -coef, (int32_t) s);
                }
                RowMuls(dF[t * s16], dF[t * s16], betaVec.GetValue((int32_t) t), 1, s, s16);
            }
        }
        PipeBarrier<PIPE_ALL>();
        ZeroRows(dF, rows, c, s16);
        PipeBarrier<PIPE_ALL>();
        SplitTrans(dF, gDhi, gDlo, c * s16);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ __attribute__((noinline)) void Cube2() {
        const int32_t c   = (int32_t) params.c;
        const int32_t s16 = (int32_t) params.s16;
        cube->Gemm3(cube->out, gGqkhi, gGqklo, gDhi, gDlo, gOuti, c, s16, c);
        cube->Gemm3(cube->out, gDhi, gDlo, gKthi, gKtlo, gU2, s16, s16, c);
    }

    __aicore__ __attribute__((noinline)) void PhaseC(uint32_t rows, uint32_t t0) {
        const uint32_t s   = params.s;
        const uint32_t s16 = params.s16;

        // O = exp(c_t) P_q + OUTi ; store the real rows into the gdn output
        // the strided store's row gap is a 16-bit block count; keep the per-row path if h is huge
        const bool row_copy = (s & 7u) == 0u && (params.h - 1u) * (s / 8u) <= 0xffffu;
        for (uint32_t r0 = 0; r0 < rows; r0 += rowsTile) {
            const uint32_t rg = MinU32(rowsTile, rows - r0);
            DataCopy(dF, gPq[r0 * s16], (int32_t) (rg * s16));
            DataCopy(fF, gOuti[r0 * s16], (int32_t) (rg * s16));
            PipeBarrier<PIPE_ALL>();
            BuildRowTile(tF, expVec, r0, rg, s16);
            PipeBarrier<PIPE_V>();
            Mul(dF, dF, tF, (int32_t) (rg * s16));
            Add(dF, dF, fF, (int32_t) (rg * s16));
            PipeBarrier<PIPE_ALL>();
            if (row_copy) {
                // consecutive tokens of one head are s floats wide and h*s apart; one strided
                // copy replaces rg single-row copies (classic dav-m200 row-tile store)
                const uint64_t out_row = outBaseRow + (uint64_t) (t0 + r0) * params.h;
                DataCopyParams p((uint16_t) rg, (uint16_t) (s / 8u),
                        (uint16_t) ((s16 - s) / 8u), (uint16_t) ((params.h - 1u) * (s / 8u)));
                DataCopy(gOut[out_row * params.out_row_stride], dF, p);
            } else {
                for (uint32_t r = 0; r < rg; ++r) {
                    const uint64_t out_row = outBaseRow + (uint64_t) (t0 + r0 + r) * params.h;
                    DataCopyParams p((uint16_t) 1, (uint16_t) (params.out_row_stride / 8u),
                            (uint16_t) 0, (uint16_t) 0);
                    DataCopy(gOut[out_row * params.out_row_stride], dF[r * s16], p);
                }
            }
            PipeBarrier<PIPE_ALL>();
        }

        // M <- exp(c_C) M + D^T K'^T, columns >= s untouched (they stay zero)
        const float eC = expVec.GetValue((int32_t) (rows - 1u));
        for (uint32_t r0 = 0; r0 < s16; r0 += rowsTile) {
            const uint32_t rg = MinU32(rowsTile, s16 - r0);
            DataCopy(dF, gU2[r0 * s16], (int32_t) (rg * s16));
            DataCopy(fF, gMf32[r0 * s16], (int32_t) (rg * s16));
            PipeBarrier<PIPE_ALL>();
            RowMuls(fF, fF, eC, rg, s, s16);      // eC * M
            RowAdd(dF, dF, fF, rg, s, s16);       // U2 + eC * M (real columns)
            if (s16 != s) {
                RowMul(dF, dF, maskRow, rg, s16, s16);  // keep the K padding columns zero
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(gMf32[r0 * s16], dF, (int32_t) (rg * s16));
            SplitOne(dF, 0, gMhi[r0 * s16], gMlo[r0 * s16], rg * s16, tF);
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ __attribute__((noinline)) void FinalState() {
        const uint32_t s   = params.s;
        const uint32_t s16 = params.s16;
        if (!params.state_padded && (s & 7u) == 0u) {
            // flat dst: rows are back to back, so one strided copy per rowsTile rows replaces the
            // per-row loop (math identical, 32x fewer copy instructions and barriers)
            for (uint32_t r0 = 0; r0 < s; r0 += rowsTile) {
                const uint32_t rg = MinU32(rowsTile, s - r0);
                DataCopyParams pin((uint16_t) rg, (uint16_t) (s / 8u),
                        (uint16_t) ((s16 - s) / 8u), (uint16_t) ((s16 - s) / 8u));
                DataCopy(dF, gMf32[r0 * s16], pin);
                PipeBarrier<PIPE_ALL>();
                DataCopyParams pout((uint16_t) rg, (uint16_t) (s / 8u), (uint16_t) ((s16 - s) / 8u), (uint16_t) 0);
                DataCopy(gOut[params.state_base + (uint64_t) pair * s * s + (uint64_t) r0 * s], dF, pout);
                PipeBarrier<PIPE_ALL>();
            }
            return;
        }
        for (uint32_t r = 0; r < s; ++r) {
            DataCopy(dF, gMf32[r * s16], (int32_t) s16);
            PipeBarrier<PIPE_ALL>();
            if (params.state_padded) {
                const uint64_t row_index = params.attn_rows + (uint64_t) pair * s + r;
                DataCopyParams p((uint16_t) 1, (uint16_t) (params.out_row_stride / 8u), (uint16_t) 0,
                        (uint16_t) 0);
                DataCopy(gOut[row_index * params.out_row_stride], dF, p);
            } else {
                DataCopyParams p((uint16_t) 1, (uint16_t) (s / 8u), (uint16_t) 0, (uint16_t) 0);
                DataCopy(gOut[params.state_base + (uint64_t) pair * s * s + (uint64_t) r * s], dF, p);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> bufD, bufCC, bufF, bufT, bufS;
    TBuf<TPosition::VECCALC> wsGram, wsProj, wsOut;

    LocalTensor<float> dF, ccF, fF, tF, sF;
    LocalTensor<half>  fH, tH;
    LocalTensor<float> cVec, expVec, rVec, betaVec, maskRow, gTile, bTile;

    GlobalTensor<float> gQ, gK, gV, gG, gBeta, gStateIn, gOut;
    GlobalTensor<half>  gKhi, gKlo, gQhi, gQlo, gMhi, gMlo, gKthi, gKtlo, gGqkhi, gGqklo, gDhi, gDlo;
    GlobalTensor<float> gGkk, gGqk, gPk, gPq, gOuti, gU2, gMf32;

    GdnCube * cube = nullptr;

    gdn_chunk_params params;

    uint32_t pair = 0, head = 0, seq = 0, hkh = 0;
    uint32_t rowsTile = 16;
    uint64_t qBase = 0, kBase = 0, vBase = 0, gBase = 0, bBase = 0, stateBase = 0, outBaseRow = 0;
};

// Kept out of the kernel entry so the Cube holder and the kernel state live in different stack
// frames (dav-m200 caps a single function's frame at 16 KB).
__aicore__ inline void RunGdnChunk(GM_ADDR qGm, GM_ADDR kGm, GM_ADDR vGm, GM_ADDR gGm,
        GM_ADDR betaGm, GM_ADDR stateInGm, GM_ADDR outGm, GM_ADDR wsGm, GM_ADDR paramsGm) {
    // `op` owns the TPipe, so it must be constructed before the Cube holder: the Matmul objects
    // capture the TPipe at construction time.
    GdnChunk310 op;
    GdnCube cube;
    op.Init(qGm, kGm, vGm, gGm, betaGm, stateInGm, outGm, wsGm, paramsGm, cube);
    op.Process();
}

} // namespace

extern "C" __global__ __aicore__ void gdn_chunk_kernel(GM_ADDR qGm, GM_ADDR kGm, GM_ADDR vGm, GM_ADDR gGm,
        GM_ADDR betaGm, GM_ADDR stateInGm, GM_ADDR outGm, GM_ADDR wsGm, GM_ADDR paramsGm) {
    // 310P only accepts the combined AI Core task type
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AICORE);

    gdn_chunk_params params;
    {
        __gm__ uint32_t * w = reinterpret_cast<__gm__ uint32_t *>(paramsGm);
        uint32_t *        d = reinterpret_cast<uint32_t *>(&params);
        for (uint32_t i = 0; i < sizeof(gdn_chunk_params) / sizeof(uint32_t); ++i) {
            d[i] = w[i];
        }
    }
    if ((uint32_t) GetBlockIdx() >= params.pairs) {
        return;
    }

    RunGdnChunk(qGm, kGm, vGm, gGm, betaGm, stateInGm, outGm, wsGm, paramsGm);
}


#endif
