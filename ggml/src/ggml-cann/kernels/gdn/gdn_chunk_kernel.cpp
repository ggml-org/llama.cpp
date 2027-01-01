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

#include "kernel_operator.h"
#include "gdn_chunk_kernel.h"

using namespace AscendC;

namespace {

// The fallback uses at most 32 rows of scratch for each FP32 state update.
__aicore__ inline void gdn_dot(LocalTensor<float> out, LocalTensor<float> m, LocalTensor<float> x,
                              LocalTensor<float> tmp, uint32_t rows, uint32_t d) {
    const uint8_t stride = d / 8;
    for (uint32_t j = 0; j < d; j += 64) {
        Mul(tmp[j], m[j], x[j], uint64_t(d - j < 64 ? d - j : 64), rows, {1, 1, 1, stride, stride, 0});
    }
    if (d > 64) {
        Add(tmp, tmp, tmp[64], uint64_t(d - 64), rows, {1, 1, 1, stride, stride, stride});
    }
    ReduceRepeat<ReduceType::SUM>(out, tmp, d < 64 ? d : 64, rows, 1, 1, stride);
}

__aicore__ inline void gdn_step(LocalTensor<float> state, LocalTensor<float> k, LocalTensor<float> q,
                               LocalTensor<float> v, LocalTensor<float> sums, LocalTensor<float> delta,
                               LocalTensor<float> tmp, uint32_t count, uint32_t d,
                               float decay, float beta, float scale) {
    for (uint32_t r = 0; r < count; r += 32) {
        const uint32_t rows = count - r < 32 ? count - r : 32;
        auto m = state[r * d];
        auto out = v[r];
        Muls(m, m, decay, rows * d);
        gdn_dot(sums, m, k, tmp, rows, d);
        Sub(sums, out, sums, rows);
        Muls(sums, sums, beta, rows);
        Brcb(delta, sums, rows / 8, BrcbRepeatParams(1, 8));
        for (uint32_t j = 0; j < d; j += 64) {
            MulAddDst(m[j], k[j], delta, uint64_t(d - j < 64 ? d - j : 64), rows, {1, 1, 0, uint8_t(d / 8), 0, 1});
        }
        gdn_dot(out, m, q, tmp, rows, d);
        Muls(out, out, scale, rows);
    }
}

} // namespace

#if CANN_ARCH_910B

// One AIC computes the matrix products. Two AIVs split the value columns and retain the FP32 state in UB.
// The Cube writes alternating output tiles. Phase2 flushes the previous tile while the state update runs.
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
//   12 correction ready   13 K projection done   14 intra done (O tile final)
// Drain all pipes before flag 7. PIPE_MTE3 alone does not order pending writes.

#define ASCENDC_CUBE_ONLY
#include "lib/matmul_intf.h"
#include "kernel_tiling/kernel_tiling.h"

namespace {

constexpr uint32_t C = GDN_CHUNK_C;
constexpr uint32_t E_CC = C * C;
constexpr uint32_t K3C = 3 * C;  // 192, GEMM K for intra/state

template <HardEvent E>
__aicore__ inline void Sync(int32_t id = 0) {
    SetFlag<E>(id);
    WaitFlag<E>(id);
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

// Cube side: full-width operands written by both AIVs
using MmIn = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bfloat16_t>;
using MmOut = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>;
using MmObj = Matmul<MmIn, MmIn, MmOut>;
// f32 operands for the 4-block solve correction: no hi/lo split and more accurate than the bf16 hi/lo 3-pass it replaces
using MmInF = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>;
using MmObjF = Matmul<MmInF, MmInF, MmOut>;

enum class Transpose { None, A, B };

template <typename MM, typename T>
__aicore__ inline void Gemm(MM & mm, int32_t m, int32_t n, int32_t k,
        const GlobalTensor<T> & a, const GlobalTensor<T> & b, const GlobalTensor<float> & c,
        Transpose trans, uint8_t accumulate = 0, int32_t pitch = 0) {
    const int32_t stride = pitch ? pitch : k;
    mm.SetOrgShape(m, n, stride, stride);
    mm.SetTail(m, n, k);
    mm.SetTensorA(a, trans == Transpose::A);
    mm.SetTensorB(b, trans == Transpose::B);
    mm.IterateAll(c, accumulate);
}

// Both sides of the MIX kernel use the same per-pair workspace.
struct GdnWorkspace {
    GlobalTensor<bfloat16_t> qOp, qsOp, kOp, kOpB, ksOp, mOp, dOpS, intra;
    GlobalTensor<float> dAll, lf, gkk, gqk, pk, u2, c1, oScr;

    __aicore__ inline void Bind(GM_ADDR wh, const gdn_chunk_rt & rt) {
        const auto & ws = rt.ws;
        const uint32_t dp = rt.dp, k3d = 3 * dp, e_cd = C * dp;
        auto asBf = [](__gm__ uint8_t * p) { return reinterpret_cast<__gm__ bfloat16_t *>(p); };
        qOp.SetGlobalBuffer(asBf(wh + ws.q), C * k3d);
        qsOp.SetGlobalBuffer(asBf(wh + ws.qs), C * k3d);
        kOp.SetGlobalBuffer(asBf(wh + ws.k), C * k3d);
        kOpB.SetGlobalBuffer(asBf(wh + ws.kb), C * k3d);
        ksOp.SetGlobalBuffer(asBf(wh + ws.ks), K3C * dp);
        mOp.SetGlobalBuffer(asBf(wh + ws.m), dp * k3d);
        intra.SetGlobalBuffer(asBf(wh + ws.intra), C * K3C);
        dOpS.SetGlobalBuffer(asBf(wh + ws.ds), K3C * dp);
        dAll.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + ws.dall), e_cd);
        lf.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + ws.lf), E_CC);
        c1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + ws.c1), (C / 4) * dp);
        gkk.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + ws.gkk), E_CC);
        gqk.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + ws.gqk), E_CC);
        pk.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + ws.pk), e_cd);
        u2.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + ws.u2), dp * dp);
        // O scratch, double buffered by chunk parity starting at ws.pq
        oScr.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wh + ws.pq), 2 * e_cd);
    }
};

__aicore__ inline void RunCube(__gm__ uint8_t* wh, gdn_chunk_tiling & tiling, uint32_t nChunks,
                               uint32_t valid_last, const gdn_chunk_rt & rt, bool bf16, AscendC::TPipe * pipe) {
    const uint32_t dp   = rt.dp;
    const uint32_t k3d  = 3 * dp;
    const uint32_t e_cd = C * dp;

    MmObj mmGP, mmIntra, mmState;
    MmObjF mmCorr;
    REGIST_MATMUL_OBJ(pipe, GetSysWorkSpacePtr(), mmState, &tiling.state, mmIntra, &tiling.intra,
                      mmGP, &tiling.gp, mmCorr, &tiling.corr);
    GdnWorkspace w;
    w.Bind(wh, rt);

    for (uint32_t n = 0; n < nChunks; ++n) {
        CrossCoreWaitFlag<0x2>(7);   // V0 done on BOTH AIVs: operands ready
        const uint32_t rows = n + 1 == nChunks ? valid_last : C;
        const uint32_t m = (rows + 15u) & ~15u;
        const uint32_t gram_k = bf16 ? dp : k3d;
        Gemm(mmGP, m, C, gram_k, bf16 ? w.kOpB : w.kOp, w.kOpB, w.gkk, Transpose::B);
        Gemm(mmGP, m, C, gram_k, w.qOp, w.kOpB, w.gqk, Transpose::B);
        CrossCoreSetFlag<0x2, PIPE_FIX>(8);

        // BF16 K has no low part. Skip the first copy of state_hi in [hi, hi, lo].
        const uint32_t skip = bf16 ? dp : 0;
        Gemm(mmGP, m, dp, k3d - skip, w.kOp, w.mOp[skip], w.pk, Transpose::B, 0, k3d);
        CrossCoreSetFlag<0x2, PIPE_FIX>(13);  // Start the solve while the Cube projects Q.
        GlobalTensor<float> oT = w.oScr[(n & 1u) * e_cd];
        Gemm(mmGP, m, dp, k3d, w.qsOp, w.mOp, oT, Transpose::B);
        for (uint32_t row = C / 4; row < rows; row += C / 4) {
            CrossCoreWaitFlag<0x2>(11);
            Gemm(mmCorr, C / 4, dp, C, w.lf[row * C], w.dAll, w.c1, Transpose::None);
            CrossCoreSetFlag<0x2, PIPE_FIX>(12);
        }
        CrossCoreWaitFlag<0x2>(9);   // V1 done on BOTH AIVs: masked Gqk + D ready
        // state GEMM FIRST so the M update (the chain) does not wait for the intra (pure output)
        Gemm(mmState, dp, dp, K3C, w.dOpS, w.ksOp, w.u2, Transpose::A);
        CrossCoreSetFlag<0x2, PIPE_FIX>(10);  // state done: M update can start
        // Finish reading the state operands before the next GEMM reuses the Cube buffers.
        PipeBarrier<PIPE_ALL>();
        Gemm(mmIntra, m, dp, K3C, w.intra, w.dOpS, oT, Transpose::None, 1);
        CrossCoreSetFlag<0x2, PIPE_FIX>(14);  // intra done: O tile final in the scratch
    }
    // both AIVs of this block are done writing (state store included) before the AIC leaves
    CrossCoreWaitFlag<0x2>(15);
    mmGP.End();
    mmIntra.End();
    mmState.End();
    mmCorr.End();
}

// Each AIV owns half of the padded value columns.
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
    // valid value columns of a tile that starts at column c0 of an op tensor (real head size s)
    __aicore__ inline uint32_t ColsAt(uint32_t c0) const
    {
        if (c0 >= s_) {
            return 0;
        }
        const uint32_t left = s_ - c0;
        return left < h_d_ ? left : h_d_;
    }
    // valid token rows of chunk n: the last chunk may be shorter than the C-row tile
    __aicore__ inline uint32_t RowsHere(uint32_t n) const
    {
        return (n + 1u == params_.n_chunks) ? valid_last_ : C;
    }

    // Zero unused rows and columns so they contribute nothing to the products.
    __aicore__ inline void CopyInColsF32S(const LocalTensor<float>& ub, const GlobalTensor<float>& gm,
                                          uint64_t row_off, uint32_t c0, uint32_t rows, uint32_t row_stride)
    {
        const uint32_t vc = ColsAt(c0);
        if (vc < h_d_) {
            Sync<HardEvent::V_MTE2>();
            Duplicate(ub, 0.0f, C * h_d_);
            Sync<HardEvent::V_MTE2>();
        }
        if (vc > 0) {
            DataCopyParams p;
            p.blockCount = (uint16_t) rows;
            p.blockLen   = (uint16_t) (vc * 4 / 32);
            p.srcStride  = (uint16_t) ((row_stride - vc) * 4 / 32);
            p.dstStride  = (uint16_t) ((h_d_ - vc) * 4 / 32);
            DataCopy(ub, gm[row_off + c0], p);
        }
        if (vc == h_d_ && rows < C) {
            Sync<HardEvent::MTE2_V>();
            Duplicate(ub[rows * h_d_], 0.0f, (C - rows) * h_d_);
            Sync<HardEvent::V_MTE2>();
        }
    }
    __aicore__ inline void LoadBf16Columns(const GlobalTensor<bfloat16_t> & src, uint64_t row_off,
                                           uint32_t rows, uint32_t stride) {
        const uint32_t cols = ColsAt(c0_);
        if (cols < h_d_ || rows < C) {
            Duplicate(Hi_.template ReinterpretCast<half>(), (half) 0, e_ch_);
            Sync<HardEvent::V_MTE2>();
        }
        if (cols) {
            DataCopy(Hi_, src[row_off + c0_], {
                (uint16_t) rows, (uint16_t) (cols / 16),
                (uint16_t) ((stride - cols) / 16), (uint16_t) ((h_d_ - cols) / 16),
            });
            Sync<HardEvent::MTE2_V>();
        }
    }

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
    // Each AIV owns h_d_ consecutive columns of the workspace.
    __aicore__ inline void LoadColumns(const LocalTensor<float> & ub, const GlobalTensor<float> & gm,
                                       uint32_t row, uint32_t rows)
    {
        DataCopyParams p((uint16_t) rows, (uint16_t) (h_d_ / 8), (uint16_t) ((dp_ - h_d_) / 8), 0);
        DataCopy(ub, gm[(uint64_t) row * dp_ + c0_], p);
    }

    __aicore__ inline void StoreColumns(const GlobalTensor<float> & gm, const LocalTensor<float> & ub,
                                        uint32_t row, uint32_t rows)
    {
        DataCopyParams p((uint16_t) rows, (uint16_t) (h_d_ / 8), 0, (uint16_t) ((dp_ - h_d_) / 8));
        DataCopy(gm[(uint64_t) row * dp_ + c0_], ub, p);
    }

    // The three products retain hi*hi, lo*hi and hi*lo.
    __aicore__ inline void StoreOperand(const GlobalTensor<bfloat16_t> & gm, uint32_t stride, uint32_t step,
                                        const LocalTensor<bfloat16_t> & second, const LocalTensor<bfloat16_t> & third)
    {
        DataCopyParams p(C, (uint16_t) (h_d_ / 16), 0, (uint16_t) ((stride - h_d_) / 16));
        DataCopy(gm[c0_], Hi_, p);
        DataCopy(gm[step + c0_], second, p);
        DataCopy(gm[2 * step + c0_], third, p);
    }

    // Flush the previous output before the Cube reuses its tile.
    __aicore__ inline void FlushO(uint32_t m)
    {
        LoadColumns(T_, w.oScr, (m & 1u) * C, C);
        Sync<HardEvent::MTE2_V>();
        if (params_.qkv_bf16) {
            Muls(T_, T_, params_.scale, e_ch_);
        }
        Sync<HardEvent::V_MTE3>();
        CopyOutColsF32S(oG_, T_, (uint64_t) m * C * (params_.s * params_.h), c0_, RowsHere(m), (params_.s * params_.h));
        Sync<HardEvent::MTE3_V>();   // T_ is reused by the vector unit later
    }
    // Broadcast one 32-byte block per token and reuse it across the row.
    __aicore__ inline void ScaleRows(const LocalTensor<float> & dst, const LocalTensor<float> & src,
                                     const LocalTensor<float> & scale, uint32_t cols)
    {
        Brcb(scales_, scale, C / 8, BrcbRepeatParams(1, 8));
        const uint8_t stride = (uint8_t) (cols / 8);
        Mul(dst, src, scales_, (uint64_t) cols, (uint8_t) C, {1, 1, 0, stride, stride, 1});
    }

    // forward substitution on rows [t0,t1) of A_ (this AIV's value columns), coefficients in G_
    __aicore__ inline void SolveRows(uint32_t t0, uint32_t t1)
    {
        // The row width is constant for the entire triangular solve.
        SetMaskNorm();
        SetVectorMask<float>((int32_t) h_d_);
        const UnaryRepeatParams rp(1, 1, 8, 8);
        for (uint32_t t = t0 + 1; t < t1; ++t) {
            auto row = A_[t * h_d_];
#pragma unroll 4
            for (uint32_t j = t0; j < t; ++j) {
                Axpy<float, float, false>(row, A_[j * h_d_], -G_.GetValue(t * C + j), (uint64_t) 0, 1, rp);
            }
        }
        ResetMask();
    }

    __aicore__ inline void Recur(uint32_t n);
    bool unsafe_ = false;
    bool direct_output_ = false;
    gdn_chunk_params params_;
    uint32_t sub_, c0_, h_;
    // runtime shape: real head size, padded head size, per-AIV value width and the derived tile sizes
    uint32_t s_, dp_, h_d_, k3d_, e_cd_, e_ch_, valid_last_;
    GdnWorkspace w;
    TBuf<TPosition::VECCALC> bufM_, bufA_, bufB_, bufT_, bufG_, bufQ_, bufHi_, bufLo_, bufS_, bufDecay_;
    LocalTensor<float> Mf_, A_, B_, T_, G_, Q_, SC_, SA_, SBeta_, SF_, scales_, decay_;
    LocalTensor<bfloat16_t> Hi_, Lo_;
    GlobalTensor<bfloat16_t> qBf_, kBf_, vBf_;
    GlobalTensor<float> qG_, kG_, vG_, gG_, betaG_, m0G_, oG_, m1G_;
};

__aicore__ inline void GdnVec::Init(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR m0,
                                    GM_ADDR o, GM_ADDR m1, __gm__ uint8_t* wsBlock, uint32_t sub, uint32_t h,
                                    const gdn_chunk_params& p, const gdn_chunk_rt& rt, AscendC::TPipe* pipe)
{
    sub_ = sub;
    s_ = p.s;
    dp_ = rt.dp;
    h_d_ = dp_ / 2;
    k3d_ = 3 * dp_;
    e_cd_ = C * dp_;
    e_ch_ = C * h_d_;
    valid_last_ = p.n_tokens - (p.n_chunks - 1) * C;
    c0_  = sub * h_d_;
    params_ = p;
    h_ = h;

    qG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(q), (uint64_t) 1 << 31);
    qBf_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(q));
    kG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(k), (uint64_t) 1 << 31);
    kBf_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(k));
    vG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(v), (uint64_t) 1 << 31);
    vBf_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(v));
    gG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g), (uint64_t) 1 << 31);
    betaG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta), (uint64_t) 1 << 31);
    m0G_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(m0), (uint64_t) s_ * s_);
    oG_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(o), (uint64_t) 1 << 31);
    m1G_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(m1), (uint64_t) s_ * s_);
    w.Bind(wsBlock, rt);

    pipe->InitBuffer(bufM_, rt.ub_m);      // persistent state (its half)
    pipe->InitBuffer(bufA_, rt.ub_a);
    pipe->InitBuffer(bufB_, rt.ub_b);
    pipe->InitBuffer(bufT_, rt.ub_t);      // scratch / O staging
    pipe->InitBuffer(bufG_, rt.ub_g);      // full L / masked Gqk
    pipe->InitBuffer(bufQ_, rt.ub_q);      // masked Gqk rows of this AIV
    pipe->InitBuffer(bufHi_, rt.ub_hi);
    pipe->InitBuffer(bufLo_, rt.ub_lo);
    pipe->InitBuffer(bufS_, rt.ub_s);      // scalars
    pipe->InitBuffer(bufDecay_, rt.ub_decay);
    Mf_ = bufM_.Get<float>();
    A_ = bufA_.Get<float>();
    B_ = bufB_.Get<float>();
    T_ = bufT_.Get<float>();
    G_ = bufG_.Get<float>();
    Q_ = bufQ_.Get<float>();
    Hi_ = bufHi_.Get<bfloat16_t>();
    Lo_ = bufLo_.Get<bfloat16_t>();
    LocalTensor<float> s = bufS_.Get<float>();
    SC_ = s;
    SA_ = s[C];
    SBeta_ = s[2 * C];
    SF_ = s[3 * C];
    scales_ = s[4 * C];
    decay_ = bufDecay_.Get<float>();

    // Each AIV owns half the padded state rows and clears the unused lanes.
    const uint32_t srows = ColsAt(c0_);
    if (s_ == dp_ && srows == h_d_) {
        DataCopy(Mf_, m0G_[(uint64_t) c0_ * s_], h_d_ * dp_);
    } else {
        Duplicate(Mf_, 0.0f, h_d_ * dp_);
        Sync<HardEvent::V_MTE2>();
        if (srows > 0) {
            DataCopyParams p;
            p.blockCount = (uint16_t) srows;
            p.blockLen   = (uint16_t) (s_ * 4 / 32);
            p.srcStride  = 0;
            p.dstStride  = (uint16_t) ((dp_ - s_) * 4 / 32);
            DataCopy(Mf_, m0G_[(uint64_t) c0_ * s_], p);
        }
    }
    Sync<HardEvent::MTE2_V>();
}

// V0: cumsum, decay factors, q/k/ks hi-lo and state hi-lo operand prep -> GM
__aicore__ inline void GdnVec::Phase0(uint32_t n)
{
    const uint32_t rows = RowsHere(n);
    const uint32_t gate_count = rows * params_.h;
    // Stage contiguous gate rows only when the transfer fits the aligned scratch buffers.
    const bool gate_blk = params_.g_s1 == 1u && params_.b_s1 == 1u && params_.g_s2 == params_.h && params_.b_s2 == params_.h &&
                          (gate_count & 7u) == 0 && gate_count <= e_ch_ && gate_count <= E_CC;
    if (gate_blk) {
        DataCopy(T_, gG_[(uint64_t) n * C * params_.g_s2], gate_count);
        DataCopy(G_, betaG_[(uint64_t) n * C * params_.b_s2], gate_count);
    }
    if (!params_.qkv_bf16) {
        CopyInColsF32S(A_, qG_, (uint64_t) n * C * params_.q_s2, c0_, rows, params_.q_s2);
        CopyInColsF32S(B_, kG_, (uint64_t) n * C * params_.k_s2, c0_, rows, params_.k_s2);
    }

    Sync<HardEvent::MTE2_S>();
    if (gate_blk) {
        for (uint32_t t = 0; t < rows; ++t) {
            SC_.SetValue(t, T_.GetValue(t * params_.h + h_));
            SBeta_.SetValue(t, G_.GetValue(t * params_.h + h_));
        }
    } else {
        for (uint32_t t = 0; t < rows; ++t) {
            const uint64_t token = (uint64_t) n * C + t;
            SC_.SetValue(t, gG_.GetValue(token * params_.g_s2 + (uint64_t) h_ * params_.g_s1));
            SBeta_.SetValue(t, betaG_.GetValue(token * params_.b_s2 + (uint64_t) h_ * params_.b_s1));
        }
    }
    for (uint32_t t = rows; t < C; ++t) {
        SC_.SetValue(t, 0.0f);
        SBeta_.SetValue(t, 0.0f);
    }
    float acc = 0.0f;
    float growth = 0.0f;
    // Read a group before the serial prefix sum to hide UB load latency.
    for (uint32_t t = 0; t < C; t += 8) {
        float gates[8];
#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            gates[j] = SC_.GetValue(t + j);
        }
#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            growth += gates[j] > 0 ? gates[j] : 0.0f;
            acc += gates[j];
            SC_.SetValue(t + j, acc);
        }
    }
    // The positive sum bounds causal exponents. Large negative prefixes can cancel the causal mask.
    unsafe_ = growth > 80.0f || acc <= -1.0e30f;
    if (unsafe_) {
        // Keep the Cube handshake with neutral prefixes and discard its result in Phase2.
        acc = 0.0f;
        for (uint32_t t = 0; t < C; ++t) {
            SC_.SetValue(t, 0.0f);
        }
    }
    Sync<HardEvent::S_V>();
    Duplicate(SF_, acc, C);
    Sub(SF_, SF_, SC_, C);                      // c_C - c_t <= 0
    Exp(SA_, SC_, C);   // A_t = exp(c_t)
    Exp(SF_, SF_, C);   // exp(c_C - c_t)

    // k -> hi/lo first (k is in B_), using T_ as the f32 scratch so k survives for ks
    Sync<HardEvent::MTE2_V>();
    Sync<HardEvent::MTE3_V>();   // T_ was the O staging buffer (FlushO above)
    if (params_.qkv_bf16) {
        // The Gram matrices and K projection consume the original BF16 operands.
        LoadBf16Columns(kBf_, (uint64_t) n * C * params_.k_s2, rows, params_.k_s2);
        Sync<HardEvent::V_MTE3>();
        const DataCopyParams project_copy(C, h_d_ / 16, 0, (k3d_ - h_d_) / 16);
        DataCopy(w.kOp[c0_], Hi_, project_copy);
        DataCopy(w.kOp[dp_ + c0_], Hi_, project_copy);
        const DataCopyParams gram_copy(C, h_d_ / 16, 0, h_d_ / 16);
        DataCopy(w.kOpB[c0_], Hi_, gram_copy);
        Cast(B_, Hi_, RoundMode::CAST_NONE, e_ch_);
        Sync<HardEvent::MTE3_V>();
        Sync<HardEvent::V_MTE2>();
        LoadBf16Columns(qBf_, (uint64_t) n * C * params_.q_s2, rows, params_.q_s2);
        Sync<HardEvent::V_MTE3>();
        DataCopy(w.qOp[c0_], Hi_, gram_copy);
        Cast(A_, Hi_, RoundMode::CAST_NONE, e_ch_);
    } else {
        SplitHiLo(Hi_, Lo_, B_, T_, e_ch_);
        Sync<HardEvent::V_MTE3>();
        StoreOperand(w.kOp, k3d_, dp_, Lo_, Hi_);    // gram/proj A
        StoreOperand(w.kOpB, k3d_, dp_, Hi_, Lo_);   // gram B
        // q (pre-scaled) -> hi/lo, from A_
        Sync<HardEvent::MTE3_V>();
        Muls(A_, A_, params_.scale, e_ch_);
        SplitHiLo(Hi_, Lo_, A_, T_, e_ch_);
        Sync<HardEvent::V_MTE3>();
        StoreOperand(w.qOp, k3d_, dp_, Lo_, Hi_);
    }
    // second q layout, row-scaled by exp(c_t): the projection GEMM reads this and emits exp(c_t)*Pq straight into the O scratch tile
    Sync<HardEvent::MTE3_V>();   // Hi_/Lo_ are still being read by the qOp copy-out above
    ScaleRows(A_, A_, SA_, h_d_);
    SplitHiLo(Hi_, Lo_, A_, T_, e_ch_);   // T_ is free here (k already split, A_ is the source)
    Sync<HardEvent::V_MTE3>();
    StoreOperand(w.qsOp, k3d_, dp_, Lo_, Hi_);
    // ks = k * exp(c_C - c_t) -> hi/lo ; B_ still holds k
    Sync<HardEvent::MTE3_V>();
    ScaleRows(T_, B_, SF_, h_d_);
    SplitHiLo(Hi_, Lo_, T_, A_, e_ch_);
    Sync<HardEvent::V_MTE3>();
    StoreOperand(w.ksOp, dp_, e_cd_, Hi_, Lo_);

    // Split up to 32 state rows per pass to fit the hi and lo buffers.
    Sync<HardEvent::MTE3_V>();
    for (uint32_t r0 = 0; r0 < h_d_; r0 += 32) {
        const uint32_t nr = (h_d_ - r0) < 32 ? (h_d_ - r0) : 32;
        SplitHiLo(Hi_, Lo_, Mf_[r0 * dp_], T_, nr * dp_);
        Sync<HardEvent::V_MTE3>();
        // rows are full k3d_-wide: [hi|hi|lo] per row, dp_ columns per segment
        DataCopyParams p;
        p.blockCount = (uint16_t) nr;
        p.blockLen   = (uint16_t) (dp_ * 2 / 32);
        p.srcStride  = 0;
        p.dstStride  = (uint16_t) ((k3d_ - dp_) * 2 / 32);
        const uint32_t base = (c0_ + r0) * k3d_;
        DataCopy(w.mOp[base], Hi_, p);
        DataCopy(w.mOp[base + dp_], Hi_, p);
        DataCopy(w.mOp[base + 2 * dp_], Lo_, p);
        Sync<HardEvent::MTE3_V>();
    }
    Sync<HardEvent::V_MTE3>();
}

// V1: masks, Delta, forward substitution D = (I+L)^-1 Delta, D & Gqk hi/lo -> GM
__aicore__ inline void GdnVec::Phase1(uint32_t n)
{
    const uint32_t rows = RowsHere(n);
    if (params_.qkv_bf16) {
        Sync<HardEvent::MTE3_V>();
        LoadBf16Columns(vBf_, (uint64_t) n * C * params_.v_s2, rows, params_.v_s2);
        Cast(A_, Hi_, RoundMode::CAST_NONE, e_ch_);
    } else {
        CopyInColsF32S(A_, vG_, (uint64_t) n * C * params_.v_s2, c0_, rows, params_.v_s2);
    }
    // Build the causal decay once while the Cube computes the Gram matrices.
    Duplicate(decay_, -1.0e30f, E_CC);
    for (uint32_t t = 0; t < rows; ++t) {
        Duplicate(decay_[t * C], SC_.GetValue(t), t + 1);
    }
    Sub(decay_, decay_, SC_, (uint64_t) C, (uint8_t) C, {1, 1, 1, 8, 8, 0});
    Exp(decay_, decay_, E_CC);

    const uint32_t r0 = sub_ * (C / 2);
    CrossCoreWaitFlag<0x2>(8);
    DataCopy(G_, w.gkk, E_CC);
    DataCopy(Q_, w.gqk[r0 * C], E_CC / 2);
    Sync<HardEvent::MTE2_V>();
    Mul(Q_, Q_, decay_[r0 * C], E_CC / 2);
    ScaleRows(decay_, decay_, SBeta_, C);
    Mul(G_, G_, decay_, E_CC);
    // Wait before reusing the previous output operands.
    if (n > 0) CrossCoreWaitFlag<0x2>(14);
    // Split the masked Gram rows in batches that fit the staging buffers.
    const uint32_t nr = h_d_ < (C / 2) ? h_d_ : (C / 2);
    for (uint32_t rr = 0; rr < C / 2; rr += nr) {
        SplitHiLo(Hi_, Lo_, Q_[rr * C], T_, nr * C);
        Sync<HardEvent::V_MTE3>();
        // Pair [lo|hi|hi] with the state update's [hi|lo|hi] to accumulate all three products.
        const uint32_t base = (r0 + rr) * K3C;
        DataCopyParams p((uint16_t) nr, C / 16, 0, 2 * C / 16);
        DataCopy(w.intra[base], Lo_, p);
        DataCopy(w.intra[base + C], Hi_, p);
        DataCopy(w.intra[base + 2 * C], Hi_, p);
        Sync<HardEvent::MTE3_V>();   // Hi_/Lo_ are rewritten by the next pass
    }

    // Delta = beta_t * (v_t - exp(c_t) Pk_t)  -> A_ ; B_ holds Pk (freed after)
    CrossCoreWaitFlag<0x2>(13);                // K projection done
    LoadColumns(B_, w.pk, 0, C);           // Pk columns
    Sync<HardEvent::MTE2_V>();
    ScaleRows(B_, B_, SA_, h_d_);
    Sub(A_, A_, B_, e_ch_);
    ScaleRows(A_, A_, SBeta_, h_d_);

    constexpr uint32_t solve_rows = C / 4;
    if (rows > solve_rows) {
        // The Cube reads the full D tile. Zero the rows awaiting their solve.
        Sync<HardEvent::MTE3_V>();
        Duplicate(T_, 0.0f, (C - solve_rows) * h_d_);
        Sync<HardEvent::V_MTE3>();
        StoreColumns(w.dAll, T_, solve_rows, C - solve_rows);
        if (sub_ == 1) DataCopy(w.lf, G_, E_CC);
    }
    Sync<HardEvent::V_S>(1);
    for (uint32_t row = 0; row < rows; row += solve_rows) {
        const uint32_t next = row + solve_rows;
        SolveRows(row, next < rows ? next : rows);
        if (next < rows) {
            Sync<HardEvent::V_MTE3>();
            StoreColumns(w.dAll, A_[row * h_d_], row, solve_rows);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(11);
            CrossCoreWaitFlag<0x2>(12);
            LoadColumns(T_, w.c1, 0, solve_rows);
            Sync<HardEvent::MTE2_V>();
            Sub(A_[next * h_d_], A_[next * h_d_], T_, solve_rows * h_d_);
        }
    }
    if (rows < C) {
        Duplicate(A_[rows * h_d_], 0.0f, (C - rows) * h_d_);
    }

    // D -> bf16 hi/lo (T_ is free: it was the ks/K scratch)
    Sync<HardEvent::MTE3_V>();
    SplitHiLo(Hi_, Lo_, A_, T_, e_ch_);
    Sync<HardEvent::V_MTE3>();
    StoreOperand(w.dOpS, dp_, e_cd_, Lo_, Hi_);          // state A: [hi|lo|hi]
    Sync<HardEvent::V_MTE3>();

}

// Both AIVs keep their original state rows until the tile is committed.
__aicore__ inline void GdnVec::Recur(uint32_t n)
{
    const uint32_t rows = RowsHere(n);
    const uint64_t base = (uint64_t) n * C;
    auto k = B_;
    auto q = B_[dp_];
    PipeBarrier<PIPE_ALL>();
    Duplicate(B_, 0.0f, 2 * dp_);
    if (params_.qkv_bf16) {
        LoadBf16Columns(vBf_, base * params_.v_s2, rows, params_.v_s2);
        Cast(A_, Hi_, RoundMode::CAST_NONE, e_ch_);
    } else {
        CopyInColsF32S(A_, vG_, base * params_.v_s2, c0_, rows, params_.v_s2);
    }
    for (uint32_t t = 0; t < rows; ++t) {
        const uint64_t token = base + t;
        Sync<HardEvent::V_MTE2>();
        if (params_.qkv_bf16) {
            DataCopy(Hi_, kBf_[token * params_.k_s2], s_);
            DataCopy(Lo_, qBf_[token * params_.q_s2], s_);
            Sync<HardEvent::MTE2_V>();
            Cast(k, Hi_, RoundMode::CAST_NONE, s_);
            Cast(q, Lo_, RoundMode::CAST_NONE, s_);
        } else {
            DataCopy(k, kG_[token * params_.k_s2], s_);
            DataCopy(q, qG_[token * params_.q_s2], s_);
            Sync<HardEvent::MTE2_V>();
        }
        Duplicate(SA_, gG_.GetValue(token * params_.g_s2 + (uint64_t) h_ * params_.g_s1), 8);
        Exp(SA_, SA_, 8);
        Sync<HardEvent::V_S>();
        gdn_step(Mf_, k, q, A_[t * h_d_], SF_, scales_, G_, h_d_, dp_,
                 SA_.GetValue(0), SBeta_.GetValue(t), params_.scale);
    }
    Sync<HardEvent::V_MTE3>();
    CopyOutColsF32S(oG_, A_, base * s_ * params_.h, c0_, rows, s_ * params_.h);
    PipeBarrier<PIPE_ALL>();
}

// Update the FP32 state and flush the previous output tile.
__aicore__ inline void GdnVec::Phase2(uint32_t n)
{
    // Flag 14 released the previous tile in Phase1. Its parity keeps it separate from the current output.
    if (n >= 1 && !direct_output_) {
        Sync<HardEvent::V_MTE2>();   // T_ was read by the vector unit in phase 1
        FlushO(n - 1);
    }
    direct_output_ = unsafe_;
    if (unsafe_) {
        CrossCoreWaitFlag<0x2>(10);
        Recur(n);
        return;
    }
    // Decay the previous state while the Cube computes its update.
    Muls(Mf_, Mf_, SA_.GetValue(C - 1), h_d_ * dp_);
    CrossCoreWaitFlag<0x2>(10);
    // A_ holds 32 full rows of the state update.
    for (uint32_t r0 = 0; r0 < h_d_; r0 += 32) {
        const uint32_t nr = (h_d_ - r0) < 32 ? (h_d_ - r0) : 32;
        DataCopy(A_, w.u2[(uint64_t) (c0_ + r0) * dp_], nr * dp_);
        Sync<HardEvent::MTE2_V>();
        Add(Mf_[r0 * dp_], Mf_[r0 * dp_], A_, nr * dp_);         // + D^T Ks
        Sync<HardEvent::V_MTE2>();   // next pass reloads A_
    }
}

__aicore__ inline void GdnVec::Finish()
{
    // Only the final output tile still has a pending flag 14.
    if (params_.n_chunks > 0) {
        CrossCoreWaitFlag<0x2>(14);
        Sync<HardEvent::V_MTE2>();   // T_ was read by the vector unit in phase 1/2
        if (!direct_output_) {
            FlushO(params_.n_chunks - 1);
        }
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
    // Keep the AIC alive until both AIVs finish their state stores.
    CrossCoreSetFlag<0x2, PIPE_MTE3>(15);
}

} // namespace

// Fused MIX kernel: persistent over chunks, 1 AIC : 2 AIV, one block per (head, sequence)
extern "C" __global__ __mix__(1, 2) void gdn_chunk_kernel(
    GM_ADDR qGm, GM_ADDR kGm, GM_ADDR vGm, GM_ADDR gGm, GM_ADDR betaGm, GM_ADDR stateGm,
    GM_ADDR dstGm, GM_ADDR wsGm, __gm__ uint8_t * __kfc_workspace__ workspace,
    gdn_chunk_params p, gdn_chunk_tiling tiling) {
    const auto & rt = tiling.rt;

    uint32_t blk;
    if ASCEND_IS_AIC {
        blk = (uint32_t) GetBlockIdx();
    } else {
        blk = (uint32_t) GetBlockIdx() >> 1;   // AIV blockIdx = 2*logicCore + sub
    }
    if (blk >= p.h * p.n_seqs) {
        return;
    }
    const uint32_t h   = blk % p.h;
    const uint32_t seq = blk / p.h;
    const uint32_t qh  = h % p.hk;

    __gm__ uint8_t* wsBlock = wsGm + (uint64_t) blk * rt.ws_bytes;

    AscendC::TPipe pipe;
    if ASCEND_IS_AIC {
        RunCube(wsBlock, tiling, p.n_chunks, p.n_tokens - (p.n_chunks - 1) * C, rt, p.qkv_bf16, &pipe);
        return;
    }
    if ASCEND_IS_AIV {
        const uint32_t ss = p.s;            // real head size
        const uint32_t T  = p.n_tokens;     // real tokens per sequence (n_chunks covers them)
        const uint32_t elem_bytes = p.qkv_bf16 ? sizeof(bfloat16_t) : sizeof(float);
        GM_ADDR qb = qGm + ((uint64_t) seq * p.q_s3 + (uint64_t) qh * p.q_s1) * elem_bytes;
        GM_ADDR kb = kGm + ((uint64_t) seq * p.k_s3 + (uint64_t) qh * p.k_s1) * elem_bytes;
        GM_ADDR vb = vGm + ((uint64_t) seq * p.v_s3 + (uint64_t) h * p.v_s1) * elem_bytes;
        // Keep gates at the aligned sequence start. Phase0 selects the head after the block copy.
        GM_ADDR gb = gGm + (uint64_t) (seq * p.g_s3) * sizeof(float);
        GM_ADDR bb = betaGm + (uint64_t) (seq * p.b_s3) * sizeof(float);
        GM_ADDR mb = stateGm + (uint64_t) (seq * p.s_s3 + (uint64_t) h * ss * ss) * sizeof(float);
        GM_ADDR ob = dstGm + (uint64_t) (seq * T * (uint64_t) p.s * p.h + (uint64_t) h * ss) * sizeof(float);
        // the final state goes to the snapshot tail of dst
        const uint64_t attn_elems = (uint64_t) ss * p.h * T * p.n_seqs;
        GM_ADDR sb = dstGm + (attn_elems + (uint64_t) (seq * p.h + h) * ss * ss) * sizeof(float);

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


// Keep the by-value call in the AscendC translation unit so both sides use the same struct ABI.
extern "C" void gdn_chunk_launch_kernel(uint32_t blocks, void * stream,
        GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR state, GM_ADDR dst,
        GM_ADDR ws, GM_ADDR sys, const gdn_chunk_params * params, const gdn_chunk_tiling * tiling) {
    gdn_chunk_kernel<<<blocks, nullptr, stream>>>(q, k, v, g, beta, state, dst, ws, sys, *params, *tiling);
}

#elif CANN_ARCH_310P
// Adapted from QLiangong, ggml-org/llama.cpp#35071.
// Each block retains the FP32 state of one sequence and value head across tiles.

#include "gdn_args.h"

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
    TBuf<TPosition::A1> a1, kq1;
    TBuf<TPosition::B1> b1;
    TBuf<TPosition::A2> a2;
    TBuf<TPosition::B2> b2;
    TBuf<TPosition::CO1> c1;
    TBuf<TPosition::VECCALC> packed, work;

    __aicore__ inline void copy_plane(LocalTensor<half> dst, LocalTensor<half> src, uint32_t rows, uint32_t cols) {
        fence<HardEvent::V_MTE3>();
        const uint16_t gap = static_cast<uint16_t>(cols / F - 1);
#pragma unroll
        for (uint32_t j = 0; j < cols / F; ++j) {
            DataCopy(dst[j * rows * F], src[j * F], {static_cast<uint16_t>(rows), 1, gap, 0});
        }
    }

    __aicore__ inline void stage(LocalTensor<float> x, LocalTensor<half> l1,
                                 uint32_t rows, uint32_t cols) {
        const uint32_t count = rows * cols;
        auto h = packed.Get<half>();
        auto err = work.Get<float>();
        Cast(h, x, RoundMode::CAST_NONE, count);
        // Copy the high plane while the vector unit computes the residual.
        fence<HardEvent::MTE1_MTE3>();
        copy_plane(l1, h, rows, cols);
        PipeBarrier<PIPE_V>();
        Cast(err, h, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Sub(err, x, err, count);
        PipeBarrier<PIPE_V>();
        Cast(h[plane], err, RoundMode::CAST_NONE, count);
        copy_plane(l1[plane], h[plane], rows, cols);
        fence<HardEvent::MTE3_V>();
        fence<HardEvent::MTE3_MTE1>();
    }

    // A transposed input already has contiguous fractals in the required order.
    __aicore__ inline void load(LocalTensor<half> l0, LocalTensor<half> l1, uint32_t groups,
                               uint16_t repeats, uint16_t stride, bool transpose) {
        fence<HardEvent::M_MTE1>();
        const LoadData2dParams spec(0, repeats, stride, 0, 0, transpose, 0);
        for (uint32_t s = 0; s < 2; ++s) {
            for (uint32_t i = 0; i < groups; ++i) {
                LoadData(l0[s * plane + i * repeats * F * F], l1[s * plane + i * F * F], spec);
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
        fence<HardEvent::V_M>();
    }

public:
    __aicore__ inline void init(TPipe & pipe) {
        pipe.InitBuffer(a1, 2 * plane * sizeof(half));
        pipe.InitBuffer(kq1, 2 * plane * sizeof(half));
        pipe.InitBuffer(b1, 2 * plane * sizeof(half));
        pipe.InitBuffer(a2, 2 * plane * sizeof(half));
        pipe.InitBuffer(b2, 2 * plane * sizeof(half));
        pipe.InitBuffer(c1, plane * sizeof(float));
        pipe.InitBuffer(packed, 2 * plane * sizeof(half));
        pipe.InitBuffer(work, plane * sizeof(float));
    }

    // The sum of squares bounds every operand. Keep the threshold below the largest finite half.
    template <uint32_t n, uint32_t m>
    __aicore__ inline bool fits_half(LocalTensor<float> x, LocalTensor<float> y, LocalTensor<float> scratch) {
        auto norm = work.Get<float>();
        auto tmp = packed.Get<float>();
        constexpr uint32_t size = n > plane ? plane : n;
        static_assert(n % size == 0 && m <= size && size <= 64 * 64);
        Mul(norm, x, x, size);
        for (uint32_t i = size; i < n; i += size) {
            MulAddDst(norm, x[i], x[i], size);
        }
        MulAddDst(norm, y, y, m);
        PipeBarrier<PIPE_V>();
        ReduceRepeat<ReduceType::SUM>(tmp, norm, 64, size / 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        ReduceRepeat<ReduceType::SUM>(scratch, tmp, size / 64, 1, 1, 1, 8);
        fence<HardEvent::V_S>();
        return scratch.GetValue(0) < 65500.0f * 65500.0f;
    }

    __aicore__ inline void left(LocalTensor<float> x, uint32_t m, uint32_t k, bool transposed) {
        stage(x, a1.Get<half>(), transposed ? k : m, transposed ? m : k);
        const uint32_t groups = transposed ? 1 : m / F;
        load(a2.Get<half>(), a1.Get<half>(), groups, m * k / (F * F * groups), groups, transposed);
    }

    __aicore__ inline void right(LocalTensor<float> x, uint32_t k, uint32_t n, bool transposed) {
        stage(x, b1.Get<half>(), transposed ? n : k, transposed ? k : n);
        const uint32_t groups = transposed ? 1 : k / F;
        load(b2.Get<half>(), b1.Get<half>(), groups, k * n / (F * F * groups), groups, !transposed);
    }

    // The first fractal row of [K; Q] already holds K in both half planes.
    __aicore__ inline void keys(bool transpose) {
        load(b2.Get<half>(), kq1.Get<half>(), 1, D / F, R / F, transpose);
    }

    __aicore__ inline void queries_and_keys(LocalTensor<float> x) {
        stage(x, kq1.Get<half>(), R, D);
        load(a2.Get<half>(), kq1.Get<half>(), R / F, D / F, R / F, false);
    }

    __aicore__ inline void multiply(uint16_t m, uint16_t n, uint16_t k, uint32_t first_row = 0) {
        const uint32_t aoff = first_row * k;
        auto a = a2.Get<half>();
        auto b = b2.Get<half>();
        auto c = c1.Get<float>();
        // Split each operand into two half planes. Keep the leading product and both cross terms in FP32.
        MmadParams start(m, n, k, 0, false, true);
        MmadParams accum(m, n, k, 0, false, false);
        Mmad(c, a[aoff + plane], b, start);
        PipeBarrier<PIPE_M>();
        Mmad(c, a[aoff], b[plane], accum);
        PipeBarrier<PIPE_M>();
        Mmad(c, a[aoff], b, accum);
    }

    template <bool accumulate = false>
    __aicore__ inline void store(LocalTensor<float> dst, uint16_t m, uint16_t n, uint32_t stride) {
        auto nz = work.Get<float>();
        read_nz(nz, m, n);
        for (uint32_t j = 0; j < n / F; ++j) {
            const uint8_t step = static_cast<uint8_t>(stride / 8);
            auto out = dst[j * F];
            auto src = nz[j * m * F];
            if constexpr (accumulate) {
                Add(out, out, src, static_cast<uint64_t>(F), static_cast<uint8_t>(m), {1, 1, 1, step, step, 2});
            } else {
                Muls(out, src, 1.0f, static_cast<uint64_t>(F), static_cast<uint8_t>(m), {1, 1, step, 2});
            }
        }
        PipeBarrier<PIPE_V>();
    }
};

template <uint32_t D>
class KernelGdnChunk {
    static_assert(D % R == 0 && 2 * C == R, "incomplete state or projection tile");
    static constexpr uint32_t CD = C * D;
    static constexpr uint32_t lanes = D % 64 == 0 ? 64 : 32;
    static constexpr uint8_t step = lanes / 8;
    GdnCube<D> cube;
    TBuf<TPosition::VECCALC> state, y, project, gram, values, coeff;
    GlobalTensor<float> q, k, v_in, gate, beta, output;
    gdn_chunk_params p;
    bool recurrent = false;

    // Reuse the projection and Gram buffers for FP32 recurrence when the state can grow across tiles.
    __aicore__ inline void recur(uint64_t base, uint32_t valid) {
        auto sums = gram.Get<float>();
        auto delta = coeff.Get<float>();
        auto v = values.Get<float>();
        for (uint32_t t = 0; t < valid; ++t) {
            auto kt = y.Get<float>()[t * D];
            auto qt = y.Get<float>()[CD + t * D];
            Duplicate(sums, gate.GetValue((base + t) * p.g_s2), 8);
            Exp(sums, sums, 8);
            fence<HardEvent::V_S>();
            const float decay = sums.GetValue(0);
            const float b = beta.GetValue((base + t) * p.b_s2);
            gdn_step(state.Get<float>(), kt, qt, v[t * D], sums, delta, project.Get<float>(), D, D, decay, b, p.scale);
        }
    }

    // For d_i = exp(sum_{t<=i} g_t), solve
    // z_i = beta_i * (v_i - d_i S_in k_i - sum_{j<i} exp(log d_i - log d_j) (k_i . k_j) z_j).
    // The gate differences are evaluated directly in log space, avoiding division by small d_j.
    __aicore__ inline bool solve(uint64_t base, uint32_t valid) {
        auto decay = coeff.Get<float>();
        auto weights = decay[C];
        auto rates = decay[C + CC];
        auto anchors = gram.Get<float>();
        auto attention = anchors[CC];
        auto z = project.Get<float>();
        auto v = values.Get<float>();

        // Broadcast each prefix over its causal row. Exp maps the other entries to zero.
        Duplicate(weights, -1.0e30f, CC);
        fence<HardEvent::V_S>();
        float sum = 0.0f;
        bool growing = false;
#pragma unroll 4
        for (uint32_t i = 0; i < C; ++i) {
            if (i < valid) {
                const float g = gate.GetValue((base + i) * p.g_s2);
                const float b = beta.GetValue((base + i) * p.b_s2);
                // The key direction has gain exp(g) * (1 - beta * dot(k, k)).
                const float gain = b * anchors.GetValue(i * (C + 1));
                growing |= !((g <= 0.0f) & (gain >= 0.0f) & (gain <= 2.0f));
                rates.SetValue(i, b);
                sum += g;
                Duplicate(weights[i * C], sum, i + 1);
            }
            decay.SetValue(i, sum);
        }
        if (growing) {
            // The input values and FP32 state are still intact.
            PipeBarrier<PIPE_ALL>();
            return false;
        }
        fence<HardEvent::S_V>();
        PipeBarrier<PIPE_V>();
        Sub(weights, weights, decay, (uint64_t) C, (uint8_t) C, {1, 1, 1, C / 8, C / 8, 0});
        PipeBarrier<PIPE_V>();
        Exp(decay, decay, C + CC);
        PipeBarrier<PIPE_V>();
        Mul(anchors, anchors, weights, CC);
        Mul(attention, attention, weights, CC);
        PipeBarrier<PIPE_V>();
        fence<HardEvent::V_S>();

        // Keep a single mask across the solve, including three 32-lane repeats for width 96.
        SetMaskNorm();
        SetVectorMask<float>(lanes);
        const UnaryRepeatParams rp(1, 1, step, step);
        for (uint32_t i = 0; i < valid; ++i) {
            const uint32_t row = i * D;
            const float d = decay.GetValue(i);
            const float b = rates.GetValue(i);
            Muls<float, false>(z[row + CD], z[row + CD], d, (uint64_t) 0, D / lanes, rp);
            Axpy<float, float, false>(v[row], z[row], -d, (uint64_t) 0, D / lanes, rp);
            PipeBarrier<PIPE_V>();
            Muls<float, false>(z[row], v[row], b, (uint64_t) 0, D / lanes, rp);
            PipeBarrier<PIPE_V>();
#pragma unroll 4
            for (uint32_t j = 0; j < i; ++j) {
                const float a = anchors.GetValue(i * C + j);
                Axpy<float, float, false>(z[row], z[j * D], -b * a, (uint64_t) 0, D / lanes, rp);
            }
            PipeBarrier<PIPE_V>();
        }
        ResetMask();
        if (valid < C) {
            Duplicate(z[valid * D], 0.0f, (C - valid) * D);
        }
        PipeBarrier<PIPE_V>();
        return true;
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

        gather(kq, k, base, p.k_s2, valid);
        gather(kq[CD], q, base, p.q_s2, valid);
        gather(v, v_in, base, p.v_s2, valid);
        fence<HardEvent::MTE2_V>();
        if (valid < C) {
            Duplicate(kq[valid * D], 0.0f, (C - valid) * D);
            Duplicate(kq[CD + valid * D], 0.0f, (C - valid) * D);
            PipeBarrier<PIPE_V>();
        }

        if (!recurrent) {
            recurrent = !cube.template fits_half<D * D, 2 * CD>(m, kq, pr);
        }
        // Project [K; Q] onto the block keys and the incoming state, laid out as [value, key].
        if (!recurrent) {
            cube.queries_and_keys(kq);
            cube.keys(false);
            cube.multiply(R, C, D);
            // Stage the next state rows while the Cube computes the current projection.
            cube.right(m, D, R, true);
            cube.store(dots, R, C, C);
            for (uint32_t row = 0; row < D; row += R) {
                cube.multiply(R, R, D);
                if (row + R < D) {
                    cube.right(m[(row + R) * D], D, R, true);
                }
                cube.store(pr[row], R, R, D);
            }
            recurrent = !solve(base, valid);
            if (!recurrent && !cube.template fits_half<CD, CC>(pr, dots[CC], v)) {
                // The solve reused V. Restore it before replaying the tile.
                fence<HardEvent::V_MTE2>();
                gather(v, v_in, base, p.v_s2, valid);
                fence<HardEvent::MTE2_V>();
                recurrent = true;
            }
        }
        if (recurrent) {
            recur(base, valid);
        } else {
            // y_i = scale * (d_i S_in q_i + sum_{j<=i} exp(log d_i - log d_j) (q_i . k_j) z_j).
            cube.left(dots[CC], C, C, false);
            cube.right(pr, C, D, false);
            cube.multiply(C, D, C);

            // Prepare the state update while the Cube computes the attention output.
            auto w = c[C + (valid - 1) * C];
            const float end_decay = c.GetValue(valid - 1);
            SetMaskNorm();
            SetVectorMask<float>(lanes);
#pragma unroll 4
            for (uint32_t i = 0; i < valid; ++i) {
                Muls<float, false>(pr[i * D], pr[i * D], w.GetValue(i), (uint64_t) 0, D / lanes, {1, 1, step, step});
            }
            ResetMask();
            PipeBarrier<PIPE_V>();
            cube.left(pr, D, C, true);
            cube.keys(true);
            cube.template store<true>(pr[CD], C, D, D);
            for (uint32_t row = 0; row < D; row += R) {
                cube.multiply(R, D, C, row);
                Muls(m[row * D], m[row * D], end_decay, R * D);
                cube.template store<true>(m[row * D], R, D, D);
            }
            Muls(v, pr[CD], p.scale, valid * D);
        }
        fence<HardEvent::V_MTE3>();
        DataCopy(output[base * p.h * D], v, {valid, D / 8, 0, static_cast<uint16_t>((p.h - 1) * (D / 8))});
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
        pipe.InitBuffer(coeff, (2 * C + CC) * sizeof(float));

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
        GM_ADDR dst, gdn_args<gdn_chunk_params> args) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AICORE);
    const auto params = gdn_unpack(args);
    TPipe pipe;
    if (params.s == GDN_CHUNK_D_LARGE) {
        KernelGdnChunk<GDN_CHUNK_D_LARGE> op;
        op.run(pipe, q, k, v, g, beta, state, dst, params);
    } else if (params.s == GDN_CHUNK_D_MEDIUM) {
        KernelGdnChunk<GDN_CHUNK_D_MEDIUM> op;
        op.run(pipe, q, k, v, g, beta, state, dst, params);
    } else {
        KernelGdnChunk<GDN_CHUNK_D_SMALL> op;
        op.run(pipe, q, k, v, g, beta, state, dst, params);
    }
}

extern "C" void gdn_chunk_launch_kernel(uint32_t blocks, void * stream,
        GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR state, GM_ADDR dst,
        const gdn_chunk_params * params) {
    gdn_chunk_kernel<<<blocks, nullptr, stream>>>(q, k, v, g, beta, state, dst, gdn_pack(*params));
}
#endif
