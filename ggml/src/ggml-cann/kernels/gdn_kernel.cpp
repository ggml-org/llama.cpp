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

// Gated delta net kernel: the recurrence is independent per state row, so a (head, sequence) pair is split over row_split blocks and each block keeps its rows in the UB for the whole sequence.

#include "kernel_operator.h"
#include "pad/broadcast.h"

// The high level row reduction has no implementation for dav-m200 (310P).
#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ != 2002)
#include "reduce/reduce.h"
#endif

#include "gdn_kernel.h"

using namespace AscendC;

namespace {

// Tile rows per vector pass. 128 rows halve the instruction count on 910B; dav-m200 keeps 64 and drops to 32 for wide rows.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2002)
constexpr uint32_t MAX_CHUNK_ROWS = 64;
#else
constexpr uint32_t MAX_CHUNK_ROWS = 128;
#endif

constexpr uint32_t BCAST_TMP_BYTES = 4096;
constexpr uint32_t QUEUE_DEPTH     = 2;

} // namespace

class KernelGdn {
public:
    __aicore__ inline KernelGdn() = default;

    __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR state,
            GM_ADDR pend_k, GM_ADDR pend_v, GM_ADDR pend_gb, GM_ADDR n_rep, GM_ADDR dst, GM_ADDR state_out,
            const gdn_kernel_params & p) {
        params = p;

        q_gm.SetGlobalBuffer((__gm__ float *) q);
        k_gm.SetGlobalBuffer((__gm__ float *) k);
        v_gm.SetGlobalBuffer((__gm__ float *) v);
        g_gm.SetGlobalBuffer((__gm__ float *) g);
        beta_gm.SetGlobalBuffer((__gm__ float *) beta);
        state_gm.SetGlobalBuffer((__gm__ float *) state);
        pk_gm.SetGlobalBuffer((__gm__ float *) pend_k);
        pv_gm.SetGlobalBuffer((__gm__ float *) pend_v);
        gb_gm.SetGlobalBuffer((__gm__ float *) pend_gb);
        n_rep_gm.SetGlobalBuffer((__gm__ int32_t *) n_rep);
        dst_gm.SetGlobalBuffer((__gm__ float *) dst);
        // a non-null state cache makes the kernel write the recurrent state there instead of the gdn output snapshot tail
        fused_state = state_out != nullptr;
        if (fused_state) {
            state_out_gm.SetGlobalBuffer((__gm__ float *) state_out);
        }

        const uint32_t s = params.s;
        row_split   = params.row_split > 0 ? params.row_split : 1;
        rows_per    = s / row_split;
        chunk_rows  = rows_per < MAX_CHUNK_ROWS ? rows_per : MAX_CHUNK_ROWS;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2002)
        // The v200 repeat-mul address arithmetic wraps once repeat times repeat stride reaches 1024 blocks, so wide rows use smaller chunks.
        if (s > 64) {
            chunk_rows = rows_per < 32 ? rows_per : 32;
        }
#endif
        n_pairs     = params.h * params.n_seqs;
        n_blocks    = n_pairs * row_split;

        pipe.InitBuffer(state_buf, rows_per * s * sizeof(float));
        pipe.InitBuffer(prod_buf, chunk_rows * s * sizeof(float));
        pipe.InitBuffer(expg_buf, s * sizeof(float));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2002)
        pipe.InitBuffer(g8_buf, 8 * sizeof(float));
        pipe.InitBuffer(expg8_buf, 8 * sizeof(float));
#endif
        pipe.InitBuffer(sums_buf, chunk_rows * sizeof(float));
        pipe.InitBuffer(part_buf, chunk_rows * sizeof(float));
        // one 32B block per delta value for the strided outer product below
        pipe.InitBuffer(delta8_buf, chunk_rows * 8 * sizeof(float));
#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ != 2002)
        pipe.InitBuffer(bcast_tmp_buf, BCAST_TMP_BYTES);
#endif
#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ != 2002)
        pipe.InitBuffer(reduce_tmp_buf, chunk_rows * (s < 64 ? s : 64) * sizeof(float));
#endif

        pipe.InitBuffer(que_k, QUEUE_DEPTH, s * sizeof(float));
        pipe.InitBuffer(que_v, QUEUE_DEPTH, rows_per * sizeof(float));
        pipe.InitBuffer(que_g, QUEUE_DEPTH, s * sizeof(float));
        pipe.InitBuffer(que_q, QUEUE_DEPTH, s * sizeof(float));
        pipe.InitBuffer(que_out, QUEUE_DEPTH, chunk_rows * sizeof(float));
    }

    __aicore__ inline void Process() {
        if (n_blocks == 0) {
            return;
        }
        for (uint32_t blk = (uint32_t) GetBlockIdx(); blk < n_blocks; blk += (uint32_t) GetBlockNum()) {
            const uint32_t pair  = blk % n_pairs;
            const uint32_t split = blk / n_pairs;
            ProcessPair(pair, split * rows_per);
        }
    }

private:
    __aicore__ inline void CopyInto(const LocalTensor<float> & dst, const GlobalTensor<float> & src,
            uint32_t offset, uint32_t count) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2002)
        // DataCopyPad returns garbage for fp32 on dav-m200, but the plain copy accepts unaligned global offsets there.
        DataCopy(dst, src[offset], count);
#else
        const uintptr_t gm = (uintptr_t) src.GetPhyAddr() + (uintptr_t) offset * sizeof(float);
        if ((gm & 31) == 0) {
            DataCopy(dst, src[offset], count);
        } else {
            DataCopyExtParams copy_params(1, count * (uint32_t) sizeof(float), 0, 0, 0);
            DataCopyPadExtParams<float> pad_params(false, 0, 0, 0.0f);
            DataCopyPad(dst, src[offset], copy_params, pad_params);
        }
#endif
    }

    __aicore__ inline LocalTensor<float> LoadRow(TQue<TPosition::VECIN, QUEUE_DEPTH> & que,
            const GlobalTensor<float> & src, uint32_t offset, uint32_t count) {
        LocalTensor<float> dst = que.AllocTensor<float>();
        CopyInto(dst, src, offset, count);
        que.EnQue(dst);
        return dst;
    }

    // Sums the rows of a [rows, cols] tile; a vector repeat reduces at most 64 fp32 values, so wider rows are reduced in slices and accumulated.
    __aicore__ inline void RowSum(const LocalTensor<float> & dst, const LocalTensor<float> & src,
            const LocalTensor<float> & part, uint32_t rows, uint32_t cols) {
        const int32_t row_stride_blocks = (int32_t) (cols / 8);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2002)
        // The dav-m200 repeat-reduce costs about seven cycles per repeat regardless of the mask width, while an add costs one, so fold the upper half of each wide row onto the lower half first (in place: both callers pass the throwaway product tile).
        uint32_t reduce_cols = cols;
        if (cols == 128) {
            LocalTensor<float> work = src;
            BinaryRepeatParams fold_rp(1, 1, 1, row_stride_blocks, row_stride_blocks, row_stride_blocks);
            Add(work, work, work[64], 64, rows, fold_rp);
            reduce_cols = 64;
        }
        const uint32_t first = reduce_cols < 64 ? reduce_cols : 64;
#else
        const uint32_t reduce_cols = cols;
        const uint32_t first = cols < 64 ? cols : 64;
#endif

        ReduceRepeat<ReduceType::SUM>(dst, src, (int32_t) first, (int32_t) rows, 1, 1, row_stride_blocks);

        uint32_t off = first;
        while (off < reduce_cols) {
            const uint32_t mask = (reduce_cols - off) < 64 ? (reduce_cols - off) : 64;
            ReduceRepeat<ReduceType::SUM>(part, src[off], (int32_t) mask, (int32_t) rows, 1, 1,
                    row_stride_blocks);
            Add(dst, dst, part, rows);
            off += mask;
        }
    }

    // Multiplies a [rows, cols] tile by a [cols] row with one repeat instruction: the row operand keeps rep stride 0, so every repeat reads the same row. Replaces a Broadcast followed by a Mul and needs no scratch tile.
    __aicore__ inline void RowMul(const LocalTensor<float> & dst, const LocalTensor<float> & src0,
            const LocalTensor<float> & row, uint32_t rows, uint32_t cols) {
        if (cols <= 64) {
            BinaryRepeatParams rp(1, 1, 1, cols / 8, cols / 8, 0);
            Mul(dst, src0, row, cols, rows, rp);
        } else {
            // a repeat covers at most one row, so wide rows take two half-width instructions
            BinaryRepeatParams rp(1, 1, 1, cols / 8, cols / 8, 0);
            Mul(dst, src0, row, 64, rows, rp);
            Mul(dst[64], src0[64], row[64], cols - 64, rows, rp);
        }
    }

    __aicore__ inline void WriteState(uint32_t offset) {
        PipeBarrier<PIPE_ALL>();
        if (fused_state) {
            DataCopy(state_out_gm[offset], state_buf.Get<float>(), rows_per * params.s);
        } else {
            DataCopy(dst_gm[offset], state_buf.Get<float>(), rows_per * params.s);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ProcessPair(uint32_t pair, uint32_t row0) {
        const uint32_t s    = params.s;
        const uint32_t head = pair % params.h;
        const uint32_t seq  = pair / params.h;
        const uint32_t hk   = head % params.hk;

        const uint32_t state_in_off = seq * params.s_s3 + head * s * s + row0 * s;
        DataCopy(state_buf.Get<float>(), state_gm[state_in_off], rows_per * s);
        PipeBarrier<PIPE_ALL>();

        // fused: the state goes to the recurrent-state cache, so the gdn output snapshot tail is not written
        const uint32_t attn_elems   = s * params.h * params.n_tokens * params.n_seqs;
        const uint32_t slot_stride  = fused_state ? params.dst_slot_stride : s * s * params.h * params.n_seqs;
        const uint32_t state_out    = (fused_state ? 0u : attn_elems) + (seq * params.h + head) * s * s + row0 * s;

        bool state_written = false;
        if (params.n_pend > 0) {
            // The host only promises n_pend pending tokens; a negative int32 would wrap to a huge uint32 and read past the pending tensors.
            uint32_t n_r = (uint32_t) n_rep_gm.GetValue(seq);
            if (n_r > params.n_pend) {
                n_r = params.n_pend;
            }
            for (uint32_t t = 0; t < n_r; ++t) {
                const uint32_t pk_off = seq * params.pk_s3 + t * params.pk_s2 + hk * params.pk_s1;
                const uint32_t pv_off = seq * params.pv_s3 + t * params.pv_s2 + head * params.pv_s1;
                const uint32_t pg_off = seq * params.gb_s3 + t * params.gb_s2 + head * params.gb_s1;
                const uint32_t pb_off = seq * params.gb_s3 + (params.n_pend + t) * params.gb_s2 +
                    head * params.gb_s1;
                ProcessToken(pk_off, pv_off, pg_off, pb_off, 0, false, 0, state_out, slot_stride, -1,
                        row0, true);
            }
        }
        // With keep the caller wants the state after the replay, which holds even when nothing was replayed (n_pend == 0).
        if (params.keep != 0 && !state_written) {
            WriteState(state_out);
            state_written = true;
        }

        for (uint32_t t = 0; t < params.n_tokens; ++t) {
            const uint32_t q_off = seq * params.q_s3 + t * params.q_s2 + hk * params.q_s1;
            const uint32_t k_off = seq * params.k_s3 + t * params.k_s2 + hk * params.k_s1;
            const uint32_t v_off = seq * params.v_s3 + t * params.v_s2 + head * params.v_s1;
            const uint32_t g_off = seq * params.g_s3 + t * params.g_s2 + head * params.g_s1;
            const uint32_t b_off = seq * params.b_s3 + t * params.b_s2 + head * params.b_s1;
            const uint32_t out_off = (seq * params.n_tokens + t) * params.h * s + head * s;

            int32_t slot = -1;
            if (params.k_snap > 1) {
                const int64_t target = (int64_t) params.n_tokens - 1 - t;
                if (target >= 0 && target < (int64_t) params.k_snap) {
                    slot = (int32_t) target;
                }
            }
            ProcessToken(k_off, v_off, g_off, b_off, q_off, true, out_off, state_out, slot_stride, slot,
                    row0, false);
        }

        if (!state_written && params.k_snap == 1) {
            WriteState(state_out);
        }
    }

    __aicore__ inline void ProcessToken(uint32_t k_off, uint32_t v_off, uint32_t g_off, uint32_t b_off,
            uint32_t q_off, bool write_out, uint32_t out_off, uint32_t state_out_off, uint32_t slot_stride,
            int32_t slot, uint32_t row0, bool pend) {
        const uint32_t s     = params.s;
        const uint32_t kda   = params.g0 > 1;
        const bool     has_q = write_out;

        const GlobalTensor<float> & k_src    = pend ? pk_gm : k_gm;
        const GlobalTensor<float> & v_src    = pend ? pv_gm : v_gm;
        const GlobalTensor<float> & gate_src = pend ? gb_gm : g_gm;
        const GlobalTensor<float> & beta_src = pend ? gb_gm : beta_gm;

        // issue every load before waiting, so the copies overlap
        LocalTensor<float> k_loc = LoadRow(que_k, k_src, k_off, s);
        LocalTensor<float> v_loc = LoadRow(que_v, v_src, v_off + row0, rows_per);

        LocalTensor<float> g_loc;
        if (kda) {
            g_loc = LoadRow(que_g, gate_src, g_off, s);
        }
        LocalTensor<float> q_loc;
        if (has_q) {
            q_loc = LoadRow(que_q, q_gm, q_off, s);
        }

        const float beta_val = beta_src.GetValue(b_off);

        // Both gate forms materialize exp(g) as an s-wide row on the vector unit and use it as a broadcast operand. 310P measures faster with the original 8-lane exp and scalar Muls.
        LocalTensor<float> expg = expg_buf.Get<float>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2002)
        float g_scale = 0.0f;
#endif
        if (kda) {
            g_loc = que_g.DeQue<float>();
            Exp(expg, g_loc, s);
            que_g.FreeTensor(g_loc);
        } else {
            const float g_val = gate_src.GetValue(g_off);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2002)
            LocalTensor<float> g8 = g8_buf.Get<float>();
            LocalTensor<float> e8 = expg8_buf.Get<float>();
            Duplicate(g8, g_val, 8);
            Exp(e8, g8, 8);
            event_t evt = (event_t) GetTPipePtr()->FetchEventID(HardEvent::V_S);
            SetFlag<HardEvent::V_S>(evt);
            WaitFlag<HardEvent::V_S>(evt);
            g_scale = e8.GetValue(0);
#else
            Duplicate(expg, g_val, s);
            Exp(expg, expg, s);
#endif
        }

        k_loc = que_k.DeQue<float>();
        v_loc = que_v.DeQue<float>();
        if (has_q) {
            q_loc = que_q.DeQue<float>();
        }

        LocalTensor<float> prod  = prod_buf.Get<float>();
        LocalTensor<float> sums  = sums_buf.Get<float>();
        LocalTensor<float> part  = part_buf.Get<float>();
        LocalTensor<float> delta8 = delta8_buf.Get<float>();
#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ != 2002)
        LocalTensor<uint8_t> reduce_tmp = reduce_tmp_buf.Get<uint8_t>();
#endif

        for (uint32_t jl = 0; jl < rows_per; jl += chunk_rows) {
            const uint32_t cr = (rows_per - jl) < chunk_rows ? (rows_per - jl) : chunk_rows;
            uint32_t dst_shape[2] = { cr, s };
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2002)
            (void) dst_shape;
#endif

            LocalTensor<float> m = state_buf.Get<float>()[jl * s];

            // state decay
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2002)
            if (kda) {
                RowMul(m, m, expg, cr, s);
            } else {
                Muls(m, m, g_scale, cr * s);
            }
#else
            RowMul(m, m, expg, cr, s);
#endif

            // delta = (v - M k) * beta
            RowMul(prod, m, k_loc, cr, s);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2002)
            RowSum(sums, prod, part, cr, s);
#else
            if (pend) {
                // Pending-token replay has no q/output pass to overlap the in-place reduction and measures faster with the temporary copy. New tokens use the source-reusing reduction.
                ReduceSum<float, Pattern::Reduce::AR>(sums, prod, reduce_tmp, dst_shape, false);
            } else {
                ReduceSum<float, Pattern::Reduce::AR, true>(sums, prod, reduce_tmp, dst_shape, false);
            }
#endif
            Sub(sums, v_loc[jl], sums, cr);
            Muls(sums, sums, beta_val, cr);

            // M += delta k^T
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2002)
            // The dav-m200 Brcb is software (a transpose per 8 values) but still several times cheaper than materializing the column broadcast, and it needs no scalar read per row.
            Brcb(delta8, sums, (uint8_t) (cr / 8), BrcbRepeatParams(1, 8));
            const BinaryRepeatParams mla_rp(1, 1, 0, s / 8, 0, 1);
            if (s <= 64) {
                MulAddDst(m, k_loc, delta8, (uint64_t) s, cr, mla_rp);
            } else {
                MulAddDst(m, k_loc, delta8, (uint64_t) 64, cr, mla_rp);
                MulAddDst(m[64], k_loc[64], delta8, (uint64_t) (s - 64), cr, mla_rp);
            }
#else
            // One 32B block per delta; a strided vmla accumulates the outer product into M.
            Brcb(delta8, sums, (uint8_t) (cr / 8), BrcbRepeatParams(1, 8));
            const BinaryRepeatParams rp(1, 1, 0, s / 8, 0, 1);
            if (s <= 64) {
                MulAddDst(m, k_loc, delta8, (uint64_t) s, cr, rp);
            } else {
                MulAddDst(m, k_loc, delta8, (uint64_t) 64, cr, rp);
                MulAddDst(m[64], k_loc[64], delta8, (uint64_t) (s - 64), cr, rp);
            }
#endif

            if (write_out) {
                RowMul(prod, m, q_loc, cr, s);
                LocalTensor<float> out = que_out.AllocTensor<float>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2002)
                RowSum(out, prod, part, cr, s);
#else
                ReduceSum<float, Pattern::Reduce::AR, true>(out, prod, reduce_tmp, dst_shape, false);
#endif
                Muls(out, out, params.scale, cr);
                que_out.EnQue(out);
                out = que_out.DeQue<float>();
                DataCopy(dst_gm[out_off + row0 + jl], out, cr);
                que_out.FreeTensor(out);
            }
        }

        if (has_q) {
            que_q.FreeTensor(q_loc);
        }
        que_k.FreeTensor(k_loc);
        que_v.FreeTensor(v_loc);

        if (slot >= 0) {
            WriteState(state_out_off + (uint32_t) slot * slot_stride);
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> state_buf;
    TBuf<TPosition::VECCALC> prod_buf;
    TBuf<TPosition::VECCALC> expg_buf;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2002)
    TBuf<TPosition::VECCALC> g8_buf;
    TBuf<TPosition::VECCALC> expg8_buf;
#endif
    TBuf<TPosition::VECCALC> sums_buf;
    TBuf<TPosition::VECCALC> part_buf;
    TBuf<TPosition::VECCALC> delta8_buf;
    TBuf<TPosition::VECCALC> bcast_tmp_buf;
    TBuf<TPosition::VECCALC> reduce_tmp_buf;

    TQue<TPosition::VECIN, QUEUE_DEPTH> que_k;
    TQue<TPosition::VECIN, QUEUE_DEPTH> que_v;
    TQue<TPosition::VECIN, QUEUE_DEPTH> que_g;
    TQue<TPosition::VECIN, QUEUE_DEPTH> que_q;
    TQue<TPosition::VECOUT, QUEUE_DEPTH> que_out;

    GlobalTensor<float> q_gm;
    GlobalTensor<float> k_gm;
    GlobalTensor<float> v_gm;
    GlobalTensor<float> g_gm;
    GlobalTensor<float> beta_gm;
    GlobalTensor<float> state_gm;
    GlobalTensor<float> pk_gm;
    GlobalTensor<float> pv_gm;
    GlobalTensor<float> gb_gm;
    GlobalTensor<int32_t> n_rep_gm;
    GlobalTensor<float> dst_gm;
    GlobalTensor<float> state_out_gm;

    gdn_kernel_params params;
    bool fused_state = false;

    uint32_t row_split  = 1;
    uint32_t rows_per   = 0;
    uint32_t chunk_rows = 0;
    uint32_t n_pairs    = 0;
    uint32_t n_blocks   = 0;
};

extern "C" __global__ __aicore__ void gdn_kernel(
        GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR state,
        GM_ADDR pend_k, GM_ADDR pend_v, GM_ADDR pend_gb, GM_ADDR n_rep, GM_ADDR dst, GM_ADDR state_out,
        uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3, uint64_t p4, uint64_t p5,
        uint64_t p6, uint64_t p7, uint64_t p8, uint64_t p9, uint64_t p10, uint64_t p11,
        uint64_t p12, uint64_t p13, uint64_t p14, uint64_t p15, uint64_t p16, uint64_t p17,
        uint64_t p18) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2002)
    // 310P only accepts the combined AI Core task type
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AICORE);
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#endif

    const uint64_t words[GDN_KERNEL_PARAM_WORDS] = {
        p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15, p16, p17, p18
    };
    gdn_kernel_params params;
    __builtin_memcpy(&params, words, sizeof(params));

    KernelGdn op;
    op.Init(q, k, v, g, beta, state, pend_k, pend_v, pend_gb, n_rep, dst, state_out, params);
    op.Process();
}
