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

// Gated delta net kernel. The recurrence is independent per state row, so a (head, sequence) pair is
// split over row_split blocks and each block keeps its rows in the UB for the whole sequence. The
// op has one implementation per SOC (see CANN_ARCH_* in cann_arch.h); only one of the branches below
// is compiled.

#include "../../cann_arch.h"

#if CANN_ARCH_910B
// Gated delta net kernel: the recurrence is independent per state row, so a (head, sequence) pair is split over row_split blocks and each block keeps its rows in the UB for the whole sequence.

#include "kernel_operator.h"
#include "pad/broadcast.h"

#include "../../cann_arch.h"

// The high level row reduction has no implementation for dav-m200 (310P).
#include "reduce/reduce.h"

#include "gdn_kernel.h"

using namespace AscendC;

namespace {

// Template bound of the load queues; the host passes the depth that fits into the UB (1 or 2).
constexpr uint32_t QUEUE_DEPTH = 2;

// A repeat stride is eight bits of 32B blocks, so a row stride above 2040 floats cannot be encoded and the rows
// of such a tile have to be issued one repeat at a time.
constexpr uint32_t ROW_STRIDE_MAX = 255 * 8;

} // namespace

class KernelGdn {
public:
    __aicore__ inline KernelGdn() = default;

    __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR state,
            GM_ADDR pend_k, GM_ADDR pend_v, GM_ADDR pend_gb, GM_ADDR n_rep, GM_ADDR dst,
            GM_ADDR state_out, GM_ADDR fused_in, const gdn_kernel_params & p) {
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
        fused_state = state_out != nullptr;
        if (fused_state) {
            state_out_gm.SetGlobalBuffer((__gm__ float *) state_out);
        }
        fused_stores = fused_in != nullptr;
        if (fused_stores) {
            GlobalTensor<uint64_t> src;
            src.SetGlobalBuffer((__gm__ uint64_t *) fused_in, GDN_FUSED_IN_WORDS);
            for (uint32_t i = 0; i < 4; ++i) {
                in_dst[i] = reinterpret_cast<__gm__ float *>(src.GetValue(i));
                const uint64_t st = src.GetValue(4 + i);
                in_nb2[i] = (uint32_t) st;
                in_nb3[i] = (uint32_t) (st >> 32);
            }
        }

        const uint32_t s = params.s;
        // every split, tile size and buffer byte count arrives from the host, which fits them into the UB
        sp          = params.s_pad > 0 ? params.s_pad : s;
        row_split   = params.row_split > 0 ? params.row_split : 1;
        rows_per    = params.rows_per > 0 ? params.rows_per : s;
        chunk_rows  = params.chunk_rows > 0 ? params.chunk_rows : rows_per;
        if (chunk_rows > rows_per) {
            chunk_rows = rows_per;
        }
        queue_depth = params.queue_depth == 1 ? 1 : QUEUE_DEPTH;
        n_pairs     = params.h * params.n_seqs;
        n_blocks    = n_pairs * row_split;

        pipe.InitBuffer(state_buf, params.ub_state);
        pipe.InitBuffer(prod_buf, params.ub_prod);
        pipe.InitBuffer(expg_buf, params.ub_expg);
        pipe.InitBuffer(sums_buf, params.ub_sums);
        pipe.InitBuffer(part_buf, params.ub_part);
        // one 32B block per delta value for the strided outer product below
        pipe.InitBuffer(delta8_buf, params.ub_delta8);
        pipe.InitBuffer(val_buf, 32);
        pipe.InitBuffer(reduce_tmp_buf, params.ub_reduce);

        pipe.InitBuffer(que_k, (uint8_t) queue_depth, params.ub_qk);
        pipe.InitBuffer(que_v, (uint8_t) queue_depth, params.ub_qv);
        pipe.InitBuffer(que_g, (uint8_t) queue_depth, params.ub_qg);
        pipe.InitBuffer(que_q, (uint8_t) queue_depth, params.ub_qq);
        pipe.InitBuffer(que_out, (uint8_t) queue_depth, params.ub_qout);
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
    __aicore__ inline uintptr_t GmAddr(const GlobalTensor<float> & t, uint64_t offset) const {
        return (uintptr_t) t.GetPhyAddr() + (uintptr_t) offset * sizeof(float);
    }

    // One row of s floats into an sp wide UB row; the lanes past s are zero, so the padding travels through the
    // recurrence without disturbing it and the row stride of every repeat instruction stays sp.
    __aicore__ inline void CopyInRow(const LocalTensor<float> & dst, const GlobalTensor<float> & src,
            uint64_t offset) {
        const uint32_t s = params.s;
        if (sp == s && (GmAddr(src, offset) & 31) == 0) {
            DataCopy(dst, src[offset], s);
        } else {
            DataCopyExtParams copy_params(1, s * (uint32_t) sizeof(float), 0, 0, 0);
            DataCopyPadExtParams<float> pad_params(true, 0, (uint8_t) (sp - s), 0.0f);
            DataCopyPad(dst, src[offset], copy_params, pad_params);
        }
    }

    // count contiguous floats (a value slice of the state rows, no padding) into one queue buffer
    __aicore__ inline void CopyContiguous(const LocalTensor<float> & dst, const GlobalTensor<float> & src,
            uint64_t offset, uint32_t count) {
        if ((GmAddr(src, offset) & 31) == 0 && (count & 7) == 0) {
            DataCopy(dst, src[offset], count);
        } else {
            DataCopyExtParams copy_params(1, count * (uint32_t) sizeof(float), 0, 0, 0);
            DataCopyPadExtParams<float> pad_params(false, 0, 0, 0.0f);
            DataCopyPad(dst, src[offset], copy_params, pad_params);
        }
    }

    __aicore__ inline LocalTensor<float> LoadRow(TQue<TPosition::VECIN, QUEUE_DEPTH> & que,
            const GlobalTensor<float> & src, uint64_t offset) {
        LocalTensor<float> dst = que.AllocTensor<float>();
        CopyInRow(dst, src, offset);
        que.EnQue(dst);
        return dst;
    }

    __aicore__ inline LocalTensor<float> LoadRows(TQue<TPosition::VECIN, QUEUE_DEPTH> & que,
            const GlobalTensor<float> & src, uint64_t offset, uint32_t count) {
        LocalTensor<float> dst = que.AllocTensor<float>();
        CopyContiguous(dst, src, offset, count);
        que.EnQue(dst);
        return dst;
    }

    __aicore__ inline void CopyOut(const GlobalTensor<float> & dst, uint64_t offset,
            const LocalTensor<float> & src, uint32_t count) {
        if ((GmAddr(dst, offset) & 31) == 0 && (count & 7) == 0) {
            DataCopy(dst[offset], src, count);
        } else {
            DataCopyExtParams copy_params(1, count * (uint32_t) sizeof(float), 0, 0, 0);
            DataCopyPad(dst[offset], src, copy_params);
        }
    }

    // fused replay stores: the graph copies the k, v, g and beta inputs of the new tokens into the pending rows; the kernel does it here instead
    __aicore__ inline void StoreInputs(uint32_t t, uint32_t seq, uint32_t hk, uint32_t h,
            const LocalTensor<float> & k_loc, const LocalTensor<float> & v_loc,
            float g_val, float beta_val, uint32_t row0) {
        const uint32_t s = params.s;
        if (row0 == 0) {
            GlobalTensor<float> kd, gd, bd;
            kd.SetGlobalBuffer(in_dst[0]);
            CopyOut(kd, (uint64_t) seq * in_nb3[0] + (uint64_t) t * in_nb2[0] + (uint64_t) hk * s,
                    k_loc, s);
            // one scalar per (token, head): a scalar GM store is not coherent across blocks, so stage the value in UB and copy it out
            LocalTensor<float> vb = val_buf.Get<float>();
            event_t evt = (event_t) GetTPipePtr()->FetchEventID(HardEvent::S_MTE3);
            vb.SetValue(0, g_val);
            SetFlag<HardEvent::S_MTE3>(evt);
            WaitFlag<HardEvent::S_MTE3>(evt);
            gd.SetGlobalBuffer(in_dst[2]);
            CopyOut(gd, (uint64_t) seq * in_nb3[2] + (uint64_t) t * in_nb2[2] + h, vb, 1);
            vb.SetValue(0, beta_val);
            SetFlag<HardEvent::S_MTE3>(evt);
            WaitFlag<HardEvent::S_MTE3>(evt);
            bd.SetGlobalBuffer(in_dst[3]);
            CopyOut(bd, (uint64_t) seq * in_nb3[3] + (uint64_t) t * in_nb2[3] + h, vb, 1);
        }
        GlobalTensor<float> vd;
        vd.SetGlobalBuffer(in_dst[1]);
        CopyOut(vd, (uint64_t) seq * in_nb3[1] + (uint64_t) t * in_nb2[1] + (uint64_t) h * s + row0,
                v_loc, rows_here);
    }

    // Sums the rows of a [rows, cols] tile; a vector repeat reduces at most 64 fp32 values, so wider rows are reduced in slices and accumulated.
    __aicore__ inline void RowSum(const LocalTensor<float> & dst, const LocalTensor<float> & src,
            const LocalTensor<float> & part, uint32_t rows, uint32_t cols) {
        const int32_t row_stride_blocks = (int32_t) (cols / 8);
        const bool    strided           = cols <= ROW_STRIDE_MAX;
        const uint32_t reduce_cols = cols;
        const uint32_t first = cols < 64 ? cols : 64;

        if (strided) {
            ReduceRepeat<ReduceType::SUM>(dst, src, (int32_t) first, (int32_t) rows, 1, 1, row_stride_blocks);

            uint32_t off = first;
            while (off < reduce_cols) {
                const uint32_t mask = (reduce_cols - off) < 64 ? (reduce_cols - off) : 64;
                ReduceRepeat<ReduceType::SUM>(part, src[off], (int32_t) mask, (int32_t) rows, 1, 1,
                        row_stride_blocks);
                Add(dst, dst, part, rows);
                off += mask;
            }
            return;
        }

        for (uint32_t r = 0; r < rows; ++r) {
            ReduceRepeat<ReduceType::SUM>(dst[r], src[r * cols], (int32_t) first, 1, 1, 1, 0);
        }
        uint32_t off = first;
        while (off < reduce_cols) {
            const uint32_t mask = (reduce_cols - off) < 64 ? (reduce_cols - off) : 64;
            for (uint32_t r = 0; r < rows; ++r) {
                ReduceRepeat<ReduceType::SUM>(part[r], src[r * cols + off], (int32_t) mask, 1, 1, 1, 0);
            }
            Add(dst, dst, part, rows);
            off += mask;
        }
    }

    // Multiplies a [rows, cols] tile by a [cols] row with repeat instructions: the row operand keeps rep stride 0, so every repeat reads the same row. Replaces a Broadcast followed by a Mul and needs no scratch tile. A repeat covers at most 64 columns, so wide rows advance in 64 column slices.
    __aicore__ inline void RowMul(const LocalTensor<float> & dst, const LocalTensor<float> & src0,
            const LocalTensor<float> & row, uint32_t rows, uint32_t cols) {
        if (cols <= ROW_STRIDE_MAX) {
            const BinaryRepeatParams rp(1, 1, 1, cols / 8, cols / 8, 0);
            for (uint32_t off = 0; off < cols; off += 64) {
                const uint32_t mask = (cols - off) < 64 ? (cols - off) : 64;
                Mul(dst[off], src0[off], row[off], mask, rows, rp);
            }
            return;
        }
        const BinaryRepeatParams rp(1, 1, 1, 0, 0, 0);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t off = 0; off < cols; off += 64) {
                const uint32_t mask = (cols - off) < 64 ? (cols - off) : 64;
                Mul(dst[r * cols + off], src0[r * cols + off], row[off], mask, 1, rp);
            }
        }
    }

    // M += k (x) delta, one strided vmla per 64 columns: delta8 keeps one 32B block per delta value, so the third operand has rep stride 1 block while the row operands advance by cols blocks.
    __aicore__ inline void OuterAcc(const LocalTensor<float> & m, const LocalTensor<float> & k_loc,
            const LocalTensor<float> & delta8, uint32_t rows, uint32_t cols) {
        if (cols <= ROW_STRIDE_MAX) {
            const BinaryRepeatParams rp(1, 1, 0, cols / 8, 0, 1);
            for (uint32_t off = 0; off < cols; off += 64) {
                const uint64_t mask = (cols - off) < 64 ? (cols - off) : 64;
                MulAddDst(m[off], k_loc[off], delta8, mask, rows, rp);
            }
            return;
        }
        const BinaryRepeatParams rp(1, 1, 0, 0, 0, 0);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t off = 0; off < cols; off += 64) {
                const uint64_t mask = (cols - off) < 64 ? (cols - off) : 64;
                MulAddDst(m[r * cols + off], k_loc[off], delta8[r * 8], mask, 1, rp);
            }
        }
    }

    // Row sums of a [rows, cols] tile: the high level reduction for the row widths it supports, the explicit slice reduction above them.
    __aicore__ inline void ReduceRows(const LocalTensor<float> & dst, const LocalTensor<float> & src,
            const LocalTensor<float> & part, uint32_t rows, uint32_t cols, bool reuse_src) {
        if (cols <= 128) {
            uint32_t shape[2] = { rows, cols };
            LocalTensor<uint8_t> tmp = reduce_tmp_buf.Get<uint8_t>();
            if (reuse_src) {
                ReduceSum<float, Pattern::Reduce::AR, true>(dst, src, tmp, shape, false);
            } else {
                ReduceSum<float, Pattern::Reduce::AR>(dst, src, tmp, shape, false);
            }
        } else {
            RowSum(dst, src, part, rows, cols);
        }
    }

    // state rows -> the state buffer, one padded row per state row; on 910B a single multidim DataCopyPad moves them all
    __aicore__ inline void LoadState(uint64_t offset, uint32_t rows) {
        const uint32_t s = params.s;
        const LocalTensor<float> st = state_buf.Get<float>();
        if (sp == s && (GmAddr(state_gm, offset) & 31) == 0) {
            DataCopy(st, state_gm[offset], rows * s);
        } else {
            DataCopyExtParams copy_params((uint16_t) rows, s * (uint32_t) sizeof(float), 0, 0, 0);
            DataCopyPadExtParams<float> pad_params(true, 0, (uint8_t) (sp - s), 0.0f);
            DataCopyPad(st, state_gm[offset], copy_params, pad_params);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void WriteState(uint64_t offset, uint32_t rows) {
        const uint32_t s = params.s;
        PipeBarrier<PIPE_ALL>();
        const LocalTensor<float> st = state_buf.Get<float>();
        const GlobalTensor<float> & dst = fused_state ? state_out_gm : dst_gm;
        if (sp == s && (GmAddr(dst, offset) & 31) == 0) {
            DataCopy(dst[offset], st, rows * s);
        } else {
            DataCopyExtParams copy_params((uint16_t) rows, s * (uint32_t) sizeof(float), 0, 0, 0);
            DataCopyPad(dst[offset], st, copy_params);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ProcessPair(uint32_t pair, uint32_t row0) {
        const uint32_t s    = params.s;
        const uint32_t head = pair % params.h;
        const uint32_t seq  = pair / params.h;
        const uint32_t hk   = head % params.hk;

        // The state rows do not divide evenly by the split in general, so the last block owns fewer rows.
        rows_here = s - row0 < rows_per ? s - row0 : rows_per;
        if (rows_here == 0) {
            // the ceil split can leave the last block without rows
            return;
        }

        const uint64_t state_in_off = (uint64_t) seq * params.s_s3 + (uint64_t) head * s * s +
            (uint64_t) row0 * s;
        LoadState(state_in_off, rows_here);

        // fused: the state goes to the recurrent-state cache, so the gdn output snapshot tail is not written
        const uint64_t attn_elems  = (uint64_t) s * params.h * params.n_tokens * params.n_seqs;
        const uint64_t slot_stride = fused_state ? params.dst_slot_stride :
            (uint64_t) s * s * params.h * params.n_seqs;
        const uint64_t state_out   = (fused_state ? 0ull : attn_elems) +
            ((uint64_t) seq * params.h + head) * s * s + (uint64_t) row0 * s;

        bool state_written = false;
        if (params.n_pend > 0) {
            // The host only promises n_pend pending tokens; a negative int32 would wrap to a huge uint32 and read past the pending tensors.
            uint32_t n_r = (uint32_t) n_rep_gm.GetValue(seq);
            if (n_r > params.n_pend) {
                n_r = params.n_pend;
            }
            for (uint32_t t = 0; t < n_r; ++t) {
                const uint64_t pk_off = (uint64_t) seq * params.pk_s3 + (uint64_t) t * params.pk_s2 +
                    (uint64_t) hk * params.pk_s1;
                const uint64_t pv_off = (uint64_t) seq * params.pv_s3 + (uint64_t) t * params.pv_s2 +
                    (uint64_t) head * params.pv_s1;
                const uint64_t pg_off = (uint64_t) seq * params.gb_s3 + (uint64_t) t * params.gb_s2 +
                    (uint64_t) head * params.gb_s1;
                const uint64_t pb_off = (uint64_t) seq * params.gb_s3 +
                    (uint64_t) (params.n_pend + t) * params.gb_s2 + (uint64_t) head * params.gb_s1;
                ProcessToken(pk_off, pv_off, pg_off, pb_off, 0, false, 0, state_out, slot_stride, -1,
                        row0, 0, seq, hk, head, true);
            }
        }
        // With keep the caller wants the state after the replay, which holds even when nothing was replayed (n_pend == 0).
        if (params.keep != 0 && !state_written) {
            WriteState(state_out, rows_here);
            state_written = true;
        }

        for (uint32_t t = 0; t < params.n_tokens; ++t) {
            const uint64_t q_off = (uint64_t) seq * params.q_s3 + (uint64_t) t * params.q_s2 +
                (uint64_t) hk * params.q_s1;
            const uint64_t k_off = (uint64_t) seq * params.k_s3 + (uint64_t) t * params.k_s2 +
                (uint64_t) hk * params.k_s1;
            const uint64_t v_off = (uint64_t) seq * params.v_s3 + (uint64_t) t * params.v_s2 +
                (uint64_t) head * params.v_s1;
            const uint64_t g_off = (uint64_t) seq * params.g_s3 + (uint64_t) t * params.g_s2 +
                (uint64_t) head * params.g_s1;
            const uint64_t b_off = (uint64_t) seq * params.b_s3 + (uint64_t) t * params.b_s2 +
                (uint64_t) head * params.b_s1;
            const uint64_t out_off = ((uint64_t) seq * params.n_tokens + t) * params.h * s +
                (uint64_t) head * s;

            int32_t slot = -1;
            if (params.k_snap > 1) {
                const int64_t target = (int64_t) params.n_tokens - 1 - t;
                if (target >= 0 && target < (int64_t) params.k_snap) {
                    slot = (int32_t) target;
                }
            }
            ProcessToken(k_off, v_off, g_off, b_off, q_off, true, out_off, state_out, slot_stride, slot,
                    row0, t, seq, hk, head, false);
        }

        if (!state_written && params.k_snap == 1) {
            WriteState(state_out, rows_here);
        }
    }

    __aicore__ inline void ProcessToken(uint64_t k_off, uint64_t v_off, uint64_t g_off, uint64_t b_off,
            uint64_t q_off, bool write_out, uint64_t out_off, uint64_t state_out_off, uint64_t slot_stride,
            int32_t slot, uint32_t row0, uint32_t t, uint32_t seq, uint32_t hk, uint32_t h, bool pend) {
        const uint32_t kda   = params.g0 > 1;
        const bool     has_q = write_out;

        const GlobalTensor<float> & k_src    = pend ? pk_gm : k_gm;
        const GlobalTensor<float> & v_src    = pend ? pv_gm : v_gm;
        const GlobalTensor<float> & gate_src = pend ? gb_gm : g_gm;
        const GlobalTensor<float> & beta_src = pend ? gb_gm : beta_gm;

        // issue every load before waiting, so the copies overlap
        LocalTensor<float> k_loc = LoadRow(que_k, k_src, k_off);
        // The fused store sends the whole v block back to the graph inputs; the recurrence itself reads v one
        // tile at a time, because a slice of a packed multi-row block is only 32B aligned when the row index is
        // a multiple of eight and a vector operand has to be 32B aligned.
        const bool v_store = fused_stores && !pend && !kda;
        LocalTensor<float> v_all;
        if (v_store) {
            v_all = LoadRows(que_v, v_src, v_off + row0, rows_here);
        }

        LocalTensor<float> g_loc;
        if (kda) {
            g_loc = LoadRow(que_g, gate_src, g_off);
        }
        LocalTensor<float> q_loc;
        if (has_q) {
            q_loc = LoadRow(que_q, q_gm, q_off);
        }

        const float beta_val = beta_src.GetValue(b_off);

        // Both gate forms materialize exp(g) as an s-wide row on the vector unit and use it as a broadcast operand. 310P measures faster with the original 8-lane exp and scalar Muls.
        LocalTensor<float> expg = expg_buf.Get<float>();
        float gate_val = 0.0f;
        if (kda) {
            g_loc = que_g.DeQue<float>();
            // the padding lanes of the gate row are zero, so exp fills them with 1 and keeps the padded state lanes at zero
            Exp(expg, g_loc, sp);
            que_g.FreeTensor(g_loc);
        } else {
            gate_val = gate_src.GetValue(g_off);
            Duplicate(expg, gate_val, sp);
            Exp(expg, expg, sp);
        }

        k_loc = que_k.DeQue<float>();
        if (has_q) {
            q_loc = que_q.DeQue<float>();
        }

        if (v_store) {
            // the stores read the UB rows the vector pass already loaded
            v_all = que_v.DeQue<float>();
            event_t evt = (event_t) GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3);
            SetFlag<HardEvent::MTE2_MTE3>(evt);
            WaitFlag<HardEvent::MTE2_MTE3>(evt);
            StoreInputs(t, seq, hk, h, k_loc, v_all, gate_val, beta_val, row0);
            que_v.FreeTensor(v_all);
        }

        LocalTensor<float> prod  = prod_buf.Get<float>();
        LocalTensor<float> sums  = sums_buf.Get<float>();
        LocalTensor<float> part  = part_buf.Get<float>();
        LocalTensor<float> delta8 = delta8_buf.Get<float>();

        for (uint32_t jl = 0; jl < rows_here; jl += chunk_rows) {
            const uint32_t cr = (rows_here - jl) < chunk_rows ? (rows_here - jl) : chunk_rows;

            LocalTensor<float> m = state_buf.Get<float>()[jl * sp];

            // state decay
            RowMul(m, m, expg, cr, sp);

            // delta = (v - M k) * beta
            LocalTensor<float> v_slice = que_v.AllocTensor<float>();
            CopyContiguous(v_slice, v_src, v_off + row0 + jl, cr);
            que_v.EnQue(v_slice);

            RowMul(prod, m, k_loc, cr, sp);
            // Pending-token replay has no q/output pass to overlap the in-place reduction and measures faster with the temporary copy. New tokens use the source-reusing reduction.
            ReduceRows(sums, prod, part, cr, sp, !pend);
            v_slice = que_v.DeQue<float>();
            Sub(sums, v_slice, sums, cr);
            que_v.FreeTensor(v_slice);
            Muls(sums, sums, beta_val, cr);

            // M += delta k^T; one 32B block per delta, so a strided vmla accumulates the outer product into M
            Brcb(delta8, sums, (uint8_t) ((cr + 7) / 8), BrcbRepeatParams(1, 8));
            OuterAcc(m, k_loc, delta8, cr, sp);

            if (write_out) {
                RowMul(prod, m, q_loc, cr, sp);
                LocalTensor<float> out = que_out.AllocTensor<float>();
                ReduceRows(out, prod, part, cr, sp, true);
                Muls(out, out, params.scale, cr);
                que_out.EnQue(out);
                out = que_out.DeQue<float>();
                CopyOut(dst_gm, out_off + row0 + jl, out, cr);
                que_out.FreeTensor(out);
            }
        }

        if (has_q) {
            que_q.FreeTensor(q_loc);
        }
        que_k.FreeTensor(k_loc);

        if (slot >= 0) {
            WriteState(state_out_off + (uint64_t) slot * slot_stride, rows_here);
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> state_buf;
    TBuf<TPosition::VECCALC> prod_buf;
    TBuf<TPosition::VECCALC> expg_buf;
    TBuf<TPosition::VECCALC> sums_buf;
    TBuf<TPosition::VECCALC> part_buf;
    TBuf<TPosition::VECCALC> delta8_buf;
    TBuf<TPosition::VECCALC> val_buf;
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
    bool fused_stores = false;
    __gm__ float * in_dst[4] = {};
    uint32_t in_nb2[4] = {};
    uint32_t in_nb3[4] = {};

    uint32_t sp          = 0;
    uint32_t row_split   = 1;
    uint32_t rows_per    = 0;
    uint32_t chunk_rows  = 0;
    uint32_t queue_depth = 0;
    uint32_t rows_here   = 0;
    uint32_t n_pairs     = 0;
    uint32_t n_blocks    = 0;
};

extern "C" __global__ __aicore__ void gdn_kernel(
        GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR state,
        GM_ADDR pend_k, GM_ADDR pend_v, GM_ADDR pend_gb, GM_ADDR n_rep, GM_ADDR dst,
        GM_ADDR state_out, GM_ADDR fused_in,
        uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3, uint64_t p4, uint64_t p5,
        uint64_t p6, uint64_t p7, uint64_t p8, uint64_t p9, uint64_t p10, uint64_t p11,
        uint64_t p12, uint64_t p13, uint64_t p14, uint64_t p15, uint64_t p16, uint64_t p17,
        uint64_t p18, uint64_t p19, uint64_t p20, uint64_t p21, uint64_t p22, uint64_t p23,
        uint64_t p24, uint64_t p25, uint64_t p26) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    const uint64_t words[GDN_KERNEL_PARAM_WORDS] = {
        p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13,
        p14, p15, p16, p17, p18, p19, p20, p21, p22, p23, p24, p25, p26
    };
    gdn_kernel_params params;
    __builtin_memcpy(&params, words, sizeof(params));

    KernelGdn op;
    op.Init(q, k, v, g, beta, state, pend_k, pend_v, pend_gb, n_rep, dst, state_out, fused_in, params);
    op.Process();
}

#elif CANN_ARCH_310P
// Gated delta net kernel: the recurrence is independent per state row, so a (head, sequence) pair is
// split over row_split blocks and each block keeps its rows in the UB for the whole sequence.
//
// The kernel takes no shape constants: the host computes the tiling (rows_per, chunk_rows and every
// UB buffer size) and passes it in gdn_kernel_params. Rows are kept in the UB at stride s_pad, i.e.
// s rounded up to 8, so all block-strided vector instructions stay valid for any head size. Every
// element-wise op carries the real column count as its mask (count mode), therefore the padding
// lanes are never read or written and may contain garbage.

#include "kernel_operator.h"

#include "../../cann_arch.h"

// The high level row reduction has no implementation for dav-m200 (310P).

#include "gdn_kernel.h"

using namespace AscendC;

namespace {

constexpr uint32_t QUEUE_DEPTH    = 2;
constexpr uint32_t VEC_F32_REPEAT = 64;   // fp32 elements per vector repeat

__aicore__ inline uint32_t AlignUp8(uint32_t v) {
    return (v + 7u) & ~7u;
}

// Copy count floats of one row from GM to a 32B aligned UB slot. The plain continuous DataCopy
// rounds the transfer down to 32 bytes, and DataCopyPad does not exist on dav-m200, so a partial
// tail is moved with scalar loads.
__aicore__ inline void CopyRowIn(const LocalTensor<float> & dst, uint32_t dst_off,
        const GlobalTensor<float> & src, uint32_t gm_off, uint32_t count) {
    const uint32_t blocks = count / 8u;
    if (blocks > 0) {
        DataCopyParams p((uint16_t) 1, (uint16_t) blocks, (uint16_t) 0, (uint16_t) 0);
        DataCopy(dst[dst_off], src[gm_off], p);
    }
    for (uint32_t i = blocks * 8u; i < count; ++i) {
        dst.SetValue((int32_t) (dst_off + i), src.GetValue((int32_t) (gm_off + i)));
    }
}

// Copy count floats of one row from a UB slot to GM. Used by the fused replay stores, which the
// graph matcher only enables for s % 8 == 0; the partial-block path keeps it correct anyway.
__aicore__ inline void CopyRowOut(GlobalTensor<float> dst, uint32_t gm_off,
        const LocalTensor<float> & src, uint32_t src_off, uint32_t count) {
    const uint32_t blocks = count / 8u;
    if (blocks > 0) {
        DataCopyParams p((uint16_t) 1, (uint16_t) blocks, (uint16_t) 0, (uint16_t) 0);
        DataCopy(dst[gm_off], src[src_off], p);
    }
    for (uint32_t i = blocks * 8u; i < count; ++i) {
        dst.SetValue((int32_t) (gm_off + i), src.GetValue((int32_t) (src_off + i)));
    }
}

// 910B keeps the GM parameter block; 310P receives the same block as scalar launch arguments.

} // namespace

class KernelGdn {
public:
    __aicore__ inline KernelGdn() = default;

    __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR state,
            GM_ADDR pend_k, GM_ADDR pend_v, GM_ADDR pend_gb, GM_ADDR n_rep, GM_ADDR dst,
            GM_ADDR state_out, GM_ADDR fused_in, const gdn_kernel_params & p) {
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

        s           = params.s;
        s_pad       = params.s_pad > 0 ? params.s_pad : AlignUp8(params.s);
        row_split   = params.row_split > 0 ? params.row_split : 1;
        rows_per    = params.rows_per > 0 ? params.rows_per : s;
        chunk_rows  = params.chunk_rows > 0 ? params.chunk_rows : rows_per;
        chunk_pad   = params.chunk_pad > 0 ? params.chunk_pad : AlignUp8(chunk_rows);
        n_pairs     = params.h * params.n_seqs;
        n_blocks    = n_pairs * row_split;

        // Fused stores: with state_out the snapshots go to the recurrent-state cache, otherwise
        // they land in the snapshot tail of dst (state_base carries that offset).
        state_out_gm.SetGlobalBuffer((__gm__ float *) (state_out != nullptr ? state_out : dst));
        if (fused_in != nullptr) {
            __gm__ uint64_t * w = reinterpret_cast<__gm__ uint64_t *>(fused_in);
            for (int i = 0; i < 4; ++i) {
                fused_gm[i].SetGlobalBuffer((__gm__ float *) (uintptr_t) w[i]);
                const uint64_t st = w[4 + i];
                fused_nb2[i] = (uint32_t) (st & 0xffffffffu);
                fused_nb3[i] = (uint32_t) (st >> 32);
            }
            fused_inputs = true;
        }

        pipe.InitBuffer(state_buf, params.bytes_state);
        pipe.InitBuffer(prod_buf, params.bytes_prod);
        pipe.InitBuffer(expg_buf, params.bytes_expg);
        pipe.InitBuffer(g8_buf, params.bytes_g8);
        pipe.InitBuffer(expg8_buf, params.bytes_expg8);
        pipe.InitBuffer(sums_buf, params.bytes_sums);
        pipe.InitBuffer(part_buf, params.bytes_part);
        pipe.InitBuffer(delta8_buf, params.bytes_delta8);
        pipe.InitBuffer(val_buf, 32);

        pipe.InitBuffer(que_k, QUEUE_DEPTH, params.bytes_que_k);
        pipe.InitBuffer(que_v, QUEUE_DEPTH, params.bytes_que_v);
        pipe.InitBuffer(que_g, QUEUE_DEPTH, params.bytes_que_g);
        pipe.InitBuffer(que_q, QUEUE_DEPTH, params.bytes_que_q);
        pipe.InitBuffer(que_out, QUEUE_DEPTH, params.bytes_que_out);
    }

    __aicore__ inline void Process() {
        if (n_blocks == 0) {
            return;
        }
        for (uint32_t blk = (uint32_t) GetBlockIdx(); blk < n_blocks; blk += (uint32_t) GetBlockNum()) {
            const uint32_t pair  = blk % n_pairs;
            const uint32_t split = blk / n_pairs;
            const uint32_t row0  = split * rows_per;
            if (row0 >= s) {
                continue;
            }
            const uint32_t rows_here = (s - row0) < rows_per ? (s - row0) : rows_per;
            ProcessPair(pair, row0, rows_here);
        }
    }

private:
    __aicore__ inline LocalTensor<float> LoadRow(TQue<TPosition::VECIN, QUEUE_DEPTH> & que,
            const GlobalTensor<float> & src, uint32_t offset, uint32_t count) {
        LocalTensor<float> dst = que.AllocTensor<float>();
        CopyRowIn(dst, 0, src, offset, count);
        que.EnQue(dst);
        return dst;
    }

    // dst[rows, cols] = src0[rows, cols] * row[cols]; every repeat reads the same row (rep stride 0).
    __aicore__ inline void RowMul(const LocalTensor<float> & dst, const LocalTensor<float> & src0,
            const LocalTensor<float> & row, uint32_t rows, uint32_t cols) {
        const uint8_t stride = (uint8_t) (s_pad / 8u);
        for (uint32_t off = 0; off < cols; off += VEC_F32_REPEAT) {
            const uint32_t m = (cols - off) < VEC_F32_REPEAT ? (cols - off) : VEC_F32_REPEAT;
            BinaryRepeatParams rp(1, 1, 1, stride, stride, 0);
            Mul(dst[off], src0[off], row[off], (uint64_t) m, (uint8_t) rows, rp);
        }
    }

    // dst[rows, cols] = src[rows, cols] * value
    __aicore__ inline void RowMuls(const LocalTensor<float> & dst, const LocalTensor<float> & src, float value,
            uint32_t rows, uint32_t cols) {
        const uint8_t stride = (uint8_t) (s_pad / 8u);
        for (uint32_t off = 0; off < cols; off += VEC_F32_REPEAT) {
            const uint32_t m = (cols - off) < VEC_F32_REPEAT ? (cols - off) : VEC_F32_REPEAT;
            UnaryRepeatParams up(1, 1, stride, stride);
            Muls(dst[off], src[off], value, (uint64_t) m, (uint8_t) rows, up);
        }
    }

    // Sums the rows of a [rows, cols] tile.
    __aicore__ inline void RowSum(const LocalTensor<float> & dst, const LocalTensor<float> & src,
            const LocalTensor<float> & part, uint32_t rows, uint32_t cols, bool pend) {
        // vcadd costs about seven cycles per repeat regardless of the mask width while an add costs
        // one, so fold everything above the first 64 columns onto them first. src is the throwaway
        // product tile in both call sites.
        (void) part;
        (void) pend;
        const int32_t stride = (int32_t) (s_pad / 8u);
        uint32_t      reduce_cols = cols;
        if (cols > VEC_F32_REPEAT) {
            BinaryRepeatParams rp(1, 1, 1, stride, stride, stride);
            for (uint32_t off = VEC_F32_REPEAT; off < cols; off += VEC_F32_REPEAT) {
                const uint32_t m = (cols - off) < VEC_F32_REPEAT ? (cols - off) : VEC_F32_REPEAT;
                Add(src, src, src[off], (uint64_t) m, (uint8_t) rows, rp);
            }
            reduce_cols = VEC_F32_REPEAT;
        }
        ReduceRepeat<ReduceType::SUM>(dst, src, (int32_t) reduce_cols, (int32_t) rows, 1, 1, stride);
    }

    // Writes rows_here state rows of one snapshot slot of one (head, sequence) pair.
    __aicore__ inline void WriteState(uint32_t slot, uint32_t pair, uint32_t row0, uint32_t rows_here) {
        PipeBarrier<PIPE_ALL>();
        LocalTensor<float> src = state_buf.Get<float>();
        if (params.state_padded) {
            const uint32_t row_index = params.attn_rows + slot * params.state_slot_rows + pair * s + row0;
            const uint16_t blocks    = (uint16_t) (s_pad / 8u);
            for (uint32_t r = 0; r < rows_here; ++r) {
                DataCopyParams p((uint16_t) 1, blocks, (uint16_t) 0, (uint16_t) 0);
                DataCopy(dst_gm[(uint64_t) row_index * params.out_row_stride + (uint64_t) r * s_pad],
                        src[r * s_pad], p);
            }
        } else {
            // packed rows: one flat, 32B aligned copy
            const uint64_t off = params.state_base + (uint64_t) slot * params.state_slot_elems +
                (uint64_t) pair * s * s + (uint64_t) row0 * s;
            DataCopy(state_out_gm[off], src, rows_here * s);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ProcessPair(uint32_t pair, uint32_t row0, uint32_t rows_here) {
        // A block runs several pairs in one entry only when the host caps the launch grid; the
        // host passes that in multi_pair. Drain the previous pair then: its last vector ops still
        // write state_buf, and the state copy below is MTE2.
        if (params.multi_pair != 0u) {
            PipeBarrier<PIPE_ALL>();
        }
        const uint32_t head = pair % params.h;
        const uint32_t seq  = pair / params.h;
        const uint32_t hk   = head % params.hk;

        const uint32_t state_in_off = seq * params.s_s3 + head * s * s + row0 * s;
        {
            LocalTensor<float> st = state_buf.Get<float>();
            if (s_pad == s) {
                DataCopy(st, state_gm[state_in_off], rows_here * s);
            } else {
                for (uint32_t r = 0; r < rows_here; ++r) {
                    CopyRowIn(st, r * s_pad, state_gm, state_in_off + r * s, s);
                }
            }
        }
        PipeBarrier<PIPE_ALL>();

        bool state_written = false;
        if (params.n_pend > 0) {
            // The host only promises n_pend pending tokens; a negative int32 would wrap to a huge
            // uint32 and read past the pending tensors.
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
                ProcessToken(pk_off, pv_off, pg_off, pb_off, 0, false, 0, t, pair, row0, rows_here, -1, true);
            }
        }
        // With keep the caller wants the state after the replay, which holds even when nothing was
        // replayed (n_pend == 0).
        if (params.keep != 0 && !state_written) {
            WriteState(0, pair, row0, rows_here);
            state_written = true;
        }

        for (uint32_t t = 0; t < params.n_tokens; ++t) {
            const uint32_t q_off = seq * params.q_s3 + t * params.q_s2 + hk * params.q_s1;
            const uint32_t k_off = seq * params.k_s3 + t * params.k_s2 + hk * params.k_s1;
            const uint32_t v_off = seq * params.v_s3 + t * params.v_s2 + head * params.v_s1;
            const uint32_t g_off = seq * params.g_s3 + t * params.g_s2 + head * params.g_s1;
            const uint32_t b_off = seq * params.b_s3 + t * params.b_s2 + head * params.b_s1;
            const uint32_t out_row = (seq * params.n_tokens + t) * params.h + head;

            int32_t slot = -1;
            if (params.k_snap > 1) {
                const int64_t target = (int64_t) params.n_tokens - 1 - t;
                if (target >= 0 && target < (int64_t) params.k_snap) {
                    slot = (int32_t) target;
                }
            }
            ProcessToken(k_off, v_off, g_off, b_off, q_off, true, out_row, t, pair, row0, rows_here, slot, false);
        }

        if (!state_written && params.k_snap == 1) {
            WriteState(0, pair, row0, rows_here);
        }
    }

    __aicore__ inline void ProcessToken(uint32_t k_off, uint32_t v_off, uint32_t g_off, uint32_t b_off,
            uint32_t q_off, bool write_out, uint32_t out_row, uint32_t t, uint32_t pair,
            uint32_t row0, uint32_t rows_here, int32_t slot, bool pend) {
        const uint32_t kda   = params.g0 > 1;
        const bool     has_q = write_out;

        const GlobalTensor<float> & k_src    = pend ? pk_gm : k_gm;
        const GlobalTensor<float> & v_src    = pend ? pv_gm : v_gm;
        const GlobalTensor<float> & gate_src = pend ? gb_gm : g_gm;
        const GlobalTensor<float> & beta_src = pend ? gb_gm : beta_gm;

        // issue every load before waiting, so the copies overlap
        LocalTensor<float> k_loc = LoadRow(que_k, k_src, k_off, s);
        LocalTensor<float> v_loc = LoadRow(que_v, v_src, v_off + row0, rows_here);

        LocalTensor<float> g_loc;
        if (kda) {
            g_loc = LoadRow(que_g, gate_src, g_off, s);
        }
        LocalTensor<float> q_loc;
        if (has_q) {
            q_loc = LoadRow(que_q, q_gm, q_off, s);
        }

        const float beta_val = beta_src.GetValue((int32_t) b_off);
        float       g_raw    = 0.0f;
        if (!kda) {
            g_raw = gate_src.GetValue((int32_t) g_off);
        }

        // Both gate forms materialize exp(g) as an s-wide row on the vector unit and use it as a
        // broadcast operand. 310P measures faster with the original 8-lane exp and scalar Muls.
        LocalTensor<float> expg = expg_buf.Get<float>();
        float g_scale = 0.0f;
        if (kda) {
            g_loc = que_g.DeQue<float>();
            Exp(expg, g_loc, (int32_t) s);
            que_g.FreeTensor(g_loc);
        } else {
            LocalTensor<float> g8 = g8_buf.Get<float>();
            LocalTensor<float> e8 = expg8_buf.Get<float>();
            Duplicate(g8, g_raw, 8);
            Exp(e8, g8, 8);
            event_t evt = (event_t) GetTPipePtr()->FetchEventID(HardEvent::V_S);
            SetFlag<HardEvent::V_S>(evt);
            WaitFlag<HardEvent::V_S>(evt);
            g_scale = e8.GetValue(0);
        }

        k_loc = que_k.DeQue<float>();
        v_loc = que_v.DeQue<float>();
        if (has_q) {
            q_loc = que_q.DeQue<float>();
        }

        // fused replay stores: save the k, v, g and beta inputs of this new token into the pending
        // rows the graph would otherwise copy them to. Only the first row split stores the whole k
        // row, the gate and beta; each split stores its own v rows.
        if (fused_inputs && !pend && params.g0 == 1) {
            const uint32_t head = pair % params.h;
            const uint32_t seq  = pair / params.h;
            const bool     first_split = (row0 == 0);
            PipeBarrier<PIPE_ALL>();
            if (first_split && head < params.hk) {
                CopyRowOut(fused_gm[0], seq * fused_nb3[0] + t * fused_nb2[0] + head * s, k_loc, 0, s);
            }
            CopyRowOut(fused_gm[1], seq * fused_nb3[1] + t * fused_nb2[1] + head * s + row0, v_loc, 0,
                    rows_here);
            if (first_split) {
                fused_gm[2].SetValue((int32_t) (seq * fused_nb3[2] + t * fused_nb2[2] + head), g_raw);
                fused_gm[3].SetValue((int32_t) (seq * fused_nb3[3] + t * fused_nb2[3] + head), beta_val);
            }
            PipeBarrier<PIPE_ALL>();
        }

        LocalTensor<float> prod   = prod_buf.Get<float>();
        LocalTensor<float> sums   = sums_buf.Get<float>();
        LocalTensor<float> part   = part_buf.Get<float>();
        LocalTensor<float> delta8 = delta8_buf.Get<float>();

        for (uint32_t jl = 0; jl < rows_here; jl += chunk_rows) {
            const uint32_t cr = (rows_here - jl) < chunk_rows ? (rows_here - jl) : chunk_rows;

            LocalTensor<float> m = state_buf.Get<float>()[jl * s_pad];

            // state decay
            if (kda) {
                RowMul(m, m, expg, cr, s);
            } else {
                RowMuls(m, m, g_scale, cr, s);
            }

            // delta = (v - M k) * beta
            RowMul(prod, m, k_loc, cr, s);
            RowSum(sums, prod, part, cr, s, pend);
            Sub(sums, v_loc[jl], sums, cr);
            Muls(sums, sums, beta_val, cr);

            // M += delta k^T ; Brcb expands each delta into one 32B block; the tail groups of the
            // last partial 8 are read (garbage) but never consumed because the update repeats cr
            // times.
            Brcb(delta8, sums, (uint8_t) ((cr + 7u) / 8u), BrcbRepeatParams(1, 8));
            const BinaryRepeatParams mla_rp(1, 1, 0, (uint8_t) (s_pad / 8u), 0, 1);
            for (uint32_t off = 0; off < s; off += VEC_F32_REPEAT) {
                const uint32_t mcol = (s - off) < VEC_F32_REPEAT ? (s - off) : VEC_F32_REPEAT;
                MulAddDst(m[off], k_loc[off], delta8, (uint64_t) mcol, (uint8_t) cr, mla_rp);
            }

            if (write_out) {
                RowMul(prod, m, q_loc, cr, s);
                LocalTensor<float> out = que_out.AllocTensor<float>();
                RowSum(out, prod, part, cr, s, pend);
                Muls(out, out, params.scale, cr);
                que_out.EnQue(out);
                out = que_out.DeQue<float>();
                const uint32_t col = row0 + jl;
                if (params.out_row_stride == s) {
                    DataCopy(dst_gm[(uint64_t) out_row * s + col], out, cr);
                } else {
                    // padded workspace row: round the copy up to whole blocks, the tail lands in the
                    // row padding because the host keeps rows_per a multiple of 8 otherwise
                    const uint16_t blocks = (uint16_t) ((cr + 7u) / 8u);
                    DataCopyParams p((uint16_t) 1, blocks, (uint16_t) 0, (uint16_t) 0);
                    DataCopy(dst_gm[(uint64_t) out_row * params.out_row_stride + col], out, p);
                }
                que_out.FreeTensor(out);
            }
        }

        if (has_q) {
            que_q.FreeTensor(q_loc);
        }
        que_k.FreeTensor(k_loc);
        que_v.FreeTensor(v_loc);

        if (slot >= 0) {
            WriteState((uint32_t) slot, pair, row0, rows_here);
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> state_buf;
    TBuf<TPosition::VECCALC> prod_buf;
    TBuf<TPosition::VECCALC> expg_buf;
    TBuf<TPosition::VECCALC> g8_buf;
    TBuf<TPosition::VECCALC> expg8_buf;
    TBuf<TPosition::VECCALC> sums_buf;
    TBuf<TPosition::VECCALC> part_buf;
    TBuf<TPosition::VECCALC> delta8_buf;
    TBuf<TPosition::VECCALC> val_buf;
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

    GlobalTensor<float> state_out_gm;   // fused state cache (or the gdn output tail)
    GlobalTensor<float> fused_gm[4];    // fused pending-row stores: k, v, g, beta
    uint32_t fused_nb2[4] = {};
    uint32_t fused_nb3[4] = {};

    gdn_kernel_params params;

    uint32_t s          = 0;
    uint32_t s_pad      = 0;
    uint32_t row_split  = 1;
    uint32_t rows_per   = 0;
    uint32_t chunk_rows = 0;
    uint32_t chunk_pad  = 0;
    uint32_t n_pairs    = 0;
    uint32_t n_blocks   = 0;
    bool     fused_inputs = false;
};

extern "C" __global__ __aicore__ void gdn_kernel(
        GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR state,
        GM_ADDR pend_k, GM_ADDR pend_v, GM_ADDR pend_gb, GM_ADDR n_rep, GM_ADDR dst,
        GM_ADDR state_out, GM_ADDR fused_in
        , uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3, uint64_t p4, uint64_t p5,
        uint64_t p6, uint64_t p7, uint64_t p8, uint64_t p9, uint64_t p10, uint64_t p11,
        uint64_t p12, uint64_t p13, uint64_t p14, uint64_t p15, uint64_t p16, uint64_t p17,
        uint64_t p18, uint64_t p19, uint64_t p20, uint64_t p21, uint64_t p22, uint64_t p23,
        uint64_t p24, uint64_t p25, uint64_t p26, uint64_t p27, uint64_t p28, uint64_t p29,
        uint64_t p30
        ) {
    // 310P only accepts the combined AI Core task type
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AICORE);

    gdn_kernel_params params;
    const uint64_t words[GDN_KERNEL_PARAM_WORDS] = {
        p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14,
        p15, p16, p17, p18, p19, p20, p21, p22, p23, p24, p25, p26, p27, p28, p29, p30
    };
    __builtin_memcpy(&params, words, sizeof(params));

    KernelGdn op;
    op.Init(q, k, v, g, beta, state, pend_k, pend_v, pend_gb, n_rep, dst, state_out, fused_in, params);
    op.Process();
}

#endif
