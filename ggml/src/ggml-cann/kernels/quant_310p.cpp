#include "../quant-310p-layout.h"
#include "kernel_operator.h"
#include "quant_310p_weight_only.h"

namespace {

constexpr int32_t QK = cann_quant_group_size;
constexpr int32_t TILE = cann_quant_tile_k;
constexpr int32_t ROWS = cann_quant_tile_rows;
constexpr int32_t TOKENS = cann_quant_tile_tokens;

__aicore__ inline void rope_310p(GM_ADDR cosine, GM_ADDR input, GM_ADDR sine, GM_ADDR output,
                                const __gm__ cann_quant_tiling * p) {
    const int32_t dim = p->k;
    const int64_t heads = p->n;
    const int64_t tokens = p->tokens;
    const int64_t rows = heads * tokens * p->batches;
    const bool neox = p->rope_neox != 0;
    const bool fp16 = p->input_half;
    AscendC::GlobalTensor<float> x_f32, y_f32, cos_gm, sin_gm;
    AscendC::GlobalTensor<half> x_f16, y_f16;
    x_f32.SetGlobalBuffer((__gm__ float *) input);
    y_f32.SetGlobalBuffer((__gm__ float *) output);
    x_f16.SetGlobalBuffer((__gm__ half *) input);
    y_f16.SetGlobalBuffer((__gm__ half *) output);
    cos_gm.SetGlobalBuffer((__gm__ float *) cosine);
    sin_gm.SetGlobalBuffer((__gm__ float *) sine);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> x_buf, rot_buf, cos_buf, sin_buf, signs_buf, indices_buf, half_buf;
    pipe.InitBuffer(x_buf, dim * sizeof(float));
    pipe.InitBuffer(rot_buf, dim * sizeof(float));
    pipe.InitBuffer(cos_buf, dim * sizeof(float));
    pipe.InitBuffer(sin_buf, dim * sizeof(float));
    pipe.InitBuffer(signs_buf, dim * sizeof(float));
    pipe.InitBuffer(indices_buf, dim * sizeof(uint32_t));
    if (fp16) {
        pipe.InitBuffer(half_buf, dim * sizeof(half));
    }
    auto x = x_buf.Get<float>();
    auto rot = rot_buf.Get<float>();
    auto cos = cos_buf.Get<float>();
    auto sin = sin_buf.Get<float>();
    auto signs = signs_buf.Get<float>();
    auto indices = indices_buf.Get<uint32_t>();
    for (int32_t i = 0; i < dim; ++i) {
        const int32_t paired = neox ? (i + dim / 2) % dim : i ^ 1;
        const bool negative = neox ? i < dim / 2 : i % 2 == 0;
        indices.SetValue(i, paired * sizeof(float));
        signs.SetValue(i, negative ? -1.0f : 1.0f);
    }
    const int32_t ready = static_cast<int32_t>(pipe.FetchEventID(AscendC::HardEvent::S_V));
    AscendC::SetFlag<AscendC::HardEvent::S_V>(ready);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(ready);
    int64_t cached_position = -1;
    for (int64_t row = AscendC::GetBlockIdx(); row < rows; row += AscendC::GetBlockNum()) {
        const int64_t position = row / heads % tokens;
        if (position != cached_position) {
            AscendC::DataCopy(cos, cos_gm[position * dim], dim);
            AscendC::DataCopy(sin, sin_gm[position * dim], dim);
            cached_position = position;
        }
        if (fp16) {
            auto values = half_buf.Get<half>();
            AscendC::DataCopy(values, x_f16[row * dim], dim);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(x, values, AscendC::RoundMode::CAST_NONE, dim);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            AscendC::DataCopy(x, x_f32[row * dim], dim);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::Gather(rot, x, indices, 0, dim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(x, x, cos, dim);
        AscendC::Mul(rot, rot, signs, dim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(rot, rot, sin, dim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(x, x, rot, dim);
        if (fp16) {
            auto values = half_buf.Get<half>();
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(values, x, AscendC::RoundMode::CAST_NONE, dim);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(y_f16[row * dim], values, dim);
        } else {
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(y_f32[row * dim], x, dim);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

class quant_310p_kernel {
public:
    __aicore__ inline quant_310p_kernel() {}

    __aicore__ inline void init(GM_ADDR weight, GM_ADDR input, GM_ADDR ids, GM_ADDR output, GM_ADDR tiling) {
        const __gm__ cann_quant_tiling * params = (const __gm__ cann_quant_tiling *) tiling;
        p.k = params->k;
        p.n = params->n;
        p.batches = params->batches;
        p.tokens = params->tokens;
        p.input_rows = params->input_rows;
        p.weight_batches_2 = params->weight_batches_2;
        p.input_batches_2 = params->input_batches_2;
        p.broadcast_2 = params->broadcast_2;
        p.broadcast_3 = params->broadcast_3;
        p.index_stride_1 = params->index_stride_1;
        p.index_stride_2 = params->index_stride_2;
        p.weight_stride = params->weight_stride;
        p.scale_offset = params->scale_offset;
        p.bits = params->bits;
        p.op = params->op;
        p.input_half = params->input_half;

        qs_gm.SetGlobalBuffer((__gm__ uint8_t *) weight);
        scales_gm.SetGlobalBuffer((__gm__ half *) weight);
        ids_gm.SetGlobalBuffer((__gm__ int32_t *) ids);
        input_gm.SetGlobalBuffer((__gm__ float *) input);
        input_half_gm.SetGlobalBuffer((__gm__ half *) input);
        output_gm.SetGlobalBuffer((__gm__ float *) output);

        pipe.InitBuffer(qs_queue, 1, TILE);
        pipe.InitBuffer(scales_queue, 1, TILE / QK * sizeof(half));
        pipe.InitBuffer(output_queue, 1, TILE * sizeof(float));
        pipe.InitBuffer(half_values, TILE * sizeof(half));
        pipe.InitBuffer(weights, TILE * sizeof(float));
        pipe.InitBuffer(scales, TILE / QK * sizeof(float));
        pipe.InitBuffer(scales_expanded, TILE * sizeof(float));
        pipe.InitBuffer(scale_offsets, TILE * sizeof(uint32_t));

        auto offsets = scale_offsets.Get<uint32_t>();
        for (int32_t i = 0; i < TILE; ++i) {
            offsets.SetValue(i, (i / QK) * sizeof(float));
        }
        if (p.op != CANN_QUANT_GET_ROWS) {
            pipe.InitBuffer(input_queue, 1, TOKENS * TILE * sizeof(float));
            pipe.InitBuffer(input_values, TOKENS * TILE * sizeof(float));
            pipe.InitBuffer(product, TILE * sizeof(float));
            pipe.InitBuffer(reduce_work, TILE * sizeof(float));
            pipe.InitBuffer(reduced, 32);
            pipe.InitBuffer(sums, TOKENS * ROWS * sizeof(float));
        }
        wait<AscendC::HardEvent::S_V>();
    }

    __aicore__ inline void process() {
        if (p.op == CANN_QUANT_GET_ROWS) {
            const int64_t tiles = (p.k + TILE - 1) / TILE;
            for (int64_t task = AscendC::GetBlockIdx(); task < p.batches * p.tokens * tiles;
                    task += AscendC::GetBlockNum()) {
                const int64_t row = task / tiles;
                const int64_t batch = row / p.tokens;
                const int64_t k = (task % tiles) * TILE;
                const int32_t count = min(TILE, p.k - k);
                const int64_t idx = (batch / p.weight_batches_2) * p.index_stride_2 +
                                    (batch % p.weight_batches_2) * p.index_stride_1 + row % p.tokens;
                const int32_t id = ids_gm.GetValue(idx);
                auto out = output_queue.AllocTensor<float>();
                if (id >= 0 && id < p.n) {
                    dequantize(batch * p.n + id, k, count, out);
                } else {
                    AscendC::Duplicate(out, 0.0f, count);
                }
                store(out, row * p.k + k, count);
            }
            return;
        }

        const bool indexed = p.op == CANN_QUANT_MUL_MAT_ID;
        const int32_t tokens_per_tile = indexed ? 1 : TOKENS;
        const int64_t row_tiles = (p.n + ROWS - 1) / ROWS;
        const int64_t token_tiles = (p.tokens + tokens_per_tile - 1) / tokens_per_tile;
        for (int64_t task = AscendC::GetBlockIdx(); task < p.batches * token_tiles * row_tiles;
                task += AscendC::GetBlockNum()) {
            const int64_t batch = task / row_tiles / token_tiles;
            const int64_t token = (task / row_tiles % token_tiles) * tokens_per_tile;
            const int64_t row = (task % row_tiles) * ROWS;
            const int32_t rows = min(ROWS, p.n - row);
            const int32_t tokens = min(tokens_per_tile, p.tokens - token);
            int64_t matrix;
            int64_t input_row;
            if (indexed) {
                matrix = ids_gm.GetValue(batch * p.index_stride_1 + token);
                input_row = batch * p.input_rows + token % p.input_rows;
            } else {
                matrix = (batch / p.input_batches_2 / p.broadcast_3) * p.weight_batches_2 +
                         (batch % p.input_batches_2 / p.broadcast_2);
                input_row = batch * p.tokens + token;
            }
            matmul(matrix, input_row, (batch * p.tokens + token) * p.n + row, row, rows, tokens);
        }
    }

private:
    template<AscendC::HardEvent event>
    __aicore__ inline void wait() {
        const int32_t id = static_cast<int32_t>(pipe.FetchEventID(event));
        AscendC::SetFlag<event>(id);
        AscendC::WaitFlag<event>(id);
    }

    __aicore__ inline int32_t min(int32_t a, int64_t b) {
        return b < a ? (int32_t) b : a;
    }

    __aicore__ inline void store(AscendC::LocalTensor<float> out, int64_t offset, int32_t count) {
        output_queue.EnQue(out);
        out = output_queue.DeQue<float>();
        AscendC::DataCopy(output_gm[offset], out, count);
        output_queue.FreeTensor(out);
    }

    __aicore__ inline void dequantize(int64_t row, int64_t k, int32_t count, AscendC::LocalTensor<float> out) {
        const int64_t row_offset = row * p.weight_stride;
        const bool q4 = p.bits == 4;
        const int32_t bytes = q4 ? count / 2 : count;
        const int32_t copy_bytes = (bytes + 31) & ~31;
        const int32_t scale_count = (count / QK + 15) & ~15;
        auto qs = qs_queue.AllocTensor<uint8_t>();
        auto d = scales_queue.AllocTensor<half>();
        AscendC::DataCopy(qs, qs_gm[row_offset + (q4 ? k / 2 : k)], copy_bytes);
        AscendC::DataCopy(d, scales_gm[(row_offset + p.scale_offset) / sizeof(half) + k / QK], scale_count);
        qs_queue.EnQue(qs);
        scales_queue.EnQue(d);
        qs = qs_queue.DeQue<uint8_t>();
        d = scales_queue.DeQue<half>();

        auto values = half_values.Get<half>();
        if (q4) {
            wait<AscendC::HardEvent::V_S>();
            for (int32_t i = 0; i < bytes; ++i) {
                const uint8_t packed = qs.GetValue(i);
                const int32_t col = i + (i / (QK / 2)) * (QK / 2);
                out.SetValue(col, float(int32_t(packed & 15) - 8));
                out.SetValue(col + QK / 2, float(int32_t(packed >> 4) - 8));
            }
            wait<AscendC::HardEvent::S_V>();
        } else {
            AscendC::Cast(values, qs.ReinterpretCast<int8_t>(), AscendC::RoundMode::CAST_NONE, count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(out, values, AscendC::RoundMode::CAST_NONE, count);
        }
        auto scale_f32 = scales.Get<float>();
        AscendC::Cast(scale_f32, d, AscendC::RoundMode::CAST_NONE, scale_count);
        AscendC::PipeBarrier<PIPE_V>();
        auto expanded = scales_expanded.Get<float>();
        AscendC::Gather(expanded, scale_f32, scale_offsets.Get<uint32_t>(), 0, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(out, out, expanded, count);
        AscendC::PipeBarrier<PIPE_V>();
        scales_queue.FreeTensor(d);
        qs_queue.FreeTensor(qs);
    }

    __aicore__ inline void matmul(int64_t matrix, int64_t input_row, int64_t output_offset, int64_t row,
                                  int32_t rows, int32_t tokens) {
        auto acc = sums.Get<float>();
        AscendC::Duplicate(acc, 0.0f, tokens * ROWS);
        wait<AscendC::HardEvent::V_S>();
        const int64_t matrices = p.op == CANN_QUANT_MUL_MAT_ID ? p.weight_batches_2 :
                                 (p.batches / p.broadcast_2 / p.broadcast_3);
        if (matrix >= 0 && matrix < matrices) {
            for (int64_t k = 0; k < p.k; k += TILE) {
                const int32_t count = min(TILE, p.k - k);
                auto x = input_values.Get<float>();
                auto local = input_queue.AllocTensor<float>();
                if (p.input_half) {
                    auto local_half = local.ReinterpretCast<half>();
                    for (int32_t t = 0; t < tokens; ++t) {
                        AscendC::DataCopy(local_half[t * TILE], input_half_gm[(input_row + t) * p.k + k], count);
                    }
                    input_queue.EnQue(local);
                    local = input_queue.DeQue<float>();
                    local_half = local.ReinterpretCast<half>();
                    for (int32_t t = 0; t < tokens; ++t) {
                        AscendC::Cast(x[t * TILE], local_half[t * TILE], AscendC::RoundMode::CAST_NONE, count);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    for (int32_t t = 0; t < tokens; ++t) {
                        AscendC::DataCopy(local[t * TILE], input_gm[(input_row + t) * p.k + k], count);
                    }
                    input_queue.EnQue(local);
                    local = input_queue.DeQue<float>();
                    x = local;
                }

                auto weight = weights.Get<float>();
                auto prod = product.Get<float>();
                auto work = reduce_work.Get<float>();
                auto sum = reduced.Get<float>();
                for (int32_t r = 0; r < rows; ++r) {
                    dequantize(matrix * p.n + row + r, k, count, weight);
                    for (int32_t t = 0; t < tokens; ++t) {
                        AscendC::Mul(prod, x[t * TILE], weight, count);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::ReduceSum(sum, prod, work, count);
                        wait<AscendC::HardEvent::V_S>();
                        const int32_t i = t * ROWS + r;
                        acc.SetValue(i, acc.GetValue(i) + sum.GetValue(0));
                    }
                }
                input_queue.FreeTensor(local);
            }
        }

        auto out = output_queue.AllocTensor<float>();
        for (int32_t t = 0; t < tokens; ++t) {
            for (int32_t r = 0; r < rows; ++r) {
                out.SetValue(t * ROWS + r, acc.GetValue(t * ROWS + r));
            }
        }
        wait<AscendC::HardEvent::S_MTE3>();
        output_queue.EnQue(out);
        out = output_queue.DeQue<float>();
        for (int32_t t = 0; t < tokens; ++t) {
            AscendC::DataCopy(output_gm[output_offset + t * p.n], out[t * ROWS], rows);
        }
        output_queue.FreeTensor(out);
    }

    cann_quant_tiling p;
    AscendC::TPipe pipe;
    AscendC::GlobalTensor<uint8_t> qs_gm;
    AscendC::GlobalTensor<half> scales_gm, input_half_gm;
    AscendC::GlobalTensor<int32_t> ids_gm;
    AscendC::GlobalTensor<float> input_gm, output_gm;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> qs_queue, scales_queue, input_queue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> output_queue;
    AscendC::TBuf<AscendC::TPosition::VECCALC> half_values, weights, scales, scales_expanded, scale_offsets;
    AscendC::TBuf<AscendC::TPosition::VECCALC> input_values, product, reduce_work, reduced, sums;
};

} // namespace

extern "C" __global__ __aicore__ void quant_310p(GM_ADDR weight, GM_ADDR input, GM_ADDR ids, GM_ADDR output, GM_ADDR tiling) {
    const __gm__ cann_quant_tiling * params = (const __gm__ cann_quant_tiling *) tiling;
    if (params->op == CANN_QUANT_ROPE) {
        rope_310p(weight, input, ids, output, params);
        return;
    }
    if (params->op == CANN_QUANT_WEIGHT_ONLY_ACTIVATE) {
        quant_310p_weight_only_activate(input, output, tiling);
        return;
    }
    if (params->op == CANN_QUANT_WEIGHT_ONLY || params->op == CANN_QUANT_WEIGHT_ONLY_DEQUANTIZE) {
        quant_310p_weight_only_kernel op;
        op.run(weight, input, output, tiling);
        return;
    }
    quant_310p_kernel op;
    op.init(weight, input, ids, output, tiling);
    op.process();
}
