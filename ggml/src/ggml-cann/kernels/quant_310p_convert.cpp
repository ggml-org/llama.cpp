#include "../quant-310p-layout.h"
#include "kernel_operator.h"

namespace {

constexpr int32_t TILE = 4096;
constexpr int32_t SCALE_STRIDE = 8;
constexpr int32_t MAX_CACHED_K = 16384;

class quant_310p_convert_kernel {
public:
    __aicore__ inline quant_310p_convert_kernel() {}

    __aicore__ inline void init(GM_ADDR input, GM_ADDR scale, GM_ADDR output, GM_ADDR tiling) {
        const __gm__ cann_quant_tiling * p = (const __gm__ cann_quant_tiling *) tiling;
        k = p->k;
        n = p->n;
        cube_cols = p->cube_cols;
        output_row_stride = p->op == CANN_QUANT_CUBE_RESCALE ? p->output_row_stride : 0;
        rows = p->tokens;
        input_half = p->input_half;
        activate = p->op == CANN_QUANT_CUBE_ACTIVATE;
        cache_row = activate && k <= MAX_CACHED_K;
        in_f16.SetGlobalBuffer((__gm__ half *) input);
        in_f32.SetGlobalBuffer((__gm__ float *) input);
        scales.SetGlobalBuffer((__gm__ float *) scale);
        out_q8.SetGlobalBuffer((__gm__ int8_t *) output);
        out_f32.SetGlobalBuffer((__gm__ float *) output);
        pipe.InitBuffer(in_queue, 1, TILE * sizeof(float));
        pipe.InitBuffer(out_queue, 1, TILE * sizeof(float));
        pipe.InitBuffer(values, TILE * sizeof(float));
        pipe.InitBuffer(aux, TILE * sizeof(float));
        pipe.InitBuffer(work, TILE * sizeof(float));
        pipe.InitBuffer(result, 32);
        if (cache_row) {
            pipe.InitBuffer(row_values, k * sizeof(float));
        }
    }

    __aicore__ inline void process() {
        if (!activate && rows < 8) {
            const int64_t tiles = (n + cann_quant_tile_k - 1) / cann_quant_tile_k;
            for (int64_t task = AscendC::GetBlockIdx(); task < rows * tiles; task += AscendC::GetBlockNum()) {
                const int64_t row = task / tiles;
                rescale(row, (task % tiles) * cann_quant_tile_k, cann_quant_tile_k,
                        scales.GetValue(row * SCALE_STRIDE));
            }
            return;
        }
        for (int64_t row = AscendC::GetBlockIdx(); row < rows; row += AscendC::GetBlockNum()) {
            if (activate) {
                quantize(row);
            } else {
                const float d = scales.GetValue(row * SCALE_STRIDE);
                for (int64_t col = 0; col < n; col += TILE) {
                    rescale(row, col, TILE, d);
                }
            }
        }
    }

private:
    __aicore__ inline int32_t tile_size(int64_t remaining) {
        return remaining < TILE ? (int32_t) remaining : TILE;
    }

    __aicore__ inline void load_f16(int64_t offset, int32_t count, AscendC::LocalTensor<float> x) {
        auto local = in_queue.AllocTensor<half>();
        AscendC::DataCopy(local, in_f16[offset], count);
        in_queue.EnQue(local);
        local = in_queue.DeQue<half>();
        AscendC::Cast(x, local, AscendC::RoundMode::CAST_NONE, count);
        AscendC::PipeBarrier<PIPE_V>();
        in_queue.FreeTensor(local);
    }

    __aicore__ inline void load_f32(int64_t offset, int32_t count, AscendC::LocalTensor<float> x) {
        auto local = in_queue.AllocTensor<float>();
        AscendC::DataCopy(local, in_f32[offset], count);
        in_queue.EnQue(local);
        local = in_queue.DeQue<float>();
        AscendC::Adds(x, local, 0.0f, count);
        AscendC::PipeBarrier<PIPE_V>();
        in_queue.FreeTensor(local);
    }

    __aicore__ inline void load_act(int64_t offset, int32_t count, AscendC::LocalTensor<float> x) {
        if (input_half) {
            load_f16(offset, count, x);
        } else {
            load_f32(offset, count, x);
        }
    }

    __aicore__ inline void quantize(int64_t row) {
        auto x = cache_row ? row_values.Get<float>() : values.Get<float>();
        auto a = aux.Get<float>();
        auto max = result.Get<float>();
        const int32_t event = static_cast<int32_t>(pipe.FetchEventID(AscendC::HardEvent::V_S));
        float amax = 0.0f;
        for (int64_t i = 0; i < k; i += TILE) {
            const int32_t count = tile_size(k - i);
            auto tile = x[cache_row ? i : 0];
            load_act(row * k + i, count, tile);
            AscendC::Abs(a, tile, count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceMax(max, a, work.Get<float>(), count);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(event);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(event);
            const float local_max = max.GetValue(0);
            amax = amax < local_max ? local_max : amax;
        }
        const float d = amax / 127.0f;
        const float inv = d > 0.0f ? 1.0f / d : 0.0f;
        auto out_scale = out_queue.AllocTensor<float>();
        AscendC::Duplicate(out_scale, d * cann_quant_cube_scale, SCALE_STRIDE);
        out_queue.EnQue(out_scale);
        out_scale = out_queue.DeQue<float>();
        AscendC::DataCopy(scales[row * SCALE_STRIDE], out_scale, SCALE_STRIDE);
        out_queue.FreeTensor(out_scale);

        for (int64_t i = 0; i < k; i += TILE) {
            const int32_t count = tile_size(k - i);
            auto tile = x[cache_row ? i : 0];
            if (!cache_row) {
                load_act(row * k + i, count, tile);
            }
            auto h = work.Get<half>();
            auto out = out_queue.AllocTensor<int8_t>();
            AscendC::Muls(a, tile, inv, count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(h, a, AscendC::RoundMode::CAST_NONE, count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(out, h, AscendC::RoundMode::CAST_ROUND, count);
            out_queue.EnQue(out);
            out = out_queue.DeQue<int8_t>();
            AscendC::DataCopy(out_q8[row * k + i], out, count);
            out_queue.FreeTensor(out);
        }
    }

    __aicore__ inline void rescale(int64_t row, int64_t col, int32_t tile, float d) {
        auto x = values.Get<float>();
        const int32_t count = n - col < tile ? n - col : tile;
        const int64_t offset = row * output_row_stride + col;
        load_f16(row * cube_cols + col, count, x);
        auto out = out_queue.AllocTensor<float>();
        AscendC::Muls(out, x, d, count);
        out_queue.EnQue(out);
        out = out_queue.DeQue<float>();
        AscendC::DataCopy(out_f32[offset], out, count);
        out_queue.FreeTensor(out);
    }

    int64_t k, n, rows, cube_cols, output_row_stride;
    bool input_half, activate, cache_row;
    AscendC::TPipe pipe;
    AscendC::GlobalTensor<half> in_f16;
    AscendC::GlobalTensor<float> in_f32, scales, out_f32;
    AscendC::GlobalTensor<int8_t> out_q8;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> in_queue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> out_queue;
    AscendC::TBuf<AscendC::TPosition::VECCALC> values, aux, work, result, row_values;
};

} // namespace

extern "C" __global__ __aicore__ void quant_310p_convert(GM_ADDR input, GM_ADDR scale, GM_ADDR output, GM_ADDR tiling) {
    quant_310p_convert_kernel op;
    op.init(input, scale, output, tiling);
    op.process();
}
