#pragma once

namespace {

__aicore__ inline void quant_310p_weight_only_activate(GM_ADDR input, GM_ADDR output, GM_ADDR tiling) {
    constexpr int32_t tile = cann_quant_tile_k;
    constexpr int32_t fractal = 16;
    const __gm__ cann_quant_tiling * p = (const __gm__ cann_quant_tiling *) tiling;
    const int64_t k = p->k;
    const int64_t m = p->tokens;
    const int64_t padded = (m + fractal - 1) / fractal * fractal;
    const int64_t tiles = (k + tile - 1) / tile;
    const bool input_half = p->input_half;
    AscendC::GlobalTensor<half> src16, dst;
    AscendC::GlobalTensor<float> src32;
    src16.SetGlobalBuffer((__gm__ half *) input);
    src32.SetGlobalBuffer((__gm__ float *) input);
    dst.SetGlobalBuffer((__gm__ half *) output);
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> in;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> out;
    pipe.InitBuffer(in, 1, tile * sizeof(float));
    pipe.InitBuffer(out, 1, tile * sizeof(half));
    for (int64_t i = AscendC::GetBlockIdx(); i < padded * tiles; i += AscendC::GetBlockNum()) {
        const int64_t row = i / tiles;
        const int64_t col = i % tiles * tile;
        const int32_t width = k - col < tile ? k - col : tile;
        auto y = out.AllocTensor<half>();
        if (row >= m) {
            AscendC::Duplicate(y, half(0), width);
        } else if (input_half) {
            auto x = in.AllocTensor<half>();
            AscendC::DataCopy(x, src16[row * k + col], width);
            in.EnQue(x);
            x = in.DeQue<half>();
            AscendC::Adds(y, x, half(0), width);
            in.FreeTensor(x);
        } else {
            auto x = in.AllocTensor<float>();
            AscendC::DataCopy(x, src32[row * k + col], width);
            in.EnQue(x);
            x = in.DeQue<float>();
            AscendC::Cast(y, x, AscendC::RoundMode::CAST_NONE, width);
            in.FreeTensor(x);
        }
        out.EnQue(y);
        y = out.DeQue<half>();
        const AscendC::DataCopyParams copy(width / fractal, 1, 0, fractal - 1);
        AscendC::DataCopy(dst[(row / fractal * k + col + row % fractal) * fractal], y, copy);
        out.FreeTensor(y);
    }
}

class quant_310p_weight_only_kernel {
    static constexpr int32_t fractal = 16;

public:
    __aicore__ inline quant_310p_weight_only_kernel() {}

    __aicore__ inline void run(GM_ADDR weight, GM_ADDR input, GM_ADDR output, GM_ADDR tiling) {
        const __gm__ cann_quant_tiling * p = (const __gm__ cann_quant_tiling *) tiling;
        k = p->k;
        n = p->n;
        const int64_t m = p->tokens;
        activate_packed = m != 1;
        const bool cache_activation = m == 1 && k <= cann_quant_wo_decode_cache_k;
        per_channel = p->weight_only_channel;
        n_tile = p->weight_tile;
        const int32_t m_tile = n_tile == cann_quant_wo_q8_wide_cols ? cann_quant_wo_q8_rows : cann_quant_wo_rows;
        packed_stride = k + k / fractal * sizeof(half);
        const int64_t n_tiles = (n + n_tile - 1) / n_tile;
        const int64_t m_tiles = (m + m_tile - 1) / m_tile;
        auto * packed = (__gm__ int8_t *) weight + n * p->weight_stride;
        quant.SetGlobalBuffer(packed);
        scale.SetGlobalBuffer((__gm__ half *) packed);
        act.SetGlobalBuffer((__gm__ half *) input);
        dst.SetGlobalBuffer((__gm__ float *) output);

        if (p->op == CANN_QUANT_WEIGHT_ONLY_DEQUANTIZE) {
            unpack_nz(output, n_tiles);
            return;
        }
        const int32_t padded_m_limit = m >= m_tile ? m_tile : (m + fractal - 1) / fractal * fractal;
        const int32_t max_depth = cann_quant_wo_weight_tile_elements / n_tile;
        const int32_t activation_depth = padded_m_limit <= 64 ? 512 : padded_m_limit <= 128 ? 256 : 128;
        const int32_t k_tile = max_depth < activation_depth ? max_depth : activation_depth;
        pipe.InitBuffer(a1, padded_m_limit * (cache_activation ? k : k_tile) * sizeof(half));
        pipe.InitBuffer(a2, padded_m_limit * k_tile * sizeof(half));
        pipe.InitBuffer(b1, n_tile * k_tile * sizeof(half));
        pipe.InitBuffer(b2, n_tile * k_tile * sizeof(half));
        pipe.InitBuffer(c1, padded_m_limit * n_tile * sizeof(float));
        pipe.InitBuffer(c2, padded_m_limit * n_tile * sizeof(float));
        init_weight_buffers(k_tile, cache_activation && !p->input_half ? k * sizeof(half) : 0);

        if (cache_activation) {
            cache_decode_input(input, p->input_half);
            decode(n_tiles, k_tile);
            return;
        }

        for (int64_t task = AscendC::GetBlockIdx(); task < m_tiles * n_tiles; task += AscendC::GetBlockNum()) {
            const int64_t row = (task / n_tiles) * m_tile;
            const int64_t col = (task % n_tiles) * n_tile;
            const int32_t height = m - row < m_tile ? m - row : m_tile;
            const int32_t width = n - col < n_tile ? n - col : n_tile;
            const int32_t padded_m = (height + fractal - 1) / fractal * fractal;
            for (int64_t inner = 0; inner < k; inner += k_tile) {
                const int32_t depth = k - inner < k_tile ? k - inner : k_tile;
                copy_activation(row, inner, padded_m, depth);
                copy_weight(col, inner, width, depth, padded_m);
                multiply(padded_m, width, depth, inner == 0);
            }
            sync();
            store_output(row, col, height, padded_m, width);
        }
    }

private:
    __aicore__ inline void sync() { AscendC::PipeBarrier<PIPE_ALL>(); }

    __aicore__ inline void cache_decode_input(GM_ADDR input, bool is_half) {
        const AscendC::DataCopyParams copy(k / fractal, 1, 0, fractal - 1);
        if (is_half) {
            AscendC::DataCopy(a1.Get<half>(), act, copy);
        } else {
            AscendC::GlobalTensor<float> source;
            source.SetGlobalBuffer((__gm__ float *) input);
            auto raw = w.Get<float>();
            auto fp16 = ds.Get<half>();
            AscendC::DataCopy(raw, source, k);
            sync();
            AscendC::Cast(fp16, raw, AscendC::RoundMode::CAST_NONE, k);
            sync();
            AscendC::DataCopy(a1.Get<half>(), fp16, copy);
        }
        sync();
    }

    template<AscendC::HardEvent event>
    __aicore__ inline void depend() {
        const int32_t id = static_cast<int32_t>(pipe.FetchEventID(event));
        AscendC::SetFlag<event>(id);
        AscendC::WaitFlag<event>(id);
    }

    __aicore__ inline void decode(int64_t n_tiles, int32_t k_tile) {
        using AscendC::HardEvent;
        const int32_t q_free = static_cast<int32_t>(pipe.FetchEventID(HardEvent::V_MTE2));
        const int32_t w_free = static_cast<int32_t>(pipe.FetchEventID(HardEvent::MTE3_V));
        const int32_t b1_free = static_cast<int32_t>(pipe.FetchEventID(HardEvent::MTE1_MTE3));
        const int32_t l0_free = static_cast<int32_t>(pipe.FetchEventID(HardEvent::M_MTE1));

        for (int64_t task = AscendC::GetBlockIdx(); task < n_tiles; task += AscendC::GetBlockNum()) {
            const int64_t col = task * n_tile;
            const int32_t width = n - col < n_tile ? n - col : n_tile;
            for (int64_t inner = 0; inner < k; inner += k_tile) {
                const int32_t depth = k - inner < k_tile ? k - inner : k_tile;
                const bool first = inner == 0;
                const bool next = inner + depth < k;
                if (!first) {
                    AscendC::WaitFlag<HardEvent::V_MTE2>(q_free);
                }
                copy_packed(col, inner, width, depth, !per_channel);
                depend<HardEvent::MTE2_V>();
                if (!first) {
                    AscendC::WaitFlag<HardEvent::MTE3_V>(w_free);
                }
                dequantize(width * depth, !per_channel);
                if (next) {
                    AscendC::SetFlag<HardEvent::V_MTE2>(q_free);
                }
                depend<HardEvent::V_MTE3>();
                if (!first) {
                    AscendC::WaitFlag<HardEvent::MTE1_MTE3>(b1_free);
                    AscendC::WaitFlag<HardEvent::M_MTE1>(l0_free);
                }
                AscendC::DataCopy(b1.Get<half>(), w.Get<half>(), width * depth);
                if (next) {
                    AscendC::SetFlag<HardEvent::MTE3_V>(w_free);
                }
                load_activation(fractal, depth, inner * fractal);
                depend<HardEvent::MTE3_MTE1>();
                load_weight(width * depth);
                if (next) {
                    AscendC::SetFlag<HardEvent::MTE1_MTE3>(b1_free);
                }
                depend<HardEvent::MTE1_M>();
                multiply(fractal, width, depth, first);
                if (next) {
                    AscendC::SetFlag<HardEvent::M_MTE1>(l0_free);
                }
            }
            sync();
            store_output(0, col, 1, fractal, width);
        }
    }

    __aicore__ inline void multiply(int32_t height, int32_t width, int32_t depth, bool initialize) {
        AscendC::MmadParams mm;
        mm.m = height;
        mm.n = width;
        mm.k = depth;
        mm.cmatrixInitVal = initialize;
        AscendC::Mmad(c1.Get<float>(), a2.Get<half>(), b2.Get<half>(), mm);
    }

    __aicore__ inline void init_weight_buffers(int32_t depth, int32_t activation_bytes = 0) {
        pipe.InitBuffer(q, n_tile * depth);
        pipe.InitBuffer(s, n_tile * (per_channel ? 1 : depth / fractal) * sizeof(half));
        pipe.InitBuffer(w, n_tile * depth * sizeof(half));
        // The 310P Brcb implementation preserves a trailing 128-element region.
        const int32_t scale_bytes = per_channel ? n_tile * sizeof(float) : (n_tile * depth + 128) * sizeof(half);
        pipe.InitBuffer(ds, activation_bytes > scale_bytes ? activation_bytes : scale_bytes);
    }

    __aicore__ inline void copy_packed(int64_t col, int64_t inner, int32_t width, int32_t depth, bool with_scales) {
        const int32_t total = width * depth;
        const int64_t offset = col * packed_stride;
        AscendC::DataCopy(q.Get<int8_t>(), quant[offset + inner * width], total);
        if (with_scales) {
            AscendC::DataCopy(s.Get<half>(), scale[(offset + width * k) / sizeof(half) + inner / fractal * width],
                             total / fractal);
        }
    }

    __aicore__ inline void dequantize(int32_t total, bool with_scales) {
        auto weights = w.Get<half>();
        AscendC::Cast(weights, q.Get<int8_t>(), AscendC::RoundMode::CAST_NONE, total);
        if (with_scales) {
            auto factors = ds.Get<half>();
            constexpr int32_t repeat_elements = fractal * 8;
            constexpr int32_t batch_elements = 128 * repeat_elements;
            for (int32_t i = 0; i < total; i += batch_elements) {
                const int32_t count = total - i < batch_elements ? total - i : batch_elements;
                AscendC::Brcb(factors[i], s.Get<half>()[i / fractal], count / repeat_elements, { 1, 8 });
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(weights, weights, factors, total);
        }
    }

    __aicore__ inline void unpack_nz(GM_ADDR output, int64_t n_tiles) {
        using AscendC::HardEvent;
        const int32_t tile = cann_quant_wo_weight_tile_elements / n_tile;
        const int64_t k_tiles = (k + tile - 1) / tile;
        const int64_t tasks = n_tiles * k_tiles;
        const int64_t first = AscendC::GetBlockIdx();
        const int64_t step = AscendC::GetBlockNum();
        const bool pipeline = n_tile > cann_quant_wo_cols;
        const int32_t q_free = pipeline ? static_cast<int32_t>(pipe.FetchEventID(HardEvent::V_MTE2)) : 0;
        const int32_t w_free = pipeline ? static_cast<int32_t>(pipe.FetchEventID(HardEvent::MTE3_V)) : 0;
        AscendC::GlobalTensor<half> out;
        AscendC::GlobalTensor<float> out_scale;
        out.SetGlobalBuffer((__gm__ half *) output);
        out_scale.SetGlobalBuffer((__gm__ float *) ((__gm__ half *) output + n * k));
        init_weight_buffers(tile);
        for (int64_t task = first; task < tasks; task += step) {
            const int64_t inner = task % k_tiles * tile;
            const int64_t col = task / k_tiles * n_tile;
            const int32_t width = n - col < n_tile ? n - col : n_tile;
            const int32_t depth = k - inner < tile ? k - inner : tile;
            const bool next = task + step < tasks;
            if (pipeline && task != first) {
                AscendC::WaitFlag<HardEvent::V_MTE2>(q_free);
            }
            copy_packed(col, inner, width, depth, !per_channel);
            const bool store_scale = per_channel && inner == 0;
            if (store_scale) {
                AscendC::DataCopy(s.Get<half>(), scale[(col * packed_stride + width * k) / sizeof(half)], width);
            }
            if (pipeline) {
                depend<HardEvent::MTE2_V>();
                if (task != first) {
                    AscendC::WaitFlag<HardEvent::MTE3_V>(w_free);
                }
            } else {
                sync();
            }
            dequantize(width * depth, !per_channel);
            if (per_channel) {
                AscendC::PipeBarrier<PIPE_V>();
                auto values = w.Get<half>();
                AscendC::Muls(values, values, half(1.0f / cann_quant_wo_nz_scale), width * depth);
            }
            if (store_scale) {
                auto factors = ds.Get<float>();
                AscendC::Cast(factors, s.Get<half>(), AscendC::RoundMode::CAST_NONE, width);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(factors, factors, cann_quant_wo_nz_scale, width);
            }
            if (pipeline) {
                if (next) {
                    AscendC::SetFlag<HardEvent::V_MTE2>(q_free);
                }
                depend<HardEvent::V_MTE3>();
            } else {
                sync();
            }
            const AscendC::DataCopyParams store(depth / fractal, width, 0, n - width);
            AscendC::DataCopy(out[inner * n + col * fractal], w.Get<half>(), store);
            if (store_scale) {
                AscendC::DataCopy(out_scale[col], ds.Get<float>(), width);
            }
            if (pipeline && next) {
                AscendC::SetFlag<HardEvent::MTE3_V>(w_free);
            } else {
                sync();
            }
        }
    }

    __aicore__ inline void copy_activation(int64_t row, int64_t inner, int32_t padded_m, int32_t depth) {
        auto l1 = a1.Get<half>();
        if (!activate_packed) {
            const AscendC::DataCopyParams copy(depth / fractal, 1, 0, padded_m - 1);
            AscendC::DataCopy(l1, act[inner], copy);
        } else {
            const AscendC::DataCopyParams copy(padded_m / fractal, depth, k - depth, 0);
            AscendC::DataCopy(l1, act[row * k + inner * fractal], copy);
        }
    }

    __aicore__ inline void load_activation(int32_t padded_m, int32_t depth, int64_t offset = 0) {
        auto l1 = a1.Get<half>()[offset];
        auto l0 = a2.Get<half>();
        AscendC::LoadData2DParams load;
        load.repeatTimes = depth * padded_m / (fractal * fractal);
        load.srcStride = 1;
        load.ifTranspose = false;
        AscendC::LoadData(l0, l1, load);
    }

    __aicore__ inline void copy_weight(int64_t col, int64_t inner, int32_t width, int32_t depth, int32_t padded_m) {
        const int32_t total = width * depth;
        copy_packed(col, inner, width, depth, !per_channel);
        sync();
        load_activation(padded_m, depth);
        dequantize(total, !per_channel);
        sync();
        AscendC::DataCopy(b1.Get<half>(), w.Get<half>(), total);
        sync();
        load_weight(total);
        sync();
    }

    __aicore__ inline void load_weight(int32_t total) {
        AscendC::LoadData2DParams load;
        load.repeatTimes = total / (fractal * fractal);
        load.srcStride = 1;
        load.ifTranspose = false;
        AscendC::LoadData(b2.Get<half>(), b1.Get<half>(), load);
    }

    __aicore__ inline void store_output(int64_t row, int64_t col, int32_t height, int32_t padded_m, int32_t width) {
        auto result = c2.Get<float>();
        const bool vector_output = height == 1 && n_tile > cann_quant_wo_cols;
        const AscendC::DataCopyParams copy(1, vector_output ? width / fractal : padded_m * width / (fractal * fractal),
                                          0, 0);
        AscendC::DataCopyEnhancedParams format;
        format.blockMode = vector_output ? AscendC::BlockMode::BLOCK_MODE_VECTOR : AscendC::BlockMode::BLOCK_MODE_MATRIX;
        AscendC::DataCopy(result, c1.Get<float>(), copy, format);
        if (per_channel) {
            auto raw = s.Get<half>();
            auto factors = ds.Get<float>();
            AscendC::DataCopy(raw, scale[(col * packed_stride + width * k) / sizeof(half)], width);
            sync();
            AscendC::Cast(factors, raw, AscendC::RoundMode::CAST_NONE, width);
            AscendC::PipeBarrier<PIPE_V>();
            if (vector_output) {
                AscendC::Mul(result, result, factors, width);
            } else {
                const AscendC::BinaryRepeatParams broadcast(1, 1, 1, 2, 2, 0);
                for (int32_t i = 0; i < width / fractal; ++i) {
                    for (int32_t j = 0; j < height; j += 128) {
                        const int32_t count = height - j < 128 ? height - j : 128;
                        auto values = result[(i * padded_m + j) * fractal];
                        AscendC::Mul(values, values, factors[i * fractal], fractal, count, broadcast);
                    }
                }
            }
        }
        sync();
        if (vector_output) {
            AscendC::DataCopy(dst[row * n + col], result, width);
        } else {
            for (int32_t i = 0; i < width / fractal; ++i) {
                AscendC::DataCopy(dst[row * n + col + i * fractal], result[i * padded_m * fractal],
                                 { uint16_t(height), 2, 0, uint16_t((n - fractal) / 8) });
            }
        }
        sync();
    }

    int64_t k, n, packed_stride;
    int32_t n_tile;
    bool activate_packed, per_channel;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> a1;
    AscendC::TBuf<AscendC::TPosition::A2> a2;
    AscendC::TBuf<AscendC::TPosition::B1> b1;
    AscendC::TBuf<AscendC::TPosition::B2> b2;
    AscendC::TBuf<AscendC::TPosition::CO1> c1;
    AscendC::TBuf<AscendC::TPosition::CO2> c2;
    AscendC::TBuf<AscendC::TPosition::VECCALC> q, s, w, ds;
    AscendC::GlobalTensor<int8_t> quant;
    AscendC::GlobalTensor<half> scale, act;
    AscendC::GlobalTensor<float> dst;
};

} // namespace
