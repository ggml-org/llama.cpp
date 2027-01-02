#pragma once

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

// One instance per layer, stream and KV head. The caller owns the original F16 cache.
struct sparse_index {
    static constexpr int block_size = 32;
    static constexpr int dim = 128;

    struct block {
        ggml_fp16_t base[dim];
        ggml_fp16_t scale[dim];
        uint8_t codes[block_size][dim/4] = {};

        block(const ggml_fp16_t * keys, size_t stride) {
            for (int d = 0; d < dim; ++d) {
                float lo = INFINITY;
                float hi = -INFINITY;
                float x[block_size];
                for (int i = 0; i < block_size; ++i) {
                    x[i] = ggml_fp16_to_fp32(keys[i*stride + d]);
                    lo = std::min(lo, x[i]);
                    hi = std::max(hi, x[i]);
                }
                base[d] = ggml_fp32_to_fp16(lo);
                scale[d] = ggml_fp32_to_fp16(std::max(hi - lo, 1e-6f)/3.0f);
                const float step = ggml_fp16_to_fp32(scale[d]);
                for (int i = 0; i < block_size; ++i) {
                    const float code = std::nearbyint((x[i] - lo)/step);
                    codes[i][d/4] |= (uint8_t) std::min(3.0f, std::max(0.0f, code)) << (2*(d%4));
                }
            }
        }

        float log_mass(const float * q, float scale_q) const {
            float scores[block_size] = {};
            for (int d = 0; d < dim; ++d) {
                const float offset = ggml_fp16_to_fp32(base[d]);
                const float step = ggml_fp16_to_fp32(scale[d]);
                for (int i = 0; i < block_size; ++i) {
                    const int code = (codes[i][d/4] >> (2*(d%4))) & 3;
                    scores[i] += q[d]*(offset + code*step);
                }
            }
            const float mx = *std::max_element(scores, scores + block_size);
            float sum = 0;
            for (float score : scores) {
                sum += std::exp((score - mx)*scale_q);
            }
            return mx*scale_q + std::log(sum);
        }
    };

    std::vector<block> blocks;
    std::vector<float> mass, logits;
    std::vector<int> order;
    const ggml_fp16_t * source = nullptr;
    size_t source_stride = 0;
    int live = 0;

    // Call before rewriting a prefix, shifting positions or reusing a slot.
    void reset() {
        blocks.clear();
        source = nullptr;
        live = 0;
    }

    // Stride is in F16 elements. The mask is one row shared by the query group.
    // On fallback the original mask is untouched.
    bool select(const ggml_fp16_t * keys, size_t stride, const float * queries, int heads,
                float scale_q, ggml_fp16_t * mask, int length, int divisor) {
        int n = 0;
        while (n < length && ggml_fp16_to_fp32(mask[n]) == 0.0f) {
            ++n;
        }
        for (int i = n; i < length; ++i) {
            if (ggml_fp16_to_fp32(mask[i]) != -INFINITY) {
                reset();
                return false;
            }
        }
        const int full = n/block_size;
        const int tail = n%block_size != 0;
        if (full < 4 || heads < 1 || divisor < 1 || stride < dim || !(scale_q > 0)) {
            reset();
            return false;
        }
        if (keys != source || stride != source_stride || n < live) {
            blocks.clear();
            source = keys;
            source_stride = stride;
        }
        live = n;
        // Keep the first and last two complete blocks. Leave any partial tail visible.
        const int budget = (int) (((int64_t) full + tail + divisor/2)/divisor);
        const int keep = std::max(4, budget - tail);
        if (keep >= full) {
            return true;
        }
        const int ranked = keep - 3;
        if (blocks.empty()) {
            blocks.reserve(full);
        }
        while (blocks.size() < (size_t) full) {
            blocks.emplace_back(keys + blocks.size()*block_size*stride, stride);
        }

        // Normalize each query head independently before adding its block probabilities.
        mass.assign(full, 0.0f);
        logits.resize(full);
        for (int h = 0; h < heads; ++h) {
            for (int b = 0; b < full; ++b) {
                logits[b] = blocks[b].log_mass(queries + (size_t) h*dim, scale_q);
                if (!std::isfinite(logits[b])) {
                    reset();
                    return false;
                }
            }
            const float mx = *std::max_element(logits.begin(), logits.end());
            float sum = 0;
            for (float & x : logits) {
                x = std::exp(x - mx);
                sum += x;
            }
            for (int b = 0; b < full; ++b) {
                mass[b] += logits[b]/sum;
            }
        }

        order.resize(full - 3);
        std::iota(order.begin(), order.end(), 1);
        std::nth_element(order.begin(), order.begin() + ranked, order.end(), [&](int a, int b) {
            return mass[a] == mass[b] ? a < b : mass[a] > mass[b];
        });
        for (size_t i = ranked; i < order.size(); ++i) {
            std::fill_n(mask + order[i]*block_size, block_size, ggml_fp32_to_fp16(-INFINITY));
        }
        return true;
    }
};
