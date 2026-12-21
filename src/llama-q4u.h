#pragma once

// Conversion of uniform Q4_K tensors to GGML_TYPE_Q4_U (layout: see ggml.h) while a model is loaded.

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

static constexpr size_t Q4K_BLOCK_SIZE = 144; // u16 d, u16 dmin, u8 scales[12], u8 q[128]

static inline void q4u_parallel_for(int64_t n, const std::function<void(int64_t)> & fn) {
    const int nth = std::min<int64_t>(n, std::clamp<int>(std::thread::hardware_concurrency()/2, 1, 12));
    std::atomic<int64_t> next{0};
    std::vector<std::thread> threads;
    for (int i = 0; i < nth; ++i) {
        threads.emplace_back([&] {
            for (int64_t k = next++; k < n; k = next++) {
                fn(k);
            }
        });
    }
    for (auto & t : threads) {
        t.join();
    }
}

// true if all 8 scales are 1 and all 8 mins are equal in every block
static inline bool q4u_is_uniform(const uint8_t * data, int64_t n_blocks) {
    constexpr int64_t chunk = 1 << 15;
    std::atomic<bool> ok{true};
    q4u_parallel_for((n_blocks + chunk - 1)/chunk, [&](int64_t c) {
        for (int64_t i = c*chunk; ok && i < std::min(n_blocks, (c + 1)*chunk); ++i) {
            const uint8_t * s = data + i*Q4K_BLOCK_SIZE + 4;
            const uint32_t  m = s[4] & 63;
            uint32_t v[3];
            memcpy(v, s, sizeof(v));
            constexpr uint32_t all = 0x01010101u;
            if (v[0] != all || v[1] != all*((m >> 4) << 6 | m) || v[2] != all*((m & 15) << 4 | 1)) {
                ok = false;
            }
        }
    });
    return ok;
}

// converts groups of 16 rows, data points to the first row, xq, xd and xm to the parts of the first group
static inline void q4u_from_q4k(const uint8_t * data, int64_t nu, int64_t n_groups, uint32_t * xq, uint32_t * xd, uint8_t * xm) {
    q4u_parallel_for(n_groups, [&](int64_t ig) {
        for (int64_t i = 0; i < 16*nu; ++i) {
            const int64_t   r = i/nu, u = i%nu;
            const uint8_t * b = data + (ig*16*nu + i)*Q4K_BLOCK_SIZE;
            memcpy(&xd[(ig*nu + u)*16 + r], b, 4);
            xm[(ig*nu + u)*16 + r] = b[8] & 63;
            for (int j = 0; j < 4; ++j) {
                uint32_t q[8];
                memcpy(q, b + 16 + 32*j, 32);
                for (int t = 0; t < 4; ++t) {
                    uint32_t * x = xq + ((ig*nu + u)*128 + j*32 + (r%8)*4 + t)*4 + r/8;
                    x[0] = q[t]     ^ 0x88888888u;
                    x[2] = q[t + 4] ^ 0x88888888u;
                }
            }
        }
    });
}
