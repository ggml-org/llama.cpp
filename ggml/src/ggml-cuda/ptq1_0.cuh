#pragma once

#include "common.cuh"

// PTQ1_0 packs trits base-3, five per byte, so element order is not positional. It
// follows the CPU codec exactly: a 16-byte chunk of qs, then an 8-byte chunk, then qh
// at four trits per byte. Trits come out by the base-3 remainder recurrence
// t = (v*3)>>8 with v = (v*3)&0xFF, two integer ops per step and no table.
static __device__ __forceinline__ int ptq1_0_trit(const block_ptq1_0 * x, const int e) {
    uint8_t b;
    int n;
    if (e < 80) {                       // qs[0..15], chunk of 16
        b = x->qs[e & 15];              n = e >> 4;
    } else if (e < 120) {               // qs[16..23], chunk of 8
        const int t = e - 80;
        b = x->qs[16 + (t & 7)];        n = t >> 3;
    } else {                            // qh[0..1], four trits per byte
        const int t = e - 120;
        b = x->qh[t & 1];               n = t >> 1;
    }

    uint32_t v = b;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < n) {
            v = (v * 3) & 0xFF;
        }
    }
    return (int) ((v * 3) >> 8) - 1;
}

// Maps four packed trit digits {0,1,2} to signed bytes {-1,0,1}.
static __device__ __forceinline__ int ptq1_0_trits_to_signed(const uint32_t q) {
#if defined(GGML_USE_MUSA)
    // Setting each byte's top bit first keeps the subtraction from borrowing across bytes.
    return (int) (((q | 0x80808080u) - 0x01010101u) ^ 0x80808080u);
#else
    return __vsub4(q, 0x01010101);
#endif // defined(GGML_USE_MUSA)
}
