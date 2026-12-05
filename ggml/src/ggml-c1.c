// CPU reference decode for C1_G16 (ggml types 45/46), engine#3853 row G5.
//
// Written from the published format (CIRU runtime v7.0.3, MIT: ggml-cuda/c1.cu, c1.cuh) and from the
// tensors the checkpoint actually ships: a weight row of K/2 packed 4-bit codes, K/16 codebook index
// bytes, one F16 row scale and a 256-entry (d, m) F16 table per expert. The arithmetic below is the
// kernel's, with the centred variant folded away because its +8*d cancels against the code's sign
// flip. This is a decoder, not a compute path: nothing in ggml may claim MUL_MAT for these types.

#include "ggml-c1.h"

#include <stdint.h>

void ggml_c1_g16_dequant_row(const void * main_row, float r, const ggml_fp16_t * table,
                             float * out, int64_t k) {
    const uint8_t * row   = (const uint8_t *) main_row;
    const uint8_t * idxs  = row + k/2;
    const int64_t   groups = k / 16;

    for (int64_t g = 0; g < groups; ++g) {
        const uint8_t idx = idxs[g];
        const float   d   = ggml_fp16_to_fp32(table[2*idx + 0]);
        const float   m   = ggml_fp16_to_fp32(table[2*idx + 1]);

        // 16 weights: 8 code bytes, low nibble first, one weight per nibble
        for (int j = 0; j < 8; ++j) {
            const uint8_t byte = row[g*8 + j];
            // the publisher's c1_unpack4 walks a 32-bit word nibble by nibble: low, high, low, ...
            out[g*16 + 2*j + 0] = r * (d * (float) (byte & 0x0f) + m);
            out[g*16 + 2*j + 1] = r * (d * (float) (byte >> 4)   + m);
        }
    }
}
