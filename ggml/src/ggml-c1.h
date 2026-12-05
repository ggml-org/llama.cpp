#pragma once

// C1_G16 (ggml types 45 and 46), the quantised expert format the CIRU IU4 checkpoints use.
//
// A weight row is K/2 bytes of packed 4-bit codes followed by K/16 bytes of codebook indices.
// The row is not self-describing: the C1 tensor is only decodable together with two companion
// tensors that ship beside it, <weight>.c1_rows (one F16 scale per row) and <weight>.c1_table
// (256 (d, m) F16 pairs per expert). For each 16-weight group g:
//
//     index = row[K/2 + g]
//     d = table[2*index],  m = table[2*index + 1]
//     w_j = r * (d * c_j + m)      c_j = the raw 0..15 nibble (low nibble of a code byte is w_j,
//                                   the high nibble the weight 8 positions later)
//
// The publisher's kernel has a "centred" variant that flips the code's sign bit and adds 8*d to m;
// the two cancel, so one formula decodes both.

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

#define QK_C1_G16_512  512
#define QK_C1_G16_2048 2048

// Bytes per row for a C1 tensor whose rows are k weights wide.
static inline size_t ggml_c1_row_bytes(int64_t k) {
    return (size_t) (k/2 + k/16);
}

// Decode one row of k weights into out. `table` points at this expert's 256 (d, m) pairs (512 F16).
GGML_API void ggml_c1_g16_dequant_row(const void * main_row, float r, const ggml_fp16_t * table,
                                      float * out, int64_t k);

#ifdef __cplusplus
}
#endif
