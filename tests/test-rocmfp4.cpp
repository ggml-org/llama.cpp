// Unit test for the ROCmFP4 / ROCmFPX CPU reference dequant (ggml types 100/101), engine#3873 row G6.
//
// The fixture is a real 72-byte (type 100) and 68-byte (type 101) slice of a published checkpoint, and
// the expected numbers are what the publisher's own reference decoder produces for exactly those bytes:
//
//   file    kingjones777/Qwen4-35B-A3B-ROCmFP4-GGUF
//           Qwen4-35B-A3B-Q4_0-ROCmFP4-STRIX_LEAN-imatrix-hcq8-ssmf32.gguf  (34,510,233,440 B, GGUF v3)
//   tensor  blk.0.attn_qkv_gate.weight      type 100  dims [2048, 12288]  4 blocks from offset 16,142,650,720
//           blk.0.ffn_down_exps.weight      type 101  dims [512, 2048, 256] 4 blocks from offset 16,156,806,496
//   bytes   fetched with HTTP range requests (no full download) and embedded below
//   ref     ROCmFPX ggml/rocmfp4/rocmfp4.c at 120141f: rocmfp4_dequantize_row_q4_0{,_fast}(), compiled
//           unmodified into a harness and run on the same bytes; its float bit patterns are k_ref*
//
// So the comparison is bit-exact against the publisher's reference, not against a re-derivation.

#include "ggml.h"
#include "ggml-rocmfp4.h"

#include <cstdint>
#include <cstdio>
#include <cstring>

#include "rocmfp4_fixture.h"

static int failures = 0;

static void compare(const char * what, const float * got, const uint32_t * want, int n) {
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        uint32_t g;
        std::memcpy(&g, &got[i], 4);
        if (g != want[i]) {
            if (bad++ < 4) {
                std::printf("FAIL %s[%d]: got 0x%08x want 0x%08x\n", what, i, g, want[i]);
            }
        }
    }
    if (bad) {
        ++failures;
        std::printf("FAIL %s: %d of %d values differ\n", what, bad, n);
    } else {
        std::printf("ok   %s: %d values bit-identical to the reference\n", what, n);
    }
}

int main() {
    {
        float out[128];
        dequantize_row_q4_0_rocmfp4((const block_rocmfp4 *) k_bytes100, out, 128);
        compare("type 100 (dual UE4M3 scale) on blk.0.attn_qkv_gate.weight", out, k_ref100, 128);
    }
    {
        float out[128];
        dequantize_row_q4_0_rocmfp4_fast((const block_rocmfp4_fast *) k_bytes101, out, 128);
        compare("type 101 (single scale) on blk.0.ffn_down_exps.weight", out, k_ref101, 128);
    }
    // registration: the loader needs the block geometry and a name before it can read such a tensor
    {
        const bool sz  = ggml_type_size(GGML_TYPE_Q4_0_ROCMFP4) == sizeof(block_rocmfp4) &&
                         ggml_type_size(GGML_TYPE_Q4_0_ROCMFP4_FAST) == sizeof(block_rocmfp4_fast);
        const bool blk = ggml_blck_size(GGML_TYPE_Q4_0_ROCMFP4) == 32 &&
                         ggml_blck_size(GGML_TYPE_Q4_0_ROCMFP4_FAST) == 32;
        const bool nm  = std::strcmp(ggml_type_name(GGML_TYPE_Q4_0_ROCMFP4), "q4_0_rocmfp4") == 0 &&
                         std::strcmp(ggml_type_name(GGML_TYPE_Q4_0_ROCMFP4_FAST), "q4_0_rocmfp4_fast") == 0;
        if (sz && blk && nm) {
            std::printf("ok   registered: 18 B and 17 B blocks of 32, names q4_0_rocmfp4{,_fast}\n");
        } else {
            ++failures;
            std::printf("FAIL registration: size %d block %d name %d\n", sz, blk, nm);
        }
    }

    std::printf("%d failure(s)\n", failures);
    return failures ? 1 : 0;
}
