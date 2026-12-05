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
#include "ggml-backend.h"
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

// GET_ROWS must work on a ROCmFP4 tensor (to_float is enough), and MUL_MAT must be refused at
// placement (no vec_dot), not crash at compute. Both are asserted on the real CPU device.
static void test_ops() {
    ggml_backend_load_all();
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu == nullptr) {
        std::printf("skip ops arm: no CPU backend device registered\n");
        return;
    }

    {   // MUL_MAT: declined, so the loader/scheduler refuses the graph
        struct ggml_init_params ip = { 64 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0_ROCMFP4, 32, 4);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 2);
        ggml_tensor * r = ggml_mul_mat(ctx, a, b);
        const bool refused = !ggml_backend_dev_supports_op(cpu, r);

        ggml_tensor * as  = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0_ROCMFP4, 32, 2, 3);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 1);
        ggml_tensor * rid = ggml_mul_mat_id(ctx, as, b, ids);
        const bool refused_id = !ggml_backend_dev_supports_op(cpu, rid);

        std::printf("%s MUL_MAT and MUL_MAT_ID on type 100 are declined by the CPU device\n",
                    refused && refused_id ? "ok  " : "FAIL");
        if (!refused || !refused_id) ++failures;
        ggml_free(ctx);
    }

    {   // GET_ROWS: computed for real, compared against the reference rows
        struct ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * a   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0_ROCMFP4, 32, 4);
        ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
        ggml_tensor * out = ggml_get_rows(ctx, a, idx);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);

        ggml_backend_t be = ggml_backend_dev_init(cpu, nullptr);
        if (!be || !ggml_backend_alloc_ctx_tensors(ctx, be)) {
            std::printf("FAIL GET_ROWS: could not allocate on the CPU device\n");
            ++failures;
            ggml_free(ctx);
            return;
        }
        ggml_backend_tensor_set(a, k_bytes100, 0, sizeof(k_bytes100));
        const int32_t ix[2] = {1, 3};
        ggml_backend_tensor_set(idx, ix, 0, sizeof(ix));

        const ggml_status st = ggml_backend_graph_compute(be, gf);
        float got[64];
        ggml_backend_tensor_get(out, got, 0, sizeof(got));
        ggml_backend_free(be);
        ggml_free(ctx);

        const bool okst = st == GGML_STATUS_SUCCESS;
        int bad = 0;
        for (int r = 0; r < 2 && okst; ++r) {
            for (int i = 0; i < 32; ++i) {
                uint32_t g;
                std::memcpy(&g, &got[r * 32 + i], 4);
                if (g != k_ref100[ix[r] * 32 + i]) ++bad;
            }
        }
        std::printf("%s GET_ROWS on type 100 computes (status %d, %d mismatches against the reference rows)\n",
                    okst && bad == 0 ? "ok  " : "FAIL", (int) st, bad);
        if (!okst || bad) ++failures;
    }
}


// The load-time materialisation (--dequant-rocmfp4 f16) must be the dequantiser plus one cast, nothing else.
static void test_dequant_f16() {
    ggml_fp16_t out100[128];
    ggml_rocmfp4_dequant_f16(k_bytes100, out100, 4, 32, GGML_TYPE_Q4_0_ROCMFP4);
    int bad = 0;
    for (int i = 0; i < 128; ++i) {
        float f;
        std::memcpy(&f, &k_ref100[i], 4);
        if (out100[i] != ggml_fp32_to_fp16(f)) ++bad;
    }
    std::printf("%s F16 materialisation of type 100 equals dequantise-then-cast (%d mismatches)\n", bad == 0 ? "ok  " : "FAIL", bad);
    if (bad) ++failures;

    ggml_fp16_t out101[128];
    ggml_rocmfp4_dequant_f16(k_bytes101, out101, 4, 32, GGML_TYPE_Q4_0_ROCMFP4_FAST);
    bad = 0;
    for (int i = 0; i < 128; ++i) {
        float f;
        std::memcpy(&f, &k_ref101[i], 4);
        if (out101[i] != ggml_fp32_to_fp16(f)) ++bad;
    }
    std::printf("%s F16 materialisation of type 101 equals dequantise-then-cast (%d mismatches)\n", bad == 0 ? "ok  " : "FAIL", bad);
    if (bad) ++failures;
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

    test_ops();
    test_dequant_f16();

    std::printf("%d failure(s)\n", failures);
    return failures ? 1 : 0;
}
