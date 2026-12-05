// Unit test for C1_G16 (ggml types 45/46), engine#3853 row G5.
//
// Fixture: real slices of jcbtc/Qwen4-35B-A3B-CIRU-STRIX-IU4-v1.0.gguf (20,390,797,248 B, GGUF v3),
// fetched with HTTP range requests and embedded in tests/c1_fixture.h:
//
//   blk.0.ffn_down_exps.weight  type 46  [512,2048,256]   row 0 of expert 0, 288 B at 732,089,792
//     .c1_rows  F16 [2048,256]  r for (expert 0, row 0), 2 B at 883,084,736
//     .c1_table F16 [2,256,256] expert 0's 256 (d,m) pairs, 1024 B at 884,133,312
//   blk.0.ffn_gate_exps.weight  type 45  [2048,512,256]   row 0 of expert 0, 1152 B at 885,181,888
//     .c1_rows / .c1_table likewise at 1,036,176,832 and 1,036,438,976
//
// Expected values are the publisher's decode arithmetic evaluated independently in the fixture
// generator (ggml-cuda/c1.cu: w = r * (d*code + m)), 64 weights per type.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-c1.h"

#include <cstdint>
#include <cstdio>
#include <cstring>

#include "c1_fixture.h"

static int failures = 0;

static void cmp(const char * what, const float * got, const uint32_t * want, int n) {
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        uint32_t g;
        std::memcpy(&g, &got[i], 4);
        if (g != want[i]) {
            if (bad++ < 4) std::printf("FAIL %s[%d]: got 0x%08x want 0x%08x\n", what, i, g, want[i]);
        }
    }
    std::printf("%s %s: %d values %s\n", bad ? "FAIL" : "ok  ", what, n,
                bad ? "differ" : "bit-identical to the reference");
    if (bad) ++failures;
}

int main() {
    {
        float out[512];
        const float r = ggml_fp16_to_fp32(*(const ggml_fp16_t *) k_r46);
        ggml_c1_g16_dequant_row(k_row46, r, (const ggml_fp16_t *) k_t46, out, 512);
        cmp("type 46 K=512 row 0 (ffn_down_exps)", out, k_ref46, 64);
    }
    {
        float out[2048];
        const float r = ggml_fp16_to_fp32(*(const ggml_fp16_t *) k_r45);
        ggml_c1_g16_dequant_row(k_row45, r, (const ggml_fp16_t *) k_t45, out, 2048);
        cmp("type 45 K=2048 row 0 (ffn_gate_exps)", out, k_ref45, 64);
    }
    // registration: geometry right, and no to_float advertised (a C1 row is not self-describing)
    {
        const bool geo = ggml_type_size(GGML_TYPE_C1_G16_K512) == 288 &&
                         ggml_type_size(GGML_TYPE_C1_G16_K2048) == 1152 &&
                         ggml_blck_size(GGML_TYPE_C1_G16_K512) == 512 &&
                         ggml_blck_size(GGML_TYPE_C1_G16_K2048) == 2048;
        const bool nofloat = ggml_get_type_traits(GGML_TYPE_C1_G16_K512)->to_float == nullptr &&
                             ggml_get_type_traits(GGML_TYPE_C1_G16_K2048)->to_float == nullptr;
        std::printf("%s registered: 288/1152 B rows of 512/2048, no to_float advertised\n",
                    geo && nofloat ? "ok  " : "FAIL");
        if (!geo || !nofloat) ++failures;
    }
    // refusal: no backend may claim a matmul or a gather for these types
    {
        ggml_backend_load_all();
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu) {
            struct ggml_init_params ip = { 64 * ggml_tensor_overhead(), nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_C1_G16_K512, 512, 8);
            ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 2);
            ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
            const bool mm = !ggml_backend_dev_supports_op(cpu, ggml_mul_mat(ctx, a, b));
            const bool gr = !ggml_backend_dev_supports_op(cpu, ggml_get_rows(ctx, a, idx));
            std::printf("%s MUL_MAT and GET_ROWS are declined for type 46\n", mm && gr ? "ok  " : "FAIL");
            if (!mm || !gr) ++failures;
            ggml_free(ctx);
        } else {
            std::printf("skip refusal arm: no CPU device\n");
        }
    }
    std::printf("%d failure(s)\n", failures);
    return failures ? 1 : 0;
}
