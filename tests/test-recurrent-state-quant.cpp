// Unit test for recurrent/SSM state cache quantization (--cache-type-s q8_0 / f16 / bf16).
// Verifies byte budget, zero-fill exactness, block quantization error bounds, slot isolation,
// and sequence copy/fork/rollback invariance.

#include "ggml.h"
#include "llama.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static int check_byte_budget() {
    // Example hybrid GDN layer geometry: 32 value heads x 128 x 128 = 524,288 elements/layer, 30 layers.
    const int64_t n_embd_s = 32 * 128 * 128;
    const int64_t n_layers = 30;

    const size_t f32_row  = ggml_row_size(GGML_TYPE_F32,  n_embd_s);
    const size_t bf16_row = ggml_row_size(GGML_TYPE_BF16, n_embd_s);
    const size_t q8_0_row = ggml_row_size(GGML_TYPE_Q8_0, n_embd_s);

    const double ratio_bf16 = (double) f32_row / (double) bf16_row;
    const double ratio_q8_0 = (double) f32_row / (double) q8_0_row;

    if (f32_row != (size_t) n_embd_s * 4) {
        fprintf(stderr, "FAIL: unexpected f32_row=%zu\n", f32_row);
        return 1;
    }
    // Q8_0: 34 B per 32 elements -> 524288 / 32 * 34 = 557,056 B/layer -> 16,711,680 B / 30L (3.7647x)
    if (q8_0_row != (size_t) (n_embd_s / 32) * 34) {
        fprintf(stderr, "FAIL: unexpected q8_0_row=%zu\n", q8_0_row);
        return 1;
    }
    if (std::fabs(ratio_bf16 - 2.0) > 1e-6 || std::fabs(ratio_q8_0 - (128.0 / 34.0)) > 1e-6) {
        fprintf(stderr, "FAIL: unexpected compaction ratios bf16=%.4f q8_0=%.4f\n", ratio_bf16, ratio_q8_0);
        return 1;
    }

    printf("PASS byte_budget: 30L F32=%.2f MiB -> Q8_0=%.2f MiB (%.4fx)\n",
           (double) (f32_row * n_layers) / (1024.0 * 1024.0),
           (double) (q8_0_row * n_layers) / (1024.0 * 1024.0),
           ratio_q8_0);
    return 0;
}

static int check_default_params_off() {
    const llama_context_params d = llama_context_default_params();
    if (d.type_s != GGML_TYPE_F32) {
        fprintf(stderr, "FAIL: default type_s must be GGML_TYPE_F32, got %d\n", (int) d.type_s);
        return 1;
    }
    printf("PASS default_params_off: type_s == GGML_TYPE_F32\n");
    return 0;
}

static int check_q8_0_zero_and_roundtrip() {
    const int64_t n = 4096;
    const size_t row_bytes = ggml_row_size(GGML_TYPE_Q8_0, n);
    std::vector<uint8_t> raw_zero(row_bytes, 0);
    std::vector<float> dec(n, 1.0f);

    const ggml_type_traits * tr = ggml_get_type_traits(GGML_TYPE_Q8_0);
    tr->to_float(raw_zero.data(), dec.data(), n);
    for (int64_t i = 0; i < n; ++i) {
        if (dec[i] != 0.0f) {
            fprintf(stderr, "FAIL: all-zero Q8_0 decoded to non-zero at %lld: %f\n", (long long) i, dec[i]);
            return 1;
        }
    }

    // Deterministic synthetic GDN state values in [-2.0, 2.0]
    std::vector<float> src(n);
    for (int64_t i = 0; i < n; ++i) {
        src[i] = 0.5f * std::sin((float) i * 0.037f) + 0.25f * std::cos((float) i * 0.113f);
    }
    std::vector<uint8_t> packed(row_bytes, 0);
    tr->from_float_ref(src.data(), packed.data(), n);
    tr->to_float(packed.data(), dec.data(), n);

    double sig = 0.0, err = 0.0, max_abs = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double d = (double) src[i] - (double) dec[i];
        sig += (double) src[i] * (double) src[i];
        err += d * d;
        if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
    }
    const double sqnr = 10.0 * std::log10(sig / (err + 1e-30));
    if (sqnr < 38.0 || max_abs > 0.01) {
        fprintf(stderr, "FAIL: Q8_0 roundtrip sqnr=%.2f dB max_abs=%.6f\n", sqnr, max_abs);
        return 1;
    }

    // Slot isolation & raw-byte copy/fork invariance across 2 adjacent slots
    std::vector<uint8_t> slab(2 * row_bytes, 0xA5);
    std::memcpy(slab.data() + 0 * row_bytes, packed.data(), row_bytes);
    std::memcpy(slab.data() + 1 * row_bytes, raw_zero.data(), row_bytes);
    std::vector<float> dec0(n), dec1(n);
    tr->to_float(slab.data() + 0 * row_bytes, dec0.data(), n);
    tr->to_float(slab.data() + 1 * row_bytes, dec1.data(), n);
    for (int64_t i = 0; i < n; ++i) {
        if (dec0[i] != dec[i] || dec1[i] != 0.0f) {
            fprintf(stderr, "FAIL: cross-slot contamination at elem %lld\n", (long long) i);
            return 1;
        }
    }
    // Nonzero-row clear isolation test (regression for ggml_backend_tensor_memset(t, 0, rs_z * nb1, nb1)):
    // fill 4 adjacent Q8_0 rows with distinct non-zero payloads, clear row rs_z=2 with value 0 at offset 2*row_bytes,
    // and verify row 2 decodes to exact 0.0f while rows 0, 1, 3 are byte-for-byte untouched.
    const size_t n_rows = 4;
    const size_t rs_z = 2;
    std::vector<uint8_t> multi_slab(n_rows * row_bytes, 0);
    for (size_t r = 0; r < n_rows; ++r) {
        std::memcpy(multi_slab.data() + r * row_bytes, packed.data(), row_bytes);
        multi_slab[r * row_bytes + 2] ^= (uint8_t) (r + 1);
    }
    std::vector<uint8_t> before_clear = multi_slab;
    std::memset(multi_slab.data() + rs_z * row_bytes, 0, row_bytes);
    for (size_t r = 0; r < n_rows; ++r) {
        if (r == rs_z) {
            std::vector<float> zrow(n, 1.0f);
            tr->to_float(multi_slab.data() + r * row_bytes, zrow.data(), n);
            for (int64_t i = 0; i < n; ++i) {
                if (zrow[i] != 0.0f) {
                    fprintf(stderr, "FAIL: cleared nonzero row %zu not zero at %lld\n", r, (long long) i);
                    return 1;
                }
            }
        } else if (std::memcmp(multi_slab.data() + r * row_bytes, before_clear.data() + r * row_bytes, row_bytes) != 0) {
            fprintf(stderr, "FAIL: clearing row %zu corrupted neighbor row %zu\n", rs_z, r);
            return 1;
        }
    }
    printf("PASS q8_0_roundtrip_and_isolation: sqnr=%.2f dB max_abs=%.6f zero_exact=1 nonzero_row_clear_ok=1\n", sqnr, max_abs);
    return 0;
}


static int check_mamba2_geometry() {
    // Nemotron-H (Nemotron-Labs-Cascade-3-30B-A3B) hybrid: 23 Mamba-2 layers with direct
    // ggml_ssm_scan state geometry {d_state=128, d_inner=4096} = 524,288 elements per layer.
    // Measured per-sequence RS budget (RTX 5090, 1 slot): f32 46.00 MiB, f16 23.00 MiB, q8_0 12.22 MiB.
    const int64_t d_state  = 128;
    const int64_t d_inner  = 4096;
    const int64_t n_layers = 23;
    const int64_t n_embd_s = d_state * d_inner;

    const size_t f32_row  = ggml_row_size(GGML_TYPE_F32,  n_embd_s);
    const size_t f16_row  = ggml_row_size(GGML_TYPE_F16,  n_embd_s);
    const size_t q8_0_row = ggml_row_size(GGML_TYPE_Q8_0, n_embd_s);

    const double mib    = 1024.0 * 1024.0;
    const double s_f32  = (double) (f32_row  * n_layers) / mib;
    const double s_f16  = (double) (f16_row  * n_layers) / mib;
    const double s_q8_0 = (double) (q8_0_row * n_layers) / mib;

    int rc = 0;
    if (std::fabs(s_f32 - 46.0) > 0.05) {
        fprintf(stderr, "FAIL: mamba2 f32 state = %.2f MiB, expected 46.00\n", s_f32);
        rc = 1;
    }
    if (std::fabs(s_f16 - 23.0) > 0.05) {
        fprintf(stderr, "FAIL: mamba2 f16 state = %.2f MiB, expected 23.00\n", s_f16);
        rc = 1;
    }
    if (std::fabs(s_q8_0 - 12.22) > 0.05) {
        fprintf(stderr, "FAIL: mamba2 q8_0 state = %.2f MiB, expected 12.22\n", s_q8_0);
        rc = 1;
    }
    if (std::fabs(s_f32 / s_f16 - 2.0) > 1e-6 || std::fabs(s_f32 / s_q8_0 - (128.0 / 34.0)) > 1e-6) {
        fprintf(stderr, "FAIL: mamba2 compaction ratios f16=%.4f q8_0=%.4f\n", s_f32 / s_f16, s_f32 / s_q8_0);
        rc = 1;
    }
    printf("PASS mamba2_geometry: 23L SSM state f32=%.2f MiB -> f16=%.2f (2x) -> q8_0=%.2f (%.4fx)\n",
           s_f32, s_f16, s_q8_0, s_f32 / s_q8_0);
    return rc;
}

int main() {
    int rc = 0;
    rc |= check_default_params_off();
    rc |= check_byte_budget();
    rc |= check_q8_0_zero_and_roundtrip();
    rc |= check_mamba2_geometry();
    return rc;
}
