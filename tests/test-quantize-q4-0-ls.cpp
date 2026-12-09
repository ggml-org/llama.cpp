// Tests for the fitted-step q4_0 row writer (KV cache quantization).
//
// The writer keeps the q4_0 block layout and refits the block scale until it settles.
// It keeps the candidate with the smallest error.
// The test checks the block layout, the determinism, and that no block loses accuracy against stock q4_0.

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cinttypes>
#include <cstring>
#include <vector>

static uint32_t rng_state = 0x12345678u;

static uint32_t rng_u32(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static float rng_f32(void) {
    return (float) (rng_u32() >> 8) / (float) (1u << 24);
}

// symmetric distribution with occasional outliers, closer to real KV rows
static void fill_block(float * x, int kind) {
    for (int j = 0; j < QK4_0; ++j) {
        switch (kind) {
            case 0: x[j] = 2.0f*rng_f32() - 1.0f; break;
            case 1: x[j] = (rng_f32() + rng_f32() + rng_f32() + rng_f32() - 2.0f); break;
            case 2: x[j] = ((rng_u32() & 15u) == 0u ? 8.0f : 0.25f)*(2.0f*rng_f32() - 1.0f); break;
            case 3: x[j] = (j == 7) ? 4.0f : 0.05f*(2.0f*rng_f32() - 1.0f); break;
            case 4: x[j] = 0.0f; break;
            default: x[j] = 1.0f; break;
        }
    }
}

static double block_sse(const float * x, const block_q4_0 * y) {
    float ref[QK4_0];
    dequantize_row_q4_0(y, ref, QK4_0);

    double sse = 0.0;
    for (int j = 0; j < QK4_0; ++j) {
        const double e = (double) x[j] - (double) ref[j];
        sse += e*e;
    }
    return sse;
}

// Checks that the writer is selected through the graph.
// ggml_set_rows with the flag must produce exactly the fitted-step blocks.
// Without the flag it must stay bit-identical to the stock q4_0 writer.
static bool test_set_rows_flag(void) {
    const int64_t n_embd  = QK4_0*2;
    const int64_t n_rows  = 8;

    ggml_init_params ip = { 16*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        printf("FAIL: ggml_init\n");
        return false;
    }

    ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_rows);
    ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_rows);
    ggml_tensor * dst = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, n_embd, n_rows);

    for (int64_t r = 0; r < n_rows; ++r) {
        float * row = (float *) ((char *) src->data + r*src->nb[1]);
        for (int64_t j = 0; j < n_embd; ++j) {
            row[j] = (2.0f*rng_f32() - 1.0f)*(1.0f + 0.1f*(float) r);
        }
        ((int64_t *) idx->data)[r] = n_rows - 1 - r;
    }

    // reference blocks, one per source row
    std::vector<block_q4_0> ref_ls (n_rows*n_embd/QK4_0);
    std::vector<block_q4_0> ref_std(n_rows*n_embd/QK4_0);

    for (int64_t r = 0; r < n_rows; ++r) {
        const float * row = (const float *) ((const char *) src->data + r*src->nb[1]);
        quantize_row_q4_0_ls_ex(row, &ref_ls [r*n_embd/QK4_0], n_embd, true);
        quantize_row_q4_0_ref(row, &ref_std[r*n_embd/QK4_0], n_embd);
    }

    for (int pass = 0; pass < 2; ++pass) {
        const bool use_ls = pass == 1;

        ggml_tensor * out = ggml_set_rows(ctx, dst, src, idx);
        if (use_ls) {
            out->flags |= GGML_TENSOR_FLAG_Q4_0_LS;
        }

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        if (ggml_graph_compute_with_ctx(ctx, gf, 2) != GGML_STATUS_SUCCESS) {
            printf("FAIL: graph compute\n");
            ggml_free(ctx);
            return false;
        }

        for (int64_t r = 0; r < n_rows; ++r) {
            const int64_t d = n_rows - 1 - r; // idx permutes the rows
            const block_q4_0 * got = (const block_q4_0 *) ((const char *) dst->data + d*dst->nb[1]);
            const block_q4_0 * exp = use_ls ? &ref_ls[r*n_embd/QK4_0] : &ref_std[r*n_embd/QK4_0];

            if (memcmp(got, exp, ggml_row_size(GGML_TYPE_Q4_0, n_embd)) != 0) {
                printf("FAIL: set_rows %s does not match the %s writer (row %" PRId64 ")\n",
                    use_ls ? "ls" : "std", use_ls ? "ls" : "stock", r);
                ggml_free(ctx);
                return false;
            }
        }

        // the flag must change the stored blocks on this data
        if (use_ls) {
            bool any_diff = false;
            for (int64_t r = 0; r < n_rows; ++r) {
                const int64_t d = n_rows - 1 - r;
                const block_q4_0 * got = (const block_q4_0 *) ((const char *) dst->data + d*dst->nb[1]);
                if (memcmp(got, &ref_std[r*n_embd/QK4_0], ggml_row_size(GGML_TYPE_Q4_0, n_embd)) != 0) {
                    any_diff = true;
                    break;
                }
            }
            if (!any_diff) {
                printf("FAIL: the q4_0 flag did not change the keys\n");
                ggml_free(ctx);
                return false;
            }
        }
    }

    printf("set_rows: flag selects the fitted-step writer\n");

    ggml_free(ctx);
    return true;
}

// The K-shift writes the cache with ggml_cpy; the flag must select the same writer there.
static bool test_cpy_flag(void) {
    const int64_t n_embd = QK4_0*2;
    const int64_t n_rows = 8;

    ggml_init_params ip = { 16*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        printf("FAIL: ggml_init\n");
        return false;
    }

    ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_rows);
    ggml_tensor * dst = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, n_embd, n_rows);

    for (int64_t r = 0; r < n_rows; ++r) {
        float * row = (float *) ((char *) src->data + r*src->nb[1]);
        for (int64_t j = 0; j < n_embd; ++j) {
            row[j] = (2.0f*rng_f32() - 1.0f)*(1.0f + 0.2f*(float) r);
        }
    }

    std::vector<block_q4_0> ref(n_rows*n_embd/QK4_0);
    for (int64_t r = 0; r < n_rows; ++r) {
        const float * row = (const float *) ((const char *) src->data + r*src->nb[1]);
        quantize_row_q4_0_ls_ex(row, &ref[r*n_embd/QK4_0], n_embd, true);
    }

    ggml_tensor * out = ggml_cpy(ctx, src, dst);
    out->flags |= GGML_TENSOR_FLAG_Q4_0_LS;

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    if (ggml_graph_compute_with_ctx(ctx, gf, 2) != GGML_STATUS_SUCCESS) {
        printf("FAIL: graph compute (cpy)\n");
        ggml_free(ctx);
        return false;
    }

    for (int64_t r = 0; r < n_rows; ++r) {
        const block_q4_0 * got = (const block_q4_0 *) ((const char *) dst->data + r*dst->nb[1]);
        if (memcmp(got, &ref[r*n_embd/QK4_0], ggml_row_size(GGML_TYPE_Q4_0, n_embd)) != 0) {
            printf("FAIL: cpy does not match the fitted writer (row %" PRId64 ")\n", r);
            ggml_free(ctx);
            return false;
        }
    }

    printf("cpy: flag selects the fitted-step writer\n");

    ggml_free(ctx);
    return true;
}

// Exact +A/-A tie: stock q4_0 starts at the first max-magnitude value, so its scale sign can differ from the fitted writer.
// The stock block must still be a candidate, otherwise this block gets worse than stock.
static bool test_tie(void) {
    float x[QK4_0];

    int n = 0;
    x[n++] = -1.0f;
    x[n++] =  1.0f;
    for (int k = -7; k <= 7; ++k) {
        x[n++] = 0.125f*k;
    }
    for (int k = -8; k <= 6; ++k) {
        x[n++] = 0.125f*k;
    }
    if (n != QK4_0) {
        printf("FAIL: tie block has %d values\n", n);
        return false;
    }

    block_q4_0 ref;
    block_q4_0 ls;

    quantize_row_q4_0_ref   (x, &ref, QK4_0);
    quantize_row_q4_0_ls_ex (x, &ls,  QK4_0, true);

    const double e_ref = block_sse(x, &ref);
    const double e_ls  = block_sse(x, &ls);

    if (e_ls > e_ref + 1e-12) {
        printf("FAIL: ls sse %.9f > stock sse %.9f on the +-max tie block\n", e_ls, e_ref);
        return false;
    }

    printf("tie: the stock block stays a candidate\n");
    return true;
}

int main(void) {
    const int n_blocks_per_kind = 4096;

    double sse_ref = 0.0;
    double sse_ls  = 0.0;
    double sse_ref_kind[6] = {0};
    double sse_ls_kind[6]  = {0};

    // how often the max-value candidate beats the fit only, i.e. whether it is worth keeping
    int64_t n_nostock_worse = 0;
    int64_t n_blocks        = 0;
    double  sse_nostock_extra = 0.0;

    for (int kind = 0; kind < 6; ++kind) {
        for (int i = 0; i < n_blocks_per_kind; ++i) {
            float x[QK4_0];
            fill_block(x, kind);

            block_q4_0 y_ref;
            block_q4_0 y_ls;
            block_q4_0 y_ls2;
            block_q4_0 y_ns;

            quantize_row_q4_0_ref(x, &y_ref, QK4_0);
            quantize_row_q4_0_ls_ex(x, &y_ls,  QK4_0, true);
            quantize_row_q4_0_ls_ex(x, &y_ls2, QK4_0, true);
            quantize_row_q4_0_ls_ex(x, &y_ns, QK4_0, false);

            // deterministic and layout-identical to q4_0
            if (y_ls.d != y_ls2.d || memcmp(y_ls.qs, y_ls2.qs, sizeof(y_ls.qs)) != 0) {
                printf("FAIL: writer is not deterministic (kind %d, block %d)\n", kind, i);
                return 1;
            }
            if (sizeof(block_q4_0) != 18) {
                printf("FAIL: block_q4_0 is not 18 bytes\n");
                return 1;
            }

            const double e_ref = block_sse(x, &y_ref);
            const double e_ls  = block_sse(x, &y_ls);

            // the writer keeps the stock block as a candidate and picks the smallest error, so a block can never get worse than stock
            if (e_ls > 1.000001*e_ref + 1e-12) {
                printf("FAIL: ls sse %.9f > ref sse %.9f (kind %d, block %d)\n", e_ls, e_ref, kind, i);
                return 1;
            }

            sse_ref += e_ref;
            sse_ls  += e_ls;
            sse_ref_kind[kind] += e_ref;
            sse_ls_kind[kind]  += e_ls;

            const double e_ns = block_sse(x, &y_ns);
            n_blocks++;
            if (e_ns > e_ref) {
                n_nostock_worse++;
                sse_nostock_extra += e_ns - e_ref;
            }
        }

        const double g = sse_ref_kind[kind] > 0.0 ? 100.0*(sse_ref_kind[kind] - sse_ls_kind[kind])/sse_ref_kind[kind] : 0.0;
        printf("kind %d: q4_0 %.6f -> ls %.6f (%.2f%% lower)\n", kind, sse_ref_kind[kind], sse_ls_kind[kind], g);
    }

    const double gain = sse_ref > 0.0 ? 100.0*(sse_ref - sse_ls)/sse_ref : 0.0;
    printf("q4_0      sse = %.6f\n", sse_ref);
    printf("q4_0 ls   sse = %.6f (%.2f%% lower)\n", sse_ls, gain);
    printf("no stock candidate: %" PRId64 " of %" PRId64 " blocks worse than q4_0, extra sse %.6f\n",
        n_nostock_worse, n_blocks, sse_nostock_extra);

    // the refit must be a real improvement over large block counts
    if (!(sse_ls < sse_ref)) {
        printf("FAIL: no accuracy gain\n");
        return 1;
    }

    if (!test_tie()) {
        return 1;
    }

    if (!test_set_rows_flag()) {
        return 1;
    }

    if (!test_cpy_flag()) {
        return 1;
    }

    printf("OK\n");
    return 0;
}
