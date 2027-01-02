#include "ggml-cpu.h"
#include "sparse-mask.h"

#include <cstdio>
#include <random>

static constexpr int dim = sparse_index::dim;
static constexpr int group = 7;
static constexpr int kv_heads = 2;
static constexpr int heads = kv_heads*group;
static constexpr int length = 4096;

static void check_decode(int streams, int threads) {
    ggml_context * ctx = ggml_init({64u << 20, nullptr, false});
    GGML_ASSERT(ctx);
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim, 1, heads, streams);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, dim, length, kv_heads, streams);
    ggml_tensor * v = ggml_dup_tensor(ctx, k);
    ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, length, 1, heads, streams);
    const float scale = 1.0f/std::sqrt((float) dim);
    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, scale, 0, 0);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> random(-1.0f, 1.0f);
    auto * queries = (float *) q->data;
    auto * keys = (ggml_fp16_t *) k->data;
    auto * values = (ggml_fp16_t *) v->data;
    auto * masks = (ggml_fp16_t *) m->data;
    for (int64_t i = 0; i < ggml_nelements(k); ++i) {
        keys[i] = ggml_fp32_to_fp16(random(rng));
        values[i] = ggml_fp32_to_fp16(random(rng));
    }
    std::vector<sparse_index> index(streams*kv_heads);
    double worst = 0;
    for (int live : {4063, 4064, 4065, 4096}) {
        for (int64_t i = 0; i < ggml_nelements(q); ++i) {
            queries[i] = random(rng);
        }
        for (int h = 0; h < streams*kv_heads; ++h) {
            auto * row = masks + h*group*length;
            std::fill_n(row, live, ggml_fp32_to_fp16(0));
            std::fill(row + live, row + length, ggml_fp32_to_fp16(-INFINITY));
            auto * key = keys + h*length*dim;
            auto * query = queries + h*group*dim;
            GGML_ASSERT(index[h].select(key, dim, query, group, scale, row, length, 16));
            const int tail = live%32;
            GGML_ASSERT(std::count(row, row + length, ggml_fp32_to_fp16(0)) == (8 - (tail != 0))*32 + tail);
            GGML_ASSERT(row[0] == 0 && row[live - 1] == 0 && row[live - tail - 64] == 0);
            for (int j = 1; j < group; ++j) {
                std::copy_n(row, length, row + j*length);
            }
        }
        GGML_ASSERT(ggml_graph_compute_with_ctx(ctx, graph, threads) == GGML_STATUS_SUCCESS);

        // Recompute attention over all visible tokens in double precision.
        for (int h = 0; h < streams*heads; ++h) {
            double sum = 0;
            double expected[dim] = {};
            for (int t = 0; t < live; ++t) {
                if (masks[h*length + t] != 0) {
                    continue;
                }
                const int offset = (h/group*length + t)*dim;
                double score = 0;
                for (int i = 0; i < dim; ++i) {
                    score += (double) queries[h*dim + i]*ggml_fp16_to_fp32(keys[offset + i]);
                }
                const double weight = std::exp(score*scale);
                sum += weight;
                for (int i = 0; i < dim; ++i) {
                    expected[i] += weight*ggml_fp16_to_fp32(values[offset + i]);
                }
            }
            for (int i = 0; i < dim; ++i) {
                const double error = std::abs(expected[i]/sum - ((float *) out->data)[h*dim + i]);
                GGML_ASSERT(std::isfinite(error) && error < 0.0001);
                worst = std::max(worst, error);
            }
        }
    }
    std::printf("%d streams, %d threads, max absolute error %.6g\n", streams, threads, worst);
    ggml_free(ctx);
}

static void check_group() {
    constexpr int B = sparse_index::block_size;
    constexpr int n = 8*B;
    std::vector<ggml_fp16_t> keys(n*dim, 0);
    for (int i = 0; i < B; ++i) {
        keys[(B + i)*dim] = ggml_fp32_to_fp16(1.0f);
        keys[(3*B + i)*dim + 1] = ggml_fp32_to_fp16(1.0f);
    }

    // One ranked slot. Two heads together beat a strong vote for block 1
    // at score 4, but lose at score 2. Rotate the votes across all heads.
    sparse_index index;
    for (int h = 0; h < group; ++h) {
        float q[group*dim] = {};
        q[h*dim] = 12.0f;
        for (float score : { 4.0f, 2.0f }) {
            q[((h + 1)%group)*dim + 1] = score;
            q[((h + 2)%group)*dim + 1] = score;
            ggml_fp16_t mask[n] = {};
            GGML_ASSERT(index.select(keys.data(), dim, q, group, 1.0f, mask, n, 2));
            GGML_ASSERT((mask[B] == 0) == (score == 2.0f));
            GGML_ASSERT((mask[3*B] == 0) == (score == 4.0f));
        }
    }
}

static void check_selection() {
    const int n = 32768;
    std::vector<ggml_fp16_t> keys(n*dim, 0);
    std::vector<ggml_fp16_t> mask(n, 0);
    float query[dim] = { 1.0f };
    sparse_index index;
    for (int i = 0; i < 32; ++i) {
        keys[(900*32 + i)*dim] = ggml_fp32_to_fp16(4.0f);
    }
    GGML_ASSERT(index.select(keys.data(), dim, query, 1, 1.0f, mask.data(), n, 16));
    GGML_ASSERT(std::count(mask.begin(), mask.end(), 0) == 64*32);
    GGML_ASSERT(mask[900*32] == 0 && mask[899*32] != 0);
    query[0] = -1.0f;
    std::fill(mask.begin(), mask.end(), 0);
    GGML_ASSERT(index.select(keys.data(), dim, query, 1, 1.0f, mask.data(), n, 16));
    GGML_ASSERT(mask[900*32] != 0);
    // Replace the entire prefix without changing its length.
    index.reset();
    std::fill(keys.begin(), keys.end(), 0);
    keys[901*32*dim] = ggml_fp32_to_fp16(-6.0f);
    std::fill(mask.begin(), mask.end(), 0);
    GGML_ASSERT(index.select(keys.data(), dim, query, 1, 1.0f, mask.data(), n, 16));
    GGML_ASSERT(mask[901*32] == 0 && mask[900*32] != 0);

    // A new buffer at the same length must not reuse the previous codes.
    std::vector<ggml_fp16_t> other(n*dim, 0);
    std::fill(mask.begin(), mask.end(), 0);
    GGML_ASSERT(index.select(other.data(), dim, query, 1, 1.0f, mask.data(), n, 16));
    GGML_ASSERT(mask[901*32] != 0);

    // An all-block budget must preserve the input mask.
    std::fill(mask.begin(), mask.end(), 0);
    GGML_ASSERT(index.select(keys.data(), dim, query, 1, 1.0f, mask.data(), n, 1));
    GGML_ASSERT(std::count(mask.begin(), mask.end(), 0) == n);
    for (float bias : {-INFINITY, -2.0f}) {
        std::fill(mask.begin(), mask.end(), 0);
        mask[51] = ggml_fp32_to_fp16(bias);
        const auto original = mask;
        GGML_ASSERT(!index.select(keys.data(), dim, query, 1, 1.0f, mask.data(), n, 16));
        GGML_ASSERT(mask == original && index.blocks.empty());
    }
    std::puts("32K selection, query changes, reset, full budget and dense fallback passed");
}

int main() {
    for (int streams : {1, 3}) {
        for (int threads : {1, 6}) {
            check_decode(streams, threads);
        }
    }
    check_group();
    check_selection();
}
