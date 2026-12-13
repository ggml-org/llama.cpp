#include "ggml.h"
#include "llama.h"

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

extern struct llama_sampler * llama_sampler_init_dry_testing(float dry_multiplier, float dry_base, int32_t dry_allowed_length, int32_t dry_penalty_last_n, const std::vector<std::vector<llama_token>>& seq_breakers);

static void dump(const llama_token_data_array * cur_p) {
    for (size_t i = 0; i < cur_p->size; i++) {
        printf("%d: %f (%f)\n", cur_p->data[i].id, cur_p->data[i].p, cur_p->data[i].logit);
    }
}

#define DUMP(__cur_p) do { printf("%s:%d (%s)\n", __FILE__, __LINE__, __func__); dump((__cur_p)); printf("-\n"); } while(0)

struct sampler_tester {
    sampler_tester(size_t n_vocab) {
        cur.reserve(n_vocab);
        for (llama_token token_id = 0; token_id < (llama_token)n_vocab; token_id++) {
            const float logit = logf(token_id);
            cur.emplace_back(llama_token_data{token_id, logit, 0.0f});
        }

        cur_p = llama_token_data_array { cur.data(), cur.size(), -1, false };
    }

    sampler_tester(const std::vector<float> & probs, const std::vector<float> & probs_expected) : probs_expected(probs_expected) {
        cur.reserve(probs.size());
        for (llama_token token_id = 0; token_id < (llama_token)probs.size(); token_id++) {
            const float logit = logf(probs[token_id]);
            cur.emplace_back(llama_token_data{token_id, logit, probs[token_id]});
        }

        cur_p = llama_token_data_array { cur.data(), cur.size(), -1, false };
    }

    void apply(llama_sampler * sampler) {
        llama_sampler_apply(sampler, &cur_p);
        llama_sampler_free(sampler);
    }

    void check() {
        GGML_ASSERT(cur_p.size == probs_expected.size());
        for (size_t i = 0; i < cur_p.size; i++) {
            GGML_ASSERT(fabs(cur_p.data[i].p - probs_expected[i]) < 1e-5);
        }
    }

    llama_token_data_array cur_p;

private:
    const std::vector<float> probs_expected;

    std::vector<llama_token_data> cur;
};

static llama_token sample_dist(llama_sampler * sampler, const std::vector<float> & logits) {
    std::vector<llama_token_data> cur;
    for (llama_token token_id = 0; token_id < (llama_token) logits.size(); ++token_id) {
        cur.push_back({ token_id, logits[token_id], 0.0f });
    }

    llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
    llama_sampler_apply(sampler, &cur_p);
    GGML_ASSERT(cur_p.selected >= 0);
    GGML_ASSERT((size_t) cur_p.selected < cur_p.size);
    return cur_p.data[cur_p.selected].id;
}

static void test_dist_singleton_rng() {
    llama_sampler * singleton = llama_sampler_init_dist(4242);
    llama_sampler * control   = llama_sampler_init_dist(4242);

    sample_dist(singleton, { 0.0f });
    sample_dist(control,   { 0.0f, 0.0f });

    const std::vector<float> logits(256, 0.0f);
    for (int i = 0; i < 4; ++i) {
        GGML_ASSERT(sample_dist(singleton, logits) == sample_dist(control, logits));
    }

    llama_sampler_free(singleton);
    llama_sampler_free(control);
}

static void test_temp(const std::vector<float> & probs, const std::vector<float> & probs_expected, float temp) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_temp(temp));
    tester.apply(llama_sampler_init_dist(0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_temp_ext(const std::vector<float> & probs, const std::vector<float> & probs_expected, float temp, float delta, float exponent) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_temp_ext(temp, delta, exponent));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_top_k(const std::vector<float> & probs, const std::vector<float> & probs_expected, int k) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_top_k(k));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_top_p(const std::vector<float> & probs, const std::vector<float> & probs_expected, float p) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_top_p(p, 0));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_min_p(const std::vector<float> & probs, const std::vector<float> & probs_expected, float p) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_min_p(p, 0));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_xtc(const std::vector<float> & probs, const std::vector<float> & probs_expected, float p, float t) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_xtc(p, t, 0, 0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_typical(const std::vector<float> & probs, const std::vector<float> & probs_expected, float p) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_typical(p, 0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_penalties(
    const std::vector<float> & probs, const std::vector<llama_token> & last_tokens,
    const std::vector<float> & probs_expected, float repeat_penalty, float alpha_frequency, float alpha_presence
) {
    GGML_ASSERT(probs.size() == probs_expected.size());

    sampler_tester tester(probs, probs_expected);

    auto * sampler = llama_sampler_init_penalties((int32_t) probs.size(), (int32_t) last_tokens.size(), repeat_penalty, alpha_frequency, alpha_presence);

    for (size_t i = 0; i < last_tokens.size(); i++) {
        llama_sampler_accept(sampler, last_tokens[i]);
    }

    DUMP(&tester.cur_p);
    tester.apply(sampler);
    tester.apply(llama_sampler_init_dist(0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_dry(
    const std::vector<float> & probs, const std::vector<llama_token> & last_tokens,
    const std::vector<float> & expected_probs, float dry_multiplier, float dry_base,
    int dry_allowed_length, int dry_penalty_last_n,
    const std::vector<std::vector<llama_token>> & seq_breakers
) {
    GGML_ASSERT(probs.size() == expected_probs.size());

    sampler_tester tester(probs, expected_probs);

    auto * sampler = llama_sampler_init_dry_testing(dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n, seq_breakers);

    for (size_t i = 0; i < last_tokens.size(); i++) {
        llama_sampler_accept(sampler, last_tokens[i]);
    }

    DUMP(&tester.cur_p);
    tester.apply(sampler);
    tester.apply(llama_sampler_init_dist(0));
    DUMP(&tester.cur_p);
    tester.check();
}

static void test_top_n_sigma(const std::vector<float> & probs, const std::vector<float> & probs_expected, int n) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_top_n_sigma(n));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_sampler_queue(const size_t n_vocab, const std::string & samplers_sequence, const int top_k, const float top_p, const float min_p
) {
    sampler_tester tester(n_vocab);

          llama_token min_token_id = 0;
    const llama_token max_token_id = n_vocab - 1;

    for (auto s : samplers_sequence) {
        switch (s) {
            case 'k': tester.apply(llama_sampler_init_top_k(top_k)); break;
            case 'y': GGML_ABORT("typical test not implemented");
            case 'p': tester.apply(llama_sampler_init_top_p(top_p, 1)); break;
            case 'm': tester.apply(llama_sampler_init_min_p(min_p, 1)); break;
            case 't': GGML_ABORT("temperature test not implemented");
            default : GGML_ABORT("Unknown sampler");
        }

        tester.apply(llama_sampler_init_dist(0));

        auto & cur_p = tester.cur_p;

        const int size = cur_p.size;

        if (s == 'k') {
            const int expected_size = std::min(size, top_k);
            min_token_id = std::max(min_token_id, (llama_token)(n_vocab - top_k));

            GGML_ASSERT(size == expected_size);
            GGML_ASSERT(cur_p.data[0].id == max_token_id);
            GGML_ASSERT(cur_p.data[expected_size-1].id == min_token_id);
        } else if (s == 'p') {
            const int softmax_divisor = n_vocab * (n_vocab-1) / 2 - min_token_id * (min_token_id-1) / 2;
            const int softmax_numerator_target = ceilf(top_p * softmax_divisor);

                min_token_id  = n_vocab;
            int expected_size = 0;
            int cumsum        = 0;
            do { // do-while because always at least one token is sampled
                min_token_id--;
                expected_size++;

                cumsum += min_token_id;
            } while (cumsum < softmax_numerator_target);

            // token 0 has p == 0, need special consideration for cumsum because top_p immediately returns
            if (min_token_id == 1) {
                min_token_id--;
                expected_size += 1;
            }

            GGML_ASSERT(size == expected_size);
            GGML_ASSERT(!cur_p.sorted || cur_p.data[0].id == max_token_id);
            GGML_ASSERT(!cur_p.sorted || cur_p.data[expected_size-1].id == min_token_id);
        } else if (s == 'm') {
            int expected_size = ceilf((1.0f - min_p) * n_vocab);
            expected_size = std::max(expected_size, 1);
            expected_size = std::min(expected_size, size);

            min_token_id = floorf(min_p * n_vocab);
            min_token_id = std::max(min_token_id, 1);
            min_token_id = std::max(min_token_id, (llama_token)(n_vocab - size));
            min_token_id = std::min(min_token_id, (llama_token)(n_vocab - 1));

            GGML_ASSERT(size == expected_size);
            GGML_ASSERT(!cur_p.sorted || cur_p.data[0].id == max_token_id);
            GGML_ASSERT(!cur_p.sorted || cur_p.data[expected_size-1].id == min_token_id);
        } else {
            GGML_ABORT("fatal error");
        }
    }

    printf("Sampler queue %3s OK with n_vocab=%05zu top_k=%5d top_p=%f min_p=%f\n",
           samplers_sequence.c_str(), n_vocab, top_k, top_p, min_p);
}

static std::vector<llama_token_data> ref_top_p(const std::vector<llama_token_data> & input, float p, size_t min_keep) {
    std::vector<llama_token_data> out = input;

    float max_l = out[0].logit;
    for (size_t i = 1; i < out.size(); ++i) {
        max_l = std::max(max_l, out[i].logit);
    }

    float z = 0.0f;
    for (auto & tok : out) {
        const float w = expf(tok.logit - max_l);
        tok.p = w;
        z += w;
    }
    for (auto & tok : out) {
        tok.p /= z;
    }

    std::sort(out.begin(), out.end(), [](const llama_token_data & a, const llama_token_data & b) {
        return a.logit > b.logit;
    });

    float cum_sum = 0.0f;
    size_t last_idx = out.size();
    for (size_t i = 0; i < out.size(); ++i) {
        cum_sum += out[i].p;
        if (cum_sum >= p && i + 1 >= min_keep) {
            last_idx = i + 1;
            break;
        }
    }
    out.resize(last_idx);
    return out;
}

static std::vector<llama_token_data> ref_min_p(const std::vector<llama_token_data> & input, float p, size_t min_keep) {
    std::vector<llama_token_data> out = input;
    std::sort(out.begin(), out.end(), [](const llama_token_data & a, const llama_token_data & b) {
        return a.logit > b.logit;
    });

    const float min_logit = out[0].logit + logf(p);
    size_t i = 1;
    for (; i < out.size(); ++i) {
        if (out[i].logit < min_logit && i >= min_keep) {
            break;
        }
    }
    out.resize(i);
    return out;
}

static std::vector<llama_token_data> make_test_logits(size_t n_vocab, uint32_t seed, float bulk_mean, float top_base) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> bulk(bulk_mean, 3.0f);
    std::vector<llama_token_data> data(n_vocab);
    for (size_t i = 0; i < n_vocab; ++i) {
        data[i] = { (llama_token) i, bulk(rng), 0.0f };
    }
    // place distinct top tokens so ordering is unique and verifiable by id
    for (size_t j = 0; j < 64 && j < n_vocab; ++j) {
        const size_t idx = (j * 997 + 13) % n_vocab;
        data[idx].logit = top_base - 0.35f * (float) j;
    }
    return data;
}

static void check_top_p_parity(llama_sampler * smpl, const std::vector<llama_token_data> & input, float p, size_t min_keep) {
    std::vector<llama_token_data> cur = input;
    llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
    llama_sampler_apply(smpl, &cur_p);

    const auto ref = ref_top_p(input, p, min_keep);
    GGML_ASSERT(cur_p.sorted);
    GGML_ASSERT(cur_p.size == ref.size());
    for (size_t i = 0; i < cur_p.size; ++i) {
        GGML_ASSERT(cur_p.data[i].id == ref[i].id);
        GGML_ASSERT(fabsf(cur_p.data[i].logit - ref[i].logit) == 0.0f);
        GGML_ASSERT(fabsf(cur_p.data[i].p - ref[i].p) < 1e-5f);
    }
}

static void check_min_p_parity(llama_sampler * smpl, const std::vector<llama_token_data> & input, float p, size_t min_keep) {
    std::vector<llama_token_data> cur = input;
    llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
    llama_sampler_apply(smpl, &cur_p);

    std::vector<llama_token_data> got(cur_p.data, cur_p.data + cur_p.size);
    std::sort(got.begin(), got.end(), [](const llama_token_data & a, const llama_token_data & b) {
        return a.logit > b.logit;
    });

    const auto ref = ref_min_p(input, p, min_keep);
    GGML_ASSERT(got.size() == ref.size());
    for (size_t i = 0; i < got.size(); ++i) {
        GGML_ASSERT(got[i].id == ref[i].id);
        GGML_ASSERT(fabsf(got[i].logit - ref[i].logit) == 0.0f);
    }
}

static void test_large_vocab_parity_and_edge_cases() {
    // 1. Parity across non-power-of-two and large vocabs (sharp, high >10.0, negative, grammar-masked)
    const size_t vocabs[] = { 2051, 65539 };
    for (size_t V : vocabs) {
        const auto sharp    = make_test_logits(V, 101, -15.0f,  35.0f); // hits logit cutoff pre-filter
        const auto high_log = make_test_logits(V, 102,  15.0f,  45.0f); // all logits > 10.0f
        const auto neg_log  = make_test_logits(V, 103, -45.0f, -15.0f); // all logits < -10.0f

        std::vector<llama_token_data> masked = sharp;
        for (size_t i = 0; i < V; ++i) {
            if (i % 10 != 0) {
                masked[i].logit = -INFINITY;
            }
        }
        masked[0].logit = 30.0f;
        masked[10].logit = 29.5f;
        masked[20].logit = 28.0f;

        // Reuse the same top-p sampler across distributions to test scratch reuse
        {
            auto * smpl = llama_sampler_init_top_p(0.95f, 1);
            check_top_p_parity(smpl, sharp,    0.95f, 1);
            check_top_p_parity(smpl, high_log, 0.95f, 1);
            check_top_p_parity(smpl, neg_log,  0.95f, 1);
            check_top_p_parity(smpl, masked,   0.95f, 1);
            check_top_p_parity(smpl, sharp,    0.95f, 1);
            llama_sampler_free(smpl);
        }

        // top-p with min_keep larger than surviving cutoff count
        {
            std::vector<llama_token_data> tiny_tail(V);
            for (size_t i = 0; i < V; ++i) {
                tiny_tail[i] = { (llama_token) i, -80.0f - 0.0001f * (float) i, 0.0f };
            }
            for (size_t j = 0; j < 5; ++j) {
                tiny_tail[j * 100 + 7].logit = 20.0f - (float) j;
            }
            auto * smpl = llama_sampler_init_top_p(0.9f, 32);
            check_top_p_parity(smpl, tiny_tail, 0.9f, 32);
            llama_sampler_free(smpl);
        }

        // top-p with p very close to 1.0f
        {
            auto * smpl = llama_sampler_init_top_p(0.999999f, 1);
            check_top_p_parity(smpl, sharp, 0.999999f, 1);
            llama_sampler_free(smpl);
        }

        // min-p with min_keep=1 (in-place SIMD) and min_keep > surviving count (scratch + fallback)
        {
            auto * smpl_1 = llama_sampler_init_min_p(0.05f, 1);
            check_min_p_parity(smpl_1, sharp,    0.05f, 1);
            check_min_p_parity(smpl_1, high_log, 0.05f, 1);
            check_min_p_parity(smpl_1, masked,   0.05f, 1);
            llama_sampler_free(smpl_1);

            auto * smpl_32 = llama_sampler_init_min_p(0.05f, 32);
            check_min_p_parity(smpl_32, sharp,    0.05f, 32);
            check_min_p_parity(smpl_32, high_log, 0.05f, 32);
            check_min_p_parity(smpl_32, masked,   0.05f, 32);
            llama_sampler_free(smpl_32);

            // min_p > 1.0f must fall back and keep top token
            auto * smpl_gt1 = llama_sampler_init_min_p(1.05f, 1);
            check_min_p_parity(smpl_gt1, sharp, 1.05f, 1);
            llama_sampler_free(smpl_gt1);
        }

        // top-k small (<=128 SIMD heap) and large (>128 dynamic histogram partial sort) with reuse
        for (int k : { 1, 40, 200 }) {
            auto * smpl = llama_sampler_init_top_k(k);
            for (const auto & src : { sharp, high_log, neg_log, masked }) {
                std::vector<llama_token_data> cur = src;
                llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
                llama_sampler_apply(smpl, &cur_p);

                std::vector<llama_token_data> ref = src;
                std::partial_sort(ref.begin(), ref.begin() + k, ref.end(),
                        [](const llama_token_data & a, const llama_token_data & b) {
                            return a.logit > b.logit;
                        });

                GGML_ASSERT(cur_p.sorted);
                GGML_ASSERT(cur_p.size == (size_t) k);
                for (int i = 0; i < k; ++i) {
                    GGML_ASSERT(cur_p.data[i].logit == ref[i].logit);
                    if (i > 0) {
                        GGML_ASSERT(cur_p.data[i - 1].logit >= cur_p.data[i].logit);
                    }
                }
            }
            llama_sampler_free(smpl);
        }
    }

    // 2. Uniform constant logits and equal finite + -INFINITY
    {
        const size_t V = 4096;
        std::vector<llama_token_data> uniform(V);
        for (size_t i = 0; i < V; ++i) {
            uniform[i] = { (llama_token) i, 25.0f, 0.0f };
        }

        auto * smpl_p = llama_sampler_init_top_p(0.5f, 1);
        auto cur = uniform;
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(smpl_p, &cur_p);
        GGML_ASSERT(cur_p.sorted);
        GGML_ASSERT(cur_p.size == V / 2);
        llama_sampler_free(smpl_p);

        // half equal finite, half -INFINITY
        for (size_t i = 0; i < V; ++i) {
            uniform[i].logit = (i % 2 == 0) ? 12.0f : -INFINITY;
        }
        auto * smpl_k = llama_sampler_init_top_k(200);
        cur = uniform;
        cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(smpl_k, &cur_p);
        GGML_ASSERT(cur_p.sorted);
        GGML_ASSERT(cur_p.size == 200);
        for (size_t i = 0; i < cur_p.size; ++i) {
            GGML_ASSERT(cur_p.data[i].logit == 12.0f);
        }
        llama_sampler_free(smpl_k);
    }

    // 3. NaN, +INFINITY, and all -INFINITY edge cases (must not crash or violate invariants)
    {
        const size_t V = 2051;
        std::vector<llama_token_data> all_ninf(V);
        for (size_t i = 0; i < V; ++i) {
            all_ninf[i] = { (llama_token) i, -INFINITY, 0.0f };
        }
        {
            auto cur = all_ninf;
            llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
            auto * smpl = llama_sampler_init_top_k(200);
            llama_sampler_apply(smpl, &cur_p);
            GGML_ASSERT(cur_p.sorted);
            GGML_ASSERT(cur_p.size == 200);
            llama_sampler_free(smpl);
        }

        // Single NaN mixed with finite logits
        auto with_nan = make_test_logits(V, 200, 0.0f, 10.0f);
        with_nan[1025].logit = std::numeric_limits<float>::quiet_NaN();
        {
            auto cur = with_nan;
            llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
            auto * smpl = llama_sampler_init_top_p(0.9f, 1);
            llama_sampler_apply(smpl, &cur_p);
            GGML_ASSERT(cur_p.size > 0);
            llama_sampler_free(smpl);
        }
        {
            auto cur = with_nan;
            llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
            auto * smpl = llama_sampler_init_min_p(0.1f, 5);
            llama_sampler_apply(smpl, &cur_p);
            GGML_ASSERT(cur_p.size >= 5);
            llama_sampler_free(smpl);
        }
        {
            auto cur = with_nan;
            llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
            auto * smpl = llama_sampler_init_top_k(200);
            llama_sampler_apply(smpl, &cur_p);
            GGML_ASSERT(cur_p.size == 200);
            GGML_ASSERT(!std::isnan(cur_p.data[0].logit));
            llama_sampler_free(smpl);
        }

        // +INFINITY logit
        auto with_pinf = make_test_logits(V, 201, 0.0f, 10.0f);
        with_pinf[777].logit = INFINITY;
        {
            auto cur = with_pinf;
            llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
            auto * smpl = llama_sampler_init_top_k(200);
            llama_sampler_apply(smpl, &cur_p);
            GGML_ASSERT(cur_p.size == 200);
            GGML_ASSERT(cur_p.data[0].id == 777);
            llama_sampler_free(smpl);
        }
    }

    // 4. Repeated calls across changing vocab sizes on a single sampler instance
    {
        auto * smpl_p = llama_sampler_init_top_p(0.95f, 1);
        auto * smpl_m = llama_sampler_init_min_p(0.05f, 8);
        const size_t seq[] = { 2051, 65539, 4096, 65536, 512, 65539 };
        for (size_t idx = 0; idx < sizeof(seq) / sizeof(seq[0]); ++idx) {
            const auto logits = make_test_logits(seq[idx], (uint32_t) (300 + idx), -10.0f, 30.0f);
            check_top_p_parity(smpl_p, logits, 0.95f, 1);
            check_min_p_parity(smpl_m, logits, 0.05f, 8);
        }
        llama_sampler_free(smpl_p);
        llama_sampler_free(smpl_m);
    }

    printf("Large-vocab parity and edge cases OK\n");
}

static void bench(llama_sampler * cnstr, const char * cnstr_name, const std::vector<llama_token_data> & data, int n_iter) {
    std::vector<llama_token_data> cur(data.size());
    std::copy(data.begin(), data.end(), cur.begin());
    llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
    llama_sampler_apply(cnstr, &cur_p);
    llama_sampler_reset(cnstr);
    const int64_t t_start = ggml_time_us();
    for (int i = 0; i < n_iter; i++) {
        std::copy(data.begin(), data.end(), cur.begin());
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(cnstr, &cur_p);
        llama_sampler_reset(cnstr);
    }
    const int64_t t_end = ggml_time_us();
    llama_sampler_free(cnstr);
    printf("%-43s: %8.3f us/iter\n", cnstr_name, (t_end - t_start) / (float)n_iter);
}

#define BENCH(__cnstr, __data, __n_iter) bench((__cnstr), #__cnstr, (__data), (__n_iter))

static void test_perf() {
    const int n_vocab = 1 << 17;

    std::vector<llama_token_data> data;

    data.reserve(n_vocab);
    for (int i = 0; i < n_vocab; i++) {
        const float logit = 2.0f*((double)(rand())/RAND_MAX - 0.5);
        data.emplace_back(llama_token_data{i, logit, 0.0f});
    }

    BENCH(llama_sampler_init_top_k  (40),                     data, 32);
    BENCH(llama_sampler_init_top_p  (0.8f, 1),                data, 32);
    BENCH(llama_sampler_init_min_p  (0.2f, 1),                data, 32);
    BENCH(llama_sampler_init_typical(0.5f, 1),                data, 32);
    BENCH(llama_sampler_init_xtc    (1.0f, 0.1f, 1, 1),       data, 32);
}

int main(void) {
    ggml_time_init();

    test_dist_singleton_rng();

    test_temp({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 1.0f);
    test_temp({0.1f, 0.2f, 0.3f, 0.4f}, {0.0f, 0.0f, 0.0f, 1.0f}, 0.0f);

    test_temp_ext({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 1.0f, 0.0f, 1.0f);
    test_temp_ext({0.1f, 0.2f, 0.3f, 0.4f}, {0.0f, 0.0f, 0.0f, 1.0f}, 0.0f, 0.0f, 1.0f);

    test_top_k({0.1f, 0.2f, 0.3f, 0.4f}, {1.0f}, 1);
    test_top_k({0.1f, 0.2f, 0.3f, 0.4f}, {0.44444f, 0.33333f, 0.22222f}, 3);
    test_top_k({0.1f, 0.2f, 0.3f, 0.4f}, {0.4f, 0.3f, 0.2f, 0.1f}, 4);
    test_top_k({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 0);

    test_top_p({0.1f, 0.2f, 0.3f, 0.4f}, {1.0f}, 0);
    test_top_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.571429f, 0.428571f}, 0.7f);
    test_top_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.44444f, 0.33333f, 0.22222f}, 0.8f);
    test_top_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 1.0f);

    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f/1.0f, 0.2f/1.0f, 0.3f/1.0f, 0.4f/1.0f}, 0.00f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f/1.0f, 0.2f/1.0f, 0.3f/1.0f, 0.4f/1.0f}, 0.24f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.2f/0.9f, 0.3f/0.9f, 0.4f/0.9f},            0.26f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.2f/0.9f, 0.3f/0.9f, 0.4f/0.9f},            0.49f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.3f/0.7f, 0.4f/0.7f},                       0.51f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.3f/0.7f, 0.4f/0.7f},                       0.74f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.4f/0.4f},                                  0.76f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.4f/0.4f},                                  1.00f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.4f/0.4f},                                  1.05f);

    printf("XTC should:\n");
    test_xtc({0.4f, 0.3f, 0.2f, 0.1f},   {0.1f},                                0.99f, 0.09f);
    test_xtc({0.4f, 0.3f, 0.2f, 0.1f},   {0.2f, 0.1f},                          0.99f, 0.19f);
    test_xtc({0.4f, 0.3f, 0.2f, 0.1f},   {0.3f, 0.2f, 0.1f},                    0.99f, 0.29f);

    printf("XTC should not:\n");
    test_xtc({0.4f, 0.3f, 0.2f, 0.1f},   {0.4f, 0.3f, 0.2f, 0.1f},              0.99f, 0.39f);

    test_typical({0.97f, 0.01f, 0.01f, 0.01f}, {0.97f},            0.5f);
    test_typical({0.4f, 0.2f, 0.2f, 0.2f},     {0.2f, 0.2f, 0.2f}, 0.5f);

    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0}, {0, 0.25f, 0.25f, 0.25f, 0.25f},   50.0f, 0.0f, 0.0f);
    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2}, {0, 0, 0, 0.5f, 0.5f},       50.0f, 0.0f, 0.0f);
    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 0, 0}, {0, 0, 0, 0.5f, 0.5f}, 50.0f, 0.0f, 0.0f);

    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0},             {0.000011f, 0.249997f, 0.249997f, 0.249997f, 0.249997f}, 1.0f, 5.0f, 5.0f);
    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2},       {0.000023f, 0.000023f, 0.000023f, 0.499966f, 0.499966f}, 1.0f, 5.0f, 5.0f);
    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 0, 0}, {0.000000f, 0.000023f, 0.000023f, 0.499977f, 0.499977f}, 1.0f, 5.0f, 5.0f);


    test_dry({0.25f, 0.25f, 0.25f, 0.25f}, {0, 1}, {0.25f, 0.25f, 0.25f, 0.25f}, 1.0f, 1.1f, 2, 4, {});
    test_dry({0.25f, 0.25f, 0.25f, 0.25f}, {0, 1, 2, 0, 1}, {0.296923f, 0.296923f, 0.109232f, 0.296923f}, 1.0f, 1.1f, 2, 5, {});
    test_dry({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 3, 4, 0, 1}, {0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, 1.0f, 1.1f, 2, 6, {{3}});
    test_dry({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 0, 1}, {0.241818f, 0.241818f, 0.032727f, 0.241818f, 0.241818f}, 2.0f, 1.1f, 2, 5, {});
    test_dry({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 3, 4, 0, 1}, {0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, 1.0f, 1.1f, 4, 7, {});

    test_top_n_sigma({0.1f, 0.2f, 0.3f, 0.4f}, {0.0f, 0.0f, 0.428571f, 0.571429f}, 1.00f);
    test_top_n_sigma({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 0.00f); // top_n_sigma == 0 now represents a no-op rather than greedy decoding as of PR#13345
    test_top_n_sigma({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 3.00f);

    test_sampler_queue(10000, "k", 10000, 1.0f, 1.0f);
    test_sampler_queue(10000, "k",     1, 1.0f, 1.0f);
    test_sampler_queue(10000, "p", 10000, 1.0f, 1.0f);
    test_sampler_queue(10000, "p", 10000, 0.0f, 1.0f);
    test_sampler_queue(10000, "m", 10000, 1.0f, 1.0f);
    test_sampler_queue(10000, "m", 10000, 1.0f, 1e-12);

    test_sampler_queue(10000, "k",   100, 1.0000f, 1.0f);
    test_sampler_queue(10000, "p", 10000, 0.0003f, 1.0f);
    test_sampler_queue(10000, "p", 10000, 0.8000f, 1.0f);
    test_sampler_queue(10000, "m", 10000, 1.0000f, 9997.9f/9999.0f);
    test_sampler_queue(10000, "m", 10000, 1.0000f, 0.1f);

    test_sampler_queue(10000, "kp", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "km", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "pk", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "pm", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "mk", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "mp", 100, 0.8f, 9997.9f/9999.0f);
    test_sampler_queue(10000, "mp", 100, 0.8f, 0.1f);

    test_sampler_queue(10000, "kpm", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "kmp", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "pkm", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "pmk", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "mkp", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "mpk", 100, 0.8f, 0.1f);

    test_large_vocab_parity_and_edge_cases();

    printf("OK\n");

    test_perf();

    return 0;
}
