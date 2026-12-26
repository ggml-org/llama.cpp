#include "sampling.h"
#include "llama.h"
#include "common.h"
#include "arg.h"
#include "log.h"

#include "../src/llama-ext.h"

#include <clocale>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <random>
#include <unordered_map>

// Tests that common_sampler_sample_and_accept_n_rejection preserves the target
// distribution regardless of what the draft distribution Q looks like.

static int test_speculative_rejection_sampling(common_params & params, int n_trials) {
    params.sampling.backend_sampling = false;
    auto llama_init = common_init_from_params(params);

    auto * model_tgt = llama_init->model();
    auto * ctx_tgt   = llama_init->context();
    if (!model_tgt || !ctx_tgt) {
        LOG_ERR("failed to initialize target model and context\n");
        return 1;
    }

    const llama_tokens prompt = { 1, 2, 3, 1, 2 };

    // Process the prompt with the target model to get its true distribution for
    // the position right after the prompt.
    common_batch batch = common_batch_get_one(ctx_tgt, prompt);
    if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        LOG_ERR("failed to decode the test prompt\n");
        return 1;
    }

    common_params_sampling sampling;
    sampling.seed     = 18;
    sampling.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE };
    sampling.temp     = 1.0f;

    // Initialize the sampler for the target model.
    common_sampler_ptr smpl(common_sampler_init(model_tgt, sampling));
    if (!smpl) {
        LOG_ERR("failed to initialize target sampler\n");
        return 1;
    }

    // Sample once so the sampler chain runs and populates cur_p. We don't need
    // the returned token id itself so the return value is ignored.
    common_sampler_sample(smpl.get(), ctx_tgt, -1);

    // Get the target candidates distribution in sorted order.
    const llama_token_data_array * dist_tgt = common_sampler_get_candidates(smpl.get(), true);

    // Clone smpl before the trial loop starts. We need the dist_tgt pointer to stay valid.
    common_sampler_ptr smpl_verify(common_sampler_clone(smpl.get()));
    if (!smpl_verify) {
        LOG_ERR("failed to clone target sampler\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::mt19937 rng(18);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::unordered_map<llama_token, int> token_counts;

    std::vector<llama_token_data> q(n_vocab);
    for (int i = 0; i < n_vocab; ++i) {
        q[i].id = i;
        q[i].logit = 0.0f;
    }

    for (int trial = 0; trial < n_trials; ++trial) {
        float q_sum = 0.0f;

        for (auto & td : q) {
            td.p = uni(rng);
            q_sum += td.p;
        }

        const float inv_sum = 1.0f / q_sum;
        for (auto & td : q) {
            td.p *= inv_sum;
        }

        float u = uni(rng);

        // Fallback to the last bucket to absorb residual probability from FP precision loss
        llama_token draft_tok = q.back().id;
        for (const auto & e : q) {
            u -= e.p;
            if (u <= 0.0f) {
                draft_tok = e.id;
                break;
            }
        }

        // Both indices reuse the prompt's last output logits. The second entry
        // is the bonus draw slot; it is always stale and its result is ignored.
        const llama_tokens draft = { draft_tok };
        const std::vector<std::vector<llama_token_data>> draft_q = { q };
        const std::vector<int> idxs = { -1, -1 };

        const std::vector<llama_token> result =
            common_sampler_sample_and_accept_n_rejection(smpl_verify.get(), ctx_tgt, idxs, draft, draft_q, false);

        token_counts[result[0]]++;
    }

    LOG("\n");
    LOG("Empirical vs target distribution after %d trials:\n", n_trials);

    bool   ok      = true;
    size_t covered = 0;

    auto get_count_for = [&](llama_token id) -> int {
        const auto it = token_counts.find(id);
        return it != token_counts.end() ? it->second : 0;
    };

    // Iterate over the target distribution
    for (size_t i = 0; i < dist_tgt->size; ++i) {
        const llama_token id  = dist_tgt->data[i].id;
        const float       p_t = dist_tgt->data[i].p;

        const int   count = get_count_for(id);
        const float p_e   = (float) count / n_trials;
        const float diff  = std::fabs(p_t - p_e);

        // We only deal with ids in dist_tgt, and if each trial result was one
        // of dist_tgt's candidates then covered ends up equal to the number of
        // trials. If not this inconsistency tells us how many trials produced
        // a token outside of the target's distribution.
        covered += count;

        const float standard_error = std::sqrt(p_t * (1.0f - p_t) / n_trials);
        const float tolerance      = 6.0f * standard_error;

        LOG("token %3d : target = %f, empirical = %f, diff = %f, tol = %f\n", id, p_t, p_e, diff, tolerance);

        if (diff > tolerance) {
            LOG_ERR("token %d: empirical probability %f too far from target %f (diff %f > tol %f)\n",
                    id, p_e, p_t, diff, tolerance);
            ok = false;
        }
    }

    if (covered != (size_t) n_trials) {
        LOG_ERR("%zu of %d trials produced a token outside dist_tgt's candidates\n",
                (size_t) n_trials - covered, n_trials);
        ok = false;
    }

    if (!ok) {
        return 1;
    }

    return 0;
}

// seq 0 is verified on the backend and seq 1 on the host, on the same rows and from the same sampler state
static int test_backend_parity(common_params params, int top_k, int n_trials) {
    params.sampling.backend_sampling = true;
    params.n_parallel                = 2;
    params.kv_unified                = true;
    params.n_outputs_max_per_seq     = 4; // the last sampled token and the 3 draft tokens
    params.cpuparams.n_threads       = 1;
    params.cpuparams_batch.n_threads = 1;

    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();
    if (!model || !ctx) {
        LOG_ERR("failed to initialize the model and context\n");
        return 1;
    }

    common_params_sampling sampling;
    sampling.seed             = 18;
    sampling.samplers         = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };
    sampling.top_k            = top_k;
    sampling.temp             = 1.0f;
    sampling.backend_sampling = true;

    common_sampler_ptr smpl_dev(common_sampler_init(model, sampling));
    llama_set_sampler(ctx, 0, common_sampler_get(smpl_dev.get()));

    const llama_tokens prompt = { 1, 2, 3, 1, 2 };

    common_batch batch = common_batch_get_one(ctx, prompt);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        LOG_ERR("failed to decode the test prompt\n");
        return 1;
    }

    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_seq_cp(mem, 0, 1, -1, -1);
    common_sampler_ptr smpl_host(common_sampler_clone(smpl_dev.get()));
    llama_set_sampler(ctx, 1, common_sampler_get(smpl_host.get()));

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int n_q     = n_vocab < LLAMA_SPEC_VERIFY_N_Q_MAX ? n_vocab : LLAMA_SPEC_VERIFY_N_Q_MAX;

    std::mt19937 rng(18);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    int n_diff = 0;
    for (int trial = 0; trial < n_trials; ++trial) {
        // each draft token has its own random q over the first n_q ids
        llama_tokens draft;
        std::vector<std::vector<llama_token_data>> draft_q(3, std::vector<llama_token_data>(n_q));
        for (auto & q : draft_q) {
            float q_sum = 0.0f;
            for (int i = 0; i < n_q; ++i) {
                q[i] = { i, 0.0f, uni(rng) };
                q_sum += q[i].p;
            }
            for (auto & e : q) {
                e.p /= q_sum;
            }
            draft.push_back(rng() % n_q);
        }

        llama_memory_seq_rm(mem, 0, prompt.size() - 1, -1);
        llama_memory_seq_rm(mem, 1, prompt.size() - 1, -1);

        // the last prompt token and the draft, for each sequence
        common_batch batch_verify(ctx);
        std::vector<int> idxs[2];
        for (llama_seq_id s = 0; s < 2; ++s) {
            idxs[s].push_back(batch_verify.add(prompt.back(), prompt.size() - 1, s, true));
            for (size_t i = 0; i < draft.size(); ++i) {
                idxs[s].push_back(batch_verify.add(draft[i], prompt.size() + i, s, true));
            }
        }

        if (!common_sampler_verify_arm(smpl_dev.get(), ctx, 0, draft, &draft_q)) {
            // a GPU backend may refuse both modes (e.g. an op of the verify stages is missing), the check is then skipped
            bool has_gpu = false;
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                const auto type = ggml_backend_dev_type(ggml_backend_dev_get(i));
                has_gpu = has_gpu || type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
            }
            if (!has_gpu || common_sampler_verify_arm(smpl_dev.get(), ctx, 0, draft, nullptr)) {
                LOG_ERR("the backend refused to verify the draft by rejection sampling\n");
                return 1;
            }
            LOG("the backend refused both modes, backend parity skipped\n");
            return 0;
        }

        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch_verify.get()) != 0) {
            LOG_ERR("failed to decode the draft\n");
            return 1;
        }

        // the rows of a step verified on the backend are not copied
        if (llama_get_sampled_token_ith(ctx, idxs[0][0]) != LLAMA_TOKEN_NULL) {
            LOG_ERR("the draft was not verified on the backend\n");
            return 1;
        }

        const auto res_dev  = common_sampler_sample_and_accept_n_rejection(smpl_dev.get(),  ctx, idxs[0], draft, draft_q, false);
        const auto res_host = common_sampler_sample_and_accept_n_rejection(smpl_host.get(), ctx, idxs[1], draft, draft_q, false);
        // the samplers stay in step while the results match, so a wrong draw count also makes later trials differ
        if (res_dev != res_host) {
            n_diff++;
            common_sampler_copy(smpl_dev.get(), smpl_host.get());
        }
    }

    LOG("\nbackend vs host verifier, top_k = %d: %d of %d results differ\n", top_k, n_diff, n_trials);

    // float rounding can rarely move a residual draw, a wrong verifier changes far more results
    if (100*n_diff > n_trials) {
        LOG_ERR("the backend verifier differs from the host verifier in more than 1%% of the trials\n");
        return 1;
    }

    return 0;
}

struct parsed_args {
    int n_trials;
    std::vector<char *> argv;
};

static std::optional<parsed_args> parse_n_trials_arg(int argc, char ** argv, int default_n_trials) {
    parsed_args result;
    result.n_trials = default_n_trials;
    result.argv.push_back(argv[0]);

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--n-trials") == 0) {
            if (i + 1 >= argc) {
                LOG_ERR("%s: --n-trials requires a number argument\n", __func__);
                return std::nullopt;
            }
            int value = std::atoi(argv[i + 1]);
            if (value <= 0) {
                LOG_ERR("%s: --n-trials requires a positive number argument\n", __func__);
                return std::nullopt;
            }
            result.n_trials = value;
            i++;
        } else {
            result.argv.push_back(argv[i]);
        }
    }
    result.argv.push_back(nullptr);

    return result;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    params.n_ctx = 256;

    common_init();

    auto parsed = parse_n_trials_arg(argc, argv, 5000);
    if (!parsed) {
        return 1;
    }
    const int fargc = (int) parsed->argv.size() - 1;

    if (!common_params_parse(fargc, parsed->argv.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    LOG("Using target model '%s'\n", params.model.path.c_str());

    llama_backend_init();

    int result = test_speculative_rejection_sampling(params, parsed->n_trials);
    for (const int top_k : { 0, 40 }) {
        result = result || test_backend_parity(params, top_k, 200);
    }
    if (result == 0) {
        LOG("\nAll tests passed.\n");
    } else {
        LOG("\nSome tests failed.\n");
    }

    llama_backend_free();
    return result;
}
