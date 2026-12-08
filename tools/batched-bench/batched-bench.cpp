#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <clocale>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

static void print_usage(int, char ** argv) {
    LOG("\nexample usage:\n");
    LOG("\n    %s -m model.gguf -c 2048 -b 2048 -ub 512 -npp 128,256,512 -ntg 128,256 -npl 1,2,4,8,16,32 [-pps]\n", argv[0]);
    LOG("\n    %s -m model.gguf -c 2048 -b 512 -ub 512 --mixed-step 8,128,64,32 [--mixed-reps 5]\n", argv[0]);
    LOG("\n");
}

static double median_us(std::vector<int64_t> & trials) {
    std::sort(trials.begin(), trials.end());
    const size_t mid = trials.size() / 2;
    return trials.size() % 2 ? double(trials[mid]) : (double(trials[mid - 1]) + trials[mid]) / 2.0;
}

static bool run_mixed_steps(llama_context * ctx, llama_model * model, const common_params & params) {
    const uint32_t n_ctx = llama_n_ctx(ctx);
    const uint32_t n_ctx_seq = llama_n_ctx_seq(ctx);
    const uint32_t n_batch = llama_n_batch(ctx);
    const uint32_t n_ubatch = llama_n_ubatch(ctx);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int32_t reps = params.batched_bench_mixed_reps > 0 ? params.batched_bench_mixed_reps : 5;
    auto * mem = llama_get_memory(ctx);

    if (!mem || n_vocab <= 0) {
        LOG_ERR("mixed step requires a model with token inputs and a KV cache\n");
        return false;
    }

    if (!llama_get_causal_attn(ctx)) {
        LOG_ERR("mixed step requires causal attention\n");
        return false;
    }

    for (const auto & shape : params.batched_bench_mixed_steps) {
        const auto [s, d, p, o] = shape;
        const int64_t step_tokens = int64_t(s) + p;
        const int64_t prompt_len = int64_t(o) + p;
        const int64_t kv_tokens = int64_t(s) * (int64_t(d) + 1) + prompt_len;

        if (step_tokens > n_batch) {
            LOG_ERR("mixed step %d,%d,%d,%d requires S+P to fit in n_batch (%u)\n",
                    s, d, p, o, n_batch);
            return false;
        }
        if (kv_tokens > n_ctx || std::max(int64_t(d) + 1, prompt_len) > std::min<int64_t>(n_ctx_seq, INT32_MAX)) {
            LOG_ERR("mixed step %d,%d,%d,%d exceeds the KV context (total %u, per sequence %u)\n",
                    s, d, p, o, n_ctx, n_ctx_seq);
            return false;
        }
    }

    const auto submit = [ctx](llama_batch_ext * batch, const char * stage) {
        const int ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (ret != 0) {
            LOG_ERR("mixed step: %s failed with code %d\n", stage, ret);
            return false;
        }
        return true;
    };

    if (!params.batched_bench_output_jsonl) {
        LOG("\n| S | D | P | O | KV tokens | Mixed (us) | Split (us) | Split - mixed (us) | Decode only (us) | Prefill only (us) |\n");
        LOG("|--:|--:|--:|--:|----------:|-----------:|-----------:|-------------------:|-----------------:|------------------:|\n");
    }

    common_batch seed(ctx);
    for (const auto & shape : params.batched_bench_mixed_steps) {
        const auto [s, d, p, o] = shape;

        // Rebuild the same KV state before each path, outside the timed interval.
        const auto prepare = [&] {
            llama_memory_clear(mem, false);
            seed.clear();
            std::minstd_rand rng(1);

            for (int32_t seq = 0; seq <= s; ++seq) {
                const int32_t len = seq == s ? o : d;
                for (int32_t pos = 0; pos < len; ++pos) {
                    seed.add(rng() % n_vocab, pos, seq, false);
                    if (uint32_t(seed.size()) == n_batch) {
                        if (!submit(seed.get(), "KV setup")) {
                            return false;
                        }
                        seed.clear();
                    }
                }
            }
            if (seed.size() > 0 && !submit(seed.get(), "KV setup")) {
                return false;
            }
            llama_synchronize(ctx);
            return true;
        };

        common_batch mixed(ctx), decode(ctx), prompt(ctx);
        std::minstd_rand step_rng(2);
        for (int32_t seq = 0; seq < s; ++seq) {
            const llama_token token = step_rng() % n_vocab;
            mixed.add(token, d, seq, true);
            decode.add(token, d, seq, true);
        }
        for (int32_t i = 0; i < p; ++i) {
            const llama_token token = step_rng() % n_vocab;
            const bool output = i == p - 1;
            mixed.add(token, o + i, s, output);
            prompt.add(token, o + i, s, output);
        }

        auto * mixed_input = mixed.get();
        auto * decode_input = decode.get();
        auto * prompt_input = prompt.get();
        const auto trial = [&](bool is_mixed, int64_t & elapsed) {
            if (!prepare()) {
                return false;
            }
            const auto start = ggml_time_us();
            const bool ok = is_mixed ? submit(mixed_input, "mixed trial") :
                submit(decode_input, "split decode") && submit(prompt_input, "split prefill");
            llama_synchronize(ctx);
            elapsed = ggml_time_us() - start;
            return ok;
        };

        // Measure the split stages in a separate trial so the extra sync does not affect the main comparison.
        const auto split_stage_trial = [&](int64_t & decode_us, int64_t & prefill_us) {
            if (!prepare()) {
                return false;
            }
            const auto start = ggml_time_us();
            const bool decode_ok = submit(decode_input, "split decode");
            llama_synchronize(ctx);
            if (!decode_ok) {
                return false;
            }
            const auto decode_end = ggml_time_us();
            const bool prefill_ok = submit(prompt_input, "split prefill");
            llama_synchronize(ctx);
            decode_us = decode_end - start;
            prefill_us = ggml_time_us() - decode_end;
            return prefill_ok;
        };

        int64_t ignored = 0, ignored_decode = 0, ignored_prefill = 0;
        if (!trial(true, ignored) || !trial(false, ignored) || !split_stage_trial(ignored_decode, ignored_prefill)) {
            return false;
        }

        std::vector<int64_t> mixed_times, split_times, decode_times, prefill_times;
        for (int32_t i = 0; i < reps; ++i) {
            int64_t mixed_us = 0, split_us = 0, decode_us = 0, prefill_us = 0;
            const bool ok = i % 2 == 0 ? trial(true, mixed_us) && trial(false, split_us) :
                trial(false, split_us) && trial(true, mixed_us);
            if (!ok || !split_stage_trial(decode_us, prefill_us)) {
                return false;
            }
            mixed_times.push_back(mixed_us);
            split_times.push_back(split_us);
            decode_times.push_back(decode_us);
            prefill_times.push_back(prefill_us);
        }

        const double mixed_us = median_us(mixed_times);
        const double split_us = median_us(split_times);
        const double decode_us = median_us(decode_times);
        const double prefill_us = median_us(prefill_times);
        const uint32_t kv_tokens = uint32_t(int64_t(s) * (int64_t(d) + 1) + o + p);
        if (params.batched_bench_output_jsonl) {
            LOG("{\"mode\": \"mixed-step\", \"decode_seqs\": %d, \"decode_depth\": %d, \"prompt_tokens\": %d, "
                "\"prompt_offset\": %d, \"n_kv\": %u, \"n_kv_max\": %u, \"n_batch\": %u, \"n_ubatch\": %u, "
                "\"n_gpu_layers\": %d, \"n_threads\": %d, \"n_threads_batch\": %d, \"flash_attn\": %d, "
                "\"reps\": %d, \"mixed_us\": %.1f, \"split_us\": %.1f, \"split_minus_mixed_us\": %.1f, "
                "\"decode_only_us\": %.1f, \"prefill_only_us\": %.1f}\n",
                s, d, p, o, kv_tokens, n_ctx, n_batch, n_ubatch, params.n_gpu_layers, llama_n_threads(ctx),
                llama_n_threads_batch(ctx), int(params.flash_attn_type), reps, mixed_us, split_us, split_us - mixed_us, decode_us, prefill_us);
        } else {
            LOG("| %d | %d | %d | %d | %u | %.1f | %.1f | %.1f | %.1f | %.1f |\n",
                s, d, p, o, kv_tokens, mixed_us, split_us, split_us - mixed_us, decode_us, prefill_us);
        }
    }
    return true;
}

// satisfies -Wmissing-declarations
int llama_batched_bench(int argc, char ** argv);

int llama_batched_bench(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_BENCH, print_usage)) {
        return 1;
    }

    int is_pp_shared   = params.is_pp_shared;
    int is_tg_separate = params.is_tg_separate;

    std::vector<int> n_pp = params.n_pp;
    std::vector<int> n_tg = params.n_tg;
    std::vector<int> n_pl = params.n_pl;

    const bool mixed_mode = !params.batched_bench_mixed_steps.empty();
    if (mixed_mode && (is_pp_shared || is_tg_separate || !n_pp.empty() || !n_tg.empty() || !n_pl.empty())) {
        LOG_ERR("--mixed-step cannot be combined with -npp, -ntg, -npl, -pps or -tgs\n");
        return 1;
    }
    if (!mixed_mode && params.batched_bench_mixed_reps != 0) {
        LOG_ERR("--mixed-reps requires --mixed-step\n");
        return 1;
    }

    // init LLM

    llama_backend_init();
    llama_numa_init(params.numa);

    // initialize the model

    llama_model_params model_params = common_model_params_to_llama(params);

    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), model_params);

    if (model == NULL) {
        fprintf(stderr , "%s: error: unable to load model\n" , __func__);
        return 1;
    }

    if (mixed_mode && (llama_model_has_encoder(model) || !llama_model_has_decoder(model) ||
            llama_model_is_recurrent(model) || llama_model_is_hybrid(model) || llama_model_is_diffusion(model))) {
        LOG_ERR("--mixed-step requires a decoder-only attention model\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    llama_context_params ctx_params = common_context_params_to_llama(params);

    // ensure enough sequences are available
    ctx_params.n_seq_max = n_pl.empty() ? 1 : *std::max_element(n_pl.begin(), n_pl.end());
    if (mixed_mode) {
        // A unified KV pool allows one physical batch with unequal lengths per sequence.
        ctx_params.kv_unified = true;
        for (const auto & shape : params.batched_bench_mixed_steps) {
            ctx_params.n_seq_max = std::max(ctx_params.n_seq_max, uint32_t(shape.decode_seqs) + 1);
        }
    }

    llama_context * ctx = llama_init_from_model(model, ctx_params);

    if (ctx == NULL) {
        fprintf(stderr , "%s: error: failed to create the llama_context\n" , __func__);
        llama_model_free(model);
        return 1;
    }

    if (mixed_mode) {
        const bool ok = run_mixed_steps(ctx, model, params);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return ok ? 0 : 1;
    }

    const llama_vocab * vocab   = llama_model_get_vocab(model);
    const int32_t       n_vocab = llama_vocab_n_tokens(vocab);

    const auto get_token_rand = [n_vocab]() -> llama_token {
        return std::rand() % n_vocab;
    };

    auto * mem = llama_get_memory(ctx);

    const int32_t n_kv_max = llama_n_ctx(ctx);

    common_batch batch(ctx);

    // decode in batches of ctx_params.n_batch tokens
    auto decode_helper = [](llama_context * ctx, common_batch & batch, int32_t n_batch, bool synchronize) {
        for (int32_t i = 0; i < batch.size(); i += n_batch) {
            const int32_t n_tokens = std::min(n_batch, batch.size() - i);

            const int ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get_sub_batch(i, n_tokens));
            if (ret != 0) {
                LOG_ERR("failed to decode the batch, n_batch = %d, ret = %d\n", n_batch, ret);
                return false;
            }

            if (synchronize) {
                llama_synchronize(ctx);
            }
        }

        return true;
    };

    // warm up
    {
        for (int i = 0; i < 16; ++i) {
            batch.add(get_token_rand(), i, 0, false);
        }

        if (!decode_helper(ctx, batch, ctx_params.n_batch, true)) {
            LOG_ERR("%s: llama_decode() failed\n", __func__);
            llama_free(ctx);
            llama_model_free(model);
            return 1;
        }
    }

    if (!params.batched_bench_output_jsonl) {
        LOG("\n");
        LOG("%s: n_kv_max = %d, n_batch = %d, n_ubatch = %d, flash_attn = %d, is_pp_shared = %d, is_tg_separate = %d, n_gpu_layers = %d, n_threads = %u, n_threads_batch = %u\n", __func__, n_kv_max, params.n_batch, params.n_ubatch, int(params.flash_attn_type), is_pp_shared, is_tg_separate, params.n_gpu_layers, ctx_params.n_threads, ctx_params.n_threads_batch);
        LOG("\n");
        LOG("|%6s | %6s | %4s | %6s | %8s | %8s | %8s | %8s | %8s | %8s |\n", "PP", "TG", "B", "N_KV", "T_PP s", "S_PP t/s", "T_TG s", "S_TG t/s", "T s", "S t/s");
        LOG("|%6s-|-%6s-|-%4s-|-%6s-|-%8s-|-%8s-|-%8s-|-%8s-|-%8s-|-%8s-|\n", "------", "------", "----", "------", "--------", "--------", "--------", "--------", "--------", "--------");
    }

    for (        int i_pp = 0; i_pp < (int) n_pp.size(); ++i_pp) {
        for (    int i_tg = 0; i_tg < (int) n_tg.size(); ++i_tg) {
            for (int i_pl = 0; i_pl < (int) n_pl.size(); ++i_pl) {
                const int pp = n_pp[i_pp];
                const int tg = n_tg[i_tg];
                const int pl = n_pl[i_pl];

                const int n_ctx_req = is_pp_shared ? (params.kv_unified ? pp : pl*pp) + pl*tg : pl*(pp + tg);

                if (n_ctx_req > n_kv_max) {
                    continue;
                }

                batch.clear();

                for (int j = 0; j < (is_pp_shared ? 1 : pl); ++j) {
                    for (int i = 0; i < pp; ++i) {
                        batch.add(get_token_rand(), i, j, i == pp - 1);
                    }
                }

                llama_memory_clear(mem, false);

                const auto t_pp_start = ggml_time_us();

                if (!decode_helper(ctx, batch, ctx_params.n_batch, false)) {
                    LOG_ERR("%s: llama_decode() failed\n", __func__);
                    llama_free(ctx);
                    llama_model_free(model);
                    return 1;
                }

                llama_synchronize(ctx);

                const auto t_pp_end = ggml_time_us();

                if (is_pp_shared) {
                    for (int32_t i = 1; i < pl; ++i) {
                        llama_memory_seq_cp(mem, 0, i, -1, -1);
                    }

                    if (!params.kv_unified) {
                        // run one dummy token to apply the memory copy
                        batch.clear();
                        batch.add(get_token_rand(), pp + 0, 0, true);
                        if (!decode_helper(ctx, batch, ctx_params.n_batch, true)) {
                            LOG_ERR("%s: llama_decode() failed\n", __func__);
                            llama_free(ctx);
                            llama_model_free(model);
                            return 1;
                        }
                        llama_memory_seq_rm(mem, 0, pp, -1);
                    }
                }

                const auto t_tg_start = ggml_time_us();

                if (is_tg_separate) {
                    // decode pattern:
                    // 0 0 0 ... 1 1 1 ... 2 2 2 ... 3 3 3 ...
                    for (int j = 0; j < pl; ++j) {
                        for (int i = 0; i < tg; ++i) {
                            batch.clear();

                            batch.add(get_token_rand(), pp + i, j, true);

                            if (!decode_helper(ctx, batch, ctx_params.n_batch, true)) {
                                LOG_ERR("%s: llama_decode() failed\n", __func__);
                                llama_free(ctx);
                                llama_model_free(model);
                                return 1;
                            }
                        }
                    }
                } else {
                    // decode pattern:
                    // 0123 0123 0123 ...
                    for (int i = 0; i < tg; ++i) {
                        batch.clear();

                        for (int j = 0; j < pl; ++j) {
                            batch.add(get_token_rand(), pp + i, j, true);
                        }

                        if (!decode_helper(ctx, batch, ctx_params.n_batch, true)) {
                            LOG_ERR("%s: llama_decode() failed\n", __func__);
                            llama_free(ctx);
                            llama_model_free(model);
                            return 1;
                        }
                    }
                }

                const auto t_tg_end = ggml_time_us();

                const int32_t n_kv = n_ctx_req;

                const float t_pp = (t_pp_end - t_pp_start) / 1000000.0f;
                const float t_tg = (t_tg_end - t_tg_start) / 1000000.0f;
                const float t    = t_pp + t_tg;

                const float speed_pp = is_pp_shared ? pp / t_pp : pl*pp / t_pp;
                const float speed_tg = pl*tg / t_tg;
                const float speed    = ((is_pp_shared ? pp : pl*pp) + pl*tg) / t;

                if(params.batched_bench_output_jsonl) {
                    LOG(
                        "{\"n_kv_max\": %d, \"n_batch\": %d, \"n_ubatch\": %d, \"flash_attn\": %d, \"is_pp_shared\": %d, \"n_gpu_layers\": %d, \"n_threads\": %u, \"n_threads_batch\": %u, "
                        "\"pp\": %d, \"tg\": %d, \"pl\": %d, \"n_kv\": %d, \"t_pp\": %f, \"speed_pp\": %f, \"t_tg\": %f, \"speed_tg\": %f, \"t\": %f, \"speed\": %f}\n",
                        n_kv_max, params.n_batch, params.n_ubatch, int(params.flash_attn_type), params.is_pp_shared, params.n_gpu_layers, ctx_params.n_threads, ctx_params.n_threads_batch,
                        pp, tg, pl, n_kv, t_pp, speed_pp, t_tg, speed_tg, t, speed
                    );
                } else {
                    LOG("|%6d | %6d | %4d | %6d | %8.3f | %8.2f | %8.3f | %8.2f | %8.3f | %8.2f |\n", pp, tg, pl, n_kv, t_pp, speed_pp, t_tg, speed_tg, t, speed);
                }
            }
        }
    }

    LOG("\n");
    llama_perf_context_print(ctx);


    llama_free(ctx);
    llama_model_free(model);

    llama_backend_free();

    return 0;
}
