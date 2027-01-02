#include "common.h"
#include "arg.h"
#include "sampling.h"
#include "llama.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

static void check_metrics(
        const common_sampler * smpl,
        uint64_t sampled,
        uint64_t checked,
        uint64_t rejected) {
    common_sampler_metrics metrics;
    GGML_ASSERT(common_sampler_get_metrics(smpl, metrics));
    GGML_ASSERT(metrics.sampling_n == sampled);
    GGML_ASSERT(metrics.grammar_n_checked == checked);
    GGML_ASSERT(metrics.grammar_n_rejected == rejected);
}

static void test_sampler_metrics(common_params & params) {
    params.sampling.backend_sampling = false;
    auto init = common_init_from_params(params);

    auto * model = init->model();
    auto * ctx   = init->context();

    GGML_ASSERT(model && ctx);

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    // Select ordinary vocabulary tokens independently of the model's vocabulary.
    llama_tokens tokens;
    for (llama_token id = 0; id < n_vocab && tokens.size() < 3; ++id) {
        if (!llama_vocab_is_eog(vocab, id) &&
                llama_vocab_get_attr(vocab, id) == LLAMA_TOKEN_ATTR_NORMAL) {
            tokens.push_back(id);
        }
    }

    GGML_ASSERT(tokens.size() == 3);

    const llama_token allowed = tokens[0];
    const llama_token denied  = tokens[1];
    const llama_token trigger = tokens[2];

    const llama_tokens prompt = {1, 2, 3, 1, 2};
    common_batch batch = common_batch_get_one(ctx, prompt);
    GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);

    llama_synchronize(ctx);

    auto set_logits = [&](llama_token preferred, llama_token alternative) {
        float * logits = llama_get_logits_ith(ctx, -1);
        GGML_ASSERT(logits != nullptr);

        std::fill(logits, logits + n_vocab, -INFINITY);
        logits[preferred]   = 10.0f;
        logits[alternative] = 5.0f;
    };

    common_params_sampling sp;
    sp.backend_sampling = false;
    sp.no_perf = false;
    sp.temp = 0.0f;
    sp.samplers = {COMMON_SAMPLER_TYPE_TEMPERATURE};

    // No grammar.
    common_sampler_ptr plain(common_sampler_init(model, sp));
    check_metrics(plain.get(), 0, 0, 0);

    set_logits(denied, allowed);
    GGML_ASSERT(common_sampler_sample(plain.get(), ctx, -1) == denied);
    check_metrics(plain.get(), 1, 0, 0);

    // Candidate-first grammar checks.
    const std::string rule = "<[" + std::to_string(allowed) + "]>";
    sp.grammar = {COMMON_GRAMMAR_TYPE_USER, "root ::= " + rule};

    common_sampler_ptr constrained(common_sampler_init(model, sp));
    check_metrics(constrained.get(), 0, 0, 0);

    set_logits(allowed, denied);
    GGML_ASSERT(common_sampler_sample(constrained.get(), ctx, -1) == allowed);
    check_metrics(constrained.get(), 1, 1, 0);

    set_logits(denied, allowed);
    GGML_ASSERT(common_sampler_sample(constrained.get(), ctx, -1) == allowed);
    check_metrics(constrained.get(), 2, 2, 1);

    // Grammar-first sampling does not perform candidate-first checks.
    common_sampler_ptr first(common_sampler_init(model, sp));
    GGML_ASSERT(common_sampler_sample(first.get(), ctx, -1, true) == allowed);
    check_metrics(first.get(), 1, 0, 0);

    // Reset preserves accumulated measurements.
    common_sampler_reset(constrained.get());
    check_metrics(constrained.get(), 2, 2, 1);

    // Clones have independent measurement histories.
    common_sampler_ptr checkpoint(common_sampler_clone(constrained.get()));
    check_metrics(checkpoint.get(), 0, 0, 0);

    GGML_ASSERT(common_sampler_sample(checkpoint.get(), ctx, -1) == allowed);
    check_metrics(checkpoint.get(), 1, 1, 1);
    check_metrics(constrained.get(), 2, 2, 1);

    // Restoring sampler state preserves destination measurements.
    common_sampler_copy(checkpoint.get(), constrained.get());
    check_metrics(constrained.get(), 2, 2, 1);
    check_metrics(checkpoint.get(), 1, 1, 1);

    GGML_ASSERT(common_sampler_sample(constrained.get(), ctx, -1) == allowed);
    check_metrics(constrained.get(), 3, 3, 2);

    // Disabled performance measurement must not report zero as a measurement.
    auto disabled = sp;
    disabled.no_perf = true;

    common_sampler_ptr unmeasured(common_sampler_init(model, disabled));
    GGML_ASSERT(common_sampler_sample(unmeasured.get(), ctx, -1) == allowed);

    common_sampler_metrics metrics;
    GGML_ASSERT(!common_sampler_get_metrics(unmeasured.get(), metrics));
    GGML_ASSERT(!common_sampler_get_metrics(nullptr, metrics));

    // Lazy grammar is inactive until its trigger has been accepted.
    auto lazy = sp;
    lazy.grammar_lazy = true;
    lazy.grammar_triggers.push_back({COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN, "", trigger});
    lazy.grammar = {
        COMMON_GRAMMAR_TYPE_USER,
        "root ::= <[" + std::to_string(trigger) + "]> " + rule
    };

    common_sampler_ptr deferred(common_sampler_init(model, lazy));

    set_logits(trigger, allowed);
    GGML_ASSERT(common_sampler_sample(deferred.get(), ctx, -1) == trigger);
    check_metrics(deferred.get(), 1, 0, 0);

    common_sampler_accept(deferred.get(), trigger, true);

    set_logits(denied, allowed);
    GGML_ASSERT(common_sampler_sample(deferred.get(), ctx, -1) == allowed);
    check_metrics(deferred.get(), 2, 1, 1);

#ifdef LLAMA_USE_LLGUIDANCE
    // Establish permitted and prohibited candidates using LLGuidance's mask.
    const std::string llg_rule = "%llguidance {}\nstart: \"a\"+";

    llama_sampler * llg = llama_sampler_init_llg(vocab, "lark", llg_rule.c_str());
    GGML_ASSERT(llama_sampler_llg_is_active(llg));

    llama_token llg_allowed = LLAMA_TOKEN_NULL;
    llama_token llg_denied  = LLAMA_TOKEN_NULL;

    for (llama_token id = 0; id < n_vocab; ++id) {
        if (llama_vocab_is_eog(vocab, id) ||
                llama_vocab_get_attr(vocab, id) != LLAMA_TOKEN_ATTR_NORMAL) {
            continue;
        }

        llama_token_data candidate = {id, 1.0f, 0.0f};
        llama_token_data_array candidates = {&candidate, 1, -1, false};

        llama_sampler_apply(llg, &candidates);
        GGML_ASSERT(llama_sampler_llg_is_active(llg));

        if (candidate.logit == -INFINITY) {
            llg_denied = id;
        } else {
            llg_allowed = id;
        }

        if (llg_allowed != LLAMA_TOKEN_NULL && llg_denied != LLAMA_TOKEN_NULL) {
            break;
        }
    }

    GGML_ASSERT(llg_allowed != LLAMA_TOKEN_NULL);
    GGML_ASSERT(llg_denied != LLAMA_TOKEN_NULL);

    llama_sampler_free(llg);

    llama_sampler * inactive = llama_sampler_init_llg(vocab, nullptr, nullptr);
    GGML_ASSERT(!llama_sampler_llg_is_active(inactive));
    llama_sampler_free(inactive);

    GGML_ASSERT(!llama_sampler_llg_is_active(nullptr));

    // Measure candidate-first sampling with LLGuidance.
    auto llg_params = sp;
    llg_params.grammar = {COMMON_GRAMMAR_TYPE_USER, llg_rule};

    common_sampler_ptr guided(common_sampler_init(model, llg_params));
    check_metrics(guided.get(), 0, 0, 0);

    set_logits(llg_allowed, llg_denied);
    GGML_ASSERT(common_sampler_sample(guided.get(), ctx, -1) == llg_allowed);
    check_metrics(guided.get(), 1, 1, 0);

    set_logits(llg_denied, llg_allowed);
    GGML_ASSERT(common_sampler_sample(guided.get(), ctx, -1) == llg_allowed);
    check_metrics(guided.get(), 2, 2, 1);

    // Grammar-first sampling must not count candidate-first checks.
    common_sampler_ptr guided_first(common_sampler_init(model, llg_params));
    GGML_ASSERT(common_sampler_sample(guided_first.get(), ctx, -1, true) == llg_allowed);
    check_metrics(guided_first.get(), 1, 0, 0);
#endif
}

int main(int argc, char ** argv) {
    common_params params;
    params.n_ctx = 128;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    llama_backend_init();
    test_sampler_metrics(params);
    llama_backend_free();

    printf("All sampler metrics tests passed.\n");
    return 0;
}
