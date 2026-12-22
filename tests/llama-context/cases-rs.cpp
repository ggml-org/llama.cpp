// recurrent state cases

#include "test-case.h"

#include "test-log.h"
#include "test-util.h"

#include "common.h"

#include "../../src/llama-ext.h" // llama_arch_from_string

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

// roll back multiple sequences, then replay them in a single batch whose per-seq token count exceeds n_ubatch: each
// seq's replay spans several ubatches while its rollback restore is still pending. Compared against a reference context
// that never advanced past the rollback point and decodes the identical replay batch. Only the first replayed token of
// each seq is compared.
struct case_multi_seq_split_replay : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "replay"; }

    const char * description() const override {
        return "replay rolled-back sequences in a batch wider than n_ubatch, against a reference context";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr uint32_t  n_seqs     = 2;
        constexpr uint32_t  n_ubatch   = 16;
        constexpr uint32_t  n_prompt   = 20;
        constexpr uint32_t  n_rollback = 3;
        constexpr uint32_t  n_replay   = 40; // > n_ubatch so each seq spans multiple ubatches
        constexpr llama_pos p0         = n_prompt - n_rollback;

        // both contexts have the same layout, only what they decode differs
        const auto make_ctx_multi = [&]() {
            ctx_opts opts;
            opts.n_ctx      = 512;
            opts.n_batch    = 256;
            opts.n_ubatch   = n_ubatch;
            opts.n_seq_max  = n_seqs;
            opts.n_rs_seq   = 8;
            opts.kv_unified = 0;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx_roll = make_ctx_multi();
        llama_context_ptr ctx_ref  = make_ctx_multi();
        if (!ctx_roll || !ctx_ref) {
            return case_result::fail();
        }

        if (llama_n_rs_seq(ctx_roll.get()) < n_rollback) {
            return case_result::skip("n_rs_seq is too small");
        }

        const auto tok = [&](uint32_t seq, llama_pos pos) {
            return gen_token(n_vocab, (llama_seq_id) seq, pos);
        };

        bool ok = true;

        // keep the anchor at p0 - 1 when rolling back the tail
        for (uint32_t s = 0; s < n_seqs && ok; ++s) {
            ok = ok && decode_gen(ctx_roll.get(), n_vocab, (llama_seq_id) s, 0, (llama_pos) p0 - 1);
            ok = ok && decode_gen(ctx_ref.get(),  n_vocab, (llama_seq_id) s, 0, (llama_pos) p0 - 1);

            ok = ok && decode_gen(ctx_roll.get(), n_vocab, (llama_seq_id) s, (llama_pos) p0 - 1, (llama_pos) n_prompt);
            ok = ok && decode_gen(ctx_ref.get(),  n_vocab, (llama_seq_id) s, (llama_pos) p0 - 1, (llama_pos) p0);

            ok = ok && llama_memory_seq_rm(llama_get_memory(ctx_roll.get()), (llama_seq_id) s, p0, -1);

            // a second partial removal while one is pending must be refused
            ok = ok && !llama_memory_seq_rm(llama_get_memory(ctx_roll.get()), (llama_seq_id) s, p0 - 1, -1);
        }
        CTX_REQUIRE(ok, "the multi-seq prefill / rollback failed");

        // all seqs replay in a single batch
        const auto decode_replay = [&](llama_context * ctx) {
            common_batch batch(ctx);
            for (uint32_t s = 0; s < n_seqs; ++s) {
                for (uint32_t i = 0; i < n_replay; ++i) {
                    const llama_pos pos = p0 + (llama_pos) i;
                    batch.add(tok(s, pos), pos, (llama_seq_id) s, true);
                }
            }
            return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        };

        ok = decode_replay(ctx_roll.get()) && decode_replay(ctx_ref.get());
        CTX_REQUIRE(ok, "the multi-seq replay decode failed");

        // the first replayed token of each seq reads the state right after the rollback, so its
        //   logits should match; the later tokens are not compared because small state
        //   differences at the start grow with each replayed token
        // random dummy models can still drift up to ~1.7e-5, so the bound is 1e-4
        constexpr float nmse_eps = 1e-4f;

        logits_diff diff;
        for (uint32_t s = 0; s < n_seqs; ++s) {
            const uint32_t i = s*n_replay; // first replayed token of this seq

            const float * l_roll = llama_get_logits_ith(ctx_roll.get(), i);
            const float * l_ref  = llama_get_logits_ith(ctx_ref.get(),  i);
            if (l_roll == nullptr || l_ref == nullptr) {
                TLOG_ERR("%s: missing multi-seq logits at index %u\n", __func__, i);
                return case_result::fail();
            }

            diff.add(l_roll, l_ref, n_vocab);
        }

        CTX_REQUIRE(diff.nmse() <= nmse_eps,
                "multi-seq split replay logits mismatch (max diff " + std::to_string(diff.diff_max) +
                ", nmse " + std::to_string(diff.nmse()) + ", first difference at index " + std::to_string(diff.i_first) + ")");

        TLOG_INF("%s: multi-seq split replay matched (max diff %g, nmse %g)\n", __func__, (double) diff.diff_max, diff.nmse());

        // the replay above can leave the 2 contexts in slightly different states, and the tail
        //   below assumes they start from the same state - so copy the roll state into ref
        for (uint32_t s = 0; s < n_seqs && ok; ++s) {
            std::vector<uint8_t> state;

            ok = ok && get_seq_state(ctx_roll.get(), (llama_seq_id) s, 0, state);
            ok = ok && set_seq_state(ctx_ref.get(),  (llama_seq_id) s, 0, state);

            // do a second round of state save/load to negate any SWA-positioning effects
            if (ok) {
                std::vector<uint8_t> restored;
                ok = ok && get_seq_state(ctx_ref.get(), (llama_seq_id) s, 0, restored);

                // what was loaded into ref must come back out bit-identical
                CTX_REQUIRE(ok && state == restored,
                        "the seq " + std::to_string(s) + " state did not round-trip bit-exact (sizes " +
                        std::to_string(state.size()) + "/" + std::to_string(restored.size()) + ")");

                ok = ok && set_seq_state(ctx_roll.get(), (llama_seq_id) s, 0, restored);
            }
        }
        CTX_REQUIRE(ok, "the multi-seq state copy failed");

        // seq-1-only decodes must be independent of seq 0's content: diverge seq 0
        //   in ctx_ref only, then compare identical seq-1-only continuations
        constexpr uint32_t n_tail = 4;

        {
            common_batch batch_tail(ctx_ref.get());
            for (uint32_t i = 0; i < n_tail; ++i) {
                const llama_pos pos = p0 + (llama_pos) (n_replay + i);
                batch_tail.add(tok(0, pos + 7), pos, 0, false);
            }
            ok = llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, batch_tail.get()) == 0;
        }

        logits_diff diff_tail;
        for (uint32_t i = 0; i < n_tail && ok; ++i) {
            const llama_pos pos = p0 + (llama_pos) (n_replay + i);
            ok = decode_one(ctx_roll.get(), tok(1, pos), pos, 1) &&
                 decode_one(ctx_ref.get(),  tok(1, pos), pos, 1);
            if (!ok) {
                break;
            }

            const float * l_roll = llama_get_logits_ith(ctx_roll.get(), 0);
            const float * l_ref  = llama_get_logits_ith(ctx_ref.get(),  0);
            if (l_roll == nullptr || l_ref == nullptr) {
                TLOG_ERR("%s: missing tail logits at step %u\n", __func__, i);
                return case_result::fail();
            }

            diff_tail.add(l_roll, l_ref, n_vocab);
        }

        CTX_REQUIRE(ok && diff_tail.nmse() <= 0.0f,
                "a seq-1-only decode leaked the state of seq 0 (nmse " + std::to_string(diff_tail.nmse()) + ")");

        TLOG_INF("%s: seq-1-only decode is independent of seq 0 (max diff %g, nmse %g)\n",
                __func__, (double) diff_tail.diff_max, diff_tail.nmse());

        return case_result::pass();
    }
};

// Compare every candidate and the continuation after rollback with the ordinary scan.
struct case_mamba_replay : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }
    const char * name() const override { return "mamba_replay"; }
    const char * description() const override { return "replay the accepted Mamba-2 prefixes of two sequences"; }

    case_result run(model_run & mr) const override {
        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        const llm_arch arch = llama_arch_from_string(arch_name);
        if (!llm_arch_uses_mamba2(arch)) {
            return case_result::skip("Mamba-2 rollback is unavailable");
        }

        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        constexpr llama_pos n_prompt = 8;
        constexpr llama_pos n_stage  = 5;
        ctx_opts opts;
        opts.n_ctx      = 512;
        opts.n_batch    = 16;
        opts.n_ubatch   = 16;
        opts.n_seq_max  = 3;
        opts.kv_unified = 1;
        opts.n_rs_seq   = n_stage - 1;
        opts.fill       = mr.fill;

        common_params params = mr.params;
        params.use_replayssm = true;
        params.replayssm_buffer_len = 16;
        auto replay = make_ctx(mr.model, params, opts);
        params.use_replayssm = false;
        auto dense = make_ctx(mr.model, params, opts);
        CTX_REQUIRE(replay && dense, "could not create the verification contexts");
        if (llama_n_rs_seq(dense.get()) == 0) {
            return case_result::skip("recurrent rollback is unavailable");
        }

        for (auto * ctx : { replay.get(), dense.get() }) {
            for (llama_seq_id s = 0; s < 2; ++s) {
                CTX_REQUIRE(decode_gen(ctx, n_vocab, s, 0, n_prompt), "prefill failed");
            }
        }
        const auto flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
        // In round five, 12 + 4 fits the first slot's window and 13 + 4 flushes the second.
        const int keep[][2] = { {2, 3}, {4, 4}, {4, 4}, {2, 2}, {1, 3}, {4, 4}, {3, 3}, {1, 1} };
        llama_pos pos[2] = { n_prompt, n_prompt };
        int round = 0;
        for (const auto & prefix : keep) {
            const int n_verify = round == 6 ? n_stage : 4;
            for (auto * ctx : { replay.get(), dense.get() }) {
                common_batch batch(ctx);
                for (llama_seq_id s = 0; s < 2; ++s) {
                    for (llama_pos t = 0; t < n_verify; ++t) {
                        const llama_token token = gen_token(n_vocab, s, pos[s] + t + round);
                        batch.add(token, pos[s] + t, s, true);
                    }
                }
                auto * b = batch.get();
                CTX_REQUIRE(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0, "verification failed");
            }
            for (llama_seq_id s = 0; s < 2; ++s) {
                for (int t = 0; t < n_verify; ++t) {
                    const int row = s*n_verify + t;
                    const float * a = llama_get_logits_ith(replay.get(), row);
                    const float * b = llama_get_logits_ith(dense.get(), row);
                    CTX_REQUIRE(a && b && std::equal(a, a + n_vocab, b), "replay logits differ from ordinary rollback");
                }
                pos[s] += prefix[s];
                if (prefix[s] < n_verify) {
                    for (auto * ctx : { replay.get(), dense.get() }) {
                        CTX_REQUIRE(llama_memory_seq_rm(llama_get_memory(ctx), s, pos[s], -1), "rollback failed");
                    }
                }
            }
            if (round == 4) {
                // The first sequence kept its 12 rows. The second folded its 13 before the new block.
                const auto size = [&](int s) { return llama_state_seq_get_size_ext(replay.get(), s, flags); };
                CTX_REQUIRE(size(0) > size(1), "exact fit or overflow kept the wrong history");
            }
            if (round++ == 0) {
                std::vector<uint8_t> short_prefix, long_prefix;
                auto * ctx = replay.get();
                CTX_REQUIRE(get_seq_state(ctx, 0, flags, short_prefix) && get_seq_state(ctx, 1, flags, long_prefix), "could not save the two prefixes");
                CTX_REQUIRE(short_prefix.size() < long_prefix.size(), "the shorter prefix must use fewer bytes");
                CTX_REQUIRE(set_seq_state(ctx, 0, flags, long_prefix) && set_seq_state(ctx, 0, flags, short_prefix) &&
                            set_seq_state(ctx, 1, flags, long_prefix), "could not restore the pending prefixes");
            }
        }

        // Move sequence 2 across a freed slot. A new sequence must start with no pending rows.
        auto * ctx = replay.get();
        CTX_REQUIRE(decode_gen(ctx, n_vocab, 2, 0, 1), "could not fill the last slot");
        const size_t fresh = llama_state_seq_get_size_ext(ctx, 2, flags);
        CTX_REQUIRE(llama_memory_seq_rm(llama_get_memory(ctx), 1, -1, -1), "could not free the middle slot");
        common_batch batch(ctx);
        batch.add(gen_token(n_vocab, 0, pos[0]), pos[0], 0, false);
        batch.add(gen_token(n_vocab, 2, 1), 1, 2, false);
        CTX_REQUIRE(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "slot move failed");
        CTX_REQUIRE(decode_gen(ctx, n_vocab, 1, 0, 1) && fresh && llama_state_seq_get_size_ext(ctx, 1, flags) == fresh,
                    "a reused slot inherited pending rows");

        return case_result::pass();
    }
};

// save a rolled-back single-seq state, restore it into a fresh and into a dirty context, and
// verify exact logit matches on replay
struct case_rollback : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "rollback"; }

    const char * description() const override {
        return "a rolled-back recurrent state restores into fresh and dirty contexts with identical replay";
    }

    case_result run(model_run & mr) const override {
        const llama_vocab * vocab   = llama_model_get_vocab(mr.model);
        const int           n_vocab = llama_vocab_n_tokens(vocab);

        const auto make_rs_ctx = [&]() {
            ctx_opts opts;
            opts.n_seq_max = 1;
            opts.n_rs_seq  = 8;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx_src = make_rs_ctx();
        llama_context_ptr ctx_dst = make_rs_ctx();
        if (!ctx_src || !ctx_dst) {
            return case_result::fail();
        }

        const uint32_t n_rs_seq = llama_n_rs_seq(ctx_src.get());
        if (n_rs_seq == 0) {
            return case_result::skip("n_rs_seq is disabled");
        }

        constexpr uint32_t n_rollback = 3;
        if (n_rs_seq < n_rollback) {
            return case_result::skip("n_rs_seq is too small");
        }

        llama_tokens tokens;
        if (!mr.has_vocab()) {
            tokens = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        } else {
            tokens = common_tokenize(ctx_src.get(), "The quick brown fox jumps over the lazy dog", true);
        }
        if (tokens.empty()) {
            TLOG_ERR("%s: not enough prompt tokens\n", __func__);
            return case_result::fail();
        }
        tokens.resize(n_rs_seq + 1, tokens.back());

        const llama_pos rollback_pos = (llama_pos) tokens.size() - n_rollback;

        // Decode the full prompt on the source, then roll back three positions.
        // Replaying them crosses DSV4's ratio-4 compressor boundary.
        // Rollback leaves the recurrent memory in a snapshot state (rs_idx != 0).
        if (!decode_tokens(ctx_src.get(), tokens)) {
            TLOG_ERR("%s: failed to decode the prompt\n", __func__);
            return case_result::fail();
        }
        if (!llama_memory_seq_rm(llama_get_memory(ctx_src.get()), 0, rollback_pos, -1)) {
            TLOG_ERR("%s: rollback failed\n", __func__);
            return case_result::fail();
        }

        // Save the rolled-back state and restore it into a fresh context.
        common_prompt_checkpoint ckpt;
        ckpt.update_tgt(ctx_src.get(), 0, 0);
        ckpt.load_tgt(ctx_dst.get(), 0, 0);

        // exact match - the same context configuration replaying the same tokens
        constexpr float nmse_eps = 0.0;

        std::vector<std::vector<float>> logits_src_replay(n_rollback);
        for (uint32_t i = 0; i < n_rollback; ++i) {
            const llama_pos pos = rollback_pos + i;
            if (!decode_one(ctx_src.get(), tokens[pos], pos) ||
                !decode_one(ctx_dst.get(), tokens[pos], pos)) {
                TLOG_ERR("%s: replay failed at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const float * logits_src = llama_get_logits_ith(ctx_src.get(), 0);
            const float * logits_dst = llama_get_logits_ith(ctx_dst.get(), 0);
            if (logits_src == nullptr || logits_dst == nullptr) {
                TLOG_ERR("%s: missing replay logits at position %d\n", __func__, pos);
                return case_result::fail();
            }

            logits_src_replay[i].assign(logits_src, logits_src + n_vocab);

            const logits_diff diff = compare_logits(logits_src, logits_dst, n_vocab);
            CTX_REQUIRE(diff.nmse() <= nmse_eps,
                    "replay logits mismatch at position " + std::to_string(pos) + ", nmse " + std::to_string(diff.nmse()));
        }

        // the replay ran in single-token ubatches, which hold no snapshot that deep
        CTX_REQUIRE(!llama_memory_seq_rm(llama_get_memory(ctx_src.get()), 0, rollback_pos, -1) &&
                    !llama_memory_seq_rm(llama_get_memory(ctx_dst.get()), 0, rollback_pos, -1),
                "a rollback past the snapshots of single-token ubatches was accepted");

        // Repeat the load into a context that already has its own rollback state:
        // groups 1..n_rs_seq hold a different prompt's history, and rs_idx[0] is
        // non-zero at load time. The restore must wipe that state and still match.
        llama_context_ptr ctx_dirty = make_rs_ctx();
        if (!ctx_dirty) {
            return case_result::fail();
        }

        llama_tokens noise = tokens;
        for (auto & tok : noise) {
            tok = (tok + 1) % n_vocab;
            if (tok < 0) {
                tok = 0;
            }
        }
        if (!decode_tokens(ctx_dirty.get(), noise)) {
            TLOG_ERR("%s: failed to decode the dirty prompt\n", __func__);
            return case_result::fail();
        }
        if (!llama_memory_seq_rm(llama_get_memory(ctx_dirty.get()), 0, rollback_pos, -1)) {
            TLOG_ERR("%s: dirty rollback failed\n", __func__);
            return case_result::fail();
        }

        ckpt.load_tgt(ctx_dirty.get(), 0, 0);

        for (uint32_t i = 0; i < n_rollback; ++i) {
            const llama_pos pos = rollback_pos + i;
            if (!decode_one(ctx_dirty.get(), tokens[pos], pos)) {
                TLOG_ERR("%s: dirty replay failed at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const float * logits_dirty = llama_get_logits_ith(ctx_dirty.get(), 0);
            if (logits_dirty == nullptr) {
                TLOG_ERR("%s: missing dirty logits at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const logits_diff diff = compare_logits(logits_src_replay[i].data(), logits_dirty, n_vocab);
            CTX_REQUIRE(diff.nmse() <= nmse_eps,
                    "dirty-ctx logits mismatch at position " + std::to_string(pos) + ", nmse " + std::to_string(diff.nmse()));
        }

        TLOG_INF("%s: recurrent rollback checkpoint restored successfully\n", __func__);

        return case_result::pass();
    }
};

// after a ubatch of n tokens, probe rollbacks from deepest to shallowest: every rollback past the
// snapshots that ubatch guarantees is refused and the deepest guaranteed one is accepted
struct case_rollback_bound : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "rollback_bound"; }

    const char * description() const override {
        return "seq_rm accepts exactly the rollbacks whose snapshots the last ubatch wrote";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr llama_pos n_prefix = 16;

        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        const llm_arch arch = llama_arch_from_string(arch_name);

        // the DSV4 cache rebuilds snapshot d from the state before the ubatch, so d <= n is exact;
        // the recurrent memory gets snapshots 0..n-1 from ggml_ssm_scan, only for n <= n_rs_seq + 1
        const bool from_ubatch_start = arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41;

        const auto make_ctx = [&]() {
            ctx_opts opts;
            opts.n_batch   = 64;
            opts.n_ubatch  = 64;
            opts.n_seq_max = 1;
            opts.n_rs_seq  = 8;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx = make_ctx();
        if (!ctx) {
            return case_result::fail();
        }

        const uint32_t n_rs_seq = llama_n_rs_seq(ctx.get());
        if (n_rs_seq == 0) {
            return case_result::skip("n_rs_seq is disabled");
        }

        for (const uint32_t n : { 1u, 2u, n_rs_seq + 1, n_rs_seq + 2 }) {
            const uint32_t r_max = from_ubatch_start ? std::min(n, n_rs_seq) : (n <= n_rs_seq + 1 ? n - 1 : 0);

            ctx = make_ctx();
            if (!ctx) {
                return case_result::fail();
            }

            const llama_pos pos_end = n_prefix + (llama_pos) n;

            CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, 0, 0, n_prefix) &&
                        decode_gen(ctx.get(), n_vocab, 0, n_prefix, pos_end),
                    "the prefix / ubatch decode failed");

            for (uint32_t r = n_rs_seq + 1; r > r_max; --r) {
                CTX_REQUIRE(!llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, pos_end - (llama_pos) r, -1),
                        "rollback " + std::to_string(r) + " after a " + std::to_string(n) + "-token ubatch was accepted");
            }

            if (r_max > 0) {
                CTX_REQUIRE(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, pos_end - (llama_pos) r_max, -1),
                        "rollback " + std::to_string(r_max) + " after a " + std::to_string(n) + "-token ubatch was refused");
            }
        }

        TLOG_INF("%s: rollback bounds hold for ubatches of 1, 2, %u and %u tokens\n", __func__, n_rs_seq + 1, n_rs_seq + 2);

        return case_result::pass();
    }
};

// decode a prompt into seq 0, share its cells with the other sequences, then keep decoding all of them
struct case_shared_seq_reserve : ctx_test {
    enum share_mode {
        SHARE_CP,          // seq_cp of the prompt
        SHARE_CP_FULL,     // same, and the sequences hold more tokens together than the cache has cells
        SHARE_TOKENS_FULL, // same, with the prompt decoded as tokens of all the sequences
    };

    explicit case_shared_seq_reserve(share_mode mode_) : mode(mode_) {}

    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override {
        return mode == SHARE_CP ? "shared" : mode == SHARE_CP_FULL ? "shared_full" : "shared_tokens";
    }

    const char * description() const override {
        return mode == SHARE_CP      ? "sequences sharing cells keep decoding correctly after a seq_cp" :
               mode == SHARE_CP_FULL ? "sequences sharing most cells of the cache keep decoding correctly after a seq_cp" :
                                       "sequences sharing most cells of the cache keep decoding correctly after tokens of all sequences";
    }

    std::string skip_reason(model_run & mr) const override {
        if (arch_reserves_single_seq(mr.model)) {
            return "the shared-seq batch is a multi-seq graph";
        }

        if (mode == SHARE_TOKENS_FULL) {
            char arch_name[64] = {};
            llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));

            // of the models with a pool list per sequence, qwen4exp does not take such tokens (PLE n-gram embeddings)
            if (llama_arch_from_string(arch_name) != LLM_ARCH_GLM5_NEXT) {
                return "covers the pool list of glm5-next";
            }
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        const bool full = mode != SHARE_CP;

        const uint32_t n_seqs     = full ? 4 : 2;
        const uint32_t n_prompt   = full ? 192 : 128;
        const uint32_t n_continue = full ? 16 : 32;

        ctx_opts opts;
        opts.n_ctx      = 256;
        opts.n_batch    = 256;
        opts.n_ubatch   = 64;
        opts.n_seq_max  = n_seqs;
        opts.kv_unified = 1; // only a unified cache shares cells on seq_cp

        auto ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }

        if (mode == SHARE_TOKENS_FULL) {
            std::vector<llama_seq_id> seq_ids(n_seqs);
            std::iota(seq_ids.begin(), seq_ids.end(), 0);

            common_batch batch(ctx.get());
            for (llama_pos pos = 0; pos < (llama_pos) n_prompt; ++pos) {
                batch.add(gen_token(n_vocab, 0, pos), pos, seq_ids, false);
            }
            CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "shared prompt decode failed");
        } else {
            if (!decode_gen(ctx.get(), n_vocab, 0, 0, (llama_pos) n_prompt)) {
                TLOG_ERR("%s: prompt decode failed\n", __func__);
                return case_result::fail();
            }

            // this is what llama-batched-bench does for -pps
            for (uint32_t s = 1; s < n_seqs; ++s) {
                llama_memory_seq_cp(llama_get_memory(ctx.get()), 0, (llama_seq_id) s, -1, -1);
            }
        }

        for (uint32_t i = 0; i < n_continue; ++i) {
            const llama_pos pos = (llama_pos) (n_prompt + i);

            common_batch batch(ctx.get());
            for (uint32_t s = 0; s < n_seqs; ++s) {
                batch.add(gen_token(n_vocab, (llama_seq_id) s, pos), pos, (llama_seq_id) s, true);
            }
            CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
                    "shared-seq decode failed at step " + std::to_string(i));

            for (uint32_t s = 0; s < n_seqs; ++s) {
                const float * logits = llama_get_logits_ith(ctx.get(), (int) s);
                if (logits == nullptr) {
                    TLOG_ERR("%s: missing shared-seq logits at index %u\n", __func__, s);
                    return case_result::fail();
                }

                bool finite = true;
                for (int t_ = 0; t_ < n_vocab; ++t_) {
                    finite = finite && std::isfinite(logits[t_]);
                }

                CTX_REQUIRE(finite, "non-finite shared-seq logit at step " + std::to_string(i) + ", seq " + std::to_string(s));
            }
        }

        TLOG_INF("%s: shared-seq decode succeeded (%u tokens after the shared prompt)\n", __func__, n_continue*n_seqs);

        return case_result::pass();
    }

    const share_mode mode;
};

// decode, clear the memory without wiping it and decode again: the first ubatch after the clear reads zeroed states, the
// next ones read the states in place. Compared token by token against a fresh context.
struct case_clear : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "clear"; }

    const char * description() const override {
        return "decoding after a memory clear matches a fresh context";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        ctx_opts opts;
        opts.n_ctx     = 64;
        opts.n_batch   = 32;
        opts.n_seq_max = 1;

        llama_context_ptr ctx     = mr.ctx(opts);
        llama_context_ptr ctx_ref = mr.ctx(opts);
        if (!ctx || !ctx_ref) {
            return case_result::fail();
        }

        CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, 0, 0, 16), "the prompt decode failed");

        llama_memory_clear(llama_get_memory(ctx.get()), false);

        for (llama_pos pos = 0; pos < 4; ++pos) {
            const llama_token tok = gen_token(n_vocab, 0, pos);

            std::vector<float> logits;
            std::vector<float> logits_ref;
            CTX_REQUIRE(decode_one(ctx.get(), tok, pos) && decode_one(ctx_ref.get(), tok, pos) &&
                        get_current_logits(ctx.get(), logits) && get_current_logits(ctx_ref.get(), logits_ref),
                    "the replay decode failed at pos " + std::to_string(pos));

            const logits_diff diff = compare_logits(logits.data(), logits_ref.data(), logits.size());
            CTX_REQUIRE(diff.nmse() <= NMSE_THRESHOLD,
                    "decoding after a clear differs from a fresh context at pos " + std::to_string(pos) +
                    " (nmse " + std::to_string(diff.nmse()) + ")");
        }

        return case_result::pass();
    }
};

// Verify the second branch, then continue from its committed endpoint.
struct case_tree_verify : ctx_test {
    bool uses_fill() const override { return false; } // compares complete decode paths, independently of cache initialization
    test_group group() const override { return TEST_GROUP_RS; }
    const char * name() const override { return "tree-verify"; }
    const char * description() const override { return "compare a branched tree and its continuation to ordinary decoding"; }

    std::string skip_reason(model_run & mr) const override {
        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        const llm_arch arch = llama_arch_from_string(arch_name);
        if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE ||
                (arch == LLM_ARCH_LLAMA && llama_model_n_swa(mr.model) == 0)) {
            return "";
        }
        return "requires Nemotron-H or Llama with full attention";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        constexpr llama_pos root = 5;
        constexpr int32_t parents[] = { -1, 0, 0, 2, 1 };
        constexpr int path[] = { 0, 2, 3 };
        constexpr int causal_order[] = { 0, 2, 3, 1, 4 }; // the two unused tokens follow the accepted path
        ctx_opts opts;
        opts.n_ctx = 64;
        opts.n_batch = opts.n_ubatch = 8;
        opts.n_seq_max = 2;
        opts.n_rs_seq = 4;
        opts.kv_unified = 1;

        // Reserve the siblings' cells for sequence 1 only, then share the ordinary path.
        // Compact attention lists a union of sequences in cell order. This puts the path
        // in the same reduction lanes as the tree, while sequence 0 masks the extra keys.
        const std::vector<llama_seq_id> shared = { 0, 1 };
        auto reserve_path_slots = [&](llama_context * ctx) {
            if (!decode_gen(ctx, n_vocab, 1, 0, std::size(parents))) {
                return false;
            }
            auto mem = llama_get_memory(ctx);
            for (int node : path) {
                if (!llama_memory_seq_rm(mem, 1, node, node + 1)) {
                    return false;
                }
            }
            llama_memory_seq_cp(mem, 0, 1, 0, root);
            return true;
        };

        // Decode the same path one token at a time to measure ordinary batching variation.
        std::vector<float> single;
        {
            auto ctx = mr.ctx(opts);
            CTX_REQUIRE(ctx && decode_gen(ctx.get(), n_vocab, 0, 0, root), "single-token prefix decode failed");
            CTX_REQUIRE(reserve_path_slots(ctx.get()), "could not reserve single-token KV slots");
            llama_pos pos = root;
            for (int node : path) {
                common_batch batch(ctx.get());
                batch.add(gen_token(n_vocab, 0, root + node), pos, shared, true);
                CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "single-token path decode failed");
                ++pos;
            }
            CTX_REQUIRE(get_current_logits(ctx.get(), single), "missing single-token endpoint logits");
            CTX_REQUIRE(llama_memory_seq_rm(llama_get_memory(ctx.get()), 1, 0, -1), "could not release single-token reference sequence");
            CTX_REQUIRE(decode_one(ctx.get(), gen_token(n_vocab, 0, 20), pos), "single-token continuation decode failed");
            std::vector<float> continuation;
            CTX_REQUIRE(get_current_logits(ctx.get(), continuation), "missing single-token continuation logits");
            single.insert(single.end(), continuation.begin(), continuation.end());
        }

        // Compare the endpoint and the first ordinary token after it. A second pass changes
        // the rejected sibling and its child to test that neither affects the committed path.
        std::vector<float> causal[2], tree[2];
        for (int changed = 0; changed < 2; ++changed) {
            for (bool branched : { false, true }) {
                auto ctx = mr.ctx(opts);
                CTX_REQUIRE(ctx && decode_gen(ctx.get(), n_vocab, 0, 0, root), "tree prefix decode failed");
                auto mem = llama_get_memory(ctx.get());
                if (!branched) {
                    CTX_REQUIRE(reserve_path_slots(ctx.get()), "could not reserve causal reference KV slots");
                }
                common_batch batch(ctx.get());
                for (int i = 0; i < 5; ++i) {
                    const int node = branched ? i : causal_order[i];
                    const int offset = changed && (node == 1 || node == 4) ? 10 : 0;
                    const llama_token token = gen_token(n_vocab, 0, root + node + offset);
                    if (branched) {
                        batch.add(token, root + i, 0, true);
                    } else {
                        batch.add(token, root + i, shared, true);
                    }
                }
                if (branched) {
                    CTX_REQUIRE(batch.set_parent(0, parents[0]), "could not set tree root");
                    CTX_REQUIRE(!batch.set_parent(1, -1), "accepted a second root");
                    CTX_REQUIRE(!batch.set_parent(1, 1), "accepted a self-parent");
                    for (int i = 1; i < batch.size(); ++i) {
                        CTX_REQUIRE(batch.set_parent(i, parents[i]), "could not set tree parent");
                    }
                }
                CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "tree or causal reference decode failed");
                const float * endpoint = llama_get_logits_ith(ctx.get(), branched ? 3 : 2);
                CTX_REQUIRE(endpoint, "missing endpoint logits");
                auto & out = branched ? tree[changed] : causal[changed];
                out.assign(endpoint, endpoint + n_vocab);
                if (branched) {
                    CTX_REQUIRE(!llama_memory_seq_commit_path(ctx.get(), 1, root + 3, 3), "accepted the wrong sequence");
                    CTX_REQUIRE(!llama_memory_seq_commit_path(ctx.get(), 0, root + 4, 3), "accepted the wrong next position");
                    CTX_REQUIRE(!llama_memory_seq_commit_path(ctx.get(), 0, root + 3, batch.size()), "accepted an invalid leaf");
                } else {
                    CTX_REQUIRE(llama_memory_seq_rm(mem, 1, 0, -1), "could not release reference sequence");
                }
                CTX_REQUIRE(llama_memory_seq_commit_path(ctx.get(), 0, root + 3, branched ? 3 : -1), "path commit failed");
                CTX_REQUIRE(llama_memory_seq_pos_max(mem, 0) == root + 2, "unexpected committed position");
                CTX_REQUIRE(decode_one(ctx.get(), gen_token(n_vocab, 0, 20), root + 3), "continuation decode failed");
                std::vector<float> continuation;
                CTX_REQUIRE(get_current_logits(ctx.get(), continuation), "missing continuation logits");
                out.insert(out.end(), continuation.begin(), continuation.end());

                if (branched && !changed) {
                    // A failed request can discard the entire sequence and reuse the context.
                    batch.clear();
                    batch.add(gen_token(n_vocab, 0, 21), root + 4, 0, true);
                    CTX_REQUIRE(batch.set_parent(0, -1), "could not set pending root");
                    CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "pending decode failed");
                    CTX_REQUIRE(llama_memory_seq_rm(mem, 0, 0, -1), "failed to discard pending sequence");
                    CTX_REQUIRE(decode_one(ctx.get(), gen_token(n_vocab, 0, 22), 0), "decode after discard failed");
                }
            }
        }
        for (size_t offset : { size_t(0), size_t(n_vocab) }) {
            auto error = [&](const std::vector<float> & first, const std::vector<float> & second) {
                return compare_logits(first.data() + offset, second.data() + offset, n_vocab).nmse();
            };
            // Quantized MoE kernels can also vary with the other rows of an ordinary batch.
            const double padding = error(causal[0], causal[1]);
            CTX_REQUIRE(std::isfinite(padding), "non-finite causal reference");
            CTX_REQUIRE(error(tree[0], tree[1]) <= padding + NMSE_THRESHOLD, "rejected siblings changed the accepted path");
            for (int changed = 0; changed < 2; ++changed) {
                const double batching = error(causal[changed], single);
                const double observed = error(causal[changed], tree[changed]);
                const double limit = std::max(padding, batching) + NMSE_THRESHOLD;
                CTX_REQUIRE(std::isfinite(batching) && observed <= limit,
                        string_format("tree %s (changed=%d) NMSE %.9g, limit %.9g (ordinary batch/single %.9g, padding %.9g)",
                                offset == 0 ? "endpoint" : "continuation", changed, observed, limit, batching, padding));
            }
        }

        // Keep the eight-row graph live while changing its parent table from a branch to a chain.
        // An ordinary decode of the same second batch supplies the reference for that chain.
        opts.n_batch = opts.n_ubatch = 16;
        opts.n_seq_max = 1;
        opts.n_rs_seq = 7;
        constexpr int32_t branch[] = { -1, 0, 1, 0, 3, 2, 3, 5 };
        constexpr int32_t chain[]  = { -1, 0, 1, 2, 3, 4, 5, 6 };
        std::vector<float> reference;
        for (bool use_tree : { false, true }) {
            auto ctx = mr.ctx(opts);
            CTX_REQUIRE(ctx && decode_gen(ctx.get(), n_vocab, 0, 0, root), "full-width prefix decode failed");
            llama_set_tree_history(ctx.get(), true);
            common_batch batch(ctx.get());
            for (int i = 0; i < 8; ++i) {
                batch.add(gen_token(n_vocab, 0, root + i), root + i, 0, true);
            }
            for (int i = 0; i < batch.size(); ++i) {
                CTX_REQUIRE(batch.set_parent(i, branch[i]), "could not set full-width branch parent");
            }
            CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "full-width branch decode failed");
            CTX_REQUIRE(llama_memory_seq_commit_path(ctx.get(), 0, root + 1, 0), "full-width branch commit failed");
            batch.clear();
            for (int i = 0; i < 8; ++i) {
                batch.add(gen_token(n_vocab, 0, root + 1 + i), root + 1 + i, 0, true);
            }
            const int reused = llama_perf_context(ctx.get()).n_reused;
            if (use_tree) {
                for (int i = 0; i < batch.size(); ++i) {
                    CTX_REQUIRE(batch.set_parent(i, chain[i]), "could not set full-width chain parent");
                }
                CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "full-width tree chain decode failed");
                CTX_REQUIRE(llama_perf_context(ctx.get()).n_reused == reused + 1, "full-width graph rebuilt for a chain");
            } else {
                CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "full-width ordinary chain decode failed");
            }
            const bool expect_rows = use_tree && n_vocab >= LLAMA_TREE_HISTORY_WIDTH && n_vocab <= (1 << 24);
            CTX_REQUIRE((llama_get_tree_history(ctx.get()) != nullptr) == expect_rows, "unexpected history output");
            const float * logits = llama_get_logits_ith(ctx.get(), 7);
            CTX_REQUIRE(logits, "missing full-width endpoint logits");
            if (use_tree) {
                CTX_REQUIRE(llama_memory_seq_commit_path(ctx.get(), 0, root + 9, 7), "full-width chain commit failed");
                CTX_REQUIRE(compare_logits(logits, reference.data(), n_vocab).nmse() <= NMSE_THRESHOLD,
                            "reused chain logits differ from an ordinary batch");
            } else {
                reference.assign(logits, logits + n_vocab);
            }
        }
        return case_result::pass();
    }
};

std::vector<ctx_test_ptr> make_rs_cases() {
    std::vector<ctx_test_ptr> cases;

    cases.push_back(std::make_unique<case_rollback>());
    cases.push_back(std::make_unique<case_rollback_bound>());
    cases.push_back(std::make_unique<case_multi_seq_split_replay>());
    cases.push_back(std::make_unique<case_mamba_replay>());
    cases.push_back(std::make_unique<case_shared_seq_reserve>(case_shared_seq_reserve::SHARE_CP));
    cases.push_back(std::make_unique<case_shared_seq_reserve>(case_shared_seq_reserve::SHARE_CP_FULL));
    cases.push_back(std::make_unique<case_shared_seq_reserve>(case_shared_seq_reserve::SHARE_TOKENS_FULL));
    cases.push_back(std::make_unique<case_clear>());
    cases.push_back(std::make_unique<case_tree_verify>());

    return cases;
}
