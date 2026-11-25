// recurrent state cases

#include "test-case.h"

#include "test-log.h"
#include "test-util.h"

#include "common.h"

#include "../../src/llama-ext.h" // llama_arch_from_string

#include <algorithm>
#include <cmath>
#include <limits>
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

// decode a prompt into seq 0, share its cells with a second sequence, then keep decoding both
struct case_shared_seq_reserve : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "shared"; }

    const char * description() const override {
        return "sequences sharing cells keep decoding correctly after a seq_cp";
    }

    std::string skip_reason(model_run & mr) const override {
        if (arch_reserves_single_seq(mr.model)) {
            return "the shared-seq batch is a multi-seq graph";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr uint32_t n_seqs     = 2;
        constexpr uint32_t n_prompt   = 128;
        constexpr uint32_t n_continue = 32;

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

        if (!decode_gen(ctx.get(), n_vocab, 0, 0, (llama_pos) n_prompt)) {
            TLOG_ERR("%s: prompt decode failed\n", __func__);
            return case_result::fail();
        }

        // this is what llama-batched-bench does for -pps
        llama_memory_seq_cp(llama_get_memory(ctx.get()), 0, 1, -1, -1);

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

        TLOG_INF("%s: shared-seq decode succeeded (%u tokens after seq_cp)\n", __func__, n_continue*n_seqs);

        return case_result::pass();
    }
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

struct case_tree_verify : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }
    bool uses_fill() const override { return false; } // explicitly exercises both fresh and reused states below
    const char * name() const override { return "tree-verify"; }
    const char * description() const override { return "compare every tree node and its committed suffix to independent chains"; }
    std::string skip_reason(model_run & mr) const override {
        char arch[80] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch, sizeof(arch));
        return std::string(arch) == "nemotron_h" || std::string(arch) == "nemotron_h_moe" ? "" : "requires Nemotron-H";
    }
    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        ctx_opts opts;
        opts.n_ctx = 64;
        opts.n_batch = opts.n_ubatch = 16;
        opts.n_seq_max = 2;
        opts.kv_unified = 1;
        opts.n_rs_seq = 7;
        auto ctx = mr.ctx(opts);
        CTX_REQUIRE(ctx, "context initialization failed");

        using parents_t = std::vector<int32_t>;
        using rows_t = std::vector<std::vector<float>>;
        enum input_kind { tree, tree_other_siblings, causal, causal_other_padding, single, causal_same_slots, causal_other_same_slots };

        auto run_round = [&](llama_context * target, const parents_t & parents, int node, input_kind kind,
                             bool save_restore, bool history_enabled, rows_t & output) {
            const bool is_tree = kind == tree || kind == tree_other_siblings;
            llama_memory_t mem = llama_get_memory(target);
            llama_pos root = llama_memory_seq_pos_max(mem, 0) + 1;
            llama_set_tree_history(target, history_enabled);
            const int n = (int) parents.size();
            std::vector<uint8_t> on_path(n, 0);
            std::vector<int> order;
            for (int i = node; i >= 0; i = parents[i]) {
                on_path[i] = 1;
                order.push_back(i);
            }
            std::reverse(order.begin(), order.end());
            const int length = (int) order.size();
            // An ordinary batch sees the path first and all remaining tokens as future padding.
            for (int i = 0; i < n; ++i) {
                if (!on_path[i]) {
                    order.push_back(i);
                }
            }

            const bool same_slots = kind == causal_same_slots || kind == causal_other_same_slots;
            const bool reserve_holes = same_slots && length != node + 1;
            if (reserve_holes) {
                // Occupy the next KV cells in a second sequence. Its final token keeps the recurrent tail outside the removed ranges.
                if (!decode_gen(target, n_vocab, 1, 0, n + 1)) {
                    return false;
                }
                for (int i = 0; i < length; ++i) {
                    if (!llama_memory_seq_rm(mem, 1, order[i], order[i] + 1)) {
                        return false;
                    }
                }
            }

            common_batch batch(target);
            for (int i = 0; i < (kind == single ? length : n); ++i) {
                int key = is_tree ? i : order[i];
                if (!on_path[key] && (kind == tree_other_siblings || kind == causal_other_padding || kind == causal_other_same_slots)) {
                    key += 2*n;
                }
                const llama_token token = gen_token(n_vocab, 0, root + key);
                if (kind == single) {
                    if (!decode_one(target, token, root + i)) {
                        return false;
                    }
                } else {
                    batch.add(token, root + i, 0, true);
                }
            }
            if (kind != single) {
                const int rc = is_tree ? llama_decode_tree(target, batch.get(), parents.data())
                                       : llama_process(target, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (rc != 0) {
                    return false;
                }
            }
            const int row = kind == single ? -1 : (is_tree ? node : length - 1);
            const float * logits = llama_get_logits_ith(target, row);
            if (!logits) {
                return false;
            }
            output.emplace_back(logits, logits + n_vocab);
            root += length;
            if (is_tree && llama_tree_commit(target, node) != 0) {
                return false;
            }
            const auto * rows = llama_get_tree_history(target);
            const bool expect_rows = is_tree && history_enabled && n_vocab >= 9 && n_vocab <= (1 << 24);
            if ((rows != nullptr) != expect_rows) {
                TLOG_ERR("%s: unexpected history output\n", __func__);
                return false;
            }
            for (int i = 0; rows && i < n; ++i) {
                const float * row_logits = llama_get_logits_ith(target, i);
                const float peak = *std::max_element(row_logits, row_logits + n_vocab);
                double total = 0;
                for (int id = 0; id < n_vocab; ++id) {
                    total += std::exp(row_logits[id] - peak);
                }
                for (int rank = 0; rank < 9; ++rank) {
                    const int id = (int) rows[i].ids[rank];
                    if (id < 0 || id >= n_vocab || rows[i].logits[rank] != row_logits[id]) {
                        TLOG_ERR("%s: packed ID/logit mismatch at row %d, rank %d\n", __func__, i, rank);
                        return false;
                    }
                    const double p = std::exp(row_logits[id] - peak) / total;
                    if (!(std::abs(rows[i].probabilities[rank] - p) < 2e-7 + 2e-5 * p)) {
                        TLOG_ERR("%s: packed probability mismatch at row %d, rank %d\n", __func__, i, rank);
                        return false;
                    }
                }
            }
            // Trimming an already committed tree must preserve the selected recurrent snapshot.
            if (!llama_memory_seq_rm(mem, 0, root, -1) || llama_memory_seq_pos_max(mem, 0) != root - 1) {
                return false;
            }
            if (reserve_holes && !llama_memory_seq_rm(mem, 1, 0, -1)) {
                return false;
            }
            if (save_restore) {
                std::vector<uint8_t> checkpoint(llama_state_seq_get_size(target, 0));
                if (checkpoint.empty() || llama_state_seq_get_data(target, checkpoint.data(), checkpoint.size(), 0) != checkpoint.size()) {
                    return false;
                }
                llama_memory_clear(mem, true);
                if (llama_state_seq_set_data(target, checkpoint.data(), checkpoint.size(), 0) != checkpoint.size()) {
                    return false;
                }
            }
            return true;
        };

        auto append_suffix = [&](llama_context * target, rows_t & output) {
            const llama_pos root = llama_memory_seq_pos_max(llama_get_memory(target), 0) + 1;
            for (int i = 0; i < 3; ++i) {
                if (!decode_one(target, gen_token(n_vocab, 0, 20 + i), root + i) || !get_current_logits(target, output.emplace_back())) {
                    return false;
                }
            }
            return true;
        };

        auto evaluate = [&](const std::vector<parents_t> & rounds, int accepted, input_kind kind, rows_t & output,
                            const std::vector<uint8_t> * prefix, bool saved_history) {
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            if (prefix) {
                if (llama_state_seq_set_data(ctx.get(), prefix->data(), prefix->size(), 0) != prefix->size()) {
                    return false;
                }
            } else if (!decode_gen(ctx.get(), n_vocab, 0, 0, 5)) {
                return false;
            }
            for (size_t i = 0; i < rounds.size(); ++i) {
                const auto & parents = rounds[i];
                const int node = accepted < 0 ? (int) parents.size()/2 : accepted;
                const bool history_enabled = prefix ? saved_history : rounds.size() > 1 && (kind == causal || i != 1);
                if (!run_round(ctx.get(), parents, node, kind, !prefix && accepted == 4, history_enabled, output)) {
                    return false;
                }
            }
            return append_suffix(ctx.get(), output);
        };

        double max_tree = 0, max_siblings = 0, max_batch = 0, max_padding = 0;
        double max_contiguous = 0, max_contiguous_padding = 0, max_layout = 0;
        auto max_error = [&](const rows_t & a, const rows_t & b) {
            double error = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                const double nmse = compare_logits(a[i].data(), b[i].data(), n_vocab).nmse();
                if (!std::isfinite(nmse)) {
                    return std::numeric_limits<double>::infinity();
                }
                error = std::max(error, nmse);
            }
            return error;
        };
        auto compare = [&](const std::vector<parents_t> & rounds, int accepted, bool linear,
                           const std::vector<uint8_t> * prefix, rows_t * checked_tree, bool saved_history) -> case_result {
            rows_t actual, reference;
            CTX_REQUIRE(evaluate(rounds, accepted, tree, actual, prefix, saved_history), "tree forward or commit failed");
            CTX_REQUIRE(evaluate(rounds, accepted, causal, reference, prefix, saved_history), "ordinary causal chain failed");
            if (checked_tree) {
                *checked_tree = actual;
            }
            const double error = max_error(reference, actual);
            if (linear) {
                CTX_REQUIRE(error <= NMSE_THRESHOLD, "linear tree differs from the identical ordinary batch at node " + std::to_string(accepted));
                return case_result::pass();
            }
            rows_t siblings, padding, scalar;
            CTX_REQUIRE(evaluate(rounds, accepted, tree_other_siblings, siblings, prefix, saved_history), "tree with changed siblings failed");
            CTX_REQUIRE(evaluate(rounds, accepted, causal_other_padding, padding, prefix, saved_history), "ordinary batch with changed padding failed");
            CTX_REQUIRE(evaluate(rounds, accepted, single, scalar, prefix, saved_history), "single-token causal chain failed");
            rows_t matched, matched_padding;
            CTX_REQUIRE(evaluate(rounds, accepted, causal_same_slots, matched, prefix, saved_history), "causal chain with matching KV slots failed");
            CTX_REQUIRE(evaluate(rounds, accepted, causal_other_same_slots, matched_padding, prefix, saved_history), "changed padding with matching KV slots failed");
            max_contiguous = std::max(max_contiguous, error);
            max_contiguous_padding = std::max(max_contiguous_padding, max_error(reference, padding));
            max_layout = std::max(max_layout, max_error(reference, matched));
            max_tree = std::max({max_tree, max_error(matched, actual), max_error(matched_padding, siblings)});
            max_siblings = std::max(max_siblings, max_error(actual, siblings));
            max_padding = std::max(max_padding, max_error(matched, matched_padding));
            max_batch = std::max(max_batch, max_error(reference, scalar));
            return case_result::pass();
        };

        const parents_t linear = {-1,0,1,2,3,4,5,6};
        const std::vector<parents_t> rounds = {
            {-1,0,1,0,3,2,3,5}, {-1,0,0,2,1,2,4,6}, {-1,0,1,0,3,2,3,5}, linear,
            {-1,0,0,2,1,2,4,6}, {-1,0,1,1,0}, {-1,0,1,2}, {-1,0,0}, {-1},
        };
        for (const parents_t & parents : { rounds[0], rounds[1], linear }) {
            for (int node = 0; node < (int) parents.size(); ++node) {
                const auto result = compare({parents}, node, parents == linear, nullptr, nullptr, false);
                if (result.status != test_status::PASS) {
                    return result;
                }
            }
        }
        rows_t ordinary_run, live_run;
        CTX_REQUIRE(evaluate(rounds, -1, causal, ordinary_run, nullptr, false), "consecutive causal chain failed");
        ctx_opts live_opts = opts;
        live_opts.n_seq_max = 1;
        auto live = mr.ctx(live_opts);
        CTX_REQUIRE(live && decode_gen(live.get(), n_vocab, 0, 0, 5), "consecutive tree prefill failed");
        for (size_t i = 0; i < rounds.size(); ++i) {
            const auto & parents = rounds[i];
            const int node = (int) parents.size()/2;
            // The live context keeps its graph and caches. The independent comparisons start from its exact pre-round state.
            std::vector<uint8_t> prefix(llama_state_seq_get_size(live.get(), 0));
            CTX_REQUIRE(!prefix.empty() && llama_state_seq_get_data(live.get(), prefix.data(), prefix.size(), 0) == prefix.size(), "pre-round state save failed");
            rows_t checked;
            const auto result = compare({parents}, node, false, &prefix, &checked, i != 1);
            if (result.status != test_status::PASS) {
                return result;
            }
            rows_t next;
            CTX_REQUIRE(run_round(live.get(), parents, node, tree, false, i != 1, next), "consecutive tree commit failed");
            if (i + 1 == rounds.size()) {
                CTX_REQUIRE(append_suffix(live.get(), next), "consecutive tree continuation failed");
            }
            // Non-final rounds contribute the live endpoint; the last round also contributes its continuation.
            max_tree = std::max(max_tree, max_error(next, checked));
            live_run.insert(live_run.end(), next.begin(), next.end());
        }
        TLOG_INF("%s: uninterrupted tree/ordinary max NMSE %.6g\n", __func__, max_error(ordinary_run, live_run));
        TLOG_INF("%s: max NMSE: tree/causal %.6g, changed siblings %.6g, changed padding %.6g, causal/single %.6g\n",
                __func__, max_tree, max_siblings, max_padding, max_batch);
        // Quantized MoE kernels can change with the other rows in a batch. Measure that variation on ordinary decoding.
        TLOG_INF("%s: tree/ordinary contiguous %.6g, contiguous padding %.6g, ordinary contiguous/same-slots %.6g\n",
                __func__, max_contiguous, max_contiguous_padding, max_layout);
        CTX_REQUIRE(std::isfinite(max_contiguous) && std::isfinite(max_contiguous_padding) && std::isfinite(max_layout), "non-finite physical layout control");
        CTX_REQUIRE(std::isfinite(max_batch) && std::isfinite(max_padding), "non-finite causal control");
        CTX_REQUIRE(max_siblings <= max_padding + NMSE_THRESHOLD, "off-path tokens affect the accepted path beyond ordinary padding variation");
        CTX_REQUIRE(max_tree <= std::max(max_batch, max_padding) + NMSE_THRESHOLD, "tree differs from independent chains beyond ordinary batching variation");
        return case_result::pass();
    }
};

std::vector<ctx_test_ptr> make_rs_cases() {
    std::vector<ctx_test_ptr> cases;

    cases.push_back(std::make_unique<case_rollback>());
    cases.push_back(std::make_unique<case_tree_verify>());
    cases.push_back(std::make_unique<case_rollback_bound>());
    cases.push_back(std::make_unique<case_multi_seq_split_replay>());
    cases.push_back(std::make_unique<case_shared_seq_reserve>());
    cases.push_back(std::make_unique<case_clear>());

    return cases;
}
