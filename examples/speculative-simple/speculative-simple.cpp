#include "arg.h"
#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <clocale>
#include <cstdio>
#include <cstring>
#include <cinttypes>
#include <random>
#include <string>
#include <vector>
#include <utility>

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SPECULATIVE)) {
        return 1;
    }

    if (params.n_predict < -1) {
        LOG_ERR("%s: --n-predict must be >= -1\n", __func__);
        return 1;
    }

    int32_t tree_nodes = params.speculative.draft.tree_max_nodes;

    const auto output_limits = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));
    params.n_outputs_max         = std::max(output_limits.total,   tree_nodes > 0 ? tree_nodes + 1 : 0);
    params.n_outputs_max_per_seq = std::max(output_limits.per_seq, tree_nodes > 0 ? tree_nodes + 1 : 0);
    if (tree_nodes > 0) {
        params.n_parallel = std::max(params.n_parallel, std::min(32, tree_nodes + 1));
        params.kv_unified = true;
    }

    // init llama.cpp
    llama_backend_init();
    llama_numa_init(params.numa);

    llama_model * model_tgt = NULL;

    llama_context * ctx_tgt = NULL;

    // the draft context is created with the target context as its ctx_other below, --fit counts their compute buffers once
    params.speculative.draft.ctx_paired = true;

    // load the target model
    auto llama_init_tgt = common_init_from_params(params);

    model_tgt = llama_init_tgt->model();
    ctx_tgt   = llama_init_tgt->context();

    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);

    // load the draft model (if any) - this also creates the MTP draft context when MTP speculation is enabled
    common_speculative_init_result_ptr spec_init;

    {
        common_params params_dft = common_base_params_to_speculative(params);

        spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);

        params.speculative.draft.ctx_tgt = ctx_tgt;
        params.speculative.draft.ctx_dft = spec_init->context();
    }

    llama_context * ctx_dft = params.speculative.draft.ctx_dft;

    // check if the context supports partial sequence removal
    const bool use_ckpt_tgt = common_context_can_seq_rm(ctx_tgt) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
    const bool use_ckpt_dft = common_context_can_seq_rm(ctx_dft) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

    if (use_ckpt_tgt) {
        LOG_INF("speculative decoding will use checkpoints (context does not support partial sequence removal)\n");
    }

    if (tree_nodes > 0 && (use_ckpt_tgt || llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt))) {
        LOG_WRN("%s: disabling tree verification (target model does not support multi-sequence tree batches)\n", __func__);
        tree_nodes = 0;
    }

    // Tokenize the prompt
    std::vector<llama_token> inp;
    inp = common_tokenize(ctx_tgt, params.prompt, true, true);

    if (llama_n_ctx(ctx_tgt) < (uint32_t) inp.size()) {
        LOG_ERR("%s: the prompt exceeds the context size (%d tokens, ctx %d)\n", __func__, (int) inp.size(), llama_n_ctx(ctx_tgt));

        return 1;
    }

    if (llama_n_batch(ctx_tgt) < (uint32_t) inp.size()) {
        LOG_ERR("%s: the prompt exceeds the batch size (%d tokens, batch %d)\n", __func__, (int) inp.size(), llama_n_batch(ctx_tgt));

        return 1;
    }

    LOG("\n\n");

    for (auto id : inp) {
        LOG("%s", common_token_to_piece(ctx_tgt, id).c_str());
    }

    int n_predict = 0;
    int n_drafted = 0;
    int n_accept  = 0;

    // used to determine end of generation
    bool has_eos = false;

    llama_seq_id seq_id = 0;

    // ================================================
    // everything until here is standard initialization
    // the relevant stuff for speculative decoding starts here

    const auto t_enc_start = ggml_time_us();

    // target model sampling context
    common_sampler_ptr smpl(common_sampler_init(model_tgt, params.sampling));

    // init the speculator
    const auto & params_spec = params.speculative;

    struct common_speculative * spec = nullptr;
    try {
        spec = common_speculative_init(params.speculative, 1);
    } catch (const std::exception & e) {
        LOG_ERR("%s: %s\n", __func__, e.what());
    }

    if (spec == nullptr) {
        LOG_ERR("%s", "failed to initialize speculative decoding\n");
        return 1;
    }

    // eval the prompt on the target and feed it to the speculative implementation(s)
    {
        common_batch batch_prompt(ctx_tgt);
        for (size_t i = 0; i < inp.size() - 1; ++i) {
            batch_prompt.add(inp[i], i, seq_id, false);
        }

        llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_prompt.get());

        if (!common_speculative_process(spec, batch_prompt)) {
            LOG_ERR("%s", "failed to process speculative prompt\n");
            return 1;
        }
    }

    // note: keep the last token separate!
    llama_token id_last = inp.back();

    // all tokens currently in the target context
    llama_tokens prompt_tgt(inp.begin(), inp.end() - 1);
    prompt_tgt.reserve(llama_n_ctx(ctx_tgt));

    int n_past = inp.size() - 1;

    common_speculative_begin(spec, seq_id, prompt_tgt);

    common_batch batch_tgt(ctx_tgt);

    llama_tokens draft;
    std::vector<common_speculative_tree_node> draft_tree;
    std::mt19937 tree_rng(params.sampling.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : params.sampling.seed);
    bool tree_seqs_inited = false;
    const int32_t max_tree_seqs = std::min((int32_t) params.n_parallel, 32);

    common_prompt_checkpoint ckpt;

    const auto t_enc_end = ggml_time_us();

    const auto t_dec_start = ggml_time_us();

    while (true) {
        // generate or reuse draft tokens
        //
        // this is the most important part of the speculation. the more probable tokens that are provided here
        // the better the performance will be. in theory, this computation can be performed asynchronously and even
        // offloaded to a remote device. it doesn't even have to be based on an LLM. instead, it can provide tokens
        // from a cache or lookup tables.
        //
        if (draft.empty()) {
            ckpt.update_pos(
                    prompt_tgt.size(),
                    llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), seq_id),
                    llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), seq_id));

            if (use_ckpt_dft) {
                ckpt.update_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            }

            // determine the max draft that fits the remaining context and generation budget
            int n_draft_max = (int) llama_n_ctx(ctx_tgt) - n_past - 2;
            if (params.n_predict >= 0) {
                n_draft_max = std::min(n_draft_max, params.n_predict - n_predict - 1);
            }
            n_draft_max = std::max(n_draft_max, 0);

            // generate a new draft
            draft_tree.clear();
            auto & dp = common_speculative_get_draft_params(spec, seq_id);
            dp = {};
            dp.drafting       = true;
            dp.n_max          = n_draft_max;
            dp.pos0           = n_past;
            dp.id_last        = id_last;
            dp.prompt         = &prompt_tgt;
            dp.result         = &draft;
            dp.temp           = params.sampling.temp;
            dp.seed           = params.sampling.seed;
            dp.result_tree    = tree_nodes > 0 ? &draft_tree : nullptr;
            dp.tree_max_nodes = std::min(tree_nodes, n_draft_max);
            common_speculative_draft(spec);

            // prefix-shared tree verification using multi-seq_id attention masks
            if (tree_nodes > 0 && !draft_tree.empty()) {
                const int32_t n_nodes = (int32_t) draft_tree.size();

                // assign each leaf a distinct seq_id and propagate bottom-up to ancestors
                std::vector<bool> has_child(n_nodes, false);
                for (int32_t u = 0; u < n_nodes; ++u) {
                    if (draft_tree[u].parent >= 0) {
                        has_child[draft_tree[u].parent] = true;
                    }
                }

                std::vector<std::vector<llama_seq_id>> sub_seqs(n_nodes);
                int32_t n_leaves = 0;
                for (int32_t u = 0; u < n_nodes; ++u) {
                    if (!has_child[u]) {
                        sub_seqs[u].push_back((llama_seq_id) n_leaves++);
                    }
                }

                if (n_leaves > max_tree_seqs) {
                    LOG_WRN("%s: tree has %d leaves (max %d), falling back to linear verification\n",
                            __func__, n_leaves, max_tree_seqs);
                    draft_tree.clear();
                } else {
                    for (int32_t u = n_nodes - 1; u >= 0; --u) {
                        const int32_t p = draft_tree[u].parent;
                        if (p >= 0) {
                            sub_seqs[p].insert(sub_seqs[p].end(), sub_seqs[u].begin(), sub_seqs[u].end());
                        }
                    }

                    // attach persistent tree seq_ids once after prefill so each step only compacts [n_past, -1)
                    auto * mem_tgt = llama_get_memory(ctx_tgt);
                    if (!tree_seqs_inited) {
                        for (int32_t s = 1; s < max_tree_seqs; ++s) {
                            llama_memory_seq_cp(mem_tgt, 0, (llama_seq_id) s, -1, -1);
                        }
                        tree_seqs_inited = true;
                    }

                    batch_tgt.clear();
                    batch_tgt.add(id_last, n_past, 0, true);
                    for (int32_t s = 1; s < n_leaves; ++s) {
                        batch_tgt.add_seq(0, (llama_seq_id) s);
                    }
                    for (int32_t u = 0; u < n_nodes; ++u) {
                        batch_tgt.add(draft_tree[u].token, n_past + 1 + draft_tree[u].depth, sub_seqs[u][0], true);
                        for (size_t j = 1; j < sub_seqs[u].size(); ++j) {
                            batch_tgt.add_seq(1 + u, sub_seqs[u][j]);
                        }
                    }

                    if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get()) != 0) {
                        LOG_ERR("%s: llama_process(tree) failed\n", __func__);
                        break;
                    }

                    // walk tree: greedy when temp <= 0, lossless O(1)-Z rejection sampling otherwise
                    const bool sample_tree = params.sampling.temp > 0.0f;
                    std::uniform_real_distribution<double> u01(0.0, 1.0);
                    std::vector<double>      p_res;
                    std::vector<llama_token> seen_toks;
                    std::vector<int32_t>     acc_rows = { 0 };
                    std::vector<llama_pos>   acc_pos  = { n_past };
                    std::vector<llama_token> ids;
                    int32_t cur = 0; // batch index (0 = anchor, 1+u = node u)

                    while (true) {
                        const llama_token id_tgt = common_sampler_sample(smpl.get(), ctx_tgt, cur, sample_tree);
                        int32_t     hit = -1;
                        llama_token tok = id_tgt;

                        if (!sample_tree) {
                            for (int32_t u = 0; u < n_nodes; ++u) {
                                if (draft_tree[u].parent == cur - 1 && draft_tree[u].token == id_tgt) {
                                    hit = u;
                                    break;
                                }
                            }
                        } else {
                            const auto * cur_p = common_sampler_get_candidates(smpl.get(), true);
                            p_res.resize(cur_p->size);
                            double z_mass = 0.0;
                            for (size_t k = 0; k < cur_p->size; ++k) {
                                p_res[k] = (double) cur_p->data[k].p;
                                z_mass  += p_res[k];
                            }

                            seen_toks.clear();
                            if (z_mass > 0.0) {
                                for (int32_t u = 0; u < n_nodes; ++u) {
                                    if (draft_tree[u].parent != cur - 1) {
                                        continue;
                                    }
                                    const llama_token tk = draft_tree[u].token;
                                    if (std::find(seen_toks.begin(), seen_toks.end(), tk) != seen_toks.end()) {
                                        continue;
                                    }
                                    seen_toks.push_back(tk);

                                    int64_t k_idx = -1;
                                    for (size_t k = 0; k < cur_p->size; ++k) {
                                        if (cur_p->data[k].id == tk) {
                                            k_idx = (int64_t) k;
                                            break;
                                        }
                                    }

                                    const double qv = std::max(1e-12, (double) draft_tree[u].q_prob);
                                    const double pu = k_idx >= 0 ? p_res[k_idx] : 0.0;
                                    if (u01(tree_rng) < std::min(1.0, (pu / z_mass) / qv)) {
                                        hit = u;
                                        tok = tk;
                                        break;
                                    } else if (k_idx >= 0) {
                                        const double delta = std::min(pu, qv * z_mass);
                                        p_res[k_idx] = std::max(0.0, pu - delta);
                                        z_mass       = std::max(1e-12, z_mass - delta);
                                    }
                                }
                            }

                            if (hit < 0 && z_mass > 0.0 && cur_p->size > 0) {
                                double r = u01(tree_rng) * z_mass;
                                tok = cur_p->data[cur_p->size - 1].id;
                                for (size_t k = 0; k < cur_p->size; ++k) {
                                    r -= p_res[k];
                                    if (r <= 0.0) {
                                        tok = cur_p->data[k].id;
                                        break;
                                    }
                                }
                            }
                        }

                        common_sampler_accept(smpl.get(), tok, true);
                        ids.push_back(tok);
                        if (hit < 0 || (int32_t) ids.size() > n_draft_max) {
                            break;
                        }
                        cur = 1 + hit;
                        acc_rows.push_back(cur);
                        acc_pos.push_back(n_past + (int32_t) acc_rows.size() - 1);
                    }

                    // clear draft noise-block cells and inject only the accepted target rows
                    if (ctx_dft) {
                        if (use_ckpt_dft) {
                            GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                        }
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, n_past, -1);
                    }
                    if (!common_speculative_process_rows(spec, seq_id, acc_rows, acc_pos)) {
                        LOG_ERR("%s: common_speculative_process_rows failed (n_acc=%zu, n_past=%d)\n",
                                __func__, acc_rows.size(), n_past);
                        break;
                    }

                    // compact only the newly added [n_past, -1) tree cells
                    const int32_t      n_acc   = (int32_t) ids.size() - 1;
                    const llama_seq_id win_seq = (cur == 0) ? 0 : sub_seqs[cur - 1][0];
                    for (int32_t s = 0; s < n_leaves; ++s) {
                        if (s != win_seq) {
                            llama_memory_seq_rm(mem_tgt, (llama_seq_id) s, n_past, -1);
                        }
                    }
                    llama_memory_seq_rm(mem_tgt, win_seq, n_past + n_acc + 1, -1);
                    for (int32_t s = 0; s < max_tree_seqs; ++s) {
                        if (s != win_seq) {
                            llama_memory_seq_cp(mem_tgt, win_seq, (llama_seq_id) s, n_past, n_past + n_acc + 1);
                        }
                    }

                    common_speculative_accept(spec, seq_id, n_acc);
                    n_past    += n_acc + 1;
                    n_drafted += n_nodes;
                    n_accept  += n_acc;
                    n_predict += (int32_t) ids.size();

                    for (size_t i = 0; i < ids.size(); ++i) {
                        prompt_tgt.push_back(id_last);
                        id_last = ids[i];
                        if (llama_vocab_is_eog(vocab, id_last)) {
                            has_eos = true;
                            break;
                        }
                        const std::string token_str = common_token_to_piece(ctx_tgt, id_last);
                        if (params.use_color && i + 1 < ids.size()) {
                            LOG("\u001b[%dm%s\u001b[37m", (36 - 0 % 6), token_str.c_str());
                        } else {
                            LOG("%s", token_str.c_str());
                        }
                    }

                    draft.clear();
                    if ((params.n_predict >= 0 && n_predict > params.n_predict) || has_eos) {
                        break;
                    }
                    continue;
                }
            }

            // save a checkpoint of the target context before evaluating the draft
            // this allows us to restore the state if partial draft acceptance occurs
            if (!draft.empty()) {
                if (use_ckpt_tgt) {
                    ckpt.update_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
            }

            // reset the draft context to the checkpoint before verification
            if (ctx_dft) {
                if (use_ckpt_dft) {
                    GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                }

                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
            }
        } else {
            // we have a previous (partial) draft to reuse from checkpoint restoration
            if (use_ckpt_tgt) {
                GGML_ASSERT(!ckpt.empty());
            }
        }

        // always have a token to evaluate from before - id_last
        batch_tgt.clear();
        batch_tgt.add(id_last, n_past++, seq_id, true);

        // evaluate the target model on [id_last, draft0, draft1, ..., draftN-1]
        {
            for (size_t i = 0; i < draft.size(); ++i) {
                batch_tgt.add(draft[i], n_past + i, seq_id, true);
            }


            llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get());
        }

        // feed the batch to the speculative implementation(s) - this drives the draft model, MTP, Eagle3, etc.
        if (!common_speculative_process(spec, batch_tgt)) {
            LOG_ERR("%s", "failed to process speculative batch\n");
            break;
        }

        // only save the sampler sampler state if we use checkpoints
        common_sampler_ptr smpl_save;
        if (use_ckpt_tgt) {
            smpl_save.reset(common_sampler_clone(smpl.get()));
        }

        // save the size of the draft being verified
        const size_t n_draft = draft.size();

        // sample from the full target batch and return the accepted tokens based on the target sampler
        //
        // for each token to be accepted, the sampler would have to sample that same token
        // in such cases, instead of decoding the sampled token as we normally do, we simply continue with the
        // available logits from the batch and sample the next token until we run out of logits or the sampler
        // disagrees with the draft
        //
        auto ids = common_sampler_sample_and_accept_n(smpl.get(), ctx_tgt, draft);

        //LOG_DBG("ids: %s\n", string_from(ctx_tgt, ids).c_str());

        GGML_ASSERT(ids.size() > 0); // there will always be at least one accepted token

        // check for partial draft acceptance:
        // if the context doesn't support partial sequence removal, restore the checkpoint
        // and make the accepted tokens the new partial draft for the next iteration
        if (use_ckpt_tgt && ids.size() - 1 < n_draft) {
            LOG_DBG("partial acceptance: %zu < %zu, restoring checkpoint\n", ids.size() - 1, n_draft);

            draft = std::move(ids);

            {
                GGML_ASSERT(ckpt.load_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, ckpt.pos_max + 1, -1);
            }

            if (ctx_dft) {
                GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
            }

            prompt_tgt.resize(ckpt.n_tokens);
            smpl = std::move(smpl_save);

            n_past = (int) prompt_tgt.size();

            continue;
        }

        common_speculative_accept(spec, seq_id, ids.size() - 1);

        // full acceptance: consume the draft and commit accepted tokens
        n_past    += ids.size() - 1;
        n_drafted += n_draft; // note: we ignore the discarded small drafts
        n_accept  += ids.size() - 1;
        n_predict += ids.size();

        // process the accepted tokens and update contexts
        //
        // this is the standard token post-processing that we normally do
        // in this case, we do it for a group of accepted tokens at once
        //
        for (size_t i = 0; i < ids.size(); ++i) {
            prompt_tgt.push_back(id_last);

            id_last = ids[i];

            if (llama_vocab_is_eog(vocab, id_last)) {
                has_eos = true;
                break;
            }

            const std::string token_str = common_token_to_piece(ctx_tgt, id_last);

            if (params.use_color && i + 1 < ids.size()) {
                LOG("\u001b[%dm%s\u001b[37m", (36 - 0 % 6), token_str.c_str());
            } else {
                LOG("%s", token_str.c_str());
            }
        }

        LOG_DBG("accepted %d/%d draft tokens, the last target token is: (%d)\n", (int) ids.size() - 1, (int) draft.size(), id_last);

        // clear the draft since it has been consumed
        draft.clear();

        {
            LOG_DBG("clear kv cache from any extra tokens, n_past = %d\n", n_past);

            llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, n_past, -1);

            if (ctx_dft) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, n_past, -1);
            }
        }

        if ((params.n_predict >= 0 && n_predict > params.n_predict) || has_eos) {
            break;
        }
    }

    auto t_dec_end = ggml_time_us();

    const int n_input = inp.size();

    LOG("\n\n");

    LOG_INF("encoded %4d tokens in %8.3f seconds, speed: %8.3f t/s\n", n_input,   (t_enc_end - t_enc_start) / 1e6f, inp.size() / ((t_enc_end - t_enc_start) / 1e6f));
    LOG_INF("decoded %4d tokens in %8.3f seconds, speed: %8.3f t/s\n", n_predict, (t_dec_end - t_dec_start) / 1e6f, n_predict  / ((t_dec_end - t_dec_start) / 1e6f));

    LOG_INF("\n");
    LOG_INF("n_draft   = %d\n", params_spec.draft.n_max);
    LOG_INF("n_predict = %d\n", n_predict);
    LOG_INF("n_drafted = %d\n", n_drafted);
    LOG_INF("n_accept  = %d\n", n_accept);
    LOG_INF("accept    = %.3f%%\n", 100.0f * n_accept / n_drafted);

    LOG_INF("\n");
    LOG_INF("draft:\n\n");
    common_speculative_print_stats(spec);

    LOG_INF("\n");
    LOG_INF("target:\n\n");
    common_perf_print(ctx_tgt, smpl.get());


    common_speculative_free(spec);

    llama_backend_free();

    LOG("\n\n");

    return 0;
}
