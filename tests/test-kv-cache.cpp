#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-model.h"

#include "ggml-alloc.h"

#include <algorithm>
#include <numeric>
#include <string>
#include <vector>

static void init_model(llama_model & model, uint32_t n_layer) {
    model.hparams = {};
    model.hparams.n_layer_all = n_layer;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

int main() {
    for (int bit = 0; bit < 64; ++bit) {
        GGML_ASSERT(ctz64(uint64_t{1} << bit) == bit);
        GGML_ASSERT(ctz64(UINT64_MAX << bit) == bit);
    }

    {
        llama_kv_cells cells;
        cells.resize(128);
        auto add = [&](uint32_t i, llama_pos pos, llama_seq_id seq) {
            cells.pos_set(i, pos);
            cells.seq_add(i, seq);
        };

        add(70, 10, 0);
        cells.seq_add(70, 1);
        add(71, 11, 0);
        add( 2, 12, 0);
        add( 5, 10, 1);
        add( 4, 12, 1);

        std::vector<int32_t> rows(5*5);
        cells.get_seq_cells({ {{0}, -1}, {{1}, -1}, {{0}, 11}, {{2}, -1}, {{0, 1}, -1} }, rows.data(), 5);
        const std::vector<int32_t> expected = {
            70, 71,  2, -1, -1,
             5, 70,  4, -1, -1,
            71,  2, -1, -1, -1,
            -1, -1, -1, -1, -1,
             2,  4,  5, 70, 71,
        };
        GGML_ASSERT(rows == expected);
    }

    llama_backend_init();

    {
        std::string errors;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                *static_cast<std::string *>(user_data) += text;
            }
        }, &errors);

        for (llm_arch arch : { LLM_ARCH_DEEPSEEK2, LLM_ARCH_DEEPSEEK32, LLM_ARCH_DEEPSEEK4,
                LLM_ARCH_DEEPSEEK41, LLM_ARCH_GLM_DSA, LLM_ARCH_GLM_LOOP, LLM_ARCH_GLM5_NEXT, LLM_ARCH_DOTS3NOTE,
                LLM_ARCH_MISTRAL_LARGE4, LLM_ARCH_HY_V4, LLM_ARCH_MINIMAX_M3, LLM_ARCH_QWEN4EXP,
                LLM_ARCH_DFLASH }) {
            std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
            init_model(*model, 1);
            if (arch == LLM_ARCH_DEEPSEEK2) {
                model->hparams.n_embd_head_k_mla_impl = 4;
                model->hparams.n_embd_head_v_mla_impl = 4;
            }

            for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                    if (type_k == GGML_TYPE_F16 && type_v == GGML_TYPE_F16) {
                        continue;
                    }
                    auto params = llama_context_default_params();
                    params.type_k = type_k;
                    params.type_v = type_v;
                    errors.clear();
                    llama_context * ctx = llama_init_from_model(model.get(), params);
                    GGML_ASSERT(ctx == nullptr);
                    if (type_k == type_v || (!model->hparams.is_mla() && arch != LLM_ARCH_DEEPSEEK4 && arch != LLM_ARCH_DEEPSEEK41)) {
                        GGML_ASSERT(errors.find("FP8 cache is not supported for architecture") != std::string::npos);
                    } else {
                        GGML_ASSERT(errors.find("model does not support different K") != std::string::npos);
                    }
                }
            }
        }

        llama_log_set(nullptr, nullptr);
    }

    {
        std::unique_ptr<llama_model> target(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
        std::unique_ptr<llama_model> assistant(llama_model_create(LLM_ARCH_GEMMA4_ASSISTANT, llama_model_default_params()));
        init_model(*target, 3);
        init_model(*assistant, 2);

        ggml_context_ptr ctx(ggml_init({ 4096, nullptr, false }));
        target->layers[2].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        target->layers[2].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[1].k_cache_s = assistant->layers[0].k_cache_s;
        assistant->layers[1].v_cache_s = assistant->layers[0].v_cache_s;
        *static_cast<float *>(target->layers[2].k_cache_s->data) = 0.5f;
        *static_cast<float *>(target->layers[2].v_cache_s->data) = 0.25f;
        *static_cast<float *>(assistant->layers[0].k_cache_s->data) = 2.0f;
        *static_cast<float *>(assistant->layers[0].v_cache_s->data) = 4.0f;

        for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
            for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                llama_kv_cache source(*target, false, target->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr,
                        [](uint32_t il) { return il == 0 ? 2 : -1; }, nullptr);
                llama_kv_cache shared(*assistant, false, assistant->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, &source, nullptr, nullptr,
                        [](int32_t il) { return il == 0 ? 2 : 1; });

                GGML_ASSERT(source.get_k_scale(2) == (type_k == GGML_TYPE_F8_E4M3 ? target->layers[2].k_cache_s : nullptr));
                GGML_ASSERT(source.get_v_scale(2) == (type_v == GGML_TYPE_F8_E4M3 ? target->layers[2].v_cache_s : nullptr));
                GGML_ASSERT(source.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(source.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_storage(0) == source.get_k_storage(2));
                GGML_ASSERT(shared.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(shared.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_scale(1) == nullptr);
                GGML_ASSERT(shared.get_v_scale(1) == nullptr);
            }
        }
    }

    // seq_rm removes [p0, p1) of one sequence, a negative bound is open
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        // returns the first cell that takes the tokens
        auto add = [&](llama_seq_id seq_id, llama_pos p0, uint32_t n) {
            std::vector<llama_token>    token(n, 1);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), p0);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = kv.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty());
            kv.apply_ubatch(sinfo, ubatch);

            return sinfo.head();
        };

        GGML_ASSERT(add(0, 0, 8) == 0);
        GGML_ASSERT(add(1, 0, 4) == 8);

        // the tail of sequence 0, the other sequence keeps its cells
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == 4);
        GGML_ASSERT(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == 3);

        // the next tokens go to the lowest freed cell
        GGML_ASSERT(add(0, 5, 2) == 5);

        // p1 is not part of the range
        GGML_ASSERT(kv.seq_rm(0, -1, 2));
        GGML_ASSERT(kv.seq_pos_min(0) == 2 && kv.seq_pos_max(0) == 6);
        GGML_ASSERT(kv.seq_rm(0, 6, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 6);

        // freed cells are taken in cell order, so a higher position can sit in a lower cell
        GGML_ASSERT(add(0, 7, 3) == 0);
        GGML_ASSERT(kv.seq_rm(0, 6, -1));
        GGML_ASSERT(add(0, 6, 1) == 0);

        // a cell shared with another sequence stays for that sequence
        kv.seq_cp(0, 1, 5, -1);
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_max(0) == 4 && kv.seq_pos_max(1) == 6);

        // every cell of a repeated position is removed
        add(0, 5, 1);
        add(0, 5, 1);
        GGML_ASSERT(kv.seq_rm(0, 5, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 4);
    }

    // SWA cells shared by several sequences (e.g. after seq_cp in a unified cache) must be reused once they
    // are masked for all of their sequences, otherwise they stay occupied forever
    // ref: https://github.com/ggml-org/llama.cpp/issues/32258
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        const uint32_t kv_size = 8;
        const uint32_t n_swa   = 4;

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, kv_size, 2, n_swa, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(kv.get_size() == kv_size);

        auto add = [&](llama_seq_id seq_id, llama_pos pos) {
            llama_token  token    = 0;
            int32_t      n_seq_id = 1;
            llama_seq_id seq_ids[1] = { seq_id };
            llama_seq_id * seq_id_ptr = seq_ids;
            int32_t      seq_idx[LLAMA_MAX_SEQ];
            int8_t       output   = 1;
            std::fill(seq_idx, seq_idx + LLAMA_MAX_SEQ, -1);
            seq_idx[seq_id] = 0;

            llama_ubatch ubatch = {};
            ubatch.b_equal_seqs = 1;
            ubatch.n_tokens     = 1;
            ubatch.n_seq_tokens = 1;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = &token;
            ubatch.pos          = &pos;
            ubatch.n_seq_id     = &n_seq_id;
            ubatch.seq_id       = &seq_id_ptr;
            ubatch.seq_id_unq   = seq_ids;
            ubatch.seq_idx      = seq_idx;
            ubatch.output       = &output;

            const auto sinfo = kv.find_slot(ubatch, false);
            if (sinfo.empty()) {
                return false;
            }
            kv.apply_ubatch(sinfo, ubatch);
            return true;
        };

        // shared prefix [0, 1] of seq 0 and seq 1
        GGML_ASSERT(add(0, 0));
        GGML_ASSERT(add(0, 1));
        kv.seq_cp(0, 1, -1, -1);

        // fill the rest of the cache with tokens of each sequence that are still inside the window
        for (llama_pos pos = 2; pos < 5; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
        }

        // the cache is full and only the shared cells are masked for both sequences
        for (llama_pos pos = 5; pos < 16; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
            GGML_ASSERT(kv.seq_pos_max(0) == pos && kv.seq_pos_max(1) == pos);
            GGML_ASSERT(kv.seq_pos_min(0) == kv.seq_pos_min(1));
            GGML_ASSERT(kv.seq_pos_max(0) - kv.seq_pos_min(0) + 1 >= (llama_pos) n_swa);
        }
    }

    // llama_mul_mat_hadamard must keep the same op (CONT vs RESHAPE) for n_tokens > 1 and n_tokens == 1
    // so strided or permuted views do not trigger unexpected reallocations or ggml_gallocr assertions
    {
        const int64_t n_head_dim = 64;

        auto build_hadamard_view_graph = [&](ggml_context * ctx, int64_t n_head, int64_t n_tokens, bool fused_qkv, ggml_tensor * rot) {
            ggml_tensor * cur = nullptr;
            if (fused_qkv) {
                const int64_t n_embd = n_head_dim * n_head;
                ggml_tensor * qkv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd * 3, n_tokens);
                cur = ggml_view_3d(ctx, qkv, n_head_dim, n_head, n_tokens,
                        ggml_row_size(qkv->type, n_head_dim), qkv->nb[1], 0);
            } else {
                cur = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_head_dim, n_head, n_tokens);
            }

            ggml_tensor * out = llama_mul_mat_hadamard(ctx, cur, rot);
            ggml_cgraph * gf  = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            return std::pair<ggml_cgraph *, ggml_tensor *>{ gf, out };
        };

        for (const int64_t n_head : { int64_t{4}, int64_t{1} }) {
            for (const bool fused_qkv : { true, false }) {
                const ggml_op expected_op = fused_qkv ? GGML_OP_CONT : GGML_OP_RESHAPE;

                ggml_init_params params = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
                ggml_context_ptr ctx_pp(ggml_init(params));
                ggml_context_ptr ctx_tg(ggml_init(params));

                ggml_tensor * rot_pp = ggml_new_tensor_2d(ctx_pp.get(), GGML_TYPE_F32, n_head_dim, n_head_dim);
                ggml_tensor * rot_tg = ggml_new_tensor_2d(ctx_tg.get(), GGML_TYPE_F32, n_head_dim, n_head_dim);

                auto [gf_pp, out_pp] = build_hadamard_view_graph(ctx_pp.get(), n_head, 4, fused_qkv, rot_pp);
                auto [gf_tg, out_tg] = build_hadamard_view_graph(ctx_tg.get(), n_head, 1, fused_qkv, rot_tg);

                // out = reshape_4d(mul_mat(rot, cont_2d_or_reshape_2d(cur)))
                GGML_ASSERT(out_pp->src[0]->src[1]->op == expected_op);
                GGML_ASSERT(out_tg->src[0]->src[1]->op == expected_op);

                ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
                GGML_ASSERT(ggml_gallocr_reserve(galloc, gf_pp));
                GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf_pp));
                GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf_tg));
                ggml_gallocr_free(galloc);
            }
        }

        // permuted views and singleton-stride edge views must pick the same op for n_tokens > 1 and n_tokens == 1
        {
            auto hadamard_input_op = [&](auto make_tensor) {
                ggml_init_params params = { 64 * ggml_tensor_overhead(), nullptr, true };
                ggml_context_ptr ctx(ggml_init(params));
                ggml_tensor * rot = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_head_dim, n_head_dim);
                ggml_tensor * cur = make_tensor(ctx.get());
                return llama_mul_mat_hadamard(ctx.get(), cur, rot)->src[0]->src[1]->op;
            };

            auto assert_invariant = [&](auto make_tensor) {
                GGML_ASSERT(hadamard_input_op([&](ggml_context * ctx) { return make_tensor(ctx, 4); }) ==
                            hadamard_input_op([&](ggml_context * ctx) { return make_tensor(ctx, 1); }));
            };

            // [hd, T, nh] -> [hd, nh, T] where T == 1 appears contiguous to ggml_is_contiguous()
            assert_invariant([&](ggml_context * ctx, int64_t n_tokens) {
                return ggml_permute(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_head_dim, n_tokens, 4), 0, 2, 1, 3);
            });
            // [hd, nh, T] -> [hd, T, nh] for GQA and MQA
            assert_invariant([&](ggml_context * ctx, int64_t n_tokens) {
                return ggml_permute(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_head_dim, 4, n_tokens), 0, 2, 1, 3);
            });
            assert_invariant([&](ggml_context * ctx, int64_t n_tokens) {
                return ggml_permute(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_head_dim, 1, n_tokens), 0, 2, 1, 3);
            });
            // view wrapping a permuted MQA tensor (op == GGML_OP_NONE with view_src != nullptr and nb[2] < next_nb when n_tokens > 1)
            assert_invariant([&](ggml_context * ctx, int64_t n_tokens) {
                ggml_tensor * p = ggml_permute(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_head_dim, 1, n_tokens), 0, 2, 1, 3);
                return ggml_view_tensor(ctx, p);
            });
            // 3D view with singleton outer dim and nb[2] == nb[1]
            assert_invariant([&](ggml_context * ctx, int64_t n_tokens) {
                ggml_tensor * base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_head_dim, n_tokens);
                return ggml_view_3d(ctx, base, n_head_dim, n_tokens, 1, base->nb[1], base->nb[1], 0);
            });
            // reshaped contiguous projection (separate Q/K/V) must keep zero-copy RESHAPE
            for (const int64_t n_tokens : { int64_t{4}, int64_t{1} }) {
                GGML_ASSERT(hadamard_input_op([&](ggml_context * ctx) {
                    ggml_tensor * proj = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_head_dim * 4, n_tokens);
                    return ggml_reshape_3d(ctx, proj, n_head_dim, 4, n_tokens);
                }) == GGML_OP_RESHAPE);
            }
            // view whose fixed outer stride matches the packed stride only at the larger token count
            assert_invariant([&](ggml_context * ctx, int64_t n_tokens) {
                ggml_tensor * base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_head_dim, 4);
                return ggml_view_3d(ctx, base, n_head_dim, n_tokens, 1, base->nb[1], base->nb[1] * 4, 0);
            });
        }
    }

    llama_backend_free();
    return 0;
}
