#include "llama-context.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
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

    // Sparse KV import/export invariants & regressions (P0-1, P0-2, P1-1..P1-7, P2-1)
    {
        struct mem_io_writer : llama_io_write_i {
            std::vector<uint8_t> buf;
            void write(const void * src, size_t size) override {
                const auto * p = static_cast<const uint8_t *>(src);
                buf.insert(buf.end(), p, p + size);
            }
            void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
                const size_t cur = buf.size();
                buf.resize(cur + size);
                ggml_backend_tensor_get(tensor, buf.data() + cur, offset, size);
            }
            size_t n_bytes() override { return buf.size(); }
        };

        struct mem_io_reader : llama_io_read_i {
            const std::vector<uint8_t> & buf;
            size_t pos = 0;
            explicit mem_io_reader(const std::vector<uint8_t> & b) : buf(b) {}
            void read(void * dst, size_t size) override {
                GGML_ASSERT(pos + size <= buf.size());
                std::memcpy(dst, buf.data() + pos, size);
                pos += size;
            }
            void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
                GGML_ASSERT(pos + size <= buf.size());
                ggml_backend_tensor_set(tensor, buf.data() + pos, offset, size);
                pos += size;
            }
            size_t n_bytes() override { return pos; }
        };

        // P0-1: MLA cache without separate V tensor supports K-only sparse KV (rejecting non-null V)
        {
            std::unique_ptr<llama_model> mla(llama_model_create(LLM_ARCH_DEEPSEEK2, llama_model_default_params()));
            init_model(*mla, 1);
            mla->hparams.n_embd_head_k_mla_impl = 4;
            mla->hparams.n_embd_head_v_mla_impl = 4;
            GGML_ASSERT(llama_model_is_mla(mla.get()));
            llama_kv_cache kv_mla(*mla, false, mla->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, true, 16, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
            GGML_ASSERT(kv_mla.supports_sparse_kv());
            ggml_type tk = GGML_TYPE_COUNT, tv = GGML_TYPE_F16;
            bool vt = true;
            GGML_ASSERT(kv_mla.get_kv_layer_types(0, &tk, &tv, &vt));
            GGML_ASSERT(tk == GGML_TYPE_F16 && tv == GGML_TYPE_COUNT && !vt);
        }

        // P1-7: no_alloc cache must report supports_sparse_kv() == false, and unallocated rope_freqs returns -1
        {
            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
            init_model(*m, 1);
            llama_kv_cache kv_noalloc(*m, true, m->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, true, 16, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
            GGML_ASSERT(!kv_noalloc.supports_sparse_kv());

            ggml_context_ptr noalloc_ctx(ggml_init({ 4096, nullptr, true }));
            m->layers[0].rope_freqs = ggml_new_tensor_1d(noalloc_ctx.get(), GGML_TYPE_F32, 2);
            float factors[2] = { 0.0f, 0.0f };
            GGML_ASSERT(llama_model_rope_freq_factors(m.get(), 0, factors, 2) == -1);
            m->layers[0].rope_freqs = nullptr;
        }

        // P1-1: Shared-KV reuse aliases must be rejected by both inject and extract
        {
            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
            init_model(*m, 3);
            m->hparams.n_embd_head_k_full = 32;
            m->hparams.n_embd_head_v_full = 32;
            m->hparams.kv_source_impl[2]  = 1; // layer 2 shares layer 1's KV (Gemma4 convention)
            llama_kv_cache kv(*m, false, m->hparams, GGML_TYPE_F32, GGML_TYPE_F32,
                    false, false, true, 16, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr,
                    [](uint32_t il) { return il == 2 ? 1 : -1; }, nullptr);
            GGML_ASSERT(kv.supports_sparse_kv());
            {
                const auto lids = kv.get_layer_ids();
                GGML_ASSERT(lids.size() == 2 && lids[0] == 0 && lids[1] == 1);
            }

            std::vector<float> k0(2 * 32, 11.0f), v0(2 * 32, 12.0f);
            std::vector<float> k1(2 * 32, 21.0f), v1(2 * 32, 22.0f);
            llama_kv_layer_view good[2] = {
                { 0, 1, 32, k0.data(), v0.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                { 1, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
            };
            GGML_ASSERT(kv.seq_inject_sparse_kv(0, 0, 2, good, 2) == 0);

            // Attempt injection passing alias layer 2 instead of owner layer 1 -> must fail & preserve seq 0
            std::vector<float> ka(2 * 32, 99.0f), va(2 * 32, 99.0f);
            llama_kv_layer_view bad_alias[2] = {
                { 0, 1, 32, ka.data(), va.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                { 2, 1, 32, ka.data(), va.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
            };
            GGML_ASSERT(kv.seq_inject_sparse_kv(0, 0, 2, bad_alias, 2) == -1);

            // Alias extraction must also be rejected
            std::vector<float> ek(2 * 32, 0.0f), ev(2 * 32, 0.0f);
            llama_kv_layer_mut_view ex_alias = { 2, 1, 32, ek.data(), ev.data() };
            GGML_ASSERT(kv.seq_extract_sparse_kv(0, 0, 2, &ex_alias, 1) == -1);

            // Original owner layer 1 data must remain untouched
            llama_kv_layer_mut_view ex_owner = { 1, 1, 32, ek.data(), ev.data() };
            GGML_ASSERT(kv.seq_extract_sparse_kv(0, 0, 2, &ex_owner, 1) == 0);
            GGML_ASSERT(ek[0] == 21.0f && ev[0] == 22.0f);
        }

        // P2-1: Unified plain cache with n_seq_max == 2 must reject seq_id == 2
        {
            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
            init_model(*m, 1);
            m->hparams.n_embd_head_k_full = 32;
            m->hparams.n_embd_head_v_full = 32;
            llama_kv_cache kv(*m, false, m->hparams, GGML_TYPE_F32, GGML_TYPE_F32,
                    false, false, true, 16, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
            std::vector<float> k(32, 1.0f), v(32, 2.0f);
            llama_kv_layer_view lv = { 0, 1, 32, k.data(), v.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
            GGML_ASSERT(kv.seq_inject_sparse_kv(2, 0, 1, &lv, 1) == -1);
            GGML_ASSERT(kv.seq_inject_sparse_kv(-1, 0, 1, &lv, 1) == -1);
            GGML_ASSERT(kv.seq_inject_sparse_kv(1, 0, 1, &lv, 1) == 0);
        }

        // P0-2, P1-2, P1-3, P1-6, P2-1 on iSWA (both unified and separate-stream)
        for (bool unified : { true, false }) {
            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
            init_model(*m, 2);
            m->hparams.n_embd_head_k_full = 32;
            m->hparams.n_embd_head_v_full = 32;
            m->hparams.n_embd_head_k_swa  = 32;
            m->hparams.n_embd_head_v_swa  = 32;
            m->hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
            m->hparams.n_swa = 8;
            m->hparams.set_swa_pattern(2, true); // layer 0 = base/global, layer 1 = swa

            llama_kv_cache_iswa iswa(*m, false, m->hparams, GGML_TYPE_F32, GGML_TYPE_F32,
                    false, false, false, unified, 16, 2, 16, nullptr, nullptr, nullptr, nullptr);
            GGML_ASSERT(iswa.supports_sparse_kv());
            {
                ggml_type tk = GGML_TYPE_Q4_0, tv = GGML_TYPE_Q4_1;
                bool vt = true;
                GGML_ASSERT(llama_memory_get_kv_layer_types(&iswa, 0, &tk, &tv, &vt));
                GGML_ASSERT(tk == GGML_TYPE_F32 && tv == GGML_TYPE_F32 && vt == false);
                tk = GGML_TYPE_Q4_0; tv = GGML_TYPE_Q4_1; vt = true;
                GGML_ASSERT(llama_memory_get_kv_layer_types(&iswa, 1, &tk, &tv, &vt));
                GGML_ASSERT(tk == GGML_TYPE_F32 && tv == GGML_TYPE_F32 && vt == false);
                GGML_ASSERT(!llama_memory_get_kv_layer_types(&iswa, 2, &tk, &tv, &vt));
                GGML_ASSERT(tk == GGML_TYPE_F32 && tv == GGML_TYPE_F32 && vt == false);
            }

            std::vector<float> kb0(2 * 32, 5.0f),  vb0(2 * 32, 6.0f);
            std::vector<float> ks0(2 * 32, 7.0f),  vs0(2 * 32, 8.0f);
            std::vector<float> kb1(2 * 32, 15.0f), vb1(2 * 32, 16.0f);
            std::vector<float> ks1(2 * 32, 33.0f), vs1(2 * 32, 34.0f);

            llama_kv_layer_view full0[2] = {
                { 0, 1, 32, kb0.data(), vb0.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                { 1, 1, 32, ks0.data(), vs0.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
            };
            llama_kv_layer_view full1[2] = {
                { 0, 1, 32, kb1.data(), vb1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                { 1, 1, 32, ks1.data(), vs1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
            };
            GGML_ASSERT(iswa.seq_inject_sparse_kv(0, 6, 2, full0, 2) == 0);
            GGML_ASSERT(iswa.seq_inject_sparse_kv(1, 15, 2, full1, 2) == 0);

            // P0-2 + P2-1: invalid seq_ids (-1, -2, n_seq_max=2) must fail and preserve BOTH seq 0 & seq 1!
            for (llama_seq_id bad_seq : { (llama_seq_id) -1, (llama_seq_id) -2, (llama_seq_id) 2 }) {
                GGML_ASSERT(iswa.seq_inject_sparse_kv(bad_seq, 0, 2, full0, 2) == -1);
                GGML_ASSERT(iswa.seq_pos_max(0) == 7 && iswa.seq_pos_max(1) == 16);
                std::vector<float> ck(2 * 32), cv(2 * 32);
                llama_kv_layer_mut_view ex0 = { 0, 1, 32, ck.data(), cv.data() };
                GGML_ASSERT(iswa.seq_extract_sparse_kv(0, 6, 2, &ex0, 1) == 0 && ck[0] == 5.0f);
                llama_kv_layer_mut_view ex1 = { 1, 1, 32, ck.data(), cv.data() };
                GGML_ASSERT(iswa.seq_extract_sparse_kv(1, 15, 2, &ex1, 1) == 0 && ck[0] == 33.0f);
            }

            // P1-3: SWA-only injection must fail closed and preserve seq 0
            llama_kv_layer_view swa_only[1] = { { 1, 1, 32, ks1.data(), vs1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 } };
            GGML_ASSERT(iswa.seq_inject_sparse_kv(0, 0, 2, swa_only, 1) == -1);
            GGML_ASSERT(iswa.seq_pos_max(0) == 7);

            // P1-6: Preflight validation error on SWA layer (bad head_dim) must preserve seq 0
            llama_kv_layer_view bad_geom[2] = {
                { 0, 1, 32, kb1.data(), vb1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                { 1, 1, 16, ks1.data(), vs1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
            };
            GGML_ASSERT(iswa.seq_inject_sparse_kv(0, 0, 2, bad_geom, 2) == -1);
            GGML_ASSERT(iswa.seq_pos_max(0) == 7);

            // P1-2: Global-only snapshot of seq 0 restored over populated seq 1 must wipe seq 1's old SWA!
            llama_kv_layer_view base_only[1] = { { 0, 1, 32, kb0.data(), vb0.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 } };
            GGML_ASSERT(iswa.seq_inject_sparse_kv(0, 6, 2, base_only, 1) == 0);
            GGML_ASSERT(iswa.get_base()->seq_pos_max(0) == 7);
            GGML_ASSERT(iswa.get_swa ()->seq_pos_max(0) == -1);
            GGML_ASSERT(iswa.seq_pos_max(0) == 7);

            mem_io_writer w_glob;
            iswa.state_write(w_glob, 0, 0);
            mem_io_reader r_glob(w_glob.buf);
            iswa.state_read(r_glob, 1, 0);
            GGML_ASSERT(iswa.get_base()->seq_pos_max(1) == 7);
            GGML_ASSERT(iswa.get_swa ()->seq_pos_max(1) == -1);
            GGML_ASSERT(iswa.seq_pos_max(1) == 7);
            std::vector<float> ck(2 * 32), cv(2 * 32);
            llama_kv_layer_mut_view ex_stale_swa = { 1, 1, 32, ck.data(), cv.data() };
            GGML_ASSERT(iswa.seq_extract_sparse_kv(1, 15, 2, &ex_stale_swa, 1) == -1);

            // Empty snapshot restored over populated seq 1 must clear both base and SWA
            iswa.seq_rm(0, -1, -1);
            mem_io_writer w_empty;
            iswa.state_write(w_empty, 0, 0);
            mem_io_reader r_empty(w_empty.buf);
            iswa.state_read(r_empty, 1, 0);
            GGML_ASSERT(iswa.get_base()->seq_pos_max(1) == -1);
            GGML_ASSERT(iswa.get_swa ()->seq_pos_max(1) == -1);
            GGML_ASSERT(iswa.seq_pos_max(1) == -1);
        }

        // P1-4: Pending cross-stream seq_cp and pending seq_add must fail closed on inject & extract
        {
            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
            init_model(*m, 1);
            m->hparams.n_embd_head_k_full = 32;
            m->hparams.n_embd_head_v_full = 32;
            llama_kv_cache kv(*m, false, m->hparams, GGML_TYPE_F32, GGML_TYPE_F32,
                    false, false, false /* separate streams */, 16, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

            std::vector<float> k(2 * 32, 5.0f), v(2 * 32, 6.0f);
            llama_kv_layer_view lv = { 0, 1, 32, k.data(), v.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
            GGML_ASSERT(kv.seq_inject_sparse_kv(0, 6, 2, &lv, 1) == 0);

            // Queue pending cross-stream copy
            kv.seq_cp(0, 1, -1, -1);
            std::vector<float> ek(2 * 32), ev(2 * 32);
            llama_kv_layer_mut_view ex = { 0, 1, 32, ek.data(), ev.data() };
            GGML_ASSERT(kv.seq_extract_sparse_kv(1, 6, 2, &ex, 1) == -1);
            GGML_ASSERT(kv.seq_inject_sparse_kv(1, 0, 2, &lv, 1) == -1);
        }
        {
            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
            init_model(*m, 1);
            m->hparams.n_embd_head_k_full = 32;
            m->hparams.n_embd_head_v_full = 32;
            llama_kv_cache kv(*m, false, m->hparams, GGML_TYPE_F32, GGML_TYPE_F32,
                    false, false, true, 16, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

            std::vector<float> k(2 * 32, 5.0f), v(2 * 32, 6.0f);
            llama_kv_layer_view lv = { 0, 1, 32, k.data(), v.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
            GGML_ASSERT(kv.seq_inject_sparse_kv(0, 6, 2, &lv, 1) == 0);

            // Queue pending RoPE position shift
            kv.seq_add(0, 6, 8, 2);
            std::vector<float> ek(2 * 32), ev(2 * 32);
            llama_kv_layer_mut_view ex = { 0, 1, 32, ek.data(), ev.data() };
            GGML_ASSERT(kv.seq_extract_sparse_kv(0, 8, 2, &ex, 1) == -1);
            GGML_ASSERT(kv.seq_inject_sparse_kv(1, 0, 2, &lv, 1) == -1);
            GGML_ASSERT(llama_context_memory_update(nullptr, false) < 0);
        }

        // P1-5: BF16 FLT_MAX overflow & Q8_0 1e8 scale overflow must fail closed (clearing seq) plus finite roundtrip verification across supported KV types (including zero blocks)
        {
            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
            init_model(*m, 1);
            m->hparams.n_embd_head_k_full = 32;
            m->hparams.n_embd_head_v_full = 32;

            // BF16 overflow
            {
                llama_kv_cache kv(*m, false, m->hparams, GGML_TYPE_BF16, GGML_TYPE_BF16,
                        false, false, true, 16, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
                std::vector<float> k(32, 0.0f), v(32, 1.0f);
                k[0] = FLT_MAX;
                llama_kv_layer_view lv = { 0, 1, 32, k.data(), v.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                GGML_ASSERT(kv.seq_inject_sparse_kv(0, 0, 1, &lv, 1) == -1);
                GGML_ASSERT(kv.seq_pos_max(0) == -1);
            }

            // Q8_0 FP16 scale overflow (1e8 / 127 > 65504)
            {
                llama_kv_cache kv(*m, false, m->hparams, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
                        false, false, true, 16, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
                std::vector<float> k(32, 0.0f), v(32, 1.0f);
                k[0] = 1e8f;
                llama_kv_layer_view lv = { 0, 1, 32, k.data(), v.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                GGML_ASSERT(kv.seq_inject_sparse_kv(0, 0, 1, &lv, 1) == -1);
                GGML_ASSERT(kv.seq_pos_max(0) == -1);
            }

            // Finite roundtrip across all advertised types (zero block + ordinary block)
            for (ggml_type t : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16,
                                 GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1,
                                 GGML_TYPE_Q5_0, GGML_TYPE_Q5_1 }) {
                llama_kv_cache kv(*m, false, m->hparams, t, t,
                        false, false, true, 16, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
                GGML_ASSERT(kv.supports_sparse_kv());
                std::vector<float> k(2 * 32, 0.0f), v(2 * 32, 0.0f);
                for (size_t i = 0; i < 32; ++i) {
                    k[32 + i] = std::sin((float) i * 0.25f) * 3.0f;
                    v[32 + i] = std::cos((float) i * 0.25f) * 2.0f;
                }
                llama_kv_layer_view lv = { 0, 1, 32, k.data(), v.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                GGML_ASSERT(kv.seq_inject_sparse_kv(0, 3, 2, &lv, 1) == 0);
                std::vector<float> ek(2 * 32), ev(2 * 32);
                llama_kv_layer_mut_view ex = { 0, 1, 32, ek.data(), ev.data() };
                GGML_ASSERT(kv.seq_extract_sparse_kv(0, 3, 2, &ex, 1) == 0);
                for (size_t i = 0; i < 64; ++i) {
                    GGML_ASSERT(std::isfinite(ek[i]) && std::isfinite(ev[i]));
                }
            }
        }

        // #789 Panelist Hardening Tests (Layer 1):
        // 1. PLE / has_cell_ext() (ple_n_heads > 0) must fail closed in supports_sparse_kv()
        {
            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
            init_model(*m, 1);
            m->hparams.n_embd_head_k_full = 32;
            m->hparams.n_embd_head_v_full = 32;
            m->hparams.ple_n_heads = 4;
            llama_kv_cache kv_ple(*m, false, m->hparams, GGML_TYPE_F32, GGML_TYPE_F32,
                    false, false, true, 16, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
            GGML_ASSERT(kv_ple.has_cell_ext());
            GGML_ASSERT(!kv_ple.supports_sparse_kv());
            GGML_ASSERT(!llama_memory_supports_sparse_kv(&kv_ple));
        }

        // 2. seq_extract_sparse_kv with huge n_tokens > cells.size() must fail closed BEFORE pos_cells alloc
        {
            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
            init_model(*m, 1);
            m->hparams.n_embd_head_k_full = 32;
            m->hparams.n_embd_head_v_full = 32;
            llama_kv_cache kv(*m, false, m->hparams, GGML_TYPE_F32, GGML_TYPE_F32,
                    false, false, true, 16, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
            std::vector<float> k(32, 1.0f), v(32, 2.0f);
            llama_kv_layer_view lv = { 0, 1, 32, k.data(), v.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, 1, &lv, 1) == 0);
            llama_kv_layer_mut_view ex_huge = { 0, 1, 32, k.data(), v.data() };
            // 2^28 tokens would be 1 GiB for pos_cells if unchecked; must reject immediately!
            GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv, 0, 0, (1u << 28), &ex_huge, 1) == -1);
            GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv, 0, 0, 17, &ex_huge, 1) == -1);
        }

        // 3. Pre-seq_rm atomicity: NaN, Inf, BF16 FLT_MAX, Q8_0 1e8, and full-cache (-2) must preserve existing seq state!
        {
            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
            init_model(*m, 1);
            m->hparams.n_embd_head_k_full = 32;
            m->hparams.n_embd_head_v_full = 32;

            // Plain F32: NaN/Inf + full cache (-2) + own-cell reclamation when free_cells == 0
            {
                llama_kv_cache kv(*m, false, m->hparams, GGML_TYPE_F32, GGML_TYPE_F32,
                        false, false, true, 8, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
                std::vector<float> k0(4 * 32, 3.5f), v0(4 * 32, -2.5f);
                std::vector<float> k1(4 * 32, 7.0f), v1(4 * 32, 8.0f);
                llama_kv_layer_view lv0 = { 0, 1, 32, k0.data(), v0.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                llama_kv_layer_view lv1 = { 0, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, 4, &lv0, 1) == 0);
                GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 1, 0, 4, &lv1, 1) == 0);

                // Cache has 0 free cells; seq 0 owns 4 exclusive cells.
                // Requesting 5 tokens for seq 0 must fail with -2 AND preserve seq 0!
                std::vector<float> k5(5 * 32, 1.0f), v5(5 * 32, 1.0f);
                llama_kv_layer_view lv5 = { 0, 1, 32, k5.data(), v5.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, 5, &lv5, 1) == -2);
                GGML_ASSERT(kv.seq_pos_max(0) == 3);

                // Requesting NaN on seq 0 must fail with -1 AND preserve seq 0!
                std::vector<float> knan(4 * 32, 1.0f), vnan(4 * 32, 1.0f);
                knan[17] = std::numeric_limits<float>::quiet_NaN();
                llama_kv_layer_view lvnan = { 0, 1, 32, knan.data(), vnan.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, 4, &lvnan, 1) == -1);
                GGML_ASSERT(kv.seq_pos_max(0) == 3);
                std::vector<float> ek(4 * 32), ev(4 * 32);
                llama_kv_layer_mut_view ex = { 0, 1, 32, ek.data(), ev.data() };
                GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv, 0, 0, 4, &ex, 1) == 0);
                GGML_ASSERT(ek[0] == 3.5f && ev[0] == -2.5f);

                // Replacing seq 0 with 4 finite tokens when free_cells == 0 must SUCCEED by reclaiming seq 0's 4 cells!
                std::vector<float> krep(4 * 32, 9.25f), vrep(4 * 32, -4.75f);
                llama_kv_layer_view lvrep = { 0, 1, 32, krep.data(), vrep.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 2, 4, &lvrep, 1) == 0);
                GGML_ASSERT(kv.seq_pos_min(0) == 2 && kv.seq_pos_max(0) == 5);
                GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv, 0, 2, 4, &ex, 1) == 0);
                GGML_ASSERT(ek[0] == 9.25f && ev[0] == -4.75f);
            }

            // BF16 FLT_MAX and Q8_0 1e8 overflow must preserve pre-existing seq 0 state!
            {
                llama_kv_cache kv_bf16(*m, false, m->hparams, GGML_TYPE_BF16, GGML_TYPE_BF16,
                        false, false, true, 8, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
                std::vector<float> k_ok(32, 2.0f), v_ok(32, 4.0f);
                llama_kv_layer_view lv_ok = { 0, 1, 32, k_ok.data(), v_ok.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                GGML_ASSERT(kv_bf16.seq_inject_sparse_kv(0, 0, 1, &lv_ok, 1) == 0);
                std::vector<float> k_ovf(32, 0.0f), v_ovf(32, 1.0f);
                k_ovf[5] = FLT_MAX;
                llama_kv_layer_view lv_ovf = { 0, 1, 32, k_ovf.data(), v_ovf.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                GGML_ASSERT(kv_bf16.seq_inject_sparse_kv(0, 0, 1, &lv_ovf, 1) == -1);
                GGML_ASSERT(kv_bf16.seq_pos_max(0) == 0);
                std::vector<float> ek(32), ev(32);
                llama_kv_layer_mut_view ex = { 0, 1, 32, ek.data(), ev.data() };
                GGML_ASSERT(kv_bf16.seq_extract_sparse_kv(0, 0, 1, &ex, 1) == 0);
                GGML_ASSERT(ek[0] == 2.0f && ev[0] == 4.0f);
            }
            {
                llama_kv_cache kv_q8(*m, false, m->hparams, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
                        false, false, true, 8, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
                std::vector<float> k_ok(32, 1.0f), v_ok(32, -1.0f);
                llama_kv_layer_view lv_ok = { 0, 1, 32, k_ok.data(), v_ok.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                GGML_ASSERT(kv_q8.seq_inject_sparse_kv(0, 0, 1, &lv_ok, 1) == 0);
                std::vector<float> k_ovf(32, 0.0f), v_ovf(32, 1.0f);
                k_ovf[3] = 1e8f;
                llama_kv_layer_view lv_ovf = { 0, 1, 32, k_ovf.data(), v_ovf.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                GGML_ASSERT(kv_q8.seq_inject_sparse_kv(0, 0, 1, &lv_ovf, 1) == -1);
                GGML_ASSERT(kv_q8.seq_pos_max(0) == 0);
            }
        }

        // 4. v_trans = true (-fa off) roundtrip over contiguous AND fragmented runs (F32 + F16)
        for (ggml_type vt : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
            init_model(*m, 1);
            m->hparams.n_embd_head_k_full = 32;
            m->hparams.n_embd_head_v_full = 32;
            llama_kv_cache kv(*m, false, m->hparams, vt, vt,
                    true /* v_trans */, false, true, 16, 3, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
            GGML_ASSERT(llama_memory_supports_sparse_kv(&kv));

            // Create fragmented layout: seq 0 occupies [0..4), seq 1 occupies [4..8), seq 0 removes [0..2)
            std::vector<float> k0(4 * 32, 1.0f), v0(4 * 32, 2.0f);
            std::vector<float> k1(4 * 32, 3.0f), v1(4 * 32, 4.0f);
            llama_kv_layer_view lv0 = { 0, 1, 32, k0.data(), v0.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
            llama_kv_layer_view lv1 = { 0, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, 4, &lv0, 1) == 0);
            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 1, 0, 4, &lv1, 1) == 0);
            GGML_ASSERT(kv.seq_rm(0, 0, 2)); // frees cells 0..1 while cells 2..7 remain used

            // Inject 6 tokens into seq 2 -> spans fragmented runs [0..2) and [8..12)!
            std::vector<float> k2(6 * 32), v2(6 * 32);
            for (size_t i = 0; i < k2.size(); ++i) {
                k2[i] = (float) ((int) (i % 19) - 9) * 0.25f;
                v2[i] = (float) ((int) ((i * 3) % 23) - 11) * 0.25f;
            }
            llama_kv_layer_view lv2 = { 0, 1, 32, k2.data(), v2.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 2, 10, 6, &lv2, 1) == 0);
            std::vector<float> ek(6 * 32, 0.0f), ev(6 * 32, 0.0f);
            llama_kv_layer_mut_view ex2 = { 0, 1, 32, ek.data(), ev.data() };
            GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv, 2, 10, 6, &ex2, 1) == 0);
            const float tol = (vt == GGML_TYPE_F32) ? 1e-6f : 1e-2f;
            for (size_t i = 0; i < k2.size(); ++i) {
                GGML_ASSERT(std::fabs(ek[i] - k2[i]) <= tol);
                GGML_ASSERT(std::fabs(ev[i] - v2[i]) <= tol);
            }
        }

        // 5. head_dim = 64 Q8_0 (non-rotated) roundtrip + iSWA extract atomicity + RoPE getter null atomicity
        {
            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
            init_model(*m, 1);
            m->hparams.n_embd_head_k_full = 64;
            m->hparams.n_embd_head_v_full = 64;
            llama_kv_cache kv_hd64(*m, false, m->hparams, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
                    false, false, true, 16, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
            // If model has attn_rot active for head_dim=64 Q8_0, supports_sparse_kv() cleanly returns false; otherwise full inject/extract roundtrip must succeed.
            if (kv_hd64.supports_sparse_kv()) {
                std::vector<float> k64(2 * 64), v64(2 * 64);
                for (size_t i = 0; i < 2 * 64; ++i) {
                    k64[i] = std::sin((float) i * 0.2f);
                    v64[i] = std::cos((float) i * 0.2f);
                }
                llama_kv_layer_view lv64 = { 0, 1, 64, k64.data(), v64.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv_hd64, 0, 0, 2, &lv64, 1) == 0);
                std::vector<float> ek(2 * 64), ev(2 * 64);
                llama_kv_layer_mut_view ex64 = { 0, 1, 64, ek.data(), ev.data() };
                GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv_hd64, 0, 0, 2, &ex64, 1) == 0);
                for (size_t i = 0; i < 2 * 64; ++i) {
                    GGML_ASSERT(std::fabs(ek[i] - k64[i]) < 0.05f);
                    GGML_ASSERT(std::fabs(ev[i] - v64[i]) < 0.05f);
                }
            }
        }
        {
            // iSWA extract atomicity: if SWA layer fails (missing positions on global-only seq 0), caller's base output buffer MUST remain completely untouched!
            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
            init_model(*m, 2);
            m->hparams.n_embd_head_k_full = 32;
            m->hparams.n_embd_head_v_full = 32;
            m->hparams.n_embd_head_k_swa  = 32;
            m->hparams.n_embd_head_v_swa  = 32;
            m->hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
            m->hparams.n_swa = 8;
            m->hparams.set_swa_pattern(2, true);
            llama_kv_cache_iswa iswa(*m, false, m->hparams, GGML_TYPE_F32, GGML_TYPE_F32,
                    false, false, false, true, 16, 2, 16, nullptr, nullptr, nullptr, nullptr);
            std::vector<float> kb(2 * 32, 42.0f), vb(2 * 32, 43.0f);
            llama_kv_layer_view base_only[1] = { { 0, 1, 32, kb.data(), vb.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 } };
            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&iswa, 0, 0, 2, base_only, 1) == 0);

            std::vector<float> out_kb(2 * 32, -77.0f), out_vb(2 * 32, -88.0f);
            std::vector<float> out_ks(2 * 32, -99.0f), out_vs(2 * 32, -11.0f);
            llama_kv_layer_mut_view both[2] = {
                { 0, 1, 32, out_kb.data(), out_vb.data() },
                { 1, 1, 32, out_ks.data(), out_vs.data() },
            };
            GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&iswa, 0, 0, 2, both, 2) == -1);
            GGML_ASSERT(out_kb[0] == -77.0f && out_vb[0] == -88.0f);

            // Public C API llama_context_get_rope_params_layer(nullptr, ...) leaves outputs untouched
            float fb = 123.0f, fs = 456.0f, ef = 789.0f;
            uint32_t nr = 77u, nf = 88u;
            int32_t no = 99, rt = 55;
            bool kn = true;
            GGML_ASSERT(!llama_context_get_rope_params_layer(nullptr, 0, &fb, &fs, &nr, &no, &rt, &ef, &kn, nullptr, 0, &nf));
            GGML_ASSERT(fb == 123.0f && fs == 456.0f && ef == 789.0f && nr == 77u && nf == 88u && no == 99 && rt == 55 && kn == true);
        }

        // Hybrid state import/export tests (Cascade 3 CHSP, Qwen4 MHSP v2 + QSA idx + PLE, Hybrid iSWA)
        {
            // 1. Model metadata getters: null safety + Cascade 3 (Mamba2 + MoE-only + Attn) + Qwen4 (GDN + PLE + QSA)
            {
                GGML_ASSERT(!llama_model_has_kv_layer(nullptr, 0));
                GGML_ASSERT(!llama_model_is_recurrent_layer(nullptr, 0));
                GGML_ASSERT(!llama_model_is_ple_layer(nullptr, 0));
                GGML_ASSERT(llama_model_n_embd_r(nullptr) == 0);
                GGML_ASSERT(llama_model_n_embd_s(nullptr) == 0);
                GGML_ASSERT(llama_model_ple_conv_state_size(nullptr) == 0);
                GGML_ASSERT(llama_model_ssm_d_conv(nullptr) == 0);
                GGML_ASSERT(llama_model_ssm_d_inner(nullptr) == 0);
                GGML_ASSERT(llama_model_ssm_d_state(nullptr) == 0);
                GGML_ASSERT(llama_model_ssm_dt_rank(nullptr) == 0);
                GGML_ASSERT(llama_model_ssm_n_group(nullptr) == 0);
                GGML_ASSERT(llama_model_indexer_head_size(nullptr) == 0);
                GGML_ASSERT(llama_model_indexer_kpool(nullptr) == 0);
                GGML_ASSERT(llama_model_hc_mult(nullptr) == 0);
                GGML_ASSERT(llama_model_ple_ngram_size(nullptr) == 0);
                GGML_ASSERT(llama_model_ple_conv_kernel(nullptr) == 0);
                GGML_ASSERT(!llama_model_has_ple(nullptr));
                GGML_ASSERT(!llama_memory_supports_hybrid_state(nullptr));
                GGML_ASSERT(!llama_memory_has_idx_cache(nullptr));
                GGML_ASSERT(llama_memory_seq_inject_hybrid_state(nullptr, 0, 0, 1, nullptr) == -1);
                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(nullptr, 0, 0, 1, nullptr) == -1);
            }

            // 2. Cascade 3 (nemotron_h_moe -> llama_memory_hybrid): Mamba-2 + MoE-only + Attention, both rs_replay=false and true
            for (bool rs_replay : { false, true }) {
                std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_NEMOTRON_H_MOE, llama_model_default_params()));
                init_model(*m, 6);
                // Layers: 0=Mamba2, 1=MoE-only, 2=Attn, 3=Mamba2, 4=MoE-only, 5=Attn
                m->hparams.n_embd = 32;
                m->hparams.n_embd_head_k_full = 32;
                m->hparams.n_embd_head_v_full = 32;
                // Real Cascade 3 / nemotron_h_moe GGUFs carry unused legacy rope.dimension_count = 84 with default rope_pattern = 1 even though the architecture is pure NoPE.
                m->hparams.n_rot_full = 84;
                m->hparams.rope_pattern.fill(1);
                m->hparams.n_head_arr.fill(0);
                m->hparams.n_head_kv_arr.fill(0);
                m->hparams.is_recr_impl.fill(0);
                m->hparams.is_recr_impl[0] = 1;
                m->hparams.is_recr_impl[3] = 1;
                m->hparams.n_head_arr[2] = 4;    m->hparams.n_head_kv_arr[2] = 2;
                m->hparams.n_head_arr[5] = 4;    m->hparams.n_head_kv_arr[5] = 2;
                m->hparams.ssm_d_conv  = 4;  // n_taps = 3
                m->hparams.ssm_d_inner = 16; // n_head(4) * head_dim(4)
                m->hparams.ssm_d_state = 8;
                m->hparams.ssm_dt_rank = 4;
                m->hparams.ssm_n_group = 2;  // conv_dim = 16 + 2*2*8 = 48 -> r_elems = 3*48 = 144, s_elems = 16*8 = 128

                // Pure-NoPE nemotron_h_moe must report n_rot_layer == 0 despite unused rope.dimension_count = 84
                GGML_ASSERT(llama_model_rope_type(m.get()) == LLAMA_ROPE_TYPE_NONE);
                GGML_ASSERT(llama_model_n_rot_layer(m.get(), 2) == 0);
                GGML_ASSERT(llama_model_n_rot_layer(m.get(), 5) == 0);
                GGML_ASSERT(llama_model_n_rot_layer(m.get(), -1) == 0);
                GGML_ASSERT(llama_model_n_rot_layer(m.get(), 6) == 0);
                {
                    llama_cparams cp = {};
                    cp.yarn_ext_factor = 1.0f;
                    uint32_t nr = 99u, nf = 99u;
                    int32_t no = 99, rt = 99;
                    float ef = 99.0f;
                    bool kn = true;
                    GGML_ASSERT(llama_resolve_rope_params_layer(*m, cp, 2, nullptr, nullptr, &nr, &no, &rt, &ef, &kn, nullptr, 0, &nf));
                    GGML_ASSERT(nr == 0u && no == 0 && rt == LLAMA_ROPE_TYPE_NONE && ef == 0.0f && !kn && nf == 0u);
                    GGML_ASSERT(!llama_resolve_rope_params_layer(*m, cp, -1, nullptr, nullptr, &nr, &no, &rt, &ef, &kn, nullptr, 0, &nf));
                    GGML_ASSERT(!llama_resolve_rope_params_layer(*m, cp, 6, nullptr, nullptr, &nr, &no, &rt, &ef, &kn, nullptr, 0, &nf));
                }

                // RoPE-enabled arch must still honor per-layer rope_pattern and router_layer NoPE guards
                {
                    std::unique_ptr<llama_model> m_rope(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
                    init_model(*m_rope, 3);
                    m_rope->hparams.rope_type = LLAMA_ROPE_TYPE_NORM;
                    m_rope->hparams.n_rot_full = 64;
                    m_rope->hparams.rope_pattern.fill(1);
                    m_rope->hparams.rope_pattern[1] = 0; // per-layer NoPE
                    m_rope->hparams.router_layer = 2;    // router layer NoPE
                    GGML_ASSERT(llama_model_rope_type(m_rope.get()) == LLAMA_ROPE_TYPE_NORM);
                    GGML_ASSERT(llama_model_n_rot_layer(m_rope.get(), 0) == 64);
                    GGML_ASSERT(llama_model_n_rot_layer(m_rope.get(), 1) == 0);
                    GGML_ASSERT(llama_model_n_rot_layer(m_rope.get(), 2) == 0);

                    llama_cparams cp = {};
                    cp.yarn_ext_factor = 0.0f;
                    uint32_t nr = 99u, nf = 99u;
                    int32_t no = 99, rt = 99;
                    float ef = 99.0f;
                    bool kn = true;
                    GGML_ASSERT(llama_resolve_rope_params_layer(*m_rope, cp, 0, nullptr, nullptr, &nr, &no, &rt, &ef, &kn, nullptr, 0, &nf));
                    GGML_ASSERT(nr == 64u && rt == LLAMA_ROPE_TYPE_NORM && nf == 0u);
                    // Per-layer NoPE (rope_pattern[1] == 0) and router_layer (2) must normalize to n_rot == 0, LLAMA_ROPE_TYPE_NONE
                    cp.yarn_ext_factor = 1.0f;
                    for (int32_t nope_il : { 1, 2 }) {
                        nr = 99u; no = 99; rt = 99; ef = 99.0f; kn = true; nf = 99u;
                        GGML_ASSERT(llama_resolve_rope_params_layer(*m_rope, cp, nope_il, nullptr, nullptr, &nr, &no, &rt, &ef, &kn, nullptr, 0, &nf));
                        GGML_ASSERT(nr == 0u && no == 0 && rt == LLAMA_ROPE_TYPE_NONE && ef == 0.0f && !kn && nf == 0u);
                    }
                }

                // Verify model getters distinguish Mamba2 vs MoE-only vs Attention!
                GGML_ASSERT(!llama_model_has_kv_layer(m.get(), 0) &&  llama_model_is_recurrent_layer(m.get(), 0));
                GGML_ASSERT(!llama_model_has_kv_layer(m.get(), 1) && !llama_model_is_recurrent_layer(m.get(), 1));
                GGML_ASSERT( llama_model_has_kv_layer(m.get(), 2) && !llama_model_is_recurrent_layer(m.get(), 2));
                GGML_ASSERT(!llama_model_has_kv_layer(m.get(), 3) &&  llama_model_is_recurrent_layer(m.get(), 3));
                GGML_ASSERT(!llama_model_has_kv_layer(m.get(), 4) && !llama_model_is_recurrent_layer(m.get(), 4));
                GGML_ASSERT( llama_model_has_kv_layer(m.get(), 5) && !llama_model_is_recurrent_layer(m.get(), 5));
                GGML_ASSERT(!llama_model_has_kv_layer(m.get(), -1) && !llama_model_has_kv_layer(m.get(), 6));
                GGML_ASSERT(!llama_model_has_ple(m.get()));
                GGML_ASSERT(llama_model_n_embd_r(m.get()) == 144);
                GGML_ASSERT(llama_model_n_embd_s(m.get()) == 128);
                GGML_ASSERT(llama_model_ple_conv_state_size(m.get()) == 0);
                GGML_ASSERT(llama_model_ssm_d_conv(m.get()) == 4);
                GGML_ASSERT(llama_model_ssm_d_inner(m.get()) == 16);
                GGML_ASSERT(llama_model_ssm_d_state(m.get()) == 8);
                GGML_ASSERT(llama_model_ssm_dt_rank(m.get()) == 4);
                GGML_ASSERT(llama_model_ssm_n_group(m.get()) == 2);

                const uint32_t n_rs_seq = rs_replay ? 2u : 0u;
                llama_memory_hybrid mem(
                        *m, false,
                        GGML_TYPE_F16, GGML_TYPE_F16, false, 32, 0, LLAMA_SWA_TYPE_NONE,
                        GGML_TYPE_F32, GGML_TYPE_F32, 2,
                        2, n_rs_seq, rs_replay, false, true,
                        [&](int32_t il) { return llama_model_has_kv_layer(m.get(), il); },
                        [&](int32_t il) { return llama_model_is_recurrent_layer(m.get(), il); });

                GGML_ASSERT(llama_memory_supports_sparse_kv(&mem));
                GGML_ASSERT(llama_memory_supports_hybrid_state(&mem));
                GGML_ASSERT(!llama_memory_has_idx_cache(&mem));
                {
                    ggml_type tk = GGML_TYPE_Q4_0, tv = GGML_TYPE_Q4_1;
                    bool vt = true;
                    GGML_ASSERT(!llama_memory_get_kv_layer_types(&mem, 0, &tk, &tv, &vt));
                    GGML_ASSERT(!llama_memory_get_kv_layer_types(&mem, 1, &tk, &tv, &vt));
                    GGML_ASSERT(tk == GGML_TYPE_Q4_0 && tv == GGML_TYPE_Q4_1 && vt == true);
                    GGML_ASSERT(llama_memory_get_kv_layer_types(&mem, 2, &tk, &tv, &vt));
                    GGML_ASSERT(tk == GGML_TYPE_F16 && tv == GGML_TYPE_F16 && vt == false);
                    tk = GGML_TYPE_Q4_0; tv = GGML_TYPE_Q4_1; vt = true;
                    GGML_ASSERT(llama_memory_get_kv_layer_types(&mem, 5, &tk, &tv, &vt));
                    GGML_ASSERT(tk == GGML_TYPE_F16 && tv == GGML_TYPE_F16 && vt == false);
                }

                const uint32_t n_tok = 5;
                const uint32_t kv_n = n_tok * 2 * 32;
                const uint32_t r_n = 144;
                const uint32_t s_n = 128;

                std::vector<float> k2(kv_n), v2(kv_n), k5(kv_n), v5(kv_n);
                std::vector<float> r0(r_n), s0(s_n), r3(r_n), s3(s_n);
                for (uint32_t i = 0; i < kv_n; ++i) {
                    k2[i] = (float) ((int) (i % 29) - 14) * 0.25f;
                    v2[i] = (float) ((int) ((i * 3) % 31) - 15) * 0.25f;
                    k5[i] = (float) ((int) ((i * 5) % 23) - 11) * 0.25f;
                    v5[i] = (float) ((int) ((i * 7) % 19) - 9) * 0.25f;
                }
                // Asymmetric [n_taps=3, conv_dim=48] values to verify exact 2D transpose
                for (uint32_t tap = 0; tap < 3; ++tap) {
                    for (uint32_t ch = 0; ch < 48; ++ch) {
                        r0[tap * 48 + ch] = (float) tap * 100.0f + (float) ch * 0.5f + 1.0f;
                        r3[tap * 48 + ch] = (float) tap * 200.0f - (float) ch * 0.25f - 2.0f;
                    }
                }
                for (uint32_t i = 0; i < s_n; ++i) {
                    s0[i] = std::sin((float) i * 0.13f) * 3.0f;
                    s3[i] = std::cos((float) i * 0.17f) * 2.5f;
                }

                llama_kv_layer_view kv_views[2] = {
                    { 2, 2, 32, k2.data(), v2.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                    { 5, 2, 32, k5.data(), v5.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                };
                llama_recurrent_layer_view recr_views[2] = {
                    { 0, r_n, s_n, 0, r0.data(), s0.data(), nullptr },
                    { 3, r_n, s_n, 0, r3.data(), s3.data(), nullptr },
                };

                // Attention-only sparse KV inject must FAIL CLOSED on hybrid memory
                GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&mem, 0, 0, n_tok, kv_views, 2) == -1);
                GGML_ASSERT(mem.seq_pos_max(0) == -1);

                llama_hybrid_state_view state_in = { kv_views, 2, recr_views, 2, nullptr, 0, nullptr, 0 };

                // Non-zero pos_offset must FAIL CLOSED
                GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 1, n_tok, &state_in) == -1);
                GGML_ASSERT(mem.seq_pos_max(0) == -1);

                // Valid hybrid inject at pos_offset == 0
                GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &state_in) == 0);
                GGML_ASSERT(mem.get_mem_attn()->seq_pos_min(0) == 0 && mem.get_mem_attn()->seq_pos_max(0) == (llama_pos) (n_tok - 1));
                GGML_ASSERT(mem.seq_pos_min(0) == (llama_pos) (n_tok - 1) && mem.seq_pos_max(0) == (llama_pos) (n_tok - 1));

                // Verify internal recurrent cell metadata & physical layout (transpose vs rs_replay)
                {
                    auto * recr = mem.get_mem_recr();
                    const int32_t cid = recr->cells[0].tail;
                    GGML_ASSERT(cid >= 0 && recr->cells[cid].src == cid && recr->cells[cid].rs_pend == 0);
                    const ggml_tensor * rt0 = recr->r_l[0];
                    std::vector<float> raw_r((size_t) rt0->ne[0]);
                    ggml_backend_tensor_get(rt0, raw_r.data(), (size_t) cid * rt0->nb[1], (size_t) rt0->ne[0] * sizeof(float));
                    if (!rs_replay) {
                        GGML_ASSERT(rt0->ne[0] == (int64_t) r_n);
                        for (uint32_t tap = 0; tap < 3; ++tap) {
                            for (uint32_t ch = 0; ch < 48; ++ch) {
                                GGML_ASSERT(raw_r[ch * 3 + tap] == r0[tap * 48 + ch]);
                            }
                        }
                    } else {
                        GGML_ASSERT(rt0->ne[0] == (int64_t) (48u * (3u + n_rs_seq + 1u)));
                        for (uint32_t i = 0; i < r_n; ++i) {
                            GGML_ASSERT(raw_r[i] == r0[i]);
                        }
                        for (size_t i = r_n; i < raw_r.size(); ++i) {
                            GGML_ASSERT(raw_r[i] == 0.0f);
                        }
                    }
                }

                // Read-only attention KV extract works
                std::vector<float> ek2(kv_n), ev2(kv_n), ek5(kv_n), ev5(kv_n);
                llama_kv_layer_mut_view kv_out[2] = {
                    { 2, 2, 32, ek2.data(), ev2.data() },
                    { 5, 2, 32, ek5.data(), ev5.data() },
                };
                GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&mem, 0, 0, n_tok, kv_out, 2) == 0);
                for (uint32_t i = 0; i < kv_n; ++i) {
                    GGML_ASSERT(std::fabs(ek2[i] - k2[i]) <= 1e-2f && std::fabs(ev2[i] - v2[i]) <= 1e-2f);
                    GGML_ASSERT(std::fabs(ek5[i] - k5[i]) <= 1e-2f && std::fabs(ev5[i] - v5[i]) <= 1e-2f);
                }

                // Full hybrid state extract matches bit-for-bit on F32 recurrent + within F16 tol on KV
                std::vector<float> er0(r_n, -99.0f), es0(s_n, -99.0f), er3(r_n, -99.0f), es3(s_n, -99.0f);
                llama_recurrent_layer_mut_view recr_out[2] = {
                    { 0, r_n, s_n, 0, er0.data(), es0.data(), nullptr },
                    { 3, r_n, s_n, 0, er3.data(), es3.data(), nullptr },
                };
                llama_hybrid_state_mut_view state_out = { kv_out, 2, recr_out, 2, nullptr, 0, nullptr, 0 };
                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &state_out) == 0);
                for (uint32_t i = 0; i < r_n; ++i) {
                    GGML_ASSERT(er0[i] == r0[i] && er3[i] == r3[i]);
                }
                for (uint32_t i = 0; i < s_n; ++i) {
                    GGML_ASSERT(es0[i] == s0[i] && es3[i] == s3[i]);
                }

                // Fail-closed extract checks: pos_start > 0 or partial tail length must reject AND leave caller buffers untouched!
                std::fill(er0.begin(), er0.end(), -77.0f);
                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 1, n_tok - 1, &state_out) == -1);
                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok - 1, &state_out) == -1);
                GGML_ASSERT(er0[0] == -77.0f);

                // rs_replay uncommitted pending tokens must fail closed on extract
                if (rs_replay) {
                    auto * recr = mem.get_mem_recr();
                    const int32_t cid = recr->cells[0].tail;
                    recr->cells[cid].rs_pend = 1;
                    GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &state_out) == -1);
                    GGML_ASSERT(er0[0] == -77.0f);
                    recr->cells[cid].rs_pend = 0;
                }

                // Preflight atomicity: NaN in r_f32 or s_f32, unexpected p_f32, unexpected idx_layers, or missing recurrent layer must fail closed (-1) AND preserve existing seq 0!
                {
                    auto r0_bad = r0;
                    r0_bad[7] = std::numeric_limits<float>::quiet_NaN();
                    llama_recurrent_layer_view recr_bad[2] = {
                        { 0, r_n, s_n, 0, r0_bad.data(), s0.data(), nullptr },
                        { 3, r_n, s_n, 0, r3.data(), s3.data(), nullptr },
                    };
                    llama_hybrid_state_view st_bad = { kv_views, 2, recr_bad, 2, nullptr, 0, nullptr, 0 };
                    GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_bad) == -1);

                    // Missing layer
                    llama_hybrid_state_view st_missing = { kv_views, 2, recr_views, 1, nullptr, 0, nullptr, 0 };
                    GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_missing) == -1);

                    // Unexpected p_f32 on non-PLE layer
                    float dummy_p = 1.0f;
                    llama_recurrent_layer_view recr_ple[2] = {
                        { 0, r_n, s_n, 1, r0.data(), s0.data(), &dummy_p },
                        { 3, r_n, s_n, 0, r3.data(), s3.data(), nullptr },
                    };
                    llama_hybrid_state_view st_ple = { kv_views, 2, recr_ple, 2, nullptr, 0, nullptr, 0 };
                    GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_ple) == -1);

                    // Unexpected idx_layers on non-idx hybrid memory
                    float dummy_idx = 0.0f;
                    llama_idx_layer_view idx_v = { 2, 1, 1, 0, &dummy_idx, nullptr, nullptr };
                    llama_hybrid_state_view st_idx = { kv_views, 2, recr_views, 2, &idx_v, 1, nullptr, 0 };
                    GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_idx) == -1);

                    // Verify seq 0 is completely preserved after all rejected calls!
                    GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &state_out) == 0);
                    GGML_ASSERT(er0[0] == r0[0] && es0[0] == s0[0] && std::fabs(ek2[0] - k2[0]) <= 1e-2f);
                }

                // Multi-sequence isolation + capacity overflow (-2) preserves prior state
                GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 1, 0, n_tok, &state_in) == 0);
                // KV has 32 cells, seq 0 & 1 use 10 cells (22 free); requesting 28 tokens for seq 0 needs 28 > 22+5=27 -> -2!
                std::vector<float> kbig(28 * 2 * 32, 1.0f), vbig(28 * 2 * 32, 1.0f);
                llama_kv_layer_view kv_big[2] = {
                    { 2, 2, 32, kbig.data(), vbig.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                    { 5, 2, 32, kbig.data(), vbig.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                };
                llama_hybrid_state_view st_big = { kv_big, 2, recr_views, 2, nullptr, 0, nullptr, 0 };
                GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, 28, &st_big) == -2);
                GGML_ASSERT(mem.seq_pos_max(0) == (llama_pos) (n_tok - 1));
                GGML_ASSERT(mem.seq_pos_max(1) == (llama_pos) (n_tok - 1));

                // Non-replay rollback snapshot plane (n_rs_seq > 0, rs_replay == false): verify extract reads rs_idx[seq_id] and fresh inject resets rs_idx to 0.
                if (!rs_replay) {
                    llama_memory_hybrid mem_snap(
                            *m, false,
                            GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, 32, 0, LLAMA_SWA_TYPE_NONE,
                            GGML_TYPE_F32, GGML_TYPE_F32, 2,
                            2, 2 /* n_rs_seq */, false /* rs_replay */, false, true,
                            [&](int32_t il) { return llama_model_has_kv_layer(m.get(), il); },
                            [&](int32_t il) { return llama_model_is_recurrent_layer(m.get(), il); });
                    GGML_ASSERT(llama_memory_supports_hybrid_state(&mem_snap));
                    GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem_snap, 0, 0, n_tok, &state_in) == 0);
                    auto * recr = mem_snap.get_mem_recr();
                    const int32_t cid = recr->cells[0].tail;
                    GGML_ASSERT(cid >= 0);
                    // Populate plane 1 of s_l[0] with distinct sentinel values, simulate rollback to plane 1
                    std::vector<float> s0_plane1(s_n, 42.5f);
                    const uint32_t row1 = 1u * recr->size + (uint32_t) cid;
                    ggml_backend_tensor_set(recr->s_l[0], s0_plane1.data(), (size_t) row1 * recr->s_l[0]->nb[1], s_n * sizeof(float));
                    recr->set_rs_idx(0, 1);
                    std::vector<float> es0_snap(s_n, 0.0f), er0_snap(r_n, 0.0f);
                    llama_recurrent_layer_mut_view snap_out = { 0, r_n, s_n, 0, er0_snap.data(), es0_snap.data(), nullptr };
                    llama_hybrid_state_mut_view st_snap_out = { nullptr, 0, &snap_out, 1, nullptr, 0, nullptr, 0 };
                    GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem_snap, 0, 0, n_tok, &st_snap_out) == 0);
                    GGML_ASSERT(es0_snap[0] == 42.5f && es0_snap[s_n - 1] == 42.5f);
                    // Fresh inject must reset rs_idx[0] back to 0 and restore plane 0 cleanly!
                    GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem_snap, 0, 0, n_tok, &state_in) == 0);
                    GGML_ASSERT(recr->rs_idx[0] == 0);
                    GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem_snap, 0, 0, n_tok, &st_snap_out) == 0);
                    GGML_ASSERT(es0_snap[0] == s0[0]);
                }
            }

            // 2b. Unsupported exotic recurrent variant (RWKV wkv_head_size > 0) must fail closed
            {
                std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_NEMOTRON_H_MOE, llama_model_default_params()));
                init_model(*m, 2);
                m->hparams.n_embd = 32;
                m->hparams.n_embd_head_k_full = 32;
                m->hparams.n_embd_head_v_full = 32;
                m->hparams.is_recr_impl[0] = 1;
                m->hparams.is_recr_impl[1] = 0;
                m->hparams.wkv_head_size = 8;
                llama_memory_hybrid mem_rwkv(
                        *m, false,
                        GGML_TYPE_F32, GGML_TYPE_F32, false, 16, 0, LLAMA_SWA_TYPE_NONE,
                        GGML_TYPE_F32, GGML_TYPE_F32, 1,
                        1, 0, false, false, true);
                GGML_ASSERT(!llama_memory_supports_hybrid_state(&mem_rwkv));
                GGML_ASSERT(!llama_memory_supports_sparse_kv(&mem_rwkv));
            }

            // 3. Qwen4 (qwen4exp -> llama_memory_hybrid_idx): IMRoPE + PLE (tok_hist + p_f32) + QSA mem_idx (ring+pooled & k_raw)
            for (bool rs_replay : { false, true }) {
                std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
                init_model(*m, 4);
                // Layers: 0,1,2=GDN (layer 1 is PLE), 3=QSA Attention + Indexer
                m->hparams.n_embd = 8;
                m->hparams.n_embd_head_k_full = 32;
                m->hparams.n_embd_head_v_full = 32;
                m->hparams.n_head_arr.fill(2);
                m->hparams.n_head_kv_arr.fill(1);
                m->hparams.rope_type = LLAMA_ROPE_TYPE_IMROPE; // n_pos_per_embd() == 4
                m->hparams.is_recr_impl.fill(0);
                m->hparams.is_recr_impl[0] = 1;
                m->hparams.is_recr_impl[1] = 1;
                m->hparams.is_recr_impl[2] = 1;
                m->hparams.is_recr_impl[3] = 0;
                m->hparams.ssm_d_conv  = 4;  // n_taps = 3
                m->hparams.ssm_d_state = 8;  // dk = dv = 8
                m->hparams.ssm_n_group = 2;  // nk = 2
                m->hparams.ssm_dt_rank = 4;  // nv = 4
                m->hparams.ssm_d_inner = 32; // nv * dv = 32 -> conv_dim = 32 + 2*2*8 = 64, r_elems = 192, s_elems = 256
                m->hparams.dsv4_hc_mult = 2;
                m->hparams.ple_ngram_size = 2;
                m->hparams.ple_conv_kernel = 3; // n_win_p = (3-1)*2 = 4, p_ch = 2*8 = 16, p_elems = 64
                m->hparams.ple_n_heads = 4;
                m->hparams.is_ple_impl.reset();
                m->hparams.is_ple_impl.set(1);
                m->hparams.indexer_head_size = 32;
                m->hparams.indexer_kpool = 4;
                m->hparams.indexer_kpool_row = 2;
                m->hparams.indexer_kpool_by_order = true;

                GGML_ASSERT(!llama_model_has_kv_layer(m.get(), 0) &&  llama_model_is_recurrent_layer(m.get(), 0) && !llama_model_is_ple_layer(m.get(), 0));
                GGML_ASSERT(!llama_model_has_kv_layer(m.get(), 1) &&  llama_model_is_recurrent_layer(m.get(), 1) &&  llama_model_is_ple_layer(m.get(), 1));
                GGML_ASSERT(!llama_model_has_kv_layer(m.get(), 2) &&  llama_model_is_recurrent_layer(m.get(), 2) && !llama_model_is_ple_layer(m.get(), 2));
                GGML_ASSERT( llama_model_has_kv_layer(m.get(), 3) && !llama_model_is_recurrent_layer(m.get(), 3) && !llama_model_is_ple_layer(m.get(), 3));
                GGML_ASSERT(llama_model_has_ple(m.get()));
                GGML_ASSERT(llama_model_ple_conv_state_size(m.get()) == 64);
                GGML_ASSERT(llama_model_indexer_head_size(m.get()) == 32);
                GGML_ASSERT(llama_model_indexer_kpool(m.get()) == 4);
                GGML_ASSERT(llama_model_hc_mult(m.get()) == 2);
                GGML_ASSERT(llama_model_ple_ngram_size(m.get()) == 2);
                GGML_ASSERT(llama_model_ple_conv_kernel(m.get()) == 3);

                const uint32_t n_rs_seq = rs_replay ? 2u : 0u;
                llama_memory_hybrid_idx mem(
                        *m, false,
                        GGML_TYPE_F16, GGML_TYPE_F16, false, 128, 0, LLAMA_SWA_TYPE_NONE,
                        GGML_TYPE_F32, GGML_TYPE_F32, 2,
                        2, n_rs_seq, rs_replay, false, true,
                        [&](int32_t il) { return !m->hparams.is_recr(il); },
                        [&](int32_t il) { return  m->hparams.is_recr(il); },
                        [&](int32_t il) { return !m->hparams.is_recr(il); });

                GGML_ASSERT(llama_memory_supports_sparse_kv(&mem));
                GGML_ASSERT(llama_memory_supports_hybrid_state(&mem));
                GGML_ASSERT(llama_memory_has_idx_cache(&mem));
                {
                    ggml_type tk = GGML_TYPE_Q4_0, tv = GGML_TYPE_Q4_1;
                    bool vt = true;
                    GGML_ASSERT(!llama_memory_get_kv_layer_types(&mem, 0, &tk, &tv, &vt));
                    GGML_ASSERT(tk == GGML_TYPE_Q4_0 && tv == GGML_TYPE_Q4_1 && vt == true);
                    GGML_ASSERT(llama_memory_get_kv_layer_types(&mem, 3, &tk, &tv, &vt));
                    GGML_ASSERT(tk == GGML_TYPE_F16 && tv == GGML_TYPE_F16 && vt == false);
                }

                // Mode A: Canonical MHSP v2 ring_f32 + pooled_f32 with ring wraparound (n_tokens = 70 > 64, kpool = 4 -> n_pool = 17, 2 tail)
                const uint32_t n_tok = 70;
                const uint32_t n_pool = n_tok / 4; // 17
                const uint32_t r_n = 192;
                const uint32_t s_n = 256;
                const uint32_t p_n = 64;

                std::vector<float> k3(n_tok * 32), v3(n_tok * 32);
                std::vector<llama_token> tok_hist(n_tok);
                for (uint32_t i = 0; i < n_tok; ++i) {
                    tok_hist[i] = 1000 + (llama_token) i;
                    for (uint32_t d = 0; d < 32; ++d) {
                        k3[i * 32 + d] = (float) ((int) ((i + d) % 21) - 10) * 0.25f;
                        v3[i * 32 + d] = (float) ((int) ((i * 2 + d) % 17) - 8) * 0.25f;
                    }
                }
                std::vector<float> r0(r_n), s0(s_n), r1(r_n), s1(s_n), p1(p_n), r2(r_n), s2(s_n);
                for (uint32_t i = 0; i < r_n; ++i) {
                    r0[i] = (float) i * 0.1f;
                    r1[i] = (float) i * -0.15f + 2.0f;
                    r2[i] = (float) i * 0.05f - 1.0f;
                }
                for (uint32_t i = 0; i < s_n; ++i) {
                    s0[i] = std::sin((float) i * 0.1f);
                    s1[i] = std::cos((float) i * 0.11f);
                    s2[i] = std::sin((float) i * 0.19f) * 2.0f;
                }
                // Asymmetric [n_win_p=4, p_ch=16] PLE conv state
                for (uint32_t tap = 0; tap < 4; ++tap) {
                    for (uint32_t ch = 0; ch < 16; ++ch) {
                        p1[tap * 16 + ch] = (float) tap * 50.0f + (float) ch * 0.5f + 0.25f;
                    }
                }

                std::vector<float> ring3(64 * 32, 0.0f);
                for (uint32_t pos = n_tok - 64; pos < n_tok; ++pos) {
                    const uint32_t slot = pos & 63u;
                    for (uint32_t d = 0; d < 32; ++d) {
                        ring3[slot * 32 + d] = (float) ((int) ((pos * 3 + d) % 25) - 12) * 0.25f;
                    }
                }
                std::vector<float> pooled3(n_pool * 32);
                for (uint32_t b = 0; b < n_pool; ++b) {
                    for (uint32_t d = 0; d < 32; ++d) {
                        pooled3[b * 32 + d] = (float) ((int) ((b * 5 + d) % 23) - 11) * 0.25f;
                    }
                }

                llama_kv_layer_view kv_v = { 3, 1, 32, k3.data(), v3.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                llama_recurrent_layer_view recr_v[3] = {
                    { 0, r_n, s_n, 0,   r0.data(), s0.data(), nullptr },
                    { 1, r_n, s_n, p_n, r1.data(), s1.data(), p1.data() },
                    { 2, r_n, s_n, 0,   r2.data(), s2.data(), nullptr },
                };
                llama_idx_layer_view idx_v = { 3, 32, 4, n_pool, nullptr, ring3.data(), pooled3.data() };

                // Missing tok_hist on PLE model must FAIL CLOSED
                {
                    llama_hybrid_state_view st_notok = { &kv_v, 1, recr_v, 3, &idx_v, 1, nullptr, 0 };
                    GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_notok) == -1);
                }
                // Missing idx_layers on hybrid_idx memory must FAIL CLOSED
                {
                    llama_hybrid_state_view st_noidx = { &kv_v, 1, recr_v, 3, nullptr, 0, tok_hist.data(), n_tok };
                    GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_noidx) == -1);
                }
                // Missing p_f32 on PLE layer 1 must FAIL CLOSED
                {
                    llama_recurrent_layer_view recr_nople[3] = {
                        { 0, r_n, s_n, 0, r0.data(), s0.data(), nullptr },
                        { 1, r_n, s_n, 0, r1.data(), s1.data(), nullptr },
                        { 2, r_n, s_n, 0, r2.data(), s2.data(), nullptr },
                    };
                    llama_hybrid_state_view st_nople = { &kv_v, 1, recr_nople, 3, &idx_v, 1, tok_hist.data(), n_tok };
                    GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_nople) == -1);
                }
                // ring_f32 without pooled_f32 when n_pool > 0 must FAIL CLOSED
                {
                    llama_idx_layer_view idx_bad = { 3, 32, 4, 0, nullptr, ring3.data(), nullptr };
                    llama_hybrid_state_view st_bad = { &kv_v, 1, recr_v, 3, &idx_bad, 1, tok_hist.data(), n_tok };
                    GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_bad) == -1);
                }

                // Valid Mode A inject
                llama_hybrid_state_view st_a = { &kv_v, 1, recr_v, 3, &idx_v, 1, tok_hist.data(), n_tok };
                GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_a) == 0);
                GGML_ASSERT(mem.get_mem_attn()->seq_pos_min(0) == 0 && mem.get_mem_attn()->seq_pos_max(0) == (llama_pos) (n_tok - 1));
                GGML_ASSERT(mem.seq_pos_min(0) == (llama_pos) (n_tok - 1) && mem.seq_pos_max(0) == (llama_pos) (n_tok - 1));
                GGML_ASSERT(mem.mem_idx_stale_get()[0] == llama_memory_hybrid_idx::POS_CLEAN);

                // Verify IMRoPE 1D ext.x == ext.y == pos and ext.tok == tok_hist[i] on BOTH mem_attn and mem_idx!
                {
                    const auto & attn_cells = mem.get_mem_attn()->get_cells(0);
                    const auto & idx_cells  = mem.get_mem_idx()->get_cells(0);
                    for (const auto & [pos, cell] : attn_cells.seq_pos_get(0)) {
                        const auto ea = attn_cells.ext_get(cell);
                        const auto ei = idx_cells.ext_get(cell);
                        GGML_ASSERT(idx_cells.seq_has(cell, 0) && idx_cells.pos_get(cell) == pos);
                        GGML_ASSERT(ea.x == pos && ea.y == pos && ea.tok == tok_hist[(size_t) pos]);
                        GGML_ASSERT(ei.x == pos && ei.y == pos && ei.tok == tok_hist[(size_t) pos]);
                    }
                }

                // Extract Mode A and verify exact KV, GDN, PLE conv, ring wraparound, pooled keys, and tok_hist!
                std::vector<float> ek3(n_tok * 32), ev3(n_tok * 32);
                std::vector<float> er0(r_n), es0(s_n), er1(r_n), es1(s_n), ep1(p_n), er2(r_n), es2(s_n);
                std::vector<float> ering3(64 * 32, -1.0f), epooled3(n_pool * 32, -1.0f);
                std::vector<llama_token> etok(n_tok, -1);

                llama_kv_layer_mut_view kv_out = { 3, 1, 32, ek3.data(), ev3.data() };
                llama_recurrent_layer_mut_view recr_out[3] = {
                    { 0, r_n, s_n, 0,   er0.data(), es0.data(), nullptr },
                    { 1, r_n, s_n, p_n, er1.data(), es1.data(), ep1.data() },
                    { 2, r_n, s_n, 0,   er2.data(), es2.data(), nullptr },
                };
                llama_idx_layer_mut_view idx_out = { 3, 32, 4, n_pool, nullptr, ering3.data(), epooled3.data() };
                llama_hybrid_state_mut_view st_out = { &kv_out, 1, recr_out, 3, &idx_out, 1, etok.data(), n_tok };

                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &st_out) == 0);
                for (uint32_t i = 0; i < n_tok; ++i) {
                    GGML_ASSERT(etok[i] == tok_hist[i]);
                }
                for (size_t i = 0; i < k3.size(); ++i) {
                    GGML_ASSERT(std::fabs(ek3[i] - k3[i]) <= 1e-2f && std::fabs(ev3[i] - v3[i]) <= 1e-2f);
                }
                for (uint32_t i = 0; i < r_n; ++i) {
                    GGML_ASSERT(er0[i] == r0[i] && er1[i] == r1[i] && er2[i] == r2[i]);
                }
                for (uint32_t i = 0; i < s_n; ++i) {
                    GGML_ASSERT(es0[i] == s0[i] && es1[i] == s1[i] && es2[i] == s2[i]);
                }
                for (uint32_t i = 0; i < p_n; ++i) {
                    GGML_ASSERT(ep1[i] == p1[i]);
                }
                for (size_t i = 0; i < ring3.size(); ++i) {
                    GGML_ASSERT(std::fabs(ering3[i] - ring3[i]) <= 1e-2f);
                }
                for (size_t i = 0; i < pooled3.size(); ++i) {
                    GGML_ASSERT(std::fabs(epooled3[i] - pooled3[i]) <= 1e-2f);
                }

                // Mode B: Full k_raw_f32 with deferred pooling (pooled_f32 == nullptr) on seq 1
                const uint32_t n_tok1 = 10; // n_pool = 2
                std::vector<float> k3_1(n_tok1 * 32, 1.5f), v3_1(n_tok1 * 32, -1.5f);
                std::vector<float> kraw_1(n_tok1 * 32);
                std::vector<llama_token> tok1(n_tok1);
                for (uint32_t i = 0; i < n_tok1; ++i) {
                    tok1[i] = 2000 + (llama_token) i;
                    for (uint32_t d = 0; d < 32; ++d) {
                        kraw_1[i * 32 + d] = (float) ((int) ((i * 7 + d) % 19) - 9) * 0.25f;
                    }
                }
                llama_kv_layer_view kv_v1 = { 3, 1, 32, k3_1.data(), v3_1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                llama_idx_layer_view idx_v1 = { 3, 32, 4, 0, kraw_1.data(), nullptr, nullptr };
                llama_hybrid_state_view st_b = { &kv_v1, 1, recr_v, 3, &idx_v1, 1, tok1.data(), n_tok1 };

                GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 1, 0, n_tok1, &st_b) == 0);
                // seq 1 must be marked stale (needs re-pooling), while seq 0 remains POS_CLEAN!
                GGML_ASSERT(mem.mem_idx_stale_get()[1] == 0);
                GGML_ASSERT(mem.mem_idx_stale_get()[0] == llama_memory_hybrid_idx::POS_CLEAN);

                // Stale pooled extract on seq 1 MUST fail closed (-1) without touching caller buffers!
                std::vector<float> epooled_1(2 * 32, -55.0f);
                llama_idx_layer_mut_view idx_stale_out = { 3, 32, 4, 2, nullptr, nullptr, epooled_1.data() };
                llama_hybrid_state_mut_view st_stale_out = { nullptr, 0, nullptr, 0, &idx_stale_out, 1, nullptr, 0 };
                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 1, 0, n_tok1, &st_stale_out) == -1);
                GGML_ASSERT(epooled_1[0] == -55.0f);

                // Raw + ring extract (without pooled) on seq 1 succeeds and unused ring slots [10..63] are zeroed
                std::vector<float> ekraw_1(n_tok1 * 32, -1.0f), ering_1(64 * 32, -1.0f);
                llama_idx_layer_mut_view idx_raw_out = { 3, 32, 4, 0, ekraw_1.data(), ering_1.data(), nullptr };
                llama_hybrid_state_mut_view st_raw_out = { nullptr, 0, nullptr, 0, &idx_raw_out, 1, nullptr, 0 };
                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 1, 0, n_tok1, &st_raw_out) == 0);
                for (size_t i = 0; i < kraw_1.size(); ++i) {
                    GGML_ASSERT(std::fabs(ekraw_1[i] - kraw_1[i]) <= 1e-2f);
                    GGML_ASSERT(std::fabs(ering_1[i] - kraw_1[i]) <= 1e-2f);
                }
                for (size_t i = n_tok1 * 32; i < ering_1.size(); ++i) {
                    GGML_ASSERT(ering_1[i] == 0.0f);
                }

                // NaN in ring_f32 or p_f32 fails closed and preserves seq 0!
                auto ring_bad = ring3;
                ring_bad[3] = std::numeric_limits<float>::infinity();
                llama_idx_layer_view idx_nan = { 3, 32, 4, n_pool, nullptr, ring_bad.data(), pooled3.data() };
                llama_hybrid_state_view st_nan = { &kv_v, 1, recr_v, 3, &idx_nan, 1, tok_hist.data(), n_tok };
                GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_nan) == -1);
                GGML_ASSERT(mem.mem_idx_stale_get()[0] == llama_memory_hybrid_idx::POS_CLEAN);
                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &st_out) == 0);
                GGML_ASSERT(etok[0] == 1000 && ep1[0] == p1[0]);

                // Q8_0 KV + Q8_0 QSA indexer:
                // (a) with attn_rot enabled (Hadamard rotated Q8_0), supports_hybrid_state() fails closed; (b) with attn_rot disabled, full Q8_0 KV + Q8_0 indexer roundtrip + scale overflow preservation pass!
                if (!rs_replay) {
                    llama_memory_hybrid_idx mem_q8_rot(
                            *m, false,
                            GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, 128, 0, LLAMA_SWA_TYPE_NONE,
                            GGML_TYPE_F32, GGML_TYPE_F32, 2,
                            2, 0, false, false, true,
                            [&](int32_t il) { return !m->hparams.is_recr(il); },
                            [&](int32_t il) { return  m->hparams.is_recr(il); },
                            [&](int32_t il) { return !m->hparams.is_recr(il); });
                    GGML_ASSERT(!llama_memory_supports_hybrid_state(&mem_q8_rot));

                    m->attn_rot = false;
                    llama_memory_hybrid_idx mem_q8(
                            *m, false,
                            GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, 128, 0, LLAMA_SWA_TYPE_NONE,
                            GGML_TYPE_F32, GGML_TYPE_F32, 2,
                            2, 0, false, false, true,
                            [&](int32_t il) { return !m->hparams.is_recr(il); },
                            [&](int32_t il) { return  m->hparams.is_recr(il); },
                            [&](int32_t il) { return !m->hparams.is_recr(il); });
                    GGML_ASSERT(llama_memory_supports_hybrid_state(&mem_q8));
                    GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem_q8, 0, 0, n_tok, &st_a) == 0);
                    GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem_q8, 0, 0, n_tok, &st_out) == 0);
                    for (size_t i = 0; i < pooled3.size(); ++i) {
                        GGML_ASSERT(std::fabs(epooled3[i] - pooled3[i]) <= 0.1f);
                    }
                    for (size_t i = 0; i < ring3.size(); ++i) {
                        GGML_ASSERT(std::fabs(ering3[i] - ring3[i]) <= 0.1f);
                    }
                    // Q8_0 FP16 scale overflow in pooled_f32 must fail closed and preserve seq 0!
                    auto pooled_ovf = pooled3;
                    pooled_ovf[5] = 1e8f;
                    llama_idx_layer_view idx_ovf = { 3, 32, 4, n_pool, nullptr, ring3.data(), pooled_ovf.data() };
                    llama_hybrid_state_view st_ovf = { &kv_v, 1, recr_v, 3, &idx_ovf, 1, tok_hist.data(), n_tok };
                    GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem_q8, 0, 0, n_tok, &st_ovf) == -1);
                    GGML_ASSERT(mem_q8.seq_pos_max(0) == (llama_pos) (n_tok - 1));
                }
            }

            // 3b. Indexer kpool_row == 3 (glm5-next) must fail closed on supports_hybrid_state()
            {
                std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
                init_model(*m, 2);
                m->hparams.n_embd = 8;
                m->hparams.n_embd_head_k_full = 32;
                m->hparams.n_embd_head_v_full = 32;
                m->hparams.is_recr_impl[0] = 1;
                m->hparams.is_recr_impl[1] = 0;
                m->hparams.ssm_d_conv  = 4;
                m->hparams.ssm_d_state = 8;
                m->hparams.ssm_n_group = 2;
                m->hparams.ssm_dt_rank = 4;
                m->hparams.ssm_d_inner = 32;
                m->hparams.indexer_head_size = 32;
                m->hparams.indexer_kpool = 4;
                m->hparams.indexer_kpool_row = 3; // unsupported 3-slot key|gate|pooled
                llama_memory_hybrid_idx mem_k3(
                        *m, false,
                        GGML_TYPE_F32, GGML_TYPE_F32, false, 16, 0, LLAMA_SWA_TYPE_NONE,
                        GGML_TYPE_F32, GGML_TYPE_F32, 1,
                        1, 0, false, false, true,
                        [&](int32_t il) { return !m->hparams.is_recr(il); },
                        [&](int32_t il) { return  m->hparams.is_recr(il); },
                        [&](int32_t il) { return !m->hparams.is_recr(il); });
                GGML_ASSERT(llama_memory_has_idx_cache(&mem_k3));
                GGML_ASSERT(!llama_memory_supports_hybrid_state(&mem_k3));
                GGML_ASSERT(!llama_memory_supports_sparse_kv(&mem_k3));
            }

            // 4. Hybrid iSWA (llama_memory_hybrid_iswa): global-only + full base/SWA + recurrent
            {
                std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_NEMOTRON_H_MOE, llama_model_default_params()));
                init_model(*m, 3);
                // Layer 0: global attn, Layer 1: SWA attn, Layer 2: recurrent
                m->hparams.n_embd = 32;
                m->hparams.n_embd_head_k_full = 32;
                m->hparams.n_embd_head_v_full = 32;
                m->hparams.n_embd_head_k_swa  = 32;
                m->hparams.n_embd_head_v_swa  = 32;
                m->hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
                m->hparams.n_swa = 8;
                m->hparams.is_swa_impl.fill(0);
                m->hparams.is_swa_impl[1] = 1;
                m->hparams.is_recr_impl.fill(0);
                m->hparams.is_recr_impl[2] = 1;
                m->hparams.ssm_d_conv  = 4;
                m->hparams.ssm_d_inner = 16;
                m->hparams.ssm_d_state = 8;
                m->hparams.ssm_dt_rank = 4;
                m->hparams.ssm_n_group = 2;

                llama_memory_hybrid_iswa mem(
                        *m, false,
                        GGML_TYPE_F32, GGML_TYPE_F32, false, false, 16, 16,
                        GGML_TYPE_F32, GGML_TYPE_F32, 2,
                        2, 0, false, true);

                GGML_ASSERT(llama_memory_supports_sparse_kv(&mem));
                GGML_ASSERT(llama_memory_supports_hybrid_state(&mem));
                GGML_ASSERT(!llama_memory_has_idx_cache(&mem));
                {
                    ggml_type tk = GGML_TYPE_Q4_0, tv = GGML_TYPE_Q4_1;
                    bool vt = true;
                    GGML_ASSERT(llama_memory_get_kv_layer_types(&mem, 0, &tk, &tv, &vt));
                    GGML_ASSERT(tk == GGML_TYPE_F32 && tv == GGML_TYPE_F32 && vt == false);
                    tk = GGML_TYPE_Q4_0; tv = GGML_TYPE_Q4_1; vt = true;
                    GGML_ASSERT(llama_memory_get_kv_layer_types(&mem, 1, &tk, &tv, &vt));
                    GGML_ASSERT(tk == GGML_TYPE_F32 && tv == GGML_TYPE_F32 && vt == false);
                    GGML_ASSERT(!llama_memory_get_kv_layer_types(&mem, 2, &tk, &tv, &vt));
                    GGML_ASSERT(tk == GGML_TYPE_F32 && tv == GGML_TYPE_F32 && vt == false);
                }

                const uint32_t n_tok = 3;
                std::vector<float> k0(n_tok * 32, 1.25f), v0(n_tok * 32, -2.5f);
                std::vector<float> k1(n_tok * 32, 3.75f), v1(n_tok * 32, -4.25f);
                std::vector<float> r2(144, 0.5f), s2(128, -0.75f);
                llama_kv_layer_view kv_base_only[1] = { { 0, 1, 32, k0.data(), v0.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 } };
                llama_kv_layer_view kv_swa_only[1]  = { { 1, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 } };
                llama_kv_layer_view kv_both[2]      = {
                    { 0, 1, 32, k0.data(), v0.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                    { 1, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                };
                llama_recurrent_layer_view recr_v = { 2, 144, 128, 0, r2.data(), s2.data(), nullptr };

                // Global-only + recurrent succeeds; SWA stays empty
                llama_hybrid_state_view st_glob = { kv_base_only, 1, &recr_v, 1, nullptr, 0, nullptr, 0 };
                GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_glob) == 0);
                GGML_ASSERT(mem.get_mem_attn()->seq_pos_min(0) == 0 && mem.get_mem_attn()->seq_pos_max(0) == (llama_pos) (n_tok - 1));
                GGML_ASSERT(mem.seq_pos_min(0) == (llama_pos) (n_tok - 1) && mem.seq_pos_max(0) == (llama_pos) (n_tok - 1));
                GGML_ASSERT(mem.get_mem_attn()->get_swa()->seq_pos_max(0) == -1);

                // SWA-only fails closed and preserves seq 0!
                llama_hybrid_state_view st_swa = { kv_swa_only, 1, &recr_v, 1, nullptr, 0, nullptr, 0 };
                GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_swa) == -1);
                GGML_ASSERT(mem.seq_pos_max(0) == (llama_pos) (n_tok - 1));

                // Full base + SWA + recurrent roundtrips cleanly
                llama_hybrid_state_view st_full = { kv_both, 2, &recr_v, 1, nullptr, 0, nullptr, 0 };
                GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_full) == 0);
                GGML_ASSERT(mem.get_mem_attn()->get_swa()->seq_pos_max(0) == (llama_pos) (n_tok - 1));

                std::vector<float> ek0(n_tok * 32), ev0(n_tok * 32), ek1(n_tok * 32), ev1(n_tok * 32);
                std::vector<float> er2(144), es2(128);
                llama_kv_layer_mut_view kv_out[2] = {
                    { 0, 1, 32, ek0.data(), ev0.data() },
                    { 1, 1, 32, ek1.data(), ev1.data() },
                };
                llama_recurrent_layer_mut_view recr_out = { 2, 144, 128, 0, er2.data(), es2.data(), nullptr };
                llama_hybrid_state_mut_view st_out = { kv_out, 2, &recr_out, 1, nullptr, 0, nullptr, 0 };
                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &st_out) == 0);
                GGML_ASSERT(ek0[0] == 1.25f && ev0[0] == -2.5f && ek1[0] == 3.75f && ev1[0] == -4.25f);
                GGML_ASSERT(er2[0] == 0.5f && es2[0] == -0.75f);
            }

            // state_clear(seq_id) clears non-contiguous exclusive cells without disturbing shared cells
            {
                std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
                init_model(*m, 1);
                m->hparams.n_embd_head_k_full = 32;
                m->hparams.n_embd_head_v_full = 32;

                llama_kv_cache kv(*m, false, m->hparams, GGML_TYPE_F32, GGML_TYPE_F32,
                        false, false, true, 16, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
                std::vector<float> k0(4 * 32, 2.0f), v0(4 * 32, -3.0f);
                llama_kv_layer_view lv0 = { 0, 1, 32, k0.data(), v0.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                GGML_ASSERT(kv.seq_inject_sparse_kv(0, 0, 4, &lv0, 1) == 0);
                // share pos [1, 3) with seq 1 so seq 0 owns two non-contiguous exclusive runs (pos 0 and pos 3)
                kv.seq_cp(0, 1, 1, 3);
                kv.state_clear(0);
                GGML_ASSERT(kv.seq_pos_max(0) == -1);
                GGML_ASSERT(kv.seq_pos_min(1) == 1 && kv.seq_pos_max(1) == 2);

                std::vector<float> ek1(2 * 32, 0.0f), ev1(2 * 32, 0.0f);
                llama_kv_layer_mut_view out1 = { 0, 1, 32, ek1.data(), ev1.data() };
                GGML_ASSERT(kv.seq_extract_sparse_kv(1, 1, 2, &out1, 1) == 0);
                GGML_ASSERT(ek1[0] == 2.0f && ev1[0] == -3.0f && ek1[63] == 2.0f && ev1[63] == -3.0f);
            }

            // Direct native-type k_raw / v_raw staging & llama_memory_get_kv_layer_types tests
            {
                // 1. Null & non-owner query atomicity
                {
                    ggml_type tk = GGML_TYPE_Q4_0, tv = GGML_TYPE_Q4_1;
                    bool vt = true;
                    GGML_ASSERT(!llama_memory_get_kv_layer_types(nullptr, 0, &tk, &tv, &vt));
                    GGML_ASSERT(tk == GGML_TYPE_Q4_0 && tv == GGML_TYPE_Q4_1 && vt == true);

                    std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
                    init_model(*m, 3);
                    m->hparams.n_embd_head_k_full = 32;
                    m->hparams.n_embd_head_v_full = 32;
                    llama_kv_cache kv(*m, false, m->hparams, GGML_TYPE_F16, GGML_TYPE_BF16,
                            false, false, true, 16, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr,
                            [](uint32_t il) { return il == 2 ? 1 : -1; }, nullptr);
                    GGML_ASSERT(llama_memory_get_kv_layer_types(&kv, 1, &tk, &tv, &vt));
                    GGML_ASSERT(tk == GGML_TYPE_F16 && tv == GGML_TYPE_BF16 && vt == false);
                    // Alias layer 2 is not a canonical owner; outputs must stay untouched
                    GGML_ASSERT(!llama_memory_get_kv_layer_types(&kv, 2, &tk, &tv, &vt));
                    GGML_ASSERT(tk == GGML_TYPE_F16 && tv == GGML_TYPE_BF16 && vt == false);
                }

                // 2. Bit-exact parity between k_raw/v_raw and k_f32/v_f32 across F16, BF16, Q8_0, asymmetric F16/Q8_0, fragmented runs, and unaligned raw pointers
                struct type_pair { ggml_type tk; ggml_type tv; };
                const type_pair pairs[] = {
                    { GGML_TYPE_F16,  GGML_TYPE_F16  },
                    { GGML_TYPE_BF16, GGML_TYPE_BF16 },
                    { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 },
                    { GGML_TYPE_F16,  GGML_TYPE_Q8_0 },
                };
                for (const auto & tp : pairs) {
                    std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
                    init_model(*m, 1);
                    m->hparams.n_embd_head_k_full = 32;
                    m->hparams.n_embd_head_v_full = 32;

                    llama_kv_cache kv_ref(*m, false, m->hparams, tp.tk, tp.tv,
                            false, false, true, 16, 3, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
                    llama_kv_cache kv_raw(*m, false, m->hparams, tp.tk, tp.tv,
                            false, false, true, 16, 3, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

                    ggml_type qtk = GGML_TYPE_F32, qtv = GGML_TYPE_F32;
                    bool qvt = true;
                    GGML_ASSERT(llama_memory_get_kv_layer_types(&kv_raw, 0, &qtk, &qtv, &qvt));
                    GGML_ASSERT(qtk == tp.tk && qtv == tp.tv && qvt == false);

                    // Create identical fragmented layout [0..2) and [8..12) on both caches
                    std::vector<float> ka(4 * 32, 1.0f), va(4 * 32, 2.0f);
                    std::vector<float> kb(4 * 32, 3.0f), vb(4 * 32, 4.0f);
                    llama_kv_layer_view lva = { 0, 1, 32, ka.data(), va.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                    llama_kv_layer_view lvb = { 0, 1, 32, kb.data(), vb.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                    GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv_ref, 0, 0, 4, &lva, 1) == 0);
                    GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv_ref, 1, 0, 4, &lvb, 1) == 0);
                    GGML_ASSERT(kv_ref.seq_rm(0, 0, 2));
                    GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv_raw, 0, 0, 4, &lva, 1) == 0);
                    GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv_raw, 1, 0, 4, &lvb, 1) == 0);
                    GGML_ASSERT(kv_raw.seq_rm(0, 0, 2));

                    const uint32_t n_tok = 6;
                    std::vector<float> k_src(n_tok * 32), v_src(n_tok * 32);
                    for (size_t i = 0; i < k_src.size(); ++i) {
                        k_src[i] = std::sin((float) i * 0.19f) * 2.75f;
                        v_src[i] = std::cos((float) i * 0.23f) * 1.85f;
                    }

                    auto encode_native = [](ggml_type t, const std::vector<float> & src, uint32_t n_rows) {
                        const size_t row_b = ggml_row_size(t, 32);
                        // Shift by +1 byte to exercise unaligned-pointer safety under UBSan
                        std::vector<uint8_t> buf(1u + (size_t) n_rows * row_b, 0xA5u);
                        uint8_t * dst = buf.data() + 1u;
                        if (t == GGML_TYPE_F16) {
                            std::vector<ggml_fp16_t> tmp(src.size());
                            ggml_fp32_to_fp16_row(src.data(), tmp.data(), (int64_t) src.size());
                            std::memcpy(dst, tmp.data(), (size_t) n_rows * row_b);
                        } else if (t == GGML_TYPE_BF16) {
                            std::vector<ggml_bf16_t> tmp(src.size());
                            ggml_fp32_to_bf16_row(src.data(), tmp.data(), (int64_t) src.size());
                            std::memcpy(dst, tmp.data(), (size_t) n_rows * row_b);
                        } else {
                            const auto * tr = ggml_get_type_traits(t);
                            std::vector<uint8_t> aligned_row(row_b);
                            for (uint32_t r = 0; r < n_rows; ++r) {
                                tr->from_float_ref(src.data() + (size_t) r * 32u, aligned_row.data(), 32);
                                std::memcpy(dst + (size_t) r * row_b, aligned_row.data(), row_b);
                            }
                        }
                        return buf;
                    };

                    const auto k_raw_pad = encode_native(tp.tk, k_src, n_tok);
                    const auto v_raw_pad = encode_native(tp.tv, v_src, n_tok);

                    llama_kv_layer_view lv_ref = { 0, 1, 32, k_src.data(), v_src.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                    llama_kv_layer_view lv_raw = { 0, 1, 32, nullptr, nullptr, k_raw_pad.data() + 1u, v_raw_pad.data() + 1u, tp.tk, tp.tv };
                    GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv_ref, 2, 10, n_tok, &lv_ref, 1) == 0);
                    GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv_raw, 2, 10, n_tok, &lv_raw, 1) == 0);

                    std::vector<float> ek_ref(n_tok * 32), ev_ref(n_tok * 32);
                    std::vector<float> ek_raw(n_tok * 32), ev_raw(n_tok * 32);
                    llama_kv_layer_mut_view ex_ref = { 0, 1, 32, ek_ref.data(), ev_ref.data() };
                    llama_kv_layer_mut_view ex_raw = { 0, 1, 32, ek_raw.data(), ev_raw.data() };
                    GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv_ref, 2, 10, n_tok, &ex_ref, 1) == 0);
                    GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv_raw, 2, 10, n_tok, &ex_raw, 1) == 0);
                    GGML_ASSERT(ek_ref == ek_raw && ev_ref == ev_raw);

                    // Fail-closed pre-seq_rm preservation: NaN/Inf in raw buffer must return -1 and keep seq 2 intact!
                    auto bad_k = k_raw_pad;
                    if (tp.tk == GGML_TYPE_F16 || tp.tk == GGML_TYPE_Q8_0) {
                        const uint16_t inf_f16 = 0x7C00u;
                        std::memcpy(bad_k.data() + 1u, &inf_f16, 2u);
                    } else {
                        const uint16_t nan_bf16 = 0x7FC0u;
                        std::memcpy(bad_k.data() + 1u, &nan_bf16, 2u);
                    }
                    llama_kv_layer_view lv_bad = { 0, 1, 32, nullptr, nullptr, bad_k.data() + 1u, v_raw_pad.data() + 1u, tp.tk, tp.tv };
                    GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv_raw, 2, 10, n_tok, &lv_bad, 1) == -1);
                    GGML_ASSERT(kv_raw.seq_pos_min(2) == 10 && kv_raw.seq_pos_max(2) == 15);
                    std::fill(ek_raw.begin(), ek_raw.end(), 0.0f);
                    std::fill(ev_raw.begin(), ev_raw.end(), 0.0f);
                    GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv_raw, 2, 10, n_tok, &ex_raw, 1) == 0);
                    GGML_ASSERT(ek_ref == ek_raw && ev_ref == ev_raw);

                    // Mismatched raw type without f32 fallback must fail closed and preserve seq 2
                    const ggml_type wrong_t = (tp.tk == GGML_TYPE_F16) ? GGML_TYPE_BF16 : GGML_TYPE_F16;
                    llama_kv_layer_view lv_wrong_t = { 0, 1, 32, nullptr, nullptr, k_raw_pad.data() + 1u, v_raw_pad.data() + 1u, wrong_t, tp.tv };
                    GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv_raw, 2, 10, n_tok, &lv_wrong_t, 1) == -1);
                    GGML_ASSERT(kv_raw.seq_pos_max(2) == 15);

                    // Unsupported raw type (Q4_0) without f32 fallback must fail closed
                    llama_kv_layer_view lv_unsup = { 0, 1, 32, nullptr, nullptr, k_raw_pad.data() + 1u, v_raw_pad.data() + 1u, GGML_TYPE_Q4_0, tp.tv };
                    GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv_raw, 2, 10, n_tok, &lv_unsup, 1) == -1);
                }

                // 3. v_trans == true: v_raw without v_f32 fails closed; k_raw + v_f32 succeeds and matches f32 reference!
                {
                    std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
                    init_model(*m, 1);
                    m->hparams.n_embd_head_k_full = 32;
                    m->hparams.n_embd_head_v_full = 32;
                    llama_kv_cache kv(*m, false, m->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                            true /* v_trans */, false, true, 16, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

                    ggml_type tk = GGML_TYPE_F32, tv = GGML_TYPE_F32;
                    bool vt = false;
                    GGML_ASSERT(llama_memory_get_kv_layer_types(&kv, 0, &tk, &tv, &vt));
                    GGML_ASSERT(tk == GGML_TYPE_F16 && tv == GGML_TYPE_F16 && vt == true);

                    std::vector<float> k_f(3 * 32), v_f(3 * 32);
                    for (size_t i = 0; i < k_f.size(); ++i) {
                        k_f[i] = (float) i * 0.0625f;
                        v_f[i] = -(float) i * 0.03125f;
                    }
                    std::vector<ggml_fp16_t> k_h(k_f.size()), v_h(v_f.size());
                    ggml_fp32_to_fp16_row(k_f.data(), k_h.data(), (int64_t) k_f.size());
                    ggml_fp32_to_fp16_row(v_f.data(), v_h.data(), (int64_t) v_f.size());

                    // v_raw without v_f32 must fail closed when v_trans == true
                    llama_kv_layer_view lv_bad_vt = { 0, 1, 32, nullptr, nullptr, k_h.data(), v_h.data(), GGML_TYPE_F16, GGML_TYPE_F16 };
                    GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, 3, &lv_bad_vt, 1) == -1);

                    // k_raw + v_f32 (even with v_raw set) uses k_raw and falls back cleanly to v_f32
                    llama_kv_layer_view lv_mix = { 0, 1, 32, nullptr, v_f.data(), k_h.data(), v_h.data(), GGML_TYPE_F16, GGML_TYPE_F16 };
                    llama_kv_layer_view lv_ref = { 0, 1, 32, k_f.data(), v_f.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                    GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, 3, &lv_mix, 1) == 0);
                    GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 1, 0, 3, &lv_ref, 1) == 0);

                    std::vector<float> ek0(3 * 32), ev0(3 * 32), ek1(3 * 32), ev1(3 * 32);
                    llama_kv_layer_mut_view ex0 = { 0, 1, 32, ek0.data(), ev0.data() };
                    llama_kv_layer_mut_view ex1 = { 0, 1, 32, ek1.data(), ev1.data() };
                    GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv, 0, 0, 3, &ex0, 1) == 0);
                    GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv, 1, 0, 3, &ex1, 1) == 0);
                    GGML_ASSERT(ek0 == ek1 && ev0 == ev1);
                }

                // 4. Hybrid memory get_kv_layer_types + raw KV injection + rollback preservation
                {
                    std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_NEMOTRON_H_MOE, llama_model_default_params()));
                    init_model(*m, 2);
                    m->hparams.n_embd_head_k_full = 32;
                    m->hparams.n_embd_head_v_full = 32;
                    m->hparams.ssm_d_conv  = 4;
                    m->hparams.ssm_d_inner = 16;
                    m->hparams.ssm_d_state = 8;
                    m->hparams.ssm_dt_rank = 4;
                    m->hparams.ssm_n_group = 2;
                    m->hparams.n_head_arr.fill(0);
                    m->hparams.n_head_kv_arr.fill(0);
                    m->hparams.is_recr_impl.fill(0);
                    m->hparams.is_recr_impl[0]  = 1;
                    m->hparams.n_head_arr[1]    = 2;
                    m->hparams.n_head_kv_arr[1] = 1;

                    llama_memory_hybrid mem(
                            *m, false,
                            GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, 16, 0, LLAMA_SWA_TYPE_NONE,
                            GGML_TYPE_F32, GGML_TYPE_F32, 2,
                            2, 0, false, false, true,
                            [&](int32_t il) { return llama_model_has_kv_layer(m.get(), il); },
                            [&](int32_t il) { return llama_model_is_recurrent_layer(m.get(), il); });

                    ggml_type tk = GGML_TYPE_F32, tv = GGML_TYPE_F32;
                    bool vt = true;
                    GGML_ASSERT(!llama_memory_get_kv_layer_types(&mem, 0, &tk, &tv, &vt)); // recurrent layer 0
                    GGML_ASSERT(llama_memory_get_kv_layer_types(&mem, 1, &tk, &tv, &vt));  // attn layer 1
                    GGML_ASSERT(tk == GGML_TYPE_Q8_0 && tv == GGML_TYPE_Q8_0 && vt == false);

                    const uint32_t n_tok = 4;
                    std::vector<float> k1(n_tok * 32), v1(n_tok * 32);
                    for (size_t i = 0; i < k1.size(); ++i) {
                        k1[i] = std::sin((float) i * 0.11f) * 2.0f;
                        v1[i] = std::cos((float) i * 0.13f) * 1.5f;
                    }
                    const auto * tr = ggml_get_type_traits(GGML_TYPE_Q8_0);
                    const size_t row_b = ggml_row_size(GGML_TYPE_Q8_0, 32);
                    std::vector<uint8_t> k_q8(n_tok * row_b), v_q8(n_tok * row_b);
                    for (uint32_t r = 0; r < n_tok; ++r) {
                        tr->from_float_ref(k1.data() + (size_t) r * 32u, k_q8.data() + (size_t) r * row_b, 32);
                        tr->from_float_ref(v1.data() + (size_t) r * 32u, v_q8.data() + (size_t) r * row_b, 32);
                    }
                    std::vector<float> r0(m->hparams.n_embd_r(), 0.25f), s0(m->hparams.n_embd_s(), -0.5f);
                    llama_recurrent_layer_view rv = { 0, m->hparams.n_embd_r(), m->hparams.n_embd_s(), 0, r0.data(), s0.data(), nullptr };
                    llama_kv_layer_view kv_raw_v = { 1, 1, 32, nullptr, nullptr, k_q8.data(), v_q8.data(), GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 };
                    llama_kv_layer_view kv_f32_v = { 1, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                    llama_hybrid_state_view st_raw = { &kv_raw_v, 1, &rv, 1, nullptr, 0, nullptr, 0 };
                    llama_hybrid_state_view st_f32 = { &kv_f32_v, 1, &rv, 1, nullptr, 0, nullptr, 0 };
                    GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_raw) == 0);
                    GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 1, 0, n_tok, &st_f32) == 0);

                    std::vector<float> ek0(n_tok * 32), ev0(n_tok * 32), ek1(n_tok * 32), ev1(n_tok * 32);
                    llama_kv_layer_mut_view ex0 = { 1, 1, 32, ek0.data(), ev0.data() };
                    llama_kv_layer_mut_view ex1 = { 1, 1, 32, ek1.data(), ev1.data() };
                    GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&mem, 0, 0, n_tok, &ex0, 1) == 0);
                    GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&mem, 1, 0, n_tok, &ex1, 1) == 0);
                    GGML_ASSERT(ek0 == ek1 && ev0 == ev1);

                    // Corrupt Q8_0 block scale to NaN -> must reject and preserve seq 0!
                    auto bad_q8 = k_q8;
                    const uint16_t nan_f16 = 0x7E00u;
                    std::memcpy(bad_q8.data(), &nan_f16, 2u);
                    llama_kv_layer_view kv_bad = { 1, 1, 32, nullptr, nullptr, bad_q8.data(), v_q8.data(), GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 };
                    llama_hybrid_state_view st_bad = { &kv_bad, 1, &rv, 1, nullptr, 0, nullptr, 0 };
                    GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_bad) == -1);
                    GGML_ASSERT(mem.seq_pos_max(0) == (llama_pos) (n_tok - 1));
                }

                // 5. Contiguous v_trans packing parity (F32/F16/BF16, multi-layer, >32x32 tiles, fragmented runs) + CUDA async pinned ring stall elimination
                {
                    static_assert(noexcept(std::declval<llama_pinned_upload_ring &>().abort_and_sync()),
                            "llama_pinned_upload_ring::abort_and_sync must be noexcept");

                    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
                    const ggml_type v_types[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 };
                    const uint32_t n_layers_vt = 4;
                    const uint32_t n_kv_heads  = 2;
                    const uint32_t head_dim    = 64; // n_embd_v_gqa = 128 (> 32 tile height!)
                    const uint32_t n_tok_vt    = 45; // > 32 tile width with tail 13!

                    for (ggml_type vt_type : v_types) {
                        for (int use_gpu = 0; use_gpu <= (gpu_dev ? 1 : 0); ++use_gpu) {
                            const bool offload = (use_gpu == 1);
                            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
                            init_model(*m, n_layers_vt);
                            m->hparams.n_head_arr.fill(4);
                            m->hparams.n_head_kv_arr.fill(n_kv_heads);
                            m->hparams.n_embd_head_k_full = head_dim;
                            m->hparams.n_embd_head_v_full = head_dim;
                            if (offload) {
                                m->set_dev_layers_for_test(gpu_dev, n_layers_vt);
                            }

                            llama_kv_cache kv_ref(*m, false, m->hparams, vt_type, vt_type,
                                    false /* v_trans */, false /* offload */, true, 128, 4, 0,
                                    LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
                            llama_kv_cache kv_vt(*m, false, m->hparams, vt_type, vt_type,
                                    true  /* v_trans */, offload, true, 128, 4, 0,
                                    LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

                            const size_t elems = (size_t) n_tok_vt * n_kv_heads * head_dim;
                            std::vector<std::vector<float>> ks(n_layers_vt, std::vector<float>(elems));
                            std::vector<std::vector<float>> vs(n_layers_vt, std::vector<float>(elems));
                            std::vector<llama_kv_layer_view> lvs(n_layers_vt);
                            for (uint32_t il = 0; il < n_layers_vt; ++il) {
                                for (size_t i = 0; i < elems; ++i) {
                                    ks[il][i] = std::sin((float) (il * 1009u + i) * 0.017f) * 2.5f;
                                    vs[il][i] = std::cos((float) (il * 2027u + i) * 0.019f) * 1.75f;
                                }
                                lvs[il] = { il, n_kv_heads, head_dim, ks[il].data(), vs[il].data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                            }

                            // 5a. Contiguous run upload
                            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv_ref, 0, 12, n_tok_vt, lvs.data(), n_layers_vt) == 0);
                            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv_vt,  0, 12, n_tok_vt, lvs.data(), n_layers_vt) == 0);

                            if (offload) {
                                // Exactly ONE single backend synchronize at the end of Phase 2, and O(n_layers) async transfers (1 K + 1 V 2D slab per layer = 8, NOT 4 * 128 = 512 sync stalls!).
                                GGML_ASSERT(kv_vt.last_sparse_upload_sync_count() == 1u);
                                GGML_ASSERT(kv_vt.last_sparse_upload_sync_transfer_count() == 0u);
                                GGML_ASSERT(kv_vt.last_sparse_upload_async_transfer_count() == 2u * n_layers_vt);
                            }

                            std::vector<std::vector<float>> ek_ref(n_layers_vt, std::vector<float>(elems));
                            std::vector<std::vector<float>> ev_ref(n_layers_vt, std::vector<float>(elems));
                            std::vector<std::vector<float>> ek_vt(n_layers_vt, std::vector<float>(elems));
                            std::vector<std::vector<float>> ev_vt(n_layers_vt, std::vector<float>(elems));
                            std::vector<llama_kv_layer_mut_view> ex_ref(n_layers_vt), ex_vt(n_layers_vt);
                            for (uint32_t il = 0; il < n_layers_vt; ++il) {
                                ex_ref[il] = { il, n_kv_heads, head_dim, ek_ref[il].data(), ev_ref[il].data() };
                                ex_vt[il]  = { il, n_kv_heads, head_dim, ek_vt[il].data(),  ev_vt[il].data()  };
                            }
                            GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv_ref, 0, 12, n_tok_vt, ex_ref.data(), n_layers_vt) == 0);
                            GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv_vt,  0, 12, n_tok_vt, ex_vt.data(),  n_layers_vt) == 0);
                            for (uint32_t il = 0; il < n_layers_vt; ++il) {
                                GGML_ASSERT(ek_ref[il] == ek_vt[il]);
                                GGML_ASSERT(ev_ref[il] == ev_vt[il]);
                            }

                            // 5b. Fragmented multi-run destination layout: poke two holes in seq 0 and inject seq 1 across disjoint runs
                            std::vector<float> pad_k(10 * n_kv_heads * head_dim, 0.5f);
                            std::vector<float> pad_v(10 * n_kv_heads * head_dim, -0.5f);
                            std::vector<llama_kv_layer_view> lv_pad(n_layers_vt);
                            for (uint32_t il = 0; il < n_layers_vt; ++il) {
                                lv_pad[il] = { il, n_kv_heads, head_dim, pad_k.data(), pad_v.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                            }
                            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv_ref, 2, 0, 10, lv_pad.data(), n_layers_vt) == 0);
                            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv_vt,  2, 0, 10, lv_pad.data(), n_layers_vt) == 0);
                            GGML_ASSERT(kv_ref.seq_rm(0, 15, 25)); // hole 1 (10 cells)
                            GGML_ASSERT(kv_ref.seq_rm(0, 35, 50)); // hole 2 (15 cells)
                            GGML_ASSERT(kv_vt.seq_rm(0, 15, 25));
                            GGML_ASSERT(kv_vt.seq_rm(0, 35, 50));

                            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv_ref, 1, 7, n_tok_vt, lvs.data(), n_layers_vt) == 0);
                            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv_vt,  1, 7, n_tok_vt, lvs.data(), n_layers_vt) == 0);
                            if (offload) {
                                GGML_ASSERT(kv_vt.last_sparse_upload_sync_count() == 1u);
                                GGML_ASSERT(kv_vt.last_sparse_upload_sync_transfer_count() == 0u);
                                // Multiple disjoint runs still emit O(n_layers * n_runs) async transfers, never O(n_embd_v_gqa)
                                GGML_ASSERT(kv_vt.last_sparse_upload_async_transfer_count() <= 2u * n_layers_vt * 4u);
                            }

                            GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv_ref, 1, 7, n_tok_vt, ex_ref.data(), n_layers_vt) == 0);
                            GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv_vt,  1, 7, n_tok_vt, ex_vt.data(),  n_layers_vt) == 0);
                            for (uint32_t il = 0; il < n_layers_vt; ++il) {
                                GGML_ASSERT(ek_ref[il] == ek_vt[il]);
                                GGML_ASSERT(ev_ref[il] == ev_vt[il]);
                            }

                            // 5c. Hydrated snapshot capture & D2D restore on both contiguous and fragmented seq_ids (including GPU D2D!)
                            llama_memory_hydrated_snapshot * snap = llama_memory_seq_capture_hydrated_snapshot(&kv_vt, 1, 7, n_tok_vt);
                            GGML_ASSERT(snap != nullptr);
                            GGML_ASSERT(llama_memory_hydrated_snapshot_nbytes(snap) > 0u);

                            // Restore into fresh seq 3 (will land across fragmented cells!)
                            GGML_ASSERT(llama_memory_seq_restore_hydrated_snapshot(&kv_vt, 3, snap) == 0);
                            GGML_ASSERT(kv_vt.seq_pos_min(3) == 7 && kv_vt.seq_pos_max(3) == (llama_pos) (7 + n_tok_vt - 1));
                            for (uint32_t il = 0; il < n_layers_vt; ++il) {
                                std::fill(ek_vt[il].begin(), ek_vt[il].end(), 0.0f);
                                std::fill(ev_vt[il].begin(), ev_vt[il].end(), 0.0f);
                            }
                            GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv_vt, 3, 7, n_tok_vt, ex_vt.data(), n_layers_vt) == 0);
                            for (uint32_t il = 0; il < n_layers_vt; ++il) {
                                GGML_ASSERT(ek_ref[il] == ek_vt[il]);
                                GGML_ASSERT(ev_ref[il] == ev_vt[il]);
                            }

                            // Overwrite seq 3 when cache is full -> must fail cleanly without corrupting seq 1 or seq 2
                            // Fill remaining capacity via seq 0 first
                            GGML_ASSERT(kv_vt.seq_rm(0, -1, -1));
                            GGML_ASSERT(kv_vt.seq_rm(3, -1, -1));
                            // seq 1 holds 45 cells, seq 2 holds 10 cells (55 used / 128 total -> 73 free); restore seq 0 (45 cells -> 28 free); then restoring seq 3 (45 cells) must return -2 (KV full)!
                            GGML_ASSERT(llama_memory_seq_restore_hydrated_snapshot(&kv_vt, 0, snap) == 0);
                            GGML_ASSERT(llama_memory_seq_restore_hydrated_snapshot(&kv_vt, 3, snap) == -2);
                            GGML_ASSERT(kv_vt.seq_pos_max(3) == -1);
                            GGML_ASSERT(kv_vt.seq_pos_min(1) == 7 && kv_vt.seq_pos_max(1) == (llama_pos) (7 + n_tok_vt - 1));

                            llama_memory_hydrated_snapshot_free(snap);
                        }
                    }

                    // 5d. Direct CUDA llama_pinned_upload_ring double-buffer rotation & noexcept abort_and_sync test
                    if (gpu_dev) {
                        ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev);
                        ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead() * 4u, nullptr, true }));
                        ggml_tensor * t1d = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4096);
                        ggml_tensor * t2d = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, 64, 128);
                        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), gpu_buft));
                        GGML_ASSERT(buf != nullptr);

                        llama_pinned_upload_ring ring;
                        ring.reset_batch_stats();

                        std::vector<float> src1d(4096);
                        for (size_t i = 0; i < src1d.size(); ++i) {
                            src1d[i] = (float) i * 0.25f - 100.0f;
                        }
                        ring.upload_1d(t1d, src1d.data(), 0, src1d.size() * sizeof(float));

                        // 2D partial patch: width 30 F16 (60 B), stride 64 F16 (128 B), height 128 rows starting at col 10
                        const size_t w_bytes = 30u * sizeof(ggml_fp16_t);
                        const size_t h_rows  = 128u;
                        std::vector<uint8_t> slab2d(w_bytes * h_rows);
                        for (size_t r = 0; r < h_rows; ++r) {
                            for (size_t c = 0; c < 30u; ++c) {
                                const ggml_fp16_t hv = ggml_fp32_to_fp16((float) (r * 31u + c) * 0.0625f);
                                std::memcpy(slab2d.data() + r * w_bytes + c * 2u, &hv, 2u);
                            }
                        }
                        ggml_backend_t stage_be = nullptr;
                        void * stage_ptr = ring.try_begin_stage(t2d, slab2d.size(), stage_be);
                        GGML_ASSERT(stage_ptr != nullptr && stage_be != nullptr);
                        std::memcpy(stage_ptr, slab2d.data(), slab2d.size());
                        ring.commit_staged_2d(stage_be, t2d, stage_ptr, 10u * sizeof(ggml_fp16_t), w_bytes, h_rows, 64u * sizeof(ggml_fp16_t), w_bytes);

                        ring.finish();
                        GGML_ASSERT(ring.last_sync_count() == 1u);
                        GGML_ASSERT(ring.last_async_transfer_count() == 2u);
                        GGML_ASSERT(ring.last_sync_transfer_count() == 0u);

                        std::vector<float> got1d(4096, 0.0f);
                        ggml_backend_tensor_get(t1d, got1d.data(), 0, got1d.size() * sizeof(float));
                        GGML_ASSERT(got1d == src1d);

                        std::vector<uint8_t> got2d(w_bytes * h_rows, 0u);
                        ggml_backend_tensor_get_2d(t2d, got2d.data(), 10u * sizeof(ggml_fp16_t), w_bytes, h_rows, 64u * sizeof(ggml_fp16_t), w_bytes);
                        GGML_ASSERT(got2d == slab2d);

                        // Zeroing + abort_and_sync noexcept path
                        ring.reset_batch_stats();
                        ring.upload_zeros(t1d, 0, 1024u * sizeof(float));
                        ring.abort_and_sync();
                        ggml_backend_tensor_get(t1d, got1d.data(), 0, 1024u * sizeof(float));
                        for (size_t i = 0; i < 1024u; ++i) {
                            GGML_ASSERT(got1d[i] == 0.0f);
                        }
                    }
                }

                // 6. Hydrated snapshot parity across llama_kv_cache_iswa, llama_memory_hybrid (+ GPU), llama_memory_hybrid_iswa, and llama_memory_hybrid_idx (QSA + GDN + Indexer + PLE tok_hist)
                {
                    // 6a. llama_kv_cache_iswa (global-only + full)
                    {
                        std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
                        init_model(*m, 2);
                        m->hparams.n_embd_head_k_full = 32;
                        m->hparams.n_embd_head_v_full = 32;
                        m->hparams.n_embd_head_k_swa  = 32;
                        m->hparams.n_embd_head_v_swa  = 32;
                        m->hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
                        m->hparams.n_swa = 8;
                        m->hparams.is_swa_impl.fill(0);
                        m->hparams.is_swa_impl[1] = 1;

                        llama_kv_cache_iswa iswa(*m, false, m->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                                true /* v_trans */, false, false, true, 32, 3, 32, nullptr, nullptr, nullptr, nullptr);
                        const uint32_t n_tok = 5;
                        std::vector<float> k0(n_tok * 32), v0(n_tok * 32), k1(n_tok * 32), v1(n_tok * 32);
                        for (size_t i = 0; i < k0.size(); ++i) {
                            k0[i] = std::sin((float) i * 0.11f);
                            v0[i] = std::cos((float) i * 0.13f);
                            k1[i] = std::sin((float) i * 0.17f + 1.0f);
                            v1[i] = std::cos((float) i * 0.19f + 1.0f);
                        }

                        // Global-only snapshot
                        llama_kv_layer_view lv_glob = { 0, 1, 32, k0.data(), v0.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                        GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&iswa, 0, 4, n_tok, &lv_glob, 1) == 0);
                        auto * snap_glob = llama_memory_seq_capture_hydrated_snapshot(&iswa, 0, 4, n_tok);
                        GGML_ASSERT(snap_glob != nullptr && llama_memory_hydrated_snapshot_nbytes(snap_glob) > 0u);
                        GGML_ASSERT(llama_memory_seq_restore_hydrated_snapshot(&iswa, 1, snap_glob) == 0);
                        GGML_ASSERT(iswa.seq_pos_min(1) == 4 && iswa.seq_pos_max(1) == 8);
                        GGML_ASSERT(iswa.get_swa()->seq_pos_max(1) == -1);
                        std::vector<float> ek0_a(n_tok * 32), ev0_a(n_tok * 32), ek0_b(n_tok * 32), ev0_b(n_tok * 32);
                        llama_kv_layer_mut_view ex_a = { 0, 1, 32, ek0_a.data(), ev0_a.data() };
                        llama_kv_layer_mut_view ex_b = { 0, 1, 32, ek0_b.data(), ev0_b.data() };
                        GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&iswa, 0, 4, n_tok, &ex_a, 1) == 0);
                        GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&iswa, 1, 4, n_tok, &ex_b, 1) == 0);
                        GGML_ASSERT(ek0_a == ek0_b && ev0_a == ev0_b);
                        llama_memory_hydrated_snapshot_free(snap_glob);

                        // Full base + SWA snapshot
                        llama_kv_layer_view lv_both[2] = {
                            { 0, 1, 32, k0.data(), v0.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                            { 1, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                        };
                        GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&iswa, 0, 0, n_tok, lv_both, 2) == 0);
                        auto * snap_full = llama_memory_seq_capture_hydrated_snapshot(&iswa, 0, 0, n_tok);
                        GGML_ASSERT(snap_full != nullptr);
                        GGML_ASSERT(llama_memory_seq_restore_hydrated_snapshot(&iswa, 2, snap_full) == 0);
                        GGML_ASSERT(iswa.get_swa()->seq_pos_min(2) == 0 && iswa.get_swa()->seq_pos_max(2) == (llama_pos) (n_tok - 1));
                        std::vector<float> ek1_a(n_tok * 32), ev1_a(n_tok * 32), ek1_b(n_tok * 32), ev1_b(n_tok * 32);
                        llama_kv_layer_mut_view ex_full_a[2] = { { 0, 1, 32, ek0_a.data(), ev0_a.data() }, { 1, 1, 32, ek1_a.data(), ev1_a.data() } };
                        llama_kv_layer_mut_view ex_full_b[2] = { { 0, 1, 32, ek0_b.data(), ev0_b.data() }, { 1, 1, 32, ek1_b.data(), ev1_b.data() } };
                        GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&iswa, 0, 0, n_tok, ex_full_a, 2) == 0);
                        GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&iswa, 2, 0, n_tok, ex_full_b, 2) == 0);
                        GGML_ASSERT(ek0_a == ek0_b && ev0_a == ev0_b && ek1_a == ek1_b && ev1_a == ev1_b);
                        llama_memory_hydrated_snapshot_free(snap_full);
                    }

                    // 6b. llama_memory_hybrid (CPU + CUDA GPU when available)
                    {
                        ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
                        for (int use_gpu = 0; use_gpu <= (gpu_dev ? 1 : 0); ++use_gpu) {
                            const bool offload = (use_gpu == 1);
                            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_NEMOTRON_H_MOE, llama_model_default_params()));
                            init_model(*m, 2);
                            m->hparams.n_embd_head_k_full = 32;
                            m->hparams.n_embd_head_v_full = 32;
                            m->hparams.ssm_d_conv  = 4;
                            m->hparams.ssm_d_inner = 16;
                            m->hparams.ssm_d_state = 8;
                            m->hparams.ssm_dt_rank = 4;
                            m->hparams.ssm_n_group = 2;
                            m->hparams.n_head_arr.fill(0);
                            m->hparams.n_head_kv_arr.fill(0);
                            m->hparams.is_recr_impl.fill(0);
                            m->hparams.is_recr_impl[0]  = 1;
                            m->hparams.n_head_arr[1]    = 2;
                            m->hparams.n_head_kv_arr[1] = 1;
                            if (offload) {
                                m->set_dev_layers_for_test(gpu_dev, 2);
                            }

                            llama_memory_hybrid mem(
                                    *m, false,
                                    GGML_TYPE_F16, GGML_TYPE_F16, true /* v_trans */, 32, 0, LLAMA_SWA_TYPE_NONE,
                                    GGML_TYPE_F32, GGML_TYPE_F32, 3,
                                    3, 0, false, offload, true,
                                    [&](int32_t il) { return llama_model_has_kv_layer(m.get(), il); },
                                    [&](int32_t il) { return llama_model_is_recurrent_layer(m.get(), il); });

                            const uint32_t n_tok = 6;
                            std::vector<float> k1(n_tok * 32), v1(n_tok * 32);
                            for (size_t i = 0; i < k1.size(); ++i) {
                                k1[i] = std::sin((float) i * 0.09f) * 1.5f;
                                v1[i] = std::cos((float) i * 0.11f) * 2.0f;
                            }
                            std::vector<float> r0(m->hparams.n_embd_r()), s0(m->hparams.n_embd_s());
                            for (size_t i = 0; i < r0.size(); ++i) r0[i] = (float) i * 0.125f - 1.0f;
                            for (size_t i = 0; i < s0.size(); ++i) s0[i] = -(float) i * 0.0625f + 0.5f;

                            llama_kv_layer_view kv_v = { 1, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                            llama_recurrent_layer_view rv = { 0, m->hparams.n_embd_r(), m->hparams.n_embd_s(), 0, r0.data(), s0.data(), nullptr };
                            llama_hybrid_state_view st = { &kv_v, 1, &rv, 1, nullptr, 0, nullptr, 0 };
                            GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st) == 0);

                            auto * snap = llama_memory_seq_capture_hydrated_snapshot(&mem, 0, 0, n_tok);
                            GGML_ASSERT(snap != nullptr && llama_memory_hydrated_snapshot_nbytes(snap) > 0u);
                            GGML_ASSERT(llama_memory_seq_restore_hydrated_snapshot(&mem, 1, snap) == 0);

                            std::vector<float> ek0(n_tok * 32), ev0(n_tok * 32), er0(r0.size()), es0(s0.size());
                            std::vector<float> ek1(n_tok * 32), ev1(n_tok * 32), er1(r0.size()), es1(s0.size());
                            llama_kv_layer_mut_view kv_out0 = { 1, 1, 32, ek0.data(), ev0.data() };
                            llama_kv_layer_mut_view kv_out1 = { 1, 1, 32, ek1.data(), ev1.data() };
                            llama_recurrent_layer_mut_view rv_out0 = { 0, (uint32_t) r0.size(), (uint32_t) s0.size(), 0, er0.data(), es0.data(), nullptr };
                            llama_recurrent_layer_mut_view rv_out1 = { 0, (uint32_t) r0.size(), (uint32_t) s0.size(), 0, er1.data(), es1.data(), nullptr };
                            llama_hybrid_state_mut_view out0 = { &kv_out0, 1, &rv_out0, 1, nullptr, 0, nullptr, 0 };
                            llama_hybrid_state_mut_view out1 = { &kv_out1, 1, &rv_out1, 1, nullptr, 0, nullptr, 0 };
                            GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out0) == 0);
                            GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 1, 0, n_tok, &out1) == 0);
                            GGML_ASSERT(ek0 == ek1 && ev0 == ev1 && er0 == er1 && es0 == es1);
                            llama_memory_hydrated_snapshot_free(snap);
                        }
                    }

                    // 6c. llama_memory_hybrid_iswa hydrated snapshot parity
                    {
                        std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_NEMOTRON_H_MOE, llama_model_default_params()));
                        init_model(*m, 3);
                        m->hparams.n_embd = 32;
                        m->hparams.n_embd_head_k_full = 32;
                        m->hparams.n_embd_head_v_full = 32;
                        m->hparams.n_embd_head_k_swa  = 32;
                        m->hparams.n_embd_head_v_swa  = 32;
                        m->hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
                        m->hparams.n_swa = 8;
                        m->hparams.is_swa_impl.fill(0);
                        m->hparams.is_swa_impl[1] = 1;
                        m->hparams.is_recr_impl.fill(0);
                        m->hparams.is_recr_impl[2] = 1;
                        m->hparams.ssm_d_conv  = 4;
                        m->hparams.ssm_d_inner = 16;
                        m->hparams.ssm_d_state = 8;
                        m->hparams.ssm_dt_rank = 4;
                        m->hparams.ssm_n_group = 2;

                        llama_memory_hybrid_iswa mem(
                                *m, false,
                                GGML_TYPE_F16, GGML_TYPE_F16, false, false, 16, 16,
                                GGML_TYPE_F32, GGML_TYPE_F32, 2,
                                2, 0, false, true);

                        const uint32_t n_tok = 4;
                        std::vector<float> k0(n_tok * 32, 1.5f), v0(n_tok * 32, -2.25f);
                        std::vector<float> k1(n_tok * 32, 3.25f), v1(n_tok * 32, -4.5f);
                        std::vector<float> r2(144, 0.75f), s2(128, -1.25f);
                        llama_kv_layer_view kv_both[2] = {
                            { 0, 1, 32, k0.data(), v0.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                            { 1, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                        };
                        llama_recurrent_layer_view rv = { 2, 144, 128, 0, r2.data(), s2.data(), nullptr };
                        llama_hybrid_state_view st = { kv_both, 2, &rv, 1, nullptr, 0, nullptr, 0 };
                        GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st) == 0);

                        auto * snap = llama_memory_seq_capture_hydrated_snapshot(&mem, 0, 0, n_tok);
                        GGML_ASSERT(snap != nullptr);
                        GGML_ASSERT(llama_memory_seq_restore_hydrated_snapshot(&mem, 1, snap) == 0);

                        std::vector<float> ek0(n_tok * 32), ev0(n_tok * 32), ek1(n_tok * 32), ev1(n_tok * 32), er2(144), es2(128);
                        llama_kv_layer_mut_view kv_out[2] = { { 0, 1, 32, ek0.data(), ev0.data() }, { 1, 1, 32, ek1.data(), ev1.data() } };
                        llama_recurrent_layer_mut_view rv_out = { 2, 144, 128, 0, er2.data(), es2.data(), nullptr };
                        llama_hybrid_state_mut_view st_out = { kv_out, 2, &rv_out, 1, nullptr, 0, nullptr, 0 };
                        GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 1, 0, n_tok, &st_out) == 0);
                        GGML_ASSERT(ek0[0] == 1.5f && ev0[0] == -2.25f && ek1[0] == 3.25f && ev1[0] == -4.5f);
                        GGML_ASSERT(er2[0] == 0.75f && es2[0] == -1.25f);
                        llama_memory_hydrated_snapshot_free(snap);
                    }

                    // 6d. llama_memory_hybrid_idx (QSA + GDN + QSA Indexer + PLE tok_hist) hydrated snapshot parity + mismatch fail-closed
                    {
                        std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
                        init_model(*m, 2);
                        m->hparams.n_embd = 8;
                        m->hparams.n_embd_head_k_full = 32;
                        m->hparams.n_embd_head_v_full = 32;
                        m->hparams.is_recr_impl[0] = 1;
                        m->hparams.is_recr_impl[1] = 0;
                        m->hparams.ssm_d_conv  = 4;
                        m->hparams.ssm_d_state = 8;
                        m->hparams.ssm_n_group = 2;
                        m->hparams.ssm_dt_rank = 4;
                        m->hparams.ssm_d_inner = 32;
                        m->hparams.indexer_head_size = 16;
                        m->hparams.indexer_kpool = 2;
                        m->hparams.indexer_kpool_row = 2;
                        m->hparams.indexer_kpool_by_order = true;
                        m->hparams.dsv4_hc_mult = 2;
                        m->hparams.ple_ngram_size = 2;
                        m->hparams.ple_conv_kernel = 3;
                        m->hparams.ple_n_heads = 4;
                        m->hparams.is_ple_impl.reset();
                        m->hparams.is_ple_impl.set(0);

                        llama_memory_hybrid_idx mem(
                                *m, false,
                                GGML_TYPE_F16, GGML_TYPE_F16, false, 32, 0, LLAMA_SWA_TYPE_NONE,
                                GGML_TYPE_F32, GGML_TYPE_F32, 2,
                                2, 0, false, false, true,
                                [&](int32_t il) { return !m->hparams.is_recr(il); },
                                [&](int32_t il) { return  m->hparams.is_recr(il); },
                                [&](int32_t il) { return !m->hparams.is_recr(il); });

                        const uint32_t n_tok = 6;
                        const uint32_t n_pool = n_tok / 2;
                        std::vector<float> k1(n_tok * 32), v1(n_tok * 32);
                        for (size_t i = 0; i < k1.size(); ++i) {
                            k1[i] = std::sin((float) i * 0.05f);
                            v1[i] = std::cos((float) i * 0.07f);
                        }
                        std::vector<float> r0(m->hparams.n_embd_r(), 0.25f);
                        std::vector<float> s0(m->hparams.n_embd_s(), -0.5f);
                        std::vector<float> p0(llama_model_ple_conv_state_size(m.get()), 0.75f);
                        std::vector<float> ring_k(64 * 16, 0.0f);
                        for (size_t i = 0; i < n_tok * 16; ++i) ring_k[i] = (float) (i + 1) * 0.125f;
                        std::vector<float> pool_k(n_pool * 16, 0.0f);
                        for (size_t i = 0; i < pool_k.size(); ++i) pool_k[i] = -(float) (i + 1) * 0.25f;
                        std::vector<llama_token> toks = { 101, 202, 303, 404, 505, 606 };

                        llama_kv_layer_view kv_v = { 1, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                        llama_recurrent_layer_view rv = { 0, (uint32_t) r0.size(), (uint32_t) s0.size(), (uint32_t) p0.size(), r0.data(), s0.data(), p0.data() };
                        llama_idx_layer_view iv = { 1, 16, 2, n_pool, nullptr, ring_k.data(), pool_k.data() };
                        llama_hybrid_state_view st = { &kv_v, 1, &rv, 1, &iv, 1, toks.data(), n_tok };
                        GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st) == 0);

                        auto * snap = llama_memory_seq_capture_hydrated_snapshot(&mem, 0, 0, n_tok);
                        GGML_ASSERT(snap != nullptr && llama_memory_hydrated_snapshot_nbytes(snap) > 0u);
                        GGML_ASSERT(llama_memory_seq_restore_hydrated_snapshot(&mem, 1, snap) == 0);

                        std::vector<float> ek0(n_tok * 32), ev0(n_tok * 32), er0(r0.size()), es0(s0.size()), ep0(p0.size());
                        std::vector<float> ek1(n_tok * 32), ev1(n_tok * 32), er1(r0.size()), es1(s0.size()), ep1(p0.size());
                        std::vector<float> erng0(64 * 16), epl0(n_pool * 16), erng1(64 * 16), epl1(n_pool * 16);
                        std::vector<llama_token> etok0(n_tok, 0), etok1(n_tok, 0);

                        llama_kv_layer_mut_view kv_o0 = { 1, 1, 32, ek0.data(), ev0.data() };
                        llama_kv_layer_mut_view kv_o1 = { 1, 1, 32, ek1.data(), ev1.data() };
                        llama_recurrent_layer_mut_view rv_o0 = { 0, (uint32_t) r0.size(), (uint32_t) s0.size(), (uint32_t) p0.size(), er0.data(), es0.data(), ep0.data() };
                        llama_recurrent_layer_mut_view rv_o1 = { 0, (uint32_t) r0.size(), (uint32_t) s0.size(), (uint32_t) p0.size(), er1.data(), es1.data(), ep1.data() };
                        llama_idx_layer_mut_view iv_o0 = { 1, 16, 2, n_pool, nullptr, erng0.data(), epl0.data() };
                        llama_idx_layer_mut_view iv_o1 = { 1, 16, 2, n_pool, nullptr, erng1.data(), epl1.data() };
                        llama_hybrid_state_mut_view out0 = { &kv_o0, 1, &rv_o0, 1, &iv_o0, 1, etok0.data(), n_tok };
                        llama_hybrid_state_mut_view out1 = { &kv_o1, 1, &rv_o1, 1, &iv_o1, 1, etok1.data(), n_tok };

                        GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out0) == 0);
                        GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 1, 0, n_tok, &out1) == 0);
                        GGML_ASSERT(ek0 == ek1 && ev0 == ev1 && er0 == er1 && es0 == es1 && ep0 == ep1);
                        GGML_ASSERT(erng0 == erng1 && epl0 == epl1 && etok0 == toks && etok1 == toks);

                        // Fail-closed: restoring a hybrid_idx snapshot into a plain llama_kv_cache must fail cleanly!
                        std::unique_ptr<llama_model> m_plain(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
                        init_model(*m_plain, 2);
                        m_plain->hparams.n_embd_head_k_full = 32;
                        m_plain->hparams.n_embd_head_v_full = 32;
                        llama_kv_cache kv_plain(*m_plain, false, m_plain->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
                        GGML_ASSERT(llama_memory_seq_restore_hydrated_snapshot(&kv_plain, 0, snap) == -1);
                        GGML_ASSERT(kv_plain.seq_pos_max(0) == -1);

                        llama_memory_hydrated_snapshot_free(snap);
                    }
                }

                // 7. Rollback safety (F2): noexcept state_clear & mid-injection rollback scrubbing without disturbing sibling sequences
                {
                    std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
                    init_model(*m, 2);
                    m->hparams.n_embd_head_k_full = 32;
                    m->hparams.n_embd_head_v_full = 32;
                    llama_kv_cache kv(*m, false, m->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                            true /* v_trans */, false, true, 32, 3, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

                    const uint32_t n_tok = 4;
                    std::vector<float> k_ok(n_tok * 32, 1.25f), v_ok(n_tok * 32, -2.5f);
                    llama_kv_layer_view ok_layers[2] = {
                        { 0, 1, 32, k_ok.data(), v_ok.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                        { 1, 1, 32, k_ok.data(), v_ok.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                    };
                    GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, n_tok, ok_layers, 2) == 0);
                    GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 1, 0, n_tok, ok_layers, 2) == 0);

                    // Inject NaN on layer 1 into seq 0 -> must reject and keep seq 0 & seq 1 intact
                    std::vector<float> v_nan = v_ok;
                    v_nan[17] = std::numeric_limits<float>::quiet_NaN();
                    llama_kv_layer_view bad_layers[2] = {
                        { 0, 1, 32, k_ok.data(), v_ok.data(),  nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                        { 1, 1, 32, k_ok.data(), v_nan.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                    };
                    GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, n_tok, bad_layers, 2) == -1);
                    GGML_ASSERT(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == (llama_pos) (n_tok - 1));
                    GGML_ASSERT(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == (llama_pos) (n_tok - 1));

                    // state_clear on seq 0 scrubs seq 0 cleanly and preserves seq 1 bit-for-bit
                    kv.state_clear(0);
                    GGML_ASSERT(kv.seq_pos_max(0) == -1);
                    std::vector<float> ek0(n_tok * 32), ev0(n_tok * 32), ek1(n_tok * 32), ev1(n_tok * 32);
                    llama_kv_layer_mut_view ex1[2] = {
                        { 0, 1, 32, ek0.data(), ev0.data() },
                        { 1, 1, 32, ek1.data(), ev1.data() },
                    };
                    GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv, 1, 0, n_tok, ex1, 2) == 0);
                    GGML_ASSERT(ek0[0] == 1.25f && ev0[0] == -2.5f && ek1[0] == 1.25f && ev1[0] == -2.5f);
                }

                // 8. K-only MLA (DeepSeek-V2-Lite style) sparse KV inject/extract, pinned async upload ring, hydrated snapshot D2D parity, and fail-closed checks (CPU + CUDA GPU)
                {
                    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
                    const uint32_t n_layers_mla = 4;
                    const uint32_t n_kv_heads   = 1;
                    const uint32_t head_dim_k   = 576; // 512 c_KV + 64 k_pe
                    const uint32_t n_tok_mla    = 36;

                    std::vector<std::vector<float>> src_k(n_layers_mla, std::vector<float>(n_tok_mla * n_kv_heads * head_dim_k));
                    for (uint32_t il = 0; il < n_layers_mla; ++il) {
                        for (size_t i = 0; i < src_k[il].size(); ++i) {
                            src_k[il][i] = std::sin((float) (i + il * 29u) * 0.03125f) * 2.0f;
                        }
                    }

                    for (int use_gpu = 0; use_gpu <= (gpu_dev ? 1 : 0); ++use_gpu) {
                        const bool offload = (use_gpu == 1);
                        std::unique_ptr<llama_model> m_mla(llama_model_create(LLM_ARCH_DEEPSEEK2, llama_model_default_params()));
                        init_model(*m_mla, n_layers_mla);
                        m_mla->hparams.n_embd_head_k_full      = head_dim_k;
                        m_mla->hparams.n_embd_head_v_full      = 512; // distinct from k_full on MLA!
                        m_mla->hparams.n_embd_head_k_mla_impl  = head_dim_k;
                        m_mla->hparams.n_embd_head_v_mla_impl  = 512;
                        m_mla->hparams.n_head_arr.fill(16);
                        m_mla->hparams.n_head_kv_arr.fill(n_kv_heads);
                        if (offload) {
                            m_mla->set_dev_layers_for_test(gpu_dev, n_layers_mla);
                        }
                        GGML_ASSERT(m_mla->hparams.is_mla());
                        GGML_ASSERT(llama_model_is_mla(m_mla.get()));

                        llama_kv_cache kv_mla(*m_mla, false, m_mla->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                                true /* v_trans ignored for MLA */, offload, true, 128, 4, 0,
                                LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

                        GGML_ASSERT(kv_mla.supports_sparse_kv());
                        ggml_type tk = GGML_TYPE_F32, tv = GGML_TYPE_F32;
                        bool vt = true;
                        GGML_ASSERT(llama_memory_get_kv_layer_types(&kv_mla, 0, &tk, &tv, &vt));
                        GGML_ASSERT(tk == GGML_TYPE_F16 && tv == GGML_TYPE_COUNT && vt == false);

                        // Fail closed: passing non-null V buffer to MLA inject must be rejected
                        std::vector<float> dummy_v(n_tok_mla * n_kv_heads * head_dim_k, 1.0f);
                        std::vector<llama_kv_layer_view> bad_lvs(n_layers_mla);
                        std::vector<llama_kv_layer_view> ok_lvs(n_layers_mla);
                        for (uint32_t il = 0; il < n_layers_mla; ++il) {
                            ok_lvs[il]  = { il, n_kv_heads, head_dim_k, src_k[il].data(), nullptr, nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                            bad_lvs[il] = { il, n_kv_heads, head_dim_k, src_k[il].data(), dummy_v.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                        }
                        GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv_mla, 0, 0, n_tok_mla, bad_lvs.data(), n_layers_mla) == -1);
                        GGML_ASSERT(kv_mla.seq_pos_max(0) == -1);

                        // Inject K-only MLA sequence via async pinned upload ring
                        GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv_mla, 0, 0, n_tok_mla, ok_lvs.data(), n_layers_mla) == 0);
                        if (offload) {
                            GGML_ASSERT(kv_mla.last_sparse_upload_sync_count() == 1u);
                            GGML_ASSERT(kv_mla.last_sparse_upload_sync_transfer_count() == 0u);
                        }

                        // Fail closed: passing non-null V output to MLA extract must be rejected
                        std::vector<std::vector<float>> ext_k0(n_layers_mla, std::vector<float>(n_tok_mla * n_kv_heads * head_dim_k));
                        std::vector<llama_kv_layer_mut_view> ex_bad(n_layers_mla), ex_ok(n_layers_mla);
                        for (uint32_t il = 0; il < n_layers_mla; ++il) {
                            ex_ok[il]  = { il, n_kv_heads, head_dim_k, ext_k0[il].data(), nullptr };
                            ex_bad[il] = { il, n_kv_heads, head_dim_k, ext_k0[il].data(), dummy_v.data() };
                        }
                        GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv_mla, 0, 0, n_tok_mla, ex_bad.data(), n_layers_mla) == -1);
                        GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv_mla, 0, 0, n_tok_mla, ex_ok.data(),  n_layers_mla) == 0);
                        for (uint32_t il = 0; il < n_layers_mla; ++il) {
                            for (size_t i = 0; i < src_k[il].size(); ++i) {
                                GGML_ASSERT(std::fabs(ext_k0[il][i] - src_k[il][i]) < 5e-3f);
                            }
                        }

                        // Hydrated snapshot capture & D2D restore on K-only MLA (including fragmented seq 2!)
                        llama_memory_hydrated_snapshot * mla_snap = llama_memory_seq_capture_hydrated_snapshot(&kv_mla, 0, 0, n_tok_mla);
                        GGML_ASSERT(mla_snap != nullptr);
                        GGML_ASSERT(llama_memory_hydrated_snapshot_nbytes(mla_snap) > 0u);

                        // Poke a hole in seq 0 and place seq 1 to force fragmented allocation on seq 2
                        GGML_ASSERT(kv_mla.seq_rm(0, 8, 20));
                        GGML_ASSERT(llama_memory_seq_restore_hydrated_snapshot(&kv_mla, 2, mla_snap) == 0);
                        GGML_ASSERT(kv_mla.seq_pos_min(2) == 0 && kv_mla.seq_pos_max(2) == (llama_pos) (n_tok_mla - 1));

                        std::vector<std::vector<float>> ext_k2(n_layers_mla, std::vector<float>(n_tok_mla * n_kv_heads * head_dim_k));
                        std::vector<llama_kv_layer_mut_view> ex2(n_layers_mla);
                        for (uint32_t il = 0; il < n_layers_mla; ++il) {
                            ex2[il] = { il, n_kv_heads, head_dim_k, ext_k2[il].data(), nullptr };
                        }
                        GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv_mla, 2, 0, n_tok_mla, ex2.data(), n_layers_mla) == 0);
                        for (uint32_t il = 0; il < n_layers_mla; ++il) {
                            GGML_ASSERT(ext_k2[il] == ext_k0[il]);
                        }

                        // Fail-closed: MLA snapshot must NOT restore into non-MLA KV cache (and vice versa)
                        std::unique_ptr<llama_model> m_gqa(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
                        init_model(*m_gqa, n_layers_mla);
                        m_gqa->hparams.n_embd_head_k_full = head_dim_k;
                        m_gqa->hparams.n_embd_head_v_full = head_dim_k;
                        m_gqa->hparams.n_head_kv_arr.fill(n_kv_heads);
                        llama_kv_cache kv_gqa(*m_gqa, false, m_gqa->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                                false, false, true, 128, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
                        GGML_ASSERT(llama_memory_seq_restore_hydrated_snapshot(&kv_gqa, 0, mla_snap) == -1);
                        GGML_ASSERT(kv_gqa.seq_pos_max(0) == -1);

                        // Rollback/state_clear on MLA cache must leave sibling seq 2 intact
                        kv_mla.state_clear(0);
                        GGML_ASSERT(kv_mla.seq_pos_max(0) == -1);
                        std::vector<std::vector<float>> ext_k2_after(n_layers_mla, std::vector<float>(n_tok_mla * n_kv_heads * head_dim_k));
                        std::vector<llama_kv_layer_mut_view> ex2_after(n_layers_mla);
                        for (uint32_t il = 0; il < n_layers_mla; ++il) {
                            ex2_after[il] = { il, n_kv_heads, head_dim_k, ext_k2_after[il].data(), nullptr };
                        }
                        GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv_mla, 2, 0, n_tok_mla, ex2_after.data(), n_layers_mla) == 0);
                        for (uint32_t il = 0; il < n_layers_mla; ++il) {
                            GGML_ASSERT(ext_k2_after[il] == ext_k0[il]);
                        }

                        llama_memory_hydrated_snapshot_free(mla_snap);
                    }
                }

                // 9. seq_extract_sparse_idx coalesced 1D / selective strided 2D / async pinned D2H parity across contiguous and fragmented multi-run cells
                {
                    ggml_backend_dev_t gpu_dev_idx = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
                    for (int pass = 0; pass <= (gpu_dev_idx ? 1 : 0); ++pass) {
                        const bool offload = (pass == 1);
                        std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
                        init_model(*m, 3);
                        m->hparams.n_embd = 8;
                        m->hparams.n_embd_head_k_full = 32;
                        m->hparams.n_embd_head_v_full = 32;
                        m->hparams.is_recr_impl[0] = 1;
                        m->hparams.is_recr_impl[1] = 0;
                        m->hparams.is_recr_impl[2] = 0;
                        m->hparams.ssm_d_conv  = 4;
                        m->hparams.ssm_d_state = 8;
                        m->hparams.ssm_n_group = 2;
                        m->hparams.ssm_dt_rank = 4;
                        m->hparams.ssm_d_inner = 32;
                        m->hparams.indexer_head_size = 16;
                        m->hparams.indexer_kpool = 4;
                        m->hparams.indexer_kpool_row = 2;
                        m->hparams.indexer_kpool_by_order = true;
                        m->hparams.dsv4_hc_mult = 2;
                        m->hparams.ple_ngram_size = 2;
                        m->hparams.ple_conv_kernel = 3;
                        m->hparams.ple_n_heads = 4;
                        m->hparams.is_ple_impl.reset();
                        m->hparams.is_ple_impl.set(0);
                        if (offload) {
                            m->set_dev_layers_for_test(gpu_dev_idx, 3);
                        }

                        llama_memory_hybrid_idx mem(
                                *m, false,
                                GGML_TYPE_F16, GGML_TYPE_F16, false, 512, 0, LLAMA_SWA_TYPE_NONE,
                                GGML_TYPE_F32, GGML_TYPE_F32, 4,
                                4, 0, false, offload, true,
                                [&](int32_t il) { return !m->hparams.is_recr(il); },
                                [&](int32_t il) { return  m->hparams.is_recr(il); },
                                [&](int32_t il) { return !m->hparams.is_recr(il); });

                        const uint32_t n_tok  = 135;
                        const uint32_t kpool  = 4;
                        const uint32_t n_pool = n_tok / kpool;
                        const uint32_t idx_d  = 16;

                        std::vector<float> k1(n_tok * 32), v1(n_tok * 32), k2(n_tok * 32), v2(n_tok * 32);
                        for (size_t i = 0; i < k1.size(); ++i) {
                            k1[i] = std::sin((float) i * 0.03f);
                            v1[i] = std::cos((float) i * 0.05f);
                            k2[i] = std::sin((float) i * 0.07f + 0.5f);
                            v2[i] = std::cos((float) i * 0.09f - 0.5f);
                        }
                        std::vector<float> r0(m->hparams.n_embd_r(), 0.25f);
                        std::vector<float> s0(m->hparams.n_embd_s(), -0.5f);
                        std::vector<float> p0(llama_model_ple_conv_state_size(m.get()), 0.75f);

                        std::vector<float> raw1(n_tok * idx_d), raw2(n_tok * idx_d);
                        std::vector<float> pool1(n_pool * idx_d), pool2(n_pool * idx_d);
                        for (size_t i = 0; i < raw1.size(); ++i) {
                            raw1[i] = (float) ((int) (i % 97) - 48) * 0.125f;
                            raw2[i] = (float) ((int) ((i * 3) % 89) - 44) * 0.125f;
                        }
                        for (size_t i = 0; i < pool1.size(); ++i) {
                            pool1[i] = -(float) ((int) (i % 73) - 36) * 0.25f;
                            pool2[i] =  (float) ((int) ((i * 5) % 67) - 33) * 0.25f;
                        }
                        std::vector<llama_token> toks(n_tok);
                        for (uint32_t i = 0; i < n_tok; ++i) {
                            toks[i] = (llama_token) (1000 + i);
                        }

                        llama_kv_layer_view kv_v[2] = {
                            { 1, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                            { 2, 1, 32, k2.data(), v2.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                        };
                        llama_recurrent_layer_view rv = { 0, (uint32_t) r0.size(), (uint32_t) s0.size(), (uint32_t) p0.size(), r0.data(), s0.data(), p0.data() };
                        llama_idx_layer_view iv[2] = {
                            { 1, idx_d, kpool, n_pool, raw1.data(), nullptr, pool1.data() },
                            { 2, idx_d, kpool, n_pool, raw2.data(), nullptr, pool2.data() },
                        };
                        llama_hybrid_state_view st = { kv_v, 2, &rv, 1, iv, 2, toks.data(), n_tok };

                        // seq 0: contiguous single-run layout
                        GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st) == 0);

                        // Build a fragmented layout for seq 2 by filling seq 1 and punching non-aligned holes across both kpool=4 windows and the 64-token ring tail.
                        GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 1, 0, n_tok, &st) == 0);
                        GGML_ASSERT(mem.seq_rm(1, 5, 22));
                        GGML_ASSERT(mem.seq_rm(1, 47, 50));
                        GGML_ASSERT(mem.seq_rm(1, 70, 91));
                        GGML_ASSERT(mem.seq_rm(1, 102, 129));
                        GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 2, 0, n_tok, &st) == 0);

                        // Verify seq 2 actually spans multiple non-contiguous cell runs in mem_idx
                        std::vector<uint32_t> frag_cells;
                        mem.get_mem_idx()->get_cells_in_pos_range(2, 0, (llama_pos) n_tok, 512, frag_cells);
                        GGML_ASSERT(frag_cells.size() == n_tok);
                        uint32_t n_runs = 1;
                        for (uint32_t i = 1; i < n_tok; ++i) {
                            if (frag_cells[i] != frag_cells[i - 1] + 1) {
                                ++n_runs;
                            }
                        }
                        GGML_ASSERT(n_runs >= 4);

                        // Expected reference outputs (exact values since inputs are exact binary fractions representable in F16)
                        std::vector<float> ref_ring1(64 * idx_d, 0.0f), ref_ring2(64 * idx_d, 0.0f);
                        for (uint32_t tok_i = n_tok - 64; tok_i < n_tok; ++tok_i) {
                            const uint32_t slot = tok_i & 63u;
                            std::memcpy(ref_ring1.data() + (size_t) slot * idx_d, raw1.data() + (size_t) tok_i * idx_d, idx_d * sizeof(float));
                            std::memcpy(ref_ring2.data() + (size_t) slot * idx_d, raw2.data() + (size_t) tok_i * idx_d, idx_d * sizeof(float));
                        }

                        for (llama_seq_id sid : { (llama_seq_id) 0, (llama_seq_id) 2 }) {
                            // (a) k_raw == nullptr, ring + pooled (MHSP capture path)
                            {
                                std::vector<float> er1(64 * idx_d, -99.0f), er2(64 * idx_d, -99.0f);
                                std::vector<float> ep1(n_pool * idx_d, -99.0f), ep2(n_pool * idx_d, -99.0f);
                                llama_idx_layer_mut_view iv_o[2] = {
                                    { 1, idx_d, kpool, n_pool, nullptr, er1.data(), ep1.data() },
                                    { 2, idx_d, kpool, n_pool, nullptr, er2.data(), ep2.data() },
                                };
                                llama_hybrid_state_mut_view out = { nullptr, 0, nullptr, 0, iv_o, 2, nullptr, 0 };
                                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, sid, 0, n_tok, &out) == 0);
                                GGML_ASSERT(er1 == ref_ring1 && er2 == ref_ring2);
                                GGML_ASSERT(ep1 == pool1 && ep2 == pool2);
                            }
                            // (b) k_raw == nullptr, ring only
                            {
                                std::vector<float> er1(64 * idx_d, -99.0f), er2(64 * idx_d, -99.0f);
                                llama_idx_layer_mut_view iv_o[2] = {
                                    { 1, idx_d, kpool, 0, nullptr, er1.data(), nullptr },
                                    { 2, idx_d, kpool, 0, nullptr, er2.data(), nullptr },
                                };
                                llama_hybrid_state_mut_view out = { nullptr, 0, nullptr, 0, iv_o, 2, nullptr, 0 };
                                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, sid, 0, n_tok, &out) == 0);
                                GGML_ASSERT(er1 == ref_ring1 && er2 == ref_ring2);
                            }
                            // (c) k_raw == nullptr, pooled only
                            {
                                std::vector<float> ep1(n_pool * idx_d, -99.0f), ep2(n_pool * idx_d, -99.0f);
                                llama_idx_layer_mut_view iv_o[2] = {
                                    { 1, idx_d, kpool, n_pool, nullptr, nullptr, ep1.data() },
                                    { 2, idx_d, kpool, n_pool, nullptr, nullptr, ep2.data() },
                                };
                                llama_hybrid_state_mut_view out = { nullptr, 0, nullptr, 0, iv_o, 2, nullptr, 0 };
                                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, sid, 0, n_tok, &out) == 0);
                                GGML_ASSERT(ep1 == pool1 && ep2 == pool2);
                            }
                            // (d) k_raw != nullptr combined with ring + pooled (coalesced full-row path)
                            {
                                std::vector<float> ek1(n_tok * idx_d, -99.0f), ek2(n_tok * idx_d, -99.0f);
                                std::vector<float> er1(64 * idx_d, -99.0f), er2(64 * idx_d, -99.0f);
                                std::vector<float> ep1(n_pool * idx_d, -99.0f), ep2(n_pool * idx_d, -99.0f);
                                llama_idx_layer_mut_view iv_o[2] = {
                                    { 1, idx_d, kpool, n_pool, ek1.data(), er1.data(), ep1.data() },
                                    { 2, idx_d, kpool, n_pool, ek2.data(), er2.data(), ep2.data() },
                                };
                                llama_hybrid_state_mut_view out = { nullptr, 0, nullptr, 0, iv_o, 2, nullptr, 0 };
                                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, sid, 0, n_tok, &out) == 0);
                                GGML_ASSERT(ek1 == raw1 && ek2 == raw2);
                                GGML_ASSERT(er1 == ref_ring1 && er2 == ref_ring2);
                                GGML_ASSERT(ep1 == pool1 && ep2 == pool2);
                            }
                        }

                        // Short sequence (< 64 tokens): unused ring slots must remain zeroed
                        const uint32_t n_short = 19;
                        const uint32_t n_short_pool = n_short / kpool;
                        llama_kv_layer_view kv_s[2] = {
                            { 1, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                            { 2, 1, 32, k2.data(), v2.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                        };
                        llama_idx_layer_view iv_s[2] = {
                            { 1, idx_d, kpool, n_short_pool, raw1.data(), nullptr, pool1.data() },
                            { 2, idx_d, kpool, n_short_pool, raw2.data(), nullptr, pool2.data() },
                        };
                        llama_hybrid_state_view st_s = { kv_s, 2, &rv, 1, iv_s, 2, toks.data(), n_short };
                        GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 3, 0, n_short, &st_s) == 0);
                        std::vector<float> sr1(64 * idx_d, -7.0f), sr2(64 * idx_d, -7.0f);
                        std::vector<float> sp1(n_short_pool * idx_d, -7.0f), sp2(n_short_pool * idx_d, -7.0f);
                        llama_idx_layer_mut_view iv_so[2] = {
                            { 1, idx_d, kpool, n_short_pool, nullptr, sr1.data(), sp1.data() },
                            { 2, idx_d, kpool, n_short_pool, nullptr, sr2.data(), sp2.data() },
                        };
                        llama_hybrid_state_mut_view out_s = { nullptr, 0, nullptr, 0, iv_so, 2, nullptr, 0 };
                        GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 3, 0, n_short, &out_s) == 0);
                        for (uint32_t slot = 0; slot < 64; ++slot) {
                            for (uint32_t d = 0; d < idx_d; ++d) {
                                const float exp1 = slot < n_short ? raw1[(size_t) slot * idx_d + d] : 0.0f;
                                const float exp2 = slot < n_short ? raw2[(size_t) slot * idx_d + d] : 0.0f;
                                GGML_ASSERT(sr1[(size_t) slot * idx_d + d] == exp1);
                                GGML_ASSERT(sr2[(size_t) slot * idx_d + d] == exp2);
                            }
                        }
                        for (size_t i = 0; i < sp1.size(); ++i) {
                            GGML_ASSERT(sp1[i] == pool1[i] && sp2[i] == pool2[i]);
                        }
                    }
                }

                // 10. Single-pass hybrid validation (no duplicate recurrent/indexer scan) & parallel >= 4 MiB validation fail-closed parity
                {
                    // 10a. Verify llama_memory_hybrid validates attention and recurrent ONCE per hybrid injection
                    {
                        std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_NEMOTRON_H_MOE, llama_model_default_params()));
                        init_model(*m, 2);
                        m->hparams.n_embd_head_k_full = 32;
                        m->hparams.n_embd_head_v_full = 32;
                        m->hparams.ssm_d_conv  = 4;
                        m->hparams.ssm_d_inner = 16;
                        m->hparams.ssm_d_state = 8;
                        m->hparams.ssm_dt_rank = 4;
                        m->hparams.ssm_n_group = 2;
                        m->hparams.n_head_arr.fill(0);
                        m->hparams.n_head_kv_arr.fill(0);
                        m->hparams.is_recr_impl.fill(0);
                        m->hparams.is_recr_impl[0]  = 1;
                        m->hparams.n_head_arr[1]    = 2;
                        m->hparams.n_head_kv_arr[1] = 1;

                        llama_memory_hybrid mem(
                                *m, false,
                                GGML_TYPE_F16, GGML_TYPE_F16, false, 32, 0, LLAMA_SWA_TYPE_NONE,
                                GGML_TYPE_F32, GGML_TYPE_F32, 2,
                                2, 0, false, false, true,
                                [&](int32_t il) { return llama_model_has_kv_layer(m.get(), il); },
                                [&](int32_t il) { return llama_model_is_recurrent_layer(m.get(), il); });

                        const uint32_t n_tok = 4;
                        std::vector<float> k1(n_tok * 32, 1.25f), v1(n_tok * 32, -0.75f);
                        std::vector<float> r0(m->hparams.n_embd_r(), 0.5f), s0(m->hparams.n_embd_s(), -1.5f);
                        llama_kv_layer_view kv_v = { 1, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                        llama_recurrent_layer_view rv = { 0, (uint32_t) r0.size(), (uint32_t) s0.size(), 0, r0.data(), s0.data(), nullptr };
                        llama_hybrid_state_view st = { &kv_v, 1, &rv, 1, nullptr, 0, nullptr, 0 };

                        const uint64_t a0 = mem.get_mem_attn()->sparse_inject_validate_calls();
                        const uint64_t r_cnt0 = mem.get_mem_recr()->hybrid_inject_validate_calls();
                        GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st) == 0);
                        GGML_ASSERT(mem.get_mem_attn()->sparse_inject_validate_calls() - a0 == 1u);
                        GGML_ASSERT(mem.get_mem_recr()->hybrid_inject_validate_calls() - r_cnt0 == 1u);
                    }

                    // 10b. Verify llama_memory_hybrid_iswa validates base, SWA, and recurrent ONCE per hybrid injection
                    {
                        std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_NEMOTRON_H_MOE, llama_model_default_params()));
                        init_model(*m, 3);
                        m->hparams.n_embd = 32;
                        m->hparams.n_embd_head_k_full = 32;
                        m->hparams.n_embd_head_v_full = 32;
                        m->hparams.n_embd_head_k_swa  = 32;
                        m->hparams.n_embd_head_v_swa  = 32;
                        m->hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
                        m->hparams.n_swa = 8;
                        m->hparams.is_swa_impl.fill(0);
                        m->hparams.is_swa_impl[1] = 1;
                        m->hparams.is_recr_impl.fill(0);
                        m->hparams.is_recr_impl[2] = 1;
                        m->hparams.ssm_d_conv  = 4;
                        m->hparams.ssm_d_inner = 16;
                        m->hparams.ssm_d_state = 8;
                        m->hparams.ssm_dt_rank = 4;
                        m->hparams.ssm_n_group = 2;

                        llama_memory_hybrid_iswa mem(
                                *m, false,
                                GGML_TYPE_F16, GGML_TYPE_F16, false, false, 16, 16,
                                GGML_TYPE_F32, GGML_TYPE_F32, 2,
                                2, 0, false, true);

                        const uint32_t n_tok = 4;
                        std::vector<float> k0(n_tok * 32, 1.0f), v0(n_tok * 32, -1.0f);
                        std::vector<float> k1(n_tok * 32, 2.0f), v1(n_tok * 32, -2.0f);
                        std::vector<float> r2(144, 0.5f), s2(128, -0.5f);
                        llama_kv_layer_view kv_both[2] = {
                            { 0, 1, 32, k0.data(), v0.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                            { 1, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                        };
                        llama_recurrent_layer_view rv = { 2, 144, 128, 0, r2.data(), s2.data(), nullptr };
                        llama_hybrid_state_view st = { kv_both, 2, &rv, 1, nullptr, 0, nullptr, 0 };

                        const uint64_t b0 = mem.get_mem_attn()->get_base()->sparse_inject_validate_calls();
                        const uint64_t s0_cnt = mem.get_mem_attn()->get_swa()->sparse_inject_validate_calls();
                        const uint64_t r0_cnt = mem.get_mem_recr()->hybrid_inject_validate_calls();
                        GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st) == 0);
                        GGML_ASSERT(mem.get_mem_attn()->get_base()->sparse_inject_validate_calls() - b0 == 1u);
                        GGML_ASSERT(mem.get_mem_attn()->get_swa()->sparse_inject_validate_calls() - s0_cnt == 1u);
                        GGML_ASSERT(mem.get_mem_recr()->hybrid_inject_validate_calls() - r0_cnt == 1u);
                    }

                    // 10c. Verify llama_memory_hybrid_idx validates attention, indexer, and recurrent ONCE AND preserves prior state on bad inputs
                    {
                        std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
                        init_model(*m, 2);
                        m->hparams.n_embd = 8;
                        m->hparams.n_embd_head_k_full = 32;
                        m->hparams.n_embd_head_v_full = 32;
                        m->hparams.is_recr_impl[0] = 1;
                        m->hparams.is_recr_impl[1] = 0;
                        m->hparams.ssm_d_conv  = 4;
                        m->hparams.ssm_d_state = 8;
                        m->hparams.ssm_n_group = 2;
                        m->hparams.ssm_dt_rank = 4;
                        m->hparams.ssm_d_inner = 32;
                        m->hparams.indexer_head_size = 16;
                        m->hparams.indexer_kpool = 2;
                        m->hparams.indexer_kpool_row = 2;
                        m->hparams.indexer_kpool_by_order = true;
                        m->hparams.dsv4_hc_mult = 2;
                        m->hparams.ple_ngram_size = 2;
                        m->hparams.ple_conv_kernel = 3;
                        m->hparams.ple_n_heads = 4;
                        m->hparams.is_ple_impl.reset();
                        m->hparams.is_ple_impl.set(0);

                        llama_memory_hybrid_idx mem(
                                *m, false,
                                GGML_TYPE_F16, GGML_TYPE_F16, false, 32, 0, LLAMA_SWA_TYPE_NONE,
                                GGML_TYPE_F32, GGML_TYPE_F32, 2,
                                2, 0, false, false, true,
                                [&](int32_t il) { return !m->hparams.is_recr(il); },
                                [&](int32_t il) { return  m->hparams.is_recr(il); },
                                [&](int32_t il) { return !m->hparams.is_recr(il); });

                        const uint32_t n_tok = 6;
                        const uint32_t n_pool = n_tok / 2;
                        std::vector<float> k1(n_tok * 32, 1.5f), v1(n_tok * 32, -2.5f);
                        std::vector<float> r0(m->hparams.n_embd_r(), 0.25f);
                        std::vector<float> s0(m->hparams.n_embd_s(), -0.5f);
                        std::vector<float> p0(llama_model_ple_conv_state_size(m.get()), 0.75f);
                        std::vector<float> ring_k(64 * 16, 0.125f);
                        std::vector<float> pool_k(n_pool * 16, -0.25f);
                        std::vector<llama_token> toks = { 11, 22, 33, 44, 55, 66 };

                        llama_kv_layer_view kv_v = { 1, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                        llama_recurrent_layer_view rv = { 0, (uint32_t) r0.size(), (uint32_t) s0.size(), (uint32_t) p0.size(), r0.data(), s0.data(), p0.data() };
                        llama_idx_layer_view iv = { 1, 16, 2, n_pool, nullptr, ring_k.data(), pool_k.data() };
                        llama_hybrid_state_view st = { &kv_v, 1, &rv, 1, &iv, 1, toks.data(), n_tok };

                        const uint64_t a0 = mem.get_mem_attn()->sparse_inject_validate_calls();
                        const uint64_t i0 = mem.get_mem_idx()->sparse_idx_inject_validate_calls();
                        const uint64_t r0_cnt = mem.get_mem_recr()->hybrid_inject_validate_calls();
                        GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st) == 0);
                        GGML_ASSERT(mem.get_mem_attn()->sparse_inject_validate_calls() - a0 == 1u);
                        GGML_ASSERT(mem.get_mem_idx()->sparse_idx_inject_validate_calls() - i0 == 1u);
                        GGML_ASSERT(mem.get_mem_recr()->hybrid_inject_validate_calls() - r0_cnt == 1u);

                        // Injecting invalid values (with distinct replacement values in all other fields) must fail BEFORE mutating seq 0
                        std::vector<float> exp_ring(64 * 16, 0.0f);
                        for (uint32_t t = 0; t < n_tok; ++t) {
                            std::memcpy(exp_ring.data() + (size_t) (t & 63u) * 16u,
                                    ring_k.data() + (size_t) (t & 63u) * 16u, 16u * sizeof(float));
                        }
                        auto assert_seq0_intact = [&]() {
                            std::vector<float> ek(n_tok * 32), ev(n_tok * 32), er(r0.size()), es(s0.size()), ep(p0.size());
                            std::vector<float> erng(64 * 16, -9.0f), epl(n_pool * 16);
                            std::vector<llama_token> etok(n_tok, 0);
                            llama_kv_layer_mut_view ko = { 1, 1, 32, ek.data(), ev.data() };
                            llama_recurrent_layer_mut_view ro = { 0, (uint32_t) r0.size(), (uint32_t) s0.size(), (uint32_t) p0.size(), er.data(), es.data(), ep.data() };
                            llama_idx_layer_mut_view io = { 1, 16, 2, n_pool, nullptr, erng.data(), epl.data() };
                            llama_hybrid_state_mut_view out = { &ko, 1, &ro, 1, &io, 1, etok.data(), n_tok };
                            GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out) == 0);
                            GGML_ASSERT(ek == k1 && ev == v1 && er == r0 && es == s0 && ep == p0 && erng == exp_ring && epl == pool_k && etok == toks);
                        };

                        // Distinct valid replacement payloads paired with a single invalid field to catch any partial write
                        std::vector<float> alt_k(n_tok * 32, 9.0f), alt_v(n_tok * 32, -9.0f);
                        std::vector<float> alt_r(r0.size(), 3.25f), alt_s(s0.size(), -3.5f), alt_p(p0.size(), 3.75f);
                        std::vector<float> alt_ring(64 * 16, 2.25f), alt_pool(n_pool * 16, -2.5f);
                        std::vector<llama_token> alt_toks = { 71, 72, 73, 74, 75, 76 };
                        llama_kv_layer_view alt_kv = { 1, 1, 32, alt_k.data(), alt_v.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                        llama_recurrent_layer_view alt_rv = { 0, (uint32_t) alt_r.size(), (uint32_t) alt_s.size(), (uint32_t) alt_p.size(), alt_r.data(), alt_s.data(), alt_p.data() };
                        llama_idx_layer_view alt_iv = { 1, 16, 2, n_pool, nullptr, alt_ring.data(), alt_pool.data() };

                        {
                            std::vector<float> bad_r = alt_r;
                            bad_r.back() = std::numeric_limits<float>::quiet_NaN();
                            llama_recurrent_layer_view rv_bad = alt_rv;
                            rv_bad.r_f32 = bad_r.data();
                            llama_hybrid_state_view st_bad = { &alt_kv, 1, &rv_bad, 1, &alt_iv, 1, alt_toks.data(), n_tok };
                            GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_bad) == -1);
                            assert_seq0_intact();
                        }
                        {
                            std::vector<float> bad_s = alt_s;
                            bad_s.back() = std::numeric_limits<float>::infinity();
                            llama_recurrent_layer_view rv_bad = alt_rv;
                            rv_bad.s_f32 = bad_s.data();
                            llama_hybrid_state_view st_bad = { &alt_kv, 1, &rv_bad, 1, &alt_iv, 1, alt_toks.data(), n_tok };
                            GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_bad) == -1);
                            assert_seq0_intact();
                        }
                        {
                            std::vector<float> bad_p = alt_p;
                            bad_p.back() = -std::numeric_limits<float>::infinity();
                            llama_recurrent_layer_view rv_bad = alt_rv;
                            rv_bad.p_f32 = bad_p.data();
                            llama_hybrid_state_view st_bad = { &alt_kv, 1, &rv_bad, 1, &alt_iv, 1, alt_toks.data(), n_tok };
                            GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_bad) == -1);
                            assert_seq0_intact();
                        }
                        {
                            std::vector<float> bad_ring = alt_ring;
                            bad_ring.back() = 70000.0f; // F16 overflow!
                            llama_idx_layer_view iv_bad = alt_iv;
                            iv_bad.ring_f32 = bad_ring.data();
                            llama_hybrid_state_view st_bad = { &alt_kv, 1, &alt_rv, 1, &iv_bad, 1, alt_toks.data(), n_tok };
                            GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_bad) == -1);
                            assert_seq0_intact();
                        }
                        {
                            std::vector<float> bad_pool = alt_pool;
                            bad_pool.back() = std::numeric_limits<float>::quiet_NaN();
                            llama_idx_layer_view iv_bad = alt_iv;
                            iv_bad.pooled_f32 = bad_pool.data();
                            llama_hybrid_state_view st_bad = { &alt_kv, 1, &alt_rv, 1, &iv_bad, 1, alt_toks.data(), n_tok };
                            GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_bad) == -1);
                            assert_seq0_intact();
                        }
                    }

                    // 10d. Parallel >= 4 MiB native validation scans (raw F16, raw BF16, raw Q8_0, and F32->F16) with fail-closed boundary checks
                    {
                        const uint32_t n_tok      = 2048;
                        const uint32_t n_kv_heads = 8;
                        const uint32_t head_dim   = 128;
                        const uint32_t n_embd_gqa = n_kv_heads * head_dim; // 1024
                        const size_t   n_elems    = (size_t) n_tok * n_embd_gqa; // 2,097,152 -> 4 MiB in F16/BF16 per plane (8 MiB K+V)

                        // Raw F16 (8 MiB total across K+V) & F32->F16 (16 MiB FP32 total across K+V)
                        {
                            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
                            init_model(*m, 1);
                            m->hparams.n_head_arr.fill(n_kv_heads);
                            m->hparams.n_head_kv_arr.fill(n_kv_heads);
                            m->hparams.n_embd_head_k_full = head_dim;
                            m->hparams.n_embd_head_v_full = head_dim;

                            llama_kv_cache kv(*m, false, m->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                                    false, false, true, n_tok, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

                            const ggml_fp16_t ok_k_h = ggml_fp32_to_fp16(1.25f);
                            const ggml_fp16_t ok_v_h = ggml_fp32_to_fp16(-0.75f);
                            std::vector<ggml_fp16_t> k_raw(n_elems, ok_k_h);
                            std::vector<ggml_fp16_t> v_raw(n_elems, ok_v_h);
                            llama_kv_layer_view lv = { 0, n_kv_heads, head_dim, nullptr, nullptr, k_raw.data(), v_raw.data(), GGML_TYPE_F16, GGML_TYPE_F16 };
                            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, n_tok, &lv, 1) == 0);

                            // Corrupt distinct replacement raw F16 at first element, 1 MiB chunk boundary (524288), and exact last element
                            std::vector<ggml_fp16_t> k_bad(n_elems, ggml_fp32_to_fp16(5.0f));
                            std::vector<ggml_fp16_t> v_bad(n_elems, ggml_fp32_to_fp16(-5.0f));
                            llama_kv_layer_view lv_bad = { 0, n_kv_heads, head_dim, nullptr, nullptr, k_bad.data(), v_bad.data(), GGML_TYPE_F16, GGML_TYPE_F16 };
                            for (size_t bad_idx : { (size_t) 0u, (size_t) 524288u, n_elems - 1u }) {
                                k_bad[bad_idx] = 0x7C00u; // +Inf
                                GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, n_tok, &lv_bad, 1) == -1);
                                k_bad[bad_idx] = ggml_fp32_to_fp16(5.0f);
                            }
                            v_bad[n_elems - 1u] = 0x7E00u; // qNaN
                            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, n_tok, &lv_bad, 1) == -1);

                            // Verify FULL seq 0 buffers remained intact across all failed injections
                            std::vector<float> ek(n_elems), ev(n_elems);
                            llama_kv_layer_mut_view ex = { 0, n_kv_heads, head_dim, ek.data(), ev.data() };
                            GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv, 0, 0, n_tok, &ex, 1) == 0);
                            GGML_ASSERT(ek == std::vector<float>(n_elems, 1.25f) && ev == std::vector<float>(n_elems, -0.75f));

                            // Large FP32 -> F16 (16 MiB total)
                            std::vector<float> k_f32(n_elems, 2.5f), v_f32(n_elems, -3.5f);
                            llama_kv_layer_view lv_f32 = { 0, n_kv_heads, head_dim, k_f32.data(), v_f32.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, n_tok, &lv_f32, 1) == 0);

                            std::vector<float> k_f32_bad(n_elems, 6.0f), v_f32_bad(n_elems, -6.0f);
                            llama_kv_layer_view lv_f32_bad = { 0, n_kv_heads, head_dim, k_f32_bad.data(), v_f32_bad.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                            k_f32_bad.back() = 70000.0f; // F16 overflow at exact last element
                            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, n_tok, &lv_f32_bad, 1) == -1);
                            k_f32_bad.back() = 6.0f;

                            v_f32_bad[262144u] = std::numeric_limits<float>::quiet_NaN(); // exact 1 MiB chunk boundary
                            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, n_tok, &lv_f32_bad, 1) == -1);

                            GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv, 0, 0, n_tok, &ex, 1) == 0);
                            GGML_ASSERT(ek == k_f32 && ev == v_f32);
                        }

                        // Raw BF16 (8 MiB total across K+V)
                        {
                            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
                            init_model(*m, 1);
                            m->hparams.n_head_arr.fill(n_kv_heads);
                            m->hparams.n_head_kv_arr.fill(n_kv_heads);
                            m->hparams.n_embd_head_k_full = head_dim;
                            m->hparams.n_embd_head_v_full = head_dim;

                            llama_kv_cache kv(*m, false, m->hparams, GGML_TYPE_BF16, GGML_TYPE_BF16,
                                    false, false, true, n_tok, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

                            const ggml_bf16_t ok_k_b = ggml_fp32_to_bf16(0.5f);
                            const ggml_bf16_t ok_v_b = ggml_fp32_to_bf16(-1.5f);
                            std::vector<ggml_bf16_t> k_raw(n_elems, ok_k_b);
                            std::vector<ggml_bf16_t> v_raw(n_elems, ok_v_b);
                            llama_kv_layer_view lv = { 0, n_kv_heads, head_dim, nullptr, nullptr, k_raw.data(), v_raw.data(), GGML_TYPE_BF16, GGML_TYPE_BF16 };
                            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, n_tok, &lv, 1) == 0);

                            for (size_t bad_idx : { (size_t) 524288u, n_elems - 1u }) {
                                k_raw[bad_idx].bits = 0xFF80u; // -Inf BF16
                                GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, n_tok, &lv, 1) == -1);
                                k_raw[bad_idx] = ok_k_b;
                            }
                            v_raw[n_elems - 1u].bits = 0x7FC0u; // qNaN BF16
                            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, n_tok, &lv, 1) == -1);
                            v_raw[n_elems - 1u] = ok_v_b;

                            std::vector<float> ek(n_elems), ev(n_elems);
                            llama_kv_layer_mut_view ex = { 0, n_kv_heads, head_dim, ek.data(), ev.data() };
                            GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv, 0, 0, n_tok, &ex, 1) == 0);
                            GGML_ASSERT(ek == std::vector<float>(n_elems, 0.5f) && ev == std::vector<float>(n_elems, -1.5f));
                        }

                        // Raw Q8_0 (4.46 MiB total across K+V; 34-byte blocks do NOT divide 1 MiB evenly!)
                        {
                            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
                            init_model(*m, 1);
                            m->hparams.n_head_arr.fill(n_kv_heads);
                            m->hparams.n_head_kv_arr.fill(n_kv_heads);
                            m->hparams.n_embd_head_k_full = head_dim;
                            m->hparams.n_embd_head_v_full = head_dim;
                            m->attn_rot = false;

                            llama_kv_cache kv(*m, false, m->hparams, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
                                    false, false, true, n_tok, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

                            const size_t tsz = ggml_type_size(GGML_TYPE_Q8_0); // 34 bytes per 32 elements
                            const size_t n_blocks = n_elems / 32u;             // 65,536 blocks -> 2,228,224 bytes per plane
                            const size_t plane_bytes = n_blocks * tsz;
                            std::vector<uint8_t> k_raw(plane_bytes, 0u);
                            std::vector<uint8_t> v_raw(plane_bytes, 0u);
                            const ggml_fp16_t d_ok = ggml_fp32_to_fp16(0.25f);
                            for (size_t b = 0; b < n_blocks; ++b) {
                                std::memcpy(k_raw.data() + b * tsz, &d_ok, sizeof(d_ok));
                                std::memset(k_raw.data() + b * tsz + 2u, 4, 32u); // 0.25 * 4 = 1.0f
                                std::memcpy(v_raw.data() + b * tsz, &d_ok, sizeof(d_ok));
                                std::memset(v_raw.data() + b * tsz + 2u, (uint8_t) (int8_t) -8, 32u); // 0.25 * -8 = -2.0f
                            }
                            llama_kv_layer_view lv = { 0, n_kv_heads, head_dim, nullptr, nullptr, k_raw.data(), v_raw.data(), GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 };
                            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, n_tok, &lv, 1) == 0);

                            const size_t chunk_blk = (1024u * 1024u) / tsz; // 30,840 blocks
                            const ggml_fp16_t d_inf = 0x7C00u;
                            const ggml_fp16_t d_nan = 0x7E00u;
                            for (size_t bad_blk : { (size_t) 0u, chunk_blk - 1u, chunk_blk, n_blocks - 1u }) {
                                std::memcpy(k_raw.data() + bad_blk * tsz, &d_inf, sizeof(d_inf));
                                GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, n_tok, &lv, 1) == -1);
                                std::memcpy(k_raw.data() + bad_blk * tsz, &d_ok, sizeof(d_ok));
                            }
                            std::memcpy(v_raw.data() + (n_blocks - 1u) * tsz, &d_nan, sizeof(d_nan));
                            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, n_tok, &lv, 1) == -1);
                            std::memcpy(v_raw.data() + (n_blocks - 1u) * tsz, &d_ok, sizeof(d_ok));

                            std::vector<float> ek(n_elems), ev(n_elems);
                            llama_kv_layer_mut_view ex = { 0, n_kv_heads, head_dim, ek.data(), ev.data() };
                            GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv, 0, 0, n_tok, &ex, 1) == 0);
                            GGML_ASSERT(ek == std::vector<float>(n_elems, 1.0f) && ev == std::vector<float>(n_elems, -2.0f));
                        }
                    }

                    // 10e. Parallel >= 4 MiB recurrent validation scan across multiple recurrent layers (each layer < 4 MiB, total >= 6 MiB)
                    {
                        const uint32_t n_recr_layers = 6;
                        const uint32_t n_total_layers = n_recr_layers + 1;
                        std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_NEMOTRON_H_MOE, llama_model_default_params()));
                        init_model(*m, n_total_layers);
                        m->hparams.n_embd_head_k_full = 32;
                        m->hparams.n_embd_head_v_full = 32;
                        m->hparams.ssm_d_conv  = 4;
                        m->hparams.ssm_d_inner = 2048; // s_elems = 2048 * 128 = 262,144 floats = 1 MiB per layer -> 6 MiB total
                        m->hparams.ssm_d_state = 128;
                        m->hparams.ssm_dt_rank = 16;
                        m->hparams.ssm_n_group = 4;
                        m->hparams.n_head_arr.fill(0);
                        m->hparams.n_head_kv_arr.fill(0);
                        m->hparams.is_recr_impl.fill(0);
                        for (uint32_t il = 0; il < n_recr_layers; ++il) {
                            m->hparams.is_recr_impl[il] = 1;
                        }
                        m->hparams.n_head_arr[n_recr_layers]    = 2;
                        m->hparams.n_head_kv_arr[n_recr_layers] = 1;

                        llama_memory_hybrid mem(
                                *m, false,
                                GGML_TYPE_F16, GGML_TYPE_F16, false, 16, 0, LLAMA_SWA_TYPE_NONE,
                                GGML_TYPE_F32, GGML_TYPE_F32, 2,
                                2, 0, false, false, true,
                                [&](int32_t il) { return llama_model_has_kv_layer(m.get(), il); },
                                [&](int32_t il) { return llama_model_is_recurrent_layer(m.get(), il); });

                        const uint32_t n_tok = 4;
                        std::vector<float> k_att(n_tok * 32, 1.0f), v_att(n_tok * 32, -1.0f);
                        const uint32_t r_sz = m->hparams.n_embd_r();
                        const uint32_t s_sz = m->hparams.n_embd_s();
                        GGML_ASSERT((size_t) n_recr_layers * s_sz * sizeof(float) >= 6u * 1024u * 1024u);

                        std::vector<std::vector<float>> r_bufs(n_recr_layers, std::vector<float>(r_sz, 0.25f));
                        std::vector<std::vector<float>> s_bufs(n_recr_layers, std::vector<float>(s_sz, -0.5f));
                        std::vector<llama_recurrent_layer_view> rvs(n_recr_layers);
                        for (uint32_t il = 0; il < n_recr_layers; ++il) {
                            rvs[il] = { il, r_sz, s_sz, 0, r_bufs[il].data(), s_bufs[il].data(), nullptr };
                        }
                        llama_kv_layer_view kv_v = { n_recr_layers, 1, 32, k_att.data(), v_att.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                        llama_hybrid_state_view st = { &kv_v, 1, rvs.data(), n_recr_layers, nullptr, 0, nullptr, 0 };

                        const uint64_t rc_before = mem.get_mem_recr()->hybrid_inject_validate_calls();
                        GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st) == 0);
                        GGML_ASSERT(mem.get_mem_recr()->hybrid_inject_validate_calls() - rc_before == 1u);

                        // Corrupt distinct replacement last layer's exact last float -> parallel recurrent validator must fail closed and preserve ALL seq 0 layers!
                        std::vector<float> alt_k_att(n_tok * 32, 7.0f), alt_v_att(n_tok * 32, -7.0f);
                        std::vector<std::vector<float>> alt_r_bufs(n_recr_layers, std::vector<float>(r_sz, 3.25f));
                        std::vector<std::vector<float>> alt_s_bufs(n_recr_layers, std::vector<float>(s_sz, -3.5f));
                        std::vector<llama_recurrent_layer_view> alt_rvs(n_recr_layers);
                        for (uint32_t il = 0; il < n_recr_layers; ++il) {
                            alt_rvs[il] = { il, r_sz, s_sz, 0, alt_r_bufs[il].data(), alt_s_bufs[il].data(), nullptr };
                        }
                        llama_kv_layer_view alt_kv_v = { n_recr_layers, 1, 32, alt_k_att.data(), alt_v_att.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                        llama_hybrid_state_view alt_st = { &alt_kv_v, 1, alt_rvs.data(), n_recr_layers, nullptr, 0, nullptr, 0 };

                        alt_s_bufs.back().back() = std::numeric_limits<float>::quiet_NaN();
                        GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &alt_st) == -1);
                        alt_s_bufs.back().back() = -3.5f;

                        alt_r_bufs.back().back() = -std::numeric_limits<float>::infinity();
                        GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &alt_st) == -1);

                        // Confirm EVERY layer and EVERY element of seq 0 remained completely intact
                        std::vector<float> ek(n_tok * 32), ev(n_tok * 32);
                        std::vector<std::vector<float>> er(n_recr_layers, std::vector<float>(r_sz));
                        std::vector<std::vector<float>> es(n_recr_layers, std::vector<float>(s_sz));
                        std::vector<llama_recurrent_layer_mut_view> rv_out(n_recr_layers);
                        for (uint32_t il = 0; il < n_recr_layers; ++il) {
                            rv_out[il] = { il, r_sz, s_sz, 0, er[il].data(), es[il].data(), nullptr };
                        }
                        llama_kv_layer_mut_view kv_out = { n_recr_layers, 1, 32, ek.data(), ev.data() };
                        llama_hybrid_state_mut_view st_out = { &kv_out, 1, rv_out.data(), n_recr_layers, nullptr, 0, nullptr, 0 };
                        GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &st_out) == 0);
                        GGML_ASSERT(ek == k_att && ev == v_att);
                        for (uint32_t il = 0; il < n_recr_layers; ++il) {
                            GGML_ASSERT(er[il] == r_bufs[il] && es[il] == s_bufs[il]);
                        }
                    }

                    // 10f. Parallel >= 4 MiB indexer k_raw_f32 validation scan with fail-closed boundary check
                    {
                        std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
                        init_model(*m, 2);
                        m->hparams.n_embd = 8;
                        m->hparams.n_embd_head_k_full = 32;
                        m->hparams.n_embd_head_v_full = 32;
                        m->hparams.is_recr_impl[0] = 1;
                        m->hparams.is_recr_impl[1] = 0;
                        m->hparams.ssm_d_conv  = 4;
                        m->hparams.ssm_d_state = 8;
                        m->hparams.ssm_n_group = 2;
                        m->hparams.ssm_dt_rank = 4;
                        m->hparams.ssm_d_inner = 32;
                        m->hparams.indexer_head_size = 128;
                        m->hparams.indexer_kpool = 4;
                        m->hparams.indexer_kpool_row = 2;
                        m->hparams.indexer_kpool_by_order = true;
                        m->hparams.dsv4_hc_mult = 2;
                        m->hparams.ple_ngram_size = 2;
                        m->hparams.ple_conv_kernel = 3;
                        m->hparams.ple_n_heads = 4;
                        m->hparams.is_ple_impl.reset();
                        m->hparams.is_ple_impl.set(0);

                        const uint32_t n_tok  = 8192; // 8192 * 128 * 4 B = 4 MiB exact in k_raw_f32!
                        const uint32_t idx_d  = 128;
                        const uint32_t kpool  = 4;
                        const uint32_t n_pool = n_tok / kpool;

                        llama_memory_hybrid_idx mem(
                                *m, false,
                                GGML_TYPE_F16, GGML_TYPE_F16, false, n_tok, 0, LLAMA_SWA_TYPE_NONE,
                                GGML_TYPE_F32, GGML_TYPE_F32, 2,
                                2, 0, false, false, true,
                                [&](int32_t il) { return !m->hparams.is_recr(il); },
                                [&](int32_t il) { return  m->hparams.is_recr(il); },
                                [&](int32_t il) { return !m->hparams.is_recr(il); });

                        std::vector<float> k1(n_tok * 32, 0.5f), v1(n_tok * 32, -0.5f);
                        std::vector<float> r0(m->hparams.n_embd_r(), 0.25f);
                        std::vector<float> s0(m->hparams.n_embd_s(), -0.25f);
                        std::vector<float> p0(llama_model_ple_conv_state_size(m.get()), 0.5f);
                        std::vector<float> k_raw_idx((size_t) n_tok * idx_d, 0.75f);
                        std::vector<float> pool_idx((size_t) n_pool * idx_d, -0.75f);
                        std::vector<llama_token> toks(n_tok, 42);

                        llama_kv_layer_view kv_v = { 1, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                        llama_recurrent_layer_view rv = { 0, (uint32_t) r0.size(), (uint32_t) s0.size(), (uint32_t) p0.size(), r0.data(), s0.data(), p0.data() };
                        llama_idx_layer_view iv = { 1, idx_d, kpool, n_pool, k_raw_idx.data(), nullptr, pool_idx.data() };
                        llama_hybrid_state_view st = { &kv_v, 1, &rv, 1, &iv, 1, toks.data(), n_tok };

                        const uint64_t ic0 = mem.get_mem_idx()->sparse_idx_inject_validate_calls();
                        GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st) == 0);
                        GGML_ASSERT(mem.get_mem_idx()->sparse_idx_inject_validate_calls() - ic0 == 1u);

                        std::vector<float> alt_k_raw_idx((size_t) n_tok * idx_d, 4.25f);
                        alt_k_raw_idx.back() = 70000.0f; // F16 overflow at exact last float of >= 4 MiB indexer buffer!
                        llama_idx_layer_view iv_bad = { 1, idx_d, kpool, n_pool, alt_k_raw_idx.data(), nullptr, pool_idx.data() };
                        llama_hybrid_state_view st_bad = { &kv_v, 1, &rv, 1, &iv_bad, 1, toks.data(), n_tok };
                        GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_bad) == -1);

                        std::vector<float> ek_idx((size_t) n_tok * idx_d, 0.0f);
                        llama_idx_layer_mut_view iv_out = { 1, idx_d, kpool, 0, ek_idx.data(), nullptr, nullptr };
                        llama_hybrid_state_mut_view out = { nullptr, 0, nullptr, 0, &iv_out, 1, nullptr, 0 };
                        GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out) == 0);
                        GGML_ASSERT(ek_idx == k_raw_idx);
                    }

                    // 10g. Direct unit tests for llama_memory_parallel_for (threshold, byte-per-worker cap, real parallelism, lowest-index multi-failure, exception safety)
                    {
                        // Below threshold -> strictly 1 thread
                        {
                            size_t used = 99u;
                            std::atomic<size_t> ran{0u};
                            GGML_ASSERT(llama_memory_parallel_for(
                                    16u, 2u * 1024u * 1024u, 4u * 1024u * 1024u,
                                    [&](size_t) { ran.fetch_add(1u, std::memory_order_relaxed); return true; },
                                    nullptr, 1u * 1024u * 1024u, &used));
                            GGML_ASSERT(used == 1u && ran.load() == 16u);
                        }

                        // Byte-per-worker cap: 64 tasks totaling 4 MiB with 1 MiB/worker -> at most 4 threads (never 16!)
                        {
                            size_t used = 99u;
                            std::atomic<size_t> ran{0u};
                            GGML_ASSERT(llama_memory_parallel_for(
                                    64u, 4u * 1024u * 1024u, 4u * 1024u * 1024u,
                                    [&](size_t) { ran.fetch_add(1u, std::memory_order_relaxed); return true; },
                                    nullptr, 1u * 1024u * 1024u, &used));
                            GGML_ASSERT(used >= 1u && used <= 4u && ran.load() == 64u);
                        }

                        // Actual multi-thread execution via deterministic 2-thread rendezvous when >= 2 CPUs are available
                        {
                            size_t probe_threads = 0u;
                            GGML_ASSERT(llama_memory_parallel_for(
                                    2u, 8u * 1024u * 1024u, 4u * 1024u * 1024u,
                                    [](size_t) { return true; },
                                    nullptr, 4u * 1024u * 1024u, &probe_threads));
                            GGML_ASSERT(probe_threads >= 1u && probe_threads <= 2u);

                            size_t used = 0u;
                            std::mutex mu;
                            std::set<std::thread::id> tids;
                            std::atomic<size_t> arrived{0u};
                            GGML_ASSERT(llama_memory_parallel_for(
                                    2u, 8u * 1024u * 1024u, 4u * 1024u * 1024u,
                                    [&](size_t) {
                                        arrived.fetch_add(1u, std::memory_order_acq_rel);
                                        if (probe_threads >= 2u) {
                                            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                                            while (arrived.load(std::memory_order_acquire) < 2u &&
                                                   std::chrono::steady_clock::now() < deadline) {
                                                std::this_thread::yield();
                                            }
                                        }
                                        std::lock_guard<std::mutex> lk(mu);
                                        tids.insert(std::this_thread::get_id());
                                        return true;
                                    },
                                    nullptr, 4u * 1024u * 1024u, &used));
                            GGML_ASSERT(used == probe_threads);
                            if (used >= 2u) {
                                GGML_ASSERT(tids.size() == 2u);
                            } else {
                                GGML_ASSERT(tids.size() == 1u);
                            }

                            // Deterministic lowest-index multi-failure: task 1 fails BEFORE task 0 returns false; first_fail MUST be 0!
                            size_t first_fail = 999u;
                            std::atomic<size_t> fail_arrived{0u};
                            std::atomic<bool>   high_failed{false};
                            size_t fail_used = 0u;
                            const bool ok = llama_memory_parallel_for(
                                    8u, 16u * 1024u * 1024u, 4u * 1024u * 1024u,
                                    [&](size_t idx) {
                                        if (idx == 0u || idx == 1u) {
                                            // Both task 0 and task 1 enter concurrently; task 1 fails first while task 0 waits briefly then fails too
                                            fail_arrived.fetch_add(1u, std::memory_order_acq_rel);
                                            if (probe_threads >= 2u) {
                                                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                                                while (fail_arrived.load(std::memory_order_acquire) < 2u &&
                                                       std::chrono::steady_clock::now() < deadline) {
                                                    std::this_thread::yield();
                                                }
                                                if (idx == 0u) {
                                                    while (!high_failed.load(std::memory_order_acquire) &&
                                                           std::chrono::steady_clock::now() < deadline) {
                                                        std::this_thread::yield();
                                                    }
                                                } else {
                                                    high_failed.store(true, std::memory_order_release);
                                                }
                                            }
                                            return false;
                                        }
                                        return true;
                                    },
                                    &first_fail, 4u * 1024u * 1024u, &fail_used);
                            GGML_ASSERT(!ok && first_fail == 0u);
                        }

                        // Exception handling inside worker task: caught cleanly, no std::terminate
                        {
                            size_t first_fail = 999u;
                            const bool ok = llama_memory_parallel_for(
                                    8u, 8u * 1024u * 1024u, 4u * 1024u * 1024u,
                                    [&](size_t idx) -> bool {
                                        if (idx == 4u) {
                                            throw std::runtime_error("simulated worker exception");
                                        }
                                        return true;
                                    },
                                    &first_fail, 1u * 1024u * 1024u, nullptr);
                            GGML_ASSERT(!ok && first_fail == 4u);
                        }
                    }

                    // 10h. Quantized recurrent conv-state transposed/padded preflight (Q4_1 FP16-min overflow after transpose) & prevalidated Q8_0 F32 KV roundtrip
                    {
                        for (bool replay : { false, true }) {
                            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_NEMOTRON_H_MOE, llama_model_default_params()));
                            init_model(*m, 2);
                            m->hparams.n_embd_head_k_full = 32;
                            m->hparams.n_embd_head_v_full = 32;
                            m->hparams.ssm_d_conv  = 3;  // n_taps = 2
                            m->hparams.ssm_d_inner = 32; // r_elems = 2 * 32 = 64 (2 Q4_1 blocks of 32)
                            m->hparams.ssm_d_state = 8;
                            m->hparams.ssm_dt_rank = 4;
                            m->hparams.ssm_n_group = 0;  // conv_dim = ssm_d_inner + 2*ssm_n_group*ssm_d_state = 32
                            m->hparams.n_head_arr.fill(0);
                            m->hparams.n_head_kv_arr.fill(0);
                            m->hparams.is_recr_impl.fill(0);
                            m->hparams.is_recr_impl[0]  = 1;
                            m->hparams.n_head_arr[1]    = 2;
                            m->hparams.n_head_kv_arr[1] = 1;
                            m->attn_rot = false;

                            llama_memory_hybrid mem(
                                    *m, false,
                                    GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, 32, 0, LLAMA_SWA_TYPE_NONE,
                                    GGML_TYPE_Q4_1, GGML_TYPE_Q8_0, 2,
                                    2, replay ? 1 : 0, replay, false, true,
                                    [&](int32_t il) { return llama_model_has_kv_layer(m.get(), il); },
                                    [&](int32_t il) { return llama_model_is_recurrent_layer(m.get(), il); });

                            const uint32_t n_tok = 4;
                            const uint32_t r_sz  = m->hparams.n_embd_r();
                            const uint32_t s_sz  = m->hparams.n_embd_s();
                            GGML_ASSERT(r_sz == 64u);

                            // Inject valid seq 0 (exercises prevalidated quantized Q8_0 KV & Q4_1/Q8_0 recurrent fast path!)
                            std::vector<float> k_ok(n_tok * 32, 1.5f), v_ok(n_tok * 32, -2.0f);
                            std::vector<float> r_ok(r_sz, 2.0f), s_ok(s_sz, -1.0f);
                            llama_kv_layer_view kv_ok = { 1, 1, 32, k_ok.data(), v_ok.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                            llama_recurrent_layer_view rv_ok = { 0, r_sz, s_sz, 0, r_ok.data(), s_ok.data(), nullptr };
                            llama_hybrid_state_view st_ok = { &kv_ok, 1, &rv_ok, 1, nullptr, 0, nullptr, 0 };
                            GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_ok) == 0);

                            // Extract baseline seq 0 for exact bit-level preservation checks
                            std::vector<float> base_k(n_tok * 32), base_v(n_tok * 32), base_r(r_sz), base_s(s_sz);
                            llama_kv_layer_mut_view ko0 = { 1, 1, 32, base_k.data(), base_v.data() };
                            llama_recurrent_layer_mut_view ro0 = { 0, r_sz, s_sz, 0, base_r.data(), base_s.data(), nullptr };
                            llama_hybrid_state_mut_view out0 = { &ko0, 1, &ro0, 1, nullptr, 0, nullptr, 0 };
                            GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out0) == 0);
                            GGML_ASSERT(std::fabs(base_k[0] - 1.5f) < 0.05f && std::fabs(base_v[0] + 2.0f) < 0.05f);
                            GGML_ASSERT(std::fabs(base_r[0] - 2.0f) < 0.1f && std::fabs(base_s[0] + 1.0f) < 0.05f);

                            if (!replay) {
                                // Canonical [n_taps=2, conv_dim=32]: each tap has [70000 x 16, 0 x 16] -> canonical blocks have min=0, max=70000 (valid FP16),
                                // but transposed [conv_dim=32, n_taps=2] groups channels 0..15 into block 0 with ALL 32 values == 70000 (min=70000 overflows Q4_1 FP16 m!).
                                // Phase 1 MUST reject this BEFORE seq_rm(), leaving seq 0 completely intact!
                                std::vector<float> r_bad(r_sz, 0.0f);
                                for (uint32_t tap = 0; tap < 2u; ++tap) {
                                    for (uint32_t ch = 0; ch < 16u; ++ch) {
                                        r_bad[tap * 32u + ch] = 70000.0f;
                                    }
                                }
                                std::vector<float> alt_k(n_tok * 32, 8.0f), alt_v(n_tok * 32, -8.0f), alt_s(s_sz, 4.0f);
                                llama_kv_layer_view kv_alt = { 1, 1, 32, alt_k.data(), alt_v.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                                llama_recurrent_layer_view rv_bad = { 0, r_sz, s_sz, 0, r_bad.data(), alt_s.data(), nullptr };
                                llama_hybrid_state_view st_bad = { &kv_alt, 1, &rv_bad, 1, nullptr, 0, nullptr, 0 };
                                GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_bad) == -1);

                                // Verify seq 0 was NOT destroyed or modified
                                std::vector<float> ek(n_tok * 32), ev(n_tok * 32), er(r_sz), es(s_sz);
                                llama_kv_layer_mut_view ko = { 1, 1, 32, ek.data(), ev.data() };
                                llama_recurrent_layer_mut_view ro = { 0, r_sz, s_sz, 0, er.data(), es.data(), nullptr };
                                llama_hybrid_state_mut_view out = { &ko, 1, &ro, 1, nullptr, 0, nullptr, 0 };
                                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out) == 0);
                                GGML_ASSERT(ek == base_k && ev == base_v && er == base_r && es == base_s);
                            }

                            // Quantized Q8_0 KV scale overflow (1e8f / 127 > 65504) must also fail in Phase 1 preserving seq 0
                            {
                                std::vector<float> k_ovf(n_tok * 32, 3.0f);
                                k_ovf.back() = 1e8f;
                                llama_kv_layer_view kv_ovf = { 1, 1, 32, k_ovf.data(), v_ok.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                                llama_hybrid_state_view st_ovf = { &kv_ovf, 1, &rv_ok, 1, nullptr, 0, nullptr, 0 };
                                GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_ovf) == -1);

                                std::vector<float> ek(n_tok * 32), ev(n_tok * 32), er(r_sz), es(s_sz);
                                llama_kv_layer_mut_view ko = { 1, 1, 32, ek.data(), ev.data() };
                                llama_recurrent_layer_mut_view ro = { 0, r_sz, s_sz, 0, er.data(), es.data(), nullptr };
                                llama_hybrid_state_mut_view out = { &ko, 1, &ro, 1, nullptr, 0, nullptr, 0 };
                                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out) == 0);
                                GGML_ASSERT(ek == base_k && ev == base_v && er == base_r && es == base_s);
                            }
                        }
                    }

                    // 10i. Indexer mirrored-cell occupancy mismatch must be caught in Phase 1 BEFORE destructive seq_rm()
                    {
                        std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
                        init_model(*m, 2);
                        m->hparams.n_embd = 8;
                        m->hparams.n_embd_head_k_full = 32;
                        m->hparams.n_embd_head_v_full = 32;
                        m->hparams.is_recr_impl[0] = 1;
                        m->hparams.is_recr_impl[1] = 0;
                        m->hparams.ssm_d_conv  = 4;
                        m->hparams.ssm_d_state = 8;
                        m->hparams.ssm_n_group = 2;
                        m->hparams.ssm_dt_rank = 4;
                        m->hparams.ssm_d_inner = 32;
                        m->hparams.indexer_head_size = 16;
                        m->hparams.indexer_kpool = 2;
                        m->hparams.indexer_kpool_row = 2;
                        m->hparams.indexer_kpool_by_order = true;
                        m->hparams.dsv4_hc_mult = 2;
                        m->hparams.ple_ngram_size = 2;
                        m->hparams.ple_conv_kernel = 3;
                        m->hparams.ple_n_heads = 4;
                        m->hparams.is_ple_impl.reset();
                        m->hparams.is_ple_impl.set(0);

                        llama_memory_hybrid_idx mem(
                                *m, false,
                                GGML_TYPE_F16, GGML_TYPE_F16, false, 32, 0, LLAMA_SWA_TYPE_NONE,
                                GGML_TYPE_F32, GGML_TYPE_F32, 2,
                                2, 0, false, false, true,
                                [&](int32_t il) { return !m->hparams.is_recr(il); },
                                [&](int32_t il) { return  m->hparams.is_recr(il); },
                                [&](int32_t il) { return !m->hparams.is_recr(il); });

                        const uint32_t n_tok  = 4;
                        const uint32_t n_pool = n_tok / 2;
                        std::vector<float> k1(n_tok * 32, 1.5f), v1(n_tok * 32, -2.5f);
                        std::vector<float> r0(m->hparams.n_embd_r(), 0.25f);
                        std::vector<float> s0(m->hparams.n_embd_s(), -0.5f);
                        std::vector<float> p0(llama_model_ple_conv_state_size(m.get()), 0.75f);
                        std::vector<float> ring_k(64 * 16, 0.125f);
                        std::vector<float> pool_k(n_pool * 16, -0.25f);
                        std::vector<llama_token> toks = { 1, 2, 3, 4 };

                        llama_kv_layer_view kv_v = { 1, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                        llama_recurrent_layer_view rv = { 0, (uint32_t) r0.size(), (uint32_t) s0.size(), (uint32_t) p0.size(), r0.data(), s0.data(), p0.data() };
                        llama_idx_layer_view iv = { 1, 16, 2, n_pool, nullptr, ring_k.data(), pool_k.data() };
                        llama_hybrid_state_view st = { &kv_v, 1, &rv, 1, &iv, 1, toks.data(), n_tok };
                        GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st) == 0);
                        auto * snap0 = llama_memory_seq_capture_hydrated_snapshot(&mem, 0, 0, n_tok);
                        GGML_ASSERT(snap0 != nullptr);

                        // Desync mem_idx by occupying an otherwise-free cell for seq 1 ONLY in mem_idx
                        llama_batch_allocr balloc(m->hparams.n_pos_per_embd());
                        llama_ubatch ub = balloc.ubatch_reserve(1, 1);
                        llama_seq_id sid1 = 1;
                        ub.seq_id_unq[0] = sid1;
                        ub.pos[0]        = 0;
                        ub.n_seq_id[0]   = 1;
                        ub.seq_id[0]     = &sid1;
                        ub.token[0]      = 99;
                        const auto sinfo_desync = mem.get_mem_idx()->find_slot(ub, false);
                        GGML_ASSERT(!sinfo_desync.empty());
                        mem.get_mem_idx()->apply_ubatch(sinfo_desync, ub);

                        // Both cold replacement AND hydrated restore on seq 0 must fail in Phase 1 with -1 and preserve seq 0 intact!
                        std::vector<float> alt_k(n_tok * 32, 9.0f), alt_v(n_tok * 32, -9.0f);
                        llama_kv_layer_view kv_alt = { 1, 1, 32, alt_k.data(), alt_v.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                        llama_hybrid_state_view st_alt = { &kv_alt, 1, &rv, 1, &iv, 1, toks.data(), n_tok };
                        GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st_alt) == -1);
                        GGML_ASSERT(llama_memory_seq_restore_hydrated_snapshot(&mem, 0, snap0) == -1);
                        llama_memory_hydrated_snapshot_free(snap0);

                        std::vector<float> ek(n_tok * 32), ev(n_tok * 32), er(r0.size()), es(s0.size()), ep(p0.size());
                        std::vector<float> erng(64 * 16), epl(n_pool * 16);
                        std::vector<llama_token> etok(n_tok, 0);
                        llama_kv_layer_mut_view ko = { 1, 1, 32, ek.data(), ev.data() };
                        llama_recurrent_layer_mut_view ro = { 0, (uint32_t) r0.size(), (uint32_t) s0.size(), (uint32_t) p0.size(), er.data(), es.data(), ep.data() };
                        llama_idx_layer_mut_view io = { 1, 16, 2, n_pool, nullptr, erng.data(), epl.data() };
                        llama_hybrid_state_mut_view out = { &ko, 1, &ro, 1, &io, 1, etok.data(), n_tok };
                        GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out) == 0);
                        GGML_ASSERT(ek == k1 && ev == v1 && er == r0 && es == s0 && ep == p0 && epl == pool_k && etok == toks);
                    }

                    // 10j. SWA-enabled hybrid_idx with SWA-recyclable occupied cells must NEVER recycle other seq's cells or corrupt state
                    {
                        std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
                        init_model(*m, 2);
                        m->hparams.n_embd = 8;
                        m->hparams.n_embd_head_k_full = 32;
                        m->hparams.n_embd_head_v_full = 32;
                        m->hparams.is_recr_impl[0] = 1;
                        m->hparams.is_recr_impl[1] = 0;
                        m->hparams.ssm_d_conv  = 4;
                        m->hparams.ssm_d_state = 8;
                        m->hparams.ssm_n_group = 2;
                        m->hparams.ssm_dt_rank = 4;
                        m->hparams.ssm_d_inner = 32;
                        m->hparams.indexer_head_size = 16;
                        m->hparams.indexer_kpool = 2;
                        m->hparams.indexer_kpool_row = 2;
                        m->hparams.indexer_kpool_by_order = true;
                        m->hparams.dsv4_hc_mult = 2;
                        m->hparams.ple_ngram_size = 2;
                        m->hparams.ple_conv_kernel = 3;
                        m->hparams.ple_n_heads = 4;
                        m->hparams.is_ple_impl.reset();
                        m->hparams.is_ple_impl.set(0);

                        // kv_size = 12, n_swa = 4 (standard SWA): seq 1 occupies 8 cells [0..7] -> positions 0..3 are SWA-masked/recyclable in mem_attn!
                        llama_memory_hybrid_idx mem(
                                *m, false,
                                GGML_TYPE_F16, GGML_TYPE_F16, false, 12, 4, LLAMA_SWA_TYPE_STANDARD,
                                GGML_TYPE_F32, GGML_TYPE_F32, 2,
                                2, 0, false, false, true,
                                [&](int32_t il) { return !m->hparams.is_recr(il); },
                                [&](int32_t il) { return  m->hparams.is_recr(il); },
                                [&](int32_t il) { return !m->hparams.is_recr(il); });

                        const uint32_t n_tok1 = 8;
                        const uint32_t n_pool1 = n_tok1 / 2;
                        std::vector<float> k1(n_tok1 * 32, 1.0f), v1(n_tok1 * 32, -1.0f);
                        std::vector<float> r0(m->hparams.n_embd_r(), 0.25f);
                        std::vector<float> s0(m->hparams.n_embd_s(), -0.5f);
                        std::vector<float> p0(llama_model_ple_conv_state_size(m.get()), 0.75f);
                        std::vector<float> ring1(64 * 16, 0.125f), pool1(n_pool1 * 16, -0.25f);
                        std::vector<llama_token> toks1 = { 1, 2, 3, 4, 5, 6, 7, 8 };

                        llama_kv_layer_view kv_v1 = { 1, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                        llama_recurrent_layer_view rv1 = { 0, (uint32_t) r0.size(), (uint32_t) s0.size(), (uint32_t) p0.size(), r0.data(), s0.data(), p0.data() };
                        llama_idx_layer_view iv1 = { 1, 16, 2, n_pool1, nullptr, ring1.data(), pool1.data() };
                        llama_hybrid_state_view st1 = { &kv_v1, 1, &rv1, 1, &iv1, 1, toks1.data(), n_tok1 };
                        GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 1, 0, n_tok1, &st1) == 0);

                        // Inject 4 tokens into seq 0 -> must allocate the 4 genuinely empty cells [8..11], NOT seq 1's SWA-masked [0..3]!
                        const uint32_t n_tok0 = 4;
                        const uint32_t n_pool0 = n_tok0 / 2;
                        std::vector<float> k0(n_tok0 * 32, 2.0f), v0(n_tok0 * 32, -2.0f);
                        std::vector<float> ring0(64 * 16, 0.5f), pool0(n_pool0 * 16, -0.5f);
                        std::vector<llama_token> toks0 = { 11, 12, 13, 14 };
                        llama_kv_layer_view kv_v0 = { 1, 1, 32, k0.data(), v0.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                        llama_idx_layer_view iv0 = { 1, 16, 2, n_pool0, nullptr, ring0.data(), pool0.data() };
                        llama_hybrid_state_view st0 = { &kv_v0, 1, &rv1, 1, &iv0, 1, toks0.data(), n_tok0 };
                        GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok0, &st0) == 0);

                        // Reset mem_attn's head to 0 via empty-range seq_add() (sets head=0 without mutating cells or setting has_shift)
                        // so seq_rm(0)'s min(head, 8) keeps head == 0! Then find_slot() is guaranteed to scan seq 1's SWA-recyclable
                        // cells [0..3] FIRST before genuinely empty [8..11]; allow_swa_recycle=false must skip [0..7] and reuse [8..11].
                        mem.get_mem_attn()->seq_add(0, 100, 101, 1);
                        std::vector<float> k0_new(n_tok0 * 32, 3.0f), v0_new(n_tok0 * 32, -3.0f);
                        llama_kv_layer_view kv_v0_new = { 1, 1, 32, k0_new.data(), v0_new.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                        llama_hybrid_state_view st0_new = { &kv_v0_new, 1, &rv1, 1, &iv0, 1, toks0.data(), n_tok0 };
                        GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok0, &st0_new) == 0);
                        k0 = k0_new;
                        v0 = v0_new;
                        std::vector<uint32_t> cells_s1, cells_s0;
                        mem.get_mem_attn()->get_cells_in_pos_range(1, 0, (llama_pos) n_tok1, 12, cells_s1);
                        mem.get_mem_attn()->get_cells_in_pos_range(0, 0, (llama_pos) n_tok0, 12, cells_s0);
                        GGML_ASSERT(cells_s1.size() == n_tok1 && cells_s1.front() == 0u && cells_s1.back() == 7u);
                        GGML_ASSERT(cells_s0.size() == n_tok0 && cells_s0.front() == 8u && cells_s0.back() == 11u);

                        // Attempting to replace seq 0 with 6 tokens (only 4 exclusive + 0 free empty cells; seq 1's 4 SWA-masked cells are NOT recyclable!) must fail with -2 preserving BOTH seq 0 and seq 1!
                        const uint32_t n_tok_big = 6;
                        const uint32_t n_pool_big = n_tok_big / 2;
                        std::vector<float> kb(n_tok_big * 32, 5.0f), vb(n_tok_big * 32, -5.0f);
                        std::vector<float> poolb(n_pool_big * 16, -1.0f);
                        std::vector<llama_token> toksb = { 21, 22, 23, 24, 25, 26 };
                        llama_kv_layer_view kv_vb = { 1, 1, 32, kb.data(), vb.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                        llama_idx_layer_view ivb = { 1, 16, 2, n_pool_big, nullptr, ring0.data(), poolb.data() };
                        llama_hybrid_state_view stb = { &kv_vb, 1, &rv1, 1, &ivb, 1, toksb.data(), n_tok_big };
                        GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok_big, &stb) == -2);

                        // Both seq 0 and seq 1 remain completely intact
                        std::vector<float> ek1(n_tok1 * 32), ev1(n_tok1 * 32);
                        llama_kv_layer_mut_view ko1 = { 1, 1, 32, ek1.data(), ev1.data() };
                        llama_hybrid_state_mut_view out1 = { &ko1, 1, nullptr, 0, nullptr, 0, nullptr, 0 };
                        GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 1, 0, n_tok1, &out1) == 0);
                        GGML_ASSERT(ek1 == k1 && ev1 == v1);
                        std::vector<float> ek0(n_tok0 * 32), ev0(n_tok0 * 32);
                        llama_kv_layer_mut_view ko0 = { 1, 1, 32, ek0.data(), ev0.data() };
                        llama_hybrid_state_mut_view out0 = { &ko0, 1, nullptr, 0, nullptr, 0, nullptr, 0 };
                        GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok0, &out0) == 0);
                        GGML_ASSERT(ek0 == k0 && ev0 == v0);
                    }

                    // 10k. Quantizer extreme finite F32 inputs (FLT_MAX/-FLT_MAX, tiny subnormals) & unsupported IQ* types fail closed with ZERO UB or abort
                    {
                        // IQ* types must be rejected cleanly by supports_sparse_kv() / supports_f32_roundtrip without aborting
                        GGML_ASSERT(!llama_memory_type_supports_f32_roundtrip(GGML_TYPE_IQ3_XXS, 256));
                        GGML_ASSERT(!llama_memory_type_supports_f32_roundtrip(GGML_TYPE_IQ4_XS, 256));
                        GGML_ASSERT(!llama_memory_type_supports_f32_roundtrip(GGML_TYPE_IQ2_XXS, 256));
                        GGML_ASSERT(llama_memory_type_supports_f32_roundtrip(GGML_TYPE_Q8_0, 32));
                        GGML_ASSERT(llama_memory_type_supports_f32_roundtrip(GGML_TYPE_Q4_1, 32));

                        // Extreme finite F32 inputs across Q4_1, Q5_1, Q8_0, Q4_0, Q5_0: FLT_MAX/-FLT_MAX and tiny subnormals where 1/d overflows
                        for (ggml_type qt : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1 }) {
                            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
                            init_model(*m, 1);
                            m->hparams.n_embd_head_k_full = 32;
                            m->hparams.n_embd_head_v_full = 32;
                            m->attn_rot = false;

                            llama_kv_cache kv(*m, false, m->hparams, qt, qt,
                                    false, false, true, 16, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
                            GGML_ASSERT(kv.supports_sparse_kv());

                            std::vector<float> k_ok(32, 1.0f), v_ok(32, -1.0f);
                            llama_kv_layer_view lv_ok = { 0, 1, 32, k_ok.data(), v_ok.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, 1, &lv_ok, 1) == 0);

                            // Case 1: (-FLT_MAX, +FLT_MAX) -> Q4_1/Q5_1 (max - min) overflows to Inf; Q8_0/Q4_0/Q5_0 d overflows FP16
                            std::vector<float> k_ext(32, 0.0f);
                            k_ext[0] = FLT_MAX;
                            k_ext[1] = -FLT_MAX;
                            llama_kv_layer_view lv_ext = { 0, 1, 32, k_ext.data(), v_ok.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, 1, &lv_ext, 1) == -1);

                            // Case 2: tiny subnormal nonzero block where d != 0 but 1.0f / d overflows to Inf!
                            std::vector<float> k_sub(32, 0.0f);
                            k_sub[0] = 1e-38f;
                            llama_kv_layer_view lv_sub = { 0, 1, 32, k_sub.data(), v_ok.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, 1, &lv_sub, 1) == -1);

                            // Verify seq 0 remained intact
                            std::vector<float> ek(32), ev(32);
                            llama_kv_layer_mut_view ex = { 0, 1, 32, ek.data(), ev.data() };
                            GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv, 0, 0, 1, &ex, 1) == 0);
                            GGML_ASSERT(std::fabs(ek[0] - 1.0f) < 0.1f && std::fabs(ev[0] + 1.0f) < 0.1f);
                        }
                    }
                }

                // 11. Direct pinned-tile attention K/V & indexer H2D upload (Issue #4)
                {
                    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);

                    // 11a. Large attention K/V F32 injection (> MAX_SLOT_BYTES = 32 MiB per plane -> 4-slot pinned rotation)
                    //      across F32/F16/Q8_0/Q4_1, v_trans = false/true, contiguous + fragmented runs, on both GPU and CPU.
                    {
                        struct large_kv_cfg {
                            ggml_type type;
                            uint32_t  n_tok;
                            bool      v_trans;
                            bool      fragmented;
                            size_t    min_gpu_tiles;
                        };
                        const large_kv_cfg cfgs[] = {
                            { GGML_TYPE_F32,  36864u, false, false, 10u }, // 36 MiB K + 36 MiB V = 72 MiB (> MAX_SLOT_BYTES per plane!)
                            { GGML_TYPE_F16,  18432u, false, true,   4u }, // 9 MiB K + 9 MiB V fragmented into 2 runs
                            { GGML_TYPE_F16,  36864u, true,  false,  6u }, // 18 MiB K + 18 MiB transposed V = 36 MiB (> 4 * 8 MiB!)
                            { GGML_TYPE_F16,  18432u, true,  true,   4u }, // Fragmented transposed V
                            { GGML_TYPE_Q8_0, 16384u, false, false,  2u }, // Quantized Q8_0 tiled parallel convert (~4.45 MiB/plane)
                            { GGML_TYPE_Q4_1, 16384u, false, false,  2u }, // Quantized Q4_1 (4-byte block_q4_1 align) tiled convert
                        };
                        const uint32_t n_kv_heads = 4u;
                        const uint32_t head_dim   = 64u;
                        const uint32_t n_embd_gqa = n_kv_heads * head_dim; // 256

                        for (const auto & cfg : cfgs) {
                            for (int use_gpu = 0; use_gpu <= (gpu_dev ? 1 : 0); ++use_gpu) {
                                const bool offload = (use_gpu == 1);
                                const uint32_t kv_size = cfg.n_tok + 4096u;
                                std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
                                init_model(*m, 1);
                                m->hparams.n_head_arr.fill(4);
                                m->hparams.n_head_kv_arr.fill(n_kv_heads);
                                m->hparams.n_embd_head_k_full = head_dim;
                                m->hparams.n_embd_head_v_full = head_dim;
                                m->attn_rot = false;
                                if (offload) {
                                    m->set_dev_layers_for_test(gpu_dev, 1);
                                }

                                llama_kv_cache kv(*m, false, m->hparams, cfg.type, cfg.type,
                                        cfg.v_trans, offload, true, kv_size, 4, 0,
                                        LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
                                GGML_ASSERT(kv.supports_sparse_kv());

                                if (cfg.fragmented) {
                                    // Create two disjoint free holes by placing seq 2 in the middle of seq 0 and freeing seq 0
                                    const uint32_t hole_a = cfg.n_tok / 2u;
                                    const uint32_t pin_b  = 64u;
                                    std::vector<float> tmp_a((size_t) hole_a * n_embd_gqa, 0.25f);
                                    std::vector<float> tmp_b((size_t) pin_b  * n_embd_gqa, -0.25f);
                                    llama_kv_layer_view lv_a = { 0, n_kv_heads, head_dim, tmp_a.data(), tmp_a.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                                    llama_kv_layer_view lv_b = { 0, n_kv_heads, head_dim, tmp_b.data(), tmp_b.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                                    GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, hole_a, &lv_a, 1) == 0);
                                    GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 2, 0, pin_b,  &lv_b, 1) == 0);
                                    GGML_ASSERT(kv.seq_rm(0, -1, -1));
                                }

                                const size_t elems = (size_t) cfg.n_tok * n_embd_gqa;
                                std::vector<float> k_in(elems);
                                std::vector<float> v_in(elems);
                                for (size_t i = 0; i < elems; ++i) {
                                    // Exact FP16-representable values in [-3.75, 3.75] for exact non-quantized parity
                                    const int32_t qk = (int32_t) ((i * 131u + 7u) % 61u) - 30;
                                    const int32_t qv = (int32_t) ((i * 197u + 13u) % 61u) - 30;
                                    k_in[i] = (float) qk * 0.125f;
                                    v_in[i] = (float) qv * 0.125f;
                                }

                                llama_kv_layer_view lv = { 0, n_kv_heads, head_dim, k_in.data(), v_in.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                                GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 1, 5, cfg.n_tok, &lv, 1) == 0);

                                if (offload && kv.has_sparse_upload_pinned_ring(0u, 1)) {
                                    GGML_ASSERT(kv.last_sparse_upload_sync_count() == 1u);
                                    GGML_ASSERT(kv.last_sparse_upload_sync_transfer_count() == 0u);
                                    GGML_ASSERT(kv.last_sparse_upload_direct_pinned_tile_count() >= cfg.min_gpu_tiles);
                                    GGML_ASSERT(kv.last_sparse_upload_async_transfer_count() == kv.last_sparse_upload_direct_pinned_tile_count());
                                } else {
                                    GGML_ASSERT(kv.last_sparse_upload_direct_pinned_tile_count() == 0u);
                                    GGML_ASSERT(kv.last_sparse_upload_sync_transfer_count() > 0u);
                                }

                                std::vector<float> k_out(elems, 0.0f);
                                std::vector<float> v_out(elems, 0.0f);
                                llama_kv_layer_mut_view mv = { 0, n_kv_heads, head_dim, k_out.data(), v_out.data() };
                                GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv, 1, 5, cfg.n_tok, &mv, 1) == 0);

                                if (!ggml_is_quantized(cfg.type)) {
                                    GGML_ASSERT(k_out == k_in);
                                    GGML_ASSERT(v_out == v_in);
                                } else {
                                    for (size_t i = 0; i < elems; ++i) {
                                        GGML_ASSERT(std::isfinite(k_out[i]) && std::isfinite(v_out[i]));
                                        GGML_ASSERT(std::fabs(k_out[i] - k_in[i]) < 0.35f);
                                        GGML_ASSERT(std::fabs(v_out[i] - v_in[i]) < 0.35f);
                                    }
                                }
                            }
                        }
                    }

                    // 11b. Large raw F16 k_raw/v_raw (> MAX_SLOT_BYTES per plane) with unaligned host src+1 pointer on GPU and CPU
                    {
                        const uint32_t n_kv_heads = 8u;
                        const uint32_t head_dim   = 64u;
                        const uint32_t n_embd_gqa = n_kv_heads * head_dim; // 512
                        const uint32_t n_tok      = 36864u; // 36 MiB per F16 plane (> 32 MiB MAX_SLOT_BYTES!)
                        const size_t   elems      = (size_t) n_tok * n_embd_gqa;
                        const size_t   nbytes     = elems * sizeof(ggml_fp16_t);

                        std::vector<float> k_ref(elems), v_ref(elems);
                        std::vector<ggml_fp16_t> k_f16(elems), v_f16(elems);
                        for (size_t i = 0; i < elems; ++i) {
                            k_ref[i] = (float) ((int32_t) (i % 33u) - 16) * 0.25f;
                            v_ref[i] = (float) ((int32_t) (i % 29u) - 14) * 0.25f;
                            k_f16[i] = ggml_fp32_to_fp16(k_ref[i]);
                            v_f16[i] = ggml_fp32_to_fp16(v_ref[i]);
                        }
                        std::vector<uint8_t> k_unaligned(nbytes + 1u, 0xA5u);
                        std::vector<uint8_t> v_unaligned(nbytes + 1u, 0x5Au);
                        std::memcpy(k_unaligned.data() + 1u, k_f16.data(), nbytes);
                        std::memcpy(v_unaligned.data() + 1u, v_f16.data(), nbytes);

                        for (int use_gpu = 0; use_gpu <= (gpu_dev ? 1 : 0); ++use_gpu) {
                            const bool offload = (use_gpu == 1);
                            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
                            init_model(*m, 1);
                            m->hparams.n_head_arr.fill(8);
                            m->hparams.n_head_kv_arr.fill(n_kv_heads);
                            m->hparams.n_embd_head_k_full = head_dim;
                            m->hparams.n_embd_head_v_full = head_dim;
                            m->attn_rot = false;
                            if (offload) {
                                m->set_dev_layers_for_test(gpu_dev, 1);
                            }

                            llama_kv_cache kv(*m, false, m->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                                    false, offload, true, n_tok + 128u, 2, 0,
                                    LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
                            llama_kv_layer_view lv = { 0, n_kv_heads, head_dim, nullptr, nullptr,
                                    k_unaligned.data() + 1u, v_unaligned.data() + 1u, GGML_TYPE_F16, GGML_TYPE_F16 };
                            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, n_tok, &lv, 1) == 0);
                            if (offload && kv.has_sparse_upload_pinned_ring(0u, 0)) {
                                GGML_ASSERT(kv.last_sparse_upload_sync_count() == 1u);
                                GGML_ASSERT(kv.last_sparse_upload_sync_transfer_count() == 0u);
                                GGML_ASSERT(kv.last_sparse_upload_async_transfer_count() >= 10u);
                            } else {
                                GGML_ASSERT(kv.last_sparse_upload_sync_transfer_count() > 0u);
                            }

                            std::vector<float> k_out(elems, 0.0f), v_out(elems, 0.0f);
                            llama_kv_layer_mut_view mv = { 0, n_kv_heads, head_dim, k_out.data(), v_out.data() };
                            GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv, 0, 0, n_tok, &mv, 1) == 0);
                            GGML_ASSERT(k_out == k_ref && v_out == v_ref);
                        }
                    }

                    // 11c. Direct llama_pinned_upload_ring tiled upload unit tests (GPU 4-slot rotation + CPU direct/fallback + error recovery + bounds)
                    {
                        for (int use_gpu = 0; use_gpu <= (gpu_dev ? 1 : 0); ++use_gpu) {
                            const bool is_gpu = (use_gpu == 1);
                            ggml_backend_buffer_type_t buft = is_gpu
                                    ? ggml_backend_dev_buffer_type(gpu_dev)
                                    : ggml_backend_cpu_buffer_type();

                            // 11c-1: upload_1d_tiled across > 36 MiB (5+ full 8 MiB slot rotations on GPU; 1 direct zero-copy on CPU)
                            {
                                constexpr size_t ROW_FLOATS = 1024u;
                                constexpr size_t N_ROWS     = 9216u; // 9216 * 4096 = 36 MiB
                                constexpr size_t ROW_BYTES  = ROW_FLOATS * sizeof(float);
                                constexpr float  COL_STEP   = 1.0f / 2048.0f; // exact binary32 (2^-11): immune to ARM64 -O3 FMA contraction divergence
                                ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead() * 4u, nullptr, true }));
                                ggml_tensor * t1d = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, (int64_t) ROW_FLOATS, (int64_t) N_ROWS);
                                ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
                                GGML_ASSERT(buf != nullptr);

                                llama_pinned_upload_ring ring;
                                ring.reset_batch_stats();
                                GGML_ASSERT(ring.prepare_tiled_upload(t1d, ROW_BYTES, N_ROWS));
                                const bool ring_pinned = is_gpu && ring.has_pinned_ring_for(t1d);

                                size_t expected_next_row = 0u;
                                const bool ok = ring.upload_1d_tiled(
                                        t1d, 0u, ROW_BYTES, N_ROWS,
                                        [&](uint8_t * dst, size_t row_start, size_t row_count) -> bool {
                                            GGML_ASSERT(row_start == expected_next_row && row_count > 0u);
                                            if (ring_pinned) {
                                                GGML_ASSERT((reinterpret_cast<uintptr_t>(dst) % llama_pinned_upload_ring::ALIGN_BYTES) == 0u);
                                            }
                                            expected_next_row += row_count;
                                            auto * fdst = reinterpret_cast<float *>(dst);
                                            for (size_t r = 0u; r < row_count; ++r) {
                                                const float base = (float) (row_start + r) * 0.5f;
                                                for (size_t c = 0u; c < ROW_FLOATS; ++c) {
                                                    fdst[r * ROW_FLOATS + c] = base + (float) c * COL_STEP;
                                                }
                                            }
                                            return true;
                                        });
                                GGML_ASSERT(ok && expected_next_row == N_ROWS);
                                ring.finish();
                                if (ring_pinned) {
                                    GGML_ASSERT(ring.last_sync_count() == 1u);
                                    GGML_ASSERT(ring.last_sync_transfer_count() == 0u);
                                    GGML_ASSERT(ring.last_direct_pinned_tile_count() >= 5u);
                                    GGML_ASSERT(ring.last_async_transfer_count() == ring.last_direct_pinned_tile_count());
                                } else {
                                    GGML_ASSERT(ring.last_sync_transfer_count() >= 1u);
                                    GGML_ASSERT(ring.last_direct_pinned_tile_count() == 0u);
                                }

                                std::vector<float> got(ROW_FLOATS * N_ROWS, 0.0f);
                                ggml_backend_tensor_get(t1d, got.data(), 0u, got.size() * sizeof(float));
                                for (size_t r = 0u; r < N_ROWS; ++r) {
                                    const float base = (float) r * 0.5f;
                                    GGML_ASSERT(got[r * ROW_FLOATS + 0u] == base);
                                    GGML_ASSERT(got[r * ROW_FLOATS + 511u] == base + 511.0f * COL_STEP);
                                    GGML_ASSERT(got[r * ROW_FLOATS + ROW_FLOATS - 1u] == base + (float) (ROW_FLOATS - 1u) * COL_STEP);
                                }

                                // 11c-4a: fill_tile returning false on tile #2 followed by abort_and_sync() and clean reuse of SAME ring
                                ring.reset_batch_stats();
                                size_t calls = 0u;
                                const bool fail_rc = ring.upload_1d_tiled(
                                        t1d, 0u, ROW_BYTES, N_ROWS,
                                        [&](uint8_t * dst, size_t row_start, size_t row_count) -> bool {
                                            ++calls;
                                            if (ring_pinned ? (calls == 2u) : (calls == 1u)) {
                                                return false;
                                            }
                                            std::memset(dst, 0x33, row_count * ROW_BYTES);
                                            GGML_UNUSED(row_start);
                                            return true;
                                        });
                                GGML_ASSERT(!fail_rc);
                                ring.abort_and_sync();

                                // Reuse same ring after abort_and_sync() -> must succeed cleanly
                                ring.reset_batch_stats();
                                const bool reuse_ok = ring.upload_1d_tiled(
                                        t1d, 0u, ROW_BYTES, 16u,
                                        [&](uint8_t * dst, size_t row_start, size_t row_count) -> bool {
                                            auto * fdst = reinterpret_cast<float *>(dst);
                                            for (size_t i = 0u; i < row_count * ROW_FLOATS; ++i) {
                                                fdst[i] = 42.0f + (float) row_start;
                                            }
                                            return true;
                                        });
                                GGML_ASSERT(reuse_ok);
                                ring.finish();
                                std::vector<float> check_reuse(16u * ROW_FLOATS, 0.0f);
                                ggml_backend_tensor_get(t1d, check_reuse.data(), 0u, check_reuse.size() * sizeof(float));
                                for (float v : check_reuse) {
                                    GGML_ASSERT(v == 42.0f);
                                }
                            }

                            // 11c-2 & 11c-4b: upload_2d_tiled > 16 MiB partial 2D patch preserving sentinel padding + exception safety + n_copies==1 stride==0
                            {
                                constexpr size_t W_COLS     = 1024u;
                                constexpr size_t H_ROWS     = 12288u; // 24 MiB F16 tensor
                                constexpr size_t COL_OFF    = 17u;
                                constexpr size_t PATCH_COLS = 700u;   // 1400 B * 12288 = 16.4 MiB -> >= 3 tiles on GPU
                                constexpr size_t ROW_BYTES  = PATCH_COLS * sizeof(ggml_fp16_t);
                                constexpr size_t STRIDE_T   = W_COLS * sizeof(ggml_fp16_t);
                                const ggml_fp16_t sentinel  = ggml_fp32_to_fp16(1.0f);

                                ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead() * 4u, nullptr, true }));
                                ggml_tensor * t2d = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, (int64_t) W_COLS, (int64_t) H_ROWS);
                                ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
                                GGML_ASSERT(buf != nullptr);

                                std::vector<ggml_fp16_t> init_data(W_COLS * H_ROWS, sentinel);
                                ggml_backend_tensor_set(t2d, init_data.data(), 0u, init_data.size() * sizeof(ggml_fp16_t));

                                llama_pinned_upload_ring ring;
                                ring.reset_batch_stats();
                                GGML_ASSERT(ring.prepare_tiled_upload(t2d, ROW_BYTES, H_ROWS));
                                const bool ring_pinned = is_gpu && ring.has_pinned_ring_for(t2d);
                                const bool ok = ring.upload_2d_tiled(
                                        t2d, COL_OFF * sizeof(ggml_fp16_t), ROW_BYTES, H_ROWS, STRIDE_T,
                                        [&](uint8_t * dst, size_t dst_stride, size_t row_start, size_t row_count) -> bool {
                                            GGML_ASSERT(dst_stride >= ROW_BYTES);
                                            for (size_t r = 0u; r < row_count; ++r) {
                                                auto * row_dst = reinterpret_cast<ggml_fp16_t *>(dst + r * dst_stride);
                                                const ggml_fp16_t val = ggml_fp32_to_fp16((float) ((row_start + r) % 251u) * 0.25f - 10.0f);
                                                for (size_t c = 0u; c < PATCH_COLS; ++c) {
                                                    row_dst[c] = val;
                                                }
                                            }
                                            return true;
                                        });
                                GGML_ASSERT(ok);
                                ring.finish();
                                if (ring_pinned) {
                                    GGML_ASSERT(ring.last_sync_count() == 1u);
                                    GGML_ASSERT(ring.last_sync_transfer_count() == 0u);
                                    GGML_ASSERT(ring.last_direct_pinned_tile_count() >= 3u);
                                } else {
                                    GGML_ASSERT(ring.last_sync_transfer_count() >= 1u);
                                    GGML_ASSERT(ring.last_direct_pinned_tile_count() == 0u);
                                }

                                std::vector<ggml_fp16_t> got2d(W_COLS * H_ROWS, 0u);
                                ggml_backend_tensor_get(t2d, got2d.data(), 0u, got2d.size() * sizeof(ggml_fp16_t));
                                for (size_t r = 0u; r < H_ROWS; ++r) {
                                    const ggml_fp16_t exp = ggml_fp32_to_fp16((float) (r % 251u) * 0.25f - 10.0f);
                                    for (size_t c = 0u; c < COL_OFF; ++c) {
                                        GGML_ASSERT(got2d[r * W_COLS + c] == sentinel);
                                    }
                                    GGML_ASSERT(got2d[r * W_COLS + COL_OFF] == exp);
                                    GGML_ASSERT(got2d[r * W_COLS + COL_OFF + PATCH_COLS / 2u] == exp);
                                    GGML_ASSERT(got2d[r * W_COLS + COL_OFF + PATCH_COLS - 1u] == exp);
                                    for (size_t c = COL_OFF + PATCH_COLS; c < W_COLS; ++c) {
                                        GGML_ASSERT(got2d[r * W_COLS + c] == sentinel);
                                    }
                                }

                                // n_copies == 1 with stride_tensor == 0 must preserve dst_stride >= row_bytes invariant
                                ring.reset_batch_stats();
                                const ggml_fp16_t single_val = ggml_fp32_to_fp16(7.5f);
                                const bool single_ok = ring.upload_2d_tiled(
                                        t2d, 0u, ROW_BYTES, 1u, 0u,
                                        [&](uint8_t * dst, size_t dst_stride, size_t row_start, size_t row_count) -> bool {
                                            GGML_ASSERT(row_start == 0u && row_count == 1u && dst_stride >= ROW_BYTES);
                                            auto * row_dst = reinterpret_cast<ggml_fp16_t *>(dst);
                                            for (size_t c = 0u; c < PATCH_COLS; ++c) {
                                                row_dst[c] = single_val;
                                            }
                                            return true;
                                        });
                                GGML_ASSERT(single_ok);
                                ring.finish();
                                std::vector<ggml_fp16_t> row0(PATCH_COLS, 0u);
                                ggml_backend_tensor_get(t2d, row0.data(), 0u, ROW_BYTES);
                                for (ggml_fp16_t v : row0) {
                                    GGML_ASSERT(v == single_val);
                                }

                                // Exception thrown inside fill_tile must be caught and return false cleanly, ring reusable after abort_and_sync()
                                ring.reset_batch_stats();
                                size_t throw_calls = 0u;
                                const bool throw_rc = ring.upload_2d_tiled(
                                        t2d, COL_OFF * sizeof(ggml_fp16_t), ROW_BYTES, H_ROWS, STRIDE_T,
                                        [&](uint8_t * dst, size_t dst_stride, size_t row_start, size_t row_count) -> bool {
                                            ++throw_calls;
                                            GGML_UNUSED(row_start);
                                            if (ring_pinned ? (throw_calls == 2u) : (throw_calls == 1u)) {
                                                throw std::runtime_error("simulated tile callback error");
                                            }
                                            // Initialize tile 0 bytes so its submitted async DMA copies initialized memory
                                            for (size_t r = 0u; r < row_count; ++r) {
                                                std::memset(dst + r * dst_stride, 0x5A, ROW_BYTES);
                                            }
                                            return true;
                                        });
                                GGML_ASSERT(!throw_rc);
                                ring.abort_and_sync();

                                // 11c-5b: Strided upload_2d (> 10 MiB, stride_data > row_bytes) AND broadcast upload_2d (stride_data == 0)
                                const size_t src_stride = ROW_BYTES + 64u;
                                std::vector<uint8_t> strided_src(H_ROWS * src_stride, 0xEEu);
                                for (size_t r = 0u; r < H_ROWS; ++r) {
                                    const ggml_fp16_t v = ggml_fp32_to_fp16((float) (r % 97u) * 0.5f);
                                    for (size_t c = 0u; c < PATCH_COLS; ++c) {
                                        std::memcpy(strided_src.data() + r * src_stride + c * 2u, &v, 2u);
                                    }
                                }
                                ring.reset_batch_stats();
                                ring.upload_2d(t2d, strided_src.data(), COL_OFF * sizeof(ggml_fp16_t), ROW_BYTES, H_ROWS, STRIDE_T, src_stride);
                                ring.finish();
                                std::vector<uint8_t> got_strided(H_ROWS * ROW_BYTES, 0u);
                                ggml_backend_tensor_get_2d(t2d, got_strided.data(), COL_OFF * sizeof(ggml_fp16_t), ROW_BYTES, H_ROWS, STRIDE_T, ROW_BYTES);
                                for (size_t r = 0u; r < H_ROWS; ++r) {
                                    GGML_ASSERT(std::memcmp(got_strided.data() + r * ROW_BYTES, strided_src.data() + r * src_stride, ROW_BYTES) == 0);
                                }

                                // Broadcast single source row (stride_data == 0) across all H_ROWS (> 16 MiB total, zero div-by-zero!)
                                std::vector<uint8_t> bcast_row(ROW_BYTES);
                                for (size_t i = 0u; i < ROW_BYTES; ++i) {
                                    bcast_row[i] = (uint8_t) ((i * 37u + 19u) & 0xFFu);
                                }
                                ring.reset_batch_stats();
                                ring.upload_2d(t2d, bcast_row.data(), COL_OFF * sizeof(ggml_fp16_t), ROW_BYTES, H_ROWS, STRIDE_T, /*stride_data=*/0u);
                                ring.finish();
                                std::vector<uint8_t> got_bcast(H_ROWS * ROW_BYTES, 0u);
                                ggml_backend_tensor_get_2d(t2d, got_bcast.data(), COL_OFF * sizeof(ggml_fp16_t), ROW_BYTES, H_ROWS, STRIDE_T, ROW_BYTES);
                                for (size_t r = 0u; r < H_ROWS; ++r) {
                                    GGML_ASSERT(std::memcmp(got_bcast.data() + r * ROW_BYTES, bcast_row.data(), ROW_BYTES) == 0);
                                }
                            }

                            // 11c-7: Slot growth mid-batch (8 MiB -> 12 MiB after async submission) + oversized row > MAX_SLOT_BYTES (33 MiB) + re-entrancy rejection
                            {
                                constexpr size_t SMALL_FLOATS = 16384u;                 // 64 KiB
                                constexpr size_t GROW_BYTES   = 12u * 1024u * 1024u;    // 12 MiB (> 8 MiB default, <= 32 MiB max)
                                constexpr size_t HUGE_BYTES   = 33u * 1024u * 1024u;    // 33 MiB (> 32 MiB MAX_SLOT_BYTES!)
                                ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead() * 6u, nullptr, true }));
                                ggml_tensor * t_small = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, (int64_t) SMALL_FLOATS);
                                ggml_tensor * t_grow  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, (int64_t) (GROW_BYTES / sizeof(float)));
                                ggml_tensor * t_huge  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, (int64_t) (HUGE_BYTES / sizeof(float)));
                                ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
                                GGML_ASSERT(buf != nullptr);

                                llama_pinned_upload_ring ring;
                                ring.reset_batch_stats();

                                // 1) Enqueue small async upload into initial 8 MiB slot, ALSO testing re-entrancy rejection inside callback!
                                GGML_ASSERT(ring.upload_1d_tiled(
                                        t_small, 0u, SMALL_FLOATS * sizeof(float), 1u,
                                        [&](uint8_t * dst, size_t r0, size_t rc) -> bool {
                                            GGML_ASSERT(r0 == 0u && rc == 1u);
                                            ggml_backend_t dummy_be = nullptr;
                                            auto noop1 = [](uint8_t *, size_t, size_t) -> bool { return true; };
                                            auto noop2 = [](uint8_t *, size_t, size_t, size_t) -> bool { return true; };
                                            GGML_ASSERT(!ring.prepare_tiled_upload(t_small, 64u, 1u));
                                            GGML_ASSERT(!ring.upload_1d_tiled(t_small, 0u, 64u, 1u, noop1));
                                            GGML_ASSERT(!ring.upload_2d_tiled(t_small, 0u, 64u, 1u, 64u, noop2));
                                            GGML_ASSERT(ring.try_begin_stage(t_small, 64u, dummy_be) == nullptr);
                                            ring.finish(); // re-entrant no-op: must not corrupt live dst!
                                            auto * f = reinterpret_cast<float *>(dst);
                                            for (size_t i = 0u; i < SMALL_FLOATS; ++i) {
                                                f[i] = (float) i * 0.5f + 1.0f;
                                            }
                                            return true;
                                        }));

                                // 2) Mid-batch slot growth (8 MiB -> 12 MiB) via upload_1d_tiled: must sync prior 64 KiB DMA before reallocating slots!
                                GGML_ASSERT(ring.upload_1d_tiled(
                                        t_grow, 0u, GROW_BYTES, 1u,
                                        [&](uint8_t * dst, size_t r0, size_t rc) -> bool {
                                            GGML_ASSERT(r0 == 0u && rc == 1u);
                                            std::memset(dst, 0, GROW_BYTES);
                                            auto * f = reinterpret_cast<float *>(dst);
                                            const size_t nf = GROW_BYTES / sizeof(float);
                                            f[0] = 11.25f;
                                            f[nf / 2u] = -22.5f;
                                            f[nf - 1u] = 33.75f;
                                            return true;
                                        }));

                                // 3) Oversized single row (33 MiB > MAX_SLOT_BYTES): must sync prior async ring then safely fallback!
                                GGML_ASSERT(ring.upload_1d_tiled(
                                        t_huge, 0u, HUGE_BYTES, 1u,
                                        [&](uint8_t * dst, size_t r0, size_t rc) -> bool {
                                            GGML_ASSERT(r0 == 0u && rc == 1u);
                                            std::memset(dst, 0, HUGE_BYTES);
                                            auto * f = reinterpret_cast<float *>(dst);
                                            const size_t nf = HUGE_BYTES / sizeof(float);
                                            f[0] = 101.5f;
                                            f[nf / 2u] = -202.25f;
                                            f[nf - 1u] = 303.75f;
                                            return true;
                                        }));
                                GGML_ASSERT(ring.upload_2d_tiled(
                                        t_huge, 0u, HUGE_BYTES, 1u, HUGE_BYTES,
                                        [&](uint8_t * dst, size_t ds, size_t r0, size_t rc) -> bool {
                                            GGML_ASSERT(r0 == 0u && rc == 1u && ds >= HUGE_BYTES);
                                            auto noop2 = [](uint8_t *, size_t, size_t, size_t) -> bool { return true; };
                                            GGML_ASSERT(!ring.upload_2d_tiled(t_small, 0u, 64u, 1u, 64u, noop2));
                                            std::memset(dst, 0, HUGE_BYTES);
                                            auto * f = reinterpret_cast<float *>(dst);
                                            const size_t nf = HUGE_BYTES / sizeof(float);
                                            f[0] = 404.5f;
                                            f[nf / 2u] = -505.25f;
                                            f[nf - 1u] = 606.75f;
                                            return true;
                                        }));
                                ring.finish();

                                std::vector<float> got_s(SMALL_FLOATS, 0.0f);
                                ggml_backend_tensor_get(t_small, got_s.data(), 0u, SMALL_FLOATS * sizeof(float));
                                GGML_ASSERT(got_s[0] == 1.0f && got_s[SMALL_FLOATS - 1u] == (float) (SMALL_FLOATS - 1u) * 0.5f + 1.0f);

                                float g0 = 0.0f, gm = 0.0f, ge = 0.0f;
                                ggml_backend_tensor_get(t_grow, &g0, 0u, sizeof(float));
                                ggml_backend_tensor_get(t_grow, &gm, (GROW_BYTES / 2u), sizeof(float));
                                ggml_backend_tensor_get(t_grow, &ge, GROW_BYTES - sizeof(float), sizeof(float));
                                GGML_ASSERT(g0 == 11.25f && gm == -22.5f && ge == 33.75f);

                                float h0 = 0.0f, hm = 0.0f, he = 0.0f;
                                ggml_backend_tensor_get(t_huge, &h0, 0u, sizeof(float));
                                ggml_backend_tensor_get(t_huge, &hm, (HUGE_BYTES / 2u), sizeof(float));
                                ggml_backend_tensor_get(t_huge, &he, HUGE_BYTES - sizeof(float), sizeof(float));
                                GGML_ASSERT(h0 == 404.5f && hm == -505.25f && he == 606.75f);

                                // 4) Subsequent reuse of grown 12 MiB ring must work cleanly with 1 sync and direct pinned tiles (when grown)!
                                ring.reset_batch_stats();
                                GGML_ASSERT(ring.upload_1d_tiled(
                                        t_grow, 0u, GROW_BYTES, 1u,
                                        [&](uint8_t * dst, size_t r0, size_t rc) -> bool {
                                            GGML_ASSERT(r0 == 0u && rc == 1u);
                                            std::memset(dst, 0, GROW_BYTES);
                                            reinterpret_cast<float *>(dst)[0] = 77.5f;
                                            return true;
                                        }));
                                ring.finish();
                                if (is_gpu && ring.has_pinned_ring_for(t_grow) && ring.slot_capacity_for(t_grow) >= GROW_BYTES) {
                                    GGML_ASSERT(ring.last_sync_count() == 1u);
                                    GGML_ASSERT(ring.last_sync_transfer_count() == 0u);
                                    GGML_ASSERT(ring.last_direct_pinned_tile_count() == 1u);
                                }
                                ggml_backend_tensor_get(t_grow, &g0, 0u, sizeof(float));
                                GGML_ASSERT(g0 == 77.5f);

                                // 5) Sync fallback path in upload_2d with oversized row > MAX_SLOT_BYTES AND stride_data == 0 broadcast
                                //    must NEVER call cudaMemcpy2DAsync with spitch < width (P1-2)!
                                {
                                    ggml_context_ptr ctx_b(ggml_init({ ggml_tensor_overhead() * 2u, nullptr, true }));
                                    ggml_tensor * t_huge2 = ggml_new_tensor_2d(ctx_b.get(), GGML_TYPE_F32, (int64_t) (HUGE_BYTES / sizeof(float)), 2);
                                    ggml_backend_buffer_ptr buf_b(ggml_backend_alloc_ctx_tensors_from_buft(ctx_b.get(), buft));
                                    GGML_ASSERT(buf_b != nullptr);
                                    std::vector<float> huge_row(HUGE_BYTES / sizeof(float), 0.0f);
                                    huge_row[0] = 13.5f;
                                    huge_row[huge_row.size() / 2u] = -27.25f;
                                    huge_row.back() = 54.75f;
                                    ring.reset_batch_stats();
                                    ring.upload_2d(t_huge2, huge_row.data(), 0u, HUGE_BYTES, 2u, HUGE_BYTES, /*stride_data=*/0u);
                                    ring.finish();
                                    for (size_t row = 0u; row < 2u; ++row) {
                                        float r0v = 0.0f, rmv = 0.0f, rev = 0.0f;
                                        const size_t base_off = row * HUGE_BYTES;
                                        ggml_backend_tensor_get(t_huge2, &r0v, base_off, sizeof(float));
                                        ggml_backend_tensor_get(t_huge2, &rmv, base_off + HUGE_BYTES / 2u, sizeof(float));
                                        ggml_backend_tensor_get(t_huge2, &rev, base_off + HUGE_BYTES - sizeof(float), sizeof(float));
                                        GGML_ASSERT(r0v == 13.5f && rmv == -27.25f && rev == 54.75f);
                                    }
                                }
                            }
                        }

                        // 11c-3, 11c-5a, 11c-6: CPU unaligned dst_offset fallback, CPU overlapping upload_1d (>= 4 MiB), and fail-closed boundary checks
                        {
                            ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead() * 6u, nullptr, true }));
                            ggml_tensor * tcpu   = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 2u * 1024u * 1024u); // 8 MiB
                            ggml_tensor * tunall = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 16); // deliberately unallocated!
                            ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(tcpu) + 64u));
                            GGML_ASSERT(buf != nullptr);
                            ggml_backend_tensor_alloc(buf.get(), tcpu, ggml_backend_buffer_get_base(buf.get()));

                            llama_pinned_upload_ring ring;
                            // Unaligned dst_offset = 2 on F32 CPU tensor -> falls back safely to bounded staging
                            std::vector<uint8_t> pat(256u);
                            for (size_t i = 0u; i < pat.size(); ++i) {
                                pat[i] = (uint8_t) (i * 7u + 3u);
                            }
                            GGML_ASSERT(ring.upload_1d_tiled(tcpu, 2u, 64u, 4u,
                                    [&](uint8_t * dst, size_t r0, size_t rc) -> bool {
                                        std::memcpy(dst, pat.data() + r0 * 64u, rc * 64u);
                                        return true;
                                    }));
                            std::vector<uint8_t> got_unaligned(256u, 0u);
                            ggml_backend_tensor_get(tcpu, got_unaligned.data(), 2u, 256u);
                            GGML_ASSERT(got_unaligned == pat);

                            GGML_ASSERT(ring.upload_2d_tiled(tcpu, 2u, 32u, 4u, 64u,
                                    [&](uint8_t * dst, size_t ds, size_t r0, size_t rc) -> bool {
                                        GGML_ASSERT(ds >= 32u);
                                        for (size_t r = 0u; r < rc; ++r) {
                                            std::memcpy(dst + r * ds, pat.data() + (r0 + r) * 32u, 32u);
                                        }
                                        return true;
                                    }));
                            std::vector<uint8_t> got_2d_u(128u, 0u);
                            ggml_backend_tensor_get_2d(tcpu, got_2d_u.data(), 2u, 32u, 4u, 64u, 32u);
                            GGML_ASSERT(std::memcmp(got_2d_u.data(), pat.data(), 128u) == 0);

                            // Overlapping self-copy >= 4 MiB on CPU must safely memmove without corruption
                            const size_t copy_bytes = 6u * 1024u * 1024u;
                            auto * raw_cpu = static_cast<uint8_t *>(tcpu->data);
                            for (size_t i = 0u; i < copy_bytes + 128u; ++i) {
                                raw_cpu[i] = (uint8_t) ((i * 29u + 11u) & 0xFFu);
                            }
                            std::vector<uint8_t> exp_overlap(raw_cpu + 64u, raw_cpu + 64u + copy_bytes);
                            ring.upload_1d(tcpu, raw_cpu + 64u, 0u, copy_bytes);
                            GGML_ASSERT(std::memcmp(raw_cpu, exp_overlap.data(), copy_bytes) == 0);

                            // Overlapping CPU upload_2d in BOTH directions + intra-row + differing-stride + stride_data==0 broadcast!
                            {
                                constexpr size_t STR = 128u;
                                constexpr size_t RB  = 64u;
                                constexpr size_t NR  = 5u;
                                auto reset_rows = [&]() {
                                    for (size_t r = 0u; r < NR + 2u; ++r) {
                                        for (size_t c = 0u; c < STR; ++c) {
                                            raw_cpu[r * STR + c] = (uint8_t) (r * 31u + c + 1u);
                                        }
                                    }
                                };
                                // Downward inter-row shift: rows [0..3] -> rows [1..4] (must NOT corrupt into A,A,A,A!)
                                reset_rows();
                                std::vector<uint8_t> snap(raw_cpu, raw_cpu + (NR + 2u) * STR);
                                ring.upload_2d(tcpu, raw_cpu, STR, RB, 4u, STR, STR);
                                for (size_t r = 0u; r < 4u; ++r) {
                                    GGML_ASSERT(std::memcmp(raw_cpu + (r + 1u) * STR, snap.data() + r * STR, RB) == 0);
                                    GGML_ASSERT(std::memcmp(raw_cpu + (r + 1u) * STR + RB, snap.data() + (r + 1u) * STR + RB, STR - RB) == 0);
                                }
                                // Upward inter-row shift: rows [1..4] -> rows [0..3]
                                reset_rows();
                                snap.assign(raw_cpu, raw_cpu + (NR + 2u) * STR);
                                ring.upload_2d(tcpu, raw_cpu + STR, 0u, RB, 4u, STR, STR);
                                for (size_t r = 0u; r < 4u; ++r) {
                                    GGML_ASSERT(std::memcmp(raw_cpu + r * STR, snap.data() + (r + 1u) * STR, RB) == 0);
                                }
                                // Intra-row shift right (+8 bytes within each row)
                                reset_rows();
                                snap.assign(raw_cpu, raw_cpu + (NR + 2u) * STR);
                                ring.upload_2d(tcpu, raw_cpu, 8u, RB, 4u, STR, STR);
                                for (size_t r = 0u; r < 4u; ++r) {
                                    GGML_ASSERT(std::memcmp(raw_cpu + r * STR + 8u, snap.data() + r * STR, RB) == 0);
                                }
                                // Differing-stride overlap: stride_data=64, stride_tensor=128
                                reset_rows();
                                snap.assign(raw_cpu, raw_cpu + (NR + 2u) * STR);
                                ring.upload_2d(tcpu, raw_cpu + 16u, 0u, RB, 4u, STR, 64u);
                                for (size_t r = 0u; r < 4u; ++r) {
                                    GGML_ASSERT(std::memcmp(raw_cpu + r * STR, snap.data() + 16u + r * 64u, RB) == 0);
                                }
                                // Overlapping broadcast (stride_data == 0, src overlaps dst row 0!)
                                reset_rows();
                                snap.assign(raw_cpu, raw_cpu + (NR + 2u) * STR);
                                ring.upload_2d(tcpu, raw_cpu + 16u, 0u, RB, 4u, STR, 0u);
                                for (size_t r = 0u; r < 4u; ++r) {
                                    GGML_ASSERT(std::memcmp(raw_cpu + r * STR, snap.data() + 16u, RB) == 0);
                                }
                            }

                            // Raw upload_1d / upload_2d / upload_zeros invalid / wrapping bounds must safely no-op without touching tensor or stats
                            {
                                std::vector<uint8_t> distinct_src(256u, 0xDDu);
                                std::vector<uint8_t> before_all(raw_cpu, raw_cpu + ggml_nbytes(tcpu));
                                ring.reset_batch_stats();
                                ring.upload_1d(tcpu, distinct_src.data(), std::numeric_limits<size_t>::max(), 64u);
                                ring.upload_1d(tcpu, distinct_src.data(), ggml_nbytes(tcpu) - 4u, 8u);
                                ring.upload_1d(tcpu, nullptr, 0u, 64u);
                                ring.upload_2d(tcpu, distinct_src.data(), 0u, 64u, 2u, 32u, 64u);
                                ring.upload_2d(tcpu, distinct_src.data(), 0u, 64u, std::numeric_limits<size_t>::max(), 64u, 64u);
                                ring.upload_2d(tcpu, distinct_src.data(), 0u, 64u, 2u, 64u, std::numeric_limits<size_t>::max() - 64u); // src address wrap (P1-1)!
                                ring.upload_2d(tcpu, distinct_src.data(), ggml_nbytes(tcpu) - 32u, 64u, 2u, 64u, 64u);
                                ring.upload_zeros(tcpu, std::numeric_limits<size_t>::max(), 64u);
                                ring.upload_zeros(tunall, 0u, 16u);
                                GGML_ASSERT(ring.last_sync_transfer_count() == 0u);
                                GGML_ASSERT(ring.last_async_transfer_count() == 0u);
                                GGML_ASSERT(std::memcmp(raw_cpu, before_all.data(), before_all.size()) == 0);
                            }

                            // Fail-closed boundary / overflow / null checks
                            auto noop1 = [](uint8_t *, size_t, size_t) -> bool { return true; };
                            auto noop2 = [](uint8_t *, size_t, size_t, size_t) -> bool { return true; };
                            GGML_ASSERT(!ring.prepare_tiled_upload(nullptr, 64u, 1u));
                            GGML_ASSERT(!ring.prepare_tiled_upload(tunall, 64u, 1u));
                            GGML_ASSERT(!ring.prepare_tiled_upload(tcpu, 64u, std::numeric_limits<size_t>::max()));
                            GGML_ASSERT(!ring.upload_1d_tiled(nullptr, 0u, 64u, 1u, noop1));
                            GGML_ASSERT(!ring.upload_1d_tiled(tunall, 0u, 64u, 1u, noop1));
                            GGML_ASSERT(!ring.upload_1d_tiled(tcpu, 0u, 64u, 1u, nullptr));
                            GGML_ASSERT(!ring.upload_1d_tiled(tcpu, 0u, 64u, std::numeric_limits<size_t>::max(), noop1));
                            GGML_ASSERT(!ring.upload_1d_tiled(tcpu, ggml_nbytes(tcpu) + 4u, 4u, 1u, noop1));
                            GGML_ASSERT(!ring.upload_1d_tiled(tcpu, ggml_nbytes(tcpu) - 4u, 8u, 1u, noop1));
                            GGML_ASSERT(!ring.upload_2d_tiled(nullptr, 0u, 64u, 2u, 64u, noop2));
                            GGML_ASSERT(!ring.upload_2d_tiled(tunall, 0u, 64u, 2u, 64u, noop2));
                            GGML_ASSERT(!ring.upload_2d_tiled(tcpu, 0u, 64u, 2u, 64u, nullptr));
                            GGML_ASSERT(!ring.upload_2d_tiled(tcpu, 0u, 64u, 2u, 32u, noop2)); // stride_tensor < row_bytes
                            GGML_ASSERT(!ring.upload_2d_tiled(tcpu, 0u, 64u, std::numeric_limits<size_t>::max(), 64u, noop2));
                            GGML_ASSERT(!ring.upload_2d_tiled(tcpu, ggml_nbytes(tcpu) - 32u, 64u, 2u, 64u, noop2));
                        }
                    }

                    // 11e. Phase 1 attention reserve_sparse_kv_inject_scratch failure preserves existing hybrid state intact (P1-1)
                    {
                        std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
                        init_model(*m, 2);
                        m->hparams.n_embd = 8;
                        m->hparams.n_embd_head_k_full = 32;
                        m->hparams.n_embd_head_v_full = 32;
                        m->hparams.is_recr_impl[0] = 1;
                        m->hparams.is_recr_impl[1] = 0;
                        m->hparams.ssm_d_conv  = 4;
                        m->hparams.ssm_d_state = 8;
                        m->hparams.ssm_n_group = 2;
                        m->hparams.ssm_dt_rank = 4;
                        m->hparams.ssm_d_inner = 32;
                        m->hparams.indexer_head_size = 16;
                        m->hparams.indexer_kpool = 2;
                        m->hparams.indexer_kpool_row = 2;
                        m->hparams.indexer_kpool_by_order = true;
                        m->hparams.dsv4_hc_mult = 2;
                        m->hparams.ple_ngram_size = 2;
                        m->hparams.ple_conv_kernel = 3;
                        m->hparams.ple_n_heads = 4;
                        m->hparams.is_ple_impl.reset();
                        m->hparams.is_ple_impl.set(0);

                        llama_memory_hybrid_idx mem(
                                *m, false,
                                GGML_TYPE_F16, GGML_TYPE_F16, false, 32, 0, LLAMA_SWA_TYPE_NONE,
                                GGML_TYPE_F32, GGML_TYPE_F32, 2,
                                2, 0, false, false, true,
                                [&](int32_t il) { return !m->hparams.is_recr(il); },
                                [&](int32_t il) { return  m->hparams.is_recr(il); },
                                [&](int32_t il) { return !m->hparams.is_recr(il); });

                        const uint32_t n_tok = 4u, n_pool = 2u;
                        std::vector<float> k1(n_tok * 32u, 1.5f), v1(n_tok * 32u, -2.5f);
                        std::vector<float> r0(m->hparams.n_embd_r(), 0.25f);
                        std::vector<float> s0(m->hparams.n_embd_s(), -0.5f);
                        std::vector<float> p0(llama_model_ple_conv_state_size(m.get()), 0.75f);
                        std::vector<float> ring_k(64u * 16u, 0.125f), pool_k(n_pool * 16u, -0.25f);
                        std::vector<llama_token> toks = { 1, 2, 3, 4 };
                        llama_kv_layer_view kv_v = { 1, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                        llama_recurrent_layer_view rv = { 0, (uint32_t) r0.size(), (uint32_t) s0.size(), (uint32_t) p0.size(), r0.data(), s0.data(), p0.data() };
                        llama_idx_layer_view iv = { 1, 16, 2, n_pool, nullptr, ring_k.data(), pool_k.data() };
                        llama_hybrid_state_view st = { &kv_v, 1, &rv, 1, &iv, 1, toks.data(), n_tok };
                        GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st) == 0);

                        // Failing attention scratch reservation (unknown layer, invalid seq, overflowing geometry) must fail non-destructively
                        llama_kv_layer_view bad_layer = { 99, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                        GGML_ASSERT(mem.get_mem_attn()->reserve_sparse_kv_inject_scratch(0, n_tok, &bad_layer, 1) == -1);
                        GGML_ASSERT(mem.get_mem_attn()->reserve_sparse_kv_inject_scratch(-1, n_tok, &kv_v, 1) == -1);
                        GGML_ASSERT(mem.get_mem_attn()->reserve_sparse_kv_inject_scratch(0, 0, &kv_v, 1) == -1);

                        // Verify seq 0 remained completely intact across attention, recurrent, and indexer
                        std::vector<float> ek(n_tok * 32u), ev(n_tok * 32u), er(r0.size()), es(s0.size()), ep(p0.size()), erng(64u * 16u), epl(n_pool * 16u);
                        std::vector<llama_token> etok(n_tok, 0);
                        llama_kv_layer_mut_view ko = { 1, 1, 32, ek.data(), ev.data() };
                        llama_recurrent_layer_mut_view ro = { 0, (uint32_t) r0.size(), (uint32_t) s0.size(), (uint32_t) p0.size(), er.data(), es.data(), ep.data() };
                        llama_idx_layer_mut_view io = { 1, 16, 2, n_pool, nullptr, erng.data(), epl.data() };
                        llama_hybrid_state_mut_view out = { &ko, 1, &ro, 1, &io, 1, etok.data(), n_tok };
                        GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out) == 0);
                        GGML_ASSERT(ek == k1 && ev == v1 && er == r0 && es == s0 && ep == p0 && epl == pool_k && etok == toks);
                    }

                    // 11d. Large indexer (k_raw_f32 + pooled_f32 > 8 MiB single slot) GPU & CPU tiled upload parity in llama_memory_hybrid_idx
                    {
                        for (int use_gpu = 0; use_gpu <= (gpu_dev ? 1 : 0); ++use_gpu) {
                            const bool offload = (use_gpu == 1);
                            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
                            init_model(*m, 2);
                            m->hparams.n_embd = 8;
                            m->hparams.n_embd_head_k_full = 32;
                            m->hparams.n_embd_head_v_full = 32;
                            m->hparams.is_recr_impl[0] = 1;
                            m->hparams.is_recr_impl[1] = 0;
                            m->hparams.ssm_d_conv  = 4;
                            m->hparams.ssm_d_state = 8;
                            m->hparams.ssm_n_group = 2;
                            m->hparams.ssm_dt_rank = 4;
                            m->hparams.ssm_d_inner = 32;
                            m->hparams.indexer_head_size = 128;
                            m->hparams.indexer_kpool = 4;
                            m->hparams.indexer_kpool_row = 2;
                            m->hparams.indexer_kpool_by_order = true;
                            m->hparams.dsv4_hc_mult = 2;
                            m->hparams.ple_ngram_size = 2;
                            m->hparams.ple_conv_kernel = 3;
                            m->hparams.ple_n_heads = 4;
                            m->hparams.is_ple_impl.reset();
                            m->hparams.is_ple_impl.set(0);
                            if (offload) {
                                m->set_dev_layers_for_test(gpu_dev, 2);
                            }

                            const uint32_t n_tok  = 20480u; // 20480 * (2 * 128) * 2 B = 10 MiB (> 8 MiB single slot!)
                            const uint32_t n_pool = n_tok / 4u;
                            llama_memory_hybrid_idx mem(
                                    *m, false,
                                    GGML_TYPE_F16, GGML_TYPE_F16, offload, n_tok + 128u, 0, LLAMA_SWA_TYPE_NONE,
                                    GGML_TYPE_F32, GGML_TYPE_F32, 2,
                                    2, 0, false, false, true,
                                    [&](int32_t il) { return !m->hparams.is_recr(il); },
                                    [&](int32_t il) { return  m->hparams.is_recr(il); },
                                    [&](int32_t il) { return !m->hparams.is_recr(il); });

                            std::vector<float> k1((size_t) n_tok * 32u), v1((size_t) n_tok * 32u);
                            std::vector<float> r0(m->hparams.n_embd_r(), 0.25f);
                            std::vector<float> s0(m->hparams.n_embd_s(), -0.5f);
                            std::vector<float> p0(llama_model_ple_conv_state_size(m.get()), 0.75f);
                            std::vector<float> k_raw((size_t) n_tok * 128u);
                            std::vector<float> pool_k((size_t) n_pool * 128u);
                            std::vector<llama_token> toks(n_tok);
                            for (size_t i = 0u; i < k1.size(); ++i) {
                                k1[i] = (float) ((int32_t) (i % 19u) - 9) * 0.25f;
                                v1[i] = (float) ((int32_t) (i % 23u) - 11) * 0.25f;
                            }
                            for (size_t i = 0u; i < k_raw.size(); ++i) {
                                k_raw[i] = (float) ((int32_t) (i % 31u) - 15) * 0.125f;
                            }
                            for (size_t i = 0u; i < pool_k.size(); ++i) {
                                pool_k[i] = (float) ((int32_t) (i % 27u) - 13) * 0.125f;
                            }
                            for (uint32_t i = 0u; i < n_tok; ++i) {
                                toks[i] = (llama_token) (100u + (i % 1000u));
                            }

                            llama_kv_layer_view kv_v = { 1, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                            llama_recurrent_layer_view rv = { 0, (uint32_t) r0.size(), (uint32_t) s0.size(), (uint32_t) p0.size(), r0.data(), s0.data(), p0.data() };
                            llama_idx_layer_view iv = { 1, 128, 4, n_pool, k_raw.data(), nullptr, pool_k.data() };
                            llama_hybrid_state_view st = { &kv_v, 1, &rv, 1, &iv, 1, toks.data(), n_tok };
                            GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st) == 0);

                            std::vector<float> ek(k1.size()), ev(v1.size()), er(r0.size()), es(s0.size()), ep(p0.size());
                            std::vector<float> ek_raw(k_raw.size()), epool(pool_k.size());
                            std::vector<llama_token> etok(n_tok, 0);
                            llama_kv_layer_mut_view ko = { 1, 1, 32, ek.data(), ev.data() };
                            llama_recurrent_layer_mut_view ro = { 0, (uint32_t) r0.size(), (uint32_t) s0.size(), (uint32_t) p0.size(), er.data(), es.data(), ep.data() };
                            llama_idx_layer_mut_view io = { 1, 128, 4, n_pool, ek_raw.data(), nullptr, epool.data() };
                            llama_hybrid_state_mut_view out = { &ko, 1, &ro, 1, &io, 1, etok.data(), n_tok };
                            GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out) == 0);
                            GGML_ASSERT(ek == k1 && ev == v1 && er == r0 && es == s0 && ep == p0 && ek_raw == k_raw && epool == pool_k && etok == toks);
                        }
                    }
                }

                // 12. Byte-aware llama_pinned_download_ring parallel conversion scheduling & range-splitting (Issue #6)
                {
                    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
                    size_t avail_cpus = 1u;
                    GGML_ASSERT(llama_memory_parallel_for(
                            16u, 16u * 1024u * 1024u, 1u * 1024u * 1024u,
                            [](size_t) { return true; }, nullptr, 1u * 1024u * 1024u, &avail_cpus));

                    // 12a. Direct llama_pinned_download_ring byte-aware scheduling:
                    //      4x8 MiB (< 8 ops!), 1x16 MiB (single op!), small < 2 MiB (serial), and 2D partial patch
                    {
                        for (int use_gpu = 0; use_gpu <= (gpu_dev ? 1 : 0); ++use_gpu) {
                            const bool is_gpu = (use_gpu == 1);
                            ggml_backend_buffer_type_t buft = is_gpu
                                    ? ggml_backend_dev_buffer_type(gpu_dev)
                                    : ggml_backend_cpu_buffer_type();

                            // 12a-1: 4 x 8 MiB = 32 MiB (ops.size() == 4 < 8!) + 1 x 16 MiB (ops.size() == 1!)
                            {
                                constexpr size_t ROW_FLOATS  = 1024u;
                                constexpr size_t ROWS_8M     = 2048u; // 2048 * 4096 = 8 MiB
                                constexpr size_t ROWS_16M    = 4096u; // 4096 * 4096 = 16 MiB
                                constexpr size_t ROW_BYTES   = ROW_FLOATS * sizeof(float);

                                ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead() * 8u, nullptr, true }));
                                ggml_tensor * t4[4];
                                for (int k = 0; k < 4; ++k) {
                                    t4[k] = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, (int64_t) ROW_FLOATS, (int64_t) ROWS_8M);
                                }
                                ggml_tensor * t16 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, (int64_t) ROW_FLOATS, (int64_t) ROWS_16M);
                                ggml_tensor * tsm = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, (int64_t) ROW_FLOATS, 16); // 64 KiB
                                ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
                                GGML_ASSERT(buf != nullptr);

                                std::vector<std::vector<float>> ref4(4, std::vector<float>(ROW_FLOATS * ROWS_8M));
                                for (int k = 0; k < 4; ++k) {
                                    for (size_t r = 0u; r < ROWS_8M; ++r) {
                                        const float base = (float) (k * 10000u + r) * 0.125f;
                                        for (size_t c = 0u; c < ROW_FLOATS; ++c) {
                                            ref4[k][r * ROW_FLOATS + c] = base + (float) (c & 31u) * 0.0625f;
                                        }
                                    }
                                    ggml_backend_tensor_set(t4[k], ref4[k].data(), 0u, ref4[k].size() * sizeof(float));
                                }
                                std::vector<float> ref16(ROW_FLOATS * ROWS_16M);
                                for (size_t r = 0u; r < ROWS_16M; ++r) {
                                    const float base = (float) r * 0.25f - 500.0f;
                                    for (size_t c = 0u; c < ROW_FLOATS; ++c) {
                                        ref16[r * ROW_FLOATS + c] = base + (float) (c & 63u) * 0.03125f;
                                    }
                                }
                                ggml_backend_tensor_set(t16, ref16.data(), 0u, ref16.size() * sizeof(float));
                                std::vector<float> ref_sm(ROW_FLOATS * 16u, 3.25f);
                                ggml_backend_tensor_set(tsm, ref_sm.data(), 0u, ref_sm.size() * sizeof(float));

                                llama_pinned_download_ring dl;
                                const bool dl_pinned    = is_gpu && dl.has_pinned_buf_for(t4[0]);
                                const bool reserved_64m = dl_pinned && dl.reserve_for_tensor(t4[0], 64u * 1024u * 1024u);

                                // Legacy enqueue_1d with 4 x 8 MiB (< 8 ops!) on GPU must still run parallel (byte-aware)!
                                if (dl_pinned) {
                                    std::vector<std::vector<float>> out_leg(4, std::vector<float>(ROW_FLOATS * ROWS_8M, 0.0f));
                                    dl.reset_batch_stats();
                                    for (int k = 0; k < 4; ++k) {
                                        float * dst = out_leg[k].data();
                                        const size_t nbytes = ROWS_8M * ROW_BYTES;
                                        bool cb_err = false;
                                        GGML_ASSERT(dl.enqueue_1d(t4[k], 0u, nbytes,
                                                [dst, nbytes](const uint8_t * src) -> bool {
                                                    std::memcpy(dst, src, nbytes);
                                                    return true;
                                                }, &cb_err));
                                        GGML_ASSERT(!cb_err);
                                    }
                                    GGML_ASSERT(dl.finish());
                                    if (reserved_64m) {
                                        GGML_ASSERT(dl.last_sync_count() == 1u);
                                    } else {
                                        GGML_ASSERT(dl.last_sync_count() >= 1u);
                                    }
                                    GGML_ASSERT(dl.last_async_transfer_count() == 4u);
                                    if (avail_cpus >= 2u) {
                                        GGML_ASSERT(dl.last_flush_max_threads() >= 2u);
                                    } else {
                                        GGML_ASSERT(dl.last_flush_max_threads() == 1u);
                                    }
                                    for (int k = 0; k < 4; ++k) {
                                        GGML_ASSERT(out_leg[k] == ref4[k]);
                                    }
                                }

                                // Tiled download_1d_tiled with 4 x 8 MiB = 32 MiB -> splits into >= 32 slices across threads!
                                {
                                    std::vector<std::vector<float>> out4(4, std::vector<float>(ROW_FLOATS * ROWS_8M, 0.0f));
                                    dl.reset_batch_stats();
                                    for (int k = 0; k < 4; ++k) {
                                        float * dst = out4[k].data();
                                        GGML_ASSERT(dl.download_1d_tiled(
                                                t4[k], 0u, ROW_BYTES, ROWS_8M,
                                                [dst](const uint8_t * tile_src, size_t r0, size_t rc) -> bool {
                                                    std::memcpy(dst + r0 * ROW_FLOATS, tile_src, rc * ROW_BYTES);
                                                    return true;
                                                }));
                                    }
                                    GGML_ASSERT(dl.finish());
                                    if (dl_pinned) {
                                        if (reserved_64m) {
                                            GGML_ASSERT(dl.last_sync_count() == 1u);
                                        } else {
                                            GGML_ASSERT(dl.last_sync_count() >= 1u);
                                        }
                                        GGML_ASSERT(dl.last_async_transfer_count() == 4u);
                                        GGML_ASSERT(dl.last_sync_transfer_count() == 0u);
                                    } else {
                                        GGML_ASSERT(dl.last_sync_transfer_count() >= 4u);
                                    }
                                    if (avail_cpus >= 2u) {
                                        GGML_ASSERT(dl.last_flush_max_threads() >= 2u);
                                        GGML_ASSERT(dl.last_flush_slice_count() >= 32u);
                                    } else {
                                        GGML_ASSERT(dl.last_flush_max_threads() == 1u);
                                    }
                                    for (int k = 0; k < 4; ++k) {
                                        GGML_ASSERT(out4[k] == ref4[k]);
                                    }
                                }

                                // Single large 16 MiB op (ops.size() == 1!): must split into >= 16 slices & visit every row exactly once!
                                {
                                    std::vector<float> out16(ROW_FLOATS * ROWS_16M, 0.0f);
                                    std::vector<std::atomic<uint32_t>> row_visits(ROWS_16M);
                                    for (auto & v : row_visits) {
                                        v.store(0u, std::memory_order_relaxed);
                                    }
                                    dl.reset_batch_stats();
                                    GGML_ASSERT(dl.download_1d_tiled(
                                            t16, 0u, ROW_BYTES, ROWS_16M,
                                            [&](const uint8_t * tile_src, size_t r0, size_t rc) -> bool {
                                                for (size_t r = r0; r < r0 + rc; ++r) {
                                                    row_visits[r].fetch_add(1u, std::memory_order_relaxed);
                                                }
                                                std::memcpy(out16.data() + r0 * ROW_FLOATS, tile_src, rc * ROW_BYTES);
                                                return true;
                                            }));
                                    GGML_ASSERT(dl.finish());
                                    if (avail_cpus >= 2u) {
                                        GGML_ASSERT(dl.last_flush_max_threads() >= 2u);
                                        GGML_ASSERT(dl.last_flush_slice_count() >= 16u);
                                    } else {
                                        GGML_ASSERT(dl.last_flush_max_threads() == 1u);
                                    }
                                    for (size_t r = 0u; r < ROWS_16M; ++r) {
                                        GGML_ASSERT(row_visits[r].load(std::memory_order_relaxed) == 1u);
                                    }
                                    GGML_ASSERT(out16 == ref16);
                                }

                                // Small < 2 MiB payload must stay single-threaded (zero thread spawn overhead)
                                {
                                    std::vector<float> out_sm(ROW_FLOATS * 16u, 0.0f);
                                    dl.reset_batch_stats();
                                    GGML_ASSERT(dl.download_1d_tiled(
                                            tsm, 0u, ROW_BYTES, 16u,
                                            [&](const uint8_t * tile_src, size_t r0, size_t rc) -> bool {
                                                std::memcpy(out_sm.data() + r0 * ROW_FLOATS, tile_src, rc * ROW_BYTES);
                                                return true;
                                            }));
                                    GGML_ASSERT(dl.finish());
                                    GGML_ASSERT(dl.last_flush_max_threads() == 1u);
                                    GGML_ASSERT(out_sm == ref_sm);
                                }
                            }

                            // 12a-2: 2D tiled download (> 16 MiB partial 2D sub-rectangle with sentinel padding + n_copies==1 stride==0)
                            {
                                constexpr size_t W_COLS     = 1024u;
                                constexpr size_t H_ROWS     = 12288u; // 24 MiB F16 tensor
                                constexpr size_t COL_OFF    = 19u;
                                constexpr size_t PATCH_COLS = 700u;   // 1400 B * 12288 = 16.4 MiB
                                constexpr size_t ROW_BYTES  = PATCH_COLS * sizeof(ggml_fp16_t);
                                constexpr size_t STRIDE_T   = W_COLS * sizeof(ggml_fp16_t);
                                const ggml_fp16_t sentinel  = ggml_fp32_to_fp16(-99.0f);

                                ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead() * 4u, nullptr, true }));
                                ggml_tensor * t2d = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, (int64_t) W_COLS, (int64_t) H_ROWS);
                                ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
                                GGML_ASSERT(buf != nullptr);

                                std::vector<ggml_fp16_t> full_data(W_COLS * H_ROWS, sentinel);
                                std::vector<ggml_fp16_t> exp_patch(PATCH_COLS * H_ROWS);
                                for (size_t r = 0u; r < H_ROWS; ++r) {
                                    const ggml_fp16_t val = ggml_fp32_to_fp16((float) (r % 241u) * 0.125f - 12.0f);
                                    for (size_t c = 0u; c < PATCH_COLS; ++c) {
                                        full_data[r * W_COLS + COL_OFF + c] = val;
                                        exp_patch[r * PATCH_COLS + c]       = val;
                                    }
                                }
                                ggml_backend_tensor_set(t2d, full_data.data(), 0u, full_data.size() * sizeof(ggml_fp16_t));

                                llama_pinned_download_ring dl;
                                const bool dl_pinned = is_gpu && dl.has_pinned_buf_for(t2d);
                                if (dl_pinned) {
                                    dl.reserve_for_tensor(t2d, 32u * 1024u * 1024u);
                                }
                                std::vector<ggml_fp16_t> got_patch(PATCH_COLS * H_ROWS, 0u);
                                dl.reset_batch_stats();
                                GGML_ASSERT(dl.download_2d_tiled(
                                        t2d, COL_OFF * sizeof(ggml_fp16_t), ROW_BYTES, H_ROWS, STRIDE_T,
                                        [&](const uint8_t * tile_src, size_t src_stride, size_t r0, size_t rc) -> bool {
                                            GGML_ASSERT(src_stride >= ROW_BYTES);
                                            for (size_t r = 0u; r < rc; ++r) {
                                                std::memcpy(got_patch.data() + (r0 + r) * PATCH_COLS, tile_src + r * src_stride, ROW_BYTES);
                                            }
                                            return true;
                                        }));
                                GGML_ASSERT(dl.finish());
                                if (avail_cpus >= 2u) {
                                    GGML_ASSERT(dl.last_flush_max_threads() >= 2u);
                                    GGML_ASSERT(dl.last_flush_slice_count() >= 16u);
                                } else {
                                    GGML_ASSERT(dl.last_flush_max_threads() == 1u);
                                }
                                GGML_ASSERT(got_patch == exp_patch);

                                // n_copies == 1 with stride_tensor == 0 must preserve src_stride >= row_bytes invariant
                                std::vector<ggml_fp16_t> row0(PATCH_COLS, 0u);
                                dl.reset_batch_stats();
                                GGML_ASSERT(dl.download_2d_tiled(
                                        t2d, COL_OFF * sizeof(ggml_fp16_t), ROW_BYTES, 1u, 0u,
                                        [&](const uint8_t * tile_src, size_t src_stride, size_t r0, size_t rc) -> bool {
                                            GGML_ASSERT(r0 == 0u && rc == 1u && src_stride >= ROW_BYTES);
                                            std::memcpy(row0.data(), tile_src, ROW_BYTES);
                                            return true;
                                        }));
                                GGML_ASSERT(dl.finish());
                                GGML_ASSERT(std::memcmp(row0.data(), exp_patch.data(), ROW_BYTES) == 0);
                            }

                            // 12a-3: Fragmented 2,048-op queue across 2 consecutive flushes (geometric growth + reusable capacity) & has_unconfirmed_dma
                            {
                                constexpr size_t N_OPS      = 2048u;
                                constexpr size_t ROW_FLOATS = 512u; // 2048 B/op * 2048 ops = 4 MiB (>= 2 MiB parallel threshold!)
                                constexpr size_t ROW_BYTES  = ROW_FLOATS * sizeof(float);
                                ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead() * 4u, nullptr, true }));
                                ggml_tensor * tf = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, (int64_t) ROW_FLOATS, (int64_t) N_OPS);
                                ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
                                GGML_ASSERT(buf != nullptr);

                                std::vector<float> ref_f(N_OPS * ROW_FLOATS);
                                for (size_t i = 0u; i < ref_f.size(); ++i) {
                                    ref_f[i] = (float) ((int32_t) (i % 131u) - 65) * 0.25f;
                                }
                                ggml_backend_tensor_set(tf, ref_f.data(), 0u, ref_f.size() * sizeof(float));

                                llama_pinned_download_ring dl;
                                const bool dl_pinned = is_gpu && dl.has_pinned_buf_for(tf);
                                GGML_ASSERT(!dl.has_unconfirmed_dma());

                                for (int round = 0; round < 2; ++round) {
                                    std::vector<float> out_f(N_OPS * ROW_FLOATS, 0.0f);
                                    dl.reset_batch_stats();
                                    for (size_t op = 0u; op < N_OPS; ++op) {
                                        float * dst = out_f.data() + op * ROW_FLOATS;
                                        GGML_ASSERT(dl.download_1d_tiled(
                                                tf, op * ROW_BYTES, ROW_BYTES, 1u,
                                                [dst](const uint8_t * s, size_t r0, size_t rc) -> bool {
                                                    GGML_ASSERT(r0 == 0u && rc == 1u);
                                                    std::memcpy(dst, s, ROW_BYTES);
                                                    return true;
                                                }));
                                    }
                                    if (dl_pinned) {
                                        GGML_ASSERT(dl.has_unconfirmed_dma());
                                    }
                                    GGML_ASSERT(dl.finish());
                                    GGML_ASSERT(!dl.has_unconfirmed_dma());
                                    if (dl_pinned) {
                                        GGML_ASSERT(dl.last_async_transfer_count() == N_OPS);
                                        if (avail_cpus >= 2u) {
                                            GGML_ASSERT(dl.last_flush_max_threads() >= 2u);
                                        }
                                    }
                                    GGML_ASSERT(out_f == ref_f);
                                }

                                // Verify abort_and_sync clears has_unconfirmed_dma cleanly
                                if (dl_pinned) {
                                    GGML_ASSERT(dl.download_1d_tiled(
                                            tf, 0u, ROW_BYTES, 1u,
                                            [](const uint8_t *, size_t, size_t) -> bool { return true; }));
                                    GGML_ASSERT(dl.has_unconfirmed_dma());
                                    dl.abort_and_sync();
                                    GGML_ASSERT(!dl.has_unconfirmed_dma());
                                }
                            }
                        }
                    }

                    // Independent Q8_0 reference roundtrip helper (matches ggml_type_traits::from_float_ref + to_float)
                    auto q8_0_ref_roundtrip = [](const std::vector<float> & src) -> std::vector<float> {
                        const auto * traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
                        GGML_ASSERT(traits && traits->from_float_ref && traits->to_float && traits->blck_size > 0);
                        GGML_ASSERT((src.size() % (size_t) traits->blck_size) == 0u);
                        std::vector<uint8_t> qbuf(ggml_row_size(GGML_TYPE_Q8_0, (int64_t) src.size()));
                        std::vector<float>   out(src.size(), 0.0f);
                        traits->from_float_ref(src.data(), qbuf.data(), (int64_t) src.size());
                        traits->to_float(qbuf.data(), out.data(), (int64_t) src.size());
                        return out;
                    };

                    // 12b. End-to-end KV extraction parity & parallel scheduling (4 ops < 8 across F16/BF16/Q8_0, v_trans=false/true, fragmented, odd dims)
                    {
                        struct dl_kv_cfg {
                            ggml_type type;
                            bool      v_trans;
                            bool      fragmented;
                        };
                        const dl_kv_cfg cfgs[] = {
                            { GGML_TYPE_F16,  false, false }, // 4 x 8 MiB = 32 MiB (< 8 ops!)
                            { GGML_TYPE_F16,  true,  false }, // 2 x 8 MiB K + 2 x 8 MiB transposed V
                            { GGML_TYPE_BF16, true,  true  }, // Fragmented transposed BF16
                            { GGML_TYPE_Q8_0, false, false }, // Quantized Q8_0 parallel extraction (~4.45 MiB/plane)
                        };
                        const uint32_t n_layers   = 2u;
                        const uint32_t n_kv_heads = 4u;
                        const uint32_t head_dim   = 64u;
                        const uint32_t n_embd_gqa = n_kv_heads * head_dim; // 256
                        const uint32_t n_tok      = 16384u; // 8 MiB/plane for F16/BF16

                        const size_t elems = (size_t) n_tok * n_embd_gqa;
                        std::vector<std::vector<float>> ks(n_layers, std::vector<float>(elems));
                        std::vector<std::vector<float>> vs(n_layers, std::vector<float>(elems));
                        for (uint32_t il = 0u; il < n_layers; ++il) {
                            for (size_t i = 0u; i < elems; ++i) {
                                // Exact F16 & BF16 representable dyadic fractions in [-3.5, 3.5]
                                const int32_t qk = (int32_t) ((i * 137u + il * 29u) % 29u) - 14;
                                const int32_t qv = (int32_t) ((i * 173u + il * 41u) % 29u) - 14;
                                ks[il][i] = (float) qk * 0.25f;
                                vs[il][i] = (float) qv * 0.25f;
                            }
                        }

                        for (const auto & cfg : cfgs) {
                            std::vector<std::vector<float>> cpu_k(n_layers, std::vector<float>(elems, 0.0f));
                            std::vector<std::vector<float>> cpu_v(n_layers, std::vector<float>(elems, 0.0f));

                            for (int use_gpu = 0; use_gpu <= (gpu_dev ? 1 : 0); ++use_gpu) {
                                const bool offload = (use_gpu == 1);
                                std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
                                init_model(*m, n_layers);
                                m->hparams.n_head_arr.fill(4);
                                m->hparams.n_head_kv_arr.fill(n_kv_heads);
                                m->hparams.n_embd_head_k_full = head_dim;
                                m->hparams.n_embd_head_v_full = head_dim;
                                m->attn_rot = false;
                                if (offload) {
                                    m->set_dev_layers_for_test(gpu_dev, n_layers);
                                }

                                llama_kv_cache kv(*m, false, m->hparams, cfg.type, cfg.type,
                                        cfg.v_trans, offload, true, n_tok + 2048u, 4, 0,
                                        LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
                                if (cfg.fragmented) {
                                    const uint32_t hole_a = n_tok / 2u;
                                    const uint32_t pin_b  = 64u;
                                    std::vector<float> tmp_a((size_t) hole_a * n_embd_gqa, 0.5f);
                                    std::vector<float> tmp_b((size_t) pin_b  * n_embd_gqa, -0.5f);
                                    std::vector<llama_kv_layer_view> lva(n_layers), lvb(n_layers);
                                    for (uint32_t il = 0u; il < n_layers; ++il) {
                                        lva[il] = { il, n_kv_heads, head_dim, tmp_a.data(), tmp_a.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                                        lvb[il] = { il, n_kv_heads, head_dim, tmp_b.data(), tmp_b.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                                    }
                                    GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, hole_a, lva.data(), n_layers) == 0);
                                    GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 2, 0, pin_b,  lvb.data(), n_layers) == 0);
                                    GGML_ASSERT(kv.seq_rm(0, -1, -1));
                                }

                                std::vector<llama_kv_layer_view> lvs(n_layers);
                                for (uint32_t il = 0u; il < n_layers; ++il) {
                                    lvs[il] = { il, n_kv_heads, head_dim, ks[il].data(), vs[il].data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                                }
                                GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 1, 3, n_tok, lvs.data(), n_layers) == 0);

                                std::vector<std::vector<float>> ek(n_layers, std::vector<float>(elems, 0.0f));
                                std::vector<std::vector<float>> ev(n_layers, std::vector<float>(elems, 0.0f));
                                std::vector<llama_kv_layer_mut_view> mvs(n_layers);
                                for (uint32_t il = 0u; il < n_layers; ++il) {
                                    mvs[il] = { il, n_kv_heads, head_dim, ek[il].data(), ev[il].data() };
                                }
                                GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv, 1, 3, n_tok, mvs.data(), n_layers) == 0);

                                if (avail_cpus >= 2u) {
                                    GGML_ASSERT(kv.last_sparse_download_max_threads() >= 2u);
                                    GGML_ASSERT(kv.last_sparse_download_slice_count() > 4u);
                                } else {
                                    GGML_ASSERT(kv.last_sparse_download_max_threads() == 1u);
                                }
                                if (offload && kv.has_sparse_download_pinned_buf(0u, 1)) {
                                    const size_t expected_total = 2u * n_layers * (size_t) n_tok * ggml_row_size(cfg.type, n_embd_gqa);
                                    if (kv.sparse_download_buf_capacity(0u, 1) >= expected_total) {
                                        GGML_ASSERT(kv.last_sparse_download_sync_count() == 1u);
                                    } else {
                                        GGML_ASSERT(kv.last_sparse_download_sync_count() >= 1u);
                                    }
                                    GGML_ASSERT(kv.last_sparse_download_sync_transfer_count() == 0u);
                                    GGML_ASSERT(kv.last_sparse_download_async_transfer_count() >= 4u);
                                } else if (!offload) {
                                    GGML_ASSERT(kv.last_sparse_download_sync_transfer_count() >= 4u);
                                }

                                if (!offload) {
                                    cpu_k = ek;
                                    cpu_v = ev;
                                    if (!ggml_is_quantized(cfg.type)) {
                                        for (uint32_t il = 0u; il < n_layers; ++il) {
                                            GGML_ASSERT(ek[il] == ks[il] && ev[il] == vs[il]);
                                        }
                                    } else {
                                        // Independent Q8_0 dequantization reference on CPU (bit-exact!)
                                        GGML_ASSERT(cfg.type == GGML_TYPE_Q8_0);
                                        for (uint32_t il = 0u; il < n_layers; ++il) {
                                            const auto exp_k = q8_0_ref_roundtrip(ks[il]);
                                            const auto exp_v = q8_0_ref_roundtrip(vs[il]);
                                            GGML_ASSERT(std::memcmp(ek[il].data(), exp_k.data(), elems * sizeof(float)) == 0);
                                            GGML_ASSERT(std::memcmp(ev[il].data(), exp_v.data(), elems * sizeof(float)) == 0);
                                        }
                                    }
                                } else {
                                    // GPU extraction must be 100% bit-exact identical to CPU extraction!
                                    for (uint32_t il = 0u; il < n_layers; ++il) {
                                        GGML_ASSERT(std::memcmp(ek[il].data(), cpu_k[il].data(), elems * sizeof(float)) == 0);
                                        GGML_ASSERT(std::memcmp(ev[il].data(), cpu_v[il].data(), elems * sizeof(float)) == 0);
                                    }
                                }
                            }
                        }

                        // 12b-odd: Odd v_trans dimensions (n_embd_gqa = 3*45 = 135, n_tok = 16397) with partial 32x32 tiles & uneven slicing
                        {
                            struct odd_vt_cfg {
                                ggml_type type;
                                bool      fragmented;
                            };
                            const odd_vt_cfg odd_cfgs[] = {
                                { GGML_TYPE_F16,  false },
                                { GGML_TYPE_BF16, true  },
                            };
                            const uint32_t odd_layers = 2u;
                            const uint32_t odd_heads  = 3u;
                            const uint32_t odd_hdim   = 45u;
                            const uint32_t odd_gqa    = odd_heads * odd_hdim; // 135 (not a multiple of 32!)
                            const uint32_t odd_ntok   = 16397u;               // not a multiple of 32! (~4.22 MiB/plane)
                            const size_t   odd_elems  = (size_t) odd_ntok * odd_gqa;

                            std::vector<std::vector<float>> oks(odd_layers, std::vector<float>(odd_elems));
                            std::vector<std::vector<float>> ovs(odd_layers, std::vector<float>(odd_elems));
                            for (uint32_t il = 0u; il < odd_layers; ++il) {
                                for (size_t i = 0u; i < odd_elems; ++i) {
                                    oks[il][i] = (float) ((int32_t) ((i * 97u + il * 17u) % 29u) - 14) * 0.25f;
                                    ovs[il][i] = (float) ((int32_t) ((i * 113u + il * 31u) % 29u) - 14) * 0.25f;
                                }
                            }

                            for (const auto & ocfg : odd_cfgs) {
                                std::vector<std::vector<float>> ref_ok, ref_ov;
                                for (int use_gpu = 0; use_gpu <= (gpu_dev ? 1 : 0); ++use_gpu) {
                                    const bool offload = (use_gpu == 1);
                                    std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
                                    init_model(*m, odd_layers);
                                    m->hparams.n_head_arr.fill(odd_heads);
                                    m->hparams.n_head_kv_arr.fill(odd_heads);
                                    m->hparams.n_embd_head_k_full = odd_hdim;
                                    m->hparams.n_embd_head_v_full = odd_hdim;
                                    m->attn_rot = false;
                                    if (offload) {
                                        m->set_dev_layers_for_test(gpu_dev, odd_layers);
                                    }

                                    llama_kv_cache kv(*m, false, m->hparams, ocfg.type, ocfg.type,
                                            /*v_trans=*/true, offload, true, odd_ntok + 2048u, 4, 0,
                                            LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
                                    if (ocfg.fragmented) {
                                        const uint32_t hole_a = 7003u; // odd hole length -> partial 32x32 tiles in both runs!
                                        const uint32_t pin_b  = 37u;
                                        std::vector<float> tmp_a((size_t) hole_a * odd_gqa, 0.5f);
                                        std::vector<float> tmp_b((size_t) pin_b  * odd_gqa, -0.5f);
                                        std::vector<llama_kv_layer_view> lva(odd_layers), lvb(odd_layers);
                                        for (uint32_t il = 0u; il < odd_layers; ++il) {
                                            lva[il] = { il, odd_heads, odd_hdim, tmp_a.data(), tmp_a.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                                            lvb[il] = { il, odd_heads, odd_hdim, tmp_b.data(), tmp_b.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                                        }
                                        GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, hole_a, lva.data(), odd_layers) == 0);
                                        GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 2, 0, pin_b,  lvb.data(), odd_layers) == 0);
                                        GGML_ASSERT(kv.seq_rm(0, -1, -1));
                                    }

                                    std::vector<llama_kv_layer_view> lvs(odd_layers);
                                    for (uint32_t il = 0u; il < odd_layers; ++il) {
                                        lvs[il] = { il, odd_heads, odd_hdim, oks[il].data(), ovs[il].data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                                    }
                                    GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 1, 5, odd_ntok, lvs.data(), odd_layers) == 0);

                                    std::vector<std::vector<float>> ek(odd_layers, std::vector<float>(odd_elems, 0.0f));
                                    std::vector<std::vector<float>> ev(odd_layers, std::vector<float>(odd_elems, 0.0f));
                                    std::vector<llama_kv_layer_mut_view> mvs(odd_layers);
                                    for (uint32_t il = 0u; il < odd_layers; ++il) {
                                        mvs[il] = { il, odd_heads, odd_hdim, ek[il].data(), ev[il].data() };
                                    }
                                    GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv, 1, 5, odd_ntok, mvs.data(), odd_layers) == 0);

                                    if (avail_cpus >= 2u) {
                                        GGML_ASSERT(kv.last_sparse_download_max_threads() >= 2u);
                                        GGML_ASSERT(kv.last_sparse_download_slice_count() > 4u);
                                    }
                                    for (uint32_t il = 0u; il < odd_layers; ++il) {
                                        GGML_ASSERT(ek[il] == oks[il] && ev[il] == ovs[il]);
                                    }
                                    if (!offload) {
                                        ref_ok = ek;
                                        ref_ov = ev;
                                    } else {
                                        for (uint32_t il = 0u; il < odd_layers; ++il) {
                                            GGML_ASSERT(std::memcmp(ek[il].data(), ref_ok[il].data(), odd_elems * sizeof(float)) == 0);
                                            GGML_ASSERT(std::memcmp(ev[il].data(), ref_ov[il].data(), odd_elems * sizeof(float)) == 0);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // 12c. Large hybrid_idx (indexer k_raw + ring + pooled AND selective ring/pooled + large F32/Q8_0 recurrent s_l) extraction parity
                    {
                        for (ggml_type st_type : { GGML_TYPE_F32, GGML_TYPE_Q8_0 }) {
                            std::vector<float> ref_k, ref_v, ref_r, ref_s, ref_p, ref_kraw, ref_ring, ref_pool;
                            for (int use_gpu = 0; use_gpu <= (gpu_dev ? 1 : 0); ++use_gpu) {
                                const bool offload = (use_gpu == 1);
                                std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
                                init_model(*m, 2);
                                m->hparams.n_embd = 8;
                                m->hparams.n_embd_head_k_full = 32;
                                m->hparams.n_embd_head_v_full = 32;
                                m->hparams.is_recr_impl[0] = 1;
                                m->hparams.is_recr_impl[1] = 0;
                                m->hparams.ssm_d_conv  = 4;
                                m->hparams.ssm_d_state = 512;
                                m->hparams.ssm_n_group = 4;
                                m->hparams.ssm_dt_rank = 4;
                                m->hparams.ssm_d_inner = 4096; // s_elems = 2,097,152 -> 8 MiB F32 / 2.125 MiB Q8_0 (>= 2 MiB parallel threshold!)
                                m->hparams.indexer_head_size = 128;
                                m->hparams.indexer_kpool = 4;
                                m->hparams.indexer_kpool_row = 2;
                                m->hparams.indexer_kpool_by_order = true;
                                m->hparams.dsv4_hc_mult = 2;
                                m->hparams.ple_ngram_size = 2;
                                m->hparams.ple_conv_kernel = 3;
                                m->hparams.ple_n_heads = 4;
                                m->hparams.is_ple_impl.reset();
                                m->hparams.is_ple_impl.set(0);
                                m->attn_rot = false;
                                if (offload) {
                                    m->set_dev_layers_for_test(gpu_dev, 2);
                                }

                                const uint32_t n_tok  = 8192u; // 4 MiB indexer plane
                                const uint32_t n_pool = n_tok / 4u;
                                llama_memory_hybrid_idx mem(
                                        *m, false,
                                        GGML_TYPE_F16, GGML_TYPE_F16, offload, n_tok + 128u, 0, LLAMA_SWA_TYPE_NONE,
                                        GGML_TYPE_F32, st_type, 2,
                                        2, 0, false, false, true,
                                        [&](int32_t il) { return !m->hparams.is_recr(il); },
                                        [&](int32_t il) { return  m->hparams.is_recr(il); },
                                        [&](int32_t il) { return !m->hparams.is_recr(il); });

                                std::vector<float> k1((size_t) n_tok * 32u), v1((size_t) n_tok * 32u);
                                std::vector<float> r0(m->hparams.n_embd_r()), s0(m->hparams.n_embd_s()), p0(llama_model_ple_conv_state_size(m.get()));
                                std::vector<float> k_raw((size_t) n_tok * 128u), pool_k((size_t) n_pool * 128u);
                                std::vector<llama_token> toks(n_tok);
                                for (size_t i = 0u; i < k1.size(); ++i) {
                                    k1[i] = (float) ((int32_t) (i % 19u) - 9) * 0.25f;
                                    v1[i] = (float) ((int32_t) (i % 23u) - 11) * 0.25f;
                                }
                                for (size_t i = 0u; i < r0.size(); ++i) { r0[i] = (float) ((int32_t) (i % 17u) - 8) * 0.125f; }
                                for (size_t i = 0u; i < s0.size(); ++i) { s0[i] = (float) ((int32_t) (i % 29u) - 14) * 0.125f; }
                                for (size_t i = 0u; i < p0.size(); ++i) { p0[i] = (float) ((int32_t) (i % 13u) - 6) * 0.25f; }
                                for (size_t i = 0u; i < k_raw.size(); ++i) { k_raw[i] = (float) ((int32_t) (i % 31u) - 15) * 0.125f; }
                                for (size_t i = 0u; i < pool_k.size(); ++i) { pool_k[i] = (float) ((int32_t) (i % 27u) - 13) * 0.125f; }
                                for (uint32_t i = 0u; i < n_tok; ++i) { toks[i] = (llama_token) (10u + (i % 500u)); }

                                llama_kv_layer_view kv_v = { 1, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                                llama_recurrent_layer_view rv = { 0, (uint32_t) r0.size(), (uint32_t) s0.size(), (uint32_t) p0.size(), r0.data(), s0.data(), p0.data() };
                                llama_idx_layer_view iv = { 1, 128, 4, n_pool, k_raw.data(), nullptr, pool_k.data() };
                                llama_hybrid_state_view st = { &kv_v, 1, &rv, 1, &iv, 1, toks.data(), n_tok };
                                GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st) == 0);

                                // Full extraction (k_raw + ring + pooled + recurrent)
                                std::vector<float> ek(k1.size()), ev(v1.size()), er(r0.size()), es(s0.size()), ep(p0.size());
                                std::vector<float> ek_raw(k_raw.size()), ering(64u * 128u), epool(pool_k.size());
                                std::vector<llama_token> etok(n_tok, 0);
                                llama_kv_layer_mut_view ko = { 1, 1, 32, ek.data(), ev.data() };
                                llama_recurrent_layer_mut_view ro = { 0, (uint32_t) r0.size(), (uint32_t) s0.size(), (uint32_t) p0.size(), er.data(), es.data(), ep.data() };
                                llama_idx_layer_mut_view io = { 1, 128, 4, n_pool, ek_raw.data(), ering.data(), epool.data() };
                                llama_hybrid_state_mut_view out = { &ko, 1, &ro, 1, &io, 1, etok.data(), n_tok };
                                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out) == 0);
                                GGML_ASSERT(ek == k1 && ev == v1 && er == r0 && ep == p0 && ek_raw == k_raw && epool == pool_k && etok == toks);
                                if (st_type == GGML_TYPE_F32) {
                                    GGML_ASSERT(es == s0);
                                } else {
                                    GGML_ASSERT(st_type == GGML_TYPE_Q8_0);
                                    const auto exp_s = q8_0_ref_roundtrip(s0);
                                    GGML_ASSERT(std::memcmp(es.data(), exp_s.data(), es.size() * sizeof(float)) == 0);
                                }

                                // Selective 2D extraction (k_raw == nullptr -> strided ring + pooled!)
                                std::vector<float> ering2(64u * 128u, 0.0f), epool2(pool_k.size(), 0.0f);
                                llama_idx_layer_mut_view io2 = { 1, 128, 4, n_pool, nullptr, ering2.data(), epool2.data() };
                                llama_hybrid_state_mut_view out2 = { nullptr, 0, nullptr, 0, &io2, 1, nullptr, 0 };
                                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out2) == 0);
                                GGML_ASSERT(ering2 == ering && epool2 == epool);

                                if (!offload) {
                                    ref_k = ek; ref_v = ev; ref_r = er; ref_s = es; ref_p = ep;
                                    ref_kraw = ek_raw; ref_ring = ering; ref_pool = epool;
                                } else {
                                    GGML_ASSERT(ek == ref_k && ev == ref_v && er == ref_r && ep == ref_p);
                                    GGML_ASSERT(std::memcmp(es.data(), ref_s.data(), es.size() * sizeof(float)) == 0);
                                    GGML_ASSERT(ek_raw == ref_kraw && ering == ref_ring && epool == ref_pool);
                                }
                            }
                        }

                        // Direct Q8_0 >= 2 MiB block-unit download_1d_tiled verification (confirms multi-slice parallel Q8_0 decoding on CPU & GPU)
                        {
                            constexpr size_t Q8_ELEMS = 2097152u; // 65,536 Q8_0 blocks * 34 B = 2.125 MiB >= 2 MiB
                            const auto * traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
                            const size_t blck   = (size_t) traits->blck_size;
                            const size_t ubytes = ggml_type_size(GGML_TYPE_Q8_0);
                            const size_t nunits = Q8_ELEMS / blck;

                            std::vector<float> qsrc(Q8_ELEMS);
                            for (size_t i = 0u; i < Q8_ELEMS; ++i) {
                                qsrc[i] = (float) ((int32_t) (i % 41u) - 20) * 0.125f;
                            }
                            std::vector<uint8_t> qenc(nunits * ubytes);
                            traits->from_float_ref(qsrc.data(), qenc.data(), (int64_t) Q8_ELEMS);
                            const auto qexp = q8_0_ref_roundtrip(qsrc);

                            for (int use_gpu = 0; use_gpu <= (gpu_dev ? 1 : 0); ++use_gpu) {
                                ggml_backend_buffer_type_t buft = (use_gpu == 1)
                                        ? ggml_backend_dev_buffer_type(gpu_dev)
                                        : ggml_backend_cpu_buffer_type();
                                ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead() * 4u, nullptr, true }));
                                ggml_tensor * tq = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_Q8_0, (int64_t) Q8_ELEMS);
                                ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
                                GGML_ASSERT(buf != nullptr);
                                ggml_backend_tensor_set(tq, qenc.data(), 0u, qenc.size());

                                llama_pinned_download_ring dl;
                                std::vector<float> qgot(Q8_ELEMS, 0.0f);
                                dl.reset_batch_stats();
                                GGML_ASSERT(dl.download_1d_tiled(tq, 0u, ubytes, nunits,
                                        [&](const uint8_t * tile_src, size_t u0, size_t uc) -> bool {
                                            traits->to_float(tile_src, qgot.data() + u0 * blck, (int64_t) (uc * blck));
                                            return true;
                                        }));
                                GGML_ASSERT(dl.finish());
                                if (avail_cpus >= 2u) {
                                    GGML_ASSERT(dl.last_flush_max_threads() >= 2u);
                                    GGML_ASSERT(dl.last_flush_slice_count() >= 2u);
                                }
                                GGML_ASSERT(std::memcmp(qgot.data(), qexp.data(), Q8_ELEMS * sizeof(float)) == 0);
                            }
                        }
                    }

                    // 12d. Error/exception propagation, re-entrancy rejection, unaligned CPU fallback, oversized > MAX_BUF_BYTES fallback, and fail-closed bounds
                    {
                        for (int use_gpu = 0; use_gpu <= (gpu_dev ? 1 : 0); ++use_gpu) {
                            const bool is_gpu = (use_gpu == 1);
                            ggml_backend_buffer_type_t buft = is_gpu
                                    ? ggml_backend_dev_buffer_type(gpu_dev)
                                    : ggml_backend_cpu_buffer_type();

                            // 12d-1 & 12d-2: Callback false, exception, auto-flush out_callback_error, re-entrancy rejection, and clean ring reuse
                            {
                                constexpr size_t ROW_FLOATS = 1024u;
                                constexpr size_t N_ROWS     = 3072u; // 12 MiB
                                constexpr size_t ROW_BYTES  = ROW_FLOATS * sizeof(float);
                                ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead() * 4u, nullptr, true }));
                                ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, (int64_t) ROW_FLOATS, (int64_t) N_ROWS);
                                ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
                                GGML_ASSERT(buf != nullptr);

                                std::vector<float> src_data(ROW_FLOATS * N_ROWS);
                                for (size_t i = 0u; i < src_data.size(); ++i) {
                                    src_data[i] = (float) (i % 1021u) * 0.5f;
                                }
                                ggml_backend_tensor_set(t, src_data.data(), 0u, src_data.size() * sizeof(float));

                                llama_pinned_download_ring dl;
                                const bool dl_pinned = is_gpu && dl.has_pinned_buf_for(t);

                                // Returning false inside download_1d_tiled must fail cleanly (inline on CPU, on finish() on GPU)
                                {
                                    const bool enq = dl.download_1d_tiled(t, 0u, ROW_BYTES, N_ROWS,
                                            [](const uint8_t *, size_t r0, size_t rc) -> bool {
                                                return !(r0 <= 1024u && 1024u < r0 + rc);
                                            });
                                    const bool fin = dl.finish();
                                    if (dl_pinned) {
                                        GGML_ASSERT(enq && !fin);
                                    } else {
                                        GGML_ASSERT(!enq && fin);
                                    }
                                    dl.abort_and_sync();
                                }

                                // Throwing exception inside download_2d_tiled must NOT escape and must fail cleanly
                                {
                                    const bool enq = dl.download_2d_tiled(t, 0u, ROW_BYTES, N_ROWS, ROW_BYTES,
                                            [](const uint8_t *, size_t, size_t r0, size_t rc) -> bool {
                                                if (r0 <= 512u && 512u < r0 + rc) {
                                                    throw std::runtime_error("simulated download callback error");
                                                }
                                                return true;
                                            });
                                    const bool fin = dl.finish();
                                    if (dl_pinned) {
                                        GGML_ASSERT(enq && !fin);
                                    } else {
                                        GGML_ASSERT(!enq && fin);
                                    }
                                    dl.abort_and_sync();
                                }

                                // Auto-flush callback failure on GPU across ALL enqueue/download/reserve paths!
                                if (dl_pinned) {
                                    // 1) Legacy enqueue_1d auto-flush
                                    {
                                        llama_pinned_download_ring dl_af;
                                        GGML_ASSERT(dl_af.has_pinned_buf_for(t));
                                        bool cb_err1 = false;
                                        GGML_ASSERT(dl_af.enqueue_1d(t, 0u, N_ROWS * ROW_BYTES,
                                                [](const uint8_t *) -> bool { return false; }, &cb_err1));
                                        GGML_ASSERT(!cb_err1);
                                        bool cb_err2 = false;
                                        GGML_ASSERT(!dl_af.enqueue_1d(t, 0u, N_ROWS * ROW_BYTES,
                                                [](const uint8_t *) -> bool { return true; }, &cb_err2));
                                        GGML_ASSERT(cb_err2);
                                        dl_af.abort_and_sync();
                                    }
                                    // 2) Legacy enqueue_2d auto-flush
                                    {
                                        llama_pinned_download_ring dl_af;
                                        GGML_ASSERT(dl_af.has_pinned_buf_for(t));
                                        bool cb_err1 = false;
                                        GGML_ASSERT(dl_af.enqueue_2d(t, 0u, ROW_BYTES, N_ROWS, ROW_BYTES,
                                                [](const uint8_t *) -> bool { return false; }, &cb_err1));
                                        GGML_ASSERT(!cb_err1);
                                        bool cb_err2 = false;
                                        GGML_ASSERT(!dl_af.enqueue_2d(t, 0u, ROW_BYTES, N_ROWS, ROW_BYTES,
                                                [](const uint8_t *) -> bool { return true; }, &cb_err2));
                                        GGML_ASSERT(cb_err2);
                                        dl_af.abort_and_sync();
                                    }
                                    // 3) Tiled enqueue_1d_tiled auto-flush
                                    {
                                        llama_pinned_download_ring dl_af;
                                        GGML_ASSERT(dl_af.has_pinned_buf_for(t));
                                        bool cb_err1 = false;
                                        GGML_ASSERT(dl_af.enqueue_1d_tiled(t, 0u, ROW_BYTES, N_ROWS,
                                                [](const uint8_t *, size_t, size_t) -> bool { return false; }, &cb_err1));
                                        GGML_ASSERT(!cb_err1);
                                        bool cb_err2 = false;
                                        GGML_ASSERT(!dl_af.enqueue_1d_tiled(t, 0u, ROW_BYTES, N_ROWS,
                                                [](const uint8_t *, size_t, size_t) -> bool { return true; }, &cb_err2));
                                        GGML_ASSERT(cb_err2);
                                        dl_af.abort_and_sync();
                                    }
                                    // 4) Tiled enqueue_2d_tiled auto-flush
                                    {
                                        llama_pinned_download_ring dl_af;
                                        GGML_ASSERT(dl_af.has_pinned_buf_for(t));
                                        bool cb_err1 = false;
                                        GGML_ASSERT(dl_af.enqueue_2d_tiled(t, 0u, ROW_BYTES, N_ROWS, ROW_BYTES,
                                                [](const uint8_t *, size_t, size_t, size_t) -> bool { return false; }, &cb_err1));
                                        GGML_ASSERT(!cb_err1);
                                        bool cb_err2 = false;
                                        GGML_ASSERT(!dl_af.enqueue_2d_tiled(t, 0u, ROW_BYTES, N_ROWS, ROW_BYTES,
                                                [](const uint8_t *, size_t, size_t, size_t) -> bool { return true; }, &cb_err2));
                                        GGML_ASSERT(cb_err2);
                                        dl_af.abort_and_sync();
                                    }
                                    // 5) download_1d_tiled auto-flush failure must NOT fall back to sync!
                                    {
                                        llama_pinned_download_ring dl_af;
                                        GGML_ASSERT(dl_af.has_pinned_buf_for(t));
                                        GGML_ASSERT(dl_af.download_1d_tiled(t, 0u, ROW_BYTES, N_ROWS,
                                                [](const uint8_t *, size_t, size_t) -> bool { return false; }));
                                        std::atomic<bool> second_called{false};
                                        GGML_ASSERT(!dl_af.download_1d_tiled(t, 0u, ROW_BYTES, N_ROWS,
                                                [&](const uint8_t *, size_t, size_t) -> bool {
                                                    second_called.store(true, std::memory_order_relaxed);
                                                    return true;
                                                }));
                                        GGML_ASSERT(!second_called.load(std::memory_order_relaxed));
                                        dl_af.abort_and_sync();
                                    }
                                    // 6) download_2d_tiled auto-flush failure must NOT fall back to sync!
                                    {
                                        llama_pinned_download_ring dl_af;
                                        GGML_ASSERT(dl_af.has_pinned_buf_for(t));
                                        GGML_ASSERT(dl_af.download_2d_tiled(t, 0u, ROW_BYTES, N_ROWS, ROW_BYTES,
                                                [](const uint8_t *, size_t, size_t, size_t) -> bool { return false; }));
                                        std::atomic<bool> second_called{false};
                                        GGML_ASSERT(!dl_af.download_2d_tiled(t, 0u, ROW_BYTES, N_ROWS, ROW_BYTES,
                                                [&](const uint8_t *, size_t, size_t, size_t) -> bool {
                                                    second_called.store(true, std::memory_order_relaxed);
                                                    return true;
                                                }));
                                        GGML_ASSERT(!second_called.load(std::memory_order_relaxed));
                                        dl_af.abort_and_sync();
                                    }
                                    // 7) reserve_for_tensor grow-flush must report callback failure via out_callback_error!
                                    {
                                        llama_pinned_download_ring dl_af;
                                        GGML_ASSERT(dl_af.has_pinned_buf_for(t));
                                        const size_t init_cap = dl_af.buf_capacity_for(t);
                                        if (init_cap < llama_pinned_download_ring::MAX_BUF_BYTES) {
                                            GGML_ASSERT(dl_af.enqueue_1d_tiled(t, 0u, ROW_BYTES, 1024u,
                                                    [](const uint8_t *, size_t, size_t) -> bool { return false; }));
                                            bool res_cb_err = false;
                                            GGML_ASSERT(!dl_af.reserve_for_tensor(t, init_cap * 2u, &res_cb_err));
                                            GGML_ASSERT(res_cb_err);
                                            dl_af.abort_and_sync();
                                        }
                                    }
                                }

                                // Re-entrancy rejection inside callback + clean reuse of same ring after errors!
                                {
                                    std::vector<float> got(ROW_FLOATS * N_ROWS, 0.0f);
                                    dl.reset_batch_stats();
                                    GGML_ASSERT(dl.download_1d_tiled(t, 0u, ROW_BYTES, N_ROWS,
                                            [&](const uint8_t * tile_src, size_t r0, size_t rc) -> bool {
                                                if (r0 == 0u) {
                                                    auto noop0 = [](const uint8_t *) -> bool { return true; };
                                                    auto noop1 = [](const uint8_t *, size_t, size_t) -> bool { return true; };
                                                    auto noop2 = [](const uint8_t *, size_t, size_t, size_t) -> bool { return true; };
                                                    GGML_ASSERT(!dl.enqueue_1d(t, 0u, ROW_BYTES, noop0));
                                                    GGML_ASSERT(!dl.enqueue_2d(t, 0u, ROW_BYTES, 1u, ROW_BYTES, noop0));
                                                    GGML_ASSERT(!dl.enqueue_1d_tiled(t, 0u, ROW_BYTES, 1u, noop1));
                                                    GGML_ASSERT(!dl.enqueue_2d_tiled(t, 0u, ROW_BYTES, 1u, ROW_BYTES, noop2));
                                                    GGML_ASSERT(!dl.download_1d_tiled(t, 0u, ROW_BYTES, 1u, noop1));
                                                    GGML_ASSERT(!dl.download_2d_tiled(t, 0u, ROW_BYTES, 1u, ROW_BYTES, noop2));
                                                    GGML_ASSERT(!dl.reserve_for_tensor(t, 64u));
                                                    GGML_ASSERT(!dl.finish());
                                                }
                                                std::memcpy(got.data() + r0 * ROW_FLOATS, tile_src, rc * ROW_BYTES);
                                                return true;
                                            }));
                                    GGML_ASSERT(dl.finish());
                                    GGML_ASSERT(got == src_data);
                                }
                            }

                            // 12d-4: Oversized > MAX_BUF_BYTES (132 MiB) bounded 16 MiB tiled fallback + parallel conversion!
                            {
                                constexpr size_t ROW_FLOATS = 1024u * 1024u; // 4 MiB per row
                                constexpr size_t N_ROWS     = 33u;           // 132 MiB > 128 MiB MAX_BUF_BYTES!
                                constexpr size_t ROW_BYTES  = ROW_FLOATS * sizeof(float);
                                ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead() * 4u, nullptr, true }));
                                ggml_tensor * t_huge = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, (int64_t) ROW_FLOATS, (int64_t) N_ROWS);
                                ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
                                GGML_ASSERT(buf != nullptr);

                                std::vector<float> row_buf(ROW_FLOATS, 0.0f);
                                for (size_t r = 0u; r < N_ROWS; ++r) {
                                    row_buf[0] = (float) r * 1.5f + 0.25f;
                                    row_buf[ROW_FLOATS / 2u] = -(float) r * 2.25f;
                                    row_buf.back() = (float) r * 3.75f;
                                    ggml_backend_tensor_set(t_huge, row_buf.data(), r * ROW_BYTES, ROW_BYTES);
                                }

                                llama_pinned_download_ring dl;
                                std::vector<float> got_first(N_ROWS, 0.0f), got_mid(N_ROWS, 0.0f), got_last(N_ROWS, 0.0f);
                                dl.reset_batch_stats();
                                GGML_ASSERT(dl.download_1d_tiled(t_huge, 0u, ROW_BYTES, N_ROWS,
                                        [&](const uint8_t * tile_src, size_t r0, size_t rc) -> bool {
                                            for (size_t r = 0u; r < rc; ++r) {
                                                const auto * f = reinterpret_cast<const float *>(tile_src + r * ROW_BYTES);
                                                got_first[r0 + r] = f[0];
                                                got_mid[r0 + r]   = f[ROW_FLOATS / 2u];
                                                got_last[r0 + r]  = f[ROW_FLOATS - 1u];
                                            }
                                            return true;
                                        }));
                                GGML_ASSERT(dl.finish());
                                GGML_ASSERT(dl.fallback_staging_capacity() <= llama_pinned_download_ring::DEFAULT_BUF_BYTES);
                                if (avail_cpus >= 2u) {
                                    GGML_ASSERT(dl.last_flush_max_threads() >= 2u);
                                }
                                for (size_t r = 0u; r < N_ROWS; ++r) {
                                    GGML_ASSERT(got_first[r] == (float) r * 1.5f + 0.25f);
                                    GGML_ASSERT(got_mid[r]   == -(float) r * 2.25f);
                                    GGML_ASSERT(got_last[r]  == (float) r * 3.75f);
                                }
                            }
                        }

                        // 12d-3 & 12d-5: CPU unaligned fallback_staging (alignment check + parallel slicing + >16 MiB single-row release) & fail-closed bounds
                        {
                            ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead() * 8u, nullptr, true }));
                            constexpr size_t LARGE_BYTES = 20u * 1024u * 1024u; // 20 MiB > 16 MiB DEFAULT_BUF_BYTES!
                            ggml_tensor * tcpu   = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, (int64_t) ((LARGE_BYTES + 4096u) / sizeof(float)));
                            ggml_tensor * tunall = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 16); // unallocated
                            ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(tcpu) + 64u));
                            GGML_ASSERT(buf != nullptr);
                            ggml_backend_tensor_alloc(buf.get(), tcpu, ggml_backend_buffer_get_base(buf.get()));

                            auto * raw = static_cast<uint8_t *>(tcpu->data);
                            // Populate first 5 MiB + key offsets up to 20 MiB
                            for (size_t i = 0u; i < 5u * 1024u * 1024u; ++i) {
                                raw[i] = (uint8_t) ((i * 13u + 5u) & 0xFFu);
                            }
                            raw[2u + LARGE_BYTES / 2u]     = 0xA5u;
                            raw[2u + LARGE_BYTES / 2u + 1] = 0x5Au;
                            raw[2u + LARGE_BYTES - 1u]     = 0x3Cu;

                            llama_pinned_download_ring dl;
                            // 1) Multi-row unaligned src_offset = 2 on 4 MiB CPU F32 tensor -> forces fallback_staging + parallel slicing + aligned callback ptrs!
                            {
                                constexpr size_t RBYTES = 4096u;
                                constexpr size_t NROWS  = 1024u; // 4 MiB >= 2 MiB parallel threshold!
                                std::vector<uint8_t> got_u1(RBYTES * NROWS, 0u);
                                std::atomic<bool> all_aligned{true};
                                dl.reset_batch_stats();
                                GGML_ASSERT(dl.download_1d_tiled(tcpu, 2u, RBYTES, NROWS,
                                        [&](const uint8_t * s, size_t r0, size_t rc) -> bool {
                                            if ((reinterpret_cast<uintptr_t>(s) % alignof(float)) != 0u) {
                                                all_aligned.store(false, std::memory_order_relaxed);
                                            }
                                            std::memcpy(got_u1.data() + r0 * RBYTES, s, rc * RBYTES);
                                            return true;
                                        }));
                                GGML_ASSERT(all_aligned.load(std::memory_order_relaxed));
                                GGML_ASSERT(dl.fallback_staging_capacity() >= RBYTES * NROWS &&
                                            dl.fallback_staging_capacity() <= llama_pinned_download_ring::DEFAULT_BUF_BYTES);
                                if (avail_cpus >= 2u) {
                                    GGML_ASSERT(dl.last_flush_max_threads() >= 2u);
                                    GGML_ASSERT(dl.last_flush_slice_count() >= 4u);
                                }
                                GGML_ASSERT(std::memcmp(got_u1.data(), raw + 2u, RBYTES * NROWS) == 0);
                            }

                            // 2) 2D unaligned stride_tensor = 4098 (not divisible by alignof(float)) -> forces fallback_staging + aligned callback ptrs!
                            {
                                constexpr size_t RBYTES  = 4096u;
                                constexpr size_t STRIDE  = 4098u;
                                constexpr size_t NROWS   = 1024u; // 4 MiB payload
                                std::vector<uint8_t> got_u2(RBYTES * NROWS, 0u);
                                std::atomic<bool> all_aligned{true};
                                dl.reset_batch_stats();
                                GGML_ASSERT(dl.download_2d_tiled(tcpu, 0u, RBYTES, NROWS, STRIDE,
                                        [&](const uint8_t * s, size_t st, size_t r0, size_t rc) -> bool {
                                            if ((reinterpret_cast<uintptr_t>(s) % alignof(float)) != 0u || st != RBYTES) {
                                                all_aligned.store(false, std::memory_order_relaxed);
                                            }
                                            for (size_t r = 0u; r < rc; ++r) {
                                                std::memcpy(got_u2.data() + (r0 + r) * RBYTES, s + r * st, RBYTES);
                                            }
                                            return true;
                                        }));
                                GGML_ASSERT(all_aligned.load(std::memory_order_relaxed));
                                if (avail_cpus >= 2u) {
                                    GGML_ASSERT(dl.last_flush_max_threads() >= 2u);
                                    GGML_ASSERT(dl.last_flush_slice_count() >= 4u);
                                }
                                for (size_t r = 0u; r < NROWS; ++r) {
                                    GGML_ASSERT(std::memcmp(got_u2.data() + r * RBYTES, raw + r * STRIDE, RBYTES) == 0);
                                }
                            }

                            // 3) Successive 12 MiB -> 16 MiB -> 20 MiB unaligned fallback_staging requests:
                            //    must allocate exact capacity without 2x std::vector::resize() overshoot,
                            //    retain <= 16 MiB staging, and release > 16 MiB staging immediately after return!
                            {
                                constexpr size_t SZ_12M = 12u * 1024u * 1024u;
                                constexpr size_t SZ_16M = 16u * 1024u * 1024u;
                                constexpr size_t SZ_20M = LARGE_BYTES;

                                // 1D: 12 MiB -> 16 MiB -> 20 MiB on fresh ring
                                {
                                    llama_pinned_download_ring dl_sz;
                                    size_t cap_in_cb = 0u;
                                    GGML_ASSERT(dl_sz.download_1d_tiled(tcpu, 2u, SZ_12M, 1u,
                                            [&](const uint8_t * s, size_t r0, size_t rc) -> bool {
                                                GGML_ASSERT(r0 == 0u && rc == 1u);
                                                GGML_ASSERT((reinterpret_cast<uintptr_t>(s) % alignof(float)) == 0u);
                                                cap_in_cb = dl_sz.fallback_staging_capacity();
                                                return s[0] == raw[2u];
                                            }));
                                    GGML_ASSERT(cap_in_cb == SZ_12M);
                                    GGML_ASSERT(dl_sz.fallback_staging_capacity() == SZ_12M);

                                    cap_in_cb = 0u;
                                    GGML_ASSERT(dl_sz.download_1d_tiled(tcpu, 2u, SZ_16M, 1u,
                                            [&](const uint8_t * s, size_t r0, size_t rc) -> bool {
                                                GGML_ASSERT(r0 == 0u && rc == 1u);
                                                GGML_ASSERT((reinterpret_cast<uintptr_t>(s) % alignof(float)) == 0u);
                                                cap_in_cb = dl_sz.fallback_staging_capacity();
                                                return s[0] == raw[2u];
                                            }));
                                    GGML_ASSERT(cap_in_cb == SZ_16M);
                                    GGML_ASSERT(dl_sz.fallback_staging_capacity() == SZ_16M);

                                    cap_in_cb = 0u;
                                    uint8_t b_head = 0u, b_mid0 = 0u, b_mid1 = 0u, b_tail = 0u;
                                    GGML_ASSERT(dl_sz.download_1d_tiled(tcpu, 2u, SZ_20M, 1u,
                                            [&](const uint8_t * s, size_t r0, size_t rc) -> bool {
                                                GGML_ASSERT(r0 == 0u && rc == 1u);
                                                GGML_ASSERT((reinterpret_cast<uintptr_t>(s) % alignof(float)) == 0u);
                                                cap_in_cb = dl_sz.fallback_staging_capacity();
                                                b_head = s[0];
                                                b_mid0 = s[SZ_20M / 2u];
                                                b_mid1 = s[SZ_20M / 2u + 1u];
                                                b_tail = s[SZ_20M - 1u];
                                                return true;
                                            }));
                                    GGML_ASSERT(cap_in_cb == SZ_20M);
                                    GGML_ASSERT(b_head == raw[2u] && b_mid0 == 0xA5u && b_mid1 == 0x5Au && b_tail == 0x3Cu);
                                    GGML_ASSERT(dl_sz.fallback_staging_capacity() == 0u);
                                }

                                // 2D: 12 MiB -> 16 MiB -> 20 MiB on fresh ring
                                {
                                    llama_pinned_download_ring dl_sz;
                                    size_t cap_in_cb = 0u;
                                    GGML_ASSERT(dl_sz.download_2d_tiled(tcpu, 2u, SZ_12M, 1u, 0u,
                                            [&](const uint8_t * s, size_t st, size_t r0, size_t rc) -> bool {
                                                GGML_ASSERT(r0 == 0u && rc == 1u && st == SZ_12M);
                                                GGML_ASSERT((reinterpret_cast<uintptr_t>(s) % alignof(float)) == 0u);
                                                cap_in_cb = dl_sz.fallback_staging_capacity();
                                                return s[0] == raw[2u];
                                            }));
                                    GGML_ASSERT(cap_in_cb == SZ_12M);
                                    GGML_ASSERT(dl_sz.fallback_staging_capacity() == SZ_12M);

                                    cap_in_cb = 0u;
                                    GGML_ASSERT(dl_sz.download_2d_tiled(tcpu, 2u, SZ_16M, 1u, 0u,
                                            [&](const uint8_t * s, size_t st, size_t r0, size_t rc) -> bool {
                                                GGML_ASSERT(r0 == 0u && rc == 1u && st == SZ_16M);
                                                GGML_ASSERT((reinterpret_cast<uintptr_t>(s) % alignof(float)) == 0u);
                                                cap_in_cb = dl_sz.fallback_staging_capacity();
                                                return s[0] == raw[2u];
                                            }));
                                    GGML_ASSERT(cap_in_cb == SZ_16M);
                                    GGML_ASSERT(dl_sz.fallback_staging_capacity() == SZ_16M);

                                    cap_in_cb = 0u;
                                    uint8_t b_head = 0u, b_mid0 = 0u, b_mid1 = 0u, b_tail = 0u;
                                    GGML_ASSERT(dl_sz.download_2d_tiled(tcpu, 2u, SZ_20M, 1u, 0u,
                                            [&](const uint8_t * s, size_t st, size_t r0, size_t rc) -> bool {
                                                GGML_ASSERT(r0 == 0u && rc == 1u && st == SZ_20M);
                                                GGML_ASSERT((reinterpret_cast<uintptr_t>(s) % alignof(float)) == 0u);
                                                cap_in_cb = dl_sz.fallback_staging_capacity();
                                                b_head = s[0];
                                                b_mid0 = s[SZ_20M / 2u];
                                                b_mid1 = s[SZ_20M / 2u + 1u];
                                                b_tail = s[SZ_20M - 1u];
                                                return true;
                                            }));
                                    GGML_ASSERT(cap_in_cb == SZ_20M);
                                    GGML_ASSERT(b_head == raw[2u] && b_mid0 == 0xA5u && b_mid1 == 0x5Au && b_tail == 0x3Cu);
                                    GGML_ASSERT(dl_sz.fallback_staging_capacity() == 0u);
                                }
                            }

                            // Fail-closed bounds / overflow / null checks
                            auto noop0 = [](const uint8_t *) -> bool { return true; };
                            auto noop1 = [](const uint8_t *, size_t, size_t) -> bool { return true; };
                            auto noop2 = [](const uint8_t *, size_t, size_t, size_t) -> bool { return true; };
                            GGML_ASSERT(!dl.enqueue_1d(nullptr, 0u, 64u, noop0));
                            GGML_ASSERT(!dl.enqueue_1d(tunall, 0u, 64u, noop0));
                            GGML_ASSERT(!dl.enqueue_1d(tcpu, 0u, 64u, nullptr));
                            GGML_ASSERT(!dl.enqueue_1d(tcpu, ggml_nbytes(tcpu) - 4u, 8u, noop0));
                            GGML_ASSERT(!dl.enqueue_2d(nullptr, 0u, 32u, 2u, 64u, noop0));
                            GGML_ASSERT(!dl.enqueue_2d(tcpu, 0u, 64u, 2u, 32u, noop0));
                            GGML_ASSERT(!dl.download_1d_tiled(nullptr, 0u, 64u, 1u, noop1));
                            GGML_ASSERT(!dl.download_1d_tiled(tunall, 0u, 64u, 1u, noop1));
                            GGML_ASSERT(!dl.download_1d_tiled(tcpu, 0u, 64u, 1u, nullptr));
                            GGML_ASSERT(!dl.download_1d_tiled(tcpu, 0u, 64u, std::numeric_limits<size_t>::max(), noop1));
                            GGML_ASSERT(!dl.download_1d_tiled(tcpu, ggml_nbytes(tcpu) - 4u, 8u, 1u, noop1));
                            GGML_ASSERT(!dl.download_2d_tiled(nullptr, 0u, 64u, 2u, 64u, noop2));
                            GGML_ASSERT(!dl.download_2d_tiled(tunall, 0u, 64u, 2u, 64u, noop2));
                            GGML_ASSERT(!dl.download_2d_tiled(tcpu, 0u, 64u, 2u, 64u, nullptr));
                            GGML_ASSERT(!dl.download_2d_tiled(tcpu, 0u, 64u, 2u, 32u, noop2));
                            GGML_ASSERT(!dl.download_2d_tiled(tcpu, 0u, 64u, std::numeric_limits<size_t>::max(), 64u, noop2));
                            GGML_ASSERT(!dl.download_2d_tiled(tcpu, ggml_nbytes(tcpu) - 32u, 64u, 2u, 64u, noop2));
                        }
                    }

                    // 12e. Overlapping caller-owned writable output buffer rejection (P1-1) & adjacent-arena allowance
                    {
                        // Unit tests for llama_memory_append_writable_range & llama_memory_ranges_pairwise_disjoint
                        {
                            std::vector<llama_memory_byte_range> r;
                            GGML_ASSERT( llama_memory_append_writable_range(r, nullptr, 0u));
                            GGML_ASSERT(!llama_memory_append_writable_range(r, nullptr, 4u));
                            const void * near_max = reinterpret_cast<const void *>(std::numeric_limits<uintptr_t>::max() - 3u);
                            GGML_ASSERT(!llama_memory_append_writable_range(r, near_max, 8u));
                            uint8_t backing[1024];
                            r.clear();
                            GGML_ASSERT(llama_memory_append_writable_range(r, backing + 0,   200u));
                            GGML_ASSERT(llama_memory_append_writable_range(r, backing + 200, 300u));
                            GGML_ASSERT(llama_memory_append_writable_range(r, backing + 500, 100u));
                            GGML_ASSERT(llama_memory_ranges_pairwise_disjoint(r));
                            // 1-byte overlap
                            GGML_ASSERT(llama_memory_append_writable_range(r, backing + 199, 2u));
                            GGML_ASSERT(!llama_memory_ranges_pairwise_disjoint(r));
                            // Nested overlap
                            r.clear();
                            GGML_ASSERT(llama_memory_append_writable_range(r, backing + 100, 400u));
                            GGML_ASSERT(llama_memory_append_writable_range(r, backing + 200, 50u));
                            GGML_ASSERT(!llama_memory_ranges_pairwise_disjoint(r));
                            // Identical interval
                            r.clear();
                            GGML_ASSERT(llama_memory_append_writable_range(r, backing + 64, 128u));
                            GGML_ASSERT(llama_memory_append_writable_range(r, backing + 64, 128u));
                            GGML_ASSERT(!llama_memory_ranges_pairwise_disjoint(r));
                        }

                        // 12e-1: llama_kv_cache (same-layer K/V, partial overlap, cross-layer, and adjacent-arena positive control)
                        {
                            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
                            init_model(*m, 2);
                            m->hparams.n_head_arr.fill(2);
                            m->hparams.n_head_kv_arr.fill(2);
                            m->hparams.n_embd_head_k_full = 32;
                            m->hparams.n_embd_head_v_full = 32;
                            m->attn_rot = false;

                            llama_kv_cache kv(*m, false, m->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                                    false, false, true, 64, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
                            const uint32_t n_tok = 16u;
                            const size_t   elems = (size_t) n_tok * 64u;
                            std::vector<float> k0(elems, 1.25f), v0(elems, -2.5f), k1(elems, 3.75f), v1(elems, -4.0f);
                            llama_kv_layer_view inj[2] = {
                                { 0, 2, 32, k0.data(), v0.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                                { 1, 2, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                            };
                            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, n_tok, inj, 2) == 0);

                            const float SENT = 77.75f;
                            std::vector<float> arena(elems * 4u + 16u, SENT);
                            auto assert_unmodified = [&]() {
                                for (float x : arena) {
                                    GGML_ASSERT(x == SENT);
                                }
                            };

                            // Exact K == V overlap
                            llama_kv_layer_mut_view ov_same = { 0, 2, 32, arena.data(), arena.data() };
                            GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv, 0, 0, n_tok, &ov_same, 1) == -1);
                            assert_unmodified();

                            // Partial 1-float overlap between K and V
                            llama_kv_layer_mut_view ov_part = { 0, 2, 32, arena.data(), arena.data() + elems - 1u };
                            GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv, 0, 0, n_tok, &ov_part, 1) == -1);
                            assert_unmodified();

                            // Cross-layer overlap: layer 1 K overlaps layer 0 V
                            llama_kv_layer_mut_view ov_xlayer[2] = {
                                { 0, 2, 32, arena.data(),             arena.data() + elems },
                                { 1, 2, 32, arena.data() + elems + 7, arena.data() + elems * 2u + 7 },
                            };
                            GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv, 0, 0, n_tok, ov_xlayer, 2) == -1);
                            assert_unmodified();

                            // Positive control: strictly adjacent slices inside one backing arena must succeed!
                            llama_kv_layer_mut_view adj[2] = {
                                { 0, 2, 32, arena.data() + 0u * elems, arena.data() + 1u * elems },
                                { 1, 2, 32, arena.data() + 2u * elems, arena.data() + 3u * elems },
                            };
                            GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv, 0, 0, n_tok, adj, 2) == 0);
                            GGML_ASSERT(std::memcmp(arena.data() + 0u * elems, k0.data(), elems * sizeof(float)) == 0);
                            GGML_ASSERT(std::memcmp(arena.data() + 1u * elems, v0.data(), elems * sizeof(float)) == 0);
                            GGML_ASSERT(std::memcmp(arena.data() + 2u * elems, k1.data(), elems * sizeof(float)) == 0);
                            GGML_ASSERT(std::memcmp(arena.data() + 3u * elems, v1.data(), elems * sizeof(float)) == 0);
                        }

                        // 12e-2: llama_kv_cache_iswa cross-cache (base vs SWA) overlap rejection
                        {
                            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
                            init_model(*m, 2);
                            m->hparams.n_embd_head_k_full = 32;
                            m->hparams.n_embd_head_v_full = 32;
                            m->hparams.n_embd_head_k_swa  = 32;
                            m->hparams.n_embd_head_v_swa  = 32;
                            m->hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
                            m->hparams.n_swa = 8;
                            m->hparams.is_swa_impl.fill(0);
                            m->hparams.is_swa_impl[1] = 1;

                            llama_kv_cache_iswa iswa(*m, false, m->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                                    false, false, false, true, 32, 2, 32, nullptr, nullptr, nullptr, nullptr);
                            const uint32_t n_tok = 6u;
                            const size_t   elems = (size_t) n_tok * 32u;
                            std::vector<float> k0(elems, 0.5f), v0(elems, -0.5f), k1(elems, 1.5f), v1(elems, -1.5f);
                            llama_kv_layer_view inj[2] = {
                                { 0, 1, 32, k0.data(), v0.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                                { 1, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                            };
                            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&iswa, 0, 0, n_tok, inj, 2) == 0);

                            const float SENT = 55.25f;
                            std::vector<float> b_k(elems, SENT), b_v(elems, SENT), s_k(elems, SENT);
                            // Base layer 0 K aliases SWA layer 1 V -> must reject with zero mutation!
                            llama_kv_layer_mut_view ov_iswa[2] = {
                                { 0, 1, 32, b_k.data(), b_v.data() },
                                { 1, 1, 32, s_k.data(), b_k.data() },
                            };
                            GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&iswa, 0, 0, n_tok, ov_iswa, 2) == -1);
                            for (size_t i = 0u; i < elems; ++i) {
                                GGML_ASSERT(b_k[i] == SENT && b_v[i] == SENT && s_k[i] == SENT);
                            }
                        }

                        // 12e-3: llama_memory_hybrid_idx (indexer ring==k_raw, pooled overlap, recurrent r/s/p overlap,
                        //        cross-component attn/recr/idx/tok_hist overlap, and adjacent-arena positive control)
                        {
                            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
                            init_model(*m, 2);
                            m->hparams.n_embd = 8;
                            m->hparams.n_embd_head_k_full = 32;
                            m->hparams.n_embd_head_v_full = 32;
                            m->hparams.is_recr_impl[0] = 1;
                            m->hparams.is_recr_impl[1] = 0;
                            m->hparams.ssm_d_conv  = 4;
                            m->hparams.ssm_d_state = 16;
                            m->hparams.ssm_n_group = 2;
                            m->hparams.ssm_dt_rank = 2;
                            m->hparams.ssm_d_inner = 32;
                            m->hparams.indexer_head_size = 64;
                            m->hparams.indexer_kpool = 4;
                            m->hparams.indexer_kpool_row = 2;
                            m->hparams.indexer_kpool_by_order = true;
                            m->hparams.dsv4_hc_mult = 2;
                            m->hparams.ple_ngram_size = 2;
                            m->hparams.ple_conv_kernel = 3;
                            m->hparams.ple_n_heads = 4;
                            m->hparams.is_ple_impl.reset();
                            m->hparams.is_ple_impl.set(0);
                            m->attn_rot = false;

                            const uint32_t n_tok  = 80u;
                            const uint32_t n_pool = n_tok / 4u;
                            llama_memory_hybrid_idx mem(
                                    *m, false,
                                    GGML_TYPE_F16, GGML_TYPE_F16, false, n_tok + 32u, 0, LLAMA_SWA_TYPE_NONE,
                                    GGML_TYPE_F32, GGML_TYPE_F32, 2,
                                    2, 0, false, false, true,
                                    [&](int32_t il) { return !m->hparams.is_recr(il); },
                                    [&](int32_t il) { return  m->hparams.is_recr(il); },
                                    [&](int32_t il) { return !m->hparams.is_recr(il); });

                            const size_t k_sz    = (size_t) n_tok * 32u;
                            const size_t r_sz    = m->hparams.n_embd_r();
                            const size_t s_sz    = m->hparams.n_embd_s();
                            const size_t p_sz    = llama_model_ple_conv_state_size(m.get());
                            const size_t kraw_sz = (size_t) n_tok * 64u;
                            const size_t ring_sz = 64u * 64u;
                            const size_t pool_sz = (size_t) n_pool * 64u;

                            std::vector<float> k1(k_sz, 1.0f), v1(k_sz, -1.0f);
                            std::vector<float> r0(r_sz, 0.25f), s0(s_sz, -0.5f), p0(p_sz, 0.75f);
                            std::vector<float> k_raw(kraw_sz, 2.0f), pool_k(pool_sz, -2.0f);
                            std::vector<llama_token> toks(n_tok);
                            for (uint32_t i = 0u; i < n_tok; ++i) {
                                toks[i] = (llama_token) (100u + i);
                            }

                            llama_kv_layer_view kv_v = { 1, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                            llama_recurrent_layer_view rv = { 0, (uint32_t) r_sz, (uint32_t) s_sz, (uint32_t) p_sz, r0.data(), s0.data(), p0.data() };
                            llama_idx_layer_view iv = { 1, 64, 4, n_pool, k_raw.data(), nullptr, pool_k.data() };
                            llama_hybrid_state_view st = { &kv_v, 1, &rv, 1, &iv, 1, toks.data(), n_tok };
                            GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st) == 0);

                            const float SENT = 88.5f;
                            const llama_token TOK_SENT = 999999;
                            auto make_clean_out = [&](
                                    std::vector<float> & ek, std::vector<float> & ev,
                                    std::vector<float> & er, std::vector<float> & es, std::vector<float> & ep,
                                    std::vector<float> & ekraw, std::vector<float> & ering, std::vector<float> & epool,
                                    std::vector<llama_token> & etok) {
                                ek.assign(k_sz, SENT); ev.assign(k_sz, SENT);
                                er.assign(r_sz, SENT); es.assign(s_sz, SENT); ep.assign(p_sz, SENT);
                                ekraw.assign(kraw_sz, SENT); ering.assign(ring_sz, SENT); epool.assign(pool_sz, SENT);
                                etok.assign(n_tok, TOK_SENT);
                            };
                            auto check_untouched = [&](
                                    const std::vector<float> & ek, const std::vector<float> & ev,
                                    const std::vector<float> & er, const std::vector<float> & es, const std::vector<float> & ep,
                                    const std::vector<float> & ekraw, const std::vector<float> & ering, const std::vector<float> & epool,
                                    const std::vector<llama_token> & etok) {
                                auto all_sent = [&](const std::vector<float> & v) {
                                    for (float x : v) { GGML_ASSERT(x == SENT); }
                                };
                                all_sent(ek); all_sent(ev); all_sent(er); all_sent(es); all_sent(ep);
                                all_sent(ekraw); all_sent(ering); all_sent(epool);
                                for (llama_token t : etok) { GGML_ASSERT(t == TOK_SENT); }
                            };

                            std::vector<float> ek, ev, er, es, ep, ekraw, ering, epool;
                            std::vector<llama_token> etok;

                            // 1) Indexer ring_f32 == k_raw_f32 (exact P1-1 case!) -> must fail BEFORE ring memset!
                            make_clean_out(ek, ev, er, es, ep, ekraw, ering, epool, etok);
                            {
                                llama_idx_layer_mut_view io = { 1, 64, 4, n_pool, ekraw.data(), ekraw.data(), epool.data() };
                                llama_hybrid_state_mut_view out = { nullptr, 0, nullptr, 0, &io, 1, nullptr, 0 };
                                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out) == -1);
                                check_untouched(ek, ev, er, es, ep, ekraw, ering, epool, etok);
                            }
                            // 2) Indexer pooled_f32 overlaps k_raw_f32
                            {
                                llama_idx_layer_mut_view io = { 1, 64, 4, n_pool, ekraw.data(), ering.data(), ekraw.data() + 16 };
                                llama_hybrid_state_mut_view out = { nullptr, 0, nullptr, 0, &io, 1, nullptr, 0 };
                                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out) == -1);
                                check_untouched(ek, ev, er, es, ep, ekraw, ering, epool, etok);
                            }
                            // 3) Recurrent r_f32 overlaps s_f32
                            {
                                llama_recurrent_layer_mut_view ro = { 0, (uint32_t) r_sz, (uint32_t) s_sz, (uint32_t) p_sz, es.data(), es.data(), ep.data() };
                                llama_hybrid_state_mut_view out = { nullptr, 0, &ro, 1, nullptr, 0, nullptr, 0 };
                                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out) == -1);
                                check_untouched(ek, ev, er, es, ep, ekraw, ering, epool, etok);
                            }
                            // 4) Recurrent p_f32 overlaps s_f32
                            {
                                llama_recurrent_layer_mut_view ro = { 0, (uint32_t) r_sz, (uint32_t) s_sz, (uint32_t) p_sz, er.data(), es.data(), es.data() + 1 };
                                llama_hybrid_state_mut_view out = { nullptr, 0, &ro, 1, nullptr, 0, nullptr, 0 };
                                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out) == -1);
                                check_untouched(ek, ev, er, es, ep, ekraw, ering, epool, etok);
                            }
                            // 5) Cross-component: attention k_f32 overlaps recurrent s_f32
                            {
                                llama_kv_layer_mut_view ko = { 1, 1, 32, ek.data(), ev.data() };
                                llama_recurrent_layer_mut_view ro = { 0, (uint32_t) r_sz, (uint32_t) s_sz, (uint32_t) p_sz, er.data(), ek.data(), ep.data() };
                                llama_idx_layer_mut_view io = { 1, 64, 4, n_pool, ekraw.data(), ering.data(), epool.data() };
                                llama_hybrid_state_mut_view out = { &ko, 1, &ro, 1, &io, 1, etok.data(), n_tok };
                                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out) == -1);
                                check_untouched(ek, ev, er, es, ep, ekraw, ering, epool, etok);
                            }
                            // 6) Cross-component: attention v_f32 overlaps indexer pooled_f32
                            {
                                llama_kv_layer_mut_view ko = { 1, 1, 32, ek.data(), ev.data() };
                                llama_recurrent_layer_mut_view ro = { 0, (uint32_t) r_sz, (uint32_t) s_sz, (uint32_t) p_sz, er.data(), es.data(), ep.data() };
                                llama_idx_layer_mut_view io = { 1, 64, 4, n_pool, ekraw.data(), ering.data(), ev.data() };
                                llama_hybrid_state_mut_view out = { &ko, 1, &ro, 1, &io, 1, etok.data(), n_tok };
                                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out) == -1);
                                check_untouched(ek, ev, er, es, ep, ekraw, ering, epool, etok);
                            }
                            // 7) Cross-component: tok_hist overlaps recurrent r_f32
                            {
                                llama_kv_layer_mut_view ko = { 1, 1, 32, ek.data(), ev.data() };
                                llama_recurrent_layer_mut_view ro = { 0, (uint32_t) r_sz, (uint32_t) s_sz, (uint32_t) p_sz, er.data(), es.data(), ep.data() };
                                llama_hybrid_state_mut_view out = { &ko, 1, &ro, 1, nullptr, 0, reinterpret_cast<llama_token *>(er.data()), n_tok };
                                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out) == -1);
                                check_untouched(ek, ev, er, es, ep, ekraw, ering, epool, etok);
                            }
                            // 7b) Same-cache: tok_hist overlaps attention k_f32
                            {
                                llama_kv_layer_mut_view ko = { 1, 1, 32, ek.data(), ev.data() };
                                llama_hybrid_state_mut_view out = { &ko, 1, nullptr, 0, nullptr, 0, reinterpret_cast<llama_token *>(ek.data()), n_tok };
                                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out) == -1);
                                check_untouched(ek, ev, er, es, ep, ekraw, ering, epool, etok);
                            }
                            // 8) Positive control: single contiguous arena with all 9 outputs strictly adjacent -> MUST succeed!
                            {
                                static_assert(sizeof(llama_token) == sizeof(float), "expected 4-byte llama_token");
                                const size_t total_f = k_sz + k_sz + r_sz + s_sz + p_sz + kraw_sz + ring_sz + pool_sz + n_tok;
                                std::vector<float> arena(total_f, 0.0f);
                                float * cur = arena.data();
                                float * p_k    = cur; cur += k_sz;
                                float * p_v    = cur; cur += k_sz;
                                float * p_r    = cur; cur += r_sz;
                                float * p_s    = cur; cur += s_sz;
                                float * p_p    = cur; cur += p_sz;
                                float * p_kraw = cur; cur += kraw_sz;
                                float * p_ring = cur; cur += ring_sz;
                                float * p_pool = cur; cur += pool_sz;
                                llama_token * p_tok = reinterpret_cast<llama_token *>(cur);
                                llama_kv_layer_mut_view ko = { 1, 1, 32, p_k, p_v };
                                llama_recurrent_layer_mut_view ro = { 0, (uint32_t) r_sz, (uint32_t) s_sz, (uint32_t) p_sz, p_r, p_s, p_p };
                                llama_idx_layer_mut_view io = { 1, 64, 4, n_pool, p_kraw, p_ring, p_pool };
                                llama_hybrid_state_mut_view out = { &ko, 1, &ro, 1, &io, 1, p_tok, n_tok };
                                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out) == 0);
                                GGML_ASSERT(std::memcmp(p_k,    k1.data(),     k_sz    * sizeof(float)) == 0);
                                GGML_ASSERT(std::memcmp(p_v,    v1.data(),     k_sz    * sizeof(float)) == 0);
                                GGML_ASSERT(std::memcmp(p_r,    r0.data(),     r_sz    * sizeof(float)) == 0);
                                GGML_ASSERT(std::memcmp(p_s,    s0.data(),     s_sz    * sizeof(float)) == 0);
                                GGML_ASSERT(std::memcmp(p_p,    p0.data(),     p_sz    * sizeof(float)) == 0);
                                GGML_ASSERT(std::memcmp(p_kraw, k_raw.data(),  kraw_sz * sizeof(float)) == 0);
                                GGML_ASSERT(std::memcmp(p_pool, pool_k.data(), pool_sz * sizeof(float)) == 0);
                                GGML_ASSERT(std::memcmp(p_tok,  toks.data(),   n_tok   * sizeof(llama_token)) == 0);
                            }
                        }

                        // 12e-4: llama_memory_hybrid & llama_memory_hybrid_iswa cross-component overlap rejection + clean GPU/CPU teardown
                        {
                            // Base llama_memory_hybrid (non-idx)
                            {
                                std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_NEMOTRON_H_MOE, llama_model_default_params()));
                                init_model(*m, 2);
                                m->hparams.n_embd = 32;
                                m->hparams.n_embd_head_k_full = 32;
                                m->hparams.n_embd_head_v_full = 32;
                                m->hparams.is_recr_impl.fill(0);
                                m->hparams.is_recr_impl[1] = 1;
                                m->hparams.ssm_d_conv  = 4;
                                m->hparams.ssm_d_inner = 16;
                                m->hparams.ssm_d_state = 8;
                                m->hparams.ssm_dt_rank = 4;
                                m->hparams.ssm_n_group = 2;
                                if (gpu_dev) {
                                    m->set_dev_layers_for_test(gpu_dev, 2);
                                }
                                llama_memory_hybrid mem(
                                        *m, false,
                                        GGML_TYPE_F16, GGML_TYPE_F16, false, 32, 0, LLAMA_SWA_TYPE_NONE,
                                        GGML_TYPE_F32, GGML_TYPE_F32, 2,
                                        2, 0, false, gpu_dev != nullptr, true);
                                const uint32_t n_tok = 6u;
                                const size_t k_sz = (size_t) n_tok * 32u;
                                const size_t r_sz = m->hparams.n_embd_r();
                                const size_t s_sz = m->hparams.n_embd_s();
                                std::vector<float> k0(k_sz, 1.0f), v0(k_sz, -1.0f), r1(r_sz, 0.5f), s1(s_sz, -0.5f);
                                llama_kv_layer_view kv_v = { 0, 1, 32, k0.data(), v0.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
                                llama_recurrent_layer_view rv = { 1, (uint32_t) r_sz, (uint32_t) s_sz, 0, r1.data(), s1.data(), nullptr };
                                llama_hybrid_state_view st = { &kv_v, 1, &rv, 1, nullptr, 0, nullptr, 0 };
                                GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st) == 0);

                                const float SENT = 66.25f;
                                std::vector<float> ek(k_sz, SENT), ev(k_sz, SENT), er(r_sz, SENT), es(s_sz, SENT);
                                llama_kv_layer_mut_view ko = { 0, 1, 32, ek.data(), ev.data() };
                                // Cross-component overlap: recurrent s_f32 overlaps attention k_f32
                                llama_recurrent_layer_mut_view ro_bad = { 1, (uint32_t) r_sz, (uint32_t) s_sz, 0, er.data(), ek.data() + 4, nullptr };
                                llama_hybrid_state_mut_view out_bad = { &ko, 1, &ro_bad, 1, nullptr, 0, nullptr, 0 };
                                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out_bad) == -1);
                                for (float x : ek) { GGML_ASSERT(x == SENT); }
                                for (float x : ev) { GGML_ASSERT(x == SENT); }
                                for (float x : er) { GGML_ASSERT(x == SENT); }

                                llama_recurrent_layer_mut_view ro_ok = { 1, (uint32_t) r_sz, (uint32_t) s_sz, 0, er.data(), es.data(), nullptr };
                                llama_hybrid_state_mut_view out_ok = { &ko, 1, &ro_ok, 1, nullptr, 0, nullptr, 0 };
                                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out_ok) == 0);
                                GGML_ASSERT(ek == k0 && ev == v0 && er == r1 && es == s1);
                            }

                            // llama_memory_hybrid_iswa (base attn + SWA attn + recurrent)
                            {
                                std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_NEMOTRON_H_MOE, llama_model_default_params()));
                                init_model(*m, 3);
                                m->hparams.n_embd = 32;
                                m->hparams.n_embd_head_k_full = 32;
                                m->hparams.n_embd_head_v_full = 32;
                                m->hparams.n_embd_head_k_swa  = 32;
                                m->hparams.n_embd_head_v_swa  = 32;
                                m->hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
                                m->hparams.n_swa = 8;
                                m->hparams.is_swa_impl.fill(0);
                                m->hparams.is_swa_impl[1] = 1;
                                m->hparams.is_recr_impl.fill(0);
                                m->hparams.is_recr_impl[2] = 1;
                                m->hparams.ssm_d_conv  = 4;
                                m->hparams.ssm_d_inner = 16;
                                m->hparams.ssm_d_state = 8;
                                m->hparams.ssm_dt_rank = 4;
                                m->hparams.ssm_n_group = 2;

                                llama_memory_hybrid_iswa mem(
                                        *m, false,
                                        GGML_TYPE_F32, GGML_TYPE_F32, false, false, 16, 16,
                                        GGML_TYPE_F32, GGML_TYPE_F32, 2,
                                        2, 0, false, true);
                                const uint32_t n_tok = 4u;
                                const size_t k_sz = (size_t) n_tok * 32u;
                                const size_t r_sz = m->hparams.n_embd_r();
                                const size_t s_sz = m->hparams.n_embd_s();
                                std::vector<float> k0(k_sz, 1.0f), v0(k_sz, -1.0f), k1(k_sz, 2.0f), v1(k_sz, -2.0f);
                                std::vector<float> r2(r_sz, 0.5f), s2(s_sz, -0.5f);
                                llama_kv_layer_view kvs[2] = {
                                    { 0, 1, 32, k0.data(), v0.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                                    { 1, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                                };
                                llama_recurrent_layer_view rv = { 2, (uint32_t) r_sz, (uint32_t) s_sz, 0, r2.data(), s2.data(), nullptr };
                                llama_hybrid_state_view st = { kvs, 2, &rv, 1, nullptr, 0, nullptr, 0 };
                                GGML_ASSERT(llama_memory_seq_inject_hybrid_state(&mem, 0, 0, n_tok, &st) == 0);

                                const float SENT = 44.5f;
                                std::vector<float> ek0(k_sz, SENT), ev0(k_sz, SENT), ek1(k_sz, SENT), ev1(k_sz, SENT);
                                std::vector<float> er(r_sz, SENT), es(s_sz, SENT);
                                // SWA layer 1 V overlaps recurrent s_f32 -> must reject with zero mutation!
                                llama_kv_layer_mut_view kos[2] = {
                                    { 0, 1, 32, ek0.data(), ev0.data() },
                                    { 1, 1, 32, ek1.data(), es.data()  },
                                };
                                llama_recurrent_layer_mut_view ro = { 2, (uint32_t) r_sz, (uint32_t) s_sz, 0, er.data(), es.data(), nullptr };
                                llama_hybrid_state_mut_view out_bad = { kos, 2, &ro, 1, nullptr, 0, nullptr, 0 };
                                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out_bad) == -1);
                                for (float x : ek0) { GGML_ASSERT(x == SENT); }
                                for (float x : ev0) { GGML_ASSERT(x == SENT); }
                                for (float x : ek1) { GGML_ASSERT(x == SENT); }
                                for (float x : er)  { GGML_ASSERT(x == SENT); }
                                for (float x : es)  { GGML_ASSERT(x == SENT); }

                                // Non-overlapping succeeds
                                kos[1].v_f32 = ev1.data();
                                GGML_ASSERT(llama_memory_seq_extract_hybrid_state(&mem, 0, 0, n_tok, &out_bad) == 0);
                                GGML_ASSERT(ek0 == k0 && ev0 == v0 && ek1 == k1 && ev1 == v1 && er == r2 && es == s2);
                            }

                            // Empty llama_memory_bufs::release_all_buffers() noexcept smoke check
                            {
                                llama_memory_bufs bufs(true);
                                bufs.release_all_buffers();
                                GGML_ASSERT(bufs.empty());
                            }
                        }
                    }
                }
            }
        }
    }

    llama_backend_free();
    return 0;
}
