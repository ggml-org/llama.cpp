#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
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

        // P0-1: MLA cache without separate V tensor must safely report supports_sparse_kv() == false
        {
            std::unique_ptr<llama_model> mla(llama_model_create(LLM_ARCH_DEEPSEEK2, llama_model_default_params()));
            init_model(*mla, 1);
            mla->hparams.n_embd_head_k_mla_impl = 4;
            mla->hparams.n_embd_head_v_mla_impl = 4;
            llama_kv_cache kv_mla(*mla, false, mla->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, true, 16, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
            GGML_ASSERT(!kv_mla.supports_sparse_kv());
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
                { 0, 1, 32, k0.data(), v0.data() },
                { 1, 1, 32, k1.data(), v1.data() },
            };
            GGML_ASSERT(kv.seq_inject_sparse_kv(0, 0, 2, good, 2) == 0);

            // Attempt injection passing alias layer 2 instead of owner layer 1 -> must fail & preserve seq 0
            std::vector<float> ka(2 * 32, 99.0f), va(2 * 32, 99.0f);
            llama_kv_layer_view bad_alias[2] = {
                { 0, 1, 32, ka.data(), va.data() },
                { 2, 1, 32, ka.data(), va.data() },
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
            llama_kv_layer_view lv = { 0, 1, 32, k.data(), v.data() };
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

            std::vector<float> kb0(2 * 32, 5.0f),  vb0(2 * 32, 6.0f);
            std::vector<float> ks0(2 * 32, 7.0f),  vs0(2 * 32, 8.0f);
            std::vector<float> kb1(2 * 32, 15.0f), vb1(2 * 32, 16.0f);
            std::vector<float> ks1(2 * 32, 33.0f), vs1(2 * 32, 34.0f);

            llama_kv_layer_view full0[2] = { { 0, 1, 32, kb0.data(), vb0.data() }, { 1, 1, 32, ks0.data(), vs0.data() } };
            llama_kv_layer_view full1[2] = { { 0, 1, 32, kb1.data(), vb1.data() }, { 1, 1, 32, ks1.data(), vs1.data() } };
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
            llama_kv_layer_view swa_only[1] = { { 1, 1, 32, ks1.data(), vs1.data() } };
            GGML_ASSERT(iswa.seq_inject_sparse_kv(0, 0, 2, swa_only, 1) == -1);
            GGML_ASSERT(iswa.seq_pos_max(0) == 7);

            // P1-6: Preflight validation error on SWA layer (bad head_dim) must preserve seq 0
            llama_kv_layer_view bad_geom[2] = { { 0, 1, 32, kb1.data(), vb1.data() }, { 1, 1, 16, ks1.data(), vs1.data() } };
            GGML_ASSERT(iswa.seq_inject_sparse_kv(0, 0, 2, bad_geom, 2) == -1);
            GGML_ASSERT(iswa.seq_pos_max(0) == 7);

            // P1-2: Global-only snapshot of seq 0 restored over populated seq 1 must wipe seq 1's old SWA!
            llama_kv_layer_view base_only[1] = { { 0, 1, 32, kb0.data(), vb0.data() } };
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
            llama_kv_layer_view lv = { 0, 1, 32, k.data(), v.data() };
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
            llama_kv_layer_view lv = { 0, 1, 32, k.data(), v.data() };
            GGML_ASSERT(kv.seq_inject_sparse_kv(0, 6, 2, &lv, 1) == 0);

            // Queue pending RoPE position shift
            kv.seq_add(0, 6, 8, 2);
            std::vector<float> ek(2 * 32), ev(2 * 32);
            llama_kv_layer_mut_view ex = { 0, 1, 32, ek.data(), ev.data() };
            GGML_ASSERT(kv.seq_extract_sparse_kv(0, 8, 2, &ex, 1) == -1);
            GGML_ASSERT(kv.seq_inject_sparse_kv(1, 0, 2, &lv, 1) == -1);
            GGML_ASSERT(llama_context_memory_update(nullptr, false) < 0);
        }

        // P1-5: BF16 FLT_MAX overflow & Q8_0 1e8 scale overflow must fail closed (clearing seq)
        // plus finite roundtrip verification across supported KV types (including zero blocks)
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
                llama_kv_layer_view lv = { 0, 1, 32, k.data(), v.data() };
                GGML_ASSERT(kv.seq_inject_sparse_kv(0, 0, 1, &lv, 1) == -1);
                GGML_ASSERT(kv.seq_pos_max(0) == -1);
            }

            // Q8_0 FP16 scale overflow (1e8 / 127 > 65504)
            {
                llama_kv_cache kv(*m, false, m->hparams, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
                        false, false, true, 16, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
                std::vector<float> k(32, 0.0f), v(32, 1.0f);
                k[0] = 1e8f;
                llama_kv_layer_view lv = { 0, 1, 32, k.data(), v.data() };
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
                llama_kv_layer_view lv = { 0, 1, 32, k.data(), v.data() };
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
            llama_kv_layer_view lv = { 0, 1, 32, k.data(), v.data() };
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
                llama_kv_layer_view lv0 = { 0, 1, 32, k0.data(), v0.data() };
                llama_kv_layer_view lv1 = { 0, 1, 32, k1.data(), v1.data() };
                GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, 4, &lv0, 1) == 0);
                GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 1, 0, 4, &lv1, 1) == 0);

                // Cache has 0 free cells; seq 0 owns 4 exclusive cells.
                // Requesting 5 tokens for seq 0 must fail with -2 AND preserve seq 0!
                std::vector<float> k5(5 * 32, 1.0f), v5(5 * 32, 1.0f);
                llama_kv_layer_view lv5 = { 0, 1, 32, k5.data(), v5.data() };
                GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, 5, &lv5, 1) == -2);
                GGML_ASSERT(kv.seq_pos_max(0) == 3);

                // Requesting NaN on seq 0 must fail with -1 AND preserve seq 0!
                std::vector<float> knan(4 * 32, 1.0f), vnan(4 * 32, 1.0f);
                knan[17] = std::numeric_limits<float>::quiet_NaN();
                llama_kv_layer_view lvnan = { 0, 1, 32, knan.data(), vnan.data() };
                GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, 4, &lvnan, 1) == -1);
                GGML_ASSERT(kv.seq_pos_max(0) == 3);
                std::vector<float> ek(4 * 32), ev(4 * 32);
                llama_kv_layer_mut_view ex = { 0, 1, 32, ek.data(), ev.data() };
                GGML_ASSERT(llama_memory_seq_extract_sparse_kv(&kv, 0, 0, 4, &ex, 1) == 0);
                GGML_ASSERT(ek[0] == 3.5f && ev[0] == -2.5f);

                // Replacing seq 0 with 4 finite tokens when free_cells == 0 must SUCCEED by reclaiming seq 0's 4 cells!
                std::vector<float> krep(4 * 32, 9.25f), vrep(4 * 32, -4.75f);
                llama_kv_layer_view lvrep = { 0, 1, 32, krep.data(), vrep.data() };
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
                llama_kv_layer_view lv_ok = { 0, 1, 32, k_ok.data(), v_ok.data() };
                GGML_ASSERT(kv_bf16.seq_inject_sparse_kv(0, 0, 1, &lv_ok, 1) == 0);
                std::vector<float> k_ovf(32, 0.0f), v_ovf(32, 1.0f);
                k_ovf[5] = FLT_MAX;
                llama_kv_layer_view lv_ovf = { 0, 1, 32, k_ovf.data(), v_ovf.data() };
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
                llama_kv_layer_view lv_ok = { 0, 1, 32, k_ok.data(), v_ok.data() };
                GGML_ASSERT(kv_q8.seq_inject_sparse_kv(0, 0, 1, &lv_ok, 1) == 0);
                std::vector<float> k_ovf(32, 0.0f), v_ovf(32, 1.0f);
                k_ovf[3] = 1e8f;
                llama_kv_layer_view lv_ovf = { 0, 1, 32, k_ovf.data(), v_ovf.data() };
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
            llama_kv_layer_view lv0 = { 0, 1, 32, k0.data(), v0.data() };
            llama_kv_layer_view lv1 = { 0, 1, 32, k1.data(), v1.data() };
            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, 4, &lv0, 1) == 0);
            GGML_ASSERT(llama_memory_seq_inject_sparse_kv(&kv, 1, 0, 4, &lv1, 1) == 0);
            GGML_ASSERT(kv.seq_rm(0, 0, 2)); // frees cells 0..1 while cells 2..7 remain used

            // Inject 6 tokens into seq 2 -> spans fragmented runs [0..2) and [8..12)!
            std::vector<float> k2(6 * 32), v2(6 * 32);
            for (size_t i = 0; i < k2.size(); ++i) {
                k2[i] = (float) ((int) (i % 19) - 9) * 0.25f;
                v2[i] = (float) ((int) ((i * 3) % 23) - 11) * 0.25f;
            }
            llama_kv_layer_view lv2 = { 0, 1, 32, k2.data(), v2.data() };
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
            // If model has attn_rot active for head_dim=64 Q8_0, supports_sparse_kv() cleanly returns false;
            // otherwise full inject/extract roundtrip must succeed.
            if (kv_hd64.supports_sparse_kv()) {
                std::vector<float> k64(2 * 64), v64(2 * 64);
                for (size_t i = 0; i < 2 * 64; ++i) {
                    k64[i] = std::sin((float) i * 0.2f);
                    v64[i] = std::cos((float) i * 0.2f);
                }
                llama_kv_layer_view lv64 = { 0, 1, 64, k64.data(), v64.data() };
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
            // iSWA extract atomicity: if SWA layer fails (missing positions on global-only seq 0),
            // caller's base output buffer MUST remain completely untouched!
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
            llama_kv_layer_view base_only[1] = { { 0, 1, 32, kb.data(), vb.data() } };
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
    }

    llama_backend_free();
    return 0;
}
