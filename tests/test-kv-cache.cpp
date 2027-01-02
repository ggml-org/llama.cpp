#include "llama-io.h"
#include "llama-kv-cache.h"
#include "llama-model.h"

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

    {
        struct test_io_write final : llama_io_write_i {
            std::vector<uint8_t> buf;

            void write(const void * src, size_t size) override {
                const auto * p = static_cast<const uint8_t *>(src);
                buf.insert(buf.end(), p, p + size);
            }

            void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
                const size_t prev = buf.size();
                buf.resize(prev + size);
                ggml_backend_tensor_get(tensor, buf.data() + prev, offset, size);
            }

            size_t n_bytes() override {
                return buf.size();
            }
        };

        struct test_io_read final : llama_io_read_i {
            const std::vector<uint8_t> & buf;
            size_t off = 0;

            explicit test_io_read(const std::vector<uint8_t> & buf) : buf(buf) {}

            void read(void * dst, size_t size) override {
                GGML_ASSERT(size <= buf.size() - off);
                std::copy_n(buf.data() + off, size, static_cast<uint8_t *>(dst));
                off += size;
            }

            void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
                GGML_ASSERT(size <= buf.size() - off);
                ggml_backend_tensor_set(tensor, buf.data() + off, offset, size);
                off += size;
            }

            size_t n_bytes() override {
                return off;
            }
        };

        auto roundtrip = [](const llama_kv_cache & src, llama_kv_cache & dst) {
            test_io_write writer;
            src.state_write(writer);
            test_io_read reader(writer.buf);
            dst.state_read(reader);
            GGML_ASSERT(reader.n_bytes() == writer.n_bytes());
        };

        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        auto add_one = [](llama_kv_cache & kv, llama_seq_id seq_id, llama_pos pos) -> uint32_t {
            llama_token    token      = 1;
            int32_t        n_seq_id   = 1;
            llama_seq_id * seq_id_ptr = &seq_id;

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = 1;
            ubatch.n_seq_tokens = 1;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = &token;
            ubatch.pos          = &pos;
            ubatch.n_seq_id     = &n_seq_id;
            ubatch.seq_id       = &seq_id_ptr;
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = kv.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty());
            kv.apply_ubatch(sinfo, ubatch);
            return sinfo.head();
        };

        const uint32_t kv_size = 16;
        const uint32_t n_swa   = 4;

        auto make_swa = [&](bool unified, uint32_t n_seq_max) {
            return llama_kv_cache(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, unified, kv_size, n_seq_max, n_swa, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);
        };

        // single-stream SWA cache with free tail slots (cell_count == n_swa < kv_size)
        {
            auto kv_base = make_swa(true, 1);
            for (llama_pos pos = 0; pos < (llama_pos) n_swa; ++pos) {
                GGML_ASSERT(add_one(kv_base, 0, pos) == (uint32_t) pos);
            }

            auto kv_restored = make_swa(true, 1);
            roundtrip(kv_base, kv_restored);

            // pos = n_swa masks pos = 0; both caches must append into free tail cells instead of overwriting cell 0
            for (llama_pos pos = n_swa; pos < (llama_pos) n_swa + 4; ++pos) {
                const uint32_t cell_base = add_one(kv_base, 0, pos);
                const uint32_t cell_rest = add_one(kv_restored, 0, pos);
                GGML_ASSERT(cell_base == (uint32_t) pos);
                GGML_ASSERT(cell_rest == cell_base);
                GGML_ASSERT(kv_restored.seq_pos_min(0) == 0);
                GGML_ASSERT(kv_restored.seq_pos_max(0) == pos);
            }

            // full cache (cell_count == cells.size()) reuses slots 0 and 1 on the next allocations
            for (llama_pos pos = n_swa + 4; pos < (llama_pos) kv_size; ++pos) {
                GGML_ASSERT(add_one(kv_base, 0, pos) == (uint32_t) pos);
            }

            auto kv_full = make_swa(true, 1);
            roundtrip(kv_base, kv_full);

            GGML_ASSERT(add_one(kv_base, 0, kv_size) == 0);
            GGML_ASSERT(add_one(kv_full, 0, kv_size) == 0);
            GGML_ASSERT(kv_full.seq_pos_min(0) == 1);
            GGML_ASSERT(kv_full.seq_pos_max(0) == (llama_pos) kv_size);

            GGML_ASSERT(add_one(kv_base, 0, kv_size + 1) == 1);
            GGML_ASSERT(add_one(kv_full, 0, kv_size + 1) == 1);
        }

        // multi-sequence unified SWA cache preserves per-sequence history in free tail slots
        {
            auto kv_base = make_swa(true, 2);
            for (llama_pos pos = 0; pos < (llama_pos) n_swa; ++pos) {
                GGML_ASSERT(add_one(kv_base, 0, pos) == (uint32_t) pos);
            }
            for (llama_pos pos = 0; pos < (llama_pos) n_swa; ++pos) {
                GGML_ASSERT(add_one(kv_base, 1, pos) == n_swa + (uint32_t) pos);
            }

            auto kv_restored = make_swa(true, 2);
            roundtrip(kv_base, kv_restored);

            GGML_ASSERT(add_one(kv_base, 0, n_swa) == 2*n_swa);
            GGML_ASSERT(add_one(kv_restored, 0, n_swa) == 2*n_swa);
            GGML_ASSERT(kv_restored.seq_pos_min(0) == 0 && kv_restored.seq_pos_max(0) == (llama_pos) n_swa);
            GGML_ASSERT(kv_restored.seq_pos_min(1) == 0 && kv_restored.seq_pos_max(1) == (llama_pos) n_swa - 1);
        }

        // multi-stream (non-unified) SWA cache restores each stream's head independently
        {
            auto kv_base = make_swa(false, 2);
            for (llama_pos pos = 0; pos < (llama_pos) n_swa + 1; ++pos) {
                GGML_ASSERT(add_one(kv_base, 0, pos) == (uint32_t) pos);
            }
            for (llama_pos pos = 0; pos < (llama_pos) n_swa + 2; ++pos) {
                GGML_ASSERT(add_one(kv_base, 1, pos) == (uint32_t) pos);
            }

            auto kv_restored = make_swa(false, 2);
            roundtrip(kv_base, kv_restored);

            GGML_ASSERT(add_one(kv_base, 0, n_swa + 1) == n_swa + 1);
            GGML_ASSERT(add_one(kv_restored, 0, n_swa + 1) == n_swa + 1);
            GGML_ASSERT(add_one(kv_base, 1, n_swa + 2) == n_swa + 2);
            GGML_ASSERT(add_one(kv_restored, 1, n_swa + 2) == n_swa + 2);
            GGML_ASSERT(kv_restored.seq_pos_min(0) == 0 && kv_restored.seq_pos_min(1) == 0);
        }

        // restoring an empty cache clears existing cells and resets head to 0
        {
            auto kv_empty          = make_swa(true, 1);
            auto kv_empty_restored = make_swa(true, 1);
            GGML_ASSERT(add_one(kv_empty_restored, 0, 0) == 0);
            GGML_ASSERT(kv_empty_restored.seq_pos_max(0) == 0);

            roundtrip(kv_empty, kv_empty_restored);
            GGML_ASSERT(kv_empty_restored.seq_pos_max(0) == -1);
            GGML_ASSERT(add_one(kv_empty_restored, 0, 0) == 0);
        }
    }

    llama_backend_free();
    return 0;
}
