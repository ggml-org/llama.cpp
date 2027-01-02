#include "llama-kv-cache.h"
#include "llama-model.h"
#include "llama-io.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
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

struct state_io : llama_io_write_i, llama_io_read_i {
    std::vector<uint8_t> bytes;
    std::vector<uint8_t> tensor_bytes;
    size_t offset = 0;

    void write(const void * src, size_t size) override {
        const auto * begin = static_cast<const uint8_t *>(src);
        bytes.insert(bytes.end(), begin, begin + size);
        offset += size;
    }

    void read(void * dst, size_t size) override {
        if (size > bytes.size() - offset) {
            throw std::runtime_error("short state");
        }
        std::memcpy(dst, bytes.data() + offset, size);
        offset += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t start, size_t size) override {
        const size_t old_size = bytes.size();
        bytes.resize(old_size + size);
        ggml_backend_tensor_get(tensor, bytes.data() + old_size, start, size);
        tensor_bytes.insert(tensor_bytes.end(), bytes.begin() + old_size, bytes.end());
        offset += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t start, size_t size) override {
        if (size > bytes.size() - offset) {
            throw std::runtime_error("short tensor state");
        }
        ggml_backend_tensor_set(tensor, bytes.data() + offset, start, size);
        offset += size;
    }

    size_t n_bytes() override { return offset; }
};

static void fill_tensors(llama_kv_cache & kv, uint8_t seed) {
    ggml_init_params params = { 2 * ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));
    llama_kv_cache::slot_info sinfo;
    sinfo.s0 = 0;
    sinfo.s1 = kv.get_n_stream() - 1;
    for (auto * tensor : { kv.get_k_storage(0), kv.get_v(ctx.get(), 0, kv.get_size(), sinfo) }) {
        std::vector<uint8_t> data(ggml_nbytes(tensor));
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = seed + i % 251;
        }
        ggml_backend_tensor_set(tensor, data.data(), 0, data.size());
        ++seed;
    }
}

static void add_tokens(llama_kv_cache & kv, llama_seq_id seq_id, llama_pos p0, uint32_t n) {
    llama_batch_allocr balloc(1);
    llama_ubatch ubatch = balloc.ubatch_reserve(n, 1);
    ubatch.seq_id_unq[0] = seq_id;
    for (uint32_t i = 0; i < n; ++i) {
        ubatch.token[i] = 1;
        ubatch.pos[i] = p0 + i;
        ubatch.n_seq_id[i] = 1;
        ubatch.seq_id[i] = &seq_id;
    }
    const auto sinfo = kv.find_slot(ubatch, false);
    GGML_ASSERT(!sinfo.empty());
    kv.apply_ubatch(sinfo, ubatch);
}

static int test_state_restore() {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    init_model(*model, 1);
    int cases = 0;
    int failures = 0;

    for (bool unified : { false, true }) {
        for (auto swa : { LLAMA_SWA_TYPE_NONE, LLAMA_SWA_TYPE_STANDARD, LLAMA_SWA_TYPE_CHUNKED }) {
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, unified, 32, 3, 64, swa, nullptr, nullptr, nullptr, nullptr);
            for (llama_state_seq_flags flags : { LLAMA_STATE_SEQ_FLAGS_NONE, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY }) {
                const bool skipped = flags == LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY && swa == LLAMA_SWA_TYPE_NONE;
                for (bool empty : { false, true }) {
                    for (llama_seq_id src = 0; src < 3; ++src) {
                        for (llama_seq_id dst = 0; dst < 3; ++dst) {
                            kv.clear(true);
                            if (!empty) {
                                add_tokens(kv, src, 2, 3);
                            }
                            fill_tensors(kv, 17);
                            state_io saved;
                            kv.state_write(saved, src, flags);
                            kv.clear(true);
                            fill_tensors(kv, 101);
                            state_io before[3];
                            for (llama_seq_id seq = 0; seq < 3; ++seq) {
                                add_tokens(kv, seq, 10 + seq * 5, 4);
                                kv.state_write(before[seq], seq);
                            }
                            saved.offset = 0;
                            kv.state_read(saved, dst, flags);
                            bool ok = saved.offset == saved.bytes.size();
                            for (llama_seq_id seq = 0; seq < 3; ++seq) {
                                const bool replaced = seq == dst && !skipped;
                                const llama_pos lo = replaced ? (empty ? -1 : 2) : 10 + seq * 5;
                                const llama_pos hi = replaced ? (empty ? -1 : 4) : 13 + seq * 5;
                                ok = ok && kv.seq_pos_min(seq) == lo && kv.seq_pos_max(seq) == hi;
                                state_io after;
                                kv.state_write(after, seq);
                                if (replaced) {
                                    ok = ok && after.tensor_bytes == saved.tensor_bytes;
                                } else {
                                    ok = ok && after.bytes == before[seq].bytes;
                                }
                            }
                            ++cases;
                            if (!ok) {
                                ++failures;
                                std::printf("RESTORE_FAIL unified=%d swa=%d flags=%u empty=%d src=%d dst=%d after=%d\n",
                                        unified, swa, flags, empty, src, dst, kv.seq_pos_max(dst));
                            }
                        }
                    }
                }
            }

            const auto check = [&](bool ok, const char * name) {
                ++cases;
                if (!ok) {
                    ++failures;
                    std::printf("RESTORE_FAIL unified=%d swa=%d case=%s\n", unified, swa, name);
                }
            };

            kv.clear(true);
            state_io whole;
            kv.state_write(whole, -1);
            add_tokens(kv, 0, 0, 3);
            add_tokens(kv, 1, 0, 3);
            whole.offset = 0;
            kv.state_read(whole, -1);
            check(kv.seq_pos_max(0) == -1 && kv.seq_pos_max(1) == -1, "whole-empty");

            state_io empty;
            kv.state_write(empty, 2);
            if (unified) {
                add_tokens(kv, 0, 0, 3);
                kv.seq_cp(0, 1, -1, -1);
                empty.offset = 0;
                kv.state_read(empty, 0);
                check(kv.seq_pos_max(0) == -1 && kv.seq_pos_max(1) == 2, "shared-sibling");
            }

            llama_kv_cache mirror(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, unified, 32, 3, 64, swa, nullptr, nullptr, nullptr, nullptr);
            add_tokens(kv, 2, 0, 3);
            add_tokens(mirror, 2, 0, 3);
            llama_kv_cache::slot_info_vec_t slots;
            empty.offset = 0;
            kv.state_read_sinfo(empty, 2, 0, &slots, nullptr);
            empty.offset = 0;
            mirror.state_read_sinfo(empty, 2, 0, nullptr, &slots);
            check(kv.seq_pos_max(2) == -1 && mirror.seq_pos_max(2) == -1, "mirrored-empty");

            add_tokens(kv, 2, 0, 3);
            state_io invalid;
            const uint32_t wrong_stream_count = 99;
            invalid.write(&wrong_stream_count, sizeof(wrong_stream_count));
            invalid.offset = 0;
            bool rejected = false;
            try {
                kv.state_read(invalid, 2);
            } catch (const std::runtime_error &) {
                rejected = true;
            }
            check(rejected && kv.seq_pos_max(2) == 2, "invalid-header");

            for (int malformed = 0; malformed < 3; ++malformed) {
                kv.clear(true);
                fill_tensors(kv, 43);
                state_io before[3];
                for (llama_seq_id seq = 0; seq < 3; ++seq) {
                    add_tokens(kv, seq, 0, 3);
                    kv.state_write(before[seq], seq);
                }
                state_io broken;
                const uint32_t streams = kv.get_n_stream();
                const uint32_t zero = 0;
                const uint32_t oversized = kv.get_size() + 1;
                broken.write(&streams, sizeof(streams));
                if (malformed != 0) {
                    for (uint32_t s = 0; s + 1 < streams; ++s) {
                        broken.write(&zero, sizeof(zero));
                    }
                }
                if (malformed == 2) {
                    broken.write(&oversized, sizeof(oversized));
                }
                broken.offset = 0;
                rejected = false;
                try {
                    kv.state_read(broken, 2);
                } catch (const std::runtime_error &) {
                    rejected = true;
                }
                bool ok = rejected;
                for (llama_seq_id seq = 0; seq < 3; ++seq) {
                    state_io after;
                    kv.state_write(after, seq);
                    // Oversized restores already clear the destination in state_clear().
                    ok = ok && (malformed == 2 && seq == 2 ? kv.seq_pos_max(seq) == -1 : after.bytes == before[seq].bytes);
                }
                check(ok, malformed == 0 ? "truncated-first-stream" : malformed == 1 ? "truncated-last-stream" : "oversized-stream");
            }
        }
    }
    std::printf("RESTORE_MATRIX cases=%d failures=%d\n", cases, failures);
    return failures == 0 ? 0 : 17;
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

    const int result = test_state_restore();
    llama_backend_free();
    return result;
}
