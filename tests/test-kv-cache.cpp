#include "llama-kv-cache.h"
#include "llama-model.h"
#include "llama-io.h"
#include "gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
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

struct padding_env {
    bool present;
    std::string previous;

    padding_env() {
        const char * value = std::getenv("LLAMA_KV_PADDING");
        present = value != nullptr;
        previous = value ? value : "";
    }

    static void set(const char * value) {
#ifdef _WIN32
        GGML_ASSERT(_putenv_s("LLAMA_KV_PADDING", value ? value : "") == 0);
#else
        GGML_ASSERT(value ? setenv("LLAMA_KV_PADDING", value, 1) == 0 : unsetenv("LLAMA_KV_PADDING") == 0);
#endif
    }

    ~padding_env() {
        set(present ? previous.c_str() : nullptr);
    }
};

static std::unique_ptr<llama_model> padding_model(ggml_backend_dev_t dev, llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER) {
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture", "llama");
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "none");
    gguf_set_val_u32(meta.get(), "llama.vocab_size", 32);
    gguf_set_val_u32(meta.get(), "llama.context_length", 64);
    gguf_set_val_u32(meta.get(), "llama.embedding_length", 64);
    gguf_set_val_u32(meta.get(), "llama.feed_forward_length", 64);
    gguf_set_val_u32(meta.get(), "llama.block_count", 3);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count", 1);
    gguf_set_val_f32(meta.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    ggml_backend_dev_t devices[] = { dev, nullptr };
    auto params = llama_model_default_params();
    params.devices = devices;
    params.split_mode = split_mode;
    params.n_gpu_layers = dev ? 99 : 0;
    params.no_alloc = true;
    std::unique_ptr<llama_model> model(llama_model_init_from_user(meta.get(), [](ggml_tensor *, void *) {}, nullptr, params));
    GGML_ASSERT(model);
    return model;
}

static void test_padding_layout(ggml_backend_dev_t dev) {
    padding_env env;
    auto model = padding_model(dev);
    const auto original = model->hparams;
    auto & hp = model->hparams;
    auto geometry = [&](uint32_t d, uint32_t hq, uint32_t hkv) {
        hp = original;
        hp.n_embd_head_k_full = hp.n_embd_head_v_full = d;
        hp.n_embd_head_k_swa = hp.n_embd_head_v_swa = d;
        hp.n_head_arr.fill(hq);
        hp.n_head_kv_arr.fill(hkv);
    };
    auto check = [&](bool no_alloc, bool offload, bool transposed, ggml_type tk, ggml_type tv, bool selected,
                     const llama_memory_i::layer_reuse_cb & reuse = nullptr,
                     const llama_memory_i::layer_filter_cb & filter = nullptr,
                     bool indexer = false, const char * directory = nullptr) {
        llama_kv_cache kv(*model, no_alloc, hp, tk, tv, transposed, offload, false, 32, 3, 0,
                LLAMA_SWA_TYPE_NONE, nullptr, filter, reuse, nullptr, "", indexer, directory);
        ggml_context_ptr ctx(ggml_init({64 * ggml_tensor_overhead(), nullptr, true}));
        for (uint32_t il : kv.get_layer_ids()) {
            auto * k = kv.get_k_storage(il);
            const bool padded = dev && selected && il < hp.n_layer() && !hp.is_swa(il) && !hp.is_recr(il);
            const size_t row = ggml_row_size(tk, hp.n_embd_k_gqa(il));
            GGML_ASSERT(k->ne[0] == hp.n_embd_k_gqa(il) && k->ne[1] == 32 && k->ne[2] == 3);
            GGML_ASSERT(k->nb[1] == row + (padded ? 128 : 0));
            GGML_ASSERT(k->nb[2] == 32 * k->nb[1]);
            GGML_ASSERT(bool(k->view_src) == padded);
            if (!transposed) {
                llama_kv_cache::slot_info slot;
                slot.s0 = slot.s1 = 1;
                auto * v = kv.get_v(ctx.get(), il, 32, slot);
                const size_t vrow = ggml_row_size(tv, hp.n_embd_v_gqa(il));
                GGML_ASSERT(v->nb[2] == vrow + (padded ? 128 : 0));
                GGML_ASSERT(v->nb[3] == 32 * v->nb[2]);
                GGML_ASSERT(v->view_offs == v->nb[3]);
                auto * key = kv.get_k(ctx.get(), il, 32, slot);
                GGML_ASSERT(key->nb[2] == k->nb[1] && key->view_offs == k->nb[2]);
                auto * input = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, hp.n_embd_head_k(il), hp.n_head_kv(il), 1);
                auto * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, 1);
                auto * copy = kv.cpy_k(ctx.get(), input, ids, il, slot);
                GGML_ASSERT(copy->src[2]->ne[1] == 96 && copy->src[2]->nb[1] == k->nb[1]);
                auto * value_input = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, hp.n_embd_head_v(il), hp.n_head_kv(il), 1);
                auto * value_copy = kv.cpy_v(ctx.get(), value_input, ids, il, slot);
                GGML_ASSERT(value_copy->src[2]->ne[1] == 96 && value_copy->src[2]->nb[1] == v->nb[2]);
            }
        }
    };
    struct shape { uint32_t d, hq, hkv; bool selected; };
    const shape shapes[] = {
        {64, 32, 32, true}, {128, 16, 8, true}, {128, 24, 8, true}, {128, 32, 8, true},
        {128, 16, 16, true}, {128, 32, 16, true}, {128, 48, 16, true}, {128, 64, 16, true},
        {256, 8, 4, true}, {256, 16, 4, true}, {256, 16, 8, true}, {256, 32, 8, true},
        {64, 16, 16, false}, {64, 64, 32, false}, {128, 8, 8, false}, {128, 40, 8, false},
        {128, 15, 8, false}, {128, 80, 16, false}, {128, 8, 4, false}, {256, 4, 4, false},
        {256, 8, 8, false}, {256, 12, 4, false}, {256, 24, 8, false}, {80, 32, 16, false},
    };
    for (const char * value : {static_cast<const char *>(nullptr), "1"}) {
        padding_env::set(value);
        for (const auto & shape : shapes) {
            geometry(shape.d, shape.hq, shape.hkv);
            check(true, dev != nullptr, false, GGML_TYPE_F16, GGML_TYPE_F16, shape.selected);
            check(false, dev != nullptr, false, GGML_TYPE_F16, GGML_TYPE_F16, shape.selected);
        }
    }
    geometry(128, 32, 8);
    const char * disabled_values[] = {
#ifndef _WIN32
        "", // _putenv_s removes the variable for an empty value.
#endif
        "0", "v1", "true", "01", "1 ", "2", "-1"
    };
    for (const char * value : disabled_values) {
        padding_env::set(value);
        uint32_t reuse_calls = 0;
        check(true, dev != nullptr, false, GGML_TYPE_F16, GGML_TYPE_F16, false,
                [&](uint32_t) { ++reuse_calls; return -1; });
        GGML_ASSERT(reuse_calls == hp.n_layer_all);
    }
    padding_env::set("1");
    check(true, false, false, GGML_TYPE_F16, GGML_TYPE_F16, false);
    check(true, dev != nullptr, true, GGML_TYPE_F16, GGML_TYPE_F16, false);
    check(true, dev != nullptr, false, GGML_TYPE_F32, GGML_TYPE_F16, false);
    check(true, dev != nullptr, false, GGML_TYPE_F16, GGML_TYPE_F32, false);
    check(true, dev != nullptr, false, GGML_TYPE_F16, GGML_TYPE_F16, false, nullptr, nullptr, true);
    check(true, dev != nullptr, false, GGML_TYPE_F16, GGML_TYPE_F16, false, nullptr, nullptr, false, "unused-no-alloc");
    hp.n_embd_head_v_full = 64;
    check(true, dev != nullptr, false, GGML_TYPE_F16, GGML_TYPE_F16, false);
    geometry(128, 32, 8);
    hp.is_swa_impl[1] = true;
    hp.is_recr_impl[2] = true;
    check(true, dev != nullptr, false, GGML_TYPE_F16, GGML_TYPE_F16, true);
    geometry(128, 32, 8);
    hp.n_layer_nextn = 1;
    check(true, dev != nullptr, false, GGML_TYPE_F16, GGML_TYPE_F16, true);
    geometry(128, 32, 8);
    hp.kv_source_impl[1] = 0;
    check(true, dev != nullptr, false, GGML_TYPE_F16, GGML_TYPE_F16, false, nullptr,
            [](uint32_t il) { return il == 0; });
    geometry(128, 32, 8);
    check(true, dev != nullptr, false, GGML_TYPE_F16, GGML_TYPE_F16, false,
            [](uint32_t il) { return il == 1 ? 0 : -1; }, [](uint32_t il) { return il < 2; });
    for (uint32_t hkv : {8u, 16u}) {
        geometry(128, 32, hkv);
        const size_t logical = 2 * 128 * hkv;
        const size_t pitch = logical + 128;
        for (uint32_t streams : {1u, 3u}) {
            const uint32_t last_safe = (INT32_MAX / (pitch / sizeof(ggml_fp16_t)) / streams / 256) * 256;
            for (uint32_t cells : {last_safe, last_safe + 256}) {
                llama_kv_cache kv(*model, true, hp, GGML_TYPE_F16, GGML_TYPE_F16, false, dev != nullptr,
                        streams == 1, cells, streams, 0, LLAMA_SWA_TYPE_NONE, nullptr,
                        [](uint32_t il) { return il == 0; }, nullptr, nullptr);
                const bool padded = dev && cells == last_safe;
                GGML_ASSERT(kv.get_k_storage(0)->nb[1] == (padded ? pitch : logical));
            }
        }
    }
    std::printf("KV padding constructor/layout tests passed (%s)\n", dev ? ggml_backend_dev_name(dev) : "CPU compact fallback");
}

static void test_padding_tensor_split() {
    padding_env env;
    auto * cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu);
    // Exercise tensor-split placement without requiring multiple physical GPUs.
    auto model = padding_model(cpu, LLAMA_SPLIT_MODE_TENSOR);
    auto & hp = model->hparams;
    hp.n_embd_head_k_full = hp.n_embd_head_v_full = 128;
    hp.n_head_arr.fill(32);
    hp.n_head_kv_arr.fill(8);

    for (const char * value : {static_cast<const char *>(nullptr), "1", "0"}) {
        padding_env::set(value);
        // Nontransposed F16 K/V is the flash-attention cache layout.
        llama_kv_cache kv(*model, true, hp, GGML_TYPE_F16, GGML_TYPE_F16, false, true, false, 32, 3, 0,
                LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
        ggml_context_ptr ctx(ggml_init({32 * ggml_tensor_overhead(), nullptr, true}));
        GGML_ASSERT(kv.get_layer_ids().size() == 3);
        for (uint32_t il : kv.get_layer_ids()) {
            auto * dev = model->dev_layer(il);
            GGML_ASSERT(dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_META);
            GGML_ASSERT(ggml_backend_dev_backend_reg(dev) == nullptr);
            auto * k = kv.get_k_storage(il);
            GGML_ASSERT(ggml_backend_buft_get_device(ggml_backend_buffer_get_type(k->buffer)) == dev);
            GGML_ASSERT(k->ne[0] == 1024 && k->ne[1] == 32 && k->ne[2] == 3);
            GGML_ASSERT(k->nb[1] == 2048 && k->nb[2] == 65536);
            GGML_ASSERT(!k->view_src && ggml_is_contiguous(k));
            llama_kv_cache::slot_info slot;
            slot.s0 = slot.s1 = 1;
            for (auto * view : {kv.get_k(ctx.get(), il, 32, slot), kv.get_v(ctx.get(), il, 32, slot)}) {
                GGML_ASSERT(view->ne[0] == 128 && view->ne[1] == 8 && view->ne[2] == 32 && view->ne[3] == 1);
                GGML_ASSERT(view->nb[0] == 2 && view->nb[1] == 256 && view->nb[2] == 2048 && view->nb[3] == 65536);
                GGML_ASSERT(view->view_offs == 65536);
            }
        }
    }
    std::printf("KV padding tensor-split compact fallback passed (default/on/off, 3 layers, 3 streams)\n");
}

struct cache_state_writer : llama_io_write_i {
    std::vector<uint8_t> data;
    bool count_only = false;
    size_t bytes = 0;

    void write(const void * src, size_t size) override {
        if (!count_only) {
            const auto * ptr = static_cast<const uint8_t *>(src);
            data.insert(data.end(), ptr, ptr + size);
        }
        bytes += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (!count_only) {
            const size_t begin = data.size();
            data.resize(begin + size);
            ggml_backend_tensor_get(tensor, data.data() + begin, offset, size);
        }
        bytes += size;
    }

    size_t n_bytes() override { return bytes; }
};

struct cache_state_reader : llama_io_read_i {
    struct pending_write { ggml_tensor * tensor; size_t offset, begin, size; };
    const std::vector<uint8_t> & data;
    size_t pos = 0;
    std::vector<pending_write> pending;

    explicit cache_state_reader(const std::vector<uint8_t> & data) : data(data) {}

    void read(void * dst, size_t size) override {
        if (size > data.size() - pos) {
            throw std::runtime_error("truncated test cache state");
        }
        if (dst) {
            std::memcpy(dst, data.data() + pos, size);
        }
        pos += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        const size_t begin = pos;
        read(nullptr, size);
        pending.push_back({tensor, offset, begin, size});
    }

    void discard() override { pending.clear(); }
    size_t n_bytes() override { return pos; }

    void commit() {
        for (const auto & item : pending) {
            ggml_backend_tensor_set(item.tensor, data.data() + item.begin, item.offset, item.size);
        }
        pending.clear();
    }
};

static void test_padding_state(ggml_backend_dev_t dev) {
    padding_env env;
    auto model = padding_model(dev);
    auto & hp = model->hparams;
    hp.n_embd_head_k_full = hp.n_embd_head_v_full = 128;
    hp.n_head_arr.fill(32);
    hp.n_head_kv_arr.fill(8);
    auto make_cache = [&](bool padded) {
        padding_env::set(padded ? nullptr : "0");
        return std::make_unique<llama_kv_cache>(*model, false, hp, GGML_TYPE_F16, GGML_TYPE_F16,
                false, dev != nullptr, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr,
                [](uint32_t il) { return il == 0; }, nullptr, nullptr);
    };
    auto tensors = [&](llama_kv_cache & kv, ggml_context * ctx) {
        llama_kv_cache::slot_info slot;
        slot.s0 = slot.s1 = 0;
        auto * view = kv.get_v(ctx, 0, 32, slot);
        auto * value = ggml_view_2d(ctx, view, 1024, 32, view->nb[2], 0);
        return std::vector<ggml_tensor *>{kv.get_k_storage(0), value};
    };
    auto fill = [](const std::vector<ggml_tensor *> & tensors, float value) {
        for (auto * tensor : tensors) {
            auto * owner = tensor->view_src ? tensor->view_src : tensor;
            std::vector<ggml_fp16_t> data(ggml_nelements(owner), ggml_fp32_to_fp16(value));
            ggml_backend_tensor_set(owner, data.data(), 0, ggml_nbytes(owner));
        }
    };
    auto check_slack = [](const std::vector<ggml_tensor *> & tensors, float value) {
        for (auto * tensor : tensors) {
            if (tensor->nb[1] == 2048) {
                continue;
            }
            auto * owner = tensor->view_src;
            GGML_ASSERT(owner && tensor->nb[1] == 2176);
            std::vector<ggml_fp16_t> data(ggml_nelements(owner));
            ggml_backend_tensor_get(owner, data.data(), 0, ggml_nbytes(owner));
            for (size_t row = 0; row < 32; ++row) {
                for (size_t col = 1024; col < 1088; ++col) {
                    GGML_ASSERT(data[row * 1088 + col] == ggml_fp32_to_fp16(value));
                }
            }
        }
    };
    auto save = [](llama_kv_cache & kv, llama_seq_id seq) {
        cache_state_writer out;
        kv.state_write(out, seq);
        cache_state_writer count;
        count.count_only = true;
        kv.state_write(count, seq);
        GGML_ASSERT(count.n_bytes() == out.data.size());
        return out.data;
    };
    for (bool fragmented : {false, true}) {
        for (bool source_padded : {false, true}) {
            auto source = make_cache(source_padded);
            llama_seq_id seq = 0;
            llama_seq_id * seq_ptr = &seq;
            llama_pos pos[] = {0, 1, 2, 3, 4, 5, 6, 7};
            int32_t n_seq_id[] = {1, 1, 1, 1, 1, 1, 1, 1};
            llama_seq_id * seq_ids[] = {seq_ptr, seq_ptr, seq_ptr, seq_ptr, seq_ptr, seq_ptr, seq_ptr, seq_ptr};
            llama_ubatch batch = {};
            batch.n_tokens = batch.n_seq_tokens = 8;
            batch.n_seqs = batch.n_seqs_unq = batch.n_pos = 1;
            batch.pos = pos;
            batch.n_seq_id = n_seq_id;
            batch.seq_id = seq_ids;
            batch.seq_id_unq = &seq;
            const auto slot = source->find_slot(batch, false);
            GGML_ASSERT(!slot.empty());
            source->apply_ubatch(slot, batch);
            if (fragmented) {
                GGML_ASSERT(source->seq_rm(0, 2, 5));
            }
            ggml_context_ptr ctx(ggml_init({32 * ggml_tensor_overhead(), nullptr, true}));
            auto source_tensors = tensors(*source, ctx.get());
            fill(source_tensors, 0.25f);
            for (size_t i = 0; i < source_tensors.size(); ++i) {
                auto * tensor = source_tensors[i];
                for (size_t row = 0; row < 8; ++row) {
                    std::vector<ggml_fp16_t> data(1024, ggml_fp32_to_fp16(float(1 + i * 8 + row) / 32));
                    ggml_backend_tensor_set(tensor, data.data(), row * tensor->nb[1], 2048);
                }
            }
            for (llama_seq_id saved_seq : {-1, 0}) {
                const auto blob = save(*source, saved_seq);
                for (bool target_padded : {false, true}) {
                    auto target = make_cache(target_padded);
                    ggml_context_ptr target_ctx(ggml_init({32 * ggml_tensor_overhead(), nullptr, true}));
                    auto target_tensors = tensors(*target, target_ctx.get());
                    fill(target_tensors, -0.25f);
                    cache_state_reader reader(blob);
                    target->state_read(reader, saved_seq);
                    GGML_ASSERT(reader.n_bytes() == blob.size() && !reader.pending.empty());
                    std::vector<ggml_fp16_t> before(1024);
                    ggml_backend_tensor_get(target_tensors[0], before.data(), 0, 2048);
                    const auto initial = ggml_fp32_to_fp16(saved_seq == -1 ? 0.0f : -0.25f);
                    GGML_ASSERT(std::all_of(before.begin(), before.end(), [&](ggml_fp16_t value) { return value == initial; }));
                    reader.commit();
                    check_slack(target_tensors, saved_seq == -1 ? 0.0f : -0.25f);
                    check_slack(source_tensors, 0.25f);
                    GGML_ASSERT(save(*target, saved_seq) == blob);
                    GGML_ASSERT(target->seq_pos_max(0) == 7);

                    auto truncated = blob;
                    truncated.pop_back();
                    cache_state_reader bad(truncated);
                    bool failed = false;
                    try {
                        target->state_read(bad, saved_seq);
                    } catch (const std::exception &) {
                        failed = true;
                        bad.discard();
                    }
                    GGML_ASSERT(failed && bad.pending.empty() && target->seq_pos_max(0) == -1);
                    cache_state_reader again(blob);
                    target->state_read(again, saved_seq);
                    again.commit();
                    GGML_ASSERT(save(*target, saved_seq) == blob);
                    target->state_clear(saved_seq);
                    GGML_ASSERT(target->seq_pos_max(0) == -1);
                    check_slack(target_tensors, saved_seq == -1 ? 0.0f : -0.25f);
                    ggml_backend_tensor_get(target_tensors[0], before.data(), 0, 2048);
                    GGML_ASSERT(std::all_of(before.begin(), before.end(), [](ggml_fp16_t value) { return value == 0; }));
                }
            }
        }
    }
    std::printf("KV padding state tests passed (%s)\n", dev ? ggml_backend_dev_name(dev) : "CPU compact fallback");
}

int main(int argc, char ** argv) {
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

    test_padding_layout(nullptr);
    test_padding_tensor_split();
    test_padding_state(nullptr);
    if (argc == 3 && std::strcmp(argv[1], "--padding-device") == 0) {
        ggml_backend_load_all();
        auto * dev = ggml_backend_dev_by_name(argv[2]);
        GGML_ASSERT(dev);
        auto reg = ggml_backend_dev_backend_reg(dev);
        using supports_fn = bool (*)(ggml_backend_dev_t);
        auto supports = (supports_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_supports_kv_padding");
        GGML_ASSERT(supports && supports(dev));
        test_padding_layout(dev);
        test_padding_state(dev);
    } else {
        GGML_ASSERT(argc == 1);
    }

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

    llama_backend_free();
    return 0;
}
