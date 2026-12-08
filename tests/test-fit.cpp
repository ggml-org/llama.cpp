#include "testing.h"

#include "common.h"
#include "fit.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

// minimal mock GPU backend device so --fit can be tested without real GPU hardware

struct mock_gpu_buffer_data {
    std::vector<uint8_t> data;
};

struct mock_gpu_context {
    size_t free_mem  = 0;
    size_t total_mem = 0;

    ggml_backend_buffer_type buft;
    ggml_backend_device      dev;
    ggml_backend_reg         reg;
    ggml_backend_buffer_i    buf_iface;
};

static const char * mock_buft_get_name(ggml_backend_buffer_type_t /*buft*/) {
    return "MockGPU0";
}

static void mock_buf_free(ggml_backend_buffer_t buf) {
    delete (mock_gpu_buffer_data *) buf->context;
}

static void * mock_buf_get_base(ggml_backend_buffer_t buf) {
    auto * bd = (mock_gpu_buffer_data *) buf->context;
    return bd->data.empty() ? (void *) 16 : bd->data.data();
}

static ggml_status mock_buf_init_tensor(ggml_backend_buffer_t /*buf*/, ggml_tensor * /*tensor*/) {
    return GGML_STATUS_SUCCESS;
}

static void mock_buf_set_tensor(ggml_backend_buffer_t buf, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto * bd = (mock_gpu_buffer_data *) buf->context;
    if (!bd->data.empty()) {
        std::memcpy((uint8_t *) tensor->data + offset, data, size);
    }
}

static void mock_buf_get_tensor(ggml_backend_buffer_t buf, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    auto * bd = (mock_gpu_buffer_data *) buf->context;
    if (!bd->data.empty()) {
        std::memcpy(data, (const uint8_t *) tensor->data + offset, size);
    }
}

static void mock_buf_clear(ggml_backend_buffer_t buf, uint8_t val) {
    auto * bd = (mock_gpu_buffer_data *) buf->context;
    std::fill(bd->data.begin(), bd->data.end(), val);
}

static ggml_backend_buffer_t mock_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * ctx = (mock_gpu_context *) buft->context;
    auto * bd  = new mock_gpu_buffer_data();
    bd->data.resize(size);
    return ggml_backend_buffer_init(buft, ctx->buf_iface, bd, size);
}

static size_t mock_buft_get_alignment(ggml_backend_buffer_type_t /*buft*/) {
    return 32;
}

static bool mock_buft_is_host(ggml_backend_buffer_type_t /*buft*/) {
    return false;
}

static const char * mock_backend_get_name(ggml_backend_t /*backend*/) {
    return "MockGPU0";
}

static void mock_backend_free(ggml_backend_t backend) {
    delete backend;
}

static ggml_status mock_backend_graph_compute(ggml_backend_t /*backend*/, ggml_cgraph * /*cgraph*/) {
    return GGML_STATUS_SUCCESS;
}

static const char * mock_dev_get_name(ggml_backend_dev_t /*dev*/) {
    return "MockGPU0";
}

static const char * mock_dev_get_description(ggml_backend_dev_t /*dev*/) {
    return "Mock GPU 0";
}

static void mock_dev_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    const auto * ctx = (const mock_gpu_context *) dev->context;
    *free  = ctx->free_mem;
    *total = ctx->total_mem;
}

static enum ggml_backend_dev_type mock_dev_get_type(ggml_backend_dev_t /*dev*/) {
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void mock_dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    const auto * ctx = (const mock_gpu_context *) dev->context;
    *props = {};
    props->name         = "MockGPU0";
    props->description  = "Mock GPU 0";
    props->memory_free  = ctx->free_mem;
    props->memory_total = ctx->total_mem;
    props->type         = GGML_BACKEND_DEVICE_TYPE_GPU;
}

static ggml_backend_t mock_dev_init_backend(ggml_backend_dev_t dev, const char * /*params*/) {
    auto * backend = new ggml_backend{};
    backend->device              = dev;
    backend->iface.get_name      = mock_backend_get_name;
    backend->iface.free          = mock_backend_free;
    backend->iface.graph_compute = mock_backend_graph_compute;
    return backend;
}

static ggml_backend_buffer_type_t mock_dev_get_buffer_type(ggml_backend_dev_t dev) {
    auto * ctx = (mock_gpu_context *) dev->context;
    return &ctx->buft;
}

static bool mock_dev_supports_op(ggml_backend_dev_t /*dev*/, const ggml_tensor * /*op*/) {
    return true;
}

static bool mock_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    auto * ctx = (mock_gpu_context *) dev->context;
    return buft == &ctx->buft;
}

static const char * mock_reg_get_name(ggml_backend_reg_t /*reg*/) {
    return "MockGPU";
}

static size_t mock_reg_get_device_count(ggml_backend_reg_t /*reg*/) {
    return 1;
}

static ggml_backend_dev_t mock_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    auto * ctx = (mock_gpu_context *) reg->context;
    return index == 0 ? &ctx->dev : nullptr;
}

static void init_mock_gpu(mock_gpu_context & ctx, size_t free_mem, size_t total_mem) {
    ctx.free_mem  = free_mem;
    ctx.total_mem = total_mem;

    ctx.buf_iface = {};
    ctx.buf_iface.free_buffer = mock_buf_free;
    ctx.buf_iface.get_base    = mock_buf_get_base;
    ctx.buf_iface.init_tensor = mock_buf_init_tensor;
    ctx.buf_iface.set_tensor  = mock_buf_set_tensor;
    ctx.buf_iface.get_tensor  = mock_buf_get_tensor;
    ctx.buf_iface.clear       = mock_buf_clear;

    ctx.buft = {};
    ctx.buft.context             = &ctx;
    ctx.buft.device              = &ctx.dev;
    ctx.buft.iface.get_name      = mock_buft_get_name;
    ctx.buft.iface.alloc_buffer  = mock_buft_alloc_buffer;
    ctx.buft.iface.get_alignment = mock_buft_get_alignment;
    ctx.buft.iface.is_host       = mock_buft_is_host;

    ctx.reg = {};
    ctx.reg.api_version            = GGML_BACKEND_API_VERSION;
    ctx.reg.context                = &ctx;
    ctx.reg.iface.get_name         = mock_reg_get_name;
    ctx.reg.iface.get_device_count = mock_reg_get_device_count;
    ctx.reg.iface.get_device       = mock_reg_get_device;

    ctx.dev = {};
    ctx.dev.context               = &ctx;
    ctx.dev.reg                   = &ctx.reg;
    ctx.dev.iface.get_name        = mock_dev_get_name;
    ctx.dev.iface.get_description = mock_dev_get_description;
    ctx.dev.iface.get_memory      = mock_dev_get_memory;
    ctx.dev.iface.get_type        = mock_dev_get_type;
    ctx.dev.iface.get_props       = mock_dev_get_props;
    ctx.dev.iface.init_backend    = mock_dev_init_backend;
    ctx.dev.iface.get_buffer_type = mock_dev_get_buffer_type;
    ctx.dev.iface.supports_op     = mock_dev_supports_op;
    ctx.dev.iface.supports_buft   = mock_dev_supports_buft;
}

static void set_tensor_data(ggml_tensor * tensor, void * /*userdata*/) {
    std::mt19937 gen(std::hash<std::string>{}(tensor->name));
    std::normal_distribution<float> dis(0.0f, 0.1f);
    std::vector<float> data(ggml_nelements(tensor));
    for (float & v : data) {
        v = dis(gen);
    }
    ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
}

static bool save_gemma4_model(const std::string & fname, bool moe) {
    constexpr uint32_t n_vocab = 256;
    constexpr uint32_t n_ctx   = 512;
    constexpr uint32_t n_embd  = 256;
    constexpr uint32_t n_ff    = 512;
    constexpr uint32_t n_head  = 4;
    constexpr uint32_t n_layer = 10;
    constexpr uint32_t n_head_dim = n_embd / n_head;

    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture",                   "gemma4");
    gguf_set_val_u32(meta.get(), "gemma4.vocab_size",                      n_vocab);
    gguf_set_val_u32(meta.get(), "gemma4.context_length",                  n_ctx);
    gguf_set_val_u32(meta.get(), "gemma4.embedding_length",                n_embd);
    gguf_set_val_u32(meta.get(), "gemma4.embedding_length_per_layer_input", n_embd / 2);
    gguf_set_val_u32(meta.get(), "gemma4.block_count",                     n_layer);
    gguf_set_val_u32(meta.get(), "gemma4.feed_forward_length",             n_ff);
    gguf_set_val_u32(meta.get(), "gemma4.attention.head_count",            n_head);
    gguf_set_val_u32(meta.get(), "gemma4.attention.head_count_kv",         2);
    gguf_set_val_u32(meta.get(), "gemma4.attention.key_length",            n_head_dim);
    gguf_set_val_u32(meta.get(), "gemma4.attention.value_length",          n_head_dim);
    gguf_set_val_u32(meta.get(), "gemma4.attention.key_length_swa",        n_head_dim);
    gguf_set_val_u32(meta.get(), "gemma4.attention.value_length_swa",      n_head_dim);
    gguf_set_val_u32(meta.get(), "gemma4.attention.shared_kv_layers",      5);
    gguf_set_val_u32(meta.get(), "gemma4.attention.sliding_window",        64);
    gguf_set_val_f32(meta.get(), "gemma4.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(meta.get(), "gemma4.rope.freq_base",                 10000.0f);
    gguf_set_val_f32(meta.get(), "gemma4.rope.freq_base_swa",             10000.0f);

    std::vector<uint32_t> swa_pattern(n_layer);
    for (uint32_t il = 0; il < n_layer; il++) {
        swa_pattern[il] = (il + 1) % 5 != 0;
    }
    gguf_set_arr_data(meta.get(), "gemma4.attention.sliding_window_pattern", GGUF_TYPE_UINT32, swa_pattern.data(), swa_pattern.size());

    if (moe) {
        gguf_set_val_u32(meta.get(), "gemma4.expert_count",               4);
        gguf_set_val_u32(meta.get(), "gemma4.expert_used_count",          2);
        gguf_set_val_u32(meta.get(), "gemma4.expert_feed_forward_length", n_ff);
    }

    gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "none");
    std::vector<const char *> tokens(n_vocab, "<unk>");
    gguf_set_arr_str(meta.get(), "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    std::vector<int32_t> token_types(n_vocab, 1);
    gguf_set_arr_data(meta.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(), token_types.size());

    llama_model_params mparams = llama_model_default_params();
    ggml_backend_dev_t devs[] = { nullptr };
    mparams.devices = devs;

    llama_model_ptr model(llama_model_init_from_user(meta.get(), set_tensor_data, nullptr, mparams));
    if (!model) {
        return false;
    }
    llama_model_save_to_file(model.get(), fname.c_str());
    return true;
}

struct temp_file_guard {
    std::filesystem::path path;
    ~temp_file_guard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

static const common_memory_breakdown_row * find_row(
        const std::vector<common_memory_breakdown_row> & rows,
        const std::string & name) {
    for (const auto & row : rows) {
        if (row.name == name) {
            return &row;
        }
    }
    return nullptr;
}

int main(int argc, char ** argv) {
    common_init();
    llama_backend_init();

    static mock_gpu_context mock_gpu;
    constexpr size_t MiB = 1024 * 1024;
    init_mock_gpu(mock_gpu, 24 * MiB, 32 * MiB);

    testing t(std::cout);
    if (argc >= 2) {
        t.set_filter(argv[1]);
    }

    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path();
    temp_file_guard dense_guard{ tmp_dir / "test-fit-gemma4-dense.gguf" };
    temp_file_guard moe_guard{ tmp_dir / "test-fit-gemma4-moe.gguf" };

    if (!save_gemma4_model(dense_guard.path.string(), false) ||
        !save_gemma4_model(moe_guard.path.string(), true)) {
        std::cerr << "failed to create temporary test GGUF models\n";
        return 1;
    }

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_dev_buffer_type(cpu_dev);

    t.test("dense_preserves_ot_per_layer_token_embd", [&](testing & t) {
        // force fit into layer offloading: full dense model (~18 MiB) exceeds free - margin
        mock_gpu.free_mem = 12 * MiB;
        std::vector<ggml_backend_dev_t> devs = { &mock_gpu.dev, nullptr };
        std::vector<float> tensor_split(llama_max_devices(), 0.0f);
        std::vector<llama_model_tensor_buft_override> tbo(llama_max_tensor_buft_overrides(), {nullptr, nullptr});
        tbo[0] = { "per_layer_token_embd", cpu_buft };
        std::vector<size_t> margins(llama_max_devices(), 2 * MiB);

        llama_model_params mparams = llama_model_default_params();
        mparams.devices               = devs.data();
        mparams.tensor_buft_overrides = tbo.data();

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = 256;

        const common_params_fit_status status = common_fit_params(
            { dense_guard.path.string() }, &mparams, &cparams,
            tensor_split.data(), tbo.data(), margins.data(), 256, nullptr, GGML_LOG_LEVEL_ERROR);

        t.assert_equal(COMMON_PARAMS_FIT_STATUS_SUCCESS, status);
        t.assert_true("Step 3 reduced n_gpu_layers", mparams.n_gpu_layers >= 0 && mparams.n_gpu_layers < 11);
        t.assert_true("user -ot pattern preserved at index 0",
            mparams.tensor_buft_overrides[0].pattern != nullptr &&
            std::string(mparams.tensor_buft_overrides[0].pattern) == "per_layer_token_embd");
        t.assert_true("user -ot buft preserved at index 0", mparams.tensor_buft_overrides[0].buft == cpu_buft);

        const auto rows = common_fit_measure({ dense_guard.path.string() }, &mparams, &cparams, nullptr, nullptr, GGML_LOG_LEVEL_ERROR);
        const auto * gpu_row = find_row(rows, "MockGPU0");
        t.assert_true("MockGPU0 row exists", gpu_row != nullptr);
        if (gpu_row) {
            const size_t used = gpu_row->model + gpu_row->context + gpu_row->compute;
            t.assert_true("fitted GPU usage respects target budget", used <= mock_gpu.free_mem - margins[0]);
        }
    });

    t.test("moe_preserves_ot_and_user_priority_and_accounting", [&](testing & t) {
        // force fit into MoE partial-layer offloading so fit appends its own overflow overrides
        mock_gpu.free_mem = 18 * MiB;
        std::vector<ggml_backend_dev_t> devs = { &mock_gpu.dev, nullptr };
        std::vector<float> tensor_split(llama_max_devices(), 0.0f);
        std::vector<llama_model_tensor_buft_override> tbo(llama_max_tensor_buft_overrides(), {nullptr, nullptr});
        // pin per_layer_token_embd to CPU and force blk.9.ffn_down_exps onto MockGPU0
        // blk.9.ffn_down_exps also matches fit's MoE overflow pattern, so user override must precede fit overrides
        // and its size must be accounted for in MockGPU0 memory
        std::vector<llama_model_tensor_buft_override> user_tbo = {
            { "per_layer_token_embd", cpu_buft },
            { "blk\\.9\\.ffn_down_exps", &mock_gpu.buft },
            { nullptr, nullptr },
        };
        std::vector<size_t> margins(llama_max_devices(), 2 * MiB);

        llama_model_params mparams = llama_model_default_params();
        mparams.devices               = devs.data();
        mparams.tensor_buft_overrides = user_tbo.data();

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = 256;

        const common_params_fit_status status = common_fit_params(
            { moe_guard.path.string() }, &mparams, &cparams,
            tensor_split.data(), tbo.data(), margins.data(), 256, nullptr, GGML_LOG_LEVEL_ERROR);

        t.assert_equal(COMMON_PARAMS_FIT_STATUS_SUCCESS, status);
        t.assert_true("fitted mparams points to writable tbo buffer", mparams.tensor_buft_overrides == tbo.data());
        t.assert_true("Step 3/4 set n_gpu_layers > 0", mparams.n_gpu_layers > 0);
        t.assert_true("first user override preserved",
            mparams.tensor_buft_overrides[0].pattern != nullptr &&
            std::string(mparams.tensor_buft_overrides[0].pattern) == "per_layer_token_embd" &&
            mparams.tensor_buft_overrides[0].buft == cpu_buft);
        t.assert_true("second user override preserved before fit overrides",
            mparams.tensor_buft_overrides[1].pattern != nullptr &&
            std::string(mparams.tensor_buft_overrides[1].pattern) == "blk\\.9\\.ffn_down_exps" &&
            mparams.tensor_buft_overrides[1].buft == &mock_gpu.buft);
        t.assert_true("fit appended overflow overrides after user overrides",
            mparams.tensor_buft_overrides[2].pattern != nullptr);

        const auto rows_with_user = common_fit_measure({ moe_guard.path.string() }, &mparams, &cparams, nullptr, nullptr, GGML_LOG_LEVEL_ERROR);
        const auto * gpu_with_user = find_row(rows_with_user, "MockGPU0");
        t.assert_true("MockGPU0 row exists", gpu_with_user != nullptr);
        if (gpu_with_user) {
            const size_t used = gpu_with_user->model + gpu_with_user->context + gpu_with_user->compute;
            t.assert_true("fitted GPU usage with user GPU override respects target budget", used <= mock_gpu.free_mem - margins[0]);

            // compare against moving blk.9.ffn_down_exps to CPU while keeping the rest of mparams identical
            std::vector<llama_model_tensor_buft_override> tbo_cmp(llama_max_tensor_buft_overrides(), {nullptr, nullptr});
            tbo_cmp[0] = { "blk\\.9\\.ffn_down_exps", cpu_buft };
            size_t copy_idx = 1;
            for (size_t i = 0; mparams.tensor_buft_overrides[i].pattern != nullptr && copy_idx + 1 < tbo_cmp.size(); i++) {
                tbo_cmp[copy_idx++] = mparams.tensor_buft_overrides[i];
            }
            llama_model_params mparams_cmp = mparams;
            mparams_cmp.tensor_buft_overrides = tbo_cmp.data();
            const auto rows_without_user = common_fit_measure({ moe_guard.path.string() }, &mparams_cmp, &cparams, nullptr, nullptr, GGML_LOG_LEVEL_ERROR);
            const auto * gpu_without_user = find_row(rows_without_user, "MockGPU0");
            t.assert_true("user GPU override increased MockGPU0 model bytes over CPU override",
                gpu_without_user != nullptr && gpu_with_user->model > gpu_without_user->model);
        }
    });

    t.test("common_fit_apply_with_all_cpu_override_no_div_zero", [&](testing & t) {
        // force mem[0] > targets[0] even at 0 layers while all tensors are pinned to CPU
        mock_gpu.free_mem = 2 * MiB;
        common_params params;
        params.fit_params         = true;
        params.fit_params_min_ctx = 256;
        params.fit_params_target.assign(llama_max_devices(), 4 * MiB);
        params.n_ctx              = 256;
        params.model.path         = dense_guard.path.string();
        params.devices            = { &mock_gpu.dev, nullptr };
        params.tensor_buft_overrides.push_back({ ".*", cpu_buft });
        params.tensor_buft_overrides.push_back({ nullptr, nullptr });

        auto mparams = common_model_params_to_llama(params);
        auto cparams = common_context_params_to_llama(params);
        common_fit_apply(params, mparams, cparams);

        t.assert_equal(int32_t(0), mparams.n_gpu_layers);
        t.assert_true("user .*=CPU override preserved after common_fit_apply",
            mparams.tensor_buft_overrides != nullptr &&
            mparams.tensor_buft_overrides[0].pattern != nullptr &&
            std::string(mparams.tensor_buft_overrides[0].pattern) == ".*" &&
            mparams.tensor_buft_overrides[0].buft == cpu_buft);
    });

    t.test("common_measure_memory_unpadded_ot_n_ctx_zero", [&](testing & t) {
        mock_gpu.free_mem  = 64 * MiB;
        mock_gpu.total_mem = 64 * MiB;
        common_params params;
        params.fit_params         = true;
        params.fit_params_min_ctx = 256;
        params.fit_params_target.assign(llama_max_devices(), 2 * MiB);
        params.n_ctx              = 0;
        params.model.path         = dense_guard.path.string();
        params.devices            = { &mock_gpu.dev, nullptr };
        params.tensor_buft_overrides = {
            { "per_layer_token_embd", cpu_buft },
            { nullptr, nullptr },
        };

        const common_memory_reports reports = common_measure_memory(params);

        t.assert_equal(uint32_t(512), reports.n_ctx_train);
        t.assert_equal(uint32_t(256), reports.n_ctx_min);
        t.assert_true("max context exceeds min context", reports.n_ctx_max > reports.n_ctx_min);
        t.assert_true("info_min has rows", !reports.info_min.empty());
        const auto * host_min = find_row(reports.info_min, "Host");
        t.assert_true("user -ot rule applied in info_min", host_min != nullptr && host_min->model > 0);
        t.assert_true("user -ot rule preserved after common_measure_memory",
            !params.tensor_buft_overrides.empty() &&
            params.tensor_buft_overrides[0].pattern != nullptr &&
            std::string(params.tensor_buft_overrides[0].pattern) == "per_layer_token_embd" &&
            params.tensor_buft_overrides[0].buft == cpu_buft);
    });

    llama_backend_free();
    return t.summary();
}
