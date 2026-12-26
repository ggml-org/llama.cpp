#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "mtmd-impl.h"
#include "mtmd-timestamps.h"

#include <cinttypes>
#include <cstdarg>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <random>
#include <regex>
#include <string>
#include <vector>

// end-to-end test of the mtmd projectors with random weights, see tools/mtmd/README-dev.md
// for each projector:
//   - build a small mmproj from a hand-written table of hparams and tensor shapes, write it to a temp GGUF
//   - load it on each backend, then encode a set of inputs (image sizes up to the default cap, audio lengths),
//     run an audio stream, or drive a few audio generation steps
//   - check that no step grows the compute buffers reserved by the warmup (no realloc)
//   - check that the outputs are finite and match the CPU output (NMSE)
// a case with tm.todo set is a known failure, it is skipped

//
// random data
//

// M_PI is not defined on Windows without _USE_MATH_DEFINES
static const float TEST_PI = 3.14159265358979323846f;

static std::vector<float> g_normal_pool;
static const size_t NORMAL_POOL_SIZE = 4 * 1024 * 1024;

static void init_normal_pool(size_t seed) {
    g_normal_pool.resize(NORMAL_POOL_SIZE);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (float & v : g_normal_pool) {
        v = dist(gen);
    }
}

// a draw keyed on the name, so that each tensor gets the same values on every run
static void fill_normal(float * dst, size_t n, const std::string & key, float mean, float stdev) {
    const size_t start = std::hash<std::string>{}(key) % NORMAL_POOL_SIZE;
    for (size_t i = 0; i < n; i++) {
        dst[i] = mean + stdev * g_normal_pool[(start + i) % NORMAL_POOL_SIZE];
    }
}

// normalized mean squared error = mse(a, b) / mse(a, 0)
static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;
    for (size_t i = 0; i < a.size(); i++) {
        mse_a_b += (a[i] - b[i]) * (a[i] - b[i]);
        mse_a_0 += a[i] * a[i];
    }
    return mse_a_b / mse_a_0;
}

//
// mmproj writer
//

struct mmproj_writer {
    gguf_context_ptr gguf;
    std::vector<ggml_context_ptr> ctxs; // tensor data must stay alive until the file is written
    float stdev = 0.05f;

    mmproj_writer() : gguf(gguf_init_empty()) {}

    void kv(const std::string & key, uint32_t     v) { gguf_set_val_u32 (gguf.get(), key.c_str(), v); }
    void kv(const std::string & key, int32_t      v) { gguf_set_val_i32 (gguf.get(), key.c_str(), v); }
    void kv(const std::string & key, float        v) { gguf_set_val_f32 (gguf.get(), key.c_str(), v); }
    void kv(const std::string & key, bool         v) { gguf_set_val_bool(gguf.get(), key.c_str(), v); }
    void kv(const std::string & key, const char * v) { gguf_set_val_str (gguf.get(), key.c_str(), v); }
    void kv(const std::string & key, const std::vector<float> & v) {
        gguf_set_arr_data(gguf.get(), key.c_str(), GGUF_TYPE_FLOAT32, v.data(), v.size());
    }
    void kv(const std::string & key, const std::vector<int32_t> & v) {
        gguf_set_arr_data(gguf.get(), key.c_str(), GGUF_TYPE_INT32, v.data(), v.size());
    }

    // mean = 1 for norm weights, so the activations keep their scale
    // returns the data, written to the file at the end, so that a case can set some values
    float * tensor(const std::string & name, const std::vector<int64_t> & ne, float mean = 0.0f) {
        GGML_ASSERT(!ne.empty() && ne.size() <= 4);
        ggml_init_params params = {
            /*.mem_size   =*/ ggml_tensor_overhead() + sizeof(float),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ false,
        };
        int64_t n = 1;
        for (int64_t v : ne) {
            n *= v;
        }
        params.mem_size += n * sizeof(float);
        ggml_context * ctx = ggml_init(params);
        ctxs.emplace_back(ctx);
        int64_t dims[4] = {1, 1, 1, 1};
        for (size_t i = 0; i < ne.size(); i++) {
            dims[i] = ne[i];
        }
        ggml_tensor * t = ggml_new_tensor(ctx, GGML_TYPE_F32, (int) ne.size(), dims);
        ggml_set_name(t, name.c_str());
        fill_normal((float *) t->data, n, name, mean, stdev);
        gguf_add_tensor(gguf.get(), t);
        return (float *) t->data;
    }

    void norm(const std::string & name, int64_t n) {
        tensor(name, {n}, 1.0f);
    }
};

static std::string fmt(const char * f, ...) {
    va_list ap;
    va_start(ap, f);
    char buf[256];
    vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

//
// shared blocks
//

struct vit_opts {
    bool ln_bias   = true;  // false: RMS norm
    bool qkv_bias  = true;
    bool k_bias    = true;  // whisper has no k bias
    bool o_bias    = true;
    bool ffn_gate  = false;
    bool ffn_bias  = true;
    bool post_ln   = true;
};

static void add_vit(mmproj_writer & w, const char * prefix, int n_layer, int64_t n_embd, int64_t n_ff, const vit_opts & o) {
    for (int il = 0; il < n_layer; il++) {
        for (const char * x : {"q", "k", "v"}) {
            w.tensor(fmt("%s.blk.%d.attn_%s.weight", prefix, il, x), {n_embd, n_embd});
            const bool bias = o.qkv_bias && (o.k_bias || strcmp(x, "k") != 0);
            if (bias) {
                w.tensor(fmt("%s.blk.%d.attn_%s.bias", prefix, il, x), {n_embd});
            }
        }
        w.tensor(fmt(TN_ATTN_OUTPUT, prefix, il, "weight"), {n_embd, n_embd});
        if (o.o_bias) {
            w.tensor(fmt(TN_ATTN_OUTPUT, prefix, il, "bias"), {n_embd});
        }
        w.norm(fmt(TN_LN_1, prefix, il, "weight"), n_embd);
        w.norm(fmt(TN_LN_2, prefix, il, "weight"), n_embd);
        if (o.ln_bias) {
            w.tensor(fmt(TN_LN_1, prefix, il, "bias"), {n_embd});
            w.tensor(fmt(TN_LN_2, prefix, il, "bias"), {n_embd});
        }
        w.tensor(fmt(TN_FFN_UP,   prefix, il, "weight"), {n_embd, n_ff});
        w.tensor(fmt(TN_FFN_DOWN, prefix, il, "weight"), {n_ff, n_embd});
        if (o.ffn_gate) {
            w.tensor(fmt(TN_FFN_GATE, prefix, il, "weight"), {n_embd, n_ff});
        }
        if (o.ffn_bias) {
            w.tensor(fmt(TN_FFN_UP,   prefix, il, "bias"), {n_ff});
            w.tensor(fmt(TN_FFN_DOWN, prefix, il, "bias"), {n_embd});
            if (o.ffn_gate) {
                w.tensor(fmt(TN_FFN_GATE, prefix, il, "bias"), {n_ff});
            }
        }
    }
    if (o.post_ln) {
        w.norm(fmt(TN_LN_POST, prefix, "weight"), n_embd);
        if (o.ln_bias) {
            w.tensor(fmt(TN_LN_POST, prefix, "bias"), {n_embd});
        }
    }
}

struct enc_hparams {
    uint32_t n_embd  = 64;
    uint32_t n_head  = 2;
    uint32_t n_ff    = 128;
    uint32_t n_layer = 2;
    uint32_t n_proj  = 128; // output size, also the text model n_embd
    float    eps     = 1e-6f;
};

// mixed = true for an mmproj with several modalities, each has its own projector type key
static void add_vision_kv(mmproj_writer & w, projector_type proj, const enc_hparams & hp, uint32_t image_size, uint32_t patch_size, bool mixed = false) {
    w.kv(KEY_HAS_VISION_ENC, true);
    w.kv(mixed ? KEY_VISION_PROJ_TYPE : KEY_PROJ_TYPE, PROJECTOR_TYPE_NAMES[proj].c_str());
    w.kv(fmt(KEY_N_EMBD,         "vision"), hp.n_embd);
    w.kv(fmt(KEY_N_HEAD,         "vision"), hp.n_head);
    w.kv(fmt(KEY_N_FF,           "vision"), hp.n_ff);
    w.kv(fmt(KEY_N_BLOCK,        "vision"), hp.n_layer);
    w.kv(fmt(KEY_PROJ_DIM,       "vision"), hp.n_proj);
    w.kv(fmt(KEY_LAYER_NORM_EPS, "vision"), hp.eps);
    w.kv(KEY_IMAGE_SIZE, image_size);
    w.kv(KEY_PATCH_SIZE, patch_size);
    w.kv(KEY_IMAGE_MEAN, std::vector<float>{0.5f, 0.5f, 0.5f});
    w.kv(KEY_IMAGE_STD,  std::vector<float>{0.5f, 0.5f, 0.5f});
}

static void add_audio_kv(mmproj_writer & w, projector_type proj, const enc_hparams & hp, uint32_t n_mel, bool mixed = false) {
    w.kv(KEY_HAS_AUDIO_ENC, true);
    w.kv(mixed ? KEY_AUDIO_PROJ_TYPE : KEY_PROJ_TYPE, PROJECTOR_TYPE_NAMES[proj].c_str());
    w.kv(fmt(KEY_N_EMBD,         "audio"), hp.n_embd);
    w.kv(fmt(KEY_N_HEAD,         "audio"), hp.n_head);
    w.kv(fmt(KEY_N_FF,           "audio"), hp.n_ff);
    w.kv(fmt(KEY_N_BLOCK,        "audio"), hp.n_layer);
    w.kv(fmt(KEY_PROJ_DIM,       "audio"), hp.n_proj);
    w.kv(fmt(KEY_LAYER_NORM_EPS, "audio"), hp.eps);
    w.kv(KEY_A_NUM_MEL_BINS, n_mel);
}

static void add_gen_audio_kv(mmproj_writer & w, projector_type proj, const enc_hparams & hp, bool mixed = false) {
    w.kv(KEY_HAS_GEN_AUDIO_ENC, true);
    w.kv(mixed ? KEY_GEN_AUDIO_PROJ_TYPE : KEY_PROJ_TYPE, PROJECTOR_TYPE_NAMES[proj].c_str());
    w.kv(fmt(KEY_N_EMBD,         "gen.audio"), hp.n_embd);
    w.kv(fmt(KEY_N_HEAD,         "gen.audio"), hp.n_head);
    w.kv(fmt(KEY_N_FF,           "gen.audio"), hp.n_ff);
    w.kv(fmt(KEY_N_BLOCK,        "gen.audio"), hp.n_layer);
    w.kv(fmt(KEY_PROJ_DIM,       "gen.audio"), hp.n_proj);
    w.kv(fmt(KEY_LAYER_NORM_EPS, "gen.audio"), hp.eps);
}

//
// projector tables
//

static bool test_cohere_ctc_output(mtmd_context * ctx, std::vector<float> & out);

struct test_model {
    uint32_t n_embd_out = 0;     // n_embd of the text model
    bool     vision     = false; // encode images
    bool     audio      = false; // encode audio clips
    bool     stream     = false; // run an mtmd_audio_stream
    bool     text_mrope = false; // the text model uses M-RoPE
    bool     test_decode = false;
    bool     test_batch = false;
    bool     test_batch_shapes = false;
    bool     enable_word_timestamps = false;
    std::vector<int64_t> ctc_weight_shape;
    std::vector<int64_t> ctc_bias_shape;

    // optional overrides of the inputs, see make_inputs()
    std::vector<std::pair<int, int>> image_sizes;
    std::vector<float>               audio_seconds;

    // audio generation: run a few steps with fixed inputs, append the outputs to out
    // the outputs are compared across backends, so they must not depend on random sampling
    std::function<bool(mtmd_context * ctx, std::vector<float> & out)> gen;
    bool test_special_tokens = false;

    // non-empty: the case is known to fail, it is skipped and the reason is printed
    std::string todo;

    // max NMSE of a backend vs CPU
    double nmse_max = 1e-4;
};

//
// group g1: dynamic-resolution vision (qwen-vl like)
//

struct g1_vit_opts {
    vit_opts base;
    bool    qkv_fused = false;
    int64_t n_embd_kv = 0;     // GQA: k/v width, 0 = n_embd
    int64_t qk_norm   = 0;     // q/k norm size: 0 = none
    bool    qk_norm_b = false;
};

// like add_vit, with fused qkv, GQA and q/k norm
static void g1_add_vit(mmproj_writer & w, const char * prefix, int n_layer, int64_t n_embd, int64_t n_ff, const g1_vit_opts & g) {
    const vit_opts & o = g.base;
    const int64_t n_kv = g.n_embd_kv > 0 ? g.n_embd_kv : n_embd;
    if (!g.qkv_fused && n_kv == n_embd && g.qk_norm == 0) {
        add_vit(w, prefix, n_layer, n_embd, n_ff, o);
        return;
    }
    for (int il = 0; il < n_layer; il++) {
        if (g.qkv_fused) {
            w.tensor(fmt(TN_ATTN_QKV, prefix, il, "weight"), {n_embd, n_embd + 2 * n_kv});
            if (o.qkv_bias) {
                w.tensor(fmt(TN_ATTN_QKV, prefix, il, "bias"), {n_embd + 2 * n_kv});
            }
        } else {
            w.tensor(fmt(TN_ATTN_Q, prefix, il, "weight"), {n_embd, n_embd});
            w.tensor(fmt(TN_ATTN_K, prefix, il, "weight"), {n_embd, n_kv});
            w.tensor(fmt(TN_ATTN_V, prefix, il, "weight"), {n_embd, n_kv});
            if (o.qkv_bias) {
                w.tensor(fmt(TN_ATTN_Q, prefix, il, "bias"), {n_embd});
                if (o.k_bias) {
                    w.tensor(fmt(TN_ATTN_K, prefix, il, "bias"), {n_kv});
                }
                w.tensor(fmt(TN_ATTN_V, prefix, il, "bias"), {n_kv});
            }
        }
        if (g.qk_norm > 0) {
            w.norm(fmt(TN_ATTN_Q_NORM, prefix, il, "weight"), g.qk_norm);
            w.norm(fmt(TN_ATTN_K_NORM, prefix, il, "weight"), g.qk_norm);
            if (g.qk_norm_b) {
                w.tensor(fmt(TN_ATTN_Q_NORM, prefix, il, "bias"), {g.qk_norm});
                w.tensor(fmt(TN_ATTN_K_NORM, prefix, il, "bias"), {g.qk_norm});
            }
        }
        w.tensor(fmt(TN_ATTN_OUTPUT, prefix, il, "weight"), {n_embd, n_embd});
        if (o.o_bias) {
            w.tensor(fmt(TN_ATTN_OUTPUT, prefix, il, "bias"), {n_embd});
        }
        w.norm(fmt(TN_LN_1, prefix, il, "weight"), n_embd);
        w.norm(fmt(TN_LN_2, prefix, il, "weight"), n_embd);
        if (o.ln_bias) {
            w.tensor(fmt(TN_LN_1, prefix, il, "bias"), {n_embd});
            w.tensor(fmt(TN_LN_2, prefix, il, "bias"), {n_embd});
        }
        w.tensor(fmt(TN_FFN_UP,   prefix, il, "weight"), {n_embd, n_ff});
        w.tensor(fmt(TN_FFN_DOWN, prefix, il, "weight"), {n_ff, n_embd});
        if (o.ffn_gate) {
            w.tensor(fmt(TN_FFN_GATE, prefix, il, "weight"), {n_embd, n_ff});
        }
        if (o.ffn_bias) {
            w.tensor(fmt(TN_FFN_UP,   prefix, il, "bias"), {n_ff});
            w.tensor(fmt(TN_FFN_DOWN, prefix, il, "bias"), {n_embd});
            if (o.ffn_gate) {
                w.tensor(fmt(TN_FFN_GATE, prefix, il, "bias"), {n_ff});
            }
        }
    }
    if (o.post_ln) {
        w.norm(fmt(TN_LN_POST, prefix, "weight"), n_embd);
        if (o.ln_bias) {
            w.tensor(fmt(TN_LN_POST, prefix, "bias"), {n_embd});
        }
    }
}

static bool make_mmproj_g1(projector_type proj, mmproj_writer & w, test_model & tm) {
    enc_hparams hp;
    tm.n_embd_out = hp.n_proj;
    switch (proj) {
        case PROJECTOR_TYPE_QWEN2VL:
            {
                // temporal conv pair, 2x2 merge, M-RoPE
                const uint32_t patch_size = 14;
                add_vision_kv(w, proj, hp, 560, patch_size);
                w.tensor(TN_PATCH_EMBD,   {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(TN_PATCH_EMBD_1, {patch_size, patch_size, 3, hp.n_embd});
                add_vit(w, "v", hp.n_layer, hp.n_embd, hp.n_ff, {});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "weight"), {4 * hp.n_embd, 4 * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "bias"),   {4 * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "weight"), {4 * hp.n_embd, hp.n_proj});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "bias"),   {hp.n_proj});
                tm.vision     = true;
                tm.text_mrope = true;
            } break;
        case PROJECTOR_TYPE_QWEN3VL:
            {
                // fused qkv, learned pos embd, deepstack on layer 0: output = main + deepstack rows
                const uint32_t patch_size = 16;
                const int64_t  n_out      = hp.n_proj / 2;
                add_vision_kv(w, proj, hp, 768, patch_size);
                w.kv(KEY_USE_GELU, true);
                w.tensor(TN_PATCH_EMBD,   {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(TN_PATCH_EMBD_1, {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(TN_PATCH_BIAS,   {hp.n_embd});
                w.tensor(fmt(TN_POS_EMBD, "v"), {hp.n_embd, 16 * 16});
                g1_vit_opts g;
                g.qkv_fused = true;
                g1_add_vit(w, "v", hp.n_layer, hp.n_embd, hp.n_ff, g);
                w.norm(fmt(TN_DEEPSTACK_NORM, 0, "weight"), 4 * hp.n_embd);
                w.tensor(fmt(TN_DEEPSTACK_NORM, 0, "bias"), {4 * hp.n_embd});
                w.tensor(fmt(TN_DEEPSTACK_FC1, 0, "weight"), {4 * hp.n_embd, 4 * hp.n_embd});
                w.tensor(fmt(TN_DEEPSTACK_FC1, 0, "bias"),   {4 * hp.n_embd});
                w.tensor(fmt(TN_DEEPSTACK_FC2, 0, "weight"), {4 * hp.n_embd, n_out});
                w.tensor(fmt(TN_DEEPSTACK_FC2, 0, "bias"),   {n_out});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "weight"), {4 * hp.n_embd, 4 * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "bias"),   {4 * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "weight"), {4 * hp.n_embd, n_out});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "bias"),   {n_out});
                tm.vision     = true;
                tm.text_mrope = true;
            } break;
        case PROJECTOR_TYPE_LING3VL:
            {
                // qwen3vl tower without deepstack, merger norm before the 2x2 merge
                const uint32_t patch_size = 16;
                add_vision_kv(w, proj, hp, 768, patch_size);
                w.kv(KEY_USE_GELU, true);
                w.tensor(TN_PATCH_EMBD,   {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(TN_PATCH_EMBD_1, {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(TN_PATCH_BIAS,   {hp.n_embd});
                w.tensor(fmt(TN_POS_EMBD, "v"), {hp.n_embd, 16 * 16});
                g1_vit_opts g;
                g.qkv_fused    = true;
                g.base.post_ln = false;
                g1_add_vit(w, "v", hp.n_layer, hp.n_embd, hp.n_ff, g);
                w.norm(TN_MM_INP_NORM, hp.n_embd);
                w.tensor(TN_MM_INP_NORM_B, {hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "weight"), {4 * hp.n_embd, 4 * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "bias"),   {4 * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "weight"), {4 * hp.n_embd, hp.n_proj});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "bias"),   {hp.n_proj});
                tm.vision     = true;
                tm.text_mrope = true;
            } break;
        case PROJECTOR_TYPE_GLM4V:
        case PROJECTOR_TYPE_GLM5V:
            {
                // RMS ViT, conv patch merger, fc + post norm, swiglu ffn projector
                const uint32_t patch_size = 14;
                const int64_t  n_mid      = 96;
                add_vision_kv(w, proj, hp, 336, patch_size);
                w.kv(KEY_USE_SILU, true);
                if (proj == PROJECTOR_TYPE_GLM5V) {
                    w.kv(KEY_SWIGLU_CLAMP, 7.0f);
                    w.kv(KEY_IMAGE_MIN_PIXELS, uint32_t(4 * 28 * 28));
                    w.kv(KEY_IMAGE_MAX_PIXELS, uint32_t(1024 * 28 * 28));
                }
                w.tensor(TN_PATCH_EMBD,   {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(TN_PATCH_EMBD_1, {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(TN_PATCH_BIAS,   {hp.n_embd});
                w.norm(fmt(TN_NORM_EMBD, "weight"), hp.n_embd);
                w.tensor(fmt(TN_POS_EMBD, "v"), {hp.n_embd, 24 * 24});
                vit_opts o;
                o.ln_bias  = false;
                o.ffn_gate = true;
                o.o_bias   = false;
                add_vit(w, "v", hp.n_layer, hp.n_embd, hp.n_ff, o);
                w.tensor(fmt(TN_MM_PATCH_MERGER, "weight"), {2, 2, hp.n_embd, n_mid});
                w.tensor(fmt(TN_MM_PATCH_MERGER, "bias"),   {n_mid});
                w.tensor(fmt(TN_MM_PROJECTOR, "weight"), {n_mid, n_mid});
                w.norm(fmt(TN_MM_POST_NORM, "weight"), n_mid);
                w.tensor(fmt(TN_MM_POST_NORM, "bias"), {n_mid});
                w.tensor(fmt(TN_MM_UP,   "weight"), {n_mid, hp.n_ff});
                w.tensor(fmt(TN_MM_GATE, "weight"), {n_mid, hp.n_ff});
                w.tensor(fmt(TN_MM_DOWN, "weight"), {hp.n_ff, hp.n_proj});
                tm.vision     = true;
                tm.text_mrope = true;
            } break;
        case PROJECTOR_TYPE_MAGEVL:
            {
                // d_head must be a multiple of 32, one rope factor per head dim
                const uint32_t patch_size = 16;
                add_vision_kv(w, proj, hp, 512, patch_size);
                w.kv(KEY_SPATIAL_MERGE_SIZE, uint32_t(2));
                w.kv(KEY_IMAGE_MIN_PIXELS, uint32_t(4 * 32 * 32));
                w.kv(KEY_IMAGE_MAX_PIXELS, uint32_t(1024 * 32 * 32));
                w.tensor(TN_PATCH_EMBD, {patch_size, patch_size, 3, hp.n_embd});
                // factors near 1, the rope base is 1 so they set the frequencies
                w.norm(TN_ROPE_FREQS, hp.n_embd / hp.n_head);
                add_vit(w, "v", hp.n_layer, hp.n_embd, hp.n_ff, {});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "weight"), {4 * hp.n_embd, 4 * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "bias"),   {4 * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "weight"), {4 * hp.n_embd, hp.n_proj});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "bias"),   {hp.n_proj});
                tm.vision     = true;
                tm.text_mrope = true;
            } break;
        case PROJECTOR_TYPE_MIMOVL:
            {
                // GQA fused qkv, one layer per window mode: row window, col window, full
                const uint32_t patch_size = 16;
                const int64_t  d_head     = 32;
                hp.n_layer = 3;
                add_vision_kv(w, proj, hp, 512, patch_size);
                w.kv(KEY_USE_SILU, true);
                w.kv(fmt(KEY_N_HEAD_KV, "vision"), uint32_t(1));
                w.kv(KEY_ATTN_WINDOW_SIZE, uint32_t(8));
                w.kv(KEY_WA_PATTERN_MODE, std::vector<int32_t>{0, 1, -1});
                w.kv(KEY_IMAGE_MIN_PIXELS, uint32_t(4 * 32 * 32));
                w.kv(KEY_IMAGE_MAX_PIXELS, uint32_t(1024 * 32 * 32));
                w.tensor(TN_PATCH_EMBD,   {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(TN_PATCH_EMBD_1, {patch_size, patch_size, 3, hp.n_embd});
                g1_vit_opts g;
                g.qkv_fused     = true;
                g.n_embd_kv     = d_head;
                g.base.ln_bias  = false;
                g.base.ffn_gate = true;
                g1_add_vit(w, "v", hp.n_layer, hp.n_embd, hp.n_ff, g);
                // the post norm of the merger is a LayerNorm with bias
                w.tensor(fmt(TN_LN_POST, "v", "bias"), {hp.n_embd});
                for (int il = 0; il < 2; il++) {
                    w.tensor(fmt(TN_ATTN_SINKS, "v", il), {hp.n_head});
                }
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "weight"), {4 * hp.n_embd, 4 * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "weight"), {4 * hp.n_embd, hp.n_proj});
                tm.vision     = true;
                tm.text_mrope = true;
            } break;
        case PROJECTOR_TYPE_EXAONE4_5:
            {
                // qwen2.5vl-like with GQA fused qkv and window attention
                const uint32_t patch_size = 14;
                add_vision_kv(w, proj, hp, 560, patch_size);
                w.kv(KEY_USE_SILU, true);
                w.kv(fmt(KEY_N_HEAD_KV, "vision"), uint32_t(1));
                w.kv(KEY_WIN_ATTN_PATTERN, uint32_t(2));
                w.kv(KEY_IMAGE_MIN_PIXELS, uint32_t(4 * 28 * 28));
                w.kv(KEY_IMAGE_MAX_PIXELS, uint32_t(1024 * 28 * 28));
                w.tensor(TN_PATCH_EMBD,   {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(TN_PATCH_EMBD_1, {patch_size, patch_size, 3, hp.n_embd});
                g1_vit_opts g;
                g.qkv_fused     = true;
                g.n_embd_kv     = hp.n_embd / hp.n_head;
                g.base.ln_bias  = false;
                g.base.ffn_gate = true;
                g1_add_vit(w, "v", hp.n_layer, hp.n_embd, hp.n_ff, g);
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "weight"), {4 * hp.n_embd, 4 * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "bias"),   {4 * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "weight"), {4 * hp.n_embd, hp.n_proj});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "bias"),   {hp.n_proj});
                tm.vision     = true;
                tm.text_mrope = true;
            } break;
        case PROJECTOR_TYPE_YOUTUVL:
            {
                // linear patch embd, window attention except on wa_layer_indexes, RMS merger norm
                const uint32_t patch_size = 16;
                add_vision_kv(w, proj, hp, 512, patch_size);
                w.kv(KEY_USE_GELU, true);
                w.kv(KEY_ATTN_WINDOW_SIZE, uint32_t(64));
                w.kv(KEY_WIN_ATTN_LAYER_INDEXES, std::vector<int32_t>{1});
                w.tensor(TN_PATCH_EMBD, {3 * patch_size * patch_size, hp.n_embd});
                w.tensor(TN_PATCH_BIAS, {hp.n_embd});
                add_vit(w, "v", hp.n_layer, hp.n_embd, hp.n_ff, {});
                w.norm(TN_MM_INP_NORM, hp.n_embd);
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "weight"), {4 * hp.n_embd, 4 * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "bias"),   {4 * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "weight"), {4 * hp.n_embd, hp.n_proj});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "bias"),   {hp.n_proj});
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_HUNYUANVL:
        case PROJECTOR_TYPE_HY_V4_FLASH:
            {
                // pos embd resampled on the host, conv merger with a newline column
                const bool     is_hy = proj == PROJECTOR_TYPE_HUNYUANVL;
                const uint32_t patch_size = 16;
                const int64_t  n_mid      = 2 * hp.n_embd;
                const int64_t  n_conv_out = is_hy ? 4 * hp.n_embd : int64_t(hp.n_proj);
                add_vision_kv(w, proj, hp, 512, patch_size);
                w.tensor(TN_PATCH_EMBD, {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(TN_PATCH_BIAS, {hp.n_embd});
                w.tensor(fmt(TN_POS_EMBD, "v"), {hp.n_embd, 16 * 16});
                vit_opts o;
                o.post_ln = false;
                add_vit(w, "v", hp.n_layer, hp.n_embd, hp.n_ff, o);
                w.norm(fmt(TN_MM_PRE_NORM, "weight"), hp.n_embd);
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "weight"), {2, 2, hp.n_embd, n_mid});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "bias"),   {n_mid});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "weight"), {1, 1, n_mid, n_conv_out});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "bias"),   {n_conv_out});
                w.tensor(TN_IMAGE_NEWLINE, {n_conv_out});
                if (is_hy) {
                    w.tensor(fmt(TN_MM_PROJECTOR, "weight"), {n_conv_out, hp.n_proj});
                    w.tensor(fmt(TN_MM_PROJECTOR, "bias"),   {hp.n_proj});
                    w.norm(fmt(TN_MM_POST_NORM, "weight"), hp.n_proj);
                    w.tensor(TN_MM_IMG_BEGIN, {hp.n_proj});
                    w.tensor(TN_MM_IMG_END,   {hp.n_proj});
                }
                // the token count check of hunyuanvl reads the M-RoPE grid size
                tm.vision     = true;
                tm.text_mrope = true;
            } break;
        case PROJECTOR_TYPE_PADDLEOCR:
            {
                // siglip-like ViT with learned pos embd + 2D rope, 2x2 merge mlp
                const uint32_t patch_size = 14;
                add_vision_kv(w, proj, hp, 336, patch_size);
                w.kv(KEY_USE_GELU, true);
                w.kv(KEY_IMAGE_MIN_PIXELS, uint32_t(4 * 28 * 28));
                w.kv(KEY_IMAGE_MAX_PIXELS, uint32_t(1024 * 28 * 28));
                w.tensor(TN_PATCH_EMBD, {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(TN_PATCH_BIAS, {hp.n_embd});
                w.tensor(fmt(TN_POS_EMBD, "v"), {hp.n_embd, 24 * 24});
                add_vit(w, "v", hp.n_layer, hp.n_embd, hp.n_ff, {});
                w.norm(TN_MM_INP_NORM, hp.n_embd);
                w.tensor(TN_MM_INP_NORM_B, {hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 1, "weight"), {4 * hp.n_embd, 4 * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 1, "bias"),   {4 * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "weight"), {4 * hp.n_embd, hp.n_proj});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "bias"),   {hp.n_proj});
                tm.vision     = true;
                tm.text_mrope = true;
            } break;
        case PROJECTOR_TYPE_KIMIVL:
        case PROJECTOR_TYPE_KIMIK25:
        case PROJECTOR_TYPE_KIMIK31:
            {
                // learned pos embd + 2D rope, 2x2 patch merge mlp
                const bool     is_k31     = proj == PROJECTOR_TYPE_KIMIK31;
                const uint32_t patch_size = 14;
                add_vision_kv(w, proj, hp, 448, patch_size);
                w.kv(KEY_USE_GELU, true);
                w.kv(KEY_PROJ_SCALE_FACTOR, uint32_t(2));
                w.tensor(TN_PATCH_EMBD, {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(TN_PATCH_BIAS, {hp.n_embd});
                if (proj == PROJECTOR_TYPE_KIMIVL) {
                    w.tensor(fmt(TN_POS_EMBD, "v"), {hp.n_embd, 16 * 16});
                } else {
                    // stored as [C, W, H]
                    w.tensor(fmt(TN_POS_EMBD, "v"), {hp.n_embd, 16, 16});
                }
                vit_opts o;
                o.ln_bias = !is_k31;
                add_vit(w, "v", hp.n_layer, hp.n_embd, hp.n_ff, o);
                w.tensor(fmt(TN_LLAVA_PROJ, 1, "weight"), {4 * hp.n_embd, 4 * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "weight"), {4 * hp.n_embd, hp.n_proj});
                if (is_k31) {
                    w.norm(fmt(TN_MM_POST_NORM, "weight"), hp.n_proj);
                } else {
                    w.norm(TN_MM_INP_NORM, hp.n_embd);
                    w.tensor(TN_MM_INP_NORM_B, {hp.n_embd});
                    w.tensor(fmt(TN_LLAVA_PROJ, 1, "bias"), {4 * hp.n_embd});
                    w.tensor(fmt(TN_LLAVA_PROJ, 2, "bias"), {hp.n_proj});
                }
                tm.vision = true;
                if (proj != PROJECTOR_TYPE_KIMIVL) {
                    // wide and tall images with the most tokens after the align up: 248x18 for k25, 247x10 for k31
                    const std::pair<int, int> worst = is_k31 ? std::make_pair(7209, 265) : std::make_pair(7083, 489);
                    tm.image_sizes = {{32, 32}, {4000, 4000}, {4000, 300}, {300, 4000}, {1999, 1501}, worst, {worst.second, worst.first}};
                }
            } break;
        case PROJECTOR_TYPE_DOTS_OCR:
        case PROJECTOR_TYPE_DOTS3NOTE_V:
            {
                // RMS ViT with 2D rope, post trunk norm, 2x2 merge mlp
                // dots3note: layer 1 is a sigmoid-routed MoE ffn
                const bool     is_moe     = proj == PROJECTOR_TYPE_DOTS3NOTE_V;
                const uint32_t patch_size = 14;
                const int64_t  n_expert   = 4;
                add_vision_kv(w, proj, hp, 336, patch_size);
                w.kv(KEY_USE_SILU, true);
                if (is_moe) {
                    w.kv(KEY_SPATIAL_MERGE_SIZE, uint32_t(2));
                    w.kv(KEY_VISION_N_EXPERT_USED, uint32_t(2));
                } else {
                    w.kv(KEY_PROJ_SCALE_FACTOR, uint32_t(2));
                }
                w.kv(KEY_IMAGE_MIN_PIXELS, uint32_t(4 * 28 * 28));
                w.kv(KEY_IMAGE_MAX_PIXELS, uint32_t(1024 * 28 * 28));
                w.tensor(TN_PATCH_EMBD, {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(TN_PATCH_BIAS, {hp.n_embd});
                vit_opts o;
                o.ln_bias  = false;
                o.qkv_bias = false;
                o.o_bias   = false;
                o.ffn_gate = true;
                o.ffn_bias = false;
                o.post_ln  = false;
                add_vit(w, "v", is_moe ? 1 : hp.n_layer, hp.n_embd, hp.n_ff, o);
                if (is_moe) {
                    const int il = 1;
                    for (const char * x : {"q", "k", "v"}) {
                        w.tensor(fmt("v.blk.%d.attn_%s.weight", il, x), {hp.n_embd, hp.n_embd});
                    }
                    w.tensor(fmt(TN_ATTN_OUTPUT, "v", il, "weight"), {hp.n_embd, hp.n_embd});
                    w.norm(fmt(TN_LN_1, "v", il, "weight"), hp.n_embd);
                    w.norm(fmt(TN_LN_2, "v", il, "weight"), hp.n_embd);
                    w.tensor(fmt(TN_FFN_GATE_INP,  "v", il, "weight"), {hp.n_embd, n_expert});
                    w.tensor(fmt(TN_FFN_GATE_EXPS, "v", il, "weight"), {hp.n_embd, hp.n_ff, n_expert});
                    w.tensor(fmt(TN_FFN_UP_EXPS,   "v", il, "weight"), {hp.n_embd, hp.n_ff, n_expert});
                    w.tensor(fmt(TN_FFN_DOWN_EXPS, "v", il, "weight"), {hp.n_ff, hp.n_embd, n_expert});
                    w.tensor(fmt(TN_FFN_EXP_PROBS_B, "v", il, "weight"), {n_expert});
                }
                w.norm(fmt(TN_MM_POST_NORM, "weight"), hp.n_embd);
                w.norm(TN_MM_INP_NORM, hp.n_embd);
                w.tensor(TN_MM_INP_NORM_B, {hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "weight"), {4 * hp.n_embd, 4 * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "bias"),   {4 * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "weight"), {4 * hp.n_embd, hp.n_proj});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "bias"),   {hp.n_proj});
                tm.vision = true;
                if (is_moe) {
                    // Vulkan coopmat F16 matmuls give NMSE 1.02e-4
                    tm.nmse_max = 2e-4;
                }
            } break;
        case PROJECTOR_TYPE_SENSENOVA_U1:
            {
                // no transformer blocks: patch embd, gelu, 2D rope, conv merge to the text width
                const uint32_t patch_size = 16;
                hp.n_layer = 0;
                hp.n_head  = 1;
                hp.n_ff    = 0;
                add_vision_kv(w, proj, hp, 0, patch_size);
                w.kv(fmt(KEY_N_EMBD_HEAD, "vision"), hp.n_embd);
                w.kv(KEY_SPATIAL_MERGE_SIZE, uint32_t(2));
                w.kv(KEY_IMAGE_MIN_PIXELS, uint32_t(4 * 32 * 32));
                w.kv(KEY_IMAGE_MAX_PIXELS, uint32_t(1024 * 32 * 32));
                w.tensor(TN_PATCH_EMBD, {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(TN_PATCH_BIAS, {hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "weight"), {2, 2, hp.n_embd, hp.n_proj});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "bias"),   {hp.n_proj});
                tm.vision     = true;
                tm.text_mrope = true;
            } break;
        case PROJECTOR_TYPE_MINIMAX_M3:
            {
                // temporal conv pair, h/w neox rope on 3 axes, per-patch mlp then 2x2 merge mlp
                const uint32_t patch_size = 14;
                const int64_t  n_mid      = 96;
                add_vision_kv(w, proj, hp, 336, patch_size);
                w.tensor(TN_PATCH_EMBD,   {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(TN_PATCH_EMBD_1, {patch_size, patch_size, 3, hp.n_embd});
                vit_opts o;
                o.post_ln = false;
                add_vit(w, "v", hp.n_layer, hp.n_embd, hp.n_ff, o);
                w.tensor(fmt(TN_LLAVA_PROJ, 1, "weight"), {hp.n_embd, n_mid});
                w.tensor(fmt(TN_LLAVA_PROJ, 1, "bias"),   {n_mid});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "weight"), {n_mid, n_mid});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "bias"),   {n_mid});
                w.tensor(fmt(TN_MM_MERGER_FC1, "weight"), {4 * n_mid, n_mid});
                w.tensor(fmt(TN_MM_MERGER_FC1, "bias"),   {n_mid});
                w.tensor(fmt(TN_MM_MERGER_FC2, "weight"), {n_mid, hp.n_proj});
                w.tensor(fmt(TN_MM_MERGER_FC2, "bias"),   {hp.n_proj});
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_MUSE_GLIMMER:
        case PROJECTOR_TYPE_MUSE_GLIMMER_1_5:
            {
                // the pos embd grid side (8) is also the sparse window size; layer 0 sparse, layer 1 global
                const uint32_t patch_size = 16;
                const int64_t  n_mid      = 96;
                add_vision_kv(w, proj, hp, 256, patch_size);
                w.tensor(TN_PATCH_EMBD, {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(TN_PATCH_BIAS, {hp.n_embd});
                w.tensor(fmt(TN_POS_EMBD, "v"), {hp.n_embd, 8 * 8});
                w.norm(fmt(TN_LN_PRE, "v", "weight"), hp.n_embd);
                w.tensor(fmt(TN_LN_PRE, "v", "bias"), {hp.n_embd});
                add_vit(w, "v", hp.n_layer, hp.n_embd, hp.n_ff, {});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "weight"), {4 * hp.n_embd, n_mid});
                w.tensor(fmt(TN_LLAVA_PROJ, 1, "weight"), {n_mid, n_mid});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "weight"), {n_mid, hp.n_proj});
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_INKLING2V:
            {
                // CLS token with its own pos embd, learned pos embd + 2D rope, 2x2 merge mlp
                const uint32_t patch_size = 14;
                add_vision_kv(w, proj, hp, 224, patch_size);
                w.kv(KEY_SPATIAL_MERGE_SIZE, uint32_t(2));
                w.tensor(TN_PATCH_EMBD, {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(TN_CLASS_EMBD, {hp.n_embd});
                w.tensor(TN_CLASS_POS_EMBD, {hp.n_embd});
                w.tensor(fmt(TN_POS_EMBD, "v"), {hp.n_embd, 16 * 16});
                w.norm(fmt(TN_LN_PRE, "v", "weight"), hp.n_embd);
                w.tensor(fmt(TN_LN_PRE, "v", "bias"), {hp.n_embd});
                vit_opts o;
                o.post_ln = false;
                add_vit(w, "v", hp.n_layer, hp.n_embd, hp.n_ff, o);
                w.tensor(fmt(TN_LLAVA_PROJ, 1, "weight"), {4 * hp.n_embd, 4 * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 1, "bias"),   {4 * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "weight"), {4 * hp.n_embd, hp.n_proj});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "bias"),   {hp.n_proj});
                tm.vision = true;
            } break;
        default:
            return false;
    }
    return true;
}

//
// group g2: llava-style, siglip/clip, tiled / llava-uhd vision
//

// patch embedding + learned position embedding with n_pos rows + ViT layers
static void g2_add_tower(mmproj_writer & w, const enc_hparams & hp, uint32_t patch_size, int64_t n_pos, bool patch_bias, const vit_opts & o) {
    w.tensor(TN_PATCH_EMBD, {patch_size, patch_size, 3, hp.n_embd});
    if (patch_bias) {
        w.tensor(TN_PATCH_BIAS, {hp.n_embd});
    }
    if (n_pos > 0) {
        w.tensor(fmt(TN_POS_EMBD, "v"), {hp.n_embd, n_pos});
    }
    add_vit(w, "v", hp.n_layer, hp.n_embd, hp.n_ff, o);
}

static bool make_mmproj_g2(projector_type proj, mmproj_writer & w, test_model & tm) {
    enc_hparams hp;
    tm.n_embd_out = hp.n_proj;
    const int64_t H = hp.n_proj;
    switch (proj) {
        case PROJECTOR_TYPE_MLP:
            {
                // clip with CLS + pre_ln, the last layer is skipped by the graph
                const uint32_t image_size = 64;
                const uint32_t patch_size = 16;
                const int64_t  n_patches  = (image_size / patch_size) * (image_size / patch_size);
                add_vision_kv(w, proj, hp, image_size, patch_size);
                w.tensor(TN_CLASS_EMBD, {hp.n_embd});
                w.norm(fmt(TN_LN_PRE, "v", "weight"), hp.n_embd);
                w.tensor(fmt(TN_LN_PRE, "v", "bias"), {hp.n_embd});
                vit_opts o;
                o.post_ln = false;
                g2_add_tower(w, hp, patch_size, n_patches + 1, false, o);
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "weight"), {hp.n_embd, H});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "bias"),   {H});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "weight"), {H, hp.n_proj});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "bias"),   {hp.n_proj});
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_LDP:
        case PROJECTOR_TYPE_LDPV2:
            {
                // the projector assumes a 24x24 patch grid
                const uint32_t patch_size = 4;
                const uint32_t image_size = 24 * patch_size;
                const int64_t  n_patches  = 24 * 24;
                add_vision_kv(w, proj, hp, image_size, patch_size);
                vit_opts o;
                o.post_ln = false;
                g2_add_tower(w, hp, patch_size, n_patches, false, o);
                if (proj == PROJECTOR_TYPE_LDP) {
                    w.tensor(fmt(TN_MVLM_PROJ_MLP, 1, "weight"), {hp.n_embd, H});
                    w.tensor(fmt(TN_MVLM_PROJ_MLP, 1, "bias"),   {H});
                    w.tensor(fmt(TN_MVLM_PROJ_MLP, 3, "weight"), {H, H});
                    w.tensor(fmt(TN_MVLM_PROJ_MLP, 3, "bias"),   {H});
                    for (int b = 1; b <= 2; b++) {
                        w.tensor(fmt(TN_MVLM_PROJ_BLOCK, b, 0, "0.weight"),   {3, 3, 1, H});
                        w.norm  (fmt(TN_MVLM_PROJ_BLOCK, b, 0, "1.weight"),   H);
                        w.tensor(fmt(TN_MVLM_PROJ_BLOCK, b, 0, "1.bias"),     {H});
                        w.tensor(fmt(TN_MVLM_PROJ_BLOCK, b, 1, "fc1.weight"), {H, H / 4});
                        w.tensor(fmt(TN_MVLM_PROJ_BLOCK, b, 1, "fc1.bias"),   {H / 4});
                        w.tensor(fmt(TN_MVLM_PROJ_BLOCK, b, 1, "fc2.weight"), {H / 4, H});
                        w.tensor(fmt(TN_MVLM_PROJ_BLOCK, b, 1, "fc2.bias"),   {H});
                        w.tensor(fmt(TN_MVLM_PROJ_BLOCK, b, 2, "0.weight"),   {H, H});
                        w.norm  (fmt(TN_MVLM_PROJ_BLOCK, b, 2, "1.weight"),   H);
                        w.tensor(fmt(TN_MVLM_PROJ_BLOCK, b, 2, "1.bias"),     {H});
                    }
                } else {
                    w.tensor(fmt(TN_MVLM_PROJ_MLP, 0, "weight"), {hp.n_embd, H});
                    w.tensor(fmt(TN_MVLM_PROJ_MLP, 0, "bias"),   {H});
                    w.tensor(fmt(TN_MVLM_PROJ_MLP, 2, "weight"), {H, H});
                    w.tensor(fmt(TN_MVLM_PROJ_MLP, 2, "bias"),   {H});
                    w.tensor(fmt(TN_MVLM_PROJ_PEG, 0, "weight"), {3, 3, 1, H});
                    w.tensor(fmt(TN_MVLM_PROJ_PEG, 0, "bias"),   {H});
                }
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_GLM_EDGE:
            {
                // 4x4 patches, stride-2 conv -> 2x2 tokens + boi/eoi
                const uint32_t image_size = 64;
                const uint32_t patch_size = 16;
                const int64_t  n_patches  = (image_size / patch_size) * (image_size / patch_size);
                add_vision_kv(w, proj, hp, image_size, patch_size);
                g2_add_tower(w, hp, patch_size, n_patches, true, {});
                w.tensor(fmt(TN_GLM_ADAPER_CONV, "weight"), {2, 2, hp.n_embd, H});
                w.tensor(fmt(TN_GLM_ADAPER_CONV, "bias"),   {H});
                w.tensor(fmt(TN_GLM_ADAPTER_LINEAR, "weight"), {H, H});
                w.norm  (fmt(TN_GLM_ADAPTER_NORM_1, "weight"), H);
                w.tensor(fmt(TN_GLM_ADAPTER_NORM_1, "bias"),   {H});
                w.tensor(fmt(TN_GLM_ADAPTER_D_H_2_4H, "weight"), {H, 2 * H});
                w.tensor(fmt(TN_GLM_ADAPTER_GATE,     "weight"), {H, 2 * H});
                w.tensor(fmt(TN_GLM_ADAPTER_D_4H_2_H, "weight"), {2 * H, hp.n_proj});
                w.tensor(TN_TOK_GLM_BOI, {hp.n_proj, 1});
                w.tensor(TN_TOK_GLM_EOI, {hp.n_proj, 1});
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_JANUS_PRO:
            {
                // siglip, fixed size
                const uint32_t image_size = 64;
                const uint32_t patch_size = 16;
                const int64_t  n_patches  = (image_size / patch_size) * (image_size / patch_size);
                add_vision_kv(w, proj, hp, image_size, patch_size);
                w.kv(KEY_USE_GELU, true);
                g2_add_tower(w, hp, patch_size, n_patches, true, {});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "weight"), {hp.n_embd, H});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "bias"),   {H});
                w.tensor(fmt(TN_LLAVA_PROJ, 1, "weight"), {H, hp.n_proj});
                w.tensor(fmt(TN_LLAVA_PROJ, 1, "bias"),   {hp.n_proj});
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_PHI4:
            {
                // siglip2 naflex, dynamic size with resized position embeddings
                const uint32_t image_size = 256;
                const uint32_t patch_size = 16;
                const int64_t  n_side     = image_size / patch_size;
                add_vision_kv(w, proj, hp, image_size, patch_size);
                w.kv(KEY_USE_GELU, true);
                w.kv(KEY_IMAGE_MIN_PIXELS, uint32_t(16 * patch_size * patch_size));
                w.kv(KEY_IMAGE_MAX_PIXELS, uint32_t(256 * patch_size * patch_size));
                g2_add_tower(w, hp, patch_size, n_side * n_side, true, {});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "weight"), {hp.n_embd, H});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "bias"),   {H});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "weight"), {H, hp.n_proj});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "bias"),   {hp.n_proj});
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_IDEFICS3:
            {
                // siglip tiles + global image, pixel shuffle by 2
                const uint32_t image_size = 64;
                const uint32_t patch_size = 16;
                const uint32_t n_merge    = 2;
                const int64_t  n_patches  = (image_size / patch_size) * (image_size / patch_size);
                add_vision_kv(w, proj, hp, image_size, patch_size);
                w.kv(KEY_USE_GELU, true);
                w.kv(KEY_PROJ_SCALE_FACTOR, n_merge);
                w.kv(KEY_PREPROC_IMAGE_SIZE, uint32_t(4 * image_size));
                g2_add_tower(w, hp, patch_size, n_patches, true, {});
                w.tensor(fmt(TN_MM_PROJECTOR, "weight"), {n_merge * n_merge * hp.n_embd, hp.n_proj});
                tm.vision = true;
                // a very thin strip is rejected by the preprocessor
                tm.image_sizes = {{32, 32}, {4000, 4000}, {4000, 300}, {300, 4000}, {1999, 1501}};
            } break;
        case PROJECTOR_TYPE_COHERE2V:
            {
                // siglip tiles + thumbnail, pixel shuffle by 2, swiglu projector
                const uint32_t image_size = 64;
                const uint32_t patch_size = 16;
                const uint32_t n_merge    = 2;
                const int64_t  n_patches  = (image_size / patch_size) * (image_size / patch_size);
                add_vision_kv(w, proj, hp, image_size, patch_size);
                w.kv(KEY_USE_GELU, true);
                w.kv(KEY_PROJ_SCALE_FACTOR, n_merge);
                w.kv(KEY_PREPROC_MAX_TILES, uint32_t(6));
                g2_add_tower(w, hp, patch_size, n_patches, true, {});
                w.tensor(fmt(TN_LLAVA_PROJ, 1, "weight"), {n_merge * n_merge * hp.n_embd, 2 * H});
                w.tensor(fmt(TN_LLAVA_PROJ, 1, "bias"),   {2 * H});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "weight"), {H, hp.n_proj});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "bias"),   {hp.n_proj});
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_LFM2:
        case PROJECTOR_TYPE_D1OMNI_V:
            {
                // siglip2 naflex tiles + thumbnail, pixel unshuffle by 2
                const uint32_t image_size = 256;
                const uint32_t patch_size = 16;
                const uint32_t n_merge    = 2;
                const int64_t  n_side     = image_size / patch_size;
                add_vision_kv(w, proj, hp, image_size, patch_size);
                w.kv(KEY_USE_GELU, true);
                w.kv(KEY_PROJ_SCALE_FACTOR, n_merge);
                w.kv(KEY_PREPROC_TILE_SIZE, image_size);
                g2_add_tower(w, hp, patch_size, n_side * n_side, true, {});
                w.norm  (TN_MM_INP_NORM,   n_merge * n_merge * hp.n_embd);
                w.tensor(TN_MM_INP_NORM_B, {n_merge * n_merge * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 1, "weight"), {n_merge * n_merge * hp.n_embd, H});
                w.tensor(fmt(TN_LLAVA_PROJ, 1, "bias"),   {H});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "weight"), {H, hp.n_proj});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "bias"),   {hp.n_proj});
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_INTERNVL:
            {
                // intern-vit with CLS, tiles + thumbnail, pixel shuffle by 2
                const uint32_t image_size = 64;
                const uint32_t patch_size = 16;
                const uint32_t n_merge    = 2;
                const int64_t  n_patches  = (image_size / patch_size) * (image_size / patch_size);
                add_vision_kv(w, proj, hp, image_size, patch_size);
                w.kv(KEY_USE_GELU, true);
                w.kv(KEY_PROJ_SCALE_FACTOR, n_merge);
                w.kv(KEY_PREPROC_MAX_TILES, uint32_t(6));
                w.tensor(TN_CLASS_EMBD, {hp.n_embd});
                vit_opts o;
                o.post_ln = false;
                g2_add_tower(w, hp, patch_size, n_patches + 1, true, o);
                for (int il = 0; il < (int) hp.n_layer; il++) {
                    w.tensor(fmt(TN_LS_1, "v", il, "weight"), {hp.n_embd}, 1.0f);
                    w.tensor(fmt(TN_LS_2, "v", il, "weight"), {hp.n_embd}, 1.0f);
                }
                w.norm  (fmt(TN_MVLM_PROJ_MLP, 0, "weight"), n_merge * n_merge * hp.n_embd);
                w.tensor(fmt(TN_MVLM_PROJ_MLP, 0, "bias"),   {n_merge * n_merge * hp.n_embd});
                w.tensor(fmt(TN_MVLM_PROJ_MLP, 1, "weight"), {n_merge * n_merge * hp.n_embd, H});
                w.tensor(fmt(TN_MVLM_PROJ_MLP, 1, "bias"),   {H});
                w.tensor(fmt(TN_MVLM_PROJ_MLP, 3, "weight"), {H, hp.n_proj});
                w.tensor(fmt(TN_MVLM_PROJ_MLP, 3, "bias"),   {hp.n_proj});
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_NEMOTRON_V2_VL:
        case PROJECTOR_TYPE_NEMOTRON_OMNI:
            {
                // radio vit with register tokens, pixel shuffle by 2, relu^2 projector
                const bool     omni       = proj == PROJECTOR_TYPE_NEMOTRON_OMNI;
                const uint32_t image_size = 64;
                const uint32_t patch_size = 16;
                const uint32_t n_merge    = 2;
                const int64_t  n_side     = image_size / patch_size;
                const int64_t  n_reg      = 2;
                add_vision_kv(w, proj, hp, image_size, patch_size);
                w.kv(KEY_PROJ_SCALE_FACTOR, n_merge);
                if (omni) {
                    w.kv(KEY_IMAGE_MIN_PIXELS, uint32_t(16 * patch_size * patch_size));
                    w.kv(KEY_IMAGE_MAX_PIXELS, uint32_t(256 * patch_size * patch_size));
                }
                w.tensor(TN_CLASS_EMBD, {hp.n_embd, n_reg});
                vit_opts o;
                o.post_ln = false;
                g2_add_tower(w, hp, patch_size, n_side * n_side, false, o);
                if (omni) {
                    // video tubelet: 2 frames x 3 channels
                    w.tensor(TN_PATCH_EMBD_1, {patch_size, patch_size, 6, hp.n_embd});
                }
                w.norm  (fmt(TN_MVLM_PROJ_MLP, 0, "weight"), n_merge * n_merge * hp.n_embd);
                w.tensor(fmt(TN_MVLM_PROJ_MLP, 1, "weight"), {n_merge * n_merge * hp.n_embd, H});
                w.tensor(fmt(TN_MVLM_PROJ_MLP, 3, "weight"), {H, hp.n_proj});
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_MINICPMV:
            {
                // siglip + llava-uhd slices, resampler with 16 queries
                // the resampler has d_head = 128 and pos embd buckets on a 70x70 grid
                const uint32_t image_size = 64;
                const uint32_t patch_size = 16;
                const int64_t  n_query    = 16;
                add_vision_kv(w, proj, hp, image_size, patch_size);
                w.kv(KEY_MINICPMV_VERSION, int32_t(3));
                w.kv(KEY_MINICPMV_QUERY_NUM, uint32_t(n_query));
                g2_add_tower(w, hp, patch_size, 70 * 70, true, {});
                w.tensor(TN_MINICPMV_QUERY,   {H, n_query});
                w.tensor(TN_MINICPMV_KV_PROJ, {hp.n_embd, H});
                w.tensor(TN_MINICPMV_POS_EMBD_K, {H, 70 * 70});
                for (const char * x : {"q", "k", "v", "out"}) {
                    w.tensor(fmt(TN_MINICPMV_ATTN, x, "weight"), {H, H});
                    w.tensor(fmt(TN_MINICPMV_ATTN, x, "bias"),   {H});
                }
                for (const char * x : {"q", "kv", "post"}) {
                    w.norm  (fmt(TN_MINICPMV_LN, x, "weight"), H);
                    w.tensor(fmt(TN_MINICPMV_LN, x, "bias"),   {H});
                }
                w.tensor(TN_MINICPMV_PROJ, {H, hp.n_proj});
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_MINICPMV4_6:
        case PROJECTOR_TYPE_MINICPMV4_7:
        case PROJECTOR_TYPE_MINICPMO5_5:
        case PROJECTOR_TYPE_MINICPM_OCR_1_0:
            {
                // siglip + llava-uhd slices, vit merger after layer 0 then final merger (2x2 each)
                const uint32_t image_size = 256;
                const uint32_t patch_size = 16;
                const int64_t  n_ff_m     = 2 * hp.n_embd;
                add_vision_kv(w, proj, hp, image_size, patch_size);
                w.kv(KEY_USE_GELU, true);
                w.kv(KEY_WIN_ATTN_LAYER_INDEXES, std::vector<int32_t>{0});
                g2_add_tower(w, hp, patch_size, 70 * 70, true, {});
                w.norm  (fmt(TN_VIT_MERGER_LN1, "weight"), hp.n_embd);
                w.tensor(fmt(TN_VIT_MERGER_LN1, "bias"),   {hp.n_embd});
                for (const char * x : {TN_VIT_MERGER_ATTN_Q, TN_VIT_MERGER_ATTN_K, TN_VIT_MERGER_ATTN_V, TN_VIT_MERGER_ATTN_O}) {
                    w.tensor(fmt(x, "weight"), {hp.n_embd, hp.n_embd});
                    w.tensor(fmt(x, "bias"),   {hp.n_embd});
                }
                w.norm  (fmt(TN_VIT_MERGER_DS_LN, "weight"), 4 * hp.n_embd);
                w.tensor(fmt(TN_VIT_MERGER_DS_LN, "bias"),   {4 * hp.n_embd});
                w.tensor(fmt(TN_VIT_MERGER_DS_UP, "weight"),   {4 * hp.n_embd, n_ff_m});
                w.tensor(fmt(TN_VIT_MERGER_DS_UP, "bias"),     {n_ff_m});
                w.tensor(fmt(TN_VIT_MERGER_DS_DOWN, "weight"), {n_ff_m, hp.n_embd});
                w.tensor(fmt(TN_VIT_MERGER_DS_DOWN, "bias"),   {hp.n_embd});
                w.norm  (TN_MM_INP_NORM,   4 * hp.n_embd);
                w.tensor(TN_MM_INP_NORM_B, {4 * hp.n_embd});
                w.tensor(fmt(TN_MM_UP,   "weight"), {4 * hp.n_embd, H});
                w.tensor(fmt(TN_MM_UP,   "bias"),   {H});
                w.tensor(fmt(TN_MM_DOWN, "weight"), {H, hp.n_proj});
                w.tensor(fmt(TN_MM_DOWN, "bias"),   {hp.n_proj});
                if (proj == PROJECTOR_TYPE_MINICPMV4_7 || proj == PROJECTOR_TYPE_MINICPMO5_5) {
                    // separator rows: </image>, <slice>, </slice>, \n
                    w.tensor(TN_TOK_EMBD_SEP, {hp.n_proj, 4});
                }
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_PIXTRAL:
        case PROJECTOR_TYPE_LIGHTONOCR:
            {
                // rms-norm vit with 2D rope, mistral 3.1 patch merger (2x2)
                const uint32_t image_size = 256;
                const uint32_t patch_size = 16;
                const uint32_t n_merge    = 2;
                add_vision_kv(w, proj, hp, image_size, patch_size);
                w.kv(KEY_USE_SILU, true);
                w.kv(KEY_SPATIAL_MERGE_SIZE, n_merge);
                w.norm(fmt(TN_LN_PRE, "v", "weight"), hp.n_embd);
                vit_opts o;
                o.ln_bias  = false;
                o.qkv_bias = false;
                o.o_bias   = false;
                o.ffn_gate = true;
                o.ffn_bias = false;
                o.post_ln  = false;
                g2_add_tower(w, hp, patch_size, 0, false, o);
                w.norm  (TN_MM_INP_NORM, hp.n_embd);
                w.tensor(fmt(TN_MM_PATCH_MERGER, "weight"), {n_merge * n_merge * hp.n_embd, hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 1, "weight"), {hp.n_embd, H});
                w.tensor(fmt(TN_LLAVA_PROJ, 1, "bias"),   {H});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "weight"), {H, hp.n_proj});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "bias"),   {hp.n_proj});
                if (proj == PROJECTOR_TYPE_PIXTRAL) {
                    w.tensor(TN_TOK_IMG_BREAK, {hp.n_proj});
                }
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_LLAMA4:
            {
                // unfold-conv patch embd, CLS, 2D rope, pixel shuffle by 2, llava-uhd tiles
                const uint32_t image_size = 64;
                const uint32_t patch_size = 16;
                const uint32_t n_merge    = 2;
                const int64_t  n_patches  = (image_size / patch_size) * (image_size / patch_size);
                add_vision_kv(w, proj, hp, image_size, patch_size);
                w.kv(KEY_USE_GELU, true);
                w.kv(KEY_PROJ_SCALE_FACTOR, n_merge);
                // the patch embd is a linear layer on the unfolded patches
                w.tensor(TN_PATCH_EMBD, {patch_size * patch_size * 3, hp.n_embd});
                w.tensor(TN_CLASS_EMBD, {hp.n_embd});
                w.tensor(fmt(TN_POS_EMBD, "v"), {hp.n_embd, n_patches + 1});
                w.norm  (fmt(TN_LN_PRE, "v", "weight"), hp.n_embd);
                w.tensor(fmt(TN_LN_PRE, "v", "bias"),   {hp.n_embd});
                add_vit(w, "v", hp.n_layer, hp.n_embd, hp.n_ff, {});
                w.tensor(fmt(TN_MVLM_PROJ_MLP, 1, "weight"), {n_merge * n_merge * hp.n_embd, H});
                w.tensor(fmt(TN_MVLM_PROJ_MLP, 2, "weight"), {H, H});
                w.tensor(fmt(TN_MM_PROJECTOR, "weight"),     {H, hp.n_proj});
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_COGVLM:
            {
                // eva-clip with CLS, fused qkv and post-norm blocks, swiglu projector + boi/eoi
                const uint32_t image_size = 64;
                const uint32_t patch_size = 16;
                const int64_t  n_patches  = (image_size / patch_size) * (image_size / patch_size);
                add_vision_kv(w, proj, hp, image_size, patch_size);
                w.kv(KEY_USE_GELU, true);
                w.tensor(TN_PATCH_EMBD, {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(TN_PATCH_BIAS, {hp.n_embd});
                w.tensor(TN_CLASS_EMBD, {hp.n_embd});
                w.tensor(fmt(TN_POS_EMBD, "v"), {hp.n_embd, n_patches + 1});
                for (int il = 0; il < (int) hp.n_layer; il++) {
                    w.tensor(fmt(TN_ATTN_QKV,    "v", il, "weight"), {hp.n_embd, 3 * hp.n_embd});
                    w.tensor(fmt(TN_ATTN_QKV,    "v", il, "bias"),   {3 * hp.n_embd});
                    w.tensor(fmt(TN_ATTN_OUTPUT, "v", il, "weight"), {hp.n_embd, hp.n_embd});
                    w.tensor(fmt(TN_ATTN_OUTPUT, "v", il, "bias"),   {hp.n_embd});
                    w.norm  (fmt(TN_LN_1, "v", il, "weight"), hp.n_embd);
                    w.tensor(fmt(TN_LN_1, "v", il, "bias"),   {hp.n_embd});
                    w.norm  (fmt(TN_LN_2, "v", il, "weight"), hp.n_embd);
                    w.tensor(fmt(TN_LN_2, "v", il, "bias"),   {hp.n_embd});
                    w.tensor(fmt(TN_FFN_UP,   "v", il, "weight"), {hp.n_embd, hp.n_ff});
                    w.tensor(fmt(TN_FFN_UP,   "v", il, "bias"),   {hp.n_ff});
                    w.tensor(fmt(TN_FFN_DOWN, "v", il, "weight"), {hp.n_ff, hp.n_embd});
                    w.tensor(fmt(TN_FFN_DOWN, "v", il, "bias"),   {hp.n_embd});
                }
                w.tensor(fmt(TN_MM_PROJECTOR, "weight"), {hp.n_embd, H});
                w.norm  (fmt(TN_MM_POST_FC_NORM, "weight"), H);
                w.tensor(fmt(TN_MM_POST_FC_NORM, "bias"),   {H});
                w.tensor(fmt(TN_MM_H_TO_4H, "weight"), {H, 2 * H});
                w.tensor(fmt(TN_MM_GATE,    "weight"), {H, 2 * H});
                w.tensor(fmt(TN_MM_4H_TO_H, "weight"), {2 * H, hp.n_proj});
                w.tensor(TN_TOK_BOI, {hp.n_proj});
                w.tensor(TN_TOK_EOI, {hp.n_proj});
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_STEP3VL:
            {
                // 2D rope vit, two stride-2 conv downsamplers, 504x504 crops + overview
                // the crops have a fixed size of 504, the overview (image_size) must be larger for the warmup
                const uint32_t image_size = 560;
                const uint32_t patch_size = 14;
                const int64_t  n_side     = image_size / patch_size;
                const int64_t  C1         = 2 * hp.n_embd;
                const int64_t  C2         = 2 * C1;
                add_vision_kv(w, proj, hp, image_size, patch_size);
                w.kv(KEY_USE_GELU, true);
                // limit the number of crops
                w.kv(KEY_PREPROC_IMAGE_SIZE, uint32_t(1008));
                g2_add_tower(w, hp, patch_size, n_side * n_side, true, {});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "weight"), {3, 3, hp.n_embd, C1});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "bias"),   {C1});
                w.tensor(fmt(TN_LLAVA_PROJ, 1, "weight"), {3, 3, C1, C2});
                w.tensor(fmt(TN_LLAVA_PROJ, 1, "bias"),   {C2});
                w.tensor(fmt(TN_MM_PROJECTOR, "weight"),  {C2, hp.n_proj});
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_YASA2:
            {
                // convnext v2: patchify 4x4, stage 0 at C0, stage 1 downsample to C1, pooled to 8x8 tokens
                hp.n_layer = 0;
                const uint32_t image_size = 64;
                const uint32_t patch_size = 4;
                const int64_t  C0         = hp.n_embd / 2;
                const int64_t  C1         = hp.n_embd;
                add_vision_kv(w, proj, hp, image_size, patch_size);
                w.tensor(TN_PATCH_EMBD, {patch_size, patch_size, 3, C0});
                w.tensor(TN_PATCH_BIAS, {C0});
                w.norm  (TN_YASA_PATCH_LN_W, C0);
                w.tensor(TN_YASA_PATCH_LN_B, {C0});
                auto add_blocks = [&](int s, int64_t C) {
                    w.tensor(fmt(TN_YASA_STAGE_BLK, s, 0, "dw",  "weight"), {7, 7, 1, C});
                    w.tensor(fmt(TN_YASA_STAGE_BLK, s, 0, "dw",  "bias"),   {C});
                    w.norm  (fmt(TN_YASA_STAGE_BLK, s, 0, "ln",  "weight"), C);
                    w.tensor(fmt(TN_YASA_STAGE_BLK, s, 0, "ln",  "bias"),   {C});
                    w.tensor(fmt(TN_YASA_STAGE_BLK, s, 0, "pw1", "weight"), {C, 4 * C});
                    w.tensor(fmt(TN_YASA_STAGE_BLK, s, 0, "pw1", "bias"),   {4 * C});
                    w.tensor(fmt(TN_YASA_STAGE_BLK, s, 0, "grn", "weight"), {4 * C});
                    w.tensor(fmt(TN_YASA_STAGE_BLK, s, 0, "grn", "bias"),   {4 * C});
                    w.tensor(fmt(TN_YASA_STAGE_BLK, s, 0, "pw2", "weight"), {4 * C, C});
                    w.tensor(fmt(TN_YASA_STAGE_BLK, s, 0, "pw2", "bias"),   {C});
                };
                add_blocks(0, C0);
                w.norm  (fmt(TN_YASA_STAGE_DOWN_LN,   1, "weight"), C0);
                w.tensor(fmt(TN_YASA_STAGE_DOWN_LN,   1, "bias"),   {C0});
                w.tensor(fmt(TN_YASA_STAGE_DOWN_CONV, 1, "weight"), {2, 2, C0, C1});
                w.tensor(fmt(TN_YASA_STAGE_DOWN_CONV, 1, "bias"),   {C1});
                add_blocks(1, C1);
                w.norm  (TN_YASA_BACKBONE_LN_W, C1);
                w.tensor(TN_YASA_BACKBONE_LN_B, {C1});
                w.tensor(TN_YASA_POS_EMBD, {C1, 64});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "weight"), {C1, H});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "bias"),   {H});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "weight"), {H, hp.n_proj});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "bias"),   {hp.n_proj});
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_LFM3VL:
            {
                // layer 0: gated 3x3 depthwise conv block, layer 1: GQA attention with qk-norm and 2D mrope
                const uint32_t image_size = 256;
                const uint32_t patch_size = 16;
                const uint32_t n_head_kv  = 1;
                const int64_t  d_head     = hp.n_embd / hp.n_head;
                const int64_t  patch_area = 4 * patch_size * patch_size;
                add_vision_kv(w, proj, hp, image_size, patch_size);
                w.kv(KEY_USE_SILU, true);
                w.kv(fmt(KEY_N_HEAD_KV, "vision"), n_head_kv);
                w.kv(KEY_SPATIAL_MERGE_SIZE, uint32_t(2));
                w.kv(KEY_IMAGE_MIN_PIXELS, uint32_t(16 * patch_area));
                w.kv(KEY_IMAGE_MAX_PIXELS, uint32_t(256 * patch_area));
                w.kv(KEY_IMAGE_RESIZE_ALGO, "bilinear");
                // one patchifier kernel per temporal slice
                w.tensor(TN_PATCH_EMBD,   {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(TN_PATCH_EMBD_1, {patch_size, patch_size, 3, hp.n_embd});
                w.norm(fmt(TN_LFM3VL_EMBEDDING_NORM, "v", "weight"), hp.n_embd);
                for (int il = 0; il < (int) hp.n_layer; il++) {
                    w.norm(fmt(TN_LN_1, "v", il, "weight"), hp.n_embd);
                    w.norm(fmt(TN_LN_2, "v", il, "weight"), hp.n_embd);
                    if (il == 0) {
                        w.tensor(fmt(TN_LFM3VL_CONV2D_IN_PROJ,  "v", il, "weight"), {hp.n_embd, 3 * hp.n_embd});
                        w.tensor(fmt(TN_LFM3VL_CONV2D_SPATIAL,  "v", il, "weight"), {3, 3, 1, hp.n_embd});
                        w.tensor(fmt(TN_LFM3VL_CONV2D_OUT_PROJ, "v", il, "weight"), {hp.n_embd, hp.n_embd});
                    } else {
                        w.tensor(fmt(TN_ATTN_Q,      "v", il, "weight"), {hp.n_embd, hp.n_embd});
                        w.tensor(fmt(TN_ATTN_K,      "v", il, "weight"), {hp.n_embd, n_head_kv * d_head});
                        w.tensor(fmt(TN_ATTN_V,      "v", il, "weight"), {hp.n_embd, n_head_kv * d_head});
                        w.tensor(fmt(TN_ATTN_OUTPUT, "v", il, "weight"), {hp.n_embd, hp.n_embd});
                        w.norm  (fmt(TN_ATTN_Q_NORM, "v", il, "weight"), d_head);
                        w.norm  (fmt(TN_ATTN_K_NORM, "v", il, "weight"), d_head);
                    }
                    w.tensor(fmt(TN_FFN_UP,   "v", il, "weight"), {hp.n_embd, hp.n_ff});
                    w.tensor(fmt(TN_FFN_GATE, "v", il, "weight"), {hp.n_embd, hp.n_ff});
                    w.tensor(fmt(TN_FFN_DOWN, "v", il, "weight"), {hp.n_ff, hp.n_embd});
                }
                w.norm  (TN_MM_INP_NORM,   hp.n_embd);
                w.tensor(TN_MM_INP_NORM_B, {hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "weight"), {4 * hp.n_embd, H});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "bias"),   {H});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "weight"), {H, hp.n_proj});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "bias"),   {hp.n_proj});
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_GRANITE4_VISION:
            {
                // siglip on llava-next anyres tiles, one window qformer per feature layer
                // block 0 downsamples by interpolation, block 1 by a spatial gather (offset 0)
                // the qformer has d_head = 64
                const uint32_t image_size  = 128;
                const uint32_t patch_size  = 16;
                const int64_t  tile_side   = image_size / patch_size;
                const int64_t  window_side = 4;
                const int64_t  query_side  = 2;
                const int64_t  n_blocks    = 2;
                hp.n_proj = hp.n_proj / n_blocks;
                add_vision_kv(w, proj, hp, image_size, patch_size);
                w.kv(KEY_USE_GELU, true);
                w.kv(KEY_IMAGE_GRID_PINPOINTS, std::vector<int32_t>{128, 256, 256, 128, 256, 256});
                w.kv(fmt(KEY_FEATURE_LAYERS, "vision"), std::vector<int32_t>{0, 1});
                w.kv(KEY_PROJ_SPATIAL_OFFSETS, std::vector<int32_t>{-1, 0});
                w.kv(KEY_PROJ_SAMPLE_QUERY_SIDE,  uint32_t(query_side));
                w.kv(KEY_PROJ_SAMPLE_WINDOW_SIDE, uint32_t(window_side));
                vit_opts o;
                o.post_ln = false;
                g2_add_tower(w, hp, patch_size, tile_side * tile_side, true, o);
                w.tensor(TN_IMAGE_NEWLINE, {hp.n_proj});
                const char * p = "v";
                for (int b = 0; b < (int) n_blocks; b++) {
                    w.tensor(fmt(TN_MULTI_PROJ_IMG_POS, b), {hp.n_embd, window_side * window_side});
                    w.tensor(fmt(TN_MULTI_PROJ_QUERY, p, b), {hp.n_embd, query_side * query_side});
                    w.tensor(fmt(TN_MULTI_PROJ_LINEAR, p, b, "weight"), {hp.n_embd, hp.n_proj});
                    w.tensor(fmt(TN_MULTI_PROJ_LINEAR, p, b, "bias"),   {hp.n_proj});
                    for (const char * n : {TN_MULTI_PROJ_NORM, TN_MULTI_PROJ_POST_NORM, TN_QF_SELF_ATTN_N, TN_QF_CROSS_ATTN_N, TN_QF_FFN_NORM}) {
                        w.norm  (fmt(n, p, b, "weight"), hp.n_embd);
                        w.tensor(fmt(n, p, b, "bias"),   {hp.n_embd});
                    }
                    for (const char * n : {TN_QF_SELF_ATTN_Q, TN_QF_SELF_ATTN_K, TN_QF_SELF_ATTN_V, TN_QF_SELF_ATTN_O,
                                           TN_QF_CROSS_ATTN_Q, TN_QF_CROSS_ATTN_K, TN_QF_CROSS_ATTN_V, TN_QF_CROSS_ATTN_O}) {
                        w.tensor(fmt(n, p, b, "weight"), {hp.n_embd, hp.n_embd});
                        w.tensor(fmt(n, p, b, "bias"),   {hp.n_embd});
                    }
                    w.tensor(fmt(TN_QF_FFN_UP,   p, b, "weight"), {hp.n_embd, hp.n_ff});
                    w.tensor(fmt(TN_QF_FFN_UP,   p, b, "bias"),   {hp.n_ff});
                    w.tensor(fmt(TN_QF_FFN_DOWN, p, b, "weight"), {hp.n_ff, hp.n_embd});
                    w.tensor(fmt(TN_QF_FFN_DOWN, p, b, "bias"),   {hp.n_embd});
                }
                tm.n_embd_out = n_blocks * hp.n_proj;
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_GRANITE_DOCLING_V2:
            {
                // small SigLIP-style ViT with coarse connector and two deepstack taps
                const uint32_t image_size = 32;
                const uint32_t patch_size = 16;
                const uint32_t scale_factor = 2;
                const int64_t n_pos = (image_size / patch_size) * (image_size / patch_size);
                const int64_t deepstack_in = hp.n_embd * scale_factor * scale_factor;
                const std::vector<int32_t> feature_layers = {0, 1};

                add_vision_kv(w, proj, hp, image_size, patch_size);
                w.kv(KEY_USE_GELU, true);
                w.kv(KEY_PROJ_SCALE_FACTOR, scale_factor);
                w.kv(KEY_PREPROC_MAX_PATCHES, uint32_t(2));
                w.kv(fmt(KEY_FEATURE_LAYERS, "vision"), feature_layers);
                w.tensor(TN_PATCH_EMBD, {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(fmt(TN_POS_EMBD, "v"), {hp.n_embd, n_pos});

                vit_opts o;
                o.post_ln = false;
                add_vit(w, "v", hp.n_layer, hp.n_embd, hp.n_ff, o);

                w.norm(TN_MM_INP_NORM, hp.n_embd);
                w.tensor(TN_MM_INP_NORM_B, {hp.n_embd});
                w.tensor(TN_MM_INP_PROJ, {deepstack_in, hp.n_proj});
                w.norm(fmt(TN_MM_PRE_NORM, "weight"), hp.n_proj);
                w.tensor(fmt(TN_MM_PRE_NORM, "bias"), {hp.n_proj});
                w.tensor(fmt(TN_MM_DOWN, "weight"), {hp.n_proj, hp.n_proj});
                w.norm(fmt(TN_MM_POST_FC_NORM, "weight"), hp.n_proj);
                w.tensor(fmt(TN_MM_POST_FC_NORM, "bias"), {hp.n_proj});

                for (const int32_t il : feature_layers) {
                    w.norm(fmt(TN_DEEPSTACK_NORM, il, "weight"), deepstack_in);
                    w.tensor(fmt(TN_DEEPSTACK_NORM, il, "bias"), {deepstack_in});
                    w.tensor(fmt(TN_DEEPSTACK_FC1, il, "weight"), {deepstack_in, hp.n_ff});
                    w.tensor(fmt(TN_DEEPSTACK_FC1, il, "bias"), {hp.n_ff});
                    w.tensor(fmt(TN_DEEPSTACK_FC2, il, "weight"), {hp.n_ff, hp.n_proj});
                    w.tensor(fmt(TN_DEEPSTACK_FC2, il, "bias"), {hp.n_proj});
                }

                tm.n_embd_out = hp.n_proj * (1 + feature_layers.size());
                tm.image_sizes = {{32, 32}, {64, 32}};
                tm.vision = true;
            } break;
        default:
            return false;
    }
    return true;
}

//
// group g3: vision models with custom encoders, and the legacy omni type
//

// SAM encoder of deepseek-ocr: 1024 px / 16 = 64x64 patches, window attention, one global layer, neck, 2 stride-2 convs
// returns the number of output channels
static int64_t g3_add_sam(mmproj_writer & w, int64_t c_out) {
    const int64_t  n_embd  = 32;
    const int64_t  n_head  = 2;
    const int64_t  d_head  = n_embd / n_head;
    const int64_t  n_ff    = 2 * n_embd;
    const int64_t  c_neck  = 16;
    const uint32_t window  = 14;
    // the layer 2 is the first global attention layer
    const uint32_t n_layer = 3;
    w.kv(KEY_SAM_N_BLOCK, n_layer);
    w.kv(KEY_SAM_N_HEAD,  uint32_t(n_head));
    w.kv(KEY_SAM_N_EMBD,  uint32_t(n_embd));
    w.kv(KEY_ATTN_WINDOW_SIZE, window);
    w.tensor(fmt(TN_SAM_PATCH_EMBD, "weight"), {16, 16, 3, n_embd});
    w.tensor(fmt(TN_SAM_PATCH_EMBD, "bias"),   {n_embd});
    w.tensor(fmt(TN_SAM_POS_EMBD,   "weight"), {n_embd, 64, 64});
    for (int il = 0; il < (int) n_layer; il++) {
        const int64_t n_rel = il == 2 ? 2 * 64 - 1 : 2 * window - 1;
        w.tensor(fmt(TN_SAM_ATTN_QKV, il, "weight"), {n_embd, 3 * n_embd});
        w.tensor(fmt(TN_SAM_ATTN_QKV, il, "bias"),   {3 * n_embd});
        w.tensor(fmt(TN_SAM_ATTN_OUT, il, "weight"), {n_embd, n_embd});
        w.tensor(fmt(TN_SAM_ATTN_OUT, il, "bias"),   {n_embd});
        w.norm  (fmt(TN_SAM_PRE_NORM,  il, "weight"), n_embd);
        w.tensor(fmt(TN_SAM_PRE_NORM,  il, "bias"),   {n_embd});
        w.norm  (fmt(TN_SAM_POST_NORM, il, "weight"), n_embd);
        w.tensor(fmt(TN_SAM_POST_NORM, il, "bias"),   {n_embd});
        w.tensor(fmt(TN_SAM_ATTN_POS_H, il, "weight"), {d_head, n_rel});
        w.tensor(fmt(TN_SAM_ATTN_POS_W, il, "weight"), {d_head, n_rel});
        w.tensor(fmt(TN_SAM_FFN_UP,   il, "weight"), {n_embd, n_ff});
        w.tensor(fmt(TN_SAM_FFN_UP,   il, "bias"),   {n_ff});
        w.tensor(fmt(TN_SAM_FFN_DOWN, il, "weight"), {n_ff, n_embd});
        w.tensor(fmt(TN_SAM_FFN_DOWN, il, "bias"),   {n_embd});
    }
    w.tensor(fmt(TN_SAM_NECK, 0, "weight"), {1, 1, n_embd, c_neck});
    w.norm  (fmt(TN_SAM_NECK, 1, "weight"), c_neck);
    w.tensor(fmt(TN_SAM_NECK, 1, "bias"),   {c_neck});
    w.tensor(fmt(TN_SAM_NECK, 2, "weight"), {3, 3, c_neck, c_neck});
    w.norm  (fmt(TN_SAM_NECK, 3, "weight"), c_neck);
    w.tensor(fmt(TN_SAM_NECK, 3, "bias"),   {c_neck});
    w.tensor(fmt(TN_SAM_NET, 2, "weight"), {3, 3, c_neck, 2 * c_neck});
    w.tensor(fmt(TN_SAM_NET, 3, "weight"), {3, 3, 2 * c_neck, c_out});
    return c_out;
}

static bool make_mmproj_g3(projector_type proj, mmproj_writer & w, test_model & tm) {
    enc_hparams hp;
    tm.n_embd_out = hp.n_proj;
    switch (proj) {
        case PROJECTOR_TYPE_QWEN25O:
            {
                // one projector type for both encoders: qwen2.5vl vision + qwen2 audio (whisper, avgpool, fc)
                const uint32_t patch_size = 14;
                const uint32_t n_mel      = 128;
                add_vision_kv(w, proj, hp, 560, patch_size);
                add_audio_kv(w, proj, hp, n_mel);
                w.kv(KEY_USE_SILU, true);
                w.kv(KEY_WIN_ATTN_PATTERN, uint32_t(2));
                w.tensor(TN_PATCH_EMBD,   {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(TN_PATCH_EMBD_1, {patch_size, patch_size, 3, hp.n_embd});
                vit_opts ov;
                ov.ln_bias  = false;
                ov.ffn_gate = true;
                add_vit(w, "v", hp.n_layer, hp.n_embd, hp.n_ff, ov);
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "weight"), {4 * hp.n_embd, 4 * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "bias"),   {4 * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "weight"), {4 * hp.n_embd, hp.n_proj});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "bias"),   {hp.n_proj});

                w.tensor(fmt(TN_CONV1D, 1, "weight"), {3, n_mel, hp.n_embd});
                w.tensor(fmt(TN_CONV1D, 1, "bias"),   {1, hp.n_embd});
                w.tensor(fmt(TN_CONV1D, 2, "weight"), {3, hp.n_embd, hp.n_embd});
                w.tensor(fmt(TN_CONV1D, 2, "bias"),   {1, hp.n_embd});
                w.tensor(fmt(TN_POS_EMBD, "a"), {hp.n_embd, 1500});
                vit_opts oa;
                oa.k_bias = false;
                add_vit(w, "a", hp.n_layer, hp.n_embd, hp.n_ff, oa);
                w.tensor(fmt(TN_MM_AUDIO_FC, "weight"), {hp.n_embd, hp.n_proj});
                w.tensor(fmt(TN_MM_AUDIO_FC, "bias"),   {hp.n_proj});
                tm.vision     = true;
                tm.audio      = true;
                tm.text_mrope = true;
            } break;
        case PROJECTOR_TYPE_GEMMA4V:
            {
                // learned 2D pos tables + 2D rope, rms norms with post norms, 3x3 avg pooling
                const uint32_t patch_size = 16;
                const int64_t  pos_size   = 1024;
                const int64_t  d_head     = hp.n_embd / hp.n_head;
                add_vision_kv(w, proj, hp, 224, patch_size);
                w.kv(KEY_USE_GELU, true);
                w.tensor(TN_PATCH_EMBD, {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(fmt(TN_POS_EMBD, "v"), {hp.n_embd, pos_size, 2});
                for (int il = 0; il < (int) hp.n_layer; il++) {
                    for (const char * x : {"q", "k", "v"}) {
                        w.tensor(fmt("v.blk.%d.attn_%s.weight", il, x), {hp.n_embd, hp.n_embd});
                    }
                    w.norm(fmt(TN_ATTN_Q_NORM, "v", il, "weight"), d_head);
                    w.norm(fmt(TN_ATTN_K_NORM, "v", il, "weight"), d_head);
                    w.tensor(fmt(TN_ATTN_OUTPUT, "v", il, "weight"), {hp.n_embd, hp.n_embd});
                    w.norm(fmt(TN_LN_1,           "v", il, "weight"), hp.n_embd);
                    w.norm(fmt(TN_LN_2,           "v", il, "weight"), hp.n_embd);
                    w.norm(fmt(TN_ATTN_POST_NORM, "v", il, "weight"), hp.n_embd);
                    w.norm(fmt(TN_FFN_POST_NORM,  "v", il, "weight"), hp.n_embd);
                    w.tensor(fmt(TN_FFN_UP,   "v", il, "weight"), {hp.n_embd, hp.n_ff});
                    w.tensor(fmt(TN_FFN_GATE, "v", il, "weight"), {hp.n_embd, hp.n_ff});
                    w.tensor(fmt(TN_FFN_DOWN, "v", il, "weight"), {hp.n_ff, hp.n_embd});
                    w.tensor(fmt(TN_LS_OUT,   "v", il, "weight"), {1}, 1.0f);
                }
                // clippable linear: clamp scalars on one layer weight and on the projector
                for (const std::string & base : {fmt("v.blk.%d.attn_q", 0), std::string("mm.input_projection")}) {
                    w.tensor(base + ".input_min",  {1}, -1.0f);
                    w.tensor(base + ".input_max",  {1},  1.0f);
                    w.tensor(base + ".output_min", {1}, -1.0f);
                    w.tensor(base + ".output_max", {1},  1.0f);
                }
                w.tensor(TN_STD_BIAS,  {hp.n_embd});
                w.tensor(TN_STD_SCALE, {hp.n_embd}, 1.0f);
                w.tensor(TN_MM_INP_PROJ, {hp.n_embd, hp.n_proj});
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_GEMMA4UV:
            {
                // no transformer: im2col + norm + linear on 48x48 patches (16 x pooling 3), pos tables, norm
                const uint32_t patch_size = 16;
                const int64_t  p          = patch_size * 3;
                const int64_t  pos_size   = 1120; // max image tokens
                hp.n_head  = 0;
                hp.n_ff    = 0;
                hp.n_layer = 0;
                add_vision_kv(w, proj, hp, 224, patch_size);
                w.kv(KEY_USE_GELU, true);
                w.tensor(TN_PATCH_EMBD, {p * p * 3, hp.n_embd});
                w.tensor(TN_PATCH_BIAS, {hp.n_embd});
                w.tensor(fmt(TN_POS_EMBD, "v"), {hp.n_embd, pos_size, 2});
                for (int i = 1; i <= 3; i++) {
                    const int64_t n = i == 1 ? p * p * 3 : hp.n_embd;
                    w.norm(fmt(TN_PATCH_NORM, i, "weight"), n);
                    w.tensor(fmt(TN_PATCH_NORM, i, "bias"), {n});
                }
                w.tensor(TN_MM_INP_PROJ, {hp.n_embd, hp.n_proj});
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_GEMMA3NV:
            {
                // mobilenetv5: stem, 4 stages (edge residual, inverted residual, MQA), multi-scale fusion -> 16x16 tokens
                // 512 px: stem 256, stages 128/64/32/16, fusion at 32 then avg pool 2 -> 16x16 = image_size / patch_size
                const uint32_t image_size = 512;
                const uint32_t patch_size = 2;
                // n_mmproj_embd() reads ne[0] of the input projection, so it must be square
                hp.n_proj = hp.n_embd;
                tm.n_embd_out = hp.n_proj;
                add_vision_kv(w, proj, hp, image_size, patch_size);
                w.kv(KEY_IMAGE_MEAN, std::vector<float>{0.0f, 0.0f, 0.0f});
                w.kv(KEY_IMAGE_STD,  std::vector<float>{1.0f, 1.0f, 1.0f});

                auto conv = [&](const std::string & name, int64_t k, int64_t c_in, int64_t c_out) {
                    w.tensor(name, {k, k, c_in, c_out});
                };
                auto blk = [&](int s, int b, const char * suffix) {
                    return fmt("v.blk.%d.%d.%s", s, b, suffix);
                };
                // edge residual: 3x3 expand conv + 1x1 linear conv
                auto edge = [&](int s, int b, int64_t c_in, int64_t c_out) {
                    const int64_t c_exp = 2 * c_in;
                    conv(blk(s, b, "conv_exp.weight"), 3, c_in, c_exp);
                    w.norm(blk(s, b, "bn1.weight"), c_exp);
                    conv(blk(s, b, "conv_pwl.weight"), 1, c_exp, c_out);
                    w.norm(blk(s, b, "bn2.weight"), c_out);
                };
                // universal inverted residual, the stride of a stage start is on dw_mid
                auto uir = [&](int s, int b, int64_t c_in, int64_t c_out, bool dw_start, bool dw_mid) {
                    const int64_t c_exp = 2 * c_in;
                    if (dw_start) {
                        conv(blk(s, b, "dw_start.conv.weight"), 3, 1, c_in);
                        w.norm(blk(s, b, "dw_start.bn.weight"), c_in);
                    }
                    conv(blk(s, b, "pw_exp.conv.weight"), 1, c_in, c_exp);
                    w.norm(blk(s, b, "pw_exp.bn.weight"), c_exp);
                    if (dw_mid) {
                        conv(blk(s, b, "dw_mid.conv.weight"), 5, 1, c_exp);
                        w.norm(blk(s, b, "dw_mid.bn.weight"), c_exp);
                    }
                    conv(blk(s, b, "pw_proj.conv.weight"), 1, c_exp, c_out);
                    w.norm(blk(s, b, "pw_proj.bn.weight"), c_out);
                    w.tensor(blk(s, b, "layer_scale.gamma"), {1, 1, c_out}, 1.0f);
                };
                // multi-query attention with stride-2 downsampled k/v
                auto mqa = [&](int s, int b, int64_t c) {
                    const int64_t d = 16;
                    const int64_t n_head = 2;
                    w.norm(blk(s, b, "norm.weight"), c);
                    conv(blk(s, b, "attn.query.proj.weight"), 1, c, d * n_head);
                    conv(blk(s, b, "attn.key.down_conv.weight"), 3, 1, c);
                    w.norm(blk(s, b, "attn.key.norm.weight"), c);
                    conv(blk(s, b, "attn.key.proj.weight"), 1, c, d);
                    conv(blk(s, b, "attn.value.down_conv.weight"), 3, 1, c);
                    w.norm(blk(s, b, "attn.value.norm.weight"), c);
                    conv(blk(s, b, "attn.value.proj.weight"), 1, c, d);
                    conv(blk(s, b, "attn.output.proj.weight"), 1, d * n_head, c);
                    w.tensor(blk(s, b, "layer_scale.gamma"), {1, 1, c}, 1.0f);
                };

                const int64_t c0 = 8, c1 = 16, c2 = 16, c3 = 32, c4 = 32;
                conv(TN_MNV5_STEM_CONV, 3, 3, c0);
                w.tensor(TN_MNV5_STEM_BIAS, {1, 1, c0});
                w.norm(TN_MNV5_STEM_BN, c0);
                edge(0, 0, c0, c1);
                edge(0, 1, c1, c1);
                uir(1, 0, c1, c2, true,  true);
                uir(1, 1, c2, c2, false, false);
                uir(2, 0, c2, c3, true,  true);
                mqa(2, 1, c3);
                uir(3, 0, c3, c4, false, true);
                mqa(3, 1, c4);

                const int64_t c_msfa = 2 * hp.n_embd;
                conv(TN_MNV5_MSFA_FFN_EXP_W, 1, c3 + c4, c_msfa);
                w.norm(TN_MNV5_MSFA_FFN_EXP_BN, c_msfa);
                conv(TN_MNV5_MSFA_FFN_PROJ_W, 1, c_msfa, hp.n_embd);
                w.norm(TN_MNV5_MSFA_FFN_PROJ_BN, hp.n_embd);
                w.norm(TN_MNV5_MSFA_NORM, hp.n_embd);

                w.norm(TN_MM_SOFT_EMB_N, hp.n_embd);
                w.tensor(TN_MM_INP_PROJ, {hp.n_embd, hp.n_proj});
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_DEEPSEEKOCR:
            {
                // SAM -> CLIP on the 16x16 SAM grid (+ CLS), concat CLIP and SAM features -> fc, newline + view separator
                // the loader fixes the sizes: 1024 px global view, 640 px tiles fused per row
                const int64_t c_sam = g3_add_sam(w, hp.n_embd);
                add_vision_kv(w, proj, hp, 1024, 16);
                w.tensor(TN_CLASS_EMBD, {hp.n_embd});
                w.tensor(fmt(TN_POS_EMBD, "v"), {hp.n_embd, 16 * 16 + 1});
                w.norm(fmt(TN_LN_PRE, "v", "weight"), hp.n_embd);
                w.tensor(fmt(TN_LN_PRE, "v", "bias"), {hp.n_embd});
                vit_opts o;
                o.post_ln = false;
                add_vit(w, "v", hp.n_layer, hp.n_embd, hp.n_ff, o);
                w.tensor(fmt(TN_MM_PROJECTOR, "weight"), {hp.n_embd + c_sam, hp.n_proj});
                w.tensor(fmt(TN_MM_PROJECTOR, "bias"),   {hp.n_proj});
                w.tensor(TN_IMAGE_NEWLINE,   {hp.n_proj});
                w.tensor(TN_IMAGE_SEPERATOR, {hp.n_proj});
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_DEEPSEEKOCR2:
            {
                // SAM -> qwen2 encoder (GQA, rope) over SAM tokens + learned queries, causal over the queries -> fc
                // 1024 px global view (256 queries), 768 px tiles (144 queries)
                g3_add_sam(w, hp.n_embd);
                add_vision_kv(w, proj, hp, 1024, 16);
                w.kv(fmt(KEY_N_HEAD_KV, "vision"), uint32_t(1));
                const int64_t n_embd_kv = hp.n_embd / hp.n_head;
                for (int il = 0; il < (int) hp.n_layer; il++) {
                    w.tensor(fmt(TN_ATTN_Q, "v", il, "weight"), {hp.n_embd, hp.n_embd});
                    w.tensor(fmt(TN_ATTN_Q, "v", il, "bias"),   {hp.n_embd});
                    w.tensor(fmt(TN_ATTN_K, "v", il, "weight"), {hp.n_embd, n_embd_kv});
                    w.tensor(fmt(TN_ATTN_K, "v", il, "bias"),   {n_embd_kv});
                    w.tensor(fmt(TN_ATTN_V, "v", il, "weight"), {hp.n_embd, n_embd_kv});
                    w.tensor(fmt(TN_ATTN_V, "v", il, "bias"),   {n_embd_kv});
                    w.tensor(fmt(TN_ATTN_OUTPUT, "v", il, "weight"), {hp.n_embd, hp.n_embd});
                    w.norm(fmt(TN_LN_1, "v", il, "weight"), hp.n_embd);
                    w.norm(fmt(TN_LN_2, "v", il, "weight"), hp.n_embd);
                    w.tensor(fmt(TN_FFN_UP,   "v", il, "weight"), {hp.n_embd, hp.n_ff});
                    w.tensor(fmt(TN_FFN_GATE, "v", il, "weight"), {hp.n_embd, hp.n_ff});
                    w.tensor(fmt(TN_FFN_DOWN, "v", il, "weight"), {hp.n_ff, hp.n_embd});
                }
                w.norm(fmt(TN_LN_POST, "v", "weight"), hp.n_embd);
                w.tensor(fmt(TN_RESMPL_QUERY, 1024, "weight"), {hp.n_embd, 256});
                w.tensor(fmt(TN_RESMPL_QUERY, 768,  "weight"), {hp.n_embd, 144});
                w.tensor(fmt(TN_MM_PROJECTOR, "weight"), {hp.n_embd, hp.n_proj});
                w.tensor(fmt(TN_MM_PROJECTOR, "bias"),   {hp.n_proj});
                w.tensor(TN_IMAGE_SEPERATOR, {hp.n_proj});
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_DEEPSEEK4V:
        case PROJECTOR_TYPE_DEEPSEEK41V:
            {
                // native-resolution ViT (fused qkv, 2D rope, swiglu) + 3x3 unfold merge + gelu MLP + learned sentinel rows
                const uint32_t patch_size = 16;
                const uint32_t n_merge    = 3;
                const int64_t  n_mid      = 2 * hp.n_embd;
                add_vision_kv(w, proj, hp, patch_size * n_merge * 16, patch_size);
                w.kv(KEY_USE_SILU, true);
                w.kv(KEY_PROJ_SCALE_FACTOR, n_merge);
                w.kv(KEY_IMAGE_MIN_PIXELS, uint32_t(16 * patch_size * patch_size * n_merge * n_merge));
                w.tensor(TN_PATCH_EMBD, {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(TN_PATCH_BIAS, {hp.n_embd});
                for (int il = 0; il < (int) hp.n_layer; il++) {
                    w.tensor(fmt(TN_ATTN_QKV,    "v", il, "weight"), {hp.n_embd, 3 * hp.n_embd});
                    w.tensor(fmt(TN_ATTN_OUTPUT, "v", il, "weight"), {hp.n_embd, hp.n_embd});
                    w.norm(fmt(TN_LN_1, "v", il, "weight"), hp.n_embd);
                    w.norm(fmt(TN_LN_2, "v", il, "weight"), hp.n_embd);
                    w.tensor(fmt(TN_FFN_UP,   "v", il, "weight"), {hp.n_embd, hp.n_ff});
                    w.tensor(fmt(TN_FFN_GATE, "v", il, "weight"), {hp.n_embd, hp.n_ff});
                    w.tensor(fmt(TN_FFN_DOWN, "v", il, "weight"), {hp.n_ff, hp.n_embd});
                }
                w.norm(fmt(TN_LN_POST, "v", "weight"), hp.n_embd);
                w.tensor(fmt(TN_LLAVA_PROJ, 1, "weight"), {n_merge * n_merge * hp.n_embd, n_mid});
                w.tensor(fmt(TN_LLAVA_PROJ, 1, "bias"),   {n_mid});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "weight"), {n_mid, hp.n_proj});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "bias"),   {hp.n_proj});
                w.tensor(TN_IMAGE_NEWLINE, {hp.n_proj});
                w.tensor(TN_TOK_IMG_START, {hp.n_proj});
                w.tensor(TN_TOK_IMG_END,   {hp.n_proj});
                if (proj == PROJECTOR_TYPE_DEEPSEEK4V) {
                    w.tensor(TN_TOK_IMG_PAD, {hp.n_proj});
                }
                tm.vision = true;
            } break;
        default:
            return false;
    }
    return true;
}

//
// group g4: audio input encoders, including streaming
//

// whisper conv stem + transformer, no k bias
static void g4_add_whisper(mmproj_writer & w, const enc_hparams & hp, uint32_t n_mel, int64_t n_pos = 1500) {
    w.tensor(fmt(TN_CONV1D, 1, "weight"), {3, n_mel, hp.n_embd});
    w.tensor(fmt(TN_CONV1D, 1, "bias"),   {1, hp.n_embd});
    w.tensor(fmt(TN_CONV1D, 2, "weight"), {3, hp.n_embd, hp.n_embd});
    w.tensor(fmt(TN_CONV1D, 2, "bias"),   {1, hp.n_embd});
    w.tensor(fmt(TN_POS_EMBD, "a"), {hp.n_embd, n_pos});
    vit_opts o;
    o.k_bias = false;
    add_vit(w, "a", hp.n_layer, hp.n_embd, hp.n_ff, o);
}

// tensor with explicit values, for the frontend tensors that need valid values (mel filters, window)
static void g4_tensor_data(mmproj_writer & w, const std::string & name, const std::vector<float> & data) {
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() + data.size() * sizeof(float),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    ggml_context * ctx = ggml_init(params);
    w.ctxs.emplace_back(ctx);
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) data.size());
    ggml_set_name(t, name.c_str());
    memcpy(t->data, data.data(), ggml_nbytes(t));
    gguf_add_tensor(w.gguf.get(), t);
}

// non-negative mel filterbank [n_mel, n_fft/2 + 1] and hann window
static void g4_add_mel_frontend(mmproj_writer & w, uint32_t n_mel, int n_fft, int n_window) {
    std::vector<float> filters((size_t) n_mel * (n_fft / 2 + 1));
    fill_normal(filters.data(), filters.size(), TN_MEL_FILTERS, 0.0f, 0.01f);
    for (float & v : filters) {
        v = fabsf(v);
    }
    g4_tensor_data(w, TN_MEL_FILTERS, filters);
    std::vector<float> window(n_window);
    for (int i = 0; i < n_window; i++) {
        window[i] = 0.5f - 0.5f * cosf(2.0f * TEST_PI * i / n_window);
    }
    g4_tensor_data(w, TN_WINDOW, window);
}

// nemo conv subsampling: conv2d s2, dw s2 + pw, dw s2 + pw, then a linear layer
static void g4_add_pre_encode(mmproj_writer & w, const enc_hparams & hp, uint32_t n_mel, int64_t n_ch) {
    w.tensor(fmt(TN_CONV1D, 0, "weight"), {3, 3, 1, n_ch});
    w.tensor(fmt(TN_CONV1D, 0, "bias"),   {1, 1, n_ch});
    for (int i : {2, 5}) {
        w.tensor(fmt(TN_CONV1D, i,     "weight"), {3, 3, 1, n_ch});
        w.tensor(fmt(TN_CONV1D, i,     "bias"),   {1, 1, n_ch});
        w.tensor(fmt(TN_CONV1D, i + 1, "weight"), {1, 1, n_ch, n_ch});
        w.tensor(fmt(TN_CONV1D, i + 1, "bias"),   {1, 1, n_ch});
    }
    w.tensor(fmt(TN_PRE_ENCODE_OUT, "weight"), {(n_mel / 8) * n_ch, hp.n_embd});
    w.tensor(fmt(TN_PRE_ENCODE_OUT, "bias"),   {hp.n_embd});
}

// conformer block: macaron ffn, rel-pos attention, conv module
static void g4_add_conformer(mmproj_writer & w, const enc_hparams & hp, int64_t n_pos_in, int64_t k_dw, bool lin_bias, bool bn_stats) {
    const int64_t d_head = hp.n_embd / hp.n_head;
    for (int il = 0; il < (int) hp.n_layer; il++) {
        auto lin = [&](const char * tn, int64_t n_in, int64_t n_out, bool bias) {
            w.tensor(fmt(tn, "a", il, "weight"), {n_in, n_out});
            if (bias) {
                w.tensor(fmt(tn, "a", il, "bias"), {n_out});
            }
        };
        auto ln = [&](const char * tn) {
            w.norm(fmt(tn, "a", il, "weight"), hp.n_embd);
            w.tensor(fmt(tn, "a", il, "bias"), {hp.n_embd});
        };
        for (const char * tn : {TN_FFN_NORM, TN_LN_1, TN_NORM_CONV, TN_FFN_NORM_1, TN_LN_2}) {
            ln(tn);
        }
        lin(TN_FFN_UP,     hp.n_embd, hp.n_ff, lin_bias);
        lin(TN_FFN_DOWN,   hp.n_ff, hp.n_embd, lin_bias);
        lin(TN_FFN_UP_1,   hp.n_embd, hp.n_ff, lin_bias);
        lin(TN_FFN_DOWN_1, hp.n_ff, hp.n_embd, lin_bias);
        for (const char * tn : {TN_ATTN_Q, TN_ATTN_K, TN_ATTN_V, TN_ATTN_OUTPUT}) {
            lin(tn, hp.n_embd, hp.n_embd, lin_bias);
        }
        lin(TN_LINEAR_POS, n_pos_in, hp.n_embd, false);
        w.tensor(fmt(TN_POS_BIAS_U, "a", il), {d_head, hp.n_head});
        w.tensor(fmt(TN_POS_BIAS_V, "a", il), {d_head, hp.n_head});
        lin(TN_CONV_PW1, hp.n_embd, 2 * hp.n_embd, lin_bias);
        lin(TN_CONV_PW2, hp.n_embd, hp.n_embd, lin_bias);
        w.tensor(fmt(TN_CONV_DW, "a", il, "weight"), {k_dw, hp.n_embd});
        if (lin_bias) {
            w.tensor(fmt(TN_CONV_DW, "a", il, "bias"), {hp.n_embd});
        }
        ln(TN_CONV_NORM);
        if (bn_stats) {
            w.tensor(fmt(TN_CONV_NORM_MEAN, "a", il), {hp.n_embd});
            w.tensor(fmt(TN_CONV_NORM_VAR,  "a", il), {hp.n_embd}, 1.0f);
        }
    }
}

static bool make_mmproj_g4(projector_type proj, mmproj_writer & w, test_model & tm) {
    enc_hparams hp;
    tm.n_embd_out = hp.n_proj;
    switch (proj) {
        case PROJECTOR_TYPE_GEMMA3NA:
            {
                tm.audio = true;
                tm.todo  = "not implemented: the converter emits gemma3na for the gemma3n audio tower, but mtmd has no loader or graph for it (load_hparams throws unknown projector type)";
            } break;
        case PROJECTOR_TYPE_QWEN2A:
            {
                add_audio_kv(w, proj, hp, 128);
                g4_add_whisper(w, hp, 128);
                w.tensor(fmt(TN_MM_AUDIO_FC, "weight"), {hp.n_embd, hp.n_proj});
                w.tensor(fmt(TN_MM_AUDIO_FC, "bias"),   {hp.n_proj});
                tm.audio = true;
            } break;
        case PROJECTOR_TYPE_VOXTRAL:
            {
                const uint32_t n_stack = 4;
                add_audio_kv(w, proj, hp, 128);
                w.kv(KEY_A_PROJ_STACK_FACTOR, n_stack);
                g4_add_whisper(w, hp, 128);
                w.tensor(fmt(TN_MM_AUDIO_MLP, 1, "weight"), {n_stack * hp.n_embd, hp.n_proj});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 2, "weight"), {hp.n_proj, hp.n_proj});
                tm.audio = true;
            } break;
        case PROJECTOR_TYPE_MUSIC_FLAMINGO:
            {
                add_audio_kv(w, proj, hp, 128);
                g4_add_whisper(w, hp, 128);
                w.tensor(fmt(TN_MM_AUDIO_MLP, 1, "weight"), {hp.n_embd, hp.n_proj});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 1, "bias"),   {hp.n_proj});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 2, "weight"), {hp.n_proj, hp.n_proj});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 2, "bias"),   {hp.n_proj});
                tm.audio = true;
            } break;
        case PROJECTOR_TYPE_MERALION:
            {
                const uint32_t n_stack = 3;
                const int64_t  n_in    = n_stack * hp.n_embd;
                const int64_t  n_mid   = 2 * hp.n_embd;
                add_audio_kv(w, proj, hp, 80);
                w.kv(KEY_A_PROJ_STACK_FACTOR, n_stack);
                g4_add_whisper(w, hp, 80);
                w.norm(fmt(TN_MM_NORM_PRE, "weight"), n_in);
                w.tensor(fmt(TN_MM_NORM_PRE, "bias"), {n_in});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 0, "weight"), {n_in, n_mid});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 0, "bias"),   {n_mid});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 1, "weight"), {n_mid, n_mid});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 1, "bias"),   {n_mid});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 2, "weight"), {n_mid, n_mid});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 2, "bias"),   {n_mid});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 3, "weight"), {n_mid, hp.n_proj});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 3, "bias"),   {hp.n_proj});
                tm.audio = true;
            } break;
        case PROJECTOR_TYPE_GLMA:
            {
                const uint32_t n_stack = 4;
                add_audio_kv(w, proj, hp, 128);
                w.kv(KEY_A_PROJ_STACK_FACTOR, n_stack);
                g4_add_whisper(w, hp, 128);
                w.norm(fmt(TN_MM_NORM_PRE, "weight"), hp.n_embd);
                w.tensor(fmt(TN_MM_NORM_PRE, "bias"), {hp.n_embd});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 1, "weight"), {n_stack * hp.n_embd, hp.n_proj});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 1, "bias"),   {hp.n_proj});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 2, "weight"), {hp.n_proj, hp.n_proj});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 2, "bias"),   {hp.n_proj});
                w.tensor(TN_TOK_BOI, {hp.n_proj});
                w.tensor(TN_TOK_EOI, {hp.n_proj});
                tm.audio = true;
            } break;
        case PROJECTOR_TYPE_HIGGS_AUDIO:
            {
                add_audio_kv(w, proj, hp, 128);
                g4_add_whisper(w, hp, 128);
                w.tensor(fmt(TN_A_DOWNSAMPLE_CONV, "weight"), {3, 1, hp.n_embd});
                w.tensor(fmt(TN_A_DOWNSAMPLE_CONV, "bias"),   {hp.n_embd});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 1, "weight"), {hp.n_embd, hp.n_proj});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 1, "bias"),   {hp.n_proj});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 2, "weight"), {hp.n_proj, hp.n_proj});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 2, "bias"),   {hp.n_proj});
                tm.audio  = true;
                tm.stream = true;
            } break;
        case PROJECTOR_TYPE_QWEN3A:
        case PROJECTOR_TYPE_FISH_RT_A:
        case PROJECTOR_TYPE_DOTS3NOTE_A:
            {
                // 3x conv2d stride 2 over (frames, mel): 128 mel -> 16 rows
                const uint32_t n_mel = 128;
                const int64_t  n_ch  = 8;
                add_audio_kv(w, proj, hp, n_mel);
                for (int i = 1; i <= 3; i++) {
                    w.tensor(fmt(TN_CONV2D, i, "weight"), {3, 3, i == 1 ? 1 : n_ch, n_ch});
                    w.tensor(fmt(TN_CONV2D, i, "bias"),   {n_ch});
                }
                w.tensor(fmt(TN_CONV_OUT, "weight"), {(n_mel / 8) * n_ch, hp.n_embd});
                if (proj == PROJECTOR_TYPE_QWEN3A || proj == PROJECTOR_TYPE_FISH_RT_A) {
                    if (proj == PROJECTOR_TYPE_QWEN3A) {
                        w.tensor(fmt(TN_POS_EMBD, "a"), {hp.n_embd, 64});
                    } else {
                        // small window, so that the mask cuts inside a clip; 45 s is encoded in 2 pieces
                        w.kv(KEY_A_ATTN_WINDOW_SIZE, uint32_t(8));
                        tm.stream = true;
                    }
                    add_vit(w, "a", hp.n_layer, hp.n_embd, hp.n_ff, {});
                    w.tensor(fmt(TN_MM_AUDIO_MLP, 1, "weight"), {hp.n_embd, hp.n_proj});
                    w.tensor(fmt(TN_MM_AUDIO_MLP, 1, "bias"),   {hp.n_proj});
                    w.tensor(fmt(TN_MM_AUDIO_MLP, 2, "weight"), {hp.n_proj, hp.n_proj});
                    w.tensor(fmt(TN_MM_AUDIO_MLP, 2, "bias"),   {hp.n_proj});
                } else {
                    // rms norm, swiglu ffn
                    w.kv(KEY_USE_SILU, true);
                    vit_opts o;
                    o.ln_bias  = false;
                    o.k_bias   = false;
                    o.ffn_gate = true;
                    add_vit(w, "a", hp.n_layer, hp.n_embd, hp.n_ff, o);
                    w.norm(fmt(TN_MM_NORM_PRE, "weight"), hp.n_embd);
                    w.tensor(fmt(TN_MM_NORM_PRE, "bias"), {hp.n_embd});
                    w.tensor(fmt(TN_MM_AUDIO_MLP, 1, "weight"), {hp.n_embd, hp.n_proj});
                    w.tensor(fmt(TN_MM_AUDIO_MLP, 1, "bias"),   {hp.n_proj});
                    w.tensor(fmt(TN_MM_AUDIO_MLP, 3, "weight"), {hp.n_proj, hp.n_proj});
                    w.tensor(fmt(TN_MM_AUDIO_MLP, 3, "bias"),   {hp.n_proj});
                }
                tm.audio = true;
            } break;
        case PROJECTOR_TYPE_MIMO_AUDIO:
            {
                // the graph takes a skip connection from layer 2, so 3 layers at least
                const uint32_t n_mel   = 128;
                const uint32_t n_group = 4;
                const int32_t  n_bins  = 32;
                hp.n_layer = 3;
                add_audio_kv(w, proj, hp, n_mel);
                w.kv(KEY_A_RVQ_NUM_QUANTIZERS, uint32_t(2));
                w.kv(KEY_A_RVQ_CODEBOOK_SIZE, std::vector<int32_t>{n_bins, n_bins / 2});
                w.kv(KEY_A_ATTN_WINDOW_SIZE, uint32_t(16));
                w.kv(KEY_A_WA_PATTERN_MODE, std::vector<int32_t>{0, -1, 0});
                w.kv(KEY_A_LOCAL_BLOCK_COUNT, uint32_t(1));
                w.kv(KEY_A_LOCAL_GROUP_SIZE, n_group);
                w.tensor(fmt(TN_CONV1D, 1, "weight"), {3, n_mel, hp.n_embd});
                w.tensor(fmt(TN_CONV1D, 1, "bias"),   {1, hp.n_embd});
                w.tensor(fmt(TN_CONV1D, 2, "weight"), {3, hp.n_embd, hp.n_embd});
                w.tensor(fmt(TN_CONV1D, 2, "bias"),   {1, hp.n_embd});
                add_vit(w, "a", hp.n_layer, hp.n_embd, hp.n_ff, {});
                w.tensor(fmt(TN_A_DOWNSAMPLE_CONV, "weight"), {2, hp.n_embd, hp.n_embd});
                w.norm(fmt(TN_A_DOWNSAMPLE_NORM, "weight"), hp.n_embd);
                w.tensor(fmt(TN_A_DOWNSAMPLE_NORM, "bias"), {hp.n_embd});
                w.tensor(fmt(TN_A_RVQ_CODEBOOK, "weight"), {hp.n_embd, n_bins, 2});
                w.tensor(fmt(TN_MM_A_CODE_EMBD, "weight"), {hp.n_embd, n_bins, 2});
                for (const char * x : {TN_MM_A_LOCAL_ATTN_Q, TN_MM_A_LOCAL_ATTN_K, TN_MM_A_LOCAL_ATTN_V}) {
                    w.tensor(fmt(x, 0, "weight"), {hp.n_embd, hp.n_embd});
                    w.tensor(fmt(x, 0, "bias"),   {hp.n_embd});
                }
                w.tensor(fmt(TN_MM_A_LOCAL_ATTN_OUT,  0, "weight"), {hp.n_embd, hp.n_embd});
                w.tensor(fmt(TN_MM_A_LOCAL_FFN_GATE,  0, "weight"), {hp.n_embd, hp.n_ff});
                w.tensor(fmt(TN_MM_A_LOCAL_FFN_UP,    0, "weight"), {hp.n_embd, hp.n_ff});
                w.tensor(fmt(TN_MM_A_LOCAL_FFN_DOWN,  0, "weight"), {hp.n_ff, hp.n_embd});
                w.norm(fmt(TN_MM_A_LOCAL_LN1, 0, "weight"), hp.n_embd);
                w.norm(fmt(TN_MM_A_LOCAL_LN2, 0, "weight"), hp.n_embd);
                w.norm(fmt(TN_MM_A_LOCAL_NORM, "weight"), hp.n_embd);
                w.tensor(fmt(TN_MM_AUDIO_MLP, 1, "weight"), {n_group * hp.n_embd, hp.n_proj});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 2, "weight"), {hp.n_proj, hp.n_proj});
                tm.audio = true;
                tm.todo  = "Metal and CUDA vs CPU mismatch: the RVQ argmax flips a few codes of the 30 s and 45 s clips (NMSE ~4.5e-3 on Metal, ~1e-3 on CUDA), the 1 s clip matches";
            } break;
        case PROJECTOR_TYPE_LFM2A:
        case PROJECTOR_TYPE_D1OMNI_A:
            {
                const uint32_t n_mel = 128;
                add_audio_kv(w, proj, hp, n_mel);
                g4_add_pre_encode(w, hp, n_mel, 8);
                // the rel-pos input width is fixed to 512 in the graph, conv_dw has 9 taps
                g4_add_conformer(w, hp, 512, 9, true, false);
                const int64_t n_mid = 2 * hp.n_proj;
                w.norm(fmt(TN_MM_AUDIO_MLP, 0, "weight"), hp.n_embd);
                w.tensor(fmt(TN_MM_AUDIO_MLP, 0, "bias"), {hp.n_embd});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 1, "weight"), {hp.n_embd, n_mid});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 1, "bias"),   {n_mid});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 3, "weight"), {n_mid, hp.n_proj});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 3, "bias"),   {hp.n_proj});
                if (proj == PROJECTOR_TYPE_LFM2A) {
                    // the audio code embeddings, only used for n_mmproj_embd and a length check
                    w.tensor(fmt(TN_POS_EMBD, "a"), {hp.n_proj, 4096});
                } else {
                    w.norm(fmt(TN_MM_AUDIO_MLP, 4, "weight"), hp.n_proj);
                    w.tensor(fmt(TN_MM_AUDIO_MLP, 4, "bias"), {hp.n_proj});
                    w.tensor(fmt(TN_MM_AUDIO_MLP, 5, "weight"), {hp.n_proj, n_mid});
                    w.tensor(fmt(TN_MM_AUDIO_MLP, 5, "bias"),   {n_mid});
                    w.tensor(fmt(TN_MM_AUDIO_MLP, 6, "weight"), {n_mid, hp.n_proj});
                    w.tensor(fmt(TN_MM_AUDIO_MLP, 6, "bias"),   {hp.n_proj});
                }
                tm.audio = true;
            } break;
        case PROJECTOR_TYPE_COHERE_ASR_V2:
            {
                const uint32_t n_mel = 128;
                const uint32_t k_dw  = 9;
                const int64_t  n_ctc = 14965;
                hp.n_layer = 9;
                add_audio_kv(w, proj, hp, n_mel);
                w.kv(KEY_AUDIO_SUBSMPL_FACTOR, uint32_t(8));
                w.kv(KEY_A_CONV_KERNEL_SIZE, k_dw);
                w.kv(KEY_A_TOKENIZER, "{}");
                g4_add_mel_frontend(w, n_mel, 512, 400);
                g4_add_pre_encode(w, hp, n_mel, 8);
                vit_opts o;
                o.qkv_bias  = false;
                o.ffn_gate  = true;
                o.ln_bias   = false;
                add_vit(w, "a", hp.n_layer, hp.n_embd, hp.n_ff, o);
                const int64_t d_head = hp.n_embd / hp.n_head;
                for (int il = 0; il < (int) hp.n_layer; il++) {
                    for (const char * tn : {TN_ATTN_Q_NORM, TN_ATTN_K_NORM}) {
                        w.norm(fmt(tn, "a", il, "weight"), d_head);
                    }
                    for (const char * tn : {TN_FFN_NORM, TN_FFN_NORM_1, TN_NORM_CONV}) {
                        w.norm(fmt(tn, "a", il, "weight"), hp.n_embd);
                    }
                    w.tensor(fmt(TN_FFN_UP_1,   "a", il, "weight"), {hp.n_embd, hp.n_ff});
                    w.tensor(fmt(TN_FFN_UP_1,   "a", il, "bias"),   {hp.n_ff});
                    w.tensor(fmt(TN_FFN_GATE_1, "a", il, "weight"), {hp.n_embd, hp.n_ff});
                    w.tensor(fmt(TN_FFN_GATE_1, "a", il, "bias"),   {hp.n_ff});
                    w.tensor(fmt(TN_FFN_DOWN_1, "a", il, "weight"), {hp.n_ff, hp.n_embd});
                    w.tensor(fmt(TN_FFN_DOWN_1, "a", il, "bias"),   {hp.n_embd});
                    w.tensor(fmt(TN_CONV_PW1,   "a", il, "weight"), {hp.n_embd, 2 * hp.n_embd});
                    w.tensor(fmt(TN_CONV_PW1,   "a", il, "bias"),   {2 * hp.n_embd});
                    w.tensor(fmt(TN_CONV_DW,    "a", il, "weight"), {k_dw, hp.n_embd});
                    w.tensor(fmt(TN_CONV_DW,    "a", il, "bias"),   {hp.n_embd});
                    w.norm(fmt(TN_CONV_NORM,    "a", il, "weight"), hp.n_embd);
                    w.tensor(fmt(TN_CONV_NORM,  "a", il, "bias"),   {hp.n_embd});
                    w.tensor(fmt(TN_CONV_PW2,   "a", il, "weight"), {hp.n_embd, hp.n_embd});
                    w.tensor(fmt(TN_CONV_PW2,   "a", il, "bias"),   {hp.n_embd});
                }
                w.tensor(fmt(TN_MM_AUDIO_FC, "weight"), {hp.n_embd, hp.n_proj});
                w.tensor(fmt(TN_CTC_OUT,     "weight"), tm.ctc_weight_shape.empty() ? std::vector<int64_t>{hp.n_embd, n_ctc} : tm.ctc_weight_shape);
                w.tensor(fmt(TN_CTC_OUT,     "bias"),   tm.ctc_bias_shape.empty()   ? std::vector<int64_t>{n_ctc}           : tm.ctc_bias_shape);
                tm.gen = test_cohere_ctc_output;
                tm.enable_word_timestamps = true;
            } break;
        case PROJECTOR_TYPE_PARAKEET:
            {
                const uint32_t n_mel = 128;
                const uint32_t k_dw  = 9;
                add_audio_kv(w, proj, hp, n_mel);
                w.kv(KEY_AUDIO_SUBSMPL_FACTOR, uint32_t(8));
                w.kv(KEY_A_CONV_KERNEL_SIZE, k_dw);
                g4_add_mel_frontend(w, n_mel, 512, 400);
                g4_add_pre_encode(w, hp, n_mel, 8);
                g4_add_conformer(w, hp, hp.n_embd, k_dw, false, true);
                w.norm(fmt(TN_MM_NORM_PRE, "weight"), hp.n_embd);
                w.tensor(fmt(TN_MM_AUDIO_MLP, 1, "weight"), {hp.n_embd, 2 * hp.n_proj});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 2, "weight"), {2 * hp.n_proj, hp.n_proj});
                // loaded but not used by the graph
                for (int i : {0, 1, 3}) {
                    w.tensor(fmt(TN_MVLM_PROJ_MLP, i, "weight"), {hp.n_embd, hp.n_embd});
                }
                tm.audio = true;
            } break;
        case PROJECTOR_TYPE_NEMOTRON_TRANSCRIBE:
            {
                // ASR expert (fused qkv, per-head qk norm, partial rope) + speaker expert + Sortformer head
                const uint32_t n_mel   = 128;
                const uint32_t sub     = 8;
                const int64_t  d_head  = hp.n_embd / hp.n_head;
                const int64_t  n_spk_e = 64;
                const int64_t  d_tf    = 32;
                const int64_t  n_spk   = 4;
                add_audio_kv(w, proj, hp, n_mel);
                w.kv(KEY_AUDIO_SUBSMPL_FACTOR, sub);
                w.kv(KEY_A_ROPE_DIMS, uint32_t(d_head / 2));
                w.kv(KEY_A_SPK_N_BLOCK, uint32_t(1));
                w.kv(KEY_A_SPK_N_HEAD, uint32_t(2));
                g4_add_mel_frontend(w, n_mel, 512, 400);
                w.tensor(fmt(TN_INP_PROJ, "weight"), {sub * n_mel, hp.n_embd});
                w.norm(fmt(TN_LN_PRE, "a", "weight"), hp.n_embd);
                w.tensor(fmt(TN_LN_PRE, "a", "bias"), {hp.n_embd});
                for (int il = 0; il < (int) hp.n_layer; il++) {
                    w.tensor(fmt(TN_ATTN_QKV, "a", il, "weight"), {hp.n_embd, 3 * hp.n_embd});
                    w.tensor(fmt(TN_ATTN_OUTPUT, "a", il, "weight"), {hp.n_embd, hp.n_embd});
                    w.tensor(fmt(TN_ATTN_OUTPUT, "a", il, "bias"), {hp.n_embd});
                    for (const char * tn : {TN_ATTN_Q_NORM, TN_ATTN_K_NORM}) {
                        w.norm(fmt(tn, "a", il, "weight"), d_head);
                        w.tensor(fmt(tn, "a", il, "bias"), {d_head});
                    }
                    for (const char * tn : {TN_LN_1, TN_LN_2}) {
                        w.norm(fmt(tn, "a", il, "weight"), hp.n_embd);
                        w.tensor(fmt(tn, "a", il, "bias"), {hp.n_embd});
                    }
                    w.tensor(fmt(TN_FFN_UP,   "a", il, "weight"), {hp.n_embd, hp.n_ff});
                    w.tensor(fmt(TN_FFN_UP,   "a", il, "bias"),   {hp.n_ff});
                    w.tensor(fmt(TN_FFN_DOWN, "a", il, "weight"), {hp.n_ff, hp.n_embd});
                    w.tensor(fmt(TN_FFN_DOWN, "a", il, "bias"),   {hp.n_embd});
                }
                w.norm(fmt(TN_LN_POST, "a", "weight"), hp.n_embd);
                w.tensor(fmt(TN_LN_POST, "a", "bias"), {hp.n_embd});

                const char * sp = "a.spk";
                w.tensor(fmt(TN_A_SPK_INP_PROJ, "weight"), {sub * n_mel, n_spk_e});
                for (const char * tn : {TN_LN_PRE, TN_LN_POST}) {
                    w.norm(fmt(tn, sp, "weight"), n_spk_e);
                    w.tensor(fmt(tn, sp, "bias"), {n_spk_e});
                }
                for (const char * tn : {TN_LN_1, TN_LN_2}) {
                    w.norm(fmt(tn, sp, 0, "weight"), n_spk_e);
                    w.tensor(fmt(tn, sp, 0, "bias"), {n_spk_e});
                }
                w.tensor(fmt(TN_ATTN_QKV,    sp, 0, "weight"), {n_spk_e, 3 * n_spk_e});
                w.tensor(fmt(TN_ATTN_OUTPUT, sp, 0, "weight"), {n_spk_e, n_spk_e});
                w.tensor(fmt(TN_ATTN_OUTPUT, sp, 0, "bias"),   {n_spk_e});
                w.tensor(fmt(TN_FFN_UP,      sp, 0, "weight"), {n_spk_e, 2 * n_spk_e});
                w.tensor(fmt(TN_FFN_UP,      sp, 0, "bias"),   {2 * n_spk_e});
                w.tensor(fmt(TN_FFN_DOWN,    sp, 0, "weight"), {2 * n_spk_e, n_spk_e});
                w.tensor(fmt(TN_FFN_DOWN,    sp, 0, "bias"),   {n_spk_e});

                w.tensor(fmt(TN_A_SPK_HEAD, "proj", "weight"), {n_spk_e, d_tf});
                w.tensor(fmt(TN_A_SPK_HEAD, "proj", "bias"),   {d_tf});
                // conv1d k=3 p=1 to sub*d_tf channels, then unfolded to sub frames
                w.tensor(fmt(TN_A_SPK_HEAD, "upsample", "weight"), {3, d_tf, sub * d_tf});
                w.tensor(fmt(TN_A_SPK_HEAD, "upsample", "bias"),   {sub * d_tf});
                w.tensor(fmt(TN_A_SPK_HEAD, "fc1", "weight"), {d_tf, d_tf});
                w.tensor(fmt(TN_A_SPK_HEAD, "fc1", "bias"),   {d_tf});
                w.tensor(fmt(TN_A_SPK_HEAD, "fc2", "weight"), {d_tf, n_spk});
                w.tensor(fmt(TN_A_SPK_HEAD, "fc2", "bias"),   {n_spk});
                w.tensor(TN_A_SPK_SIL_EMB, {n_spk_e});
                w.norm(fmt(TN_A_FUSION_NORM, "asr_norm", "weight"), hp.n_embd);
                w.tensor(fmt(TN_A_FUSION_NORM, "asr_norm", "bias"), {hp.n_embd});
                w.norm(fmt(TN_A_FUSION_NORM, "spk_norm", "weight"), n_spk);
                w.tensor(fmt(TN_A_FUSION_NORM, "spk_norm", "bias"), {n_spk});
                w.tensor(TN_A_FUSION_KERNEL, {n_spk, hp.n_embd});
                w.tensor(fmt(TN_MM_AUDIO_FC, "weight"), {hp.n_embd, hp.n_proj});
                w.tensor(fmt(TN_MM_AUDIO_FC, "bias"),   {hp.n_proj});
                tm.audio = true;
            } break;
        case PROJECTOR_TYPE_GRANITE_SPEECH:
            {
                // conformer with block-local Shaw rel-pos attention, CTC branch, windowed QFormer projector
                const uint32_t n_mel     = 160; // 80 mel bins, 2 frames stacked
                const uint32_t ctx_size  = 20;
                const uint32_t max_pos   = 32;
                const uint32_t k_dw      = 5;
                const uint32_t win       = 15;
                const uint32_t n_query   = win / 5;
                const int64_t  d_head    = hp.n_embd / hp.n_head;
                const int64_t  n_vocab   = 32;
                const int64_t  n_enc_out = 2 * hp.n_embd; // output of layer 1, concat with the last layer
                add_audio_kv(w, proj, hp, n_mel);
                w.kv(KEY_A_CHUNK_SIZE, ctx_size);
                w.kv(KEY_A_CONV_KERNEL_SIZE, k_dw);
                w.kv(KEY_A_MAX_POS_EMB, max_pos);
                w.kv(KEY_A_PROJ_WINDOW_SIZE, win);
                w.kv(KEY_A_PROJ_DOWNSAMPLE_RATE, uint32_t(5));
                w.kv(KEY_A_PROJ_HEAD_COUNT, uint32_t(2));
                w.kv(fmt(KEY_FEATURE_LAYERS, "audio"), std::vector<int32_t>{1});
                w.tensor(fmt(TN_INP_PROJ, "weight"), {n_mel, hp.n_embd});
                w.tensor(fmt(TN_INP_PROJ, "bias"),   {hp.n_embd});
                for (int il = 0; il < (int) hp.n_layer; il++) {
                    auto lin = [&](const char * tn, int64_t n_in, int64_t n_out, bool bias) {
                        w.tensor(fmt(tn, "a", il, "weight"), {n_in, n_out});
                        if (bias) {
                            w.tensor(fmt(tn, "a", il, "bias"), {n_out});
                        }
                    };
                    for (const char * tn : {TN_FFN_NORM, TN_LN_1, TN_NORM_CONV, TN_CONV_NORM, TN_FFN_NORM_1, TN_LN_2}) {
                        w.norm(fmt(tn, "a", il, "weight"), hp.n_embd);
                        w.tensor(fmt(tn, "a", il, "bias"), {hp.n_embd});
                    }
                    lin(TN_FFN_UP,      hp.n_embd, hp.n_ff, true);
                    lin(TN_FFN_DOWN,    hp.n_ff, hp.n_embd, true);
                    lin(TN_FFN_UP_1,    hp.n_embd, hp.n_ff, true);
                    lin(TN_FFN_DOWN_1,  hp.n_ff, hp.n_embd, true);
                    lin(TN_ATTN_Q,      hp.n_embd, hp.n_embd, false);
                    lin(TN_ATTN_K,      hp.n_embd, hp.n_embd, false);
                    lin(TN_ATTN_V,      hp.n_embd, hp.n_embd, false);
                    lin(TN_ATTN_OUTPUT, hp.n_embd, hp.n_embd, true);
                    lin(TN_CONV_PW1,    hp.n_embd, 2 * hp.n_embd, true);
                    lin(TN_CONV_PW2,    hp.n_embd, hp.n_embd, true);
                    w.tensor(fmt(TN_CONV_DW, "a", il, "weight"), {k_dw, hp.n_embd});
                    w.tensor(fmt(TN_ATTN_REL_POS_EMB, "a", il), {d_head, 2 * max_pos + 1});
                }
                w.tensor(fmt(TN_CTC_OUT, "weight"),     {hp.n_embd, n_vocab});
                w.tensor(fmt(TN_CTC_OUT, "bias"),       {n_vocab});
                w.tensor(fmt(TN_CTC_OUT_MID, "weight"), {n_vocab, hp.n_embd});
                w.tensor(fmt(TN_CTC_OUT_MID, "bias"),   {hp.n_embd});

                w.tensor(fmt(TN_QF_PROJ_QUERY, "a"), {hp.n_embd, n_query});
                w.norm(fmt(TN_QF_PROJ_NORM, "a", "weight"), hp.n_embd);
                w.tensor(fmt(TN_QF_PROJ_NORM, "a", "bias"), {hp.n_embd});
                w.tensor(fmt(TN_QF_PROJ_LINEAR, "a", "weight"), {hp.n_embd, hp.n_proj});
                w.tensor(fmt(TN_QF_PROJ_LINEAR, "a", "bias"),   {hp.n_proj});
                for (int il = 0; il < 2; il++) {
                    auto lin = [&](const char * tn, int64_t n_in, int64_t n_out) {
                        w.tensor(fmt(tn, "a", il, "weight"), {n_in, n_out});
                        w.tensor(fmt(tn, "a", il, "bias"),   {n_out});
                    };
                    for (const char * tn : {TN_QF_SELF_ATTN_Q, TN_QF_SELF_ATTN_K, TN_QF_SELF_ATTN_V, TN_QF_SELF_ATTN_O, TN_QF_CROSS_ATTN_Q, TN_QF_CROSS_ATTN_O}) {
                        lin(tn, hp.n_embd, hp.n_embd);
                    }
                    lin(TN_QF_CROSS_ATTN_K, n_enc_out, hp.n_embd);
                    lin(TN_QF_CROSS_ATTN_V, n_enc_out, hp.n_embd);
                    lin(TN_QF_FFN_UP,   hp.n_embd, hp.n_ff);
                    lin(TN_QF_FFN_DOWN, hp.n_ff, hp.n_embd);
                    for (const char * tn : {TN_QF_SELF_ATTN_N, TN_QF_CROSS_ATTN_N, TN_QF_FFN_NORM}) {
                        w.norm(fmt(tn, "a", il, "weight"), hp.n_embd);
                        w.tensor(fmt(tn, "a", il, "bias"), {hp.n_embd});
                    }
                }
                tm.audio = true;
            } break;
        case PROJECTOR_TYPE_GEMMA4A:
            {
                // conformer with chunked local attention, causal conv, rms norms everywhere
                const uint32_t n_mel  = 128;
                const int64_t  n_ch   = 8;
                const int64_t  d_head = hp.n_embd / hp.n_head;
                const int64_t  k_dw   = 5;
                add_audio_kv(w, proj, hp, n_mel);
                for (int i = 0; i < 2; i++) {
                    w.tensor(fmt(TN_A_CONV1D, i, "weight"), {3, 3, i == 0 ? 1 : n_ch, n_ch});
                    w.norm(fmt(TN_A_CONV1D_NORM, i, "weight"), n_ch);
                }
                w.tensor(fmt(TN_A_INP_PROJ, "weight"), {n_ch * (n_mel / 4), hp.n_embd});
                for (int il = 0; il < (int) hp.n_layer; il++) {
                    auto lin = [&](const char * tn, int64_t n_in, int64_t n_out) {
                        w.tensor(fmt(tn, "a", il, "weight"), {n_in, n_out});
                    };
                    for (const char * tn : {TN_FFN_NORM, TN_FFN_POST_NORM, TN_A_ATTN_PRE_NORM, TN_ATTN_POST_NORM,
                                            TN_CONV_NORM, TN_NORM_CONV, TN_FFN_NORM_1, TN_A_FFN_POST_NORM_1, TN_LN_2}) {
                        w.norm(fmt(tn, "a", il, "weight"), hp.n_embd);
                    }
                    lin(TN_FFN_UP,      hp.n_embd, hp.n_ff);
                    lin(TN_FFN_DOWN,    hp.n_ff, hp.n_embd);
                    lin(TN_FFN_UP_1,    hp.n_embd, hp.n_ff);
                    lin(TN_FFN_DOWN_1,  hp.n_ff, hp.n_embd);
                    lin(TN_ATTN_Q,      hp.n_embd, hp.n_embd);
                    lin(TN_ATTN_K,      hp.n_embd, hp.n_embd);
                    lin(TN_ATTN_V,      hp.n_embd, hp.n_embd);
                    lin(TN_ATTN_OUTPUT, hp.n_embd, hp.n_embd);
                    lin(TN_A_ATTN_K_REL, hp.n_embd, hp.n_embd);
                    lin(TN_CONV_PW1,    hp.n_embd, 2 * hp.n_embd);
                    lin(TN_CONV_PW2,    hp.n_embd, hp.n_embd);
                    w.norm(fmt(TN_A_PER_DIM_SCALE,   "a", il, "weight"), d_head);
                    w.norm(fmt(TN_A_PER_DIM_K_SCALE, "a", il, "weight"), d_head);
                    w.tensor(fmt(TN_CONV_DW, "a", il, "weight"), {k_dw, hp.n_embd});
                }
                // clippable linear on one weight
                const std::string q0 = fmt(TN_ATTN_Q, "a", 0, "");
                g4_tensor_data(w, q0 + "input_min",  {-4.0f});
                g4_tensor_data(w, q0 + "input_max",  { 4.0f});
                g4_tensor_data(w, q0 + "output_min", {-4.0f});
                g4_tensor_data(w, q0 + "output_max", { 4.0f});
                w.tensor(fmt(TN_A_OUT_PROJ, "weight"), {hp.n_embd, hp.n_embd});
                w.tensor(fmt(TN_A_OUT_PROJ, "bias"),   {hp.n_embd});
                w.norm(fmt(TN_A_MM_SOFT_EMB_N, "weight"), hp.n_embd);
                w.tensor(fmt(TN_A_MM_INP_PROJ, "weight"), {hp.n_embd, hp.n_proj});
                tm.audio  = true;
                tm.stream = true;
            } break;
        case PROJECTOR_TYPE_GEMMA4UA:
            {
                // encoder-free: rms norm + projection of raw 640-sample frames
                hp.n_layer = 0;
                add_audio_kv(w, proj, hp, 640);
                w.tensor(fmt(TN_A_MM_INP_PROJ, "weight"), {640, hp.n_proj});
                tm.audio = true;
            } break;
        case PROJECTOR_TYPE_LFM3A:
            {
                // causal conv downsampler, then a short-conv layer and a sliding-window attention layer
                const uint32_t n_mel  = 128;
                const int64_t  n_ch   = 8;
                const int64_t  d_head = hp.n_embd / hp.n_head;
                add_audio_kv(w, proj, hp, n_mel);
                w.kv(KEY_A_ATTN_WINDOW_SIZE, uint32_t(16));
                g4_add_pre_encode(w, hp, n_mel, n_ch);
                for (int il = 0; il < (int) hp.n_layer; il++) {
                    auto lin = [&](const char * tn, int64_t n_in, int64_t n_out) {
                        w.tensor(fmt(tn, "a", il, "weight"), {n_in, n_out});
                    };
                    w.norm(fmt(TN_LN_1, "a", il, "weight"), hp.n_embd);
                    w.norm(fmt(TN_LN_2, "a", il, "weight"), hp.n_embd);
                    if (il == 0) {
                        lin(TN_CONV_PW1, hp.n_embd, 3 * hp.n_embd);
                        lin(TN_CONV_PW2, hp.n_embd, hp.n_embd);
                        w.tensor(fmt(TN_CONV_DW, "a", il, "weight"), {3, hp.n_embd});
                    } else {
                        for (const char * tn : {TN_ATTN_Q, TN_ATTN_K, TN_ATTN_V, TN_ATTN_OUTPUT}) {
                            lin(tn, hp.n_embd, hp.n_embd);
                        }
                        w.norm(fmt(TN_ATTN_Q_NORM, "a", il, "weight"), d_head);
                        w.norm(fmt(TN_ATTN_K_NORM, "a", il, "weight"), d_head);
                    }
                    lin(TN_FFN_GATE, hp.n_embd, hp.n_ff);
                    lin(TN_FFN_UP,   hp.n_embd, hp.n_ff);
                    lin(TN_FFN_DOWN, hp.n_ff, hp.n_embd);
                }
                w.norm(fmt(TN_LN_POST, "a", "weight"), hp.n_embd);
                const int64_t n_mid = 2 * hp.n_proj;
                w.norm(fmt(TN_MM_AUDIO_MLP, 0, "weight"), hp.n_embd);
                w.tensor(fmt(TN_MM_AUDIO_MLP, 0, "bias"), {hp.n_embd});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 1, "weight"), {hp.n_embd, n_mid});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 1, "bias"),   {n_mid});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 3, "weight"), {n_mid, hp.n_proj});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 3, "bias"),   {hp.n_proj});
                tm.audio  = true;
                tm.stream = true;
            } break;
        case PROJECTOR_TYPE_VOXTRAL_RT:
            {
                // causal whisper-like encoder with a sliding-window kv ring, only usable as a stream
                const uint32_t n_mel   = 128;
                const uint32_t n_stack = 4;
                add_audio_kv(w, proj, hp, n_mel);
                w.kv(KEY_A_PROJ_STACK_FACTOR, n_stack);
                w.kv(KEY_A_ATTN_WINDOW_SIZE, uint32_t(32));
                w.tensor(fmt(TN_CONV1D, 1, "weight"), {3, n_mel, hp.n_embd});
                w.tensor(fmt(TN_CONV1D, 1, "bias"),   {1, hp.n_embd});
                w.tensor(fmt(TN_CONV1D, 2, "weight"), {3, hp.n_embd, hp.n_embd});
                w.tensor(fmt(TN_CONV1D, 2, "bias"),   {1, hp.n_embd});
                vit_opts o;
                o.ln_bias  = false;
                o.k_bias   = false;
                o.ffn_gate = true;
                o.ffn_bias = false;
                add_vit(w, "a", hp.n_layer, hp.n_embd, hp.n_ff, o);
                for (int il = 0; il < (int) hp.n_layer; il++) {
                    w.tensor(fmt(TN_FFN_DOWN, "a", il, "bias"), {hp.n_embd});
                }
                w.tensor(fmt(TN_MM_AUDIO_MLP, 1, "weight"), {n_stack * hp.n_embd, hp.n_proj});
                w.tensor(fmt(TN_MM_AUDIO_MLP, 2, "weight"), {hp.n_proj, hp.n_proj});
                tm.stream = true;
            } break;
        case PROJECTOR_TYPE_VIBEVOICE_ASR:
            {
                // two causal ConvNeXt pyramids over the raw waveform (acoustic, semantic), 3200 samples per token
                const int32_t              k_conv  = 7;
                const std::vector<int32_t> patches = {4, 8, 10, 10};
                const std::vector<int32_t> depths  = {1, 0, 0, 1};
                const std::vector<int64_t> n_ch    = {16, 16, 32, 32};
                const int64_t              n_lat[] = {16, 24};
                hp.n_layer = 2;
                add_audio_kv(w, proj, hp, 1);
                w.kv(KEY_A_CONV_KERNEL_SIZE, uint32_t(k_conv));
                w.kv(KEY_A_PATCH_SIZES, patches);
                w.kv(KEY_A_DEPTHS, depths);
                for (int e = 0; e < 2; e++) {
                    int bid = 0;
                    for (size_t i = 0; i < patches.size(); i++) {
                        const int64_t k    = i == 0 ? k_conv : 2 * patches[i];
                        const int64_t n_in = i == 0 ? 1 : n_ch[i - 1];
                        w.tensor(fmt(TN_A_CNX_CONV, e, (int) i, "weight"), {k, n_in, n_ch[i]});
                        w.tensor(fmt(TN_A_CNX_CONV, e, (int) i, "bias"),   {n_ch[i]});
                        for (int d = 0; d < depths[i]; d++, bid++) {
                            const int64_t c = n_ch[i];
                            w.norm(fmt(TN_A_CNX_NORM, e, bid, "weight"), c);
                            w.tensor(fmt(TN_A_CNX_DW, e, bid, "weight"), {k_conv, c});
                            w.tensor(fmt(TN_A_CNX_DW, e, bid, "bias"),   {c});
                            w.tensor(fmt(TN_A_CNX_LS1, e, bid, "weight"), {c});
                            w.norm(fmt(TN_A_CNX_FFN_NORM, e, bid, "weight"), c);
                            w.tensor(fmt(TN_A_CNX_FFN_UP, e, bid, "weight"), {c, 4 * c});
                            w.tensor(fmt(TN_A_CNX_FFN_UP, e, bid, "bias"),   {4 * c});
                            w.tensor(fmt(TN_A_CNX_FFN_DOWN, e, bid, "weight"), {4 * c, c});
                            w.tensor(fmt(TN_A_CNX_FFN_DOWN, e, bid, "bias"),   {c});
                            w.tensor(fmt(TN_A_CNX_LS2, e, bid, "weight"), {c});
                        }
                    }
                    w.tensor(fmt(TN_A_CNX_CONV, e, (int) patches.size(), "weight"), {k_conv, n_ch.back(), n_lat[e]});
                    w.tensor(fmt(TN_A_CNX_CONV, e, (int) patches.size(), "bias"),   {n_lat[e]});
                    // acoustic connector: mlp 0 -> norm -> mlp 1, semantic connector: mlp 2 -> norm -> mlp 3
                    w.tensor(fmt(TN_MM_AUDIO_MLP, 2 * e, "weight"), {n_lat[e], hp.n_proj});
                    w.tensor(fmt(TN_MM_AUDIO_MLP, 2 * e, "bias"),   {hp.n_proj});
                    w.norm(fmt(TN_MM_AUDIO_MLP_NORM, 2 * e, "weight"), hp.n_proj);
                    w.tensor(fmt(TN_MM_AUDIO_MLP, 2 * e + 1, "weight"), {hp.n_proj, hp.n_proj});
                    w.tensor(fmt(TN_MM_AUDIO_MLP, 2 * e + 1, "bias"),   {hp.n_proj});
                }
                tm.audio  = true;
                tm.stream = true;
                // the first stage has one row per 4 samples, Vulkan rms_norm dispatches one workgroup per row (max 65535 on some GPUs)
                tm.audio_seconds = {1.0f, 10.0f};
            } break;
        case PROJECTOR_TYPE_MUSE_SPARK_AUDIO:
            {
                // conv pyramid over the raw waveform, each stage folds `patch` samples into the channels
                const std::vector<int32_t> patches = {8, 20, 20};
                const std::vector<int32_t> hidden  = {16, 32, 64};
                const std::vector<int32_t> depths  = {1, 0, 1};
                const uint32_t             k_conv  = 5;
                hp.n_layer = 2;
                add_audio_kv(w, proj, hp, 1);
                w.kv(KEY_A_CONV_KERNEL_SIZE, k_conv);
                w.kv(KEY_A_HIDDEN_SIZES, hidden);
                w.kv(KEY_A_PATCH_SIZES, patches);
                w.kv(KEY_A_DEPTHS, depths);
                int bid = 0;
                for (size_t i = 0; i < patches.size(); i++) {
                    const int64_t n_in = (i == 0 ? 1 : hidden[i - 1]) * (int64_t) patches[i];
                    const int64_t c    = hidden[i];
                    w.tensor(fmt(TN_A_PATCH, (int) i, "weight"), {n_in, c});
                    w.tensor(fmt(TN_A_PATCH, (int) i, "bias"),   {c});
                    w.norm(fmt(TN_A_PATCH_NORM, (int) i, "weight"), c);
                    for (int d = 0; d < depths[i]; d++, bid++) {
                        w.tensor(fmt(TN_CONV1D, bid, "weight"), {k_conv, 1, c});
                        w.tensor(fmt(TN_CONV1D, bid, "bias"),   {c});
                        w.norm(fmt(TN_A_CONV1D_NORM, bid, "weight"), c);
                        w.tensor(fmt(TN_FFN_UP,   "a", bid, "weight"), {c, 4 * c});
                        w.tensor(fmt(TN_FFN_UP,   "a", bid, "bias"),   {4 * c});
                        w.tensor(fmt(TN_FFN_DOWN, "a", bid, "weight"), {4 * c, c});
                        w.tensor(fmt(TN_FFN_DOWN, "a", bid, "bias"),   {c});
                    }
                }
                w.norm(fmt(TN_LN_PRE, "a", "weight"), hidden.back());
                w.tensor(fmt(TN_MM_AUDIO_FC, "weight"), {hidden.back(), hp.n_proj});
                w.tensor(fmt(TN_MM_AUDIO_FC, "bias"),   {hp.n_proj});
                w.norm(fmt(TN_LN_POST, "a", "weight"), hp.n_proj);
                tm.audio = true;
            } break;
        case PROJECTOR_TYPE_MOSHI:
            {
                // streaming mimi encoder (seanet ratios 4,5,6,8 then 2x downsample), split RVQ, backbone code embeddings
                const int     ratios[] = {4, 5, 6, 8};
                const int64_t n_bins   = 32;
                const int64_t d_cb     = 16;
                const int64_t n_q      = 4;
                int64_t       n_ch     = 4;
                add_audio_kv(w, proj, hp, 1);
                w.tensor(fmt(TN_A_SEANET_CONV_IN, "weight"), {7, 1, n_ch});
                w.tensor(fmt(TN_A_SEANET_CONV_IN, "bias"),   {n_ch});
                for (int i = 0; i < 4; i++) {
                    w.tensor(fmt(TN_A_SEANET_RES_CONV1,  i, "weight"), {3, n_ch, n_ch / 2});
                    w.tensor(fmt(TN_A_SEANET_RES_CONV1,  i, "bias"),   {n_ch / 2});
                    w.tensor(fmt(TN_A_SEANET_RES_CONV2,  i, "weight"), {1, n_ch / 2, n_ch});
                    w.tensor(fmt(TN_A_SEANET_RES_CONV2,  i, "bias"),   {n_ch});
                    w.tensor(fmt(TN_A_SEANET_SCALE_CONV, i, "weight"), {2 * ratios[i], n_ch, 2 * n_ch});
                    w.tensor(fmt(TN_A_SEANET_SCALE_CONV, i, "bias"),   {2 * n_ch});
                    n_ch *= 2;
                }
                w.tensor(fmt(TN_A_SEANET_CONV_OUT, "weight"), {3, n_ch, hp.n_embd});
                w.tensor(fmt(TN_A_SEANET_CONV_OUT, "bias"),   {hp.n_embd});
                for (int il = 0; il < (int) hp.n_layer; il++) {
                    for (const char * tn : {TN_ATTN_Q, TN_ATTN_K, TN_ATTN_V, TN_ATTN_OUTPUT}) {
                        w.tensor(fmt(tn, "a", il, "weight"), {hp.n_embd, hp.n_embd});
                    }
                    for (const char * tn : {TN_LN_1, TN_LN_2}) {
                        w.norm(fmt(tn, "a", il, "weight"), hp.n_embd);
                        w.tensor(fmt(tn, "a", il, "bias"), {hp.n_embd});
                    }
                    w.tensor(fmt(TN_LS_1, "a", il, "weight"), {hp.n_embd});
                    w.tensor(fmt(TN_LS_2, "a", il, "weight"), {hp.n_embd});
                    w.tensor(fmt(TN_FFN_UP,   "a", il, "weight"), {hp.n_embd, hp.n_ff});
                    w.tensor(fmt(TN_FFN_DOWN, "a", il, "weight"), {hp.n_ff, hp.n_embd});
                }
                w.tensor(fmt(TN_A_DOWNSAMPLE_CONV, "weight"), {4, hp.n_embd, hp.n_embd});
                w.tensor(fmt(TN_A_CODEC_VQ_FIRST_IN, "weight"), {hp.n_embd, d_cb});
                w.tensor(fmt(TN_A_CODEC_VQ_FIRST_CB, "weight"), {d_cb, n_bins});
                w.tensor(fmt(TN_A_CODEC_VQ_REST_IN,  "weight"), {hp.n_embd, d_cb});
                w.tensor(fmt(TN_A_CODEC_VQ_REST_CB,  "weight"), {d_cb, n_bins, n_q - 1});
                // one extra row per table for the initial code
                w.tensor(fmt(TN_MM_A_CODE_EMBD, "weight"), {hp.n_proj, n_bins + 1, n_q});
                tm.stream = true;
            } break;
        default:
            return false;
    }
    return true;
}

//
// group g5: audio generation / TTS, part 1
//

// ECAPA-TDNN speaker encoder, mixed = true when it is the audio part of a gen mmproj
static void g5_add_qwen3tts_spkenc(mmproj_writer & w, const enc_hparams & hp, bool mixed) {
    const uint32_t n_mel  = 128;
    const int64_t  C      = hp.n_embd;
    const int64_t  Cs     = C / 8; // res2net scale 8
    const int64_t  n_se   = 32;
    const int64_t  n_attn = 32;
    enc_hparams ha = hp;
    ha.n_layer = 3; // 3 SE-Res2Net blocks
    add_audio_kv(w, PROJECTOR_TYPE_QWEN3TTS_SPKENC, ha, n_mel, mixed);
    w.tensor(fmt(TN_CONV1D, 0, "weight"), {5, n_mel, C});
    w.tensor(fmt(TN_CONV1D, 0, "bias"),   {C});
    for (int bid = 1; bid <= 3; bid++) {
        w.tensor(fmt(TN_CONV_PW1, "a", bid, "weight"), {1, C, C});
        w.tensor(fmt(TN_CONV_PW1, "a", bid, "bias"),   {C});
        w.tensor(fmt(TN_CONV_PW2, "a", bid, "weight"), {1, C, C});
        w.tensor(fmt(TN_CONV_PW2, "a", bid, "bias"),   {C});
        w.tensor(fmt(TN_A_SE_CONV1, bid, "weight"), {1, C, n_se});
        w.tensor(fmt(TN_A_SE_CONV1, bid, "bias"),   {n_se});
        w.tensor(fmt(TN_A_SE_CONV2, bid, "weight"), {1, n_se, C});
        w.tensor(fmt(TN_A_SE_CONV2, bid, "bias"),   {C});
        for (int xid = 0; xid < 7; xid++) {
            w.tensor(fmt(TN_A_CONV_RES2, bid, xid, "weight"), {3, Cs, Cs});
            w.tensor(fmt(TN_A_CONV_RES2, bid, xid, "bias"),   {Cs});
        }
    }
    w.tensor(fmt(TN_CONV_OUT, "weight"), {1, 3 * C, 3 * C});
    w.tensor(fmt(TN_CONV_OUT, "bias"),   {3 * C});
    w.tensor(fmt(TN_A_ASP_TDNN, "weight"), {1, 9 * C, n_attn});
    w.tensor(fmt(TN_A_ASP_TDNN, "bias"),   {n_attn});
    w.tensor(fmt(TN_A_ASP_ATTN, "weight"), {1, n_attn, 3 * C});
    w.tensor(fmt(TN_A_ASP_ATTN, "bias"),   {3 * C});
    w.tensor(fmt(TN_MM_AUDIO_FC, "weight"), {1, 6 * C, hp.n_proj});
    w.tensor(fmt(TN_MM_AUDIO_FC, "bias"),   {hp.n_proj});
}

// SEANet stack of mimi, channels C0 -> C0 << n_stage -> dim (encoder), mirrored for the decoder
// ratios only set the kernel sizes of the resampling convs (2 * stride)
static void g5_add_seanet(mmproj_writer & w, bool decoder, const std::vector<int> & ratios, int64_t C0, int64_t dim) {
    const int n_stage = (int) ratios.size();
    const int64_t C_top = C0 << n_stage;
    if (!decoder) {
        w.tensor(fmt(TN_A_SEANET_CONV_IN, "weight"), {7, 1, C0});
        w.tensor(fmt(TN_A_SEANET_CONV_IN, "bias"),   {C0});
        for (int i = 0; i < n_stage; i++) {
            const int64_t C = C0 << i;
            w.tensor(fmt(TN_A_SEANET_RES_CONV1,  i, "weight"), {3, C, C / 2});
            w.tensor(fmt(TN_A_SEANET_RES_CONV1,  i, "bias"),   {C / 2});
            w.tensor(fmt(TN_A_SEANET_RES_CONV2,  i, "weight"), {1, C / 2, C});
            w.tensor(fmt(TN_A_SEANET_RES_CONV2,  i, "bias"),   {C});
            w.tensor(fmt(TN_A_SEANET_SCALE_CONV, i, "weight"), {2 * ratios[i], C, 2 * C});
            w.tensor(fmt(TN_A_SEANET_SCALE_CONV, i, "bias"),   {2 * C});
        }
        w.tensor(fmt(TN_A_SEANET_CONV_OUT, "weight"), {3, C_top, dim});
        w.tensor(fmt(TN_A_SEANET_CONV_OUT, "bias"),   {dim});
    } else {
        w.tensor(fmt(TN_A_GEN_WAV_SEANET_CONV_IN, "weight"), {7, dim, C_top});
        w.tensor(fmt(TN_A_GEN_WAV_SEANET_CONV_IN, "bias"),   {C_top});
        for (int i = 0; i < n_stage; i++) {
            const int64_t C = C_top >> (i + 1); // output channels of the stage
            const int     r = ratios[n_stage - 1 - i];
            // transposed conv kernel: [K, OC, IC]
            w.tensor(fmt(TN_A_GEN_WAV_SEANET_SCALE_CONV, i, "weight"), {2 * r, C, 2 * C});
            w.tensor(fmt(TN_A_GEN_WAV_SEANET_SCALE_CONV, i, "bias"),   {C});
            w.tensor(fmt(TN_A_GEN_WAV_SEANET_RES_CONV1,  i, "weight"), {3, C, C / 2});
            w.tensor(fmt(TN_A_GEN_WAV_SEANET_RES_CONV1,  i, "bias"),   {C / 2});
            w.tensor(fmt(TN_A_GEN_WAV_SEANET_RES_CONV2,  i, "weight"), {1, C / 2, C});
            w.tensor(fmt(TN_A_GEN_WAV_SEANET_RES_CONV2,  i, "bias"),   {C});
        }
        w.tensor(fmt(TN_A_GEN_WAV_SEANET_CONV_OUT, "weight"), {3, C0, 1});
        w.tensor(fmt(TN_A_GEN_WAV_SEANET_CONV_OUT, "bias"),   {1});
    }
}

// mimi transformer block: pre-norm with bias, no attn/ffn bias, layer scale on both paths
static void g5_add_mimi_tfm(mmproj_writer & w, const char * prefix, int n_layer, int64_t dim, int64_t n_ff) {
    vit_opts o;
    o.qkv_bias = false;
    o.o_bias   = false;
    o.ffn_bias = false;
    o.post_ln  = false;
    add_vit(w, prefix, n_layer, dim, n_ff, o);
    for (int il = 0; il < n_layer; il++) {
        w.tensor(fmt(TN_LS_1, prefix, il, "weight"), {dim});
        w.tensor(fmt(TN_LS_2, prefix, il, "weight"), {dim});
    }
}

static void g5_add_pockettts_spkenc(mmproj_writer & w, const enc_hparams & hp, bool mixed) {
    add_audio_kv(w, PROJECTOR_TYPE_POCKETTTS_SPKENC, hp, 1, mixed); // raw waveform, one "mel" row
    g5_add_seanet(w, false, {4, 5, 6}, 8, hp.n_embd);
    g5_add_mimi_tfm(w, "a", hp.n_layer, hp.n_embd, hp.n_ff);
    w.tensor(fmt(TN_A_DOWNSAMPLE_CONV, "weight"), {32, hp.n_embd, hp.n_embd}); // stride 16
    w.tensor(fmt(TN_A_SPEAKER_PROJ, "weight"), {hp.n_embd, hp.n_proj});
}

// one gen state with a fixed seed, as the helper does per generation
static mtmd::gen_state_ptr g5_gen_state(mtmd_context * ctx) {
    mtmd_gen_state_params sp = mtmd_gen_state_params_default();
    sp.seed = 42;
    return mtmd::gen_state_ptr(mtmd_gen_state_init(ctx, sp));
}

static bool g5_gen_wav_feats(mtmd_context * ctx, mtmd_gen_state * st, const std::vector<float> & feats, std::vector<float> & out) {
    mtmd_gen_inp inp = mtmd_gen_inp_default(ctx);
    inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
    inp.feats   = feats.data();
    inp.n_feats = feats.size();
    mtmd_gen_out res{};
    if (mtmd_gen_audio_process(ctx, st, &inp, &res) != 0 || res.n_samples == 0) {
        return false;
    }
    out.insert(out.end(), res.audio, res.audio + res.n_samples);
    return true;
}

// GEN_CODE with a fixed hidden state per step, appends the float outputs (feats, embd)
static bool g5_gen_code(mtmd_context * ctx, mtmd_gen_state * st, mtmd_gen_inp inp, int step, size_t n_embd,
        std::vector<float> & out, mtmd_gen_out & res) {
    std::vector<float> h(n_embd);
    fill_normal(h.data(), h.size(), "g5.h_state." + std::to_string(step), 0.0f, 1.0f);
    inp.type = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
    inp.embd = h.data();
    res = {};
    if (mtmd_gen_audio_process(ctx, st, &inp, &res) != 0) {
        return false;
    }
    if (res.feats) {
        out.insert(out.end(), res.feats, res.feats + res.n_feats);
    }
    if (res.embd) {
        out.insert(out.end(), res.embd, res.embd + n_embd);
    }
    return true;
}

static bool g5_gen_wav_codes(mtmd_context * ctx, mtmd_gen_state * st, std::vector<int32_t> & codes, std::vector<float> & out) {
    mtmd_gen_inp inp = mtmd_gen_inp_default(ctx);
    inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
    inp.codes   = codes.data();
    inp.n_codes = codes.size();
    mtmd_gen_out res{};
    if (mtmd_gen_audio_process(ctx, st, &inp, &res) != 0 || res.n_samples == 0) {
        return false;
    }
    out.insert(out.end(), res.audio, res.audio + res.n_samples);
    return true;
}

// code2wav of Qwen3-TTS / Fish DAC: RVQ decode, pre conv (qwen3tts only), transformer, ConvNeXt upsample, DAC decoder
// n_tfm_layer, n_up and the DAC block count are fixed by the loader
static void g5_add_code2wav(mmproj_writer & w, bool with_proj, int n_cb, int64_t vocab, int n_tfm_layer, int64_t tfm_dim, int64_t n_ff, int n_up, int64_t C) {
    // without projections, the codebook entries are already transformer rows (drama3: out_proj folded at conversion)
    const int64_t cb_dim = with_proj ? 16 : tfm_dim;
    const int64_t n_rest = n_cb - 1;
    w.tensor(fmt(TN_A_GEN_WAV_QUANT_FIRST_CB, "weight"), {cb_dim, vocab});
    w.tensor(fmt(TN_A_GEN_WAV_QUANT_REST_CB,  "weight"), {cb_dim, vocab, n_rest});
    if (with_proj) {
        const int64_t q_dim = 64;
        w.tensor(fmt(TN_A_GEN_WAV_QUANT_FIRST_IN,  "weight"), {q_dim, cb_dim});
        w.tensor(fmt(TN_A_GEN_WAV_QUANT_FIRST_OUT, "weight"), {cb_dim, q_dim});
        w.tensor(fmt(TN_A_GEN_WAV_QUANT_REST_IN,   "weight"), {q_dim, cb_dim});
        w.tensor(fmt(TN_A_GEN_WAV_QUANT_REST_OUT,  "weight"), {cb_dim, q_dim});
        w.tensor(fmt(TN_A_GEN_WAV_PRE_CONV, "weight"), {3, q_dim, C});
        w.tensor(fmt(TN_A_GEN_WAV_PRE_CONV, "bias"),   {C});
        w.tensor(fmt(TN_A_GEN_WAV_TFM_IN_PROJ,  "weight"), {C, tfm_dim});
        w.tensor(fmt(TN_A_GEN_WAV_TFM_IN_PROJ,  "bias"),   {tfm_dim});
        w.tensor(fmt(TN_A_GEN_WAV_TFM_OUT_PROJ, "weight"), {tfm_dim, C});
        w.tensor(fmt(TN_A_GEN_WAV_TFM_OUT_PROJ, "bias"),   {C});
    }
    w.norm(fmt(TN_A_GEN_WAV_TFM_OUT_NORM, "weight"), tfm_dim);
    for (int il = 0; il < n_tfm_layer; il++) {
        const char * p = "a.gen.wav.tfm";
        for (const char * x : {TN_ATTN_Q, TN_ATTN_K, TN_ATTN_V, TN_ATTN_OUTPUT}) {
            w.tensor(fmt(x, p, il, "weight"), {tfm_dim, tfm_dim});
        }
        w.norm  (fmt(TN_LN_1, p, il, "weight"), tfm_dim);
        w.norm  (fmt(TN_LN_2, p, il, "weight"), tfm_dim);
        w.tensor(fmt(TN_LS_1, p, il, "weight"), {tfm_dim});
        w.tensor(fmt(TN_LS_2, p, il, "weight"), {tfm_dim});
        w.tensor(fmt(TN_FFN_GATE, p, il, "weight"), {tfm_dim, n_ff});
        w.tensor(fmt(TN_FFN_UP,   p, il, "weight"), {tfm_dim, n_ff});
        w.tensor(fmt(TN_FFN_DOWN, p, il, "weight"), {n_ff, tfm_dim});
    }
    for (int il = 0; il < n_up; il++) {
        // stride-2 transposed conv, kernel 2: [K, OC, IC]
        w.tensor(fmt(TN_A_GEN_WAV_UP_CONV,   il, "weight"), {2, C, C});
        w.tensor(fmt(TN_A_GEN_WAV_UP_CONV,   il, "bias"),   {C});
        w.tensor(fmt(TN_A_GEN_WAV_UP_DWCONV, il, "weight"), {7, 1, C});
        w.tensor(fmt(TN_A_GEN_WAV_UP_DWCONV, il, "bias"),   {C});
        w.norm  (fmt(TN_A_GEN_WAV_UP_NORM,   il, "weight"), C);
        w.tensor(fmt(TN_A_GEN_WAV_UP_NORM,   il, "bias"),   {C});
        w.tensor(fmt(TN_A_GEN_WAV_UP_PW1,    il, "weight"), {C, 2 * C});
        w.tensor(fmt(TN_A_GEN_WAV_UP_PW1,    il, "bias"),   {2 * C});
        w.tensor(fmt(TN_A_GEN_WAV_UP_PW2,    il, "weight"), {2 * C, C});
        w.tensor(fmt(TN_A_GEN_WAV_UP_PW2,    il, "bias"),   {C});
        w.tensor(fmt(TN_A_GEN_WAV_UP_GAMMA,  il), {C});
    }
    // DAC: strides 8, 5, 4, 3 (kernel = 2 * stride), channels halve per block
    const int     strides[4] = {8, 5, 4, 3};
    const int64_t C_dac      = 64;
    w.tensor(fmt(TN_A_GEN_WAV_DAC_ENTRY, "weight"), {7, C, C_dac});
    w.tensor(fmt(TN_A_GEN_WAV_DAC_ENTRY, "bias"),   {C_dac});
    for (int il = 0; il < 4; il++) {
        const int64_t ic = C_dac >> il;
        const int64_t oc = ic / 2;
        w.norm  (fmt(TN_A_GEN_WAV_DAC_SNAKE, il, "alpha"), ic);
        w.norm  (fmt(TN_A_GEN_WAV_DAC_SNAKE, il, "beta"),  ic);
        w.tensor(fmt(TN_A_GEN_WAV_DAC_CONV,  il, "weight"), {2 * strides[il], oc, ic});
        w.tensor(fmt(TN_A_GEN_WAV_DAC_CONV,  il, "bias"),   {oc});
        for (int ir = 0; ir < 3; ir++) {
            w.norm  (fmt(TN_A_GEN_WAV_DAC_RES_ACT1,  il, ir, "alpha"), oc);
            w.norm  (fmt(TN_A_GEN_WAV_DAC_RES_ACT1,  il, ir, "beta"),  oc);
            w.tensor(fmt(TN_A_GEN_WAV_DAC_RES_CONV1, il, ir, "weight"), {7, oc, oc});
            w.tensor(fmt(TN_A_GEN_WAV_DAC_RES_CONV1, il, ir, "bias"),   {oc});
            w.norm  (fmt(TN_A_GEN_WAV_DAC_RES_ACT2,  il, ir, "alpha"), oc);
            w.norm  (fmt(TN_A_GEN_WAV_DAC_RES_ACT2,  il, ir, "beta"),  oc);
            w.tensor(fmt(TN_A_GEN_WAV_DAC_RES_CONV2, il, ir, "weight"), {1, oc, oc});
            w.tensor(fmt(TN_A_GEN_WAV_DAC_RES_CONV2, il, ir, "bias"),   {oc});
        }
    }
    const int64_t C_out = C_dac >> 4;
    w.norm  (fmt(TN_A_GEN_WAV_DAC_POST_SNAKE, "alpha"), C_out);
    w.norm  (fmt(TN_A_GEN_WAV_DAC_POST_SNAKE, "beta"),  C_out);
    w.tensor(fmt(TN_A_GEN_WAV_DAC_POST_CONV,  "weight"), {7, C_out, 1});
    w.tensor(fmt(TN_A_GEN_WAV_DAC_POST_CONV,  "bias"),   {1});
}

// kokoro: AdainResBlk1d (upsample: depthwise transposed conv "pool", weight as [C, 3])
static void g5_kokoro_resblk(mmproj_writer & w, const std::string & p, int64_t c_in, int64_t c_out, bool upsample) {
    const int64_t n_style = 128;
    w.tensor(p + ".norm1.fc.weight", {n_style, 2 * c_in});
    w.tensor(p + ".norm1.fc.bias",   {2 * c_in});
    w.tensor(p + ".conv1.weight", {3, c_in, c_out});
    w.tensor(p + ".conv1.bias",   {c_out});
    w.tensor(p + ".norm2.fc.weight", {n_style, 2 * c_out});
    w.tensor(p + ".norm2.fc.bias",   {2 * c_out});
    w.tensor(p + ".conv2.weight", {3, c_out, c_out});
    w.tensor(p + ".conv2.bias",   {c_out});
    if (c_in != c_out) {
        w.tensor(p + ".conv1x1.weight", {1, c_in, c_out});
    }
    if (upsample) {
        w.tensor(p + ".pool.weight", {c_in, 3});
        w.tensor(p + ".pool.bias",   {c_in});
    }
}

// kokoro: AdaINResBlock1 of the generator, snake alphas must not be 0
static void g5_kokoro_gen_resblk(mmproj_writer & w, const std::string & p, int64_t C, int64_t k) {
    const int64_t n_style = 128;
    for (int j = 0; j < 3; j++) {
        const std::string js = std::to_string(j);
        for (const char * a : {".adain1.", ".adain2."}) {
            w.tensor(p + a + js + ".fc.weight", {n_style, 2 * C});
            w.tensor(p + a + js + ".fc.bias",   {2 * C});
        }
        w.norm  (p + ".alpha1." + js, C);
        w.norm  (p + ".alpha2." + js, C);
        w.tensor(p + ".convs1." + js + ".weight", {k, C, C});
        w.tensor(p + ".convs1." + js + ".bias",   {C});
        w.tensor(p + ".convs2." + js + ".weight", {k, C, C});
        w.tensor(p + ".convs2." + js + ".bias",   {C});
    }
}

// kokoro: bidirectional LSTM in torch layout, read on the host
static void g5_kokoro_lstm(mmproj_writer & w, const std::string & p, int64_t n_in) {
    const int64_t n_h = 256;
    for (const char * sfx : {"", "_reverse"}) {
        w.tensor(p + ".weight_ih_l0" + sfx, {n_in, 4 * n_h});
        w.tensor(p + ".weight_hh_l0" + sfx, {n_h, 4 * n_h});
        w.tensor(p + ".bias_l0"      + sfx, {4 * n_h});
    }
}

// tiny-voca: one bidirectional stack, run by libllama (arch tiny-voca), so the tensors keep the libllama names
static void g5_tiny_voca_stack(mmproj_writer & w, const std::string & p, int n_layer, int64_t n_embd, int64_t n_ff) {
    for (int il = 0; il < n_layer; il++) {
        const std::string b = p + "blk." + std::to_string(il) + ".";
        for (const char * n : {"attn_norm", "ffn_norm"}) {
            w.norm  (b + n + ".weight", n_embd);
            w.tensor(b + n + ".bias",   {n_embd});
        }
        for (const char * n : {"attn_q", "attn_k", "attn_v", "attn_output"}) {
            w.tensor(b + n + ".weight", {n_embd, n_embd});
            w.tensor(b + n + ".bias",   {n_embd});
        }
        w.tensor(b + "ssm_conv1d.weight", {7, n_embd});
        w.tensor(b + "ssm_conv1d.bias",   {n_embd});
        w.tensor(b + "ffn_up.weight",   {n_embd, n_ff});
        w.tensor(b + "ffn_up.bias",     {n_ff});
        w.tensor(b + "ffn_down.weight", {n_ff, n_embd});
        w.tensor(b + "ffn_down.bias",   {n_embd});
    }
    w.norm  (p + "output_norm.weight", n_embd);
    w.tensor(p + "output_norm.bias",   {n_embd});
}

static bool make_mmproj_g5(projector_type proj, mmproj_writer & w, test_model & tm) {
    enc_hparams hp;
    tm.n_embd_out = hp.n_proj;
    switch (proj) {
        case PROJECTOR_TYPE_QWEN3TTS_SPKENC:
            {
                g5_add_qwen3tts_spkenc(w, hp, false);
                tm.audio = true;
            } break;
        case PROJECTOR_TYPE_POCKETTTS_SPKENC:
            {
                g5_add_pockettts_spkenc(w, hp, false);
                tm.audio = true;
            } break;
        case PROJECTOR_TYPE_SOPRANO:
            {
                // vocos decoder over backbone hidden states, n_fft from the head (2050 = 2 * (1024 + 1))
                const int64_t n_inp = hp.n_proj;
                const int64_t n_head_out = 2050;
                add_gen_audio_kv(w, proj, hp);
                w.tensor(fmt(TN_A_GEN_WAV_INPUT, "weight"), {3, n_inp, hp.n_embd});
                w.tensor(fmt(TN_A_GEN_WAV_INPUT, "bias"),   {hp.n_embd});
                w.norm  (fmt(TN_A_GEN_WAV_NORM,  "weight"), hp.n_embd);
                w.tensor(fmt(TN_A_GEN_WAV_NORM,  "bias"),   {hp.n_embd});
                for (int il = 0; il < (int) hp.n_layer; il++) {
                    w.tensor(fmt(TN_A_GEN_WAV_UP_DWCONV, il, "weight"), {7, 1, hp.n_embd});
                    w.tensor(fmt(TN_A_GEN_WAV_UP_DWCONV, il, "bias"),   {hp.n_embd});
                    w.norm  (fmt(TN_A_GEN_WAV_UP_NORM,   il, "weight"), hp.n_embd);
                    w.tensor(fmt(TN_A_GEN_WAV_UP_NORM,   il, "bias"),   {hp.n_embd});
                    w.tensor(fmt(TN_A_GEN_WAV_UP_PW1,    il, "weight"), {hp.n_embd, hp.n_ff});
                    w.tensor(fmt(TN_A_GEN_WAV_UP_PW1,    il, "bias"),   {hp.n_ff});
                    w.tensor(fmt(TN_A_GEN_WAV_UP_PW2,    il, "weight"), {hp.n_ff, hp.n_embd});
                    w.tensor(fmt(TN_A_GEN_WAV_UP_PW2,    il, "bias"),   {hp.n_embd});
                    w.tensor(fmt(TN_A_GEN_WAV_UP_GAMMA,  il), {hp.n_embd});
                }
                w.norm  (fmt(TN_A_GEN_WAV_OUTPUT_NORM, "weight"), hp.n_embd);
                w.tensor(fmt(TN_A_GEN_WAV_OUTPUT_NORM, "bias"),   {hp.n_embd});
                w.tensor(fmt(TN_A_GEN_WAV_OUTPUT,      "weight"), {hp.n_embd, n_head_out});
                w.tensor(fmt(TN_A_GEN_WAV_OUTPUT,      "bias"),   {n_head_out});
                // the whole utterance is decoded at once from the hidden states of the generated tokens
                tm.gen = [n_inp](mtmd_context * ctx, std::vector<float> & out) {
                    auto st = g5_gen_state(ctx);
                    if (!st) {
                        return false;
                    }
                    std::vector<float> feats(8 * n_inp);
                    fill_normal(feats.data(), feats.size(), "soprano.feats", 0.0f, 1.0f);
                    return g5_gen_wav_feats(ctx, st.get(), feats, out);
                };
            } break;
        case PROJECTOR_TYPE_POCKETTTS_GEN:
            {
                // flow net + eos head, then the mimi decoder (upsample, transformer, SEANet)
                const int64_t n_latent = 32;
                const int64_t n_ch     = 64;
                const int64_t n_freq   = 16;
                const int64_t n_proj   = hp.n_proj;
                add_gen_audio_kv(w, proj, hp);
                w.tensor(fmt(TN_A_GEN_FLOW_INPUT_PROJ, "weight"), {n_latent, n_ch});
                w.tensor(fmt(TN_A_GEN_FLOW_INPUT_PROJ, "bias"),   {n_ch});
                w.tensor(fmt(TN_A_GEN_FLOW_COND_EMBD,  "weight"), {n_proj, n_ch});
                w.tensor(fmt(TN_A_GEN_FLOW_COND_EMBD,  "bias"),   {n_ch});
                for (int i = 0; i < 2; i++) {
                    w.tensor(fmt(TN_A_GEN_FLOW_TIME_FREQS, i), {n_freq});
                    w.tensor(fmt(TN_A_GEN_FLOW_TIME_UP,   i, "weight"), {2 * n_freq, n_ch});
                    w.tensor(fmt(TN_A_GEN_FLOW_TIME_UP,   i, "bias"),   {n_ch});
                    w.tensor(fmt(TN_A_GEN_FLOW_TIME_DOWN, i, "weight"), {n_ch, n_ch});
                    w.tensor(fmt(TN_A_GEN_FLOW_TIME_DOWN, i, "bias"),   {n_ch});
                    w.norm  (fmt(TN_A_GEN_FLOW_TIME_NORM, i), n_ch);
                }
                for (int il = 0; il < 2; il++) {
                    w.norm  (fmt(TN_A_GEN_FLOW_BLK_NORM, il, "weight"), n_ch);
                    w.tensor(fmt(TN_A_GEN_FLOW_BLK_NORM, il, "bias"),   {n_ch});
                    w.tensor(fmt(TN_A_GEN_FLOW_BLK_UP,   il, "weight"), {n_ch, n_ch});
                    w.tensor(fmt(TN_A_GEN_FLOW_BLK_UP,   il, "bias"),   {n_ch});
                    w.tensor(fmt(TN_A_GEN_FLOW_BLK_DOWN, il, "weight"), {n_ch, n_ch});
                    w.tensor(fmt(TN_A_GEN_FLOW_BLK_DOWN, il, "bias"),   {n_ch});
                    w.tensor(fmt(TN_A_GEN_FLOW_BLK_ADA,  il, "weight"), {n_ch, 3 * n_ch});
                    w.tensor(fmt(TN_A_GEN_FLOW_BLK_ADA,  il, "bias"),   {3 * n_ch});
                }
                w.tensor(fmt(TN_A_GEN_FLOW_FINAL_ADA,  "weight"), {n_ch, 2 * n_ch});
                w.tensor(fmt(TN_A_GEN_FLOW_FINAL_ADA,  "bias"),   {2 * n_ch});
                w.tensor(fmt(TN_A_GEN_FLOW_FINAL_PROJ, "weight"), {n_ch, n_latent});
                w.tensor(fmt(TN_A_GEN_FLOW_FINAL_PROJ, "bias"),   {n_latent});
                w.tensor(fmt(TN_A_GEN_OUT_EOS, "weight"), {n_proj, 1});
                w.tensor(fmt(TN_A_GEN_OUT_EOS, "bias"),   {1});
                w.tensor(fmt(TN_A_GEN_INPUT_LINEAR, "weight"), {n_latent, n_proj});
                w.tensor(TN_A_GEN_EMB_MEAN, {n_latent});
                w.norm  (TN_A_GEN_EMB_STD,  n_latent);
                // mimi decoder, depthwise upsample by 16
                w.tensor(fmt(TN_A_GEN_WAV_QUANT_OUT, "weight"), {n_latent, hp.n_embd});
                w.tensor(fmt(TN_A_GEN_WAV_UPSAMPLE,  "weight"), {32, 1, hp.n_embd});
                g5_add_mimi_tfm(w, "a.gen.wav.tfm", hp.n_layer, hp.n_embd, hp.n_ff);
                g5_add_seanet(w, true, {4, 5, 6}, 8, hp.n_embd);
                // temp 0: no flow noise; latents are decoded 8 at a time like the helper, the decoder state bridges the windows
                tm.gen = [n_proj](mtmd_context * ctx, std::vector<float> & out) {
                    auto st = g5_gen_state(ctx);
                    if (!st) {
                        return false;
                    }
                    mtmd_gen_inp inp = mtmd_gen_inp_default(ctx);
                    inp.temp = 0.0f;
                    std::vector<float> feats;
                    for (int step = 0; step < 16; step++) {
                        mtmd_gen_out res;
                        if (!g5_gen_code(ctx, st.get(), inp, step, n_proj, out, res) || res.n_feats == 0) {
                            return false;
                        }
                        feats.insert(feats.end(), res.feats, res.feats + res.n_feats);
                        if (feats.size() == 8 * res.n_feats) {
                            if (!g5_gen_wav_feats(ctx, st.get(), feats, out)) {
                                return false;
                            }
                            feats.clear();
                        }
                    }
                    return true;
                };
            } break;
        case PROJECTOR_TYPE_QWEN3TTS_GEN:
            {
                // code predictor (one token per acoustic codebook), then code2wav
                const int     n_acoustic = 3;
                const int64_t vocab      = 64; // above the default top_k (50) of the warmup graph
                const int64_t n_talker   = hp.n_proj;
                const int64_t d_head     = hp.n_embd / hp.n_head;
                add_gen_audio_kv(w, proj, hp);
                for (int il = 0; il < (int) hp.n_layer; il++) {
                    const char * p = "a.gen.code";
                    for (const char * x : {TN_ATTN_Q, TN_ATTN_K, TN_ATTN_V, TN_ATTN_OUTPUT}) {
                        w.tensor(fmt(x, p, il, "weight"), {hp.n_embd, hp.n_embd});
                    }
                    w.norm  (fmt(TN_ATTN_Q_NORM, p, il, "weight"), d_head);
                    w.norm  (fmt(TN_ATTN_K_NORM, p, il, "weight"), d_head);
                    w.norm  (fmt(TN_LN_1, p, il, "weight"), hp.n_embd);
                    w.norm  (fmt(TN_LN_2, p, il, "weight"), hp.n_embd);
                    w.tensor(fmt(TN_FFN_GATE, p, il, "weight"), {hp.n_embd, hp.n_ff});
                    w.tensor(fmt(TN_FFN_UP,   p, il, "weight"), {hp.n_embd, hp.n_ff});
                    w.tensor(fmt(TN_FFN_DOWN, p, il, "weight"), {hp.n_ff, hp.n_embd});
                }
                w.tensor(fmt(TN_A_GEN_CODE_PROJ_IN,  "weight"), {n_talker, hp.n_embd});
                w.tensor(fmt(TN_A_GEN_CODE_PROJ_IN,  "bias"),   {hp.n_embd});
                w.tensor(fmt(TN_A_GEN_CODE_EMBD,     "weight"), {n_talker, vocab, n_acoustic});
                w.tensor(fmt(TN_A_GEN_CODE_HEAD,     "weight"), {hp.n_embd, vocab, n_acoustic});
                w.tensor(fmt(TN_A_GEN_CODE_OUT_EMBD, "weight"), {n_talker, vocab});
                w.norm  (fmt(TN_A_GEN_CODE_NORM,     "weight"), hp.n_embd);
                // 8 layers with 16 heads are fixed by the loader, d_head 32 like the real model
                g5_add_code2wav(w, true, n_acoustic + 1, vocab, 8, 512, 128, 2, 128);
                // greedy code predictor; codes are buffered and decoded in 2 windows like the helper
                tm.gen = [n_talker](mtmd_context * ctx, std::vector<float> & out) {
                    auto st = g5_gen_state(ctx);
                    if (!st) {
                        return false;
                    }
                    mtmd_gen_inp inp = mtmd_gen_inp_default(ctx);
                    inp.top_k = 1;
                    inp.temp  = 0.0f;
                    std::vector<int32_t> codes;
                    for (int step = 0; step < 8; step++) {
                        inp.code0 = (step * 7 + 3) % 64;
                        mtmd_gen_out res;
                        if (!g5_gen_code(ctx, st.get(), inp, step, n_talker, out, res) || res.n_codes == 0) {
                            return false;
                        }
                        codes.insert(codes.end(), res.codes, res.codes + res.n_codes);
                        if (step % 4 == 3) {
                            if (!g5_gen_wav_codes(ctx, st.get(), codes, out)) {
                                return false;
                            }
                            codes.clear();
                        }
                    }
                    return true;
                };
            } break;
        case PROJECTOR_TYPE_MOSHI_GEN:
            {
                // depformer with per-step weights (stacked on dim 2), then RVQ decode + mimi decoder
                const int     n_q        = 4;
                const int     n_w        = 3; // steps past the last weight set reuse it
                const int64_t n_cb       = 2048;
                const int64_t n_text     = 64;
                const int64_t n_mimi     = 256; // 8 heads fixed by the graph
                const int64_t n_talker   = hp.n_proj;
                add_gen_audio_kv(w, proj, hp);
                for (int il = 0; il < (int) hp.n_layer; il++) {
                    const char * p = "a.gen.code";
                    for (const char * x : {TN_ATTN_Q, TN_ATTN_K, TN_ATTN_V, TN_ATTN_OUTPUT}) {
                        w.tensor(fmt(x, p, il, "weight"), {hp.n_embd, hp.n_embd, n_w});
                    }
                    w.norm  (fmt(TN_LN_1, p, il, "weight"), hp.n_embd);
                    w.norm  (fmt(TN_LN_2, p, il, "weight"), hp.n_embd);
                    w.tensor(fmt(TN_FFN_GATE, p, il, "weight"), {hp.n_embd, hp.n_ff, n_w});
                    w.tensor(fmt(TN_FFN_UP,   p, il, "weight"), {hp.n_embd, hp.n_ff, n_w});
                    w.tensor(fmt(TN_FFN_DOWN, p, il, "weight"), {hp.n_ff, hp.n_embd, n_w});
                }
                w.tensor(fmt(TN_A_GEN_CODE_PROJ_IN,  "weight"), {n_talker, hp.n_embd, n_w});
                w.tensor(fmt(TN_A_GEN_CODE_TOK_EMBD, "weight"), {hp.n_embd, n_text});
                w.tensor(fmt(TN_A_GEN_CODE_EMBD,     "weight"), {hp.n_embd, n_cb, n_q - 1});
                w.tensor(fmt(TN_A_GEN_CODE_HEAD,     "weight"), {hp.n_embd, n_cb, n_q});
                // one extra row per table: the initial code (2048) used by the helper at the stream start
                w.tensor(fmt(TN_A_GEN_CODE_OUT_EMBD, "weight"), {n_talker, n_cb + 1, n_q});
                const int64_t cb_dim = 16;
                w.tensor(fmt(TN_A_GEN_WAV_QUANT_FIRST_CB,  "weight"), {cb_dim, n_cb});
                w.tensor(fmt(TN_A_GEN_WAV_QUANT_REST_CB,   "weight"), {cb_dim, n_cb, n_q - 1});
                w.tensor(fmt(TN_A_GEN_WAV_QUANT_FIRST_OUT, "weight"), {cb_dim, n_mimi});
                w.tensor(fmt(TN_A_GEN_WAV_QUANT_REST_OUT,  "weight"), {cb_dim, n_mimi});
                // mimi decoder: depthwise upsample by 2, 8 transformer layers (fixed), SEANet
                w.tensor(fmt(TN_A_GEN_WAV_UPSAMPLE, "weight"), {4, 1, n_mimi});
                g5_add_mimi_tfm(w, "a.gen.wav.tfm", 8, n_mimi, 256);
                g5_add_seanet(w, true, {4, 5, 6, 8}, 8, n_mimi);
                // greedy depformer (temp 0); same step order as the helper: the first frames feed back
                // the initial acoustic codes, and frame f is decoded with the acoustic codes of step f + 2
                tm.gen = [n_talker](mtmd_context * ctx, std::vector<float> & out) {
                    const int     acoustic_delay = 2;
                    const int32_t code_initial   = 2048;
                    auto st = g5_gen_state(ctx);
                    if (!st) {
                        return false;
                    }
                    mtmd_gen_inp inp = mtmd_gen_inp_default(ctx);
                    inp.temp = 0.0f;
                    std::vector<int32_t> cb0_hist;
                    for (int step = 0; step < 6; step++) {
                        inp.code0   = (step * 5 + 1) % 64;
                        inp.codes   = nullptr;
                        inp.n_codes = 0;
                        mtmd_gen_out res;
                        if (!g5_gen_code(ctx, st.get(), inp, step, n_talker, out, res) || res.n_codes == 0) {
                            return false;
                        }
                        std::vector<int32_t> codes(res.codes, res.codes + res.n_codes);
                        if (step + 1 <= acoustic_delay) {
                            std::vector<int32_t> fb = codes;
                            std::fill(fb.begin() + 1, fb.end(), code_initial);
                            inp.codes   = fb.data();
                            inp.n_codes = fb.size();
                            if (!g5_gen_code(ctx, st.get(), inp, step, n_talker, out, res)) {
                                return false;
                            }
                        }
                        cb0_hist.push_back(codes[0]);
                        if ((int) cb0_hist.size() > acoustic_delay) {
                            codes[0] = cb0_hist.front();
                            cb0_hist.erase(cb0_hist.begin());
                            if (!g5_gen_wav_codes(ctx, st.get(), codes, out)) {
                                return false;
                            }
                        }
                    }
                    return true;
                };
            } break;
        case PROJECTOR_TYPE_LFM3A_GEN:
            {
                // MaskGIT depthformer (12 codebooks, fixed by the helper), then the LFM codec decoder (+ host ISTFT)
                const int     n_cb     = 12;
                const int64_t n_vocab  = 64; // FSQ codes + the end-of-audio code
                const int64_t n_lvl    = 4;
                const int64_t n_talker = hp.n_proj;
                const int64_t d_head   = hp.n_embd / hp.n_head;
                add_gen_audio_kv(w, proj, hp);
                for (int il = 0; il < (int) hp.n_layer; il++) {
                    const char * p = "a.gen.code";
                    for (const char * x : {TN_ATTN_Q, TN_ATTN_K, TN_ATTN_V, TN_ATTN_OUTPUT}) {
                        w.tensor(fmt(x, p, il, "weight"), {hp.n_embd, hp.n_embd});
                    }
                    w.tensor(fmt(TN_ATTN_GATE,   p, il, "weight"), {hp.n_embd, hp.n_head});
                    w.norm  (fmt(TN_ATTN_Q_NORM, p, il, "weight"), d_head);
                    w.norm  (fmt(TN_ATTN_K_NORM, p, il, "weight"), d_head);
                    w.norm  (fmt(TN_LN_1, p, il, "weight"), hp.n_embd);
                    w.norm  (fmt(TN_LN_2, p, il, "weight"), hp.n_embd);
                    w.tensor(fmt(TN_FFN_GATE, p, il, "weight"), {hp.n_embd, hp.n_ff});
                    w.tensor(fmt(TN_FFN_UP,   p, il, "weight"), {hp.n_embd, hp.n_ff});
                    w.tensor(fmt(TN_FFN_DOWN, p, il, "weight"), {hp.n_ff, hp.n_embd});
                }
                w.tensor(fmt(TN_A_GEN_CODE_PROJ_IN,   "weight"), {n_talker, hp.n_embd * n_cb});
                w.tensor(fmt(TN_A_GEN_CODE_PROJ_IN,   "bias"),   {hp.n_embd * n_cb});
                w.tensor(fmt(TN_A_GEN_CODE_EMBD,      "weight"), {hp.n_embd, n_vocab, n_cb});
                w.tensor(fmt(TN_A_GEN_CODE_OUT_EMBD,  "weight"), {n_talker, n_vocab * n_cb});
                w.norm  (fmt(TN_A_GEN_CODE_NORM,      "weight"), hp.n_embd);
                w.tensor(fmt(TN_A_GEN_CODE_HEAD_NORM, "weight"), {hp.n_embd, n_cb}, 1.0f);
                w.tensor(TN_A_GEN_CODE_MASK_EMBD, {hp.n_embd});
                // codec decoder: 8 layers and width 512 are fixed by the loader, n_fft 1280 -> 641 bins
                const int64_t n_dec   = 512;
                const int64_t n_q     = 64;
                const int64_t n_dhead = 64;
                w.tensor(fmt(TN_A_GEN_WAV_QUANT_FIRST_CB,  "weight"), {n_lvl, n_vocab - 1});
                w.tensor(fmt(TN_A_GEN_WAV_QUANT_FIRST_OUT, "weight"), {n_lvl * n_cb, n_q});
                w.tensor(fmt(TN_A_GEN_WAV_QUANT_FIRST_OUT, "bias"),   {n_q});
                w.tensor(fmt(TN_A_GEN_WAV_TFM_IN_PROJ,  "weight"), {n_q, n_dec});
                w.tensor(fmt(TN_A_GEN_WAV_TFM_IN_PROJ,  "bias"),   {n_dec});
                w.tensor(fmt(TN_A_GEN_WAV_TFM_OUT_PROJ, "weight"), {n_dec, 2 * 641});
                w.tensor(fmt(TN_A_GEN_WAV_TFM_OUT_PROJ, "bias"),   {2 * 641});
                w.norm  (fmt(TN_A_GEN_WAV_TFM_OUT_NORM, "weight"), n_dec);
                for (int il = 0; il < 8; il++) {
                    const char * p = "a.gen.wav.tfm";
                    w.norm  (fmt(TN_LN_1,           p, il, "weight"), n_dec);
                    w.norm  (fmt(TN_ATTN_POST_NORM, p, il, "weight"), n_dec);
                    w.norm  (fmt(TN_LN_2,           p, il, "weight"), n_dec);
                    w.norm  (fmt(TN_FFN_POST_NORM,  p, il, "weight"), n_dec);
                    w.tensor(fmt(TN_FFN_GATE, p, il, "weight"), {n_dec, 128});
                    w.tensor(fmt(TN_FFN_UP,   p, il, "weight"), {n_dec, 128});
                    w.tensor(fmt(TN_FFN_DOWN, p, il, "weight"), {128, n_dec});
                    if (il % 4 == 3) {
                        // gated attention, GQA 8/2 heads
                        w.tensor(fmt(TN_ATTN_Q,      p, il, "weight"), {n_dec, 8 * n_dhead});
                        w.tensor(fmt(TN_ATTN_K,      p, il, "weight"), {n_dec, 2 * n_dhead});
                        w.tensor(fmt(TN_ATTN_V,      p, il, "weight"), {n_dec, 2 * n_dhead});
                        w.tensor(fmt(TN_ATTN_OUTPUT, p, il, "weight"), {8 * n_dhead, n_dec});
                        w.norm  (fmt(TN_ATTN_Q_NORM, p, il, "weight"), n_dhead);
                        w.norm  (fmt(TN_ATTN_K_NORM, p, il, "weight"), n_dhead);
                        w.tensor(fmt(TN_ATTN_GATE,   p, il, "weight"), {n_dec, 8});
                    } else {
                        // short conv
                        w.tensor(fmt(TN_CONV_PW1, p, il, "weight"), {n_dec, 3 * n_dec});
                        w.tensor(fmt(TN_CONV_DW,  p, il, "weight"), {3, n_dec});
                        w.tensor(fmt(TN_CONV_PW2, p, il, "weight"), {n_dec, n_dec});
                    }
                }
                // greedy MaskGIT in a fixed codebook order (4 per pass), each frame is decoded right away, then the ISTFT tail
                tm.gen = [n_talker](mtmd_context * ctx, std::vector<float> & out) {
                    const int n_cb = 12;
                    auto st = g5_gen_state(ctx);
                    if (!st) {
                        return false;
                    }
                    for (int step = 0; step < 4; step++) {
                        std::vector<int32_t> codes(n_cb, -1);
                        mtmd_gen_inp inp = mtmd_gen_inp_default(ctx);
                        inp.codes   = codes.data();
                        inp.n_codes = codes.size();
                        mtmd_gen_out res;
                        for (int pass = 0; pass < 3; pass++) {
                            if (!g5_gen_code(ctx, st.get(), inp, step, n_talker, out, res) || res.n_feats % n_cb != 0) {
                                return false;
                            }
                            // the last code (end of audio) is skipped, so every step makes a frame
                            const size_t n_vocab = res.n_feats / n_cb;
                            for (int i = 4 * pass; i < 4 * pass + 4; i++) {
                                const float * l = res.feats + (size_t) i * n_vocab;
                                codes[i] = (int32_t) (std::max_element(l, l + n_vocab - 1) - l);
                            }
                        }
                        // all codes known: only the feedback embedding
                        if (!g5_gen_code(ctx, st.get(), inp, step, n_talker, out, res) ||
                                !g5_gen_wav_codes(ctx, st.get(), codes, out)) {
                            return false;
                        }
                    }
                    mtmd_gen_inp flush = mtmd_gen_inp_default(ctx);
                    flush.type = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
                    mtmd_gen_out res{};
                    if (mtmd_gen_audio_process(ctx, st.get(), &flush, &res) != 0) {
                        return false;
                    }
                    out.insert(out.end(), res.audio, res.audio + res.n_samples);
                    return true;
                };
            } break;
        case PROJECTOR_TYPE_DRAMA3_GEN:
            {
                // codebook tower: 1 shared layer + one layer per residual codebook (10 codebooks, fixed by the helper)
                const int     n_cb    = 10;
                const int64_t n_vocab = 64; // above the default top_k (30) of the warmup graph
                const int64_t D       = hp.n_proj; // tower width, same as the backbone rows
                const int64_t d_head  = 64; // the tower rope rotates 64 dims
                const int64_t n_qkv   = d_head * hp.n_head;
                enc_hparams ht = hp;
                ht.n_layer = n_cb;
                add_gen_audio_kv(w, proj, ht);
                for (int il = 0; il < n_cb; il++) {
                    const char * p = "a.gen.code";
                    w.tensor(fmt(TN_ATTN_Q,      p, il, "weight"), {D, n_qkv});
                    w.tensor(fmt(TN_ATTN_K,      p, il, "weight"), {D, n_qkv});
                    w.tensor(fmt(TN_ATTN_V,      p, il, "weight"), {D, n_qkv});
                    w.tensor(fmt(TN_ATTN_GATE,   p, il, "weight"), {D, n_qkv});
                    w.tensor(fmt(TN_ATTN_OUTPUT, p, il, "weight"), {n_qkv, D});
                    w.norm  (fmt(TN_ATTN_Q_NORM, p, il, "weight"), d_head);
                    w.norm  (fmt(TN_ATTN_K_NORM, p, il, "weight"), d_head);
                    w.norm  (fmt(TN_LN_1, p, il, "weight"), D);
                    w.norm  (fmt(TN_LN_2, p, il, "weight"), D);
                    w.tensor(fmt(TN_FFN_GATE, p, il, "weight"), {D, hp.n_ff});
                    w.tensor(fmt(TN_FFN_UP,   p, il, "weight"), {D, hp.n_ff});
                    w.tensor(fmt(TN_FFN_DOWN, p, il, "weight"), {hp.n_ff, D});
                    w.norm  (fmt(TN_A_GEN_CODE_ENORM,        il, "weight"), D);
                    w.norm  (fmt(TN_A_GEN_CODE_HNORM,        il, "weight"), D);
                    w.tensor(fmt(TN_A_GEN_CODE_EH_PROJ,      il, "weight"), {2 * D, D});
                    w.tensor(fmt(TN_A_GEN_CODE_BLK_EMBD,     il, "weight"), {D, n_vocab});
                    w.norm  (fmt(TN_A_GEN_CODE_BLK_OUT_NORM, il, "weight"), D);
                }
                w.tensor(fmt(TN_A_GEN_CODE_EMBD,     "weight"), {D, n_vocab, n_cb});
                w.tensor(fmt(TN_A_GEN_CODE_HEAD,     "weight"), {D, n_vocab, n_cb - 1});
                w.tensor(fmt(TN_A_GEN_CODE_OUT_EMBD, "weight"), {D, n_vocab});
                // Fish DAC: 8 layers with 16 heads fixed by the loader, d_head 32
                g5_add_code2wav(w, false, n_cb, n_vocab, 8, 512, 128, 2, 512);
                // like the helper: tower rows of the text prompt, then greedy frames from fixed main codes,
                // each tower row reads the codes of the previous frame; the frames go through the codec in 2 calls
                tm.gen = [D](mtmd_context * ctx, std::vector<float> & out) {
                    auto st = g5_gen_state(ctx);
                    if (!st) {
                        return false;
                    }
                    mtmd_gen_inp inp = mtmd_gen_inp_default(ctx);
                    inp.top_k = 1;
                    mtmd_gen_out res;
                    for (int row = 0; row < 3; row++) {
                        inp.code0 = -1;
                        if (!g5_gen_code(ctx, st.get(), inp, row, D, out, res)) {
                            return false;
                        }
                    }
                    std::vector<int32_t> frame;
                    std::vector<int32_t> codes;
                    for (int step = 0; step < 6; step++) {
                        inp.code0   = (step * 11 + 1) % 64;
                        inp.codes   = frame.empty() ? nullptr : frame.data();
                        inp.n_codes = frame.size();
                        if (!g5_gen_code(ctx, st.get(), inp, 3 + step, D, out, res) || res.n_codes == 0) {
                            return false;
                        }
                        frame.assign(res.codes, res.codes + res.n_codes);
                        codes.insert(codes.end(), frame.begin(), frame.end());
                        if (step % 3 == 2) {
                            if (!g5_gen_wav_codes(ctx, st.get(), codes, out)) {
                                return false;
                            }
                            codes.clear();
                        }
                    }
                    return true;
                };
                // Vulkan F16 matmuls give NMSE 1.3e-4
                tm.nmse_max = 5e-4;
            } break;
        case PROJECTOR_TYPE_KOKORO:
            {
                // StyleTTS2 predictor + iSTFTNet decoder; hidden 512 and style 128 are fixed by the graph,
                // the generator strides (10, 6) must match the 300 samples per F0 step of the source
                const int64_t n_h      = 512;
                const int64_t n_style  = 128;
                const int64_t n_cat    = n_h + n_style;
                const int64_t n_phon   = 16;
                const int64_t n_bert   = hp.n_proj; // backbone width
                add_gen_audio_kv(w, proj, hp);
                // text encoder
                w.tensor("a.gen.text.embedding.weight", {n_h, n_phon});
                w.tensor("a.gen.text.cnn.0.0.weight", {5, n_h, n_h});
                w.tensor("a.gen.text.cnn.0.0.bias",   {n_h});
                w.tensor("a.gen.text.cnn.0.1.gamma", {n_h}, 1.0f);
                w.tensor("a.gen.text.cnn.0.1.beta",  {n_h});
                g5_kokoro_lstm(w, "a.gen.text.lstm", n_h);
                // prosody predictor
                w.tensor("a.gen.bert_enc.weight", {n_bert, n_h});
                w.tensor("a.gen.bert_enc.bias",   {n_h});
                g5_kokoro_lstm(w, "a.gen.pred.text_encoder.lstms.0", n_cat);
                w.tensor("a.gen.pred.text_encoder.lstms.1.fc.weight", {n_style, 2 * n_h});
                w.tensor("a.gen.pred.text_encoder.lstms.1.fc.bias",   {2 * n_h});
                g5_kokoro_lstm(w, "a.gen.pred.lstm", n_cat);
                w.tensor("a.gen.pred.duration_proj.linear_layer.weight", {n_h, 4});
                w.tensor("a.gen.pred.duration_proj.linear_layer.bias",   {4});
                g5_kokoro_lstm(w, "a.gen.pred.shared", n_cat);
                for (const char * curve : {"F0", "N"}) {
                    const std::string q = std::string("a.gen.pred.") + curve;
                    g5_kokoro_resblk(w, q + ".0", n_h, n_h, false);
                    g5_kokoro_resblk(w, q + ".1", n_h, n_h / 2, true);
                    g5_kokoro_resblk(w, q + ".2", n_h / 2, n_h / 2, false);
                    w.tensor(q + "_proj.weight", {1, n_h / 2, 1});
                    w.tensor(q + "_proj.bias",   {1});
                }
                // decoder
                const int64_t n_dec = 64;
                const int64_t n_res = 64;
                w.tensor("a.gen.dec.F0_conv.weight", {3, 1, 1});
                w.tensor("a.gen.dec.F0_conv.bias",   {1});
                w.tensor("a.gen.dec.N_conv.weight",  {3, 1, 1});
                w.tensor("a.gen.dec.N_conv.bias",    {1});
                g5_kokoro_resblk(w, "a.gen.dec.encode", n_h + 2, n_dec, false);
                w.tensor("a.gen.dec.asr_res.0.weight", {1, n_h, n_res});
                w.tensor("a.gen.dec.asr_res.0.bias",   {n_res});
                g5_kokoro_resblk(w, "a.gen.dec.decode.0", n_dec + n_res + 2, n_dec, true);
                const std::string g = "a.gen.dec.generator.";
                w.tensor(g + "m_source.l_linear.weight", {9, 1});
                w.tensor(g + "m_source.l_linear.bias",   {1});
                const int     strides[2]  = {10, 6};
                const int64_t src_k[2]    = {12, 1};
                const int64_t res_k[3]    = {3, 7, 11};
                int64_t C = n_dec;
                for (int i = 0; i < 2; i++) {
                    const std::string is = std::to_string(i);
                    // transposed conv kernel [K, OC, IC]
                    w.tensor(g + "ups." + is + ".weight", {2 * strides[i], C / 2, C});
                    w.tensor(g + "ups." + is + ".bias",   {C / 2});
                    C /= 2;
                    w.tensor(g + "noise_convs." + is + ".weight", {src_k[i], 22, C});
                    w.tensor(g + "noise_convs." + is + ".bias",   {C});
                    g5_kokoro_gen_resblk(w, g + "noise_res." + is, C, i == 0 ? 7 : 11);
                    for (int j = 0; j < 3; j++) {
                        g5_kokoro_gen_resblk(w, g + "resblocks." + std::to_string(i * 3 + j), C, res_k[j]);
                    }
                }
                w.tensor(g + "conv_post.weight", {7, C, 22});
                w.tensor(g + "conv_post.bias",   {22});
                // a voice is a table of style rows (decoder style, then predictor style), picked by the phoneme count
                w.tensor("voice.test", {2 * n_style, 8});
                // like the helper: one segment of padded phonemes, the voice row of its length, then the backbone states
                tm.gen = [n_bert](mtmd_context * ctx, std::vector<float> & out) {
                    const size_t n_voice_row = 256;
                    auto st = g5_gen_state(ctx);
                    const char * voice = mtmd_gen_audio_voice_name(ctx, 0);
                    if (!st || !voice) {
                        return false;
                    }
                    const std::string name = std::string("voice.") + voice;
                    std::vector<float> table(mtmd_gen_audio_read_tensor(ctx, name.c_str(), nullptr, 0));
                    if (table.size() < n_voice_row || mtmd_gen_audio_read_tensor(ctx, name.c_str(), table.data(), table.size()) != table.size()) {
                        return false;
                    }
                    std::vector<int32_t> tokens = {0, 3, 7, 11, 2, 9, 0};
                    const size_t row = std::min(tokens.size() - 3, table.size() / n_voice_row - 1);
                    std::vector<float> feats(table.begin() + row * n_voice_row, table.begin() + (row + 1) * n_voice_row);
                    std::vector<float> h(tokens.size() * n_bert);
                    fill_normal(h.data(), h.size(), "kokoro.h_state", 0.0f, 1.0f);
                    feats.insert(feats.end(), h.begin(), h.end());
                    mtmd_gen_inp inp = mtmd_gen_inp_default(ctx);
                    inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
                    inp.codes   = tokens.data();
                    inp.n_codes = tokens.size();
                    inp.feats   = feats.data();
                    inp.n_feats = feats.size();
                    mtmd_gen_out res{};
                    if (mtmd_gen_audio_process(ctx, st.get(), &inp, &res) != 0 || res.n_samples == 0) {
                        return false;
                    }
                    out.insert(out.end(), res.audio, res.audio + res.n_samples);
                    return true;
                };
            } break;
        case PROJECTOR_TYPE_TINY_VOCA:
            {
                // duration predictor and source-filter heads in mtmd graphs, the prosody (2 layers) and
                // acoustic (5 layers) stacks on mtmd-owned llama contexts, the synthesis on the host
                const int64_t n_embd = hp.n_embd;
                const int64_t n_tokv = 32;
                const int64_t n_dur  = 32;
                enc_hparams ht = hp;
                ht.n_proj = (uint32_t) n_embd; // the backbone (phoneme encoder) has the width of the stacks
                tm.n_embd_out = ht.n_proj;
                add_gen_audio_kv(w, proj, ht);
                w.tensor("a.gen.dur.conv1.weight", {3, n_embd, n_dur});
                w.tensor("a.gen.dur.conv1.bias",   {n_dur});
                w.norm  ("a.gen.dur.norm1.weight", n_dur);
                w.tensor("a.gen.dur.norm1.bias",   {n_dur});
                w.tensor("a.gen.dur.conv2.weight", {3, n_dur, n_dur});
                w.tensor("a.gen.dur.conv2.bias",   {n_dur});
                w.norm  ("a.gen.dur.norm2.weight", n_dur);
                w.tensor("a.gen.dur.norm2.bias",   {n_dur});
                w.tensor("a.gen.dur.out.weight",   {n_dur, 2});
                w.tensor("a.gen.dur.out.bias",     {2});
                // heads: 80 + 16 cepstra + 2 gains, 32 noise cepstra + 4 gains
                w.tensor("a.gen.voc.harmonic.weight", {n_embd, 98});
                w.tensor("a.gen.voc.harmonic.bias",   {98});
                w.tensor("a.gen.voc.noise.weight",    {n_embd, 36});
                w.tensor("a.gen.voc.noise.bias",      {36});
                w.tensor("a.gen.tok_embd.weight",    {n_embd, n_tokv});
                w.tensor("a.gen.stress_embd.weight", {n_embd, 4});
                // class > 0: every token is a phone, so it lasts at least one frame
                w.tensor("a.gen.token_class", {n_tokv}, 1.0f);
                w.tensor("a.gen.frame_pos.weight",    {3, n_embd});
                w.tensor("a.gen.frame_pos.bias",      {n_embd});
                w.tensor("a.gen.prosody_head.weight", {n_embd, 3});
                // log F0 above log(f0_max / f0_ref), so that F0 clamps to the same value on every backend: the pulse train turns any F0 difference into a phase drift
                w.tensor("a.gen.prosody_head.bias",   {3})[0] = 4.0f;
                w.tensor("a.gen.prosody_proj.weight", {3, n_embd});
                w.tensor("a.gen.prosody_proj.bias",   {n_embd});
                g5_tiny_voca_stack(w, "a.gen.prosody.",  2, n_embd, hp.n_ff);
                g5_tiny_voca_stack(w, "a.gen.acoustic.", 5, n_embd, hp.n_ff);
                // encoder row, then frame row
                w.tensor("voice.test", {2 * n_embd});
                // like the helper: one sentence of tokens, the voice row, then the encoder state of each token
                tm.gen = [n_embd](mtmd_context * ctx, std::vector<float> & out) {
                    auto st = g5_gen_state(ctx);
                    const char * voice = mtmd_gen_audio_voice_name(ctx, 0);
                    if (!st || !voice) {
                        return false;
                    }
                    const std::string name = std::string("voice.") + voice;
                    std::vector<float> feats(2 * n_embd);
                    if (mtmd_gen_audio_read_tensor(ctx, name.c_str(), feats.data(), feats.size()) != feats.size()) {
                        return false;
                    }
                    std::vector<int32_t> tokens = {1, 5, 9, 13, 2, 7, 1};
                    std::vector<float> h(tokens.size() * n_embd);
                    fill_normal(h.data(), h.size(), "tiny_voca.h_state", 0.0f, 1.0f);
                    feats.insert(feats.end(), h.begin(), h.end());
                    mtmd_gen_inp inp = mtmd_gen_inp_default(ctx);
                    inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
                    inp.codes   = tokens.data();
                    inp.n_codes = tokens.size();
                    inp.feats   = feats.data();
                    inp.n_feats = feats.size();
                    mtmd_gen_out res{};
                    if (mtmd_gen_audio_process(ctx, st.get(), &inp, &res) != 0 || res.n_samples == 0) {
                        return false;
                    }
                    out.insert(out.end(), res.audio, res.audio + res.n_samples);
                    return true;
                };
            } break;
        default:
            return false;
    }
    return true;
}

//
// group g6: audio generation / TTS, part 2
//

// fixed pseudo-random codes in [0, n_vocab)
static std::vector<int32_t> g6_codes(size_t n, int32_t n_vocab, uint32_t seed) {
    std::vector<int32_t> res(n);
    uint32_t s = seed;
    for (auto & c : res) {
        s = s * 1664525u + 1013904223u;
        c = (int32_t) ((s >> 8) % (uint32_t) n_vocab);
    }
    return res;
}

static std::vector<float> g6_normal(size_t n, const std::string & key, float stdev = 1.0f) {
    std::vector<float> res(n);
    fill_normal(res.data(), n, key, 0.0f, stdev);
    return res;
}

static mtmd::gen_state_ptr g6_gen_state(mtmd_context * ctx) {
    mtmd_gen_state_params sp = mtmd_gen_state_params_default();
    sp.seed = 42;
    return mtmd::gen_state_ptr(mtmd_gen_state_init(ctx, sp));
}

// zonos3 speaker encoder: MECT-B2 stages, the layout is hard-coded in the graph
static void g6_zonos3_spkenc(mmproj_writer & w, int64_t n_proj) {
    const int64_t n_feat = 2560; // F * C of every block
    const int64_t n_hid  = 64;
    auto bn = [&](const std::string & p, int64_t c) {
        w.norm(p + ".scale", c);
        w.tensor(p + ".shift", {c});
    };
    // res block: depthwise conv1, pointwise, grouped conv2 (2 input slots per group), pointwise, optional shortcut
    auto res = [&](const std::string & q, int64_t c_in, int64_t c_out, bool sc) {
        w.tensor(q + "conv1.w0", {3, 3, 1, c_in});
        w.tensor(q + "pw1.weight", {1, 1, c_in, c_out});
        w.tensor(q + "pw1.bias", {c_out});
        bn(q + "bn1", c_out);
        w.tensor(q + "conv2.w0", {3, 3, 1, c_out});
        w.tensor(q + "conv2.w1", {3, 3, 1, c_out});
        w.tensor(q + "pw2.weight", {1, 1, c_out, c_out});
        w.tensor(q + "pw2.bias", {c_out});
        bn(q + "bn2", c_out);
        if (sc) {
            w.tensor(q + "sc.weight", {1, 1, c_in, c_out});
            bn(q + "sc.bn", c_out);
        }
    };
    w.tensor("a.spk.fe.head.conv.weight", {3, 3, 1, 32});
    w.tensor("a.spk.fe.head.conv.bias", {32});
    bn("a.spk.fe.head.bn", 32);
    // cnn depth, stride f, stride t of each block, see mect_b2() in zonos3-spkenc.cpp
    struct blk { int cnn, s_f, s_t; };
    const std::vector<std::vector<blk>> stages = {
        { {3, 1, 1}, {3, 1, 1} },
        { {3, 2, 1}, {3, 1, 2}, {3, 1, 2}, {3, 1, 2} },
        { {3, 2, 1}, {3, 1, 2}, {3, 1, 2}, {3, 1, 2}, {3, 1, 2} },
        { {3, 2, 1}, {2, 1, 2}, {2, 1, 2} },
    };
    int64_t c = 32;
    for (size_t s = 0; s < stages.size(); s++) {
        for (size_t k = 0; k < stages[s].size(); k++) {
            const auto & b = stages[s][k];
            const std::string p = fmt("a.spk.fe.b%zu.%zu.", s + 1, k);
            // the first block expands the channels, then reduces them back
            const bool expand = s == 0 && k == 0;
            const int64_t c_out = expand ? 2 * c : c * b.s_f;
            for (int r = 0; r < b.cnn; r++) {
                const bool first = r == 0;
                res(p + fmt("cnn.%d.", r), first ? c : c_out, c_out, first && (c_out != c || b.s_t > 1));
            }
            if (expand) {
                w.tensor(p + "reduce.weight", {1, 1, c_out, c});
                w.tensor(p + "reduce.bias", {c});
                bn(p + "reduce.bn", c);
            } else {
                c = c_out;
            }
            w.tensor(p + "rproj.weight", {n_feat, n_hid});
            w.tensor(p + "rproj.bias", {n_hid});
            w.norm(p + "rproj.ln.weight", n_hid);
            w.tensor(p + "rproj.ln.bias", {n_hid});
            w.tensor(p + "pos.dw.weight", {113, n_hid});
            w.tensor(p + "pos.dw.bias", {n_hid});
            w.norm(p + "pos.bn.scale", n_hid);
            w.tensor(p + "pos.bn.shift", {n_hid});
            w.tensor(p + "pos.pw.weight", {n_hid, n_hid});
            w.tensor(p + "pos.pw.bias", {n_hid});
            for (const char * x : {"q", "k", "v", "o"}) {
                w.tensor(p + fmt("attn.%s.weight", x), {n_hid, n_hid});
                w.tensor(p + fmt("attn.%s.bias", x), {n_hid});
            }
            w.norm(p + "ln1.weight", n_hid);
            w.tensor(p + "ln1.bias", {n_hid});
            w.tensor(p + "moe.gate.weight", {n_hid, 4});
            w.tensor(p + "moe.experts.weight", {n_hid, 4 * n_hid});
            w.tensor(p + "ffn_out.weight", {n_hid, n_hid});
            w.tensor(p + "ffn_out.bias", {n_hid});
            w.norm(p + "ln2.weight", n_hid);
            w.tensor(p + "ln2.bias", {n_hid});
            w.tensor(p + "eproj.weight", {n_hid, n_feat});
            w.tensor(p + "eproj.bias", {n_feat});
        }
    }
    w.tensor("a.spk.fe.dense_w", {n_feat, 4});
    w.tensor("a.spk.pool.l1.weight", {n_feat, 32});
    w.tensor("a.spk.pool.l1.bias", {32});
    w.tensor("a.spk.pool.l2.weight", {32, n_feat});
    w.tensor("a.spk.pool.l2.bias", {n_feat});
    bn("a.spk.bn", 2 * n_feat);
    w.tensor("a.spk.linear.weight", {2 * n_feat, 192});
    w.tensor("a.spk.proj.weight", {192, n_proj});
    w.tensor("a.spk.proj.bias", {n_proj});
}

// fish_s2: 4 codebooks over a codec of width 64, the tables are shared by the gen model and the speaker encoder
static const int64_t g6_fish_n_cb    = 4;
static const int64_t g6_fish_n_vocab = 32;
static const int64_t g6_fish_dim     = 64;

static void g6_fish_tables(mmproj_writer & w, int64_t n_embd) {
    const int64_t n_cb = g6_fish_n_cb;
    w.tensor(fmt(TN_A_GEN_WAV_QUANT_FIRST_CB, "weight"), {g6_fish_dim, g6_fish_n_vocab});
    w.tensor(fmt(TN_A_GEN_WAV_QUANT_REST_CB,  "weight"), {g6_fish_dim, 16, n_cb - 1});
    w.tensor(fmt(TN_A_GEN_CODE_EMBD,          "weight"), {n_embd, g6_fish_n_vocab, n_cb});
    w.tensor(fmt(TN_A_GEN_CODE_OUT_EMBD,      "weight"), {n_embd, g6_fish_n_vocab});
}

// windowed transformer layer of the fish codec: 16 heads of 32
static void g6_fish_tfm_layer(mmproj_writer & w, const char * prefix, int il, int64_t dim) {
    const int64_t n_qkv = 16 * 32;
    w.norm(fmt(TN_LN_1, prefix, il, "weight"), dim);
    w.tensor(fmt(TN_ATTN_Q, prefix, il, "weight"), {dim, n_qkv});
    w.tensor(fmt(TN_ATTN_K, prefix, il, "weight"), {dim, n_qkv});
    w.tensor(fmt(TN_ATTN_V, prefix, il, "weight"), {dim, n_qkv});
    w.tensor(fmt(TN_ATTN_OUTPUT, prefix, il, "weight"), {n_qkv, dim});
    w.tensor(fmt(TN_LS_1, prefix, il, "weight"), {dim});
    w.norm(fmt(TN_LN_2, prefix, il, "weight"), dim);
    w.tensor(fmt(TN_FFN_GATE, prefix, il, "weight"), {dim, 2 * dim});
    w.tensor(fmt(TN_FFN_UP,   prefix, il, "weight"), {dim, 2 * dim});
    w.tensor(fmt(TN_FFN_DOWN, prefix, il, "weight"), {2 * dim, dim});
    w.tensor(fmt(TN_LS_2, prefix, il, "weight"), {dim});
}

// DAC residual unit of the voxcpm2 AudioVAE: depthwise dilated conv, then k = 1
static void g6_dac_res(mmproj_writer & w, const std::string & q, int64_t c) {
    w.norm(q + ".snake1.alpha", c);
    w.norm(q + ".snake1.beta", c);
    w.tensor(q + ".conv1.weight", {7, 1, c});
    w.tensor(q + ".conv1.bias", {c});
    w.norm(q + ".snake2.alpha", c);
    w.norm(q + ".snake2.beta", c);
    w.tensor(q + ".conv2.weight", {1, c, c});
    w.tensor(q + ".conv2.bias", {c});
}

// voxcpm2: LocEnc + LocDiT (heads of 128), FSQ, stop head, residual LM (granite, a.gen.res.*), AudioVAE decoder
static void g6_voxcpm2_gen(mmproj_writer & w, const enc_hparams & hp0, bool mixed) {
    const int64_t n_text = hp0.n_proj;
    const int64_t n_lat  = 64; // feat_dim, fixed
    const int64_t hd     = 128;
    enc_hparams hp = hp0;
    hp.n_embd  = 64;
    hp.n_head  = 1;
    hp.n_layer = 1;
    add_gen_audio_kv(w, PROJECTOR_TYPE_VOXCPM2_GEN, hp, mixed);
    const int64_t n_embd = hp.n_embd;
    auto layer = [&](const char * p, int il) {
        w.norm(fmt(TN_LN_1, p, il, "weight"), n_embd);
        w.tensor(fmt(TN_ATTN_Q, p, il, "weight"), {n_embd, hd});
        w.tensor(fmt(TN_ATTN_K, p, il, "weight"), {n_embd, hd});
        w.tensor(fmt(TN_ATTN_V, p, il, "weight"), {n_embd, hd});
        w.tensor(fmt(TN_ATTN_OUTPUT, p, il, "weight"), {hd, n_embd});
        w.norm(fmt(TN_LN_2, p, il, "weight"), n_embd);
        w.tensor(fmt(TN_FFN_GATE, p, il, "weight"), {n_embd, hp.n_ff});
        w.tensor(fmt(TN_FFN_UP,   p, il, "weight"), {n_embd, hp.n_ff});
        w.tensor(fmt(TN_FFN_DOWN, p, il, "weight"), {hp.n_ff, n_embd});
    };
    layer("a.gen.code", 0);
    layer("a.gen.enc", 0);
    w.norm(fmt(TN_LN_POST, "a.gen.code", "weight"), n_embd);
    w.norm("a.gen.rope_factors", hd / 2);
    w.tensor("a.gen.enc.special_token", {n_embd});
    w.tensor("a.gen.enc.in_proj.weight", {n_lat, n_embd});
    w.tensor("a.gen.enc.in_proj.bias", {n_embd});
    w.norm("a.gen.enc.post_ln.weight", n_embd);
    w.tensor("a.gen.enc_to_lm.weight", {n_embd, n_text});
    w.tensor("a.gen.enc_to_lm.bias", {n_text});
    w.tensor("a.gen.dit.in_proj.weight", {n_lat, n_embd});
    w.tensor("a.gen.dit.in_proj.bias", {n_embd});
    w.tensor("a.gen.dit.cond_proj.weight", {n_lat, n_embd});
    w.tensor("a.gen.dit.cond_proj.bias", {n_embd});
    w.tensor("a.gen.dit.out_proj.weight", {n_embd, n_lat});
    w.tensor("a.gen.dit.out_proj.bias", {n_lat});
    w.tensor("a.gen.dit.time_mlp.0.weight", {n_embd, 2 * n_embd});
    w.tensor("a.gen.dit.time_mlp.0.bias", {2 * n_embd});
    w.tensor("a.gen.dit.time_mlp.1.weight", {2 * n_embd, n_embd});
    w.tensor("a.gen.dit.time_mlp.1.bias", {n_embd});
    w.tensor("a.gen.lm_to_dit.weight", {n_text, n_embd});
    w.tensor("a.gen.lm_to_dit.bias", {n_embd});
    w.tensor("a.gen.res_to_dit.weight", {n_text, n_embd});
    w.tensor("a.gen.res_to_dit.bias", {n_embd});
    w.tensor("a.gen.fsq.in.weight", {n_text, 16});
    w.tensor("a.gen.fsq.in.bias", {16});
    w.tensor("a.gen.fsq.out.weight", {16, n_text});
    w.tensor("a.gen.fsq.out.bias", {n_text});
    w.tensor("a.gen.fusion.weight", {2 * n_text, n_text});
    w.tensor("a.gen.fusion.bias", {n_text});
    w.tensor("a.gen.stop_proj.weight", {n_text, 32});
    w.tensor("a.gen.stop_proj.bias", {32});
    w.tensor("a.gen.stop_head.weight", {32, 2});
    // residual LM: libllama names, n_embd = n_text, one head of 128
    for (int il = 0; il < 1; il++) {
        const std::string p = fmt("a.gen.res.blk.%d.", il);
        w.norm(p + "attn_norm.weight", n_text);
        w.tensor(p + "attn_q.weight", {n_text, hd});
        w.tensor(p + "attn_k.weight", {n_text, hd});
        w.tensor(p + "attn_v.weight", {n_text, hd});
        w.tensor(p + "attn_output.weight", {hd, n_text});
        w.norm(p + "ffn_norm.weight", n_text);
        w.tensor(p + "ffn_gate.weight", {n_text, 2 * n_text});
        w.tensor(p + "ffn_up.weight", {n_text, 2 * n_text});
        w.tensor(p + "ffn_down.weight", {2 * n_text, n_text});
    }
    w.norm("a.gen.res.output_norm.weight", n_text);
    // AudioVAE decoder: strides 8, 8, 5, 6 = 1920 samples per latent
    const std::string p = "a.gen.vae";
    const int     strides[4] = { 8, 8, 5, 6 };
    const int64_t ch[5]      = { 32, 16, 16, 8, 8 };
    w.tensor(p + ".conv_in_dw.weight", {7, 1, n_lat});
    w.tensor(p + ".conv_in_dw.bias", {n_lat});
    w.tensor(p + ".conv_in.weight", {1, n_lat, ch[0]});
    w.tensor(p + ".conv_in.bias", {ch[0]});
    for (int b = 0; b < 4; b++) {
        const std::string q = fmt("%s.blk.%d", p.c_str(), b);
        w.norm(q + ".sr_scale", ch[b]);
        w.tensor(q + ".sr_bias", {ch[b]});
        w.norm(q + ".snake.alpha", ch[b]);
        w.norm(q + ".snake.beta", ch[b]);
        w.tensor(q + ".up.weight", {2 * strides[b], ch[b + 1], ch[b]});
        w.tensor(q + ".up.bias", {ch[b + 1]});
        for (int r = 0; r < 3; r++) {
            g6_dac_res(w, fmt("%s.res.%d", q.c_str(), r), ch[b + 1]);
        }
    }
    w.norm(p + ".post_snake.alpha", ch[4]);
    w.norm(p + ".post_snake.beta", ch[4]);
    w.tensor(p + ".conv_out.weight", {7, ch[4], 1});
    w.tensor(p + ".conv_out.bias", {1});
}

static bool g6_voxcpm2_run(mtmd_context * ctx, std::vector<float> & out) {
    auto st = g6_gen_state(ctx);
    if (!st) {
        return false;
    }
    const int n_text  = 128;
    const int n_frame = 64 * 4;
    mtmd_gen_out o{};
    auto step = [&](int32_t code0, int n_rows, const float * x, const std::string & key) {
        std::vector<float> h = g6_normal((size_t) n_rows * n_text, key);
        mtmd_gen_inp inp = mtmd_gen_inp_default(ctx);
        inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
        inp.code0   = code0;
        inp.embd    = h.data();
        inp.feats   = x;
        inp.n_feats = x ? (size_t) n_rows * n_text : 0;
        inp.n_codes = (size_t) n_rows;
        inp.temp    = 0.0f; // no noise
        o = {};
        return mtmd_gen_audio_process(ctx, st.get(), &inp, &o) == 0;
    };
    // prompt: 3 text rows, then 2 audio rows
    std::vector<float> x_prompt = g6_normal(2 * n_text, "voxcpm2.x");
    if (!step(-1, 3, nullptr, "voxcpm2.h0") || !step(-1, 2, x_prompt.data(), "voxcpm2.h1")) {
        return false;
    }
    // frames: the first one from a text row, then the LocEnc row of the previous frame as input row
    std::vector<float> latents;
    std::vector<float> x;
    for (int f = 0; f < 3; f++) {
        if (!step(0, 1, x.empty() ? nullptr : x.data(), fmt("voxcpm2.f%d", f)) || o.n_feats != (size_t) n_frame || !o.embd) {
            return false;
        }
        out.insert(out.end(), o.feats, o.feats + o.n_feats);
        out.insert(out.end(), o.embd, o.embd + n_text);
        latents.insert(latents.end(), o.feats, o.feats + o.n_feats);
        x.assign(o.embd, o.embd + n_text);
    }
    // AudioVAE: 2 frames, then 1, the decoder keeps its state across calls
    for (int i = 0; i < 2; i++) {
        mtmd_gen_inp inp = mtmd_gen_inp_default(ctx);
        inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
        inp.feats   = latents.data() + (i == 0 ? 0 : 2 * n_frame);
        inp.n_feats = (size_t) (i == 0 ? 2 : 1) * n_frame;
        o = {};
        if (mtmd_gen_audio_process(ctx, st.get(), &inp, &o) != 0 || o.n_samples == 0) {
            return false;
        }
        out.insert(out.end(), o.audio, o.audio + o.n_samples);
    }
    return true;
}

static llama_model_ptr make_text_model(uint32_t n_embd, bool mrope, ggml_backend_dev_t dev = nullptr);

// snake VAE decoder (a.gen.vae.*), one block per stride
static void g6_snake_vae(mmproj_writer & w, int64_t n_latent, int64_t n_out, const std::vector<int> & strides) {
    const std::string p = "a.gen.vae";
    const int64_t ch[6] = { 32, 16, 16, 8, 8, 8 };
    const int n_blk = (int) strides.size();
    GGML_ASSERT(n_blk <= 5);
    auto snake = [&](const std::string & q, int64_t c) {
        w.norm(q + ".alpha", c);
        w.norm(q + ".beta", c);
    };
    w.tensor(p + ".conv_in.weight", {7, n_latent, ch[0]});
    w.tensor(p + ".conv_in.bias", {ch[0]});
    for (int b = 0; b < n_blk; b++) {
        const std::string q = fmt("%s.blk.%d", p.c_str(), b);
        snake(q + ".snake", ch[b]);
        w.tensor(q + ".up.weight", {2 * strides[b], ch[b + 1], ch[b]});
        w.tensor(q + ".up.bias", {ch[b + 1]});
        for (int r = 0; r < 3; r++) {
            const std::string rq = fmt("%s.res.%d", q.c_str(), r);
            snake(rq + ".snake1", ch[b + 1]);
            w.tensor(rq + ".conv1.weight", {7, ch[b + 1], ch[b + 1]});
            w.tensor(rq + ".conv1.bias", {ch[b + 1]});
            snake(rq + ".snake2", ch[b + 1]);
            w.tensor(rq + ".conv2.weight", {1, ch[b + 1], ch[b + 1]});
            w.tensor(rq + ".conv2.bias", {ch[b + 1]});
        }
    }
    snake(p + ".post_snake", ch[n_blk]);
    w.tensor(p + ".conv_out.weight", {7, ch[n_blk], n_out});
}

// reverb: 8 code tables and heads, one voice, RVQ table, codec decoder (960 samples per frame)
static void g6_reverb_gen(mmproj_writer & w, const enc_hparams & hp0, bool mixed) {
    const int64_t n_embd = hp0.n_proj;
    const int64_t n_lat  = 16;
    enc_hparams hp = hp0;
    hp.n_embd  = n_embd;
    hp.n_layer = 0;
    add_gen_audio_kv(w, PROJECTOR_TYPE_REVERB_GEN, hp, mixed);
    w.tensor(fmt(TN_A_GEN_CODE_EMBD, "weight"), {n_embd, 1025, 8});
    w.tensor(fmt(TN_A_GEN_CODE_HEAD, "weight"), {n_embd, 1025, 8});
    w.tensor("a.gen.rvq.weight", {n_lat, 8 * 1024});
    w.tensor("a.gen.rvq.bias", {n_lat});
    w.tensor("voice.test", {n_embd, 3});
    w.tensor("voice.test.text", {4}, 1.0f);
    w.tensor("voice.test.speech", {1}, 3.0f);
    g6_snake_vae(w, n_lat, 1, {8, 5, 4, 2, 3});
}

static bool g6_reverb_run(mtmd_context * ctx, std::vector<float> & out) {
    auto st = g6_gen_state(ctx);
    if (!st) {
        return false;
    }
    const size_t n_embd = 128;
    mtmd_gen_out o{};
    auto run = [&](mtmd_gen_process_type type, const std::vector<int32_t> * codes, const std::vector<float> * feats) {
        mtmd_gen_inp inp = mtmd_gen_inp_default(ctx);
        inp.type    = type;
        inp.codes   = codes ? const_cast<int32_t *>(codes->data()) : nullptr;
        inp.n_codes = codes ? codes->size() : 0;
        inp.feats   = feats ? feats->data() : nullptr;
        inp.n_feats = feats ? feats->size() : 0;
        o = {};
        return mtmd_gen_audio_process(ctx, st.get(), &inp, &o) == 0;
    };
    // backbone rows of 3 frames, some codes masked (1024)
    std::vector<int32_t> codes(3 * 8);
    for (size_t i = 0; i < codes.size(); i++) {
        codes[i] = i % 5 == 0 ? 1024 : (int32_t) (i * 37 % 1024);
    }
    if (!run(MTMD_GEN_PROCESS_TYPE_GEN_CODE, &codes, nullptr) || o.n_feats != 3 * n_embd) {
        return false;
    }
    out.insert(out.end(), o.feats, o.feats + o.n_feats);
    // head logits of 3 hidden states
    const std::vector<float> h = g6_normal(3 * n_embd, "reverb.h");
    if (!run(MTMD_GEN_PROCESS_TYPE_GEN_CODE, nullptr, &h) || o.n_feats != 3 * 8 * 1025) {
        return false;
    }
    out.insert(out.end(), o.feats, o.feats + o.n_feats);
    // codec decoder: 5 frames
    std::vector<int32_t> wav_codes(5 * 8);
    for (size_t i = 0; i < wav_codes.size(); i++) {
        wav_codes[i] = (int32_t) (i * 101 % 1024);
    }
    if (!run(MTMD_GEN_PROCESS_TYPE_GEN_WAV, &wav_codes, nullptr) || o.n_samples != 5 * 960) {
        return false;
    }
    out.insert(out.end(), o.audio, o.audio + o.n_samples);
    return true;
}

// backbone keys/values of a few prompt tokens, from a text model with the same KV layout as the stage
static std::vector<uint8_t> g6_backbone_state(uint32_t n_embd, int n_past) {
    llama_model_ptr model = make_text_model(n_embd, false);
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 64;
    cparams.n_batch   = 64;
    cparams.n_threads = 4;
    cparams.no_perf   = true;
    llama_context_ptr lctx(llama_init_from_model(model.get(), cparams));
    if (!lctx) {
        return {};
    }
    llama_batch_ext_ptr batch(llama_batch_ext_init(lctx.get()));
    for (int i = 0; i < n_past; i++) {
        const int32_t   idx = llama_batch_ext_add_token(batch.get(), 0, 1 + 7 * i % 60);
        const llama_pos pos = i;
        if (idx < 0 || !llama_batch_ext_set_pos(batch.get(), idx, &pos)) {
            return {};
        }
    }
    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        return {};
    }
    std::vector<uint8_t> state(llama_state_seq_get_size(lctx.get(), 0));
    state.resize(llama_state_seq_get_data(lctx.get(), state.data(), state.size(), 0));
    return state;
}

// a tensor with given values, for data read on the host (ids, voices)
static void g6_tensor_data(mmproj_writer & w, const std::string & name, const std::vector<int64_t> & ne, const std::vector<float> & data) {
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() + data.size() * sizeof(float),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    ggml_context * ctx = ggml_init(params);
    w.ctxs.emplace_back(ctx);
    int64_t dims[4] = {1, 1, 1, 1};
    for (size_t i = 0; i < ne.size(); i++) {
        dims[i] = ne[i];
    }
    ggml_tensor * t = ggml_new_tensor(ctx, GGML_TYPE_F32, (int) ne.size(), dims);
    GGML_ASSERT((size_t) ggml_nelements(t) == data.size());
    ggml_set_name(t, name.c_str());
    memcpy(t->data, data.data(), ggml_nbytes(t));
    gguf_add_tensor(w.gguf.get(), t);
}

// chatterbox s3gen: flow encoder (512 wide, 8 heads of 64), cfm estimator, hift vocoder, s3 tokenizer (20 heads of 64)
// n_codes: speech tokens; the reference path needs all 3^8 fsq codes
static void g6_chatterbox_gen(mmproj_writer & w, const enc_hparams & hp, int64_t n_codes, int n_s3tok_blk, bool meanflow, bool mixed) {
    add_gen_audio_kv(w, PROJECTOR_TYPE_CHATTERBOX, hp, mixed);
    const int64_t d = 512;
    auto lin = [&](const std::string & p, int64_t n_in, int64_t n_out, bool bias = true) {
        w.tensor(p + ".weight", {n_in, n_out});
        if (bias) {
            w.tensor(p + ".bias", {n_out});
        }
    };
    auto conv = [&](const std::string & p, int64_t k, int64_t n_in, int64_t n_out, bool bias = true) {
        w.tensor(p + ".weight", {k, n_in, n_out});
        if (bias) {
            w.tensor(p + ".bias", {n_out});
        }
    };
    auto norm = [&](const std::string & p, int64_t n) {
        w.norm(p + ".weight", n);
        w.tensor(p + ".bias", {n});
    };
    auto enc_layer = [&](const std::string & p) {
        norm(p + ".norm_mha", d);
        lin(p + ".self_attn.linear_q", d, d);
        lin(p + ".self_attn.linear_k", d, d);
        lin(p + ".self_attn.linear_v", d, d);
        lin(p + ".self_attn.linear_pos", d, d, false);
        w.tensor(p + ".self_attn.pos_bias_u", {64, 8});
        w.tensor(p + ".self_attn.pos_bias_v", {64, 8});
        lin(p + ".self_attn.linear_out", d, d);
        norm(p + ".norm_ff", d);
        lin(p + ".feed_forward.w_1", d, 64);
        lin(p + ".feed_forward.w_2", 64, d);
    };

    // flow encoder
    w.tensor("a.gen.flow.input_embedding.weight", {d, n_codes});
    lin("a.gen.flow.spk_embed_affine_layer", 192, 80);
    lin("a.gen.fenc.embed.out.0", d, d);
    norm("a.gen.fenc.embed.out.1", d);
    conv("a.gen.fenc.pre_lookahead_layer.conv1", 4, d, 32);
    conv("a.gen.fenc.pre_lookahead_layer.conv2", 3, 32, d);
    enc_layer("a.gen.fenc.encoders.0");
    conv("a.gen.fenc.up_layer.conv", 5, d, 32);
    lin("a.gen.fenc.up_embed.out.0", 32, d);
    norm("a.gen.fenc.up_embed.out.1", d);
    enc_layer("a.gen.fenc.up_encoders.0");
    norm("a.gen.fenc.after_norm", d);
    lin("a.gen.flow.encoder_proj", d, 80);

    // cfm estimator: down, mid, up with skip; the input is [noise, mu, spks, cond] = 4 x 80 channels
    const int64_t c  = 64;
    const int64_t td = 64; // time embedding
    lin("a.gen.est.time_mlp.linear_1", 320, 64);
    lin("a.gen.est.time_mlp.linear_2", 64, td);
    if (meanflow) {
        lin("a.gen.est.time_embed_mixer", 2 * td, td, false);
    }
    auto causal = [&](const std::string & p, int64_t n_in) {
        conv(p + ".block.0", 3, n_in, c);
        norm(p + ".block.2", c);
    };
    auto resnet = [&](const std::string & p, int64_t n_in) {
        causal(p + ".block1", n_in);
        causal(p + ".block2", c);
        lin(p + ".mlp.1", td, c);
        conv(p + ".res_conv", 1, n_in, c);
    };
    auto tfm = [&](const std::string & p) {
        norm(p + ".norm1", c);
        lin(p + ".attn1.to_q", c, d, false);
        lin(p + ".attn1.to_k", c, d, false);
        lin(p + ".attn1.to_v", c, d, false);
        lin(p + ".attn1.to_out.0", d, c);
        norm(p + ".norm3", c);
        lin(p + ".ff.net.0.proj", c, 2 * c);
        lin(p + ".ff.net.2", 2 * c, c);
    };
    resnet("a.gen.est.down_blocks.0.0", 320);
    tfm("a.gen.est.down_blocks.0.1.0");
    conv("a.gen.est.down_blocks.0.2", 3, c, c);
    resnet("a.gen.est.mid_blocks.0.0", c);
    tfm("a.gen.est.mid_blocks.0.1.0");
    resnet("a.gen.est.up_blocks.0.0", 2 * c);
    tfm("a.gen.est.up_blocks.0.1.0");
    conv("a.gen.est.up_blocks.0.2", 3, c, c);
    causal("a.gen.est.final_block", c);
    conv("a.gen.est.final_proj", 1, c, 80);

    // hift: upsample x8, x5, x3 (120 stft frames per mel frame), the source stft is downsampled to each stage
    const int64_t ups_k[3]  = { 16, 11, 7 };
    const int64_t down_k[3] = { 30, 6, 1 };
    const int64_t ch[4]     = { 32, 16, 8, 4 };
    auto hres = [&](const std::string & p, int64_t n) {
        for (int j = 0; j < 3; j++) {
            w.norm(fmt("%s.activations1.%d.alpha", p.c_str(), j), n);
            w.norm(fmt("%s.activations2.%d.alpha", p.c_str(), j), n);
            conv(fmt("%s.convs1.%d", p.c_str(), j), 3, n, n);
            conv(fmt("%s.convs2.%d", p.c_str(), j), 3, n, n);
        }
    };
    conv("a.gen.hift.conv_pre", 7, 80, ch[0]);
    for (int i = 0; i < 3; i++) {
        w.tensor(fmt("a.gen.hift.ups.%d.weight", i), {ups_k[i], ch[i + 1], ch[i]});
        w.tensor(fmt("a.gen.hift.ups.%d.bias", i), {ch[i + 1]});
        conv(fmt("a.gen.hift.source_downs.%d", i), down_k[i], 18, ch[i + 1]);
        hres(fmt("a.gen.hift.source_resblocks.%d", i), ch[i + 1]);
        for (int j = 0; j < 3; j++) {
            hres(fmt("a.gen.hift.resblocks.%d", 3 * i + j), ch[i + 1]);
        }
    }
    conv("a.gen.hift.conv_post", 7, ch[3], 18);
    conv("a.gen.hift.f0_predictor.condnet.0", 3, 80, 16);
    conv("a.gen.hift.f0_predictor.condnet.2", 3, 16, 16);
    lin("a.gen.hift.f0_predictor.classifier", 16, 1);
    w.tensor("a.gen.hift.m_source.l_linear.weight", {9});
    w.tensor("a.gen.hift.m_source.l_linear.bias", {1});

    // s3 tokenizer, 1280 wide
    const int64_t ds = 1280;
    conv("a.s3tok.encoder.conv1", 3, 128, 32);
    conv("a.s3tok.encoder.conv2", 3, 32, ds);
    for (int i = 0; i < n_s3tok_blk; i++) {
        const std::string p = fmt("a.s3tok.encoder.blocks.%d", i);
        norm(p + ".attn_ln", ds);
        lin(p + ".attn.query", ds, ds);
        lin(p + ".attn.key", ds, ds, false);
        lin(p + ".attn.value", ds, ds);
        w.tensor(p + ".attn.fsmn_block.weight", {5, 1, ds});
        lin(p + ".attn.out", ds, ds);
        norm(p + ".mlp_ln", ds);
        lin(p + ".mlp.0", ds, 32);
        lin(p + ".mlp.2", 32, ds);
    }
    lin("a.s3tok.quantizer._codebook.project_down", ds, 8);

    // talker speech table, its width is the backbone width
    w.tensor(fmt(TN_A_GEN_CODE_OUT_EMBD, "weight"), {hp.n_proj, n_codes});
}

static bool make_mmproj_g6(projector_type proj, mmproj_writer & w, test_model & tm) {
    enc_hparams hp;
    tm.n_embd_out = hp.n_proj;
    switch (proj) {
        case PROJECTOR_TYPE_ZONOS3_SPKENC:
            {
                enc_hparams ha = hp;
                ha.n_embd  = 192;
                ha.n_layer = 0;
                add_audio_kv(w, proj, ha, 80);
                g6_zonos3_spkenc(w, hp.n_proj);
                tm.audio = true;
            } break;
        case PROJECTOR_TYPE_ZONOS3_GEN:
            {
                // codebook heads + ZAC codec decoder, 5 stages upsampled x2 between them
                static constexpr int64_t n_vocab = 16;    // per codebook, the codec tables have 4096 rows
                static constexpr int64_t n_cb    = 10;
                static constexpr int64_t n_sem   = 16;
                static constexpr int64_t n_lat   = 16;
                static constexpr int64_t d       = 64;    // one head of 64
                hp.n_embd  = hp.n_proj;
                hp.n_layer = 0;
                add_gen_audio_kv(w, proj, hp);
                w.tensor(fmt(TN_A_GEN_CODE_HEAD,     "weight"), {hp.n_proj, n_vocab * n_cb});
                w.tensor(fmt(TN_A_GEN_CODE_OUT_EMBD, "weight"), {hp.n_proj, n_vocab * n_cb});
                auto convnext = [&](const std::string & q, int64_t c) {
                    w.tensor(q + ".dw.weight", {7, c});
                    w.tensor(q + ".dw.bias", {c});
                    w.norm(q + ".norm.weight", c);
                    w.tensor(q + ".norm.bias", {c});
                    w.tensor(q + ".pw1.weight", {c, 2 * c});
                    w.tensor(q + ".pw1.bias", {2 * c});
                    w.tensor(q + ".pw2.weight", {2 * c, c});
                    w.tensor(q + ".pw2.bias", {c});
                };
                const std::string p = "a.gen.wav";
                w.tensor(p + ".sem.table", {n_sem, 4096});
                w.tensor(p + ".sem.bias", {n_sem});
                convnext(p + ".sem.0", n_sem);
                w.tensor(p + ".sem.out.weight", {n_sem, n_lat});
                w.tensor(p + ".sem.out.bias", {n_lat});
                w.tensor(p + ".res.table", {n_lat, 4096 * (n_cb - 1)});
                w.tensor(p + ".res.bias", {n_lat, n_cb - 1});
                int64_t c = n_lat;
                for (int s = 0; s < 5; s++) {
                    const std::string q = fmt("%s.stage.%d", p.c_str(), s);
                    w.tensor(q + ".in.weight", {c, d});
                    const std::string b = q + ".blk.0";
                    w.norm(b + ".norm1.weight", d);
                    w.tensor(b + ".norm1.bias", {d});
                    w.tensor(b + ".qkv.weight", {d, 3 * d});
                    w.tensor(b + ".wo.weight", {d, d});
                    w.norm(b + ".attn_scale", d);
                    w.norm(b + ".norm2.weight", d);
                    w.tensor(b + ".norm2.bias", {d});
                    w.tensor(b + ".ffn1.weight", {d, 2 * d});
                    w.tensor(b + ".ffn2.weight", {2 * d, d});
                    w.norm(b + ".ffn_scale", d);
                    // the last stage has no output projection
                    if (s < 4) {
                        w.tensor(q + ".out.weight", {d, d});
                        c = d / 2;
                    } else {
                        c = d;
                    }
                }
                convnext(p + ".head.0", c);
                w.norm(p + ".head.norm.weight", c);
                w.tensor(p + ".head.norm.bias", {c});
                w.tensor(p + ".head.out.weight", {c, 736 + 2208 + 4});
                w.tensor(p + ".head.out.bias", {736 + 2208 + 4});
                w.tensor(p + ".mixer.weight", {5, 2});
                w.tensor(p + ".resample.weight", {738, 735});
                tm.gen = [](mtmd_context * ctx, std::vector<float> & out) {
                    auto st = g6_gen_state(ctx);
                    if (!st) {
                        return false;
                    }
                    const int n_embd = 128;
                    std::vector<float> h = g6_normal(n_embd, "zonos3.h");
                    for (int step = 0; step < 3; step++) {
                        // codebook logits, then the backbone row of fixed codes (sampled codes could differ across backends)
                        mtmd_gen_inp inp = mtmd_gen_inp_default(ctx);
                        inp.type = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
                        inp.embd = h.data();
                        mtmd_gen_out o{};
                        if (mtmd_gen_audio_process(ctx, st.get(), &inp, &o) != 0 || o.n_feats != (size_t) (n_vocab * n_cb)) {
                            return false;
                        }
                        out.insert(out.end(), o.feats, o.feats + o.n_feats);
                        std::vector<int32_t> codes = g6_codes(n_cb, (int32_t) n_vocab, 100 + step);
                        inp = mtmd_gen_inp_default(ctx);
                        inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
                        inp.codes   = codes.data();
                        inp.n_codes = codes.size();
                        if (mtmd_gen_audio_process(ctx, st.get(), &inp, &o) != 0 || !o.embd) {
                            return false;
                        }
                        out.insert(out.end(), o.embd, o.embd + n_embd);
                        h.assign(o.embd, o.embd + n_embd);
                    }
                    // codec: 4 frames, then 2 frames with residual codes not known yet (-1), then the flush
                    std::vector<int32_t> c1 = g6_codes(4 * n_cb, 4096, 1);
                    std::vector<int32_t> c2 = g6_codes(2 * n_cb, 4096, 2);
                    for (int cb = 5; cb < n_cb; cb++) {
                        c2[n_cb + cb] = -1;
                    }
                    for (auto * codes : { &c1, &c2, (std::vector<int32_t> *) nullptr }) {
                        mtmd_gen_inp inp = mtmd_gen_inp_default(ctx);
                        inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
                        inp.codes   = codes ? codes->data() : nullptr;
                        inp.n_codes = codes ? codes->size() : 0;
                        mtmd_gen_out o{};
                        if (mtmd_gen_audio_process(ctx, st.get(), &inp, &o) != 0) {
                            return false;
                        }
                        out.insert(out.end(), o.audio, o.audio + o.n_samples);
                    }
                    return true;
                };
            } break;
        case PROJECTOR_TYPE_FISH_S2_GEN:
            {
                // fast AR over the backbone width, then the Fish DAC decoder (8 tfm layers, 2 upsample, 4 DAC blocks are fixed)
                const int64_t n_embd = hp.n_proj;
                const int64_t dim    = g6_fish_dim;
                hp.n_embd = n_embd;
                add_gen_audio_kv(w, proj, hp);
                add_vit(w, "a.gen.code", hp.n_layer, n_embd, hp.n_ff, [] {
                    vit_opts o;
                    o.ln_bias  = false;
                    o.qkv_bias = false;
                    o.o_bias   = false;
                    o.ffn_gate = true;
                    o.ffn_bias = false;
                    o.post_ln  = false;
                    return o;
                }());
                w.tensor(fmt(TN_A_GEN_CODE_TOK_EMBD, "weight"), {n_embd, g6_fish_n_vocab});
                w.tensor(fmt(TN_A_GEN_CODE_HEAD,     "weight"), {n_embd, g6_fish_n_vocab});
                w.norm(fmt(TN_A_GEN_CODE_NORM, "weight"), n_embd);
                g6_fish_tables(w, n_embd);
                for (int il = 0; il < 8; il++) {
                    g6_fish_tfm_layer(w, "a.gen.wav.tfm", il, dim);
                }
                w.norm(fmt(TN_A_GEN_WAV_TFM_OUT_NORM, "weight"), dim);
                for (int il = 0; il < 2; il++) {
                    w.tensor(fmt(TN_A_GEN_WAV_UP_CONV,   il, "weight"), {2, dim, dim});
                    w.tensor(fmt(TN_A_GEN_WAV_UP_CONV,   il, "bias"),   {dim});
                    w.tensor(fmt(TN_A_GEN_WAV_UP_DWCONV, il, "weight"), {7, 1, dim});
                    w.tensor(fmt(TN_A_GEN_WAV_UP_DWCONV, il, "bias"),   {dim});
                    w.norm(fmt(TN_A_GEN_WAV_UP_NORM, il, "weight"), dim);
                    w.tensor(fmt(TN_A_GEN_WAV_UP_NORM,   il, "bias"),   {dim});
                    w.tensor(fmt(TN_A_GEN_WAV_UP_PW1,    il, "weight"), {dim, 2 * dim});
                    w.tensor(fmt(TN_A_GEN_WAV_UP_PW1,    il, "bias"),   {2 * dim});
                    w.tensor(fmt(TN_A_GEN_WAV_UP_PW2,    il, "weight"), {2 * dim, dim});
                    w.tensor(fmt(TN_A_GEN_WAV_UP_PW2,    il, "bias"),   {dim});
                    w.tensor(fmt(TN_A_GEN_WAV_UP_GAMMA,  il), {dim});
                }
                // DAC: strides 8, 8, 4, 2 (x4 upsample before), 2048 samples per frame
                const int     strides[4] = { 8, 8, 4, 2 };
                const int64_t ch[5]      = { 32, 16, 16, 8, 8 };
                w.tensor(fmt(TN_A_GEN_WAV_DAC_ENTRY, "weight"), {7, dim, ch[0]});
                w.tensor(fmt(TN_A_GEN_WAV_DAC_ENTRY, "bias"),   {ch[0]});
                for (int il = 0; il < 4; il++) {
                    const int64_t c = ch[il + 1];
                    w.norm(fmt(TN_A_GEN_WAV_DAC_SNAKE, il, "alpha"), ch[il]);
                    w.norm(fmt(TN_A_GEN_WAV_DAC_SNAKE, il, "beta"),  ch[il]);
                    w.tensor(fmt(TN_A_GEN_WAV_DAC_CONV, il, "weight"), {2 * strides[il], c, ch[il]});
                    w.tensor(fmt(TN_A_GEN_WAV_DAC_CONV, il, "bias"),   {c});
                    for (int ir = 0; ir < 3; ir++) {
                        w.norm(fmt(TN_A_GEN_WAV_DAC_RES_ACT1, il, ir, "alpha"), c);
                        w.norm(fmt(TN_A_GEN_WAV_DAC_RES_ACT1, il, ir, "beta"),  c);
                        w.tensor(fmt(TN_A_GEN_WAV_DAC_RES_CONV1, il, ir, "weight"), {7, c, c});
                        w.tensor(fmt(TN_A_GEN_WAV_DAC_RES_CONV1, il, ir, "bias"),   {c});
                        w.norm(fmt(TN_A_GEN_WAV_DAC_RES_ACT2, il, ir, "alpha"), c);
                        w.norm(fmt(TN_A_GEN_WAV_DAC_RES_ACT2, il, ir, "beta"),  c);
                        w.tensor(fmt(TN_A_GEN_WAV_DAC_RES_CONV2, il, ir, "weight"), {1, c, c});
                        w.tensor(fmt(TN_A_GEN_WAV_DAC_RES_CONV2, il, ir, "bias"),   {c});
                    }
                }
                w.norm(fmt(TN_A_GEN_WAV_DAC_POST_SNAKE, "alpha"), ch[4]);
                w.norm(fmt(TN_A_GEN_WAV_DAC_POST_SNAKE, "beta"),  ch[4]);
                w.tensor(fmt(TN_A_GEN_WAV_DAC_POST_CONV, "weight"), {7, ch[4], 1});
                w.tensor(fmt(TN_A_GEN_WAV_DAC_POST_CONV, "bias"),   {1});
                tm.gen = [](mtmd_context * ctx, std::vector<float> & out) {
                    auto st = g6_gen_state(ctx);
                    if (!st) {
                        return false;
                    }
                    const int n_embd = 128;
                    const int n_cb   = (int) g6_fish_n_cb;
                    std::vector<float> h = g6_normal(n_embd, "fish_s2.h");
                    for (int step = 0; step < 3; step++) {
                        // greedy fast AR: codes of the frame and the next backbone input
                        mtmd_gen_inp inp = mtmd_gen_inp_default(ctx);
                        inp.type  = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
                        inp.code0 = 3 + 5 * step;
                        inp.embd  = h.data();
                        mtmd_gen_out o{};
                        if (mtmd_gen_audio_process(ctx, st.get(), &inp, &o) != 0 || o.n_codes != (size_t) n_cb || !o.embd) {
                            return false;
                        }
                        out.insert(out.end(), o.embd, o.embd + n_embd);
                        h = g6_normal(n_embd, fmt("fish_s2.h%d", step));
                    }
                    // codec: 3 frames then 2 more, the decoder keeps its state across calls
                    for (int n_frames : { 3, 2 }) {
                        std::vector<int32_t> codes = g6_codes((size_t) n_frames * n_cb, (int32_t) g6_fish_n_vocab, n_frames);
                        mtmd_gen_inp inp = mtmd_gen_inp_default(ctx);
                        inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
                        inp.codes   = codes.data();
                        inp.n_codes = codes.size();
                        mtmd_gen_out o{};
                        if (mtmd_gen_audio_process(ctx, st.get(), &inp, &o) != 0 || o.n_samples == 0) {
                            return false;
                        }
                        out.insert(out.end(), o.audio, o.audio + o.n_samples);
                    }
                    return true;
                };
            } break;
        case PROJECTOR_TYPE_FISH_S2_SPKENC:
            {
                // Fish DAC encoder (4 blocks, 4 tfm layers) + quantizer (2 downsample blocks, 8 tfm layers) + VQ
                // convs are taps-major [stride * IC, OC, n_tap]
                const int64_t dim = g6_fish_dim;
                enc_hparams ha = hp;
                ha.n_embd  = dim;
                ha.n_layer = 12;
                add_audio_kv(w, proj, ha, 1);
                const int     strides[4] = { 2, 4, 8, 8 };
                const int64_t ch[5]      = { 4, 8, 16, 32, dim };
                w.tensor(fmt(TN_A_CODEC_ENC_ENTRY, "weight"), {1, ch[0], 7});
                w.tensor(fmt(TN_A_CODEC_ENC_ENTRY, "bias"),   {ch[0]});
                for (int il = 0; il < 4; il++) {
                    const int64_t c = ch[il];
                    for (int ir = 0; ir < 3; ir++) {
                        w.norm(fmt(TN_A_CODEC_ENC_RES_ACT1, il, ir, "alpha"), c);
                        w.norm(fmt(TN_A_CODEC_ENC_RES_ACT1, il, ir, "beta"),  c);
                        w.tensor(fmt(TN_A_CODEC_ENC_RES_CONV1, il, ir, "weight"), {c, c, 7});
                        w.tensor(fmt(TN_A_CODEC_ENC_RES_CONV1, il, ir, "bias"),   {c});
                        w.norm(fmt(TN_A_CODEC_ENC_RES_ACT2, il, ir, "alpha"), c);
                        w.norm(fmt(TN_A_CODEC_ENC_RES_ACT2, il, ir, "beta"),  c);
                        w.tensor(fmt(TN_A_CODEC_ENC_RES_CONV2, il, ir, "weight"), {c, c, 1});
                        w.tensor(fmt(TN_A_CODEC_ENC_RES_CONV2, il, ir, "bias"),   {c});
                    }
                    w.norm(fmt(TN_A_CODEC_ENC_SNAKE, il, "alpha"), c);
                    w.norm(fmt(TN_A_CODEC_ENC_SNAKE, il, "beta"),  c);
                    // kernel 2 * stride: 2 taps
                    w.tensor(fmt(TN_A_CODEC_ENC_CONV, il, "weight"), {strides[il] * c, ch[il + 1], 2});
                    w.tensor(fmt(TN_A_CODEC_ENC_CONV, il, "bias"),   {ch[il + 1]});
                }
                for (int il = 0; il < 12; il++) {
                    g6_fish_tfm_layer(w, "a", il, dim);
                }
                w.norm(fmt(TN_LN_POST, "a", "weight"), dim);
                w.norm(fmt(TN_A_CODEC_ENC_POST_SNAKE, "alpha"), dim);
                w.norm(fmt(TN_A_CODEC_ENC_POST_SNAKE, "beta"),  dim);
                w.tensor(fmt(TN_A_CODEC_ENC_POST_CONV, "weight"), {dim, dim, 1});
                w.tensor(fmt(TN_A_CODEC_ENC_POST_CONV, "bias"),   {dim});
                for (int il = 0; il < 2; il++) {
                    w.tensor(fmt(TN_A_CODEC_DOWN_CONV,   il, "weight"), {2 * dim, dim, 1});
                    w.tensor(fmt(TN_A_CODEC_DOWN_CONV,   il, "bias"),   {dim});
                    w.tensor(fmt(TN_A_CODEC_DOWN_DWCONV, il, "weight"), {dim, 7});
                    w.tensor(fmt(TN_A_CODEC_DOWN_DWCONV, il, "bias"),   {dim});
                    w.norm(fmt(TN_A_CODEC_DOWN_NORM, il, "weight"), dim);
                    w.tensor(fmt(TN_A_CODEC_DOWN_NORM,   il, "bias"),   {dim});
                    w.tensor(fmt(TN_A_CODEC_DOWN_PW1,    il, "weight"), {dim, 2 * dim});
                    w.tensor(fmt(TN_A_CODEC_DOWN_PW1,    il, "bias"),   {2 * dim});
                    w.tensor(fmt(TN_A_CODEC_DOWN_PW2,    il, "weight"), {2 * dim, dim});
                    w.tensor(fmt(TN_A_CODEC_DOWN_PW2,    il, "bias"),   {dim});
                    w.tensor(fmt(TN_A_CODEC_DOWN_GAMMA,  il), {dim});
                }
                w.norm(fmt(TN_A_CODEC_PRE_NORM, "weight"), dim);
                const int64_t n_vq = 8;
                w.tensor(fmt(TN_A_CODEC_VQ_FIRST_IN, "weight"), {dim, n_vq});
                w.tensor(fmt(TN_A_CODEC_VQ_FIRST_IN, "bias"),   {n_vq});
                w.tensor(fmt(TN_A_CODEC_VQ_FIRST_CB, "weight"), {n_vq, g6_fish_n_vocab});
                w.tensor(fmt(TN_A_CODEC_VQ_REST_IN,  "weight"), {dim, n_vq, g6_fish_n_cb - 1});
                w.tensor(fmt(TN_A_CODEC_VQ_REST_IN,  "bias"),   {n_vq, g6_fish_n_cb - 1});
                w.tensor(fmt(TN_A_CODEC_VQ_REST_CB,  "weight"), {n_vq, 16, g6_fish_n_cb - 1});
                g6_fish_tables(w, hp.n_proj);
                tm.audio = true;
                tm.todo  = "Metal vs CPU: residual VQ codes flip on the 30 s and 45 s clips (NMSE 8.6e-3 and 1.4e-2), the 1 s clip matches; see the fast-math sin TODO in fish-s2-spkenc.cpp";
            } break;
        case PROJECTOR_TYPE_VOXCPM2_GEN:
            {
                g6_voxcpm2_gen(w, hp, false);
                tm.gen  = g6_voxcpm2_run;
            } break;
        case PROJECTOR_TYPE_VOXCPM2_SPKENC:
            {
                // AudioVAE encoder, the reference rows come from LocEnc of the gen model
                g6_voxcpm2_gen(w, hp, true);
                enc_hparams ha = hp;
                ha.n_layer = 0;
                add_audio_kv(w, proj, ha, 1, true);
                const std::string p = "a.vae.enc";
                const int     strides[4] = { 2, 5, 8, 8 };
                const int64_t ch[5]      = { 4, 8, 8, 16, 16 };
                w.tensor(p + ".conv_in.weight", {7, 1, ch[0]});
                w.tensor(p + ".conv_in.bias", {ch[0]});
                for (int b = 0; b < 4; b++) {
                    const std::string q = fmt("%s.blk.%d", p.c_str(), b);
                    for (int r = 0; r < 3; r++) {
                        g6_dac_res(w, fmt("%s.res.%d", q.c_str(), r), ch[b]);
                    }
                    w.norm(q + ".snake.alpha", ch[b]);
                    w.norm(q + ".snake.beta", ch[b]);
                    w.tensor(q + ".down.weight", {2 * strides[b], ch[b], ch[b + 1]});
                    w.tensor(q + ".down.bias", {ch[b + 1]});
                }
                w.tensor(p + ".fc_mu.weight", {3, ch[4], 64});
                w.tensor(p + ".fc_mu.bias", {64});
                tm.audio = true;
            } break;
        case PROJECTOR_TYPE_REVERB_GEN:
            {
                g6_reverb_gen(w, hp, false);
                tm.gen = g6_reverb_run;
            } break;
        case PROJECTOR_TYPE_REVERB_SPKENC:
            {
                // Higgs Audio v2 codec encoder: DAC encoder, HuBERT (1 layer), semantic encoder, RVQ
                // convs are taps-major [IC, OC, K]
                g6_reverb_gen(w, hp, true);
                enc_hparams ha = hp;
                ha.n_embd  = 64;
                ha.n_layer = 1;
                add_audio_kv(w, proj, ha, 1, true);
                const int64_t dim = ha.n_embd;
                auto snake = [&](const std::string & q, int64_t c) {
                    w.norm(q + ".alpha", c);
                    w.norm(q + ".beta", c);
                };
                const std::string p = "a.vae.enc";
                const int     strides[5] = { 8, 5, 4, 2, 3 };
                const int64_t ch[6]      = { 4, 8, 8, 8, 8, 8 };
                const int64_t n_acoustic = 16;
                w.tensor(p + ".conv_in.weight", {1, ch[0], 7});
                w.tensor(p + ".conv_in.bias", {ch[0]});
                for (int b = 0; b < 5; b++) {
                    const std::string q = fmt("%s.blk.%d", p.c_str(), b);
                    for (int r = 0; r < 3; r++) {
                        const std::string rq = fmt("%s.res.%d", q.c_str(), r);
                        snake(rq + ".snake1", ch[b]);
                        w.tensor(rq + ".conv1.weight", {ch[b], ch[b], 7});
                        w.tensor(rq + ".conv1.bias", {ch[b]});
                        snake(rq + ".snake2", ch[b]);
                        w.tensor(rq + ".conv2.weight", {ch[b], ch[b], 1});
                        w.tensor(rq + ".conv2.bias", {ch[b]});
                    }
                    snake(q + ".snake", ch[b]);
                    w.tensor(q + ".down.weight", {ch[b], ch[b + 1], 2 * strides[b]});
                    w.tensor(q + ".down.bias", {ch[b + 1]});
                }
                snake(p + ".post_snake", ch[5]);
                w.tensor(p + ".conv_out.weight", {ch[5], n_acoustic, 3});
                w.tensor(p + ".conv_out.bias", {n_acoustic});

                // HuBERT: the real kernels and strides, a grouped positional conv of 4 groups
                const int64_t n_fe = 32;
                const int     fe_k[7] = { 10, 3, 3, 3, 3, 2, 2 };
                w.tensor("a.hub.resample.weight", {1, 2, 23});
                for (int i = 0; i < 7; i++) {
                    w.tensor(fmt("a.hub.fe.%d.weight", i), {i == 0 ? 1 : n_fe, n_fe, fe_k[i]});
                }
                w.norm("a.hub.fe.0.norm.weight", n_fe);
                w.tensor("a.hub.fe.0.norm.bias", {n_fe});
                w.norm("a.hub.fp.norm.weight", n_fe);
                w.tensor("a.hub.fp.norm.bias", {n_fe});
                w.tensor("a.hub.fp.proj.weight", {n_fe, dim});
                w.tensor("a.hub.fp.proj.bias", {dim});
                w.tensor("a.hub.pos_conv.weight", {dim / 4, dim / 4, 4, 8});
                w.tensor("a.hub.pos_conv.bias", {dim});
                w.norm("a.hub.norm.weight", dim);
                w.tensor("a.hub.norm.bias", {dim});
                for (const char * t : { TN_ATTN_Q, TN_ATTN_K, TN_ATTN_V, TN_ATTN_OUTPUT }) {
                    w.tensor(fmt(t, "a", 0, "weight"), {dim, dim});
                    w.tensor(fmt(t, "a", 0, "bias"), {dim});
                }
                for (const char * t : { TN_LN_1, TN_LN_2 }) {
                    w.norm(fmt(t, "a", 0, "weight"), dim);
                    w.tensor(fmt(t, "a", 0, "bias"), {dim});
                }
                w.tensor(fmt(TN_FFN_UP, "a", 0, "weight"), {dim, ha.n_ff});
                w.tensor(fmt(TN_FFN_UP, "a", 0, "bias"), {ha.n_ff});
                w.tensor(fmt(TN_FFN_DOWN, "a", 0, "weight"), {ha.n_ff, dim});
                w.tensor(fmt(TN_FFN_DOWN, "a", 0, "bias"), {dim});

                // semantic encoder: one block, one residual unit
                w.tensor("a.sem.conv_in.weight", {dim, dim, 3});
                w.tensor("a.sem.blk.0.res.0.conv1.weight", {dim, dim, 3});
                w.tensor("a.sem.blk.0.res.0.conv2.weight", {dim, dim, 1});
                w.tensor("a.sem.blk.0.conv.weight", {dim, dim, 3});
                w.tensor("a.sem.blk.0.conv.bias", {dim});

                const int64_t n_lat = 32;
                w.tensor("a.fc.weight", {n_acoustic + dim, n_lat});
                w.tensor("a.fc.bias", {n_lat});
                for (int c = 0; c < 8; c++) {
                    w.tensor(fmt("a.rvq.%d.in.weight", c), {n_lat, 8});
                    w.tensor(fmt("a.rvq.%d.in.bias", c), {8});
                    w.tensor(fmt("a.rvq.%d.codebook", c), {8, 1024});
                    w.tensor(fmt("a.rvq.%d.out", c), {n_lat, 1024});
                }
                tm.audio = true;
            } break;
        case PROJECTOR_TYPE_YUE2_GEN:
            {
                // latent projections + time embedder around the NAR (qwen3 layers, a.gen.nar.*), then the VAE
                // the NAR reads the backbone keys/values: same layer count and KV rows as the text model (1 layer, 2 heads)
                const int64_t n_embd = hp.n_proj;
                const int64_t n_lat  = 64;
                const int64_t d_head = n_embd / hp.n_head;
                hp.n_embd  = n_embd;
                hp.n_layer = 1;
                add_gen_audio_kv(w, proj, hp);
                w.tensor("a.gen.nar.inp.weight", {n_lat, n_embd});
                w.tensor("a.gen.nar.inp.bias", {n_embd});
                w.tensor("a.gen.nar.out.weight", {n_embd, n_lat});
                w.tensor("a.gen.nar.out.bias", {n_lat});
                w.tensor("a.gen.nar.time.0.weight", {256, n_embd});
                w.tensor("a.gen.nar.time.0.bias", {n_embd});
                w.tensor("a.gen.nar.time.2.weight", {n_embd, n_embd});
                w.tensor("a.gen.nar.time.2.bias", {n_embd});
                for (int il = 0; il < (int) hp.n_layer; il++) {
                    const std::string p = fmt("a.gen.nar.blk.%d.", il);
                    w.norm(p + "attn_norm.weight", n_embd);
                    w.tensor(p + "attn_q.weight", {n_embd, n_embd});
                    w.tensor(p + "attn_k.weight", {n_embd, n_embd});
                    w.tensor(p + "attn_v.weight", {n_embd, n_embd});
                    w.tensor(p + "attn_output.weight", {n_embd, n_embd});
                    w.norm(p + "attn_q_norm.weight", d_head);
                    w.norm(p + "attn_k_norm.weight", d_head);
                    w.norm(p + "ffn_norm.weight", n_embd);
                    w.tensor(p + "ffn_gate.weight", {n_embd, hp.n_ff});
                    w.tensor(p + "ffn_up.weight", {n_embd, hp.n_ff});
                    w.tensor(p + "ffn_down.weight", {hp.n_ff, n_embd});
                }
                w.norm("a.gen.nar.output_norm.weight", n_embd);
                // 1920 samples per latent
                g6_snake_vae(w, n_lat, 2, {8, 8, 5, 6});
                tm.gen = [](mtmd_context * ctx, std::vector<float> & out) {
                    auto st = g6_gen_state(ctx);
                    const int n_past = 6;
                    const std::vector<uint8_t> state = g6_backbone_state(128, n_past);
                    if (!st || state.empty()) {
                        return false;
                    }
                    // flow matching of 4 frames on the backbone keys/values, the noise comes from the seeded state
                    mtmd_gen_inp inp = mtmd_gen_inp_default(ctx);
                    inp.type                = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
                    inp.n_codes             = 4;
                    inp.backbone_state      = state.data();
                    inp.backbone_state_size = state.size();
                    inp.backbone_n_past     = n_past;
                    inp.n_steps             = 4;
                    mtmd_gen_out o{};
                    if (mtmd_gen_audio_process(ctx, st.get(), &inp, &o) != 0 || o.n_feats != 4 * 64) {
                        return false;
                    }
                    out.insert(out.end(), o.feats, o.feats + o.n_feats);
                    const std::vector<float> latents(o.feats, o.feats + o.n_feats);
                    inp = mtmd_gen_inp_default(ctx);
                    inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
                    inp.feats   = latents.data();
                    inp.n_feats = latents.size();
                    if (mtmd_gen_audio_process(ctx, st.get(), &inp, &o) != 0 || o.n_samples == 0) {
                        return false;
                    }
                    out.insert(out.end(), o.audio, o.audio + o.n_samples);
                    return true;
                };
            } break;
        case PROJECTOR_TYPE_MINIMAX_MUSIC3_GEN:
            {
                // depth decoder (generic a.gen.code layers), condition encoder, DiT (heads of 64), DAC vocoder per channel
                const int64_t n_embd = hp.n_proj;
                const int64_t n_cb   = 3;   // residual codebooks
                const int64_t n_voc  = 16;
                const int64_t n_cond = 32;
                const int64_t n_in   = 2 * 128 + n_cond; // [latent, zeros, condition]
                const int64_t n_dit  = 64;
                hp.n_embd  = n_embd;
                hp.n_layer = 1;
                add_gen_audio_kv(w, proj, hp);
                vit_opts o;
                o.ln_bias  = false;
                o.qkv_bias = false;
                o.o_bias   = false;
                o.ffn_gate = true;
                o.ffn_bias = false;
                add_vit(w, "a.gen.code", hp.n_layer, n_embd, hp.n_ff, o);
                w.tensor(fmt(TN_POS_EMBD, "a.gen.code"), {n_embd, n_cb + 1});
                w.tensor(fmt(TN_A_GEN_CODE_PROJ_IN,  "weight"), {n_embd, n_embd});
                w.tensor(fmt(TN_A_GEN_CODE_EMBD,     "weight"), {n_embd, n_voc, n_cb});
                w.tensor(fmt(TN_A_GEN_CODE_HEAD,     "weight"), {n_embd, n_voc, n_cb});
                w.tensor(fmt(TN_A_GEN_CODE_OUT_EMBD, "weight"), {n_embd, n_voc});
                w.tensor("a.gen.cond.layer_w", {n_cb + 1});
                w.tensor("a.gen.cond.proj.weight", {3, n_embd, n_cond});
                w.tensor("a.gen.cond.proj.bias", {n_cond});
                w.tensor("a.gen.flow.time_freq", {16});
                w.tensor("a.gen.flow.time_in.weight", {32, 64});
                w.tensor("a.gen.flow.time_in.bias", {64});
                w.tensor("a.gen.flow.time_out.weight", {64, n_dit});
                w.tensor("a.gen.flow.time_out.bias", {n_dit});
                w.tensor("a.gen.flow.pre.weight", {n_in, n_in});
                w.tensor("a.gen.flow.proj_in.weight", {n_in, n_dit});
                w.tensor("a.gen.flow.proj_out.weight", {n_dit, 128});
                w.tensor("a.gen.flow.post.weight", {128, 128});
                add_vit(w, "a.gen.flow", 1, n_dit, 2 * n_dit, [] {
                    vit_opts o;
                    o.ln_bias  = true;
                    o.qkv_bias = false;
                    o.o_bias   = false;
                    o.ffn_gate = true;
                    o.ffn_bias = true;
                    o.post_ln  = false;
                    return o;
                }());
                // each channel is a mono stream of 64 latents, 512 samples per latent
                g6_snake_vae(w, 64, 1, {8, 8, 8});
                tm.gen = [](mtmd_context * ctx, std::vector<float> & out) {
                    auto st = g6_gen_state(ctx);
                    if (!st) {
                        return false;
                    }
                    const int n_embd = 128;
                    // depth decoder with guidance (cond and uncond rows), greedy
                    std::vector<float> cond_rows;
                    for (int f = 0; f < 5; f++) {
                        std::vector<float> rows = g6_normal(2 * n_embd, fmt("music3.h%d", f));
                        mtmd_gen_inp inp = mtmd_gen_inp_default(ctx);
                        inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
                        inp.code0   = 1 + 3 * f;
                        inp.feats   = rows.data();
                        inp.n_feats = rows.size();
                        inp.temp    = 0.0f;
                        mtmd_gen_out o{};
                        if (mtmd_gen_audio_process(ctx, st.get(), &inp, &o) != 0 || o.n_feats != (size_t) n_embd || !o.embd) {
                            return false;
                        }
                        out.insert(out.end(), o.embd, o.embd + n_embd);
                        out.insert(out.end(), o.feats, o.feats + o.n_feats);
                        cond_rows.insert(cond_rows.end(), o.feats, o.feats + o.n_feats);
                    }
                    // two windows of flow matching + vocoder, the noise comes from the seeded state
                    for (int n_rows : { 3, 5 }) {
                        mtmd_gen_inp inp = mtmd_gen_inp_default(ctx);
                        inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
                        inp.feats   = cond_rows.data();
                        inp.n_feats = (size_t) n_rows * n_embd;
                        inp.n_steps = 4;
                        mtmd_gen_out o{};
                        if (mtmd_gen_audio_process(ctx, st.get(), &inp, &o) != 0 || o.n_samples == 0) {
                            return false;
                        }
                        out.insert(out.end(), o.audio, o.audio + o.n_samples);
                    }
                    return true;
                };
            } break;
        case PROJECTOR_TYPE_CHATTERBOX:
            {
                // flow decoder + vocoder from a predefined voice, the meanflow variant (2 steps, time embed mixer)
                static constexpr int64_t n_codes = 64;
                static constexpr int     n_tok   = 4;
                g6_chatterbox_gen(w, hp, n_codes, 0, true, false);
                std::vector<int32_t> ids = g6_codes(n_tok, (int32_t) n_codes, 7);
                g6_tensor_data(w, "voice.v0", {hp.n_proj, 2}, g6_normal(2 * hp.n_proj, "cbx.voice.rows"));
                g6_tensor_data(w, "voice.v0.ref_tokens", {n_tok}, std::vector<float>(ids.begin(), ids.end()));
                g6_tensor_data(w, "voice.v0.ref_feat", {80, 2 * n_tok}, g6_normal(80 * 2 * n_tok, "cbx.voice.feat"));
                g6_tensor_data(w, "voice.v0.ref_spk", {192}, g6_normal(192, "cbx.voice.spk"));
                tm.gen = [](mtmd_context * ctx, std::vector<float> & out) {
                    auto st = g6_gen_state(ctx);
                    mtmd::bitmap voice(mtmd_gen_audio_get_voice(ctx, "v0"));
                    if (!st || !voice.ptr) {
                        return false;
                    }
                    // the voice encode gives the talker rows, set_ref keeps the flow decoder reference
                    mtmd::input_chunks chunks(mtmd_input_chunks_init());
                    const std::string text = mtmd_default_marker();
                    mtmd_input_text txt = { text.c_str(), text.size(), false, true };
                    const mtmd_bitmap * bmp = voice.ptr.get();
                    if (mtmd_tokenize(ctx, chunks.ptr.get(), &txt, &bmp, 1) != 0) {
                        return false;
                    }
                    for (size_t i = 0; i < chunks.size(); i++) {
                        if (mtmd_input_chunk_get_type(chunks[i]) == MTMD_INPUT_CHUNK_TYPE_AUDIO && mtmd_encode_chunk(ctx, chunks[i]) != 0) {
                            return false;
                        }
                    }
                    if (mtmd_gen_state_set_ref(ctx, st.get()) != 0) {
                        return false;
                    }
                    for (int n : { 4, 3 }) {
                        std::vector<int32_t> codes = g6_codes(n, (int32_t) n_codes, 10 + n);
                        mtmd_gen_inp inp = mtmd_gen_inp_default(ctx);
                        inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
                        inp.codes   = codes.data();
                        inp.n_codes = codes.size();
                        mtmd_gen_out o{};
                        if (mtmd_gen_audio_process(ctx, st.get(), &inp, &o) != 0 || o.n_samples == 0) {
                            return false;
                        }
                        out.insert(out.end(), o.audio, o.audio + o.n_samples);
                    }
                    return true;
                };
            } break;
        case PROJECTOR_TYPE_CHATTERBOX_SPKENC:
            {
                // CAMPPlus x-vector (a.spk.*), voice encoder lstm (a.ve.*, host) and speaker projection (a.cenc.*, host)
                // the reference also runs the s3 tokenizer of the gen model, the classic cfm variant is used here
                g6_chatterbox_gen(w, hp, 6561, 1, false, true);
                enc_hparams ha = hp;
                ha.n_layer = 0;
                add_audio_kv(w, proj, ha, 80, true);
                auto bn = [&](const std::string & p, int64_t n) {
                    w.tensor(p + ".running_mean", {n});
                    w.norm(p + ".running_var", n);
                    w.norm(p + ".weight", n);
                    w.tensor(p + ".bias", {n});
                };
                auto res2d = [&](const std::string & p, bool shortcut) {
                    w.tensor(p + ".conv1.weight", {3, 3, 32, 32});
                    bn(p + ".bn1", 32);
                    w.tensor(p + ".conv2.weight", {3, 3, 32, 32});
                    bn(p + ".bn2", 32);
                    if (shortcut) {
                        w.tensor(p + ".shortcut.0.weight", {1, 1, 32, 32});
                        bn(p + ".shortcut.1", 32);
                    }
                };
                // fcm front: 32 channels, the frequency axis 80 -> 10 gives 320 rows
                w.tensor("a.spk.head.conv1.weight", {3, 3, 1, 32});
                bn("a.spk.head.bn1", 32);
                res2d("a.spk.head.layer1.0", true);
                res2d("a.spk.head.layer1.1", false);
                res2d("a.spk.head.layer2.0", true);
                res2d("a.spk.head.layer2.1", false);
                w.tensor("a.spk.head.conv2.weight", {3, 3, 32, 32});
                bn("a.spk.head.bn2", 32);
                w.tensor("a.spk.xvector.tdnn.linear.weight", {5, 320, 128});
                bn("a.spk.xvector.tdnn.nonlinear.batchnorm", 128);
                // one cam layer per block (growth 32), the last transit gives the 512 channels of the stats pooling
                const int64_t transit_out[3] = { 128, 128, 512 };
                int64_t n_ch = 128;
                for (int b = 1; b <= 3; b++) {
                    const std::string p = fmt("a.spk.xvector.block%d.tdnnd1", b);
                    bn(p + ".nonlinear1.batchnorm", n_ch);
                    w.tensor(p + ".linear1.weight", {1, n_ch, 64});
                    bn(p + ".nonlinear2.batchnorm", 64);
                    w.tensor(p + ".cam_layer.linear_local.weight", {3, 64, 32});
                    w.tensor(p + ".cam_layer.linear1.weight", {1, 64, 32});
                    w.tensor(p + ".cam_layer.linear1.bias", {32});
                    w.tensor(p + ".cam_layer.linear2.weight", {1, 32, 32});
                    w.tensor(p + ".cam_layer.linear2.bias", {32});
                    const std::string t = fmt("a.spk.xvector.transit%d", b);
                    bn(t + ".nonlinear.batchnorm", n_ch + 32);
                    w.tensor(t + ".linear.weight", {1, n_ch + 32, transit_out[b - 1]});
                    n_ch = transit_out[b - 1];
                }
                bn("a.spk.xvector.out_nonlinear.batchnorm", 512);
                w.tensor("a.spk.xvector.dense.linear.weight", {1, 1024, 192});
                bn("a.spk.xvector.dense.nonlinear.batchnorm", 192);
                // voice encoder: 3-layer lstm (40 mel, 256 hidden)
                for (int l = 0; l < 3; l++) {
                    w.tensor(fmt("a.ve.lstm.weight_ih_l%d", l), {l == 0 ? 40 : 256, 1024});
                    w.tensor(fmt("a.ve.lstm.weight_hh_l%d", l), {256, 1024});
                    w.tensor(fmt("a.ve.lstm.bias_ih_l%d", l), {1024});
                    w.tensor(fmt("a.ve.lstm.bias_hh_l%d", l), {1024});
                }
                w.tensor("a.ve.proj.weight", {256, 256});
                w.tensor("a.ve.proj.bias", {256});
                w.tensor("a.cenc.spkr_enc.weight", {256, hp.n_proj});
                w.tensor("a.cenc.spkr_enc.bias", {hp.n_proj});
                tm.audio = true;
                tm.todo  = "Metal vs CPU: the s3 tokenizer FSQ values of the 10 s / 15 s clips fall within 3e-5..1e-3 of the rounding boundary (|h| = 0.5), so Metal flips some codes and their t3 rows (NMSE 5e-3 at 30 s, 1.6e-2 at 45 s); 1 s matches";
            } break;
        default:
            return false;
    }
    return true;
}

// returns false if the projector is not covered yet
static bool make_mmproj(projector_type proj, mmproj_writer & w, test_model & tm) {
    enc_hparams hp;
    tm.n_embd_out = hp.n_proj;

    switch (proj) {
        case PROJECTOR_TYPE_GEMMA3:
            {
                // siglip, fixed size: 8x8 patches pooled by 2 -> 16 tokens
                const uint32_t image_size = 128;
                const uint32_t patch_size = 16;
                const int64_t  n_pos      = (image_size / patch_size) * (image_size / patch_size);
                add_vision_kv(w, proj, hp, image_size, patch_size);
                w.kv(KEY_USE_GELU, true);
                w.kv(KEY_PROJ_SCALE_FACTOR, uint32_t(2));
                w.tensor(TN_PATCH_EMBD, {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(TN_PATCH_BIAS, {hp.n_embd});
                w.tensor(fmt(TN_POS_EMBD, "v"), {hp.n_embd, n_pos});
                add_vit(w, "v", hp.n_layer, hp.n_embd, hp.n_ff, {});
                w.tensor(TN_MM_INP_PROJ, {hp.n_proj, hp.n_embd});
                w.norm(TN_MM_SOFT_EMB_N, hp.n_embd);
                tm.vision = true;
            } break;
        case PROJECTOR_TYPE_QWEN25VL:
            {
                // dynamic size with window attention, 2x2 merge
                const uint32_t patch_size = 14;
                add_vision_kv(w, proj, hp, 560, patch_size);
                w.kv(KEY_USE_SILU, true);
                w.kv(KEY_WIN_ATTN_PATTERN, uint32_t(2));
                w.tensor(TN_PATCH_EMBD,   {patch_size, patch_size, 3, hp.n_embd});
                w.tensor(TN_PATCH_EMBD_1, {patch_size, patch_size, 3, hp.n_embd});
                vit_opts o;
                o.ln_bias  = false;
                o.ffn_gate = true;
                add_vit(w, "v", hp.n_layer, hp.n_embd, hp.n_ff, o);
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "weight"), {4 * hp.n_embd, 4 * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 0, "bias"),   {4 * hp.n_embd});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "weight"), {4 * hp.n_embd, hp.n_proj});
                w.tensor(fmt(TN_LLAVA_PROJ, 2, "bias"),   {hp.n_proj});
                tm.vision     = true;
                tm.text_mrope = true;
            } break;
        case PROJECTOR_TYPE_ULTRAVOX:
            {
                // whisper encoder + stacked frames + swiglu projector
                const uint32_t n_mel   = 128;
                const uint32_t n_stack = 8;
                const int64_t  n_mid   = 2 * hp.n_embd;
                add_audio_kv(w, proj, hp, n_mel);
                w.kv(KEY_A_PROJ_STACK_FACTOR, n_stack);
                w.tensor(fmt(TN_CONV1D, 1, "weight"), {3, n_mel, hp.n_embd});
                w.tensor(fmt(TN_CONV1D, 1, "bias"),   {1, hp.n_embd});
                w.tensor(fmt(TN_CONV1D, 2, "weight"), {3, hp.n_embd, hp.n_embd});
                w.tensor(fmt(TN_CONV1D, 2, "bias"),   {1, hp.n_embd});
                w.tensor(fmt(TN_POS_EMBD, "a"), {hp.n_embd, 1500});
                vit_opts o;
                o.k_bias = false;
                add_vit(w, "a", hp.n_layer, hp.n_embd, hp.n_ff, o);
                w.norm(fmt(TN_MM_NORM_PRE, "weight"), n_stack * hp.n_embd);
                w.tensor(fmt(TN_MM_AUDIO_MLP, 1, "weight"), {n_stack * hp.n_embd, 2 * n_mid});
                w.norm(fmt(TN_MM_NORM_MID, "weight"), n_mid);
                w.tensor(fmt(TN_MM_AUDIO_MLP, 2, "weight"), {n_mid, hp.n_proj});
                tm.audio = true;
            } break;
        default:
            return make_mmproj_g1(proj, w, tm) || make_mmproj_g2(proj, w, tm) || make_mmproj_g3(proj, w, tm) ||
                   make_mmproj_g4(proj, w, tm) || make_mmproj_g5(proj, w, tm) || make_mmproj_g6(proj, w, tm);
    }
    return true;
}

//
// text model for tokenization and decoder input tests
//

static void text_set_tensor_data(ggml_tensor * t, void * /*userdata*/) {
    std::vector<float> data(ggml_nelements(t));
    fill_normal(data.data(), data.size(), ggml_get_name(t), 0.0f, 0.05f);
    GGML_ASSERT(t->type == GGML_TYPE_F32);
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

static llama_model_ptr make_text_model(uint32_t n_embd, bool mrope, ggml_backend_dev_t dev) {
    gguf_context_ptr g(gguf_init_empty());
    const uint32_t n_vocab = 64;
    // qwen2vl: a text model with M-RoPE, 2 heads -> 4 sections over n_rot/2
    const std::string arch = mrope ? "qwen2vl" : "llama";
    auto key = [&](const char * k) { return arch + "." + k; };
    gguf_set_val_str(g.get(), "general.architecture", arch.c_str());
    gguf_set_val_u32(g.get(), key("context_length").c_str(),                   256);
    gguf_set_val_u32(g.get(), key("embedding_length").c_str(),                 n_embd);
    gguf_set_val_u32(g.get(), key("feed_forward_length").c_str(),              n_embd);
    gguf_set_val_u32(g.get(), key("block_count").c_str(),                      1);
    gguf_set_val_u32(g.get(), key("attention.head_count").c_str(),             2);
    gguf_set_val_f32(g.get(), key("attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    if (mrope) {
        const int32_t n_rot = (int32_t) n_embd / 2;
        const int32_t sections[4] = { n_rot / 4, n_rot / 8, n_rot / 8, 0 };
        gguf_set_arr_data(g.get(), key("rope.dimension_sections").c_str(), GGUF_TYPE_INT32, sections, 4);
    }
    gguf_set_val_str(g.get(), "tokenizer.ggml.model", "test");
    // control tokens looked up by name, e.g. by the audio streams
    const std::vector<std::string> specials = { "<s>", "[STREAMING_PAD]", "<|text_start|>", "<|audio_start|>", "<|audio_end|>" };
    std::vector<std::string> list(n_vocab);
    std::vector<const char *> ptrs(n_vocab);
    std::vector<float> scores(n_vocab, 0.0f);
    std::vector<int32_t> types(n_vocab, LLAMA_TOKEN_TYPE_NORMAL);
    for (uint32_t i = 0; i < n_vocab; i++) {
        list[i] = "tok_" + std::to_string(i);
        if (i < specials.size()) {
            list[i]  = specials[i];
            types[i] = LLAMA_TOKEN_TYPE_CONTROL;
        }
        ptrs[i] = list[i].c_str();
    }
    gguf_set_arr_str (g.get(), "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
    gguf_set_arr_data(g.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(g.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_u32 (g.get(), "tokenizer.ggml.bos_token_id", 0);
    gguf_set_val_u32 (g.get(), "tokenizer.ggml.eos_token_id", 1);
    gguf_set_val_bool(g.get(), "tokenizer.ggml.add_bos_token", true);
    gguf_set_val_bool(g.get(), "tokenizer.ggml.add_eos_token", true);

    llama_model_params mparams = llama_model_default_params();
    ggml_backend_dev_t devices[] = { dev, nullptr };
    mparams.devices = devices;
    mparams.n_gpu_layers = dev ? -1 : 0;
    llama_model_ptr model(llama_model_init_from_user(g.get(), text_set_tensor_data, nullptr, mparams));
    if (!model) {
        throw std::runtime_error("failed to create the text model");
    }
    return model;
}

//
// inputs
//

struct test_input {
    std::string name;
    mtmd::bitmap bmp;
};

static std::vector<test_input> make_inputs(const test_model & tm) {
    std::vector<test_input> res;
    auto add_image = [&](int nx, int ny) {
        std::vector<uint8_t> rgb((size_t) nx * ny * 3);
        for (size_t i = 0; i < rgb.size(); i++) {
            rgb[i] = (uint8_t) ((i * 2654435761u) >> 24);
        }
        res.push_back({fmt("image %dx%d", nx, ny), mtmd::bitmap(nx, ny, rgb.data())});
    };
    auto add_audio = [&](float seconds) {
        std::vector<float> pcm((size_t) (seconds * 16000));
        for (size_t i = 0; i < pcm.size(); i++) {
            pcm[i] = 0.3f * sinf(2.0f * TEST_PI * 440.0f * i / 16000.0f) + 0.05f * g_normal_pool[i % NORMAL_POOL_SIZE];
        }
        res.push_back({fmt("audio %.1fs", seconds), mtmd::bitmap(mtmd_bitmap_init_from_audio(pcm.size(), pcm.data()))});
    };
    if (tm.vision) {
        // small, then shapes above the default cap, so the preprocessor has to clamp them
        std::vector<std::pair<int, int>> sizes = tm.image_sizes;
        if (sizes.empty()) {
            sizes = {{32, 32}, {4000, 4000}, {4000, 300}, {300, 4000}, {1999, 1501}};
            // thin strips: the short edge rounds up, so they can need more tokens than a square
            sizes.insert(sizes.end(), {{12557, 279}, {279, 12557}, {16000, 8}, {8, 16000}});
        }
        for (const auto & [nx, ny] : sizes) {
            add_image(nx, ny);
        }
    }
    if (tm.audio) {
        std::vector<float> seconds = tm.audio_seconds;
        if (seconds.empty()) {
            seconds = {1.0f, 30.0f, 45.0f};
        }
        for (float sec : seconds) {
            add_audio(sec);
        }
    }
    return res;
}

static bool test_cohere_ctc_output(mtmd_context * ctx, std::vector<float> & out) {
    const int32_t n_classes = 14965;
    const char * tokenizer = mtmd_get_alignment_tokenizer_json(ctx);
    if (tokenizer == nullptr || strcmp(tokenizer, "{}") != 0) {
        return false;
    }

    std::vector<float> pcm(1600);
    for (size_t i = 0; i < pcm.size(); i++) {
        pcm[i] = 0.3f * sinf(2.0f * TEST_PI * 440.0f * i / 16000.0f);
    }
    mtmd::bitmap bmp(mtmd_bitmap_init_from_audio(pcm.size(), pcm.data()));
    const std::string text = mtmd_default_marker();
    mtmd_input_text txt = { text.c_str(), text.size(), false, true };
    const mtmd_bitmap * bmp_ptr = bmp.ptr.get();
    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    if (mtmd_tokenize(ctx, chunks.ptr.get(), &txt, &bmp_ptr, 1) != 0) {
        return false;
    }
    const mtmd_input_chunk * chunk = nullptr;
    for (size_t i = 0; i < chunks.size(); i++) {
        if (mtmd_input_chunk_get_type(chunks[i]) == MTMD_INPUT_CHUNK_TYPE_AUDIO) {
            chunk = chunks[i];
            break;
        }
    }
    if (chunk == nullptr) {
        return false;
    }

    mtmd::batch_ptr batch(mtmd_batch_init(ctx));
    if (mtmd_batch_add_chunk(batch.get(), chunk) != 0 || mtmd_batch_encode(batch.get()) != 0) {
        return false;
    }
    const auto * named_output = mtmd_batch_get_output_ctc(batch.get(), chunk);
    if (named_output == nullptr || named_output->n_cols != n_classes || named_output->n_frames_input <= 0 ||
            named_output->n_rows != (named_output->n_frames_input + 7) / 8) {
        return false;
    }
    const auto & named = *named_output;
    for (int32_t i = 0; i < named.n_rows * named.n_cols; i++) {
        if (!std::isfinite(named.data[i])) {
            return false;
        }
    }
    const float * embd = mtmd_batch_get_output_embd(batch.get(), chunk);
    if (embd == nullptr) {
        return false;
    }
    mtmd::input_chunk_ptr other(mtmd_input_chunk_copy(chunk));
    const auto * wrong_chunk = mtmd_batch_get_output_ctc(batch.get(), other.get());
    if (wrong_chunk != nullptr || mtmd_batch_add_chunk(batch.get(), other.get()) == 0) {
        return false;
    }
    out = named.data;
#ifdef MTMD_SPIKE_WORD_TIMESTAMPS
    if (named.n_rows != 2) {
        return false;
    }

    auto best_label = [&](int32_t row) {
        const float * values = named.data.data() + row * named.n_cols;
        return int32_t(std::max_element(values, values + named.n_cols) - values);
    };
    const int32_t first = best_label(0);
    const int32_t second = best_label(1);
    // CTC blank is not a word label, so skip that generated alignment case
    if (first != named.n_cols - 1 && second != named.n_cols - 1) {
        const bool distinct = first != second;
        const std::string transcript = distinct ? "a b" : "a";
        const std::string aligner_json =
            R"json({"model":{"vocab":{"<unk>":0,"\u2581":14964,"a":)json" + std::to_string(first) +
            R"json(,"b":)json" + std::to_string(second) +
            R"json(,"\u2581a":)json" + std::to_string(first) +
            R"json(,"\u2581b":)json" + std::to_string(second) +
            R"json(},"merges":[["\u2581","a"],["\u2581","b"]]}})json";
        const auto words = mtmd_align_word_timestamps(transcript, "", nullptr, aligner_json, named.data.data(), named.n_rows, named.n_cols, named.n_frames_input);
        const std::vector<mtmd_timed_word> expected_words = distinct
            ? std::vector<mtmd_timed_word>{{"a", 0.0, 0.08}, {"b", 0.08, 0.10}}
            : std::vector<mtmd_timed_word>{{"a", 0.0, 0.10}};
        if (words.size() != expected_words.size()) {
            return false;
        }
        for (size_t i = 0; i < words.size(); i++) {
            if (words[i].text != expected_words[i].text ||
                    std::fabs(words[i].start_s - expected_words[i].start_s) > 1e-9 ||
                    std::fabs(words[i].end_s - expected_words[i].end_s) > 1e-9) {
                return false;
            }
        }
    }
#endif
    mtmd_batch_clear(batch.get());
    return mtmd_batch_get_output_ctc(batch.get(), chunk) == nullptr;
}

//
// runner
//

static std::string get_tmp_gguf_path() {
    static size_t id = 0;
    // a random id per process avoids clashes between processes that run at the same time
    static const unsigned int proc_id = std::random_device{}();
    return (std::filesystem::temp_directory_path() / ("test-mtmd-model-" + std::to_string(proc_id) + "-" + std::to_string(++id) + ".gguf")).string();
}

static bool test_cohere_invalid_ctc_shapes() {
    const int64_t n_embd = 64;
    const int64_t n_classes = 14965;
    struct invalid_ctc_case {
        const char * name;
        std::vector<int64_t> weight;
        std::vector<int64_t> bias;
    };
    const std::vector<invalid_ctc_case> cases = {
        {"weight rank",        {n_embd, n_classes, 2}, {n_classes}},
        {"weight input width", {n_embd - 1, n_classes}, {n_classes}},
        {"bias rank",          {n_embd, n_classes}, {1, n_classes}},
        {"bias width",         {n_embd, n_classes}, {n_classes - 1}},
    };
    for (const auto & item : cases) {
        mmproj_writer w;
        test_model tm;
        tm.ctc_weight_shape = item.weight;
        tm.ctc_bias_shape   = item.bias;
        if (!make_mmproj(PROJECTOR_TYPE_COHERE_ASR_V2, w, tm)) {
            return false;
        }
        const std::string fname = get_tmp_gguf_path();
        gguf_write_to_file(w.gguf.get(), fname.c_str(), false);
        llama_model_ptr text_model = make_text_model(tm.n_embd_out, tm.text_mrope);
        mtmd_context_params params = mtmd_context_params_default();
        params.use_gpu               = false;
        params.warmup                = false;
        params.print_timings         = false;
        params.enable_word_timestamps = true;
        mtmd::context_ptr ctx(mtmd_init_from_file(fname.c_str(), text_model.get(), params));
        std::filesystem::remove(fname);
        if (ctx) {
            printf("    malformed CTC %s was accepted\n", item.name);
            return false;
        }
    }
    return true;
}

struct backend_config {
    std::string name;
    ggml_backend_dev_t dev; // nullptr = CPU
};

static int g_verbosity = 0;

// dump the outputs to a dir, or compare them with a previous dump, to check that a change keeps the outputs
static std::string g_dump_dir;
static std::string g_cmp_dir;

static std::string get_dump_path(const std::string & dir, const std::string & proj, const std::string & backend, size_t i) {
    return (std::filesystem::path(dir) / (proj + "-" + backend + "-" + std::to_string(i) + ".bin")).string();
}

// returns false if the output does not match the dump
static bool dump_or_compare(const std::string & proj, const std::string & backend, size_t i, const std::vector<float> & out) {
    if (!g_dump_dir.empty()) {
        FILE * f = fopen(get_dump_path(g_dump_dir, proj, backend, i).c_str(), "wb");
        GGML_ASSERT(f != nullptr);
        fwrite(out.data(), sizeof(float), out.size(), f);
        fclose(f);
    }
    if (!g_cmp_dir.empty()) {
        const std::string path = get_dump_path(g_cmp_dir, proj, backend, i);
        FILE * f = fopen(path.c_str(), "rb");
        if (f == nullptr) {
            printf("    %s: output %zu: no dump to compare with (%s)\n", backend.c_str(), i, path.c_str());
            return true;
        }
        std::vector<float> ref(std::filesystem::file_size(path) / sizeof(float));
        const size_t n_read = fread(ref.data(), sizeof(float), ref.size(), f);
        fclose(f);
        if (n_read != ref.size() || ref.size() != out.size()) {
            printf("    %s: output %zu: size %zu vs dump %zu\n", backend.c_str(), i, out.size(), ref.size());
            return false;
        }
        const double err = nmse(ref, out);
        if (g_verbosity > 0 || !(err <= 1e-6)) {
            printf("    %s: output %zu: NMSE vs dump = %.3e\n", backend.c_str(), i, err);
        }
        return err <= 1e-6;
    }
    return true;
}

struct run_ctx {
    const backend_config & bc;
    mtmd_context * ctx;
    size_t buf_size_warmup;
    std::vector<std::vector<float>> & outputs;
    bool ok = true;

    // check one output: finite, and the compute buffers did not grow since the warmup
    void check(const std::string & name, std::vector<float> && out, size_t n_rows) {
        const size_t buf_size = mtmd_get_compute_buffer_size(ctx);
        bool finite = !out.empty();
        for (float v : out) {
            finite = finite && std::isfinite(v);
        }
        const bool realloc = buf_size != buf_size_warmup || mtmd_get_n_reallocs_unexpected(ctx) != 0;
        if (g_verbosity > 0 || realloc || !finite) {
            printf("    %s: %-20s rows = %8zu, compute buffer = %8.2f MiB (warmup %8.2f MiB), unexpected reallocs = %d%s%s\n",
                bc.name.c_str(), name.c_str(), n_rows,
                buf_size / 1024.0 / 1024.0, buf_size_warmup / 1024.0 / 1024.0, mtmd_get_n_reallocs_unexpected(ctx),
                realloc ? " REALLOC" : "", finite ? "" : (out.empty() ? " EMPTY" : " NON-FINITE"));
        }
        ok = ok && !realloc && finite;
        outputs.push_back(std::move(out));
    }

    void fail(const std::string & name, const char * what) {
        printf("    %s: %s: %s\n", bc.name.c_str(), name.c_str(), what);
        ok = false;
    }
};

static bool check_decode(run_ctx & rc, const test_model & tm, const mtmd_input_chunk * chunk) {
    auto model = make_text_model(tm.n_embd_out, tm.text_mrope, rc.bc.dev);
    auto params = llama_context_default_params();
    params.n_ctx = std::max<size_t>(256, mtmd_input_chunk_get_n_tokens(chunk) + 2);
    params.n_batch = 128;
    params.n_ubatch = 64;
    llama_context_ptr lctx(llama_init_from_model(model.get(), params));
    if (!lctx) {
        return false;
    }

    const int32_t n_batch = std::min<int32_t>(128, mtmd_input_chunk_get_n_tokens(chunk)/2 + 1);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    mtmd::input_chunks prefix(mtmd_input_chunks_init());
    mtmd::batch_ptr batch(mtmd_batch_init(rc.ctx));
    const mtmd_input_chunk * black_chunk = nullptr;
    if (tm.test_batch) {
        std::vector<uint8_t> rgb(32*32*3, 0);
        mtmd::bitmap black(32, 32, rgb.data());
        const mtmd_bitmap * bmp = black.ptr.get();
        const std::string marker = mtmd_default_marker();
        mtmd_input_text txt = { marker.c_str(), marker.size(), false, true };
        if (mtmd_tokenize(rc.ctx, prefix.ptr.get(), &txt, &bmp, 1) != 0) {
            return false;
        }
        size_t i = 0;
        while (i < prefix.size() && mtmd_input_chunk_get_type(prefix[i]) != MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            ++i;
        }
        if (i == prefix.size() || mtmd_batch_add_chunk(batch.get(), prefix[i]) != 0) {
            return false;
        }
        black_chunk = prefix[i];
    }
    if (mtmd_batch_add_chunk(batch.get(), chunk) != 0 || mtmd_batch_encode(batch.get()) != 0) {
        return false;
    }
    if (black_chunk) {
        mtmd::input_chunk_ptr copy(mtmd_input_chunk_copy(black_chunk));
        mtmd::batch_ptr other(mtmd_batch_init(rc.ctx));
        if (mtmd_batch_add_chunk(other.get(), black_chunk) != 0 || mtmd_batch_add_chunk(other.get(), copy.get()) != 0 ||
                mtmd_batch_encode(other.get()) != 0 || !mtmd_batch_get_output_embd(other.get(), copy.get())) {
            return false;
        }
    }
    llama_batch_ext_ptr dst(llama_batch_ext_init(lctx.get()));
    if (llama_batch_ext_add_token(dst.get(), 0, 1) != 0 ||
            mtmd_batch_transfer_output(batch.get(), chunk, dst.get(), 0, 1, mtmd_input_chunk_get_n_tokens(chunk), 1) >= 0 ||
            mtmd_batch_transfer_output(batch.get(), chunk, dst.get(), 0, 1, 0, 1) != 1) {
        return false;
    }
    std::vector<float> logits[2];
    for (int i = 0; i < 2; ++i) {
        llama_memory_clear(llama_get_memory(lctx.get()), true);
        llama_pos next = 0;
        const int ret = i == 0
            ? mtmd_helper_decode_batch_chunk(rc.ctx, lctx.get(), chunk, batch.get(), 1, 0, n_batch, &next, nullptr, nullptr)
            : mtmd_helper_decode_image_chunk(rc.ctx, lctx.get(), chunk, mtmd_batch_get_output_embd(batch.get(), chunk), 1, 0, n_batch, &next, nullptr, nullptr);
        if (ret != 0 || next != 1 + mtmd_input_chunk_get_n_pos(chunk)) {
            return false;
        }
        llama_batch_ext_ptr probe(llama_batch_ext_init(lctx.get()));
        const int32_t idx = llama_batch_ext_add_token(probe.get(), 0, 1);
        llama_batch_ext_set_pos(probe.get(), idx, &next);
        llama_batch_ext_set_output_logits(probe.get(), idx, true);
        if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, probe.get()) != 0) {
            return false;
        }
        const float * last = llama_get_logits_ith(lctx.get(), -1);
        logits[i].assign(last, last + n_vocab);
    }
    const float * rows = mtmd_batch_get_output_embd(batch.get(), chunk);
    const size_t n = mtmd_input_chunk_get_n_tokens(chunk)*tm.n_embd_out;
    if (!rows || rc.outputs.front().size() < n) {
        return false;
    }
    const std::vector<float> ref(rc.outputs.front().begin(), rc.outputs.front().begin() + n);
    if (!(nmse(ref, std::vector<float>(rows, rows + n)) < 1e-5)) {
        return false;
    }
    mtmd_batch_clear(batch.get());
    if (!(nmse(logits[1], logits[0]) < 1e-5) || mtmd_batch_get_output_embd(batch.get(), chunk) ||
            mtmd_batch_transfer_output(batch.get(), chunk, dst.get(), 0, 1, 0, 1) >= 0) {
        return false;
    }
    if (mtmd_batch_add_chunk(batch.get(), chunk) != 0 || mtmd_batch_encode(batch.get()) != 0) {
        return false;
    }
    rows = mtmd_batch_get_output_embd(batch.get(), chunk);
    return rows && nmse(ref, std::vector<float>(rows, rows + n)) < 1e-5;
}

// encode every media chunk of every input, concatenated
static void run_encode(run_ctx & rc, const test_model & tm) {
    auto inputs = make_inputs(tm);
    mtmd::input_chunk_ptr first;
    for (auto & inp : inputs) {
        mtmd::input_chunks chunks(mtmd_input_chunks_init());
        const std::string text = mtmd_default_marker();
        mtmd_input_text txt = { text.c_str(), text.size(), false, true };
        const mtmd_bitmap * bmp = inp.bmp.ptr.get();
        if (mtmd_tokenize(rc.ctx, chunks.ptr.get(), &txt, &bmp, 1) != 0) {
            rc.fail(inp.name, "failed to tokenize");
            return;
        }

        std::vector<float> out;
        for (size_t i = 0; i < chunks.size(); i++) {
            const mtmd_input_chunk * chunk = chunks[i];
            if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                continue;
            }
            if (mtmd_encode_chunk(rc.ctx, chunk) != 0) {
                rc.fail(inp.name, "failed to encode");
                return;
            }
            if (tm.test_decode && !first) {
                first.reset(mtmd_input_chunk_copy(chunk));
            }
            const size_t n = mtmd_input_chunk_get_n_tokens(chunk) * (size_t) tm.n_embd_out;
            const float * embd = mtmd_get_output_embd(rc.ctx);
            out.insert(out.end(), embd, embd + n);
        }
        const size_t n_rows = out.size() / tm.n_embd_out;
        rc.check(inp.name, std::move(out), n_rows);
    }
    if (tm.test_decode && (!first || !check_decode(rc, tm, first.get()))) {
        rc.fail(inputs.front().name, "tensor and host decode mismatch");
    }
}

// images with the same number of tokens but a different shape: batching must not change the outputs
static void run_batch_shapes(run_ctx & rc, const test_model & tm) {
    const std::string name = "batch shapes";
    test_model tm_shapes;
    tm_shapes.vision      = true;
    tm_shapes.image_sizes = {{960, 480}, {960, 480}, {480, 960}};
    auto inputs = make_inputs(tm_shapes);

    std::string text;
    std::vector<const mtmd_bitmap *> bmps;
    for (auto & inp : inputs) {
        text += mtmd_default_marker();
        bmps.push_back(inp.bmp.ptr.get());
    }
    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    mtmd_input_text txt = { text.c_str(), text.size(), false, true };
    if (mtmd_tokenize(rc.ctx, chunks.ptr.get(), &txt, bmps.data(), bmps.size()) != 0) {
        rc.fail(name, "failed to tokenize");
        return;
    }
    std::vector<const mtmd_input_chunk *> imgs;
    for (size_t i = 0; i < chunks.size(); i++) {
        if (mtmd_input_chunk_get_type(chunks[i]) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            imgs.push_back(chunks[i]);
        }
    }

    // batch as many of the next chunks as possible, like the server does
    size_t n_batch_max = 0;
    for (size_t i = 0; i < imgs.size();) {
        mtmd::batch_ptr batch(mtmd_batch_init(rc.ctx));
        size_t n_batch = 0;
        while (i + n_batch < imgs.size() && mtmd_batch_add_chunk(batch.get(), imgs[i + n_batch]) == 0) {
            n_batch++;
        }
        if (n_batch == 0 || mtmd_batch_encode(batch.get()) != 0) {
            rc.fail(name, "failed to encode batch");
            return;
        }
        for (size_t k = 0; k < n_batch; k++) {
            const mtmd_input_chunk * chunk = imgs[i + k];
            const size_t n = mtmd_input_chunk_get_n_tokens(chunk) * (size_t) tm.n_embd_out;
            const float * embd = mtmd_batch_get_output_embd(batch.get(), chunk);
            if (!embd || mtmd_encode_chunk(rc.ctx, chunk) != 0) {
                rc.fail(name, "failed to encode");
                return;
            }
            const float * ref = mtmd_get_output_embd(rc.ctx);
            if (!(nmse(std::vector<float>(ref, ref + n), std::vector<float>(embd, embd + n)) < 1e-5)) {
                rc.fail(name, "batched output does not match single output");
            }
        }
        n_batch_max = std::max(n_batch_max, n_batch);
        i += n_batch;
    }
    if (n_batch_max < 2) {
        rc.fail(name, "images of the same shape are not batched");
    }
}

// push a few seconds of audio in pieces, then read every row
static void run_stream(run_ctx & rc, const test_model & tm) {
    const std::string name = "stream";
    mtmd_audio_stream_params sparams = mtmd_audio_stream_params_default();
    mtmd::audio_stream_ptr stream(mtmd_audio_stream_init(rc.ctx, sparams));
    if (!stream) {
        rc.fail(name, "failed to init the stream");
        return;
    }
    const int sample_rate = mtmd_get_audio_sample_rate(rc.ctx);
    std::vector<float> pcm((size_t) sample_rate * 3);
    for (size_t i = 0; i < pcm.size(); i++) {
        pcm[i] = 0.3f * sinf(2.0f * TEST_PI * 440.0f * i / sample_rate) + 0.05f * g_normal_pool[i % NORMAL_POOL_SIZE];
    }

    std::vector<float> out;
    auto drain = [&]() -> bool {
        for (int it = 0; it < 100000; it++) {
            const int32_t n = mtmd_audio_stream_step(stream.get(), 0);
            if (n == 0 || n == -1) {
                return true;
            }
            if (n < 0) {
                return false;
            }
            const float * embd = mtmd_audio_stream_get_output_embd(stream.get());
            out.insert(out.end(), embd, embd + (size_t) n * tm.n_embd_out);
        }
        return false;
    };
    // uneven pieces, so the steps see different amounts of pending audio
    const size_t piece = (size_t) sample_rate * 7 / 10;
    for (size_t off = 0; off < pcm.size(); off += piece) {
        const size_t n = std::min(piece, pcm.size() - off);
        if (mtmd_audio_stream_push(stream.get(), pcm.data() + off, n) != 0 || !drain()) {
            rc.fail(name, "failed to push");
            return;
        }
    }
    if (mtmd_audio_stream_flush(stream.get(), true) != 0 || !drain()) {
        rc.fail(name, "failed to flush");
        return;
    }
    const size_t n_rows = out.size() / tm.n_embd_out;
    rc.check(name, std::move(out), n_rows);
}

static bool test_prompt_special_tokens(mtmd_context * ctx, const llama_vocab * vocab) {
    for (const bool add_special : {true, false}) {
        mtmd_input_text text = { "tok_10", strlen("tok_10"), false, true };
        mtmd_input_part part = { &text, nullptr };
        const mtmd_input_part * parts[] = { &part };
        mtmd::input_chunks chunks(mtmd_input_chunks_init());
        if (mtmd_tokenize_from_parts(ctx, chunks.ptr.get(), parts, 1, add_special) != 0) {
            return false;
        }
        std::vector<llama_token> actual;
        for (size_t i = 0; i < chunks.size(); i++) {
            size_t n_tokens = 0;
            const auto * tokens = mtmd_input_chunk_get_tokens_text(chunks[i], &n_tokens);
            if (tokens != nullptr) {
                actual.insert(actual.end(), tokens, tokens + n_tokens);
            }
        }
        llama_token middle[16];
        const int n_middle = llama_tokenize(vocab, text.text, text.text_len, middle, 16, false, true);
        if (n_middle < 0) {
            return false;
        }
        std::vector<llama_token> expected(middle, middle + n_middle);
        if (add_special) {
            expected.insert(expected.begin(), 0);
            expected.push_back(1);
        }
        if (actual != expected) {
            printf("prompt special tokens: add_special=%d, actual=", add_special);
            for (const auto token : actual) printf(" %d", token);
            printf(", expected=");
            for (const auto token : expected) printf(" %d", token);
            printf("\n");
            return false;
        }
    }
    return true;
}

// returns false on error, if an output is not finite, or if a step grows the compute buffers
static bool run_model(const std::string & fname, llama_model * text_model, const test_model & tm,
        const backend_config & bc, std::vector<std::vector<float>> & outputs) {
    mtmd_context_params params = mtmd_context_params_default();
    params.use_gpu       = bc.dev != nullptr;
    params.device        = bc.dev;
    params.print_timings = false;
    params.n_threads     = 4;
    params.warmup        = true;
    params.enable_word_timestamps = tm.enable_word_timestamps;

    mtmd::context_ptr ctx(mtmd_init_from_file(fname.c_str(), text_model, params));
    if (!ctx) {
        printf("    %s: failed to load\n", bc.name.c_str());
        return false;
    }

    outputs.clear();
    run_ctx rc = { bc, ctx.get(), mtmd_get_compute_buffer_size(ctx.get()), outputs };
    if (tm.vision || tm.audio) {
        run_encode(rc, tm);
    }
    if (tm.stream) {
        run_stream(rc, tm);
    }
    if (tm.gen) {
        std::vector<float> out;
        if (!tm.gen(ctx.get(), out)) {
            rc.fail("gen", "failed to generate");
        } else {
            const size_t n = out.size();
            rc.check("gen", std::move(out), n);
        }
    }
    if (tm.test_batch_shapes) {
        run_batch_shapes(rc, tm);
    }
    if (tm.test_special_tokens && !test_prompt_special_tokens(ctx.get(), llama_model_get_vocab(text_model))) {
        rc.fail("prompt special tokens", "actual token sequence mismatch");
    }
    return rc.ok;
}

static void usage(char ** argv) {
    printf("usage: %s [-p <projector regex>] [-v] [-s <seed>] [-t] [-d <dir>] [-c <dir>]\n", argv[0]);
    printf("  -t      also run the cases marked TODO\n");
    printf("  -d DIR  dump the outputs to DIR\n");
    printf("  -c DIR  compare the outputs with the dump in DIR (NMSE <= 1e-6)\n");
    printf("  -v      print one line per input and the warnings, -v -v also prints the info logs\n");
}

int main(int argc, char ** argv) {
    std::string filter;
    size_t seed = 1234;
    bool run_todo = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) {
            filter = argv[++i];
        } else if (strcmp(argv[i], "-v") == 0) {
            g_verbosity++;
        } else if (strcmp(argv[i], "-t") == 0) {
            run_todo = true;
        } else if (strcmp(argv[i], "-d") == 0 && i + 1 < argc) {
            g_dump_dir = argv[++i];
        } else if (strcmp(argv[i], "-c") == 0 && i + 1 < argc) {
            g_cmp_dir = argv[++i];
        } else if (strcmp(argv[i], "-s") == 0 && i + 1 < argc) {
            seed = std::stoul(argv[++i]);
        } else {
            usage(argv);
            return 1;
        }
    }

    auto quiet_log = [](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR || (level == GGML_LOG_LEVEL_WARN && g_verbosity > 0) || g_verbosity > 1) {
            fputs(text, stderr);
        }
    };
    llama_log_set(quiet_log, nullptr);
    mtmd_log_set(quiet_log, nullptr);
    ggml_backend_load_all();
    init_normal_pool(seed);

    // like llama.cpp, use the IGPU devices only if there is no GPU device
    bool has_gpu = false;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        has_gpu = has_gpu || ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU;
    }
    std::vector<backend_config> backends = {{"CPU", nullptr}};
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || (!has_gpu && type == GGML_BACKEND_DEVICE_TYPE_IGPU)) {
            backends.push_back({ggml_backend_dev_name(dev), dev});
        }
    }

    int n_ok = 0;
    int n_fail = 0;
    int n_skip = 0;
    int n_todo = 0;
    for (const auto & [proj, name] : PROJECTOR_TYPE_NAMES) {
        if (!filter.empty() && !std::regex_search(name, std::regex(filter))) {
            continue;
        }
        mmproj_writer w;
        test_model tm;
        if (!make_mmproj(proj, w, tm)) {
            n_skip++;
            continue;
        }
        tm.test_batch = proj == PROJECTOR_TYPE_INTERNVL;
        tm.test_batch_shapes = proj == PROJECTOR_TYPE_GEMMA4V || proj == PROJECTOR_TYPE_INTERNVL || proj == PROJECTOR_TYPE_DEEPSEEKOCR || proj == PROJECTOR_TYPE_DEEPSEEKOCR2;
        tm.test_decode = tm.test_batch || proj == PROJECTOR_TYPE_MLP || proj == PROJECTOR_TYPE_QWEN2VL || proj == PROJECTOR_TYPE_QWEN3VL || proj == PROJECTOR_TYPE_QWEN2A;
        tm.test_special_tokens = proj == PROJECTOR_TYPE_MLP;
        printf("%s\n", name.c_str());
        if (!tm.todo.empty() && !run_todo) {
            printf("  TODO: %s\n", tm.todo.c_str());
            n_todo++;
            continue;
        }

        const std::string fname = get_tmp_gguf_path();
        gguf_write_to_file(w.gguf.get(), fname.c_str(), false);
        llama_model_ptr text_model = make_text_model(tm.n_embd_out, tm.text_mrope);

        bool ok = true;
        std::vector<std::vector<float>> out_ref;
        for (size_t ib = 0; ib < backends.size(); ib++) {
            std::vector<std::vector<float>> out;
            bool res = false;
            try {
                res = run_model(fname, text_model.get(), tm, backends[ib], out);
            } catch (const std::exception & e) {
                printf("    %s: exception: %s\n", backends[ib].name.c_str(), e.what());
            }
            ok = ok && res;
            for (size_t i = 0; i < out.size(); i++) {
                ok = dump_or_compare(name, backends[ib].name, i, out[i]) && ok;
            }
            if (!res) {
                continue;
            }
            if (ib == 0) {
                out_ref = std::move(out);
                continue;
            }
            for (size_t i = 0; i < out.size() && i < out_ref.size(); i++) {
                if (out[i].size() != out_ref[i].size()) {
                    printf("    %s: input %zu: n_tokens mismatch vs CPU\n", backends[ib].name.c_str(), i);
                    ok = false;
                    continue;
                }
                const double err = nmse(out_ref[i], out[i]);
                if (!(err <= tm.nmse_max)) {
                    printf("    %s: input %zu: NMSE vs CPU = %.3e\n", backends[ib].name.c_str(), i, err);
                    ok = false;
                }
            }
        }
        std::filesystem::remove(fname);
        if (proj == PROJECTOR_TYPE_COHERE_ASR_V2 && !test_cohere_invalid_ctc_shapes()) {
            ok = false;
        }

        printf("  %s\n", ok ? "OK" : "FAIL");
        ok ? n_ok++ : n_fail++;
    }

    printf("\n%d OK, %d FAIL, %d TODO, %d not covered\n", n_ok, n_fail, n_todo, n_skip);
    return n_fail == 0 ? 0 : 1;
}
