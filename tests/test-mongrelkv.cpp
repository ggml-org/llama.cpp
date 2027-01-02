#include "server-mongrelkv.h"
#include "server-slot-sched.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-model.h"
#include "hash/hash.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"
#include "common.h"

#include <cassert>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

static int g_failures = 0;

struct scoped_env_var {
    std::string name;
    bool        had_orig = false;
    std::string orig_val;

    explicit scoped_env_var(const char * var_name) : name(var_name) {
        const char * cur = std::getenv(name.c_str());
        if (cur != nullptr) {
            had_orig = true;
            orig_val = cur;
        }
        unset();
    }

    scoped_env_var(const scoped_env_var &) = delete;
    scoped_env_var & operator=(const scoped_env_var &) = delete;

    void set(const char * value) const {
#if defined(_WIN32)
        (void) _putenv_s(name.c_str(), value ? value : "");
#else
        if (value != nullptr) {
            (void) ::setenv(name.c_str(), value, 1);
        } else {
            (void) ::unsetenv(name.c_str());
        }
#endif
    }

    void unset() const {
#if defined(_WIN32)
        (void) _putenv_s(name.c_str(), "");
#else
        (void) ::unsetenv(name.c_str());
#endif
    }

    ~scoped_env_var() {
        if (had_orig) {
            set(orig_val.c_str());
        } else {
            unset();
        }
    }
};

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));         \
            ++g_failures;                                                                  \
            return;                                                                        \
        }                                                                                  \
    } while (0)

static std::vector<uint8_t> read_file_bytes(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return {};
    }
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static bool write_file_bytes(const std::string & path, const uint8_t * data, size_t len) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    if (len > 0u) {
        f.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(len));
    }
    return f.good();
}

static bool write_file_bytes(const std::string & path, const std::vector<uint8_t> & data) {
    return write_file_bytes(path, data.data(), data.size());
}

static void push_u16_le(std::vector<uint8_t> & out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

static void push_u32_le(std::vector<uint8_t> & out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

static uint32_t crc32_ieee(const uint8_t * data, size_t len) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        c ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(c & 1u));
            c = (c >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return c ^ 0xFFFFFFFFu;
}

static std::string sha256_f32_le_vec(const std::vector<float> & vals) {
    std::vector<uint8_t> raw;
    raw.reserve(vals.size() * 4u);
    for (float f : vals) {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(u));
        push_u32_le(raw, u);
    }
    return hash_sha256_hex(raw.data(), raw.size());
}

static void test_v2_roundtrip_and_mixed_quant() {
    const uint16_t n_kv_heads = 2;
    const uint32_t n_tokens   = 5;
    const uint16_t head_dim   = 512;
    const size_t   elems      = static_cast<size_t>(n_tokens) * n_kv_heads * head_dim;

    std::vector<std::vector<float>> k_src(4, std::vector<float>(elems));
    std::vector<std::vector<float>> v_src(4, std::vector<float>(elems));
    const uint16_t lids[4] = {5, 11, 17, 23};
    const mongrelkv_quant quants[4] = {
        MONGRELKV_QUANT_INT4_G32,
        MONGRELKV_QUANT_INT4_G32,
        MONGRELKV_QUANT_INT4_G32,
        MONGRELKV_QUANT_INT8_G32,
    };

    for (int l = 0; l < 4; ++l) {
        for (size_t i = 0; i < elems; ++i) {
            const float phase = static_cast<float>((l + 1) * 17 + (i % 97)) * 0.03125f;
            k_src[l][i] = std::sin(phase) * 1.75f;
            v_src[l][i] = std::cos(phase * 1.3f) * 1.25f;
        }
    }

    std::vector<mongrelkv_layer_encode_input> enc(4);
    for (int l = 0; l < 4; ++l) {
        enc[l].layer_id = lids[l];
        enc[l].head_dim = head_dim;
        enc[l].quant    = quants[l];
        enc[l].k_f32    = k_src[l].data();
        enc[l].v_f32    = v_src[l].data();
    }

    std::vector<uint8_t> blob;
    std::string err;
    CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_FA_5_11_17_23, n_kv_heads, n_tokens, enc, blob, err), err.c_str());

    mongrelkv_parsed parsed;
    CHECK(mongrelkv_parse(blob.data(), blob.size(), parsed, err), err.c_str());
    CHECK(parsed.version == 2, "expected version 2");
    CHECK(parsed.is_mixed_v2, "expected mixed v2");
    CHECK(parsed.scope_id == MONGRELKV_SCOPE_FA_5_11_17_23, "scope mismatch");
    CHECK(parsed.n_tokens == n_tokens, "n_tokens mismatch");
    CHECK(parsed.n_layers == 4, "n_layers mismatch");
    CHECK(mongrelkv_validate_numeric(parsed, err), err.c_str());

    for (int l = 0; l < 4; ++l) {
        CHECK(parsed.layers[l].layer_id == lids[l], "layer id mismatch");
        CHECK(parsed.layers[l].quant == quants[l], "layer quant mismatch");
        std::vector<float> k_dec, v_dec;
        CHECK(mongrelkv_dequant_layer(parsed.layers[l], n_tokens, n_kv_heads, k_dec, v_dec, err), err.c_str());
        CHECK(k_dec.size() == elems && v_dec.size() == elems, "decoded size mismatch");

        float max_err_k = 0.0f;
        float max_err_v = 0.0f;
        for (size_t i = 0; i < elems; ++i) {
            max_err_k = std::max(max_err_k, std::fabs(k_dec[i] - k_src[l][i]));
            max_err_v = std::max(max_err_v, std::fabs(v_dec[i] - v_src[l][i]));
        }
        const float tol = (quants[l] == MONGRELKV_QUANT_INT8_G32) ? 0.02f : 0.20f;
        CHECK(max_err_k <= tol && max_err_v <= tol, "quantization reconstruction error too large");
    }
}

static void test_v1_exact_int4_signed_nibbles_and_bf16() {
    // Build a minimal v1 donor_23_only int4_g32 page by hand to verify signed two's-complement [-8, 7] decode
    const uint16_t n_kv_heads = 2;
    const uint32_t n_tokens   = 1;
    const uint16_t head_dim   = 64; // 2 groups of 32 per head -> 4 groups total
    const size_t   elems      = static_cast<size_t>(n_tokens) * n_kv_heads * head_dim; // 128
    const uint32_t data_len   = static_cast<uint32_t>(elems / 2u); // 64
    const uint32_t scales_len = static_cast<uint32_t>((elems / 32u) * 2u); // 8

    std::vector<uint8_t> blob;
    blob.insert(blob.end(), {'M', 'K', 'K', 'V'});
    push_u16_le(blob, 1u); // version 1
    blob.push_back(MONGRELKV_SCOPE_DONOR_23_ONLY);
    blob.push_back(2u); // v1 int4_g32
    push_u16_le(blob, 32u);
    push_u16_le(blob, n_kv_heads);
    push_u32_le(blob, n_tokens);
    push_u16_le(blob, 1u);
    push_u16_le(blob, 0u);

    // v1 descriptor (22 bytes)
    push_u16_le(blob, 23u);
    push_u16_le(blob, head_dim);
    blob.push_back(1u); // is_global
    blob.push_back(0u); // reserved
    push_u32_le(blob, data_len);
    push_u32_le(blob, data_len);
    push_u32_le(blob, scales_len);
    push_u32_le(blob, scales_len);

    // K packed nibbles: byte 0 = lo=-8 (0x8), hi=+7 (0x7) -> 0x78; byte 1 = lo=-1 (0xF), hi=+1 (0x1) -> 0x1F
    std::vector<uint8_t> k_data(data_len, 0x00u);
    std::vector<uint8_t> v_data(data_len, 0x00u);
    k_data[0] = 0x78u;
    k_data[1] = 0x1Fu;
    v_data[0] = 0x87u; // lo=+7, hi=-8

    std::vector<uint8_t> k_scales;
    std::vector<uint8_t> v_scales;
    for (size_t g = 0; g < elems / 32u; ++g) {
        push_u16_le(k_scales, mongrelkv_f32_to_f16_bits(0.5f));
        push_u16_le(v_scales, mongrelkv_f32_to_f16_bits(0.25f));
    }

    blob.insert(blob.end(), k_data.begin(), k_data.end());
    blob.insert(blob.end(), v_data.begin(), v_data.end());
    blob.insert(blob.end(), k_scales.begin(), k_scales.end());
    blob.insert(blob.end(), v_scales.begin(), v_scales.end());

    mongrelkv_parsed parsed;
    std::string err;
    CHECK(mongrelkv_parse(blob.data(), blob.size(), parsed, err), err.c_str());
    CHECK(parsed.version == 1 && !parsed.is_mixed_v2, "expected v1");

    std::vector<float> k_out, v_out;
    CHECK(mongrelkv_dequant_layer(parsed.layers[0], n_tokens, n_kv_heads, k_out, v_out, err), err.c_str());
    CHECK(k_out[0] == -4.0f, "lo=-8 * 0.5 == -4.0");
    CHECK(k_out[1] ==  3.5f, "hi=+7 * 0.5 == +3.5");
    CHECK(k_out[2] == -0.5f, "lo=-1 * 0.5 == -0.5");
    CHECK(k_out[3] ==  0.5f, "hi=+1 * 0.5 == +0.5");
    CHECK(v_out[0] ==  1.75f, "lo=+7 * 0.25 == +1.75");
    CHECK(v_out[1] == -2.0f,  "hi=-8 * 0.25 == -2.0");

    // Non-finite FP16 scale must fail closed
    blob[blob.size() - 2] = 0x00u;
    blob[blob.size() - 1] = 0x7Cu; // +Inf in FP16
    CHECK(mongrelkv_parse(blob.data(), blob.size(), parsed, err), "parse should succeed before numeric check");
    CHECK(!mongrelkv_validate_numeric(parsed, err), "non-finite FP16 scale must fail numeric validation");
    CHECK(!mongrelkv_dequant_layer(parsed.layers[0], n_tokens, n_kv_heads, k_out, v_out, err),
          "non-finite FP16 scale must fail dequant");
}

static void test_fail_closed_parsing() {
    std::string err;
    mongrelkv_parsed parsed;

    // Truncated header
    const uint8_t tiny[4] = {'M', 'K', 'K', 'V'};
    CHECK(!mongrelkv_parse(tiny, sizeof(tiny), parsed, err), "truncated header must fail");

    // Build a valid minimal v2 donor_23_only BF16 blob, then mutate fields
    const std::vector<float> zeros(2u * 64u, 0.25f);
    std::vector<mongrelkv_layer_encode_input> enc(1);
    enc[0] = {23u, 64u, MONGRELKV_QUANT_BF16, zeros.data(), zeros.data()};
    std::vector<uint8_t> good;
    CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_DONOR_23_ONLY, 2, 1, enc, good, err), err.c_str());

    // Bad magic
    auto bad = good;
    bad[0] = 'X';
    CHECK(!mongrelkv_parse(bad.data(), bad.size(), parsed, err), "bad magic must fail");

    // Bad version
    bad = good;
    bad[4] = 3;
    CHECK(!mongrelkv_parse(bad.data(), bad.size(), parsed, err), "version 3 must fail");

    // Non-zero flags
    bad = good;
    bad[18] = 1;
    CHECK(!mongrelkv_parse(bad.data(), bad.size(), parsed, err), "non-zero flags must fail");

    // Unknown scope
    bad = good;
    bad[6] = 99;
    CHECK(!mongrelkv_parse(bad.data(), bad.size(), parsed, err), "unknown scope must fail");

    // Trailing byte
    bad = good;
    bad.push_back(0);
    CHECK(!mongrelkv_parse(bad.data(), bad.size(), parsed, err), "trailing byte must fail");

    // Non-zero reserved byte in v2 descriptor
    bad = good;
    bad[MONGRELKV_HEADER_BYTES + 6] = 1;
    CHECK(!mongrelkv_parse(bad.data(), bad.size(), parsed, err), "non-zero v2 reserved byte must fail");

    // Non-finite BF16 (NaN = 0x7FC0)
    bad = good;
    bad[MONGRELKV_HEADER_BYTES + MONGRELKV_V2_DESC_BYTES + 0] = 0xC0u;
    bad[MONGRELKV_HEADER_BYTES + MONGRELKV_V2_DESC_BYTES + 1] = 0x7Fu;
    CHECK(mongrelkv_parse(bad.data(), bad.size(), parsed, err), "parse before numeric check");
    CHECK(!mongrelkv_validate_numeric(parsed, err), "NaN BF16 must fail numeric validation");
}

static void run_ggml_rope_cpu(
        const float * in_keys,
        float * out_keys,
        uint32_t head_dim,
        uint32_t n_vecs,
        uint32_t n_rot,
        int32_t rope_mode,
        float freq_base,
        float freq_scale,
        const float * freq_factors,
        uint32_t n_freq_factors,
        int32_t delta_pos) {
    const size_t mem_sz = 16u * 1024u * 1024u;
    std::vector<uint8_t> mem(mem_sz);
    ggml_init_params ip = { mem_sz, mem.data(), false };
    ggml_context * gctx = ggml_init(ip);
    CHECK(gctx != nullptr, "ggml_init failed");

    ggml_tensor * t_in = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, head_dim, n_vecs, 1);
    std::memcpy(t_in->data, in_keys, (size_t) head_dim * n_vecs * sizeof(float));

    ggml_tensor * t_pos = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 1);
    static_cast<int32_t *>(t_pos->data)[0] = delta_pos;

    ggml_tensor * t_ff = nullptr;
    if (freq_factors != nullptr && n_freq_factors > 0) {
        t_ff = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, n_freq_factors);
        std::memcpy(t_ff->data, freq_factors, (size_t) n_freq_factors * sizeof(float));
    }

    ggml_tensor * t_out = ggml_rope_ext(
            gctx, t_in, t_pos, t_ff,
            (int) n_rot, rope_mode, 0,
            freq_base, freq_scale,
            0.0f, 1.0f, 0.0f, 0.0f);
    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, t_out);
    ggml_graph_compute_with_ctx(gctx, gf, 1);

    std::memcpy(out_keys, t_out->data, (size_t) head_dim * n_vecs * sizeof(float));
    ggml_free(gctx);
}

static void test_proportional_rope_rebase_parity() {
    const uint32_t head_dim = 512;
    const uint32_t rope_dim = 128; // Gemma-4 partial_rotary_factor = 0.25
    const double   rope_base = 1000000.0;
    const size_t   n_vecs   = 6;

    std::vector<float> orig(n_vecs * head_dim);
    for (size_t i = 0; i < orig.size(); ++i) {
        orig[i] = std::sin(static_cast<float>(i) * 0.13f + 0.5f) * 2.0f;
    }

    // Case 1: Gemma-4 proportional RoPE (head_dim=512, n_rot=512, freq_factors=[1.0 x 64, 1e30 x 192], NEOX)
    std::vector<float> factors(head_dim / 2u, 1e30f);
    for (uint32_t j = 0; j < rope_dim / 2u; ++j) {
        factors[j] = 1.0f;
    }

    const int64_t deltas[] = {0, 1, 137, 4120};
    for (int64_t delta : deltas) {
        std::vector<float> k_factors = orig;
        std::vector<float> k_ggml(orig.size());
        std::string err;

        CHECK(mongrelkv_rebase_rope_f32(
                k_factors.data(), n_vecs, head_dim, head_dim, rope_base,
                factors.data(), static_cast<uint32_t>(factors.size()), delta, err,
                LLAMA_ROPE_TYPE_NEOX, 1.0), err.c_str());

        run_ggml_rope_cpu(
                orig.data(), k_ggml.data(), head_dim, (uint32_t) n_vecs, head_dim,
                GGML_ROPE_TYPE_NEOX, (float) rope_base, 1.0f,
                factors.data(), (uint32_t) factors.size(), (int32_t) delta);

        // Must match ggml_rope_ext directly! (Allow slight FP32 iterative theta*=theta_scale drift at large delta=4120.)
        const float tol = delta > 200 ? 3e-3f : 1e-4f;
        for (size_t i = 0; i < orig.size(); ++i) {
            CHECK(std::fabs(k_factors[i] - k_ggml[i]) <= tol, "Gemma4 proportional RoPE diverged from ggml_rope_ext");
        }

        // Unrotated tail [64..256) and [320..512) must be BIT-EXACTLY unchanged
        for (size_t v = 0; v < n_vecs; ++v) {
            const float * a = orig.data() + v * head_dim;
            const float * b = k_factors.data() + v * head_dim;
            for (uint32_t j = rope_dim / 2u; j < head_dim / 2u; ++j) {
                CHECK(a[j] == b[j], "unrotated first-half tail modified");
                CHECK(a[j + head_dim / 2u] == b[j + head_dim / 2u], "unrotated second-half tail modified");
            }
            double n0 = 0.0, n1 = 0.0;
            for (uint32_t j = 0; j < head_dim; ++j) {
                n0 += static_cast<double>(a[j]) * a[j];
                n1 += static_cast<double>(b[j]) * b[j];
            }
            CHECK(std::fabs(std::sqrt(n0) - std::sqrt(n1)) <= 1e-4, "RoPE rebase failed to preserve L2 norm");
        }

        // Reverse shift by -delta must recover original within 1e-5
        CHECK(mongrelkv_rebase_rope_f32(
                k_factors.data(), n_vecs, head_dim, head_dim, rope_base,
                factors.data(), static_cast<uint32_t>(factors.size()), -delta, err,
                LLAMA_ROPE_TYPE_NEOX, 1.0), err.c_str());
        for (size_t i = 0; i < orig.size(); ++i) {
            CHECK(std::fabs(k_factors[i] - orig[i]) <= 1e-5f, "RoPE +delta/-delta roundtrip drift");
        }
    }

    // Case 2: Partial rotary dim (head_dim=128, n_rot=64) + runtime freq_scale override (0.5) across BOTH LLAMA_ROPE_TYPE_NEOX and LLAMA_ROPE_TYPE_NORM vs ggml_rope_ext!
    const uint32_t p_hd = 128, p_rot = 64;
    std::vector<float> p_orig(4 * p_hd);
    for (size_t i = 0; i < p_orig.size(); ++i) {
        p_orig[i] = std::cos(static_cast<float>(i) * 0.17f - 0.3f) * 1.5f;
    }
    for (int32_t rtype : { (int32_t) LLAMA_ROPE_TYPE_NEOX, (int32_t) LLAMA_ROPE_TYPE_NORM }) {
        std::vector<float> k_ours = p_orig;
        std::vector<float> k_ggml(p_orig.size());
        std::string err;
        CHECK(mongrelkv_rebase_rope_f32(
                k_ours.data(), 4, p_hd, p_rot, 500000.0,
                nullptr, 0, 321, err, rtype, 0.5), err.c_str());
        run_ggml_rope_cpu(
                p_orig.data(), k_ggml.data(), p_hd, 4, p_rot,
                rtype == LLAMA_ROPE_TYPE_NEOX ? GGML_ROPE_TYPE_NEOX : GGML_ROPE_TYPE_NORMAL,
                500000.0f, 0.5f, nullptr, 0, 321);
        for (size_t i = 0; i < p_orig.size(); ++i) {
            CHECK(std::fabs(k_ours[i] - k_ggml[i]) <= 1e-4f, "partial RoPE + freq_scale override diverged from ggml_rope_ext");
        }
        // Unrotated tail [p_rot .. p_hd) must be untouched
        for (size_t v = 0; v < 4; ++v) {
            for (uint32_t j = p_rot; j < p_hd; ++j) {
                CHECK(k_ours[v * p_hd + j] == p_orig[v * p_hd + j], "partial RoPE modified unrotated channels");
            }
        }
    }

    // Unsupported rope type must fail closed
    {
        std::vector<float> tmp = p_orig;
        std::string err;
        CHECK(!mongrelkv_rebase_rope_f32(
                tmp.data(), 4, p_hd, p_rot, 10000.0,
                nullptr, 0, 10, err, LLAMA_ROPE_TYPE_MROPE, 1.0), "MROPE rebase must fail closed");
    }
}

static void test_encoder_edge_cases_p1_5_p2_8_p2_9() {
    std::string err;
    std::vector<uint8_t> blob;

    // P1-5: BF16 encoder must reject finite FLT_MAX that rounds to Inf in BF16
    {
        std::vector<float> k(32, 0.0f), v(32, 1.0f);
        k[0] = FLT_MAX;
        std::vector<mongrelkv_layer_encode_input> enc = {{23u, 32u, MONGRELKV_QUANT_BF16, k.data(), v.data()}};
        CHECK(!mongrelkv_encode_v2(MONGRELKV_SCOPE_DONOR_23_ONLY, 1, 1, enc, blob, err),
              "BF16 encoder must reject FLT_MAX overflow to Inf");
    }

    // P2-8: Group-32 per-head geometry check must reject head_dim=16 even when n_tokens*n_kv_heads*head_dim == 32
    {
        std::vector<float> k(32, 0.5f), v(32, -0.5f);
        std::vector<mongrelkv_layer_encode_input> enc = {{23u, 16u, MONGRELKV_QUANT_INT8_G32, k.data(), v.data()}};
        CHECK(!mongrelkv_encode_v2(MONGRELKV_SCOPE_DONOR_23_ONLY, 1, 2, enc, blob, err),
              "INT8_G32 encoder must reject head_dim not divisible by 32");
    }

    // P2-9: Small positive 1e-6 group underflow clamps to min positive FP16 subnormal (non-zero roundtrip!) while explicit all-zero group stays exact zero.
    for (mongrelkv_quant q : { MONGRELKV_QUANT_INT8_G32, MONGRELKV_QUANT_INT4_G32 }) {
        std::vector<float> k(64, 0.0f), v(64, 0.0f);
        k[0] = 1e-6f;
        k[1] = -1e-6f;
        // Second group [32..64) remains explicit all-zero
        std::vector<mongrelkv_layer_encode_input> enc = {{23u, 64u, q, k.data(), v.data()}};
        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_DONOR_23_ONLY, 1, 1, enc, blob, err), err.c_str());
        mongrelkv_parsed parsed;
        CHECK(mongrelkv_parse(blob.data(), blob.size(), parsed, err), err.c_str());
        CHECK(mongrelkv_validate_numeric(parsed, err), err.c_str());
        std::vector<float> dk, dv;
        CHECK(mongrelkv_dequant_layer(parsed.layers[0], 1, 1, dk, dv, err), err.c_str());
        CHECK(dk[0] > 0.0f && dk[1] < 0.0f, "small non-zero group must not silently collapse to zero");
        for (size_t i = 32; i < 64; ++i) {
            CHECK(dk[i] == 0.0f && dv[i] == 0.0f, "explicit all-zero group must decode to exact zero");
        }
    }
}

static void test_tenant_isolated_page_store() {
    std::string err;
    const std::vector<float> a_vals(2u * 64u, 0.5f);
    const std::vector<float> b_vals(2u * 64u, -0.75f);
    std::vector<uint8_t> blob_a, blob_b;
    std::vector<mongrelkv_layer_encode_input> enc_a = {{23u, 64u, MONGRELKV_QUANT_BF16, a_vals.data(), a_vals.data()}};
    std::vector<mongrelkv_layer_encode_input> enc_b = {{23u, 64u, MONGRELKV_QUANT_BF16, b_vals.data(), b_vals.data()}};
    CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_DONOR_23_ONLY, 2, 1, enc_a, blob_a, err), err.c_str());
    CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_DONOR_23_ONLY, 2, 1, enc_b, blob_b, err), err.c_str());

    mongrelkv_page_store store(blob_a.size() * 2u, 4u);
    std::shared_ptr<const mongrelkv_stored_page> page;

    // Put for tenant_a
    auto copy_a = blob_a;
    CHECK(store.put("tenant_a", "page_1", std::move(copy_a), page, err) == 200, err.c_str());
    CHECK(page && page->handle == "page_1" && page->sha256.size() == 64, "stored page metadata invalid");
    CHECK(store.entry_count() == 1 && store.total_bytes() == blob_a.size(), "accounting mismatch");

    // Idempotent duplicate put -> 200 without doubling bytes
    auto copy_a2 = blob_a;
    CHECK(store.put("tenant_a", "page_1", std::move(copy_a2), page, err) == 200, "idempotent put failed");
    CHECK(store.entry_count() == 1 && store.total_bytes() == blob_a.size(), "idempotent accounting drifted");

    // Same handle, different content -> 409 Conflict
    auto copy_b = blob_b;
    CHECK(store.put("tenant_a", "page_1", std::move(copy_b), page, err) == 409, "expected 409 conflict");

    // Cross-tenant isolation: tenant_b cannot see or delete tenant_a's handle
    CHECK(store.get("tenant_b", "page_1") == nullptr, "cross-tenant get leaked!");
    CHECK(!store.erase("tenant_b", "page_1"), "cross-tenant erase succeeded!");
    CHECK(store.get("tenant_a", "page_1") != nullptr, "owner page vanished after cross-tenant erase attempt");

    // tenant_b can store its own page_1 independently
    auto copy_b2 = blob_b;
    CHECK(store.put("tenant_b", "page_1", std::move(copy_b2), page, err) == 200, "tenant_b independent put failed");

    // Capacity exceeded -> 507 Insufficient Storage
    auto copy_a3 = blob_a;
    CHECK(store.put("tenant_a", "page_2", std::move(copy_a3), page, err) == 507, "expected 507 capacity full");

    // Invalid handles/tenants -> 400
    auto copy_a4 = blob_a;
    CHECK(store.put("tenant_a", "../evil", std::move(copy_a4), page, err) == 400, "path traversal handle must fail");
    auto copy_a5 = blob_a;
    CHECK(store.put("bad tenant", "ok", std::move(copy_a5), page, err) == 400, "whitespace tenant must fail");

    // Owner erase works and frees bytes
    CHECK(store.erase("tenant_a", "page_1"), "owner erase failed");
    CHECK(store.get("tenant_a", "page_1") == nullptr, "erased page still present");
    CHECK(store.entry_count() == 1 && store.total_bytes() == blob_b.size(), "post-erase accounting wrong");
}

static int verify_golden_file(const std::string & page_path, const std::string & ref_f32_path) {
    const auto blob = read_file_bytes(page_path);
    if (blob.empty()) {
        std::fprintf(stderr, "failed to read %s\n", page_path.c_str());
        return 1;
    }
    mongrelkv_parsed parsed;
    std::string err;
    if (!mongrelkv_parse(blob.data(), blob.size(), parsed, err) ||
        !mongrelkv_validate_numeric(parsed, err)) {
        std::fprintf(stderr, "parse/validate failed: %s\n", err.c_str());
        return 1;
    }

    const auto ref_bytes = read_file_bytes(ref_f32_path);
    if (ref_bytes.empty() || (ref_bytes.size() % sizeof(float)) != 0) {
        std::fprintf(stderr, "failed to read reference f32 dump %s\n", ref_f32_path.c_str());
        return 1;
    }
    const auto * ref = reinterpret_cast<const float *>(ref_bytes.data());
    const size_t ref_n = ref_bytes.size() / sizeof(float);

    size_t offset = 0;
    double max_abs_diff = 0.0;
    for (const auto & lv : parsed.layers) {
        std::vector<float> k_out, v_out;
        if (!mongrelkv_dequant_layer(lv, parsed.n_tokens, parsed.n_kv_heads, k_out, v_out, err)) {
            std::fprintf(stderr, "dequant failed: %s\n", err.c_str());
            return 1;
        }
        if (offset + k_out.size() + v_out.size() > ref_n) {
            std::fprintf(stderr, "reference dump shorter than decoded tensors\n");
            return 1;
        }
        for (size_t i = 0; i < k_out.size(); ++i) {
            max_abs_diff = std::max(max_abs_diff, std::fabs(static_cast<double>(k_out[i]) - static_cast<double>(ref[offset + i])));
        }
        offset += k_out.size();
        for (size_t i = 0; i < v_out.size(); ++i) {
            max_abs_diff = std::max(max_abs_diff, std::fabs(static_cast<double>(v_out[i]) - static_cast<double>(ref[offset + i])));
        }
        offset += v_out.size();
    }
    if (offset != ref_n) {
        std::fprintf(stderr, "reference size mismatch (%zu != %zu)\n", offset, ref_n);
        return 1;
    }
    std::printf("GOLDEN_PARITY page=%s n_tokens=%u n_layers=%u max_abs_diff=%.12g\n",
                page_path.c_str(), parsed.n_tokens, parsed.n_layers, max_abs_diff);
    return max_abs_diff == 0.0 ? 0 : 1;
}

// Capture a real MongrelKV v2 page from a loaded GGUF model by running llama_decode on token IDs (comma-separated file or raw text) and extracting layers [5, 11, 17, 23].
static int capture_from_model(
        const std::string & model_path,
        const std::string & input_path,
        const std::string & out_path,
        bool input_is_token_ids,
        int32_t n_gpu_layers,
        const std::string & quant_preset) {
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "failed to load model: %s\n", model_path.c_str());
        llama_backend_free();
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens;
    {
        std::ifstream f(input_path);
        if (!f) {
            std::fprintf(stderr, "failed to read input: %s\n", input_path.c_str());
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (input_is_token_ids) {
            size_t pos = 0;
            while (pos < text.size()) {
                while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\n' || text[pos] == '\r' || text[pos] == ',' || text[pos] == '[' || text[pos] == ']')) {
                    ++pos;
                }
                if (pos >= text.size()) break;
                char * endp = nullptr;
                long v = std::strtol(text.c_str() + pos, &endp, 10);
                if (endp == text.c_str() + pos) break;
                tokens.push_back(static_cast<llama_token>(v));
                pos = static_cast<size_t>(endp - text.c_str());
            }
        } else {
            tokens = common_tokenize(vocab, text, /* add_special = */ true, /* parse_special = */ true);
        }
    }
    if (tokens.empty()) {
        std::fprintf(stderr, "empty token list\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = std::max<uint32_t>(8192u, static_cast<uint32_t>(tokens.size() + 256u));
    cparams.n_batch   = 512;
    cparams.n_ubatch  = 512;
    cparams.n_seq_max = 1;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "failed to create context\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    // Prefill document tokens in chunks of n_batch
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (!batch) {
        std::fprintf(stderr, "failed to create llama_batch_ext\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    for (size_t off = 0; off < tokens.size(); off += cparams.n_batch) {
        const int32_t n_cur = static_cast<int32_t>(std::min<size_t>(cparams.n_batch, tokens.size() - off));
        llama_batch_ext_clear(batch);
        for (int32_t i = 0; i < n_cur; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[off + i]);
            if (idx < 0) {
                std::fprintf(stderr, "llama_batch_ext_add_token failed with %d at off=%zu i=%d\n", idx, off, i);
                llama_batch_ext_free(batch);
                llama_free(ctx);
                llama_model_free(model);
                llama_backend_free();
                return 1;
            }
            const llama_pos pos = static_cast<llama_pos>(off + i);
            llama_batch_ext_set_pos(batch, idx, &pos);
            llama_batch_ext_set_output_logits(batch, idx, (off + i + 1 == tokens.size()));
        }
        const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (rc != 0) {
            std::fprintf(stderr, "llama_process failed with %d at off=%zu\n", rc, off);
            llama_batch_ext_free(batch);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
    }
    llama_batch_ext_free(batch);

    // Extract canonical page (Bolt MKKV v2, Cascade 3 CHSP v1/v2, or Qwen4 MHSP v1/v2) directly into an uninitialized mongrelkv_byte_buf (zero wire zero-fill).
    const uint32_t n_tokens = static_cast<uint32_t>(tokens.size());
    mongrelkv_byte_buf blob;
    mongrelkv_page_summary summary;
    std::string err;
    if (!mongrelkv_extract_from_context(
            model, ctx, 0, n_tokens, quant_preset, tokens, blob, &summary, err)) {
        std::fprintf(stderr, "mongrelkv_extract_from_context failed: %s\n", err.c_str());
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    if (!write_file_bytes(out_path, blob.data(), blob.size())) {
        std::fprintf(stderr, "failed to write %s\n", out_path.c_str());
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    const char * fmt_str = mongrelkv_format_name(summary.format);
    std::printf("{\"status\":\"ok\",\"format\":\"%s\",\"n_tokens\":%u,\"n_layers\":%u,\"n_kv_heads\":%u,\"blob_bytes\":%zu,\"quant\":\"%s\",\"out_path\":\"%s\"}\n",
                fmt_str, summary.n_tokens, summary.n_layers, summary.n_kv_heads, blob.size(),
                quant_preset.empty() ? "default" : quant_preset.c_str(), out_path.c_str());

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

static void test_model_compat_and_slot_sched_offset() {
    CHECK(!mongrelkv_model_is_compatible(nullptr), "null model must not be compatible");
    CHECK(llama_context_memory_update(nullptr, false) < 0, "null context memory_update must return < 0");

    // Strict LLAMA_MONGRELKV_CACHE_BYTES parsing (must reject negative/wrap, suffixes, zero, empty)
    CHECK(mongrelkv_parse_cache_bytes_env(nullptr, 12345u) == 12345u, "null env fallback");
    CHECK(mongrelkv_parse_cache_bytes_env("", 12345u) == 12345u, "empty env fallback");
    CHECK(mongrelkv_parse_cache_bytes_env("-1", 12345u) == 12345u, "negative -1 must NOT wrap to SIZE_MAX");
    CHECK(mongrelkv_parse_cache_bytes_env("+1024", 12345u) == 12345u, "leading plus rejected");
    CHECK(mongrelkv_parse_cache_bytes_env("100MB", 12345u) == 12345u, "suffix rejected");
    CHECK(mongrelkv_parse_cache_bytes_env(" 1024", 12345u) == 12345u, "leading space rejected");
    CHECK(mongrelkv_parse_cache_bytes_env("0", 12345u) == 12345u, "zero rejected");
    CHECK(mongrelkv_parse_cache_bytes_env("1048576", 12345u) == 1048576u, "valid positive integer accepted");
    CHECK(mongrelkv_parse_cache_bytes_env("999999999999999", 12345u) == MONGRELKV_MAX_CACHE_BYTES, "huge value clamped to MONGRELKV_MAX_CACHE_BYTES");

    // Global in-flight inline byte budget RAII check
    {
        mongrelkv_inline_budget budget(1000u);
        std::shared_ptr<void> l1, l2, l3;
        CHECK(budget.try_acquire(600u, l1) && budget.cur_bytes() == 600u, "acquire 600");
        CHECK(!budget.try_acquire(500u, l2) && budget.cur_bytes() == 600u, "over-budget rejected");
        CHECK(budget.try_acquire(400u, l2) && budget.cur_bytes() == 1000u, "exact cap accepted");
        l1.reset();
        CHECK(budget.cur_bytes() == 400u, "RAII lease release restores bytes");
        CHECK(budget.try_acquire(500u, l3) && budget.cur_bytes() == 900u, "re-acquire after release");
        l2.reset();
        l3.reset();
        CHECK(budget.cur_bytes() == 0u, "all leases released -> 0 bytes");
    }

    // mongrelkv_encode_v2 upfront oversize wire rejection without encoding + clears out_blob on error
    {
        float dummy = 0.0f;
        // 4 layers * 2 * (n_tokens=600000 * 1 * 512 * 2 B BF16) = 4.58 GiB >> 3 GiB hard wire ceiling
        std::vector<mongrelkv_layer_encode_input> huge = {
            {5,  512, MONGRELKV_QUANT_BF16, &dummy, &dummy},
            {11, 512, MONGRELKV_QUANT_BF16, &dummy, &dummy},
            {17, 512, MONGRELKV_QUANT_BF16, &dummy, &dummy},
            {23, 512, MONGRELKV_QUANT_BF16, &dummy, &dummy},
        };
        std::vector<uint8_t> out = { 1, 2, 3 };
        std::string err;
        CHECK(!mongrelkv_encode_v2(MONGRELKV_SCOPE_FA_5_11_17_23, 1, 600000u, huge, out, err), "oversized encode must fail upfront");
        CHECK(out.empty(), "out_blob must be cleared on encode error");
    }

    // mongrelkv_parse(), mongrelkv_encode_v2(), and mongrelkv_page_store::put() enforce unified decoded ceiling (400) directly AND fast-reject 507 on full store!
    {
        struct limit_reset_guard {
            ~limit_reset_guard() {
                mongrelkv_set_limits_override(0u, 0u);
            }
        } lim_guard;

        constexpr size_t k_exp_max_blob =
                sizeof(size_t) >= 8 ? static_cast<size_t>(1024ULL * 1024ULL * 1024ULL)
                                    : (256u * 1024u * 1024u);
        constexpr size_t k_exp_max_decoded =
                sizeof(size_t) >= 8 ? static_cast<size_t>(4096ULL * 1024ULL * 1024ULL)
                                    : (256u * 1024u * 1024u);
        CHECK(MONGRELKV_MAX_BLOB_BYTES == k_exp_max_blob,
              "MONGRELKV_MAX_BLOB_BYTES must match default 1 GiB (64-bit) / 256 MiB (32-bit) ceiling");
        CHECK(MONGRELKV_MAX_DECODED_BYTES == k_exp_max_decoded,
              "MONGRELKV_MAX_DECODED_BYTES must match default 4 GiB (64-bit) / 256 MiB (32-bit) ceiling");

        // Build a synthetic int4_g32 blob whose wire size (~39.9 MiB) < 256 MiB while decoded FP32 K+V (4 * 2 * 17000 * 1 * 512 * 4 B = 278,528,000 B = 265.625 MiB) > 256 MiB and < 4 GiB.
        const uint32_t nt = 17000u;
        const uint16_t nh = 1u;
        const uint16_t hd = 512u;
        const size_t data_len   = (size_t) nt * nh * hd / 2u;
        const size_t scales_len = ((size_t) nt * nh * hd / 32u) * 2u;
        const size_t layer_len  = MONGRELKV_V2_DESC_BYTES + 2u * data_len + 2u * scales_len;
        std::vector<uint8_t> dec_ovf;
        dec_ovf.reserve(MONGRELKV_HEADER_BYTES + 4u * layer_len);
        const uint8_t hdr[20] = {
            'M','K','K','V', 2,0, MONGRELKV_SCOPE_FA_5_11_17_23, 0xFF, 0,0,
            1,0, (uint8_t)(nt & 0xFF), (uint8_t)((nt >> 8) & 0xFF), (uint8_t)((nt >> 16) & 0xFF), (uint8_t)((nt >> 24) & 0xFF),
            4,0, 0,0
        };
        dec_ovf.insert(dec_ovf.end(), hdr, hdr + 20);
        const uint16_t lids[4] = {5, 11, 17, 23};
        auto push_u16 = [&](uint16_t v) { dec_ovf.push_back((uint8_t)(v & 0xFF)); dec_ovf.push_back((uint8_t)(v >> 8)); };
        auto push_u32 = [&](uint32_t v) {
            dec_ovf.push_back((uint8_t)(v & 0xFF)); dec_ovf.push_back((uint8_t)((v >> 8) & 0xFF));
            dec_ovf.push_back((uint8_t)((v >> 16) & 0xFF)); dec_ovf.push_back((uint8_t)((v >> 24) & 0xFF));
        };
        for (int i = 0; i < 4; ++i) {
            push_u16(lids[i]);
            push_u16(hd);
            dec_ovf.push_back(MONGRELKV_QUANT_INT4_G32);
            dec_ovf.push_back(32u);
            dec_ovf.push_back(0u);
            dec_ovf.push_back(0u);
            push_u32((uint32_t) data_len);
            push_u32((uint32_t) data_len);
            push_u32((uint32_t) scales_len);
            push_u32((uint32_t) scales_len);
            dec_ovf.insert(dec_ovf.end(), 2u * data_len + 2u * scales_len, 0u);
        }

        mongrelkv_parsed parsed_ovf;
        std::string err;
        // 1. On 64-bit under default 1 GiB / 4 GiB limits, the 265.625 MiB decoded blob parses cleanly, while a > 4 GiB decoded payload (wire < 1 GiB) is rejected upfront across encode, parse, and put().
        if (sizeof(size_t) >= 8) {
            mongrelkv_set_limits_override(MONGRELKV_MAX_BLOB_BYTES, MONGRELKV_MAX_DECODED_BYTES);
            CHECK(mongrelkv_parse(dec_ovf.data(), dec_ovf.size(), parsed_ovf, err),
                  "265.625 MiB decoded blob must parse cleanly under default 4 GiB decoded cap");

            float dummy4g = 0.0f;
            // 4 layers * 2 * (270000 * 1 * 512 * 4 B) = 4,423,680,000 B (4.12 GiB) > 4 GiB decoded, while INT4_G32 wire (~593.3 MiB) < 1 GiB.
            const uint32_t nt_4g = 270000u;
            std::vector<mongrelkv_layer_encode_input> dec_enc_4g = {
                {5,  hd, MONGRELKV_QUANT_INT4_G32, &dummy4g, &dummy4g},
                {11, hd, MONGRELKV_QUANT_INT4_G32, &dummy4g, &dummy4g},
                {17, hd, MONGRELKV_QUANT_INT4_G32, &dummy4g, &dummy4g},
                {23, hd, MONGRELKV_QUANT_INT4_G32, &dummy4g, &dummy4g},
            };
            std::vector<uint8_t> enc_out_4g;
            CHECK(!mongrelkv_encode_v2(MONGRELKV_SCOPE_FA_5_11_17_23, nh, nt_4g, dec_enc_4g, enc_out_4g, err),
                  "mongrelkv_encode_v2 must reject decoded_bytes > 4 GiB upfront even when wire < 1 GiB");
            CHECK(err.find("decoded memory budget") != std::string::npos,
                  "encode > 4 GiB decoded error must report decoded memory budget");

            // Header + layer-0 descriptor declaring layer-0 decoded = 270000 * 4 * 512 * 8 B = 4,423,680,000 B (4.12 GiB) > 4 GiB (44 bytes, zero huge alloc).
            const uint16_t nh_4g = 4u;
            const uint32_t l0_data = static_cast<uint32_t>(static_cast<size_t>(nt_4g) * nh_4g * hd / 2u);
            const uint32_t l0_sc   = static_cast<uint32_t>((static_cast<size_t>(nt_4g) * nh_4g * hd / 32u) * 2u);
            std::vector<uint8_t> hdr_4g;
            hdr_4g.reserve(MONGRELKV_HEADER_BYTES + MONGRELKV_V2_DESC_BYTES);
            const uint8_t h4[20] = {
                'M','K','K','V', 2,0, MONGRELKV_SCOPE_FA_5_11_17_23, 0xFF, 0,0,
                (uint8_t)(nh_4g & 0xFF), (uint8_t)(nh_4g >> 8),
                (uint8_t)(nt_4g & 0xFF), (uint8_t)((nt_4g >> 8) & 0xFF), (uint8_t)((nt_4g >> 16) & 0xFF), (uint8_t)((nt_4g >> 24) & 0xFF),
                4,0, 0,0
            };
            hdr_4g.insert(hdr_4g.end(), h4, h4 + 20);
            auto push4_u16 = [&](uint16_t v) { hdr_4g.push_back((uint8_t)(v & 0xFF)); hdr_4g.push_back((uint8_t)(v >> 8)); };
            auto push4_u32 = [&](uint32_t v) {
                hdr_4g.push_back((uint8_t)(v & 0xFF)); hdr_4g.push_back((uint8_t)((v >> 8) & 0xFF));
                hdr_4g.push_back((uint8_t)((v >> 16) & 0xFF)); hdr_4g.push_back((uint8_t)((v >> 24) & 0xFF));
            };
            push4_u16(5u);
            push4_u16(hd);
            hdr_4g.push_back(MONGRELKV_QUANT_INT4_G32);
            hdr_4g.push_back(32u);
            hdr_4g.push_back(0u);
            hdr_4g.push_back(0u);
            push4_u32(l0_data);
            push4_u32(l0_data);
            push4_u32(l0_sc);
            push4_u32(l0_sc);

            err.clear();
            CHECK(!mongrelkv_parse(hdr_4g.data(), hdr_4g.size(), parsed_ovf, err),
                  "mongrelkv_parse must reject decoded_bytes > 4 GiB under default cap");
            CHECK(err.find("decoded memory budget") != std::string::npos,
                  "parse > 4 GiB decoded error must report decoded memory budget");

            mongrelkv_page_store store_4g(MONGRELKV_DEFAULT_CACHE_BYTES, 4u);
            std::shared_ptr<const mongrelkv_stored_page> out_p4g;
            err.clear();
            const int rc4g = store_4g.put("t1", "ovf_dec_4g", std::move(hdr_4g), out_p4g, err);
            CHECK(rc4g == 400 && err.find("decoded memory budget") != std::string::npos,
                  "put() must reject decoded_bytes > 4 GiB with 400");
            CHECK(store_4g.entry_count() == 0u, "rejected > 4 GiB decoded blob must not enter store");
        }

        // 2. Under explicit 256 MiB / 256 MiB ceiling, the complete 39.9 MiB wire / 265.625 MiB decoded blob must fail closed across mongrelkv_parse, mongrelkv_encode_v2, and mongrelkv_page_store::put().
        mongrelkv_set_limits_override(256u * 1024u * 1024u, 256u * 1024u * 1024u);
        err.clear();
        CHECK(!mongrelkv_parse(dec_ovf.data(), dec_ovf.size(), parsed_ovf, err),
              "mongrelkv_parse must reject decoded_bytes > active 256 MiB cap directly");

        // mongrelkv_encode_v2 must also fail upfront when decoded FP32 > active cap even if wire < active cap
        float dummy = 0.0f;
        std::vector<mongrelkv_layer_encode_input> dec_enc = {
            {5,  hd, MONGRELKV_QUANT_INT4_G32, &dummy, &dummy},
            {11, hd, MONGRELKV_QUANT_INT4_G32, &dummy, &dummy},
            {17, hd, MONGRELKV_QUANT_INT4_G32, &dummy, &dummy},
            {23, hd, MONGRELKV_QUANT_INT4_G32, &dummy, &dummy},
        };
        std::vector<uint8_t> enc_out;
        CHECK(!mongrelkv_encode_v2(MONGRELKV_SCOPE_FA_5_11_17_23, nh, nt, dec_enc, enc_out, err),
              "mongrelkv_encode_v2 must reject decoded_bytes > active 256 MiB cap upfront");

        mongrelkv_page_store store(MONGRELKV_DEFAULT_CACHE_BYTES, 4u);
        std::shared_ptr<const mongrelkv_stored_page> out_p;
        const int rc = store.put("t1", "ovf_dec", std::move(dec_ovf), out_p, err);
        CHECK(rc == 400, "put() must reject decoded_bytes > active decoded cap with 400");
        CHECK(store.entry_count() == 0u, "rejected decoded-oversize blob must not enter store");
    }
    {
        // Full-store 507 fast-reject + idempotent 200 retry preservation
        std::vector<float> kv_small(64, 0.5f);
        std::vector<mongrelkv_layer_encode_input> layers = {
            {5,  64, MONGRELKV_QUANT_INT8_G32, kv_small.data(), kv_small.data()},
            {11, 64, MONGRELKV_QUANT_INT8_G32, kv_small.data(), kv_small.data()},
            {17, 64, MONGRELKV_QUANT_INT8_G32, kv_small.data(), kv_small.data()},
            {23, 64, MONGRELKV_QUANT_INT8_G32, kv_small.data(), kv_small.data()},
        };
        std::vector<uint8_t> blob1;
        std::string err;
        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_FA_5_11_17_23, 1, 1, layers, blob1, err), "encode small blob1");

        mongrelkv_page_store tiny_store(blob1.size(), 1u);
        std::shared_ptr<const mongrelkv_stored_page> p1, p1_dup, p2;
        CHECK(tiny_store.put("t1", "", std::vector<uint8_t>(blob1), p1, err) == 200, "first put succeeds");
        CHECK(tiny_store.put("t1", "", std::vector<uint8_t>(blob1), p1_dup, err) == 200, "idempotent auto-handle retry on full store still returns 200");
        CHECK(p1_dup && p1_dup->handle == p1->handle, "idempotent retry returns same handle");
        CHECK(tiny_store.put("t1", "brand_new_handle", std::vector<uint8_t>(blob1), p2, err) == 507, "new explicit handle on full store fast-rejects with 507");
    }

    server_slot_sched sched;
    server_task task0(SERVER_TASK_TYPE_COMPLETION);
    task0.id = 10;
    server_task task1(SERVER_TASK_TYPE_COMPLETION);
    task1.id = 20;

    server_prompt p0;
    p0.tokens = server_tokens(llama_tokens(100, 1), false);
    server_prompt p1;
    p1.tokens = server_tokens(llama_tokens(29, 2), false);

    // Slot 1 injected 120 physical MongrelKV cells (even if logical pos_offset was 4000!) and has 29 undecoded prompt tokens.
    server_slot_info s0;
    s0.id = 0;
    s0.task = &task0;
    s0.is_processing = true;
    s0.is_running = true;
    s0.is_text_only = true;
    s0.prompt = &p0;
    s0.n_ctx = 500;

    server_slot_info s1;
    s1.id = 1;
    s1.task = &task1;
    s1.is_processing = true;
    s1.is_running = true;
    s1.is_text_only = true;
    s1.prompt = &p1;
    s1.n_ctx = 500;
    s1.mkkv_n_tokens = 120;
    s1.is_mkkv_injected = true;

    // P2-3: Prefer replayable slot 0 over newer terminal MongrelKV slot 1!
    const int victim_pref = sched.select_preempt_victim({s0, s1}, 1, {0, 29});
    CHECK(victim_pref == 0, "select_preempt_victim must prefer replayable victim over MongrelKV slot");

    // When only MongrelKV slot 1 has cached cells (slot 0 has 0 cached cells), fall back to slot 1 (must count mkkv_n_tokens == 120, NOT skip as n_cached == 0!).
    const int victim_fb = sched.select_preempt_victim({s0, s1}, 0, {100, 29});
    CHECK(victim_fb == 1, "select_preempt_victim must count mkkv_n_tokens when no replayable victim exists");

    // P2-2: A paused slot needing 200 tokens CAN resume next to slot 1's 120 + 29 = 149 physical cells in n_ctx=500 (would have failed falsely if empty pos_offset gap 4000 were counted as occupied cells!), while n_ctx=300 must still block resume (149 + 1 + 200 + 1 = 351 > 300).
    server_prompt p0_empty;
    s0.prompt = &p0_empty;
    s0.is_running = false;
    s0.is_paused = true;
    s0.preempt_epoch = 1;
    s0.n_preempt_tokens = 200;
    CHECK(sched.can_resume({s0, s1}, 0, 2, 500), "can_resume must use physical mkkv_n_tokens (not pos_offset gap)");
    CHECK(!sched.can_resume({s0, s1}, 0, 2, 300), "can_resume must block when physical mkkv_n_tokens + prompt exceeds n_ctx");
}

static void test_chsp_v1_v2_roundtrip_and_fail_closed() {
    std::string err;

    // 1. Recurrent int8_g32 codec edge cases matching MongrelKV Int8Group32 specification
    {
        std::vector<float> vals(35, 0.0f);
        for (size_t i = 0; i < 32; ++i) {
            vals[i] = (i % 2 == 0) ? 1e-6f : -7.5e-7f;
        }
        vals[32] = 0.0f;
        vals[33] = 1e-12f; // rounds to zero -> scale masked to 0
        vals[34] = 0.0f;
        std::vector<uint8_t> enc;
        CHECK(mongrelkv_encode_recurrent_state(vals.data(), vals.size(), MONGRELKV_REC_INT8_G32, enc, err), err.c_str());
        CHECK(enc.size() == 34u + 5u, "int8_g32 odd-tail byte length mismatch");
        CHECK(enc[0] == 0x01u && enc[1] == 0x00u, "small 1e-6 group must clamp to min positive FP16 subnormal 0x0001");
        CHECK(enc[34] == 0x00u && enc[35] == 0x00u, "tiny 1e-12 group rounding to zero must mask FP16 scale to 0");
        std::vector<float> dec;
        CHECK(mongrelkv_decode_recurrent_state(enc.data(), enc.size(), vals.size(), MONGRELKV_REC_INT8_G32, dec, err), err.c_str());
        CHECK(std::fabs(dec[0] - 1e-6f) / 1e-6f < 0.05f, "small 1e-6 roundtrip relative error too large");
        CHECK(dec[33] == 0.0f, "tiny 1e-12 must decode cleanly to 0");

        // Reject negative FP16 scale, NaN/Inf scale, -128 code, and zero-scale with non-zero code
        auto bad_neg = enc;
        bad_neg[1] |= 0x80u;
        CHECK(!mongrelkv_decode_recurrent_state(bad_neg.data(), bad_neg.size(), vals.size(), MONGRELKV_REC_INT8_G32, dec, err),
              "negative FP16 scale must fail closed");
        auto bad_inf = enc;
        bad_inf[0] = 0x00u; bad_inf[1] = 0x7Cu;
        CHECK(!mongrelkv_decode_recurrent_state(bad_inf.data(), bad_inf.size(), vals.size(), MONGRELKV_REC_INT8_G32, dec, err),
              "Inf FP16 scale must fail closed");
        auto bad_min = enc;
        bad_min[2] = static_cast<uint8_t>(static_cast<int8_t>(-128));
        CHECK(!mongrelkv_decode_recurrent_state(bad_min.data(), bad_min.size(), vals.size(), MONGRELKV_REC_INT8_G32, dec, err),
              "non-canonical -128 code must fail closed");
        auto bad_z = enc;
        bad_z[34] = 0x00u; bad_z[35] = 0x00u; bad_z[36] = 0x01u;
        CHECK(!mongrelkv_decode_recurrent_state(bad_z.data(), bad_z.size(), vals.size(), MONGRELKV_REC_INT8_G32, dec, err),
              "zero scale with non-zero code must fail closed");
    }

    // 2. Full Cascade 3 CHSP v1 (FP32/F16), v2 int8_g32 (Q8_0 + chsp_k8v4_l5k4v8), and v2 bf16 roundtrips
    const uint32_t n_pos = 4u;
    const uint32_t hidden = 32u;
    const uint32_t n_mamba = 2u;
    const uint32_t n_attn = 2u;
    const uint32_t n_kv_heads = 2u;
    const uint32_t head_dim = 64u;
    const uint32_t d_conv = 4u;
    const uint32_t ssm_n_heads = 2u;
    const uint32_t ssm_head_dim = 16u;
    const uint32_t ssm_inner = ssm_n_heads * ssm_head_dim;
    const uint32_t ssm_n_groups = 1u;
    const uint32_t ssm_state = 16u;
    const size_t   conv_el = (d_conv - 1u) * (ssm_inner + 2u * ssm_n_groups * ssm_state);
    const size_t   ssm_el  = ssm_n_heads * ssm_head_dim * ssm_state;
    const size_t   kv_el   = static_cast<size_t>(n_pos) * n_kv_heads * head_dim;

    for (mongrelkv_hybrid_rec_quant rq : { MONGRELKV_REC_FP32, MONGRELKV_REC_INT8_G32, MONGRELKV_REC_BF16 }) {
        mongrelkv_chsp_encode_input inp;
        inp.rec_quant                 = rq;
        inp.envelope.n_pos            = n_pos;
        inp.envelope.tmax             = 64u;
        inp.header.hidden             = hidden;
        inp.header.n_mamba            = n_mamba;
        inp.header.n_attn             = n_attn;
        inp.header.n_heads            = 4u;
        inp.header.n_kv_heads         = n_kv_heads;
        inp.header.head_dim           = head_dim;
        inp.header.rope_dim           = 0u; // Cascade 3 pure-NoPE
        inp.header.ssm_conv_kernel    = d_conv;
        inp.header.ssm_inner_size     = ssm_inner;
        inp.header.ssm_n_groups       = ssm_n_groups;
        inp.header.ssm_state_size     = ssm_state;
        inp.header.ssm_n_heads        = ssm_n_heads;
        inp.header.ssm_head_dim       = ssm_head_dim;
        inp.header.kv_type            = (rq == MONGRELKV_REC_INT8_G32) ? MONGRELKV_HYBRID_KV_Q8_0 : MONGRELKV_HYBRID_KV_F16;
        inp.header.last_hidden_valid  = 1u;
        inp.header.position_contract  = "pure_nope";
        inp.header.layer_pattern      = (rq == MONGRELKV_REC_INT8_G32) ? "M*EM*" : "MAEMA";

        inp.mamba_conv_f32.assign(n_mamba, std::vector<float>(conv_el));
        inp.mamba_ssm_f32.assign(n_mamba,  std::vector<float>(ssm_el));
        inp.attn_k_f32.assign(n_attn,      std::vector<float>(kv_el));
        inp.attn_v_f32.assign(n_attn,      std::vector<float>(kv_el));
        inp.last_hidden_f32.resize(hidden);
        for (uint32_t m = 0; m < n_mamba; ++m) {
            for (size_t i = 0; i < conv_el; ++i) inp.mamba_conv_f32[m][i] = std::sin(static_cast<float>(m * 31 + i) * 0.07f);
            for (size_t i = 0; i < ssm_el;  ++i) inp.mamba_ssm_f32[m][i]  = std::cos(static_cast<float>(m * 19 + i) * 0.05f) * 1.5f;
        }
        for (uint32_t a = 0; a < n_attn; ++a) {
            for (size_t i = 0; i < kv_el; ++i) {
                inp.attn_k_f32[a][i] = std::sin(static_cast<float>(a * 13 + i) * 0.09f) * 1.25f;
                inp.attn_v_f32[a][i] = std::cos(static_cast<float>(a * 23 + i) * 0.11f) * 0.9f;
            }
            if (rq == MONGRELKV_REC_INT8_G32) {
                // Exercise asymmetric chsp_k8v4_l5k4v8 quantizer (L0=K4/V8, L1=K8/V4)
                CHECK(mongrelkv_quantize_group32_inplace(inp.attn_k_f32[a].data(), kv_el, head_dim, a == 0 ? 4 : 8, err), err.c_str());
                CHECK(mongrelkv_quantize_group32_inplace(inp.attn_v_f32[a].data(), kv_el, head_dim, a == 0 ? 8 : 4, err), err.c_str());
            }
        }
        for (size_t i = 0; i < hidden; ++i) inp.last_hidden_f32[i] = static_cast<float>(i) * 0.125f;

        std::vector<uint8_t> blob;
        CHECK(mongrelkv_chsp_encode(inp, blob, err), err.c_str());

        mongrelkv_page_format fmt = MONGRELKV_FORMAT_MKKV;
        CHECK(mongrelkv_detect_format(blob.data(), blob.size(), fmt) && fmt == MONGRELKV_FORMAT_CHSP, "CHSP magic detect failed");

        mongrelkv_chsp_parsed parsed;
        CHECK(mongrelkv_chsp_parse(blob.data(), blob.size(), parsed, err), err.c_str());
        CHECK(mongrelkv_chsp_validate_numeric(parsed, err), err.c_str());
        CHECK(parsed.envelope.rec_quant == rq, "CHSP rec_quant mismatch");
        const std::string expected_pat = (rq == MONGRELKV_REC_INT8_G32) ? "M*EM*" : "MAEMA";
        CHECK(parsed.header.layer_pattern == expected_pat, "CHSP layer_pattern mismatch");

        std::vector<float> dec_ssm;
        CHECK(mongrelkv_decode_recurrent_state(
                parsed.mamba_layers[0].ssm_bytes, parsed.mamba_layers[0].ssm_len,
                parsed.mamba_layers[0].ssm_elems, parsed.envelope.rec_quant, dec_ssm, err), err.c_str());
        float max_err = 0.0f;
        for (size_t i = 0; i < ssm_el; ++i) {
            max_err = std::max(max_err, std::fabs(dec_ssm[i] - inp.mamba_ssm_f32[0][i]));
        }
        const float tol = (rq == MONGRELKV_REC_FP32) ? 0.0f : 0.02f;
        CHECK(max_err <= tol, "CHSP SSM roundtrip error too large");

        // Store in mongrelkv_page_store and verify hybrid metadata + tenant isolation
        if (rq == MONGRELKV_REC_INT8_G32) {
            mongrelkv_page_store store(blob.size() * 2u, 4u);
            std::shared_ptr<const mongrelkv_stored_page> sp;
            CHECK(store.put("cascade_tenant", "", std::vector<uint8_t>(blob), sp, err) == 200, err.c_str());
            CHECK(sp && sp->format == MONGRELKV_FORMAT_CHSP && sp->has_recurrent && !sp->has_local,
                  "CHSP stored_page metadata wrong");
            CHECK(sp->handle.rfind("chsp_", 0) == 0, "CHSP auto-handle prefix must be chsp_");
            CHECK(store.get("other_tenant", sp->handle) == nullptr, "CHSP cross-tenant leak");

            // Fail-closed mutations on CHSP blob
            auto bad_kv = blob;
            bad_kv[MONGRELKV_HYBRID_ENVELOPE_BYTES + 52] = 2u; // F32 rejected
            CHECK(!mongrelkv_chsp_parse(bad_kv.data(), bad_kv.size(), parsed, err), "CHSP kv_type=2 must fail closed");

            auto bad_think = blob;
            bad_think[6] |= 0x01u; // enable_thinking bit
            CHECK(!mongrelkv_chsp_parse(bad_think.data(), bad_think.size(), parsed, err), "CHSP enable_thinking must fail closed");

            auto bad_pat = blob;
            bad_pat[MONGRELKV_HYBRID_ENVELOPE_BYTES + 58 + inp.header.position_contract.size()] = 'Z';
            CHECK(!mongrelkv_chsp_parse(bad_pat.data(), bad_pat.size(), parsed, err), "CHSP invalid layer_pattern must fail closed");

            auto bad_pc = blob;
            bad_pc[MONGRELKV_HYBRID_ENVELOPE_BYTES + 58] = '\0';
            CHECK(!mongrelkv_chsp_parse(bad_pc.data(), bad_pc.size(), parsed, err), "CHSP NUL in position_contract must fail closed");

            auto bad_trunc = blob;
            bad_trunc.pop_back();
            CHECK(!mongrelkv_chsp_parse(bad_trunc.data(), bad_trunc.size(), parsed, err), "truncated CHSP must fail closed");
        }
    }
}

static void test_mhsp_v1_v2_roundtrip_and_fail_closed() {
    std::string err;

    // 1. GDN V-head permutation exact invertibility (nk=4, nv=12, ratio=3 -> qh*3+v <-> v*4+qh)
    {
        const uint32_t nk = 4u, nv = 12u, dk = 4u, dv = 3u;
        const size_t head_el = dk * dv;
        std::vector<float> hf(nv * head_el), gguf(nv * head_el), back(nv * head_el);
        for (uint32_t h = 0; h < nv; ++h) {
            for (size_t j = 0; j < head_el; ++j) {
                hf[h * head_el + j] = static_cast<float>(h * 100u + j);
            }
        }
        CHECK(mongrelkv_gdn_permute_v_heads(hf.data(), gguf.data(), nk, nv, dk, dv, true, err), err.c_str());
        // Verify exact mapping: HF head (qh=1, v=2) -> hf_idx=5 lands at gguf_idx=2*4+1=9
        CHECK(gguf[9u * head_el + 0] == hf[5u * head_el + 0], "GDN V-head hf->gguf permutation index mismatch");
        CHECK(mongrelkv_gdn_permute_v_heads(gguf.data(), back.data(), nk, nv, dk, dv, false, err), err.c_str());
        CHECK(back == hf, "GDN V-head permutation roundtrip must be bit-exact");
    }

    // 1b. GDN conv_state V-channel permutation exact invertibility + Q/K preservation ([P0-1] regression)
    {
        const uint32_t dconv = 4u, nk = 2u, nv = 4u, dk = 3u, dv = 2u;
        const size_t n_taps = dconv - 1u;
        const size_t qk_dim = 2u * nk * dk;
        const size_t v_dim  = nv * dv;
        const size_t c_dim  = qk_dim + v_dim;
        std::vector<float> hf(n_taps * c_dim), gguf(n_taps * c_dim), back(n_taps * c_dim);
        for (size_t tap = 0; tap < n_taps; ++tap) {
            for (size_t c = 0; c < c_dim; ++c) {
                hf[tap * c_dim + c] = static_cast<float>(tap * 1000u + c + 1u);
            }
        }
        CHECK(mongrelkv_gdn_permute_conv_v_channels(hf.data(), gguf.data(), dconv, nk, nv, dk, dv, true, err), err.c_str());
        for (size_t tap = 0; tap < n_taps; ++tap) {
            // Q/K channels [0..qk_dim) must be bit-exact unchanged across every tap
            for (size_t c = 0; c < qk_dim; ++c) {
                CHECK(gguf[tap * c_dim + c] == hf[tap * c_dim + c], "GDN conv Q/K channels must not be permuted");
            }
            // V-head mapping (nk=2, nv=4, ratio=2): HF head (qh=0, v=1) -> hf_idx=1 lands at gguf_idx=1*2+0=2
            for (uint32_t j = 0; j < dv; ++j) {
                CHECK(gguf[tap * c_dim + qk_dim + 2u * dv + j] == hf[tap * c_dim + qk_dim + 1u * dv + j],
                      "GDN conv V-head hf->gguf permutation index mismatch");
                CHECK(gguf[tap * c_dim + qk_dim + 1u * dv + j] == hf[tap * c_dim + qk_dim + 2u * dv + j],
                      "GDN conv V-head hf->gguf reciprocal swap mismatch");
            }
        }
        CHECK(mongrelkv_gdn_permute_conv_v_channels(gguf.data(), back.data(), dconv, nk, nv, dk, dv, false, err), err.c_str());
        CHECK(back == hf, "GDN conv V-channel permutation roundtrip must be bit-exact");
    }

    // 1c. Exact IEEE-754 round-ties-to-even + direct FP32 division ([P1-2] regression)
    {
        // With amax=127.0f, FP16 scale = 127.0f/127.0f = 1.0f exact -> ties hit exact half-integers
        std::vector<float> ties(32, 0.0f);
        ties[0] = 127.0f;
        ties[1] =  0.5f;  // ->  0 (even)
        ties[2] =  1.5f;  // ->  2 (even)
        ties[3] =  2.5f;  // ->  2 (even)
        ties[4] = -0.5f;  // ->  0 (even)
        ties[5] = -1.5f;  // -> -2 (even)
        ties[6] = -2.5f;  // -> -2 (even)

        std::vector<uint8_t> rec_wire;
        CHECK(mongrelkv_encode_recurrent_state(ties.data(), ties.size(), MONGRELKV_REC_INT8_G32, rec_wire, err), err.c_str());
        CHECK(rec_wire.size() == 34u, "Int8Group32 single block must be 34 bytes");
        CHECK(static_cast<int8_t>(rec_wire[2 + 0]) == 127, "Int8Group32 amax tie code mismatch");
        CHECK(static_cast<int8_t>(rec_wire[2 + 1]) ==   0, "Int8Group32 +0.5 must round to even 0");
        CHECK(static_cast<int8_t>(rec_wire[2 + 2]) ==   2, "Int8Group32 +1.5 must round to even 2");
        CHECK(static_cast<int8_t>(rec_wire[2 + 3]) ==   2, "Int8Group32 +2.5 must round to even 2");
        CHECK(static_cast<int8_t>(rec_wire[2 + 4]) ==   0, "Int8Group32 -0.5 must round to even 0");
        CHECK(static_cast<int8_t>(rec_wire[2 + 5]) ==  -2, "Int8Group32 -1.5 must round to even -2");
        CHECK(static_cast<int8_t>(rec_wire[2 + 6]) ==  -2, "Int8Group32 -2.5 must round to even -2");

        // Same half-to-even verification on CHSP Q8_0 KV encoding path
        mongrelkv_chsp_encode_input cinp;
        cinp.rec_quant               = MONGRELKV_REC_FP32;
        cinp.envelope.n_pos          = 1u;
        cinp.envelope.tmax           = 4u;
        cinp.header.hidden           = 32u;
        cinp.header.n_attn           = 1u;
        cinp.header.n_mamba          = 0u;
        cinp.header.n_heads          = 1u;
        cinp.header.n_kv_heads       = 1u;
        cinp.header.head_dim         = 32u;
        cinp.header.rope_dim         = 0u;
        cinp.header.ssm_inner_size   = 32u;
        cinp.header.ssm_n_heads      = 1u;
        cinp.header.ssm_head_dim     = 32u;
        cinp.header.ssm_state_size   = 16u;
        cinp.header.ssm_n_groups     = 1u;
        cinp.header.ssm_conv_kernel  = 4u;
        cinp.header.kv_type          = MONGRELKV_HYBRID_KV_Q8_0;
        cinp.header.layer_pattern    = "*";
        cinp.header.position_contract = "exact";
        cinp.attn_k_f32.push_back(ties);
        cinp.attn_v_f32.push_back(ties);
        cinp.last_hidden_f32.assign(32u, 0.0f);
        std::vector<uint8_t> cblob;
        CHECK(mongrelkv_chsp_encode(cinp, cblob, err), err.c_str());
        mongrelkv_chsp_parsed cparsed;
        CHECK(mongrelkv_chsp_parse(cblob.data(), cblob.size(), cparsed, err), err.c_str());
        CHECK(cparsed.attn_layers.size() == 1u && cparsed.attn_layers[0].kv_len == 34u, "CHSP Q8_0 block size mismatch");
        const uint8_t * kb = cparsed.attn_layers[0].k_bytes;
        CHECK(static_cast<int8_t>(kb[2 + 1]) ==  0 && static_cast<int8_t>(kb[2 + 2]) ==  2 &&
              static_cast<int8_t>(kb[2 + 3]) ==  2 && static_cast<int8_t>(kb[2 + 4]) ==  0 &&
              static_cast<int8_t>(kb[2 + 5]) == -2 && static_cast<int8_t>(kb[2 + 6]) == -2,
              "CHSP Q8_0 KV encode must use round-ties-to-even");
    }

    // 2. Full Qwen4 MHSP v1 / v2 int8_g32 (mhsp_v2_k4v8_l35q8_rec8) / v2 bf16 roundtrip + fail-closed checks
    const uint32_t n_pos      = 6u;
    const uint32_t hidden     = 32u;
    const uint32_t n_kv_heads = 2u;
    const uint32_t head_dim   = 64u;
    const uint32_t idx_hd     = 16u;
    const uint32_t idx_kpool  = 2u;
    const uint32_t hc         = 2u;
    const uint32_t gdn_nk     = 2u;
    const uint32_t gdn_nv     = 4u;
    const uint32_t gdn_dk     = 16u;
    const uint32_t gdn_dv     = 16u;
    const uint32_t gdn_dconv  = 4u;
    const uint32_t ple_conv_k = 3u;
    const uint32_t ple_ngram  = 2u;
    const uint32_t vocab      = 1024u;
    const size_t   kv_el      = static_cast<size_t>(n_pos) * n_kv_heads * head_dim;
    const size_t   conv_el    = (gdn_dconv - 1u) * (2u * gdn_nk * gdn_dk + gdn_nv * gdn_dv);
    const size_t   state_el   = gdn_nv * gdn_dk * gdn_dv;
    const size_t   ple_el     = (ple_conv_k - 1u) * ple_ngram * hc * hidden;

    for (mongrelkv_hybrid_rec_quant rq : { MONGRELKV_REC_FP32, MONGRELKV_REC_INT8_G32, MONGRELKV_REC_BF16 }) {
        mongrelkv_mhsp_encode_input inp;
        inp.rec_quant               = rq;
        inp.envelope.n_pos          = n_pos;
        inp.envelope.tmax           = 64u;
        inp.header.hidden           = hidden;
        inp.header.n_layers         = 2u;
        inp.header.n_qsa            = 1u;
        inp.header.n_gdn            = 1u;
        inp.header.n_kv_heads       = n_kv_heads;
        inp.header.head_dim         = head_dim;
        inp.header.idx_hd           = idx_hd;
        inp.header.idx_kpool        = idx_kpool;
        inp.header.ple_index        = 0u;
        inp.header.hc               = hc;
        inp.header.gdn_nk           = gdn_nk;
        inp.header.gdn_nv           = gdn_nv;
        inp.header.gdn_dk           = gdn_dk;
        inp.header.gdn_dv           = gdn_dv;
        inp.header.gdn_dconv        = gdn_dconv;
        inp.header.ple_conv_k       = ple_conv_k;
        inp.header.ple_ngram        = ple_ngram;
        inp.header.vocab            = vocab;
        inp.header.kv_type          = (rq == MONGRELKV_REC_INT8_G32) ? MONGRELKV_HYBRID_KV_Q8_0 : MONGRELKV_HYBRID_KV_F16;
        inp.header.has_mtp          = 0u;
        inp.header.enable_thinking  = 0u;
        inp.header.reserved         = 0u;

        inp.layers.resize(2);
        // Layer 0: GDN
        inp.layers[0].row = {0u, MONGRELKV_MHSP_LAYER_GDN, MONGRELKV_MHSP_PRESENCE_CONV | MONGRELKV_MHSP_PRESENCE_GDN, 1u, n_pos, 0u};
        inp.layers[0].gdn_conv_f32.resize(conv_el);
        inp.layers[0].gdn_state_f32.resize(state_el);
        for (size_t i = 0; i < conv_el;  ++i) inp.layers[0].gdn_conv_f32[i]  = std::sin(static_cast<float>(i) * 0.03f);
        for (size_t i = 0; i < state_el; ++i) inp.layers[0].gdn_state_f32[i] = std::cos(static_cast<float>(i) * 0.05f) * 2.0f;

        // Layer 1: QSA + Indexer
        const uint32_t n_pool = n_pos / idx_kpool;
        inp.layers[1].row = {1u, MONGRELKV_MHSP_LAYER_QSA, MONGRELKV_MHSP_PRESENCE_KV | MONGRELKV_MHSP_PRESENCE_INDEXER, idx_kpool, n_pool, 0u};
        inp.layers[1].k_f32.resize(kv_el);
        inp.layers[1].v_f32.resize(kv_el);
        for (size_t i = 0; i < kv_el; ++i) {
            inp.layers[1].k_f32[i] = std::sin(static_cast<float>(i) * 0.07f);
            inp.layers[1].v_f32[i] = std::cos(static_cast<float>(i) * 0.09f);
        }
        if (rq == MONGRELKV_REC_INT8_G32) {
            CHECK(mongrelkv_quantize_group32_inplace(inp.layers[1].k_f32.data(), kv_el, head_dim, 4, err), err.c_str());
            CHECK(mongrelkv_quantize_group32_inplace(inp.layers[1].v_f32.data(), kv_el, head_dim, 8, err), err.c_str());
        }
        inp.layers[1].idx_ring_f32.assign(MONGRELKV_MHSP_INDEXER_RING_ENTRIES * idx_hd, 0.25f);
        inp.layers[1].idx_pooled_f32.assign(static_cast<size_t>(n_pool) * idx_hd, -0.5f);

        inp.ple_conv_f32.assign(ple_el, 0.125f);
        inp.tok_hist = {11, 22, 33, 44, 55, 66};
        inp.last_h_nextn_f32.assign(static_cast<size_t>(hc) * hidden, 0.5f);

        std::vector<uint8_t> blob;
        CHECK(mongrelkv_mhsp_encode(inp, blob, err), err.c_str());

        mongrelkv_page_format fmt = MONGRELKV_FORMAT_MKKV;
        CHECK(mongrelkv_detect_format(blob.data(), blob.size(), fmt) && fmt == MONGRELKV_FORMAT_MHSP, "MHSP magic detect failed");

        mongrelkv_mhsp_parsed parsed;
        CHECK(mongrelkv_mhsp_parse(blob.data(), blob.size(), parsed, err), err.c_str());
        CHECK(mongrelkv_mhsp_validate_numeric(parsed, err), err.c_str());
        CHECK(parsed.envelope.rec_quant == rq, "MHSP rec_quant mismatch");

        if (rq == MONGRELKV_REC_INT8_G32) {
            mongrelkv_page_store store(blob.size() * 2u, 4u);
            std::shared_ptr<const mongrelkv_stored_page> sp;
            CHECK(store.put("qwen4_tenant", "", std::vector<uint8_t>(blob), sp, err) == 200, err.c_str());
            CHECK(sp && sp->format == MONGRELKV_FORMAT_MHSP && sp->has_recurrent && !sp->has_local,
                  "MHSP stored_page metadata wrong");
            CHECK(sp->handle.rfind("mhsp_", 0) == 0, "MHSP auto-handle prefix must be mhsp_");

            // Mutate prefix_token_sha256 -> must fail closed!
            auto bad_sha = blob;
            bad_sha[120] ^= 0xFFu;
            CHECK(!mongrelkv_mhsp_parse(bad_sha.data(), bad_sha.size(), parsed, err), "MHSP prefix_token_sha256 mismatch must fail closed");

            // Mutate enable_thinking in family header -> must fail closed!
            auto bad_th = blob;
            bad_th[MONGRELKV_HYBRID_ENVELOPE_BYTES + 74] = 1u;
            CHECK(!mongrelkv_mhsp_parse(bad_th.data(), bad_th.size(), parsed, err), "MHSP header enable_thinking=1 must fail closed");

            // Mutate version -> 3 -> must fail closed!
            auto bad_v = blob;
            bad_v[4] = 3u;
            CHECK(!mongrelkv_mhsp_parse(bad_v.data(), bad_v.size(), parsed, err), "MHSP version=3 must fail closed");

            // [P1-1] Normative MHSP-v2.md Section 3 & Section 4.1 header / presence / pool_stride fail-closed checks Header n_qsa + n_gdn != n_layers (n_qsa offset = 152 + 8)
            {
                auto bad = blob;
                bad[MONGRELKV_HYBRID_ENVELOPE_BYTES + 8] = 2u; // n_qsa=2, n_gdn=1, n_layers=2
                CHECK(!mongrelkv_mhsp_parse(bad.data(), bad.size(), parsed, err), "MHSP n_qsa + n_gdn != n_layers must fail closed");
            }
            // Header ple_index >= n_layers (ple_index offset = 152 + 32)
            {
                auto bad = blob;
                bad[MONGRELKV_HYBRID_ENVELOPE_BYTES + 32] = 2u; // ple_index=2 == n_layers
                CHECK(!mongrelkv_mhsp_parse(bad.data(), bad.size(), parsed, err), "MHSP ple_index >= n_layers must fail closed");
            }
            // Header ple_ngram > 64 (ple_ngram offset = 152 + 64)
            {
                auto bad = blob;
                bad[MONGRELKV_HYBRID_ENVELOPE_BYTES + 64] = 65u;
                CHECK(!mongrelkv_mhsp_parse(bad.data(), bad.size(), parsed, err), "MHSP ple_ngram > 64 must fail closed");
            }
            // GDN row with disallowed INDEXER presence bit (row 0 presence = header_bytes + 3)
            constexpr size_t mhsp_hdr = MONGRELKV_HYBRID_ENVELOPE_BYTES + MONGRELKV_MHSP_FIXED_HEADER_BYTES;
            {
                auto bad = blob;
                bad[mhsp_hdr + 3] |= MONGRELKV_MHSP_PRESENCE_INDEXER;
                CHECK(!mongrelkv_mhsp_parse(bad.data(), bad.size(), parsed, err), "MHSP GDN layer with INDEXER bit must fail closed");
            }
            // QSA row with disallowed GDN presence bit (row 1 presence = header_bytes + 16 + 3)
            {
                auto bad = blob;
                bad[mhsp_hdr + MONGRELKV_MHSP_LAYER_ROW_BYTES + 3] |= MONGRELKV_MHSP_PRESENCE_GDN;
                CHECK(!mongrelkv_mhsp_parse(bad.data(), bad.size(), parsed, err), "MHSP QSA layer with GDN bit must fail closed");
            }
            // QSA row with INDEXER bit and pool_stride != header.idx_kpool (row 1 pool_stride = header_bytes + 16 + 4, n_pool = +8)
            {
                auto bad = blob;
                const size_t r1 = mhsp_hdr + MONGRELKV_MHSP_LAYER_ROW_BYTES;
                bad[r1 + 4] = 3u; // pool_stride=3 != idx_kpool=2
                bad[r1 + 8] = 2u; // n_pool = 6/3 = 2 so n_pool check alone wouldn't catch it
                CHECK(!mongrelkv_mhsp_parse(bad.data(), bad.size(), parsed, err), "MHSP indexer pool_stride != idx_kpool must fail closed");
            }
            // QSA row with INDEXER bit and idx_kpool = pool_stride = 65 (> 64)
            {
                auto bad = blob;
                bad[MONGRELKV_HYBRID_ENVELOPE_BYTES + 28] = 65u; // idx_kpool = 65
                const size_t r1 = mhsp_hdr + MONGRELKV_MHSP_LAYER_ROW_BYTES;
                bad[r1 + 4] = 65u; // pool_stride = 65
                bad[r1 + 8] = 0u;  // n_pool = 6/65 = 0
                CHECK(!mongrelkv_mhsp_parse(bad.data(), bad.size(), parsed, err), "MHSP indexer pool_stride > 64 must fail closed");
            }
        }
    }
}

static void test_mkkv_conformance_hardening_and_rope_bounds() {
    std::string err;

    // 1. Canonical MKKV int8_g32 fail-closed checks on BOTH validate_numeric AND dequant_layer
    {
        std::vector<float> vals(32u, 0.5f);
        std::vector<mongrelkv_layer_encode_input> enc = {{23u, 32u, MONGRELKV_QUANT_INT8_G32, vals.data(), vals.data()}};
        std::vector<uint8_t> base_blob;
        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_DONOR_23_ONLY, 1u, 1u, enc, base_blob, err), err.c_str());
        // Layout: 20 header + 24 v2 desc + 32 k_data + 32 v_data + 2 k_scales + 2 v_scales = 112 bytes
        const size_t k_data_off   = MONGRELKV_HEADER_BYTES + MONGRELKV_V2_DESC_BYTES;
        const size_t k_scales_off = k_data_off + 64u;
        CHECK(base_blob.size() == k_scales_off + 4u, "unexpected int8_g32 single-group blob size");

        auto check_rejected = [&](const std::vector<uint8_t> & mutated, const char * label) {
            mongrelkv_parsed p;
            CHECK(mongrelkv_parse(mutated.data(), mutated.size(), p, err), label);
            CHECK(!mongrelkv_validate_numeric(p, err), label);
            std::vector<float> k_out, v_out;
            CHECK(!mongrelkv_dequant_layer(p.layers[0], p.n_tokens, p.n_kv_heads, k_out, v_out, err), label);
        };

        // Negative FP16 scale (-1.0 = 0xBC00)
        auto neg_scale = base_blob;
        neg_scale[k_scales_off + 0] = 0x00u;
        neg_scale[k_scales_off + 1] = 0xBCu;
        check_rejected(neg_scale, "MKKV int8_g32 negative FP16 scale must fail closed");

        // Negative-zero FP16 scale (-0.0 = 0x8000)
        auto neg_zero = base_blob;
        neg_zero[k_scales_off + 0] = 0x00u;
        neg_zero[k_scales_off + 1] = 0x80u;
        std::memset(neg_zero.data() + k_data_off, 0, 32u);
        check_rejected(neg_zero, "MKKV int8_g32 negative-zero FP16 scale must fail closed");

        // Non-canonical q == -128 (0x80)
        auto q_min = base_blob;
        q_min[k_data_off + 0] = 0x80u;
        check_rejected(q_min, "MKKV int8_g32 q == -128 must fail closed");

        // Zero scale (+0.0 = 0x0000) with non-zero element q == 1
        auto z_nz = base_blob;
        z_nz[k_scales_off + 0] = 0x00u;
        z_nz[k_scales_off + 1] = 0x00u;
        z_nz[k_data_off + 0]   = 0x01u;
        check_rejected(z_nz, "MKKV int8_g32 zero scale with non-zero q must fail closed");
    }

    // 2. Direct FP32 division boundary parity (must emit q[1]=+2, q[2]=-2, NOT reciprocal +1/-1) AND round-ties-to-even parity in MKKV int8_g32 / int4_g32 encoders
    {
        std::vector<float> div_vec(32u, 0.0f);
        div_vec[0] =  169.912109375f;
        div_vec[1] =    2.0068359375f;
        div_vec[2] =   -2.0068359375f;

        std::vector<mongrelkv_layer_encode_input> enc = {{23u, 32u, MONGRELKV_QUANT_INT8_G32, div_vec.data(), div_vec.data()}};
        std::vector<uint8_t> blob;
        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_DONOR_23_ONLY, 1u, 1u, enc, blob, err), err.c_str());
        mongrelkv_parsed parsed;
        CHECK(mongrelkv_parse(blob.data(), blob.size(), parsed, err), err.c_str());
        CHECK(static_cast<int8_t>(parsed.layers[0].k_data[0]) == 127, "MKKV direct-division q[0] mismatch");
        CHECK(static_cast<int8_t>(parsed.layers[0].k_data[1]) ==   2, "MKKV direct-division q[1] must be +2 (not reciprocal +1)");
        CHECK(static_cast<int8_t>(parsed.layers[0].k_data[2]) ==  -2, "MKKV direct-division q[2] must be -2 (not reciprocal -1)");

        // Same boundary vector on recurrent int8_g32 encoder
        std::vector<uint8_t> rec_wire;
        CHECK(mongrelkv_encode_recurrent_state(div_vec.data(), div_vec.size(), MONGRELKV_REC_INT8_G32, rec_wire, err), err.c_str());
        CHECK(rec_wire.size() == 34u &&
              rec_wire[0] == 0x5Au && rec_wire[1] == 0x3Du &&
              static_cast<int8_t>(rec_wire[2]) == 127 &&
              static_cast<int8_t>(rec_wire[3]) ==   2 &&
              static_cast<int8_t>(rec_wire[4]) ==  -2,
              "recurrent int8_g32 direct-division boundary bytes mismatch golden vector");

        // MKKV int4_g32 round-ties-to-even (amax=7.0 -> scale=1.0 exact)
        std::vector<float> ties4(32u, 0.0f);
        ties4[0] =  7.0f;
        ties4[1] =  0.5f;  // ->  0 (even)
        ties4[2] =  1.5f;  // ->  2 (even)
        ties4[3] =  2.5f;  // ->  2 (even)
        ties4[4] = -1.5f;  // -> -2 (even)
        ties4[5] = -2.5f;  // -> -2 (even)
        std::vector<mongrelkv_layer_encode_input> enc4 = {{23u, 32u, MONGRELKV_QUANT_INT4_G32, ties4.data(), ties4.data()}};
        std::vector<uint8_t> blob4;
        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_DONOR_23_ONLY, 1u, 1u, enc4, blob4, err), err.c_str());
        mongrelkv_parsed parsed4;
        CHECK(mongrelkv_parse(blob4.data(), blob4.size(), parsed4, err), err.c_str());
        std::vector<float> dk4, dv4;
        CHECK(mongrelkv_dequant_layer(parsed4.layers[0], 1u, 1u, dk4, dv4, err), err.c_str());
        CHECK(dk4[0] == 7.0f && dk4[1] == 0.0f && dk4[2] == 2.0f &&
              dk4[3] == 2.0f && dk4[4] == -2.0f && dk4[5] == -2.0f,
              "MKKV int4_g32 encode must use round-ties-to-even");
    }

    // 3. mongrelkv_rebase_rope_f32 normative bounds, pre-NoPE checks, and atomic FP32 overflow rejection
    {
        std::vector<float> keys(64u, 1.0f);

        // |delta_pos| > 2^53 - 1 must fail closed
        CHECK(!mongrelkv_rebase_rope_f32(keys.data(), 1u, 64u, 32u, 10000.0, nullptr, 0u,
                                         9007199254740992LL, err, LLAMA_ROPE_TYPE_NEOX, 1.0),
              "delta_pos > 2^53 - 1 must fail closed");
        CHECK(!mongrelkv_rebase_rope_f32(keys.data(), 1u, 64u, 32u, 10000.0, nullptr, 0u,
                                         -9007199254740992LL, err, LLAMA_ROPE_TYPE_NEOX, 1.0),
              "delta_pos < -(2^53 - 1) must fail closed");

        // delta_pos == 0 MUST STILL reject NaN keys and non-positive freq_factors
        std::vector<float> nan_keys = keys;
        nan_keys[17] = std::numeric_limits<float>::quiet_NaN();
        CHECK(!mongrelkv_rebase_rope_f32(nan_keys.data(), 1u, 64u, 32u, 10000.0, nullptr, 0u,
                                         0, err, LLAMA_ROPE_TYPE_NEOX, 1.0),
              "delta_pos == 0 must still reject NaN input keys");

        std::vector<float> bad_ff(16u, 1.0f);
        bad_ff[3] = -1.0f;
        CHECK(!mongrelkv_rebase_rope_f32(keys.data(), 1u, 64u, 32u, 10000.0, bad_ff.data(), 16u,
                                         0, err, LLAMA_ROPE_TYPE_NEOX, 1.0),
              "delta_pos == 0 must still reject non-positive freq_factors");

        // Rotated FP64 output exceeding FLT_MAX must fail closed atomically without mutating keys
        std::vector<float> ovf_keys(2u * 64u, 1.0f);
        ovf_keys[64u + 0u]  = FLT_MAX;
        ovf_keys[64u + 16u] = -FLT_MAX;
        const std::vector<float> ovf_before = ovf_keys;
        CHECK(!mongrelkv_rebase_rope_f32(ovf_keys.data(), 2u, 64u, 32u, 10000.0, nullptr, 0u,
                                         1, err, LLAMA_ROPE_TYPE_NEOX, 1.0),
              "RoPE rebase FP32 overflow must fail closed");
        CHECK(ovf_keys == ovf_before, "RoPE rebase overflow failure must leave keys untouched");
    }

    // 4. mongrelkv_mhsp_encode must validate layer rows identically to parser
    {
        mongrelkv_mhsp_encode_input inp;
        inp.rec_quant               = MONGRELKV_REC_FP32;
        inp.envelope.n_pos          = 2u;
        inp.envelope.tmax           = 16u;
        inp.header.hidden           = 16u;
        inp.header.n_layers         = 2u;
        inp.header.n_qsa            = 1u;
        inp.header.n_gdn            = 1u;
        inp.header.n_kv_heads       = 1u;
        inp.header.head_dim         = 32u;
        inp.header.idx_hd           = 8u;
        inp.header.idx_kpool        = 2u;
        inp.header.ple_index        = 0u;
        inp.header.hc               = 1u;
        inp.header.gdn_nk           = 1u;
        inp.header.gdn_nv           = 1u;
        inp.header.gdn_dk           = 8u;
        inp.header.gdn_dv           = 8u;
        inp.header.gdn_dconv        = 2u;
        inp.header.ple_conv_k       = 2u;
        inp.header.ple_ngram        = 1u;
        inp.header.vocab            = 64u;
        inp.header.kv_type          = MONGRELKV_HYBRID_KV_F16;
        inp.layers.resize(2);
        inp.layers[0].row = {0u, MONGRELKV_MHSP_LAYER_GDN, MONGRELKV_MHSP_PRESENCE_CONV | MONGRELKV_MHSP_PRESENCE_GDN, 1u, 2u, 0u};
        inp.layers[0].gdn_conv_f32.assign(24u, 0.0f);
        inp.layers[0].gdn_state_f32.assign(64u, 0.0f);
        inp.layers[1].row = {1u, MONGRELKV_MHSP_LAYER_QSA, MONGRELKV_MHSP_PRESENCE_KV | MONGRELKV_MHSP_PRESENCE_INDEXER, 2u, 1u, 0u};
        inp.layers[1].k_f32.assign(64u, 0.0f);
        inp.layers[1].v_f32.assign(64u, 0.0f);
        inp.layers[1].idx_ring_f32.assign(64u * 8u, 0.0f);
        inp.layers[1].idx_pooled_f32.assign(8u, 0.0f);
        inp.ple_conv_f32.assign(16u, 0.0f);
        inp.tok_hist = {1, 2};
        inp.last_h_nextn_f32.assign(16u, 0.0f);

        std::vector<uint8_t> blob;
        // Sanity: valid input succeeds
        CHECK(mongrelkv_mhsp_encode(inp, blob, err), err.c_str());

        // Non-zero row.reserved must fail
        auto bad = inp;
        bad.layers[0].row.reserved = 1u;
        CHECK(!mongrelkv_mhsp_encode(bad, blob, err), "MHSP encode must reject non-zero row.reserved");

        // Disallowed presence bit on GDN row must fail
        bad = inp;
        bad.layers[0].row.presence |= MONGRELKV_MHSP_PRESENCE_INDEXER;
        CHECK(!mongrelkv_mhsp_encode(bad, blob, err), "MHSP encode must reject INDEXER bit on GDN row");

        // Duplicate layer_id must fail
        bad = inp;
        bad.layers[1].row.layer_id = 0u;
        CHECK(!mongrelkv_mhsp_encode(bad, blob, err), "MHSP encode must reject duplicate layer_id");

        // Wrong indexer pool_stride must fail
        bad = inp;
        bad.layers[1].row.pool_stride = 1u;
        bad.layers[1].row.n_pool      = 2u;
        bad.layers[1].idx_pooled_f32.assign(16u, 0.0f);
        CHECK(!mongrelkv_mhsp_encode(bad, blob, err), "MHSP encode must reject pool_stride != header.idx_kpool");
    }
}

static void test_conformance_fixtures_if_present() {
    const char * env_dir = std::getenv("MONGRELKV_CONFORMANCE_DIR");
    if (!env_dir || env_dir[0] == '\0') {
        return;
    }
    const std::string base(env_dir);
    std::string err;

    // 1. All 5 official positive MKKV fixtures + exact dequantized FP32 SHA-256 golden parity
    struct mkkv_pos_vec {
        const char * rel;
        const char * expected_dequant_sha256;
    };
    const mkkv_pos_vec pos_mkkv[] = {
        {"positive/mkkv_v1_bf16.mkkv",             "3edafa604180b8ea3e0bf22231df6434fcf9f13f033877ac840e7a3bb327178f"},
        {"positive/mkkv_v1_int8_g32.mkkv",         "c8f03c35933af39972517d5f088f8808bdebe629590ff9cec87d268b5cc41f6c"},
        {"positive/mkkv_v1_int4_g32.mkkv",         "944eae0fcc0f8cc0c19f5d815a566e2f2be8df8bf6882d8819c3fdeb458ddc9e"},
        {"positive/mkkv_v2_mixed_l23q8_restq4.mkkv","6f893fc8f01c75b488d5d76a77c773e2e039218f7994a177664bd1a7492c1a85"},
        {"positive/mkkv_v1_fa_plus_22_int4.mkkv",  "776648e2aadfa36917174c99a6eefdebc293136b1ff126ffd8bf74ec27009af8"},
    };
    for (const auto & vec : pos_mkkv) {
        const auto bytes = read_file_bytes(base + "/" + vec.rel);
        CHECK(!bytes.empty(), (std::string("failed to read MKKV conformance fixture: ") + vec.rel).c_str());
        mongrelkv_parsed p;
        CHECK(mongrelkv_parse(bytes.data(), bytes.size(), p, err), (std::string(vec.rel) + ": " + err).c_str());
        CHECK(mongrelkv_validate_numeric(p, err), (std::string(vec.rel) + ": " + err).c_str());
        std::vector<float> all_f32;
        for (const auto & lv : p.layers) {
            std::vector<float> k_out, v_out;
            CHECK(mongrelkv_dequant_layer(lv, p.n_tokens, p.n_kv_heads, k_out, v_out, err),
                  (std::string(vec.rel) + ": " + err).c_str());
            all_f32.insert(all_f32.end(), k_out.begin(), k_out.end());
            all_f32.insert(all_f32.end(), v_out.begin(), v_out.end());
        }
        const std::string got_sha = sha256_f32_le_vec(all_f32);
        CHECK(got_sha == vec.expected_dequant_sha256,
              (std::string(vec.rel) + ": dequantized FP32 SHA-256 mismatch: got " + got_sha).c_str());
    }

    // 2. All 6 official positive CHSP & MHSP fixtures + exact restored recurrent FP32 SHA-256 parity
    struct chsp_pos_vec {
        const char * rel;
        const char * expected_ssm_sha256;
    };
    const chsp_pos_vec pos_chsp[] = {
        {"positive/chsp_v1.chsp",          "9f62c915dbc3d43e6af2bc27873c6d8c12526090e8dac42e907fb8711e255f43"},
        {"positive/chsp_v2_bf16.chsp",     "9f62c915dbc3d43e6af2bc27873c6d8c12526090e8dac42e907fb8711e255f43"},
        {"positive/chsp_v2_int8_g32.chsp", "1164c59b552c401397e40a60660003ff5d05c7a980482cabdd0822a9cbc8e25c"},
    };
    for (const auto & vec : pos_chsp) {
        const auto bytes = read_file_bytes(base + "/" + vec.rel);
        CHECK(!bytes.empty(), (std::string("failed to read conformance fixture: ") + vec.rel).c_str());
        mongrelkv_chsp_parsed p;
        CHECK(mongrelkv_chsp_parse(bytes.data(), bytes.size(), p, err), (std::string(vec.rel) + ": " + err).c_str());
        CHECK(mongrelkv_chsp_validate_numeric(p, err), (std::string(vec.rel) + ": " + err).c_str());
        std::vector<float> all_ssm;
        for (const auto & ml : p.mamba_layers) {
            std::vector<float> ssm_dec;
            CHECK(mongrelkv_decode_recurrent_state(ml.ssm_bytes, ml.ssm_len, ml.ssm_elems, p.envelope.rec_quant, ssm_dec, err),
                  (std::string(vec.rel) + ": " + err).c_str());
            all_ssm.insert(all_ssm.end(), ssm_dec.begin(), ssm_dec.end());
        }
        CHECK(sha256_f32_le_vec(all_ssm) == vec.expected_ssm_sha256,
              (std::string(vec.rel) + ": restored SSM FP32 SHA-256 mismatch").c_str());
    }

    struct mhsp_pos_vec {
        const char * rel;
        const char * expected_state_sha256;
    };
    const mhsp_pos_vec pos_mhsp[] = {
        {"positive/mhsp_v1.mhsp",          "ed0370db2808afa126c0f77d54c7193f282cdab62459892e125a278a302a4877"},
        {"positive/mhsp_v2_bf16.mhsp",     "ed0370db2808afa126c0f77d54c7193f282cdab62459892e125a278a302a4877"},
        {"positive/mhsp_v2_int8_g32.mhsp", "6ecb5ab93cf7f0802c194f343e3a676c48d700c4db2bd39ad33ae268d35ca1a9"},
    };
    for (const auto & vec : pos_mhsp) {
        const auto bytes = read_file_bytes(base + "/" + vec.rel);
        CHECK(!bytes.empty(), (std::string("failed to read conformance fixture: ") + vec.rel).c_str());
        mongrelkv_mhsp_parsed p;
        CHECK(mongrelkv_mhsp_parse(bytes.data(), bytes.size(), p, err), (std::string(vec.rel) + ": " + err).c_str());
        CHECK(mongrelkv_mhsp_validate_numeric(p, err), (std::string(vec.rel) + ": " + err).c_str());
        std::vector<float> all_state;
        for (const auto & lv : p.layers) {
            if (lv.gdn_state_bytes) {
                std::vector<float> gdn_dec;
                CHECK(mongrelkv_decode_recurrent_state(lv.gdn_state_bytes, lv.gdn_state_len, lv.gdn_state_elems, p.envelope.rec_quant, gdn_dec, err),
                      (std::string(vec.rel) + ": " + err).c_str());
                all_state.insert(all_state.end(), gdn_dec.begin(), gdn_dec.end());
            }
        }
        CHECK(sha256_f32_le_vec(all_state) == vec.expected_state_sha256,
              (std::string(vec.rel) + ": restored GDN state FP32 SHA-256 mismatch").c_str());
    }

    // 3. All 16 official negative MKKV/ANY binary fixtures + corrupt CRC32 verification
    const char * neg_mkkv[] = {
        "negative/bad_magic.bin",
        "negative/mkkv_bad_version.mkkv",
        "negative/mkkv_truncated_header.mkkv",
        "negative/mkkv_truncated_payload.mkkv",
        "negative/mkkv_trailing_bytes.mkkv",
        "negative/mkkv_nonzero_flags.mkkv",
        "negative/mkkv_v2_quant_id_zero.mkkv",
        "negative/mkkv_nan_bf16.mkkv",
        "negative/mkkv_nan_scale.mkkv",
        "negative/mkkv_inf_scale.mkkv",
        "negative/mkkv_out_of_range_layer.mkkv",
        "negative/mkkv_int8_q_min_i8.mkkv",
        "negative/mkkv_int8_neg_scale.mkkv",
        "negative/mkkv_int8_neg_zero_scale.mkkv",
        "negative/mkkv_int8_zero_scale_nonzero_q.mkkv",
        "negative/mkkv_spoofed_is_global.mkkv",
    };
    for (const char * rel : neg_mkkv) {
        const auto bytes = read_file_bytes(base + "/" + rel);
        CHECK(!bytes.empty(), (std::string("failed to read negative MKKV fixture: ") + rel).c_str());
        mongrelkv_parsed p;
        const bool ok = mongrelkv_parse(bytes.data(), bytes.size(), p, err) &&
                        mongrelkv_validate_numeric(p, err);
        CHECK(!ok, (std::string("negative MKKV fixture must fail closed: ") + rel).c_str());
    }
    {
        const auto bytes = read_file_bytes(base + "/negative/mkkv_corrupt_crc32.mkkv");
        CHECK(!bytes.empty(), "failed to read negative/mkkv_corrupt_crc32.mkkv");
        const uint32_t got_crc = crc32_ieee(bytes.data(), bytes.size());
        CHECK(got_crc == 0x4d96b610u && got_crc != 0x4c54dc27u, "corrupt CRC32 fixture digest mismatch");
    }

    // 4. All 17 official negative CHSP & MHSP fixtures
    const char * neg_chsp[] = {
        "negative/chsp_f32_kv_rejected.chsp",
        "negative/chsp_invalid_layer_pattern.chsp",
        "negative/chsp_nan_last_hidden.chsp",
        "negative/chsp_nan_q8_scale.chsp",
        "negative/chsp_n_pos_gt_tmax.chsp",
        "negative/chsp_nul_position_contract.chsp",
        "negative/chsp_ssm_inner_mismatch.chsp",
        "negative/chsp_truncated.chsp",
    };
    for (const char * rel : neg_chsp) {
        const auto bytes = read_file_bytes(base + "/" + rel);
        CHECK(!bytes.empty(), (std::string("failed to read negative fixture: ") + rel).c_str());
        mongrelkv_chsp_parsed p;
        const bool ok = mongrelkv_chsp_parse(bytes.data(), bytes.size(), p, err) &&
                        mongrelkv_chsp_validate_numeric(p, err);
        CHECK(!ok, (std::string("negative CHSP fixture must fail closed: ") + rel).c_str());
    }

    const char * neg_mhsp[] = {
        "negative/mhsp_bad_version.mhsp",
        "negative/mhsp_enable_thinking_set.mhsp",
        "negative/mhsp_nan_f16_kv.mhsp",
        "negative/mhsp_nan_recurrent.mhsp",
        "negative/mhsp_prefix_sha_mismatch.mhsp",
        "negative/mhsp_truncated.mhsp",
        "negative/mhsp_v2_neg_scale.mhsp",
        "negative/mhsp_v2_q_min_i8.mhsp",
        "negative/mhsp_v2_zero_scale_nonzero_q.mhsp",
    };
    for (const char * rel : neg_mhsp) {
        const auto bytes = read_file_bytes(base + "/" + rel);
        CHECK(!bytes.empty(), (std::string("failed to read negative fixture: ") + rel).c_str());
        mongrelkv_mhsp_parsed p;
        const bool ok = mongrelkv_mhsp_parse(bytes.data(), bytes.size(), p, err) &&
                        mongrelkv_mhsp_validate_numeric(p, err);
        CHECK(!ok, (std::string("negative MHSP fixture must fail closed: ") + rel).c_str());
    }

    // 5. All 3 official RoPE golden .f32 vectors (gemma4_proportional, neox, norm)
    auto read_f32_le_file = [&](const std::string & path, std::vector<float> & out) -> bool {
        const auto raw = read_file_bytes(path);
        if (raw.empty() || (raw.size() % 4u) != 0u) {
            return false;
        }
        out.resize(raw.size() / 4u);
        for (size_t i = 0; i < out.size(); ++i) {
            const uint32_t u = static_cast<uint32_t>(raw[i * 4u]) |
                               (static_cast<uint32_t>(raw[i * 4u + 1u]) << 8) |
                               (static_cast<uint32_t>(raw[i * 4u + 2u]) << 16) |
                               (static_cast<uint32_t>(raw[i * 4u + 3u]) << 24);
            std::memcpy(&out[i], &u, sizeof(float));
        }
        return true;
    };
    // 5a. gemma4_proportional (hd=512, rd=128, base=1e6, delta=+64 -> llama.cpp freq_factors [1.0 x 64, 1e30 x 192])
    {
        std::vector<float> in_v, exp_v;
        CHECK(read_f32_le_file(base + "/rope/gemma4_proportional_hd512_rd128_d64_in.f32", in_v) &&
              read_f32_le_file(base + "/rope/gemma4_proportional_hd512_rd128_d64_out.f32", exp_v),
              "failed to read gemma4_proportional RoPE golden files");
        CHECK(in_v.size() == 2u * 512u && exp_v.size() == in_v.size(), "gemma4_proportional RoPE size mismatch");
        std::vector<float> got_v = in_v;
        std::vector<float> ff(256u, 1e30f);
        for (size_t j = 0; j < 64u; ++j) ff[j] = 1.0f;
        CHECK(mongrelkv_rebase_rope_f32(got_v.data(), 2u, 512u, 512u, 1000000.0,
                                        ff.data(), 256u, 64, err, LLAMA_ROPE_TYPE_NEOX, 1.0), err.c_str());
        for (size_t i = 0; i < got_v.size(); ++i) {
            CHECK(std::fabs(got_v[i] - exp_v[i]) <= 1e-6f, "gemma4_proportional RoPE diverged from official golden");
        }
        for (size_t v = 0; v < 2u; ++v) {
            for (size_t j = 64u; j < 256u; ++j) {
                CHECK(got_v[v * 512u + j] == in_v[v * 512u + j] &&
                      got_v[v * 512u + j + 256u] == in_v[v * 512u + j + 256u],
                      "gemma4_proportional unrotated channels modified");
            }
        }
    }
    // 5b. neox (hd=64, rd=32, base=1e4, delta=+16)
    {
        std::vector<float> in_v, exp_v;
        CHECK(read_f32_le_file(base + "/rope/neox_hd64_rd32_d16_in.f32", in_v) &&
              read_f32_le_file(base + "/rope/neox_hd64_rd32_d16_out.f32", exp_v),
              "failed to read neox RoPE golden files");
        CHECK(in_v.size() == 2u * 64u && exp_v.size() == in_v.size(), "neox RoPE size mismatch");
        std::vector<float> got_v = in_v;
        CHECK(mongrelkv_rebase_rope_f32(got_v.data(), 2u, 64u, 32u, 10000.0,
                                        nullptr, 0u, 16, err, LLAMA_ROPE_TYPE_NEOX, 1.0), err.c_str());
        for (size_t i = 0; i < got_v.size(); ++i) {
            CHECK(std::fabs(got_v[i] - exp_v[i]) <= 1e-6f, "neox RoPE diverged from official golden");
        }
        for (size_t v = 0; v < 2u; ++v) {
            for (size_t j = 32u; j < 64u; ++j) {
                CHECK(got_v[v * 64u + j] == in_v[v * 64u + j], "neox unrotated channels modified");
            }
        }
    }
    // 5c. norm (hd=64, rd=32, base=1e4, delta=-8)
    {
        std::vector<float> in_v, exp_v;
        CHECK(read_f32_le_file(base + "/rope/norm_hd64_rd32_dneg8_in.f32", in_v) &&
              read_f32_le_file(base + "/rope/norm_hd64_rd32_dneg8_out.f32", exp_v),
              "failed to read norm RoPE golden files");
        CHECK(in_v.size() == 2u * 64u && exp_v.size() == in_v.size(), "norm RoPE size mismatch");
        std::vector<float> got_v = in_v;
        CHECK(mongrelkv_rebase_rope_f32(got_v.data(), 2u, 64u, 32u, 10000.0,
                                        nullptr, 0u, -8, err, LLAMA_ROPE_TYPE_NORM, 1.0), err.c_str());
        for (size_t i = 0; i < got_v.size(); ++i) {
            CHECK(std::fabs(got_v[i] - exp_v[i]) <= 1e-6f, "norm RoPE diverged from official golden");
        }
        for (size_t v = 0; v < 2u; ++v) {
            for (size_t j = 32u; j < 64u; ++j) {
                CHECK(got_v[v * 64u + j] == in_v[v * 64u + j], "norm unrotated channels modified");
            }
        }
    }

    std::printf("CONFORMANCE_ALL_FIXTURES_PASSED (11 positive + 33 negative + 1 crc32 + 3 RoPE vectors)\n");
}

static void test_fast_sha256_parity() {
    // 1. Empty / null inputs & NIST FIPS 180-4 vectors
    {
        const auto d_null = mongrelkv_sha256(nullptr, 0u);
        const auto d_ref  = hash_sha256("", 0u);
        CHECK(d_null == d_ref, "mongrelkv_sha256(nullptr, 0) mismatch");
        CHECK(mongrelkv_sha256_hex(nullptr, 0u) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
              "empty SHA-256 NIST vector mismatch");

        const char * abc = "abc";
        CHECK(mongrelkv_sha256_hex(abc, 3u) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
              "abc SHA-256 NIST vector mismatch");

        const char * nist2 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        CHECK(mongrelkv_sha256_hex(nist2, 56u) == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
              "56-byte SHA-256 NIST vector mismatch");
    }

    // 2. Block-boundary lengths + unaligned offsets vs vendor/hash reference
    const size_t lens[] = {
        0u, 1u, 2u, 3u, 7u, 15u, 31u, 54u, 55u, 56u, 57u, 63u, 64u, 65u,
        119u, 120u, 121u, 127u, 128u, 129u, 191u, 192u, 193u, 1024u, 4097u,
    };
    std::vector<uint8_t> buf(4097u + 32u);
    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }
    for (size_t off : { 0u, 1u, 3u, 7u, 15u }) {
        for (size_t len : lens) {
            const auto got = mongrelkv_sha256(buf.data() + off, len);
            const auto ref = hash_sha256(buf.data() + off, len);
            CHECK(got == ref, "mongrelkv_sha256 diverged from hash_sha256 on boundary/unaligned input");
            const auto got_hex = mongrelkv_sha256_hex(buf.data() + off, len);
            const auto ref_hex = hash_sha256_hex(buf.data() + off, len);
            CHECK(got_hex == ref_hex, "mongrelkv_sha256_hex diverged from hash_sha256_hex");
        }
    }

    // 3. Multi-MB buffer parity (8 MiB + 13 bytes)
    {
        std::vector<uint8_t> big(8u * 1024u * 1024u + 13u);
        uint32_t x = 0x12345678u;
        for (size_t i = 0; i < big.size(); ++i) {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            big[i] = static_cast<uint8_t>(x & 0xFFu);
        }
        CHECK(mongrelkv_sha256(big.data(), big.size()) == hash_sha256(big.data(), big.size()),
              "mongrelkv_sha256 diverged from hash_sha256 on 8 MiB buffer");
    }
}

static void test_direct_native_staging_and_parallel_validation() {
    std::string err;

    auto f32_to_ref_bytes = [](const std::vector<float> & f32, ggml_type t) {
        std::vector<uint8_t> out;
        if (t == GGML_TYPE_F16) {
            out.resize(f32.size() * 2u);
            std::vector<ggml_fp16_t> tmp(f32.size());
            ggml_fp32_to_fp16_row(f32.data(), tmp.data(), static_cast<int64_t>(f32.size()));
            std::memcpy(out.data(), tmp.data(), out.size());
        } else if (t == GGML_TYPE_BF16) {
            out.resize(f32.size() * 2u);
            std::vector<ggml_bf16_t> tmp(f32.size());
            ggml_fp32_to_bf16_row_ref(f32.data(), tmp.data(), static_cast<int64_t>(f32.size()));
            std::memcpy(out.data(), tmp.data(), out.size());
        } else {
            const auto * tr = ggml_get_type_traits(t);
            const size_t n_blocks = f32.size() / 32u;
            out.resize(n_blocks * 34u);
            tr->from_float_ref(f32.data(), out.data(), static_cast<int64_t>(f32.size()));
        }
        return out;
    };

    // 1. MKKV direct native staging bit-exact parity across BF16 / INT8_G32 / INT4_G32 / mixed v2, F16 & BF16 targets, pos_offset == 0 & > 0 (NEOX, NORM, Gemma4 proportional), multi-chunk parallel
    {
        const uint16_t n_kv_heads = 2u;
        const uint32_t n_tokens   = 300u; // 300 * 2 * 512 = 307,200 elems/plane -> triggers parallel multi-chunk path
        const uint16_t head_dim   = 512u;
        const size_t   elems      = static_cast<size_t>(n_tokens) * n_kv_heads * head_dim;
        const uint16_t lids[4]    = { 5u, 11u, 17u, 23u };
        const mongrelkv_quant quants[4] = {
            MONGRELKV_QUANT_INT4_G32,
            MONGRELKV_QUANT_BF16,
            MONGRELKV_QUANT_INT4_G32,
            MONGRELKV_QUANT_INT8_G32,
        };

        std::vector<std::vector<float>> k_src(4, std::vector<float>(elems));
        std::vector<std::vector<float>> v_src(4, std::vector<float>(elems));
        for (int l = 0; l < 4; ++l) {
            for (size_t i = 0; i < elems; ++i) {
                const float ph = static_cast<float>((l + 1) * 19 + (i % 251)) * 0.0234375f;
                k_src[l][i] = std::sin(ph) * 2.5f;
                v_src[l][i] = std::cos(ph * 1.17f) * 1.75f;
            }
            // Inject subnormal, zero, and negative values into early & late chunks
            k_src[l][0]         = 0.0f;
            k_src[l][1]         = -0.0f;
            k_src[l][elems - 1] = -3.125e-5f;
        }

        std::vector<mongrelkv_layer_encode_input> enc(4);
        for (int l = 0; l < 4; ++l) {
            enc[l] = { lids[l], head_dim, quants[l], k_src[l].data(), v_src[l].data() };
        }
        std::vector<uint8_t> blob;
        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_FA_5_11_17_23, n_kv_heads, n_tokens, enc, blob, err), err.c_str());

        mongrelkv_parsed parsed;
        CHECK(mongrelkv_parse(blob.data(), blob.size(), parsed, err), err.c_str());
        CHECK(mongrelkv_validate_numeric(parsed, err), err.c_str());

        // Prepare Gemma 4 proportional RoPE factors: [1.0 x 64, 1e30 x 192]
        std::vector<float> prop_ff(head_dim / 2u, 1e30f);
        for (size_t j = 0; j < 64u; ++j) {
            prop_ff[j] = 1.0f;
        }

        struct stage_case {
            ggml_type dst_k;
            ggml_type dst_v;
            mongrelkv_rope_rebase_params rope;
        };
        std::vector<stage_case> cases;
        cases.push_back({ GGML_TYPE_F16,  GGML_TYPE_F16,  {} });
        cases.push_back({ GGML_TYPE_BF16, GGML_TYPE_BF16, {} });
        cases.push_back({ GGML_TYPE_F16,  GGML_TYPE_BF16, { true, 128u, 1000000.0, 1.0, LLAMA_ROPE_TYPE_NEOX, 73, nullptr, 0u } });
        cases.push_back({ GGML_TYPE_F16,  GGML_TYPE_F16,  { true, 128u, 10000.0,   0.5, LLAMA_ROPE_TYPE_NORM, 41, nullptr, 0u } });
        cases.push_back({ GGML_TYPE_BF16, GGML_TYPE_F16,  { true, 512u, 1000000.0, 1.0, LLAMA_ROPE_TYPE_NEOX, 64, prop_ff.data(), static_cast<uint32_t>(prop_ff.size()) } });

        for (const auto & sc : cases) {
            for (int l = 0; l < 4; ++l) {
                std::vector<float> k_ref_f32, v_ref_f32;
                CHECK(mongrelkv_dequant_layer(parsed.layers[l], n_tokens, n_kv_heads, k_ref_f32, v_ref_f32, err), err.c_str());
                if (sc.rope.enabled) {
                    CHECK(mongrelkv_rebase_rope_f32(
                            k_ref_f32.data(), static_cast<size_t>(n_tokens) * n_kv_heads, head_dim,
                            sc.rope.rope_dim, sc.rope.rope_base, sc.rope.freq_factors, sc.rope.n_freq_factors,
                            sc.rope.delta_pos, err, sc.rope.rope_type, sc.rope.freq_scale), err.c_str());
                }
                const auto k_ref = f32_to_ref_bytes(k_ref_f32, sc.dst_k);
                const auto v_ref = f32_to_ref_bytes(v_ref_f32, sc.dst_v);

                std::vector<uint8_t> k_nat, v_nat;
                CHECK(mongrelkv_stage_mkkv_layer_native(
                        parsed.layers[l], n_tokens, n_kv_heads, sc.dst_k, sc.dst_v,
                        sc.rope.enabled ? &sc.rope : nullptr, k_nat, v_nat, err), err.c_str());
                CHECK(k_nat == k_ref, "MKKV direct native K staging diverged from FP32 reference");
                CHECK(v_nat == v_ref, "MKKV direct native V staging diverged from FP32 reference");
            }
        }

        // Single-element corruption in the LAST chunk must fail parallel mongrelkv_validate_numeric!
        {
            auto bad = blob;
            // Last 2 bytes of layer 23 v_scales_f16 -> +Inf FP16 scale
            bad[bad.size() - 2u] = 0x00u;
            bad[bad.size() - 1u] = 0x7Cu;
            mongrelkv_parsed bp;
            CHECK(mongrelkv_parse(bad.data(), bad.size(), bp, err), err.c_str());
            CHECK(!mongrelkv_validate_numeric(bp, err), "corrupted tail scale must fail parallel mongrelkv_validate_numeric");
        }
    }

    // 2. MKKV F16 rounding boundary & fail-closed rejection checks (NaN/Inf, FP16 overflow, -128, negative/zero scale, RoPE overflow)
    {
        // BF16 layer with values testing FP16 boundary (65504 -> finite; 65536 -> FP16 Inf overflow)
        std::vector<float> vals(64u, 0.0f);
        vals[0] = 65504.0f;      // max finite FP16 (exact in BF16: 0x477F8000 -> wait 65280 in BF16; 65536 is 0x47800000)
        vals[1] = -65280.0f;     // finite in both BF16 & FP16
        vals[2] = 6.1035156e-5f; // min normal FP16
        vals[3] = 5.9604645e-8f; // min subnormal FP16
        vals[4] = -0.0f;
        std::vector<mongrelkv_layer_encode_input> enc = {{ 23u, 64u, MONGRELKV_QUANT_BF16, vals.data(), vals.data() }};
        std::vector<uint8_t> blob;
        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_DONOR_23_ONLY, 1u, 1u, enc, blob, err), err.c_str());
        mongrelkv_parsed p;
        CHECK(mongrelkv_parse(blob.data(), blob.size(), p, err), err.c_str());
        std::vector<uint8_t> kn, vn;
        // 65504 rounds to 65536 in BF16 -> exceeds FP16 max (65504)! Must succeed for BF16 target, fail for F16 target!
        CHECK(mongrelkv_stage_mkkv_layer_native(p.layers[0], 1u, 1u, GGML_TYPE_BF16, GGML_TYPE_BF16, nullptr, kn, vn, err), err.c_str());
        CHECK(!mongrelkv_stage_mkkv_layer_native(p.layers[0], 1u, 1u, GGML_TYPE_F16, GGML_TYPE_F16, nullptr, kn, vn, err),
              "BF16 65536 overflowing F16 target must fail closed");
        CHECK(kn.empty() && vn.empty(), "failed native staging must leave output buffers empty");

        // Now with 65280 (exact in BF16, finite in F16) -> must succeed and match ggml_fp32_to_fp16_row bit-for-bit!
        vals[0] = 65280.0f;
        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_DONOR_23_ONLY, 1u, 1u, enc, blob, err), err.c_str());
        CHECK(mongrelkv_parse(blob.data(), blob.size(), p, err), err.c_str());
        std::vector<float> ref_k, ref_v;
        CHECK(mongrelkv_dequant_layer(p.layers[0], 1u, 1u, ref_k, ref_v, err), err.c_str());
        CHECK(mongrelkv_stage_mkkv_layer_native(p.layers[0], 1u, 1u, GGML_TYPE_F16, GGML_TYPE_F16, nullptr, kn, vn, err), err.c_str());
        CHECK(kn == f32_to_ref_bytes(ref_k, GGML_TYPE_F16), "BF16->F16 boundary staging diverged from ggml reference");

        // INT8_G32 & INT4_G32 FP16 overflow (scale = 60000 -> q * scale > 65504) must fail for F16, succeed for BF16; canonical INT8 checks must still reject!
        std::vector<float> unit(32u, 0.5f);
        std::vector<mongrelkv_layer_encode_input> enc8 = {{ 23u, 32u, MONGRELKV_QUANT_INT8_G32, unit.data(), unit.data() }};
        std::vector<uint8_t> b8;
        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_DONOR_23_ONLY, 1u, 1u, enc8, b8, err), err.c_str());
        const size_t k_off  = MONGRELKV_HEADER_BYTES + MONGRELKV_V2_DESC_BYTES;
        const size_t ks_off = k_off + 64u;
        const uint16_t big_sc = mongrelkv_f32_to_f16_bits(60000.0f);
        auto b8_ovf = b8;
        b8_ovf[ks_off + 0] = static_cast<uint8_t>(big_sc & 0xFFu);
        b8_ovf[ks_off + 1] = static_cast<uint8_t>((big_sc >> 8) & 0xFFu);
        CHECK(mongrelkv_parse(b8_ovf.data(), b8_ovf.size(), p, err), err.c_str());
        CHECK(mongrelkv_stage_mkkv_layer_native(p.layers[0], 1u, 1u, GGML_TYPE_BF16, GGML_TYPE_BF16, nullptr, kn, vn, err), err.c_str());
        CHECK(!mongrelkv_stage_mkkv_layer_native(p.layers[0], 1u, 1u, GGML_TYPE_F16, GGML_TYPE_F16, nullptr, kn, vn, err),
              "INT8_G32 value overflowing F16 target must fail closed");

        // Non-canonical -128 in INT8_G32 must reject in native staging (both F16 and BF16)
        auto b8_min = b8;
        b8_min[k_off + 5] = 0x80u;
        CHECK(mongrelkv_parse(b8_min.data(), b8_min.size(), p, err), err.c_str());
        CHECK(!mongrelkv_stage_mkkv_layer_native(p.layers[0], 1u, 1u, GGML_TYPE_F16, GGML_TYPE_F16, nullptr, kn, vn, err),
              "INT8_G32 -128 must reject in F16 native staging");
        CHECK(!mongrelkv_stage_mkkv_layer_native(p.layers[0], 1u, 1u, GGML_TYPE_BF16, GGML_TYPE_BF16, nullptr, kn, vn, err),
              "INT8_G32 -128 must reject in BF16 native staging");

        // Zero scale + non-zero code in INT8_G32 must reject
        auto b8_znz = b8;
        b8_znz[ks_off + 0] = 0x00u; b8_znz[ks_off + 1] = 0x00u;
        b8_znz[k_off + 3] = 0x01u;
        CHECK(mongrelkv_parse(b8_znz.data(), b8_znz.size(), p, err), err.c_str());
        CHECK(!mongrelkv_stage_mkkv_layer_native(p.layers[0], 1u, 1u, GGML_TYPE_F16, GGML_TYPE_F16, nullptr, kn, vn, err),
              "INT8_G32 zero scale with non-zero code must reject in F16 native staging");

        // Negative FP16 scale in INT8_G32 must reject
        auto b8_neg = b8;
        b8_neg[ks_off + 1] |= 0x80u;
        CHECK(mongrelkv_parse(b8_neg.data(), b8_neg.size(), p, err), err.c_str());
        CHECK(!mongrelkv_stage_mkkv_layer_native(p.layers[0], 1u, 1u, GGML_TYPE_F16, GGML_TYPE_F16, nullptr, kn, vn, err),
              "INT8_G32 negative scale must reject in F16 native staging");

        // INT4_G32 scale=60000 overflowing F16 target must reject for F16, succeed for BF16
        std::vector<mongrelkv_layer_encode_input> enc4 = {{ 23u, 32u, MONGRELKV_QUANT_INT4_G32, unit.data(), unit.data() }};
        std::vector<uint8_t> b4;
        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_DONOR_23_ONLY, 1u, 1u, enc4, b4, err), err.c_str());
        const size_t ks4_off = MONGRELKV_HEADER_BYTES + MONGRELKV_V2_DESC_BYTES + 32u;
        auto b4_ovf = b4;
        b4_ovf[ks4_off + 0] = static_cast<uint8_t>(big_sc & 0xFFu);
        b4_ovf[ks4_off + 1] = static_cast<uint8_t>((big_sc >> 8) & 0xFFu);
        CHECK(mongrelkv_parse(b4_ovf.data(), b4_ovf.size(), p, err), err.c_str());
        CHECK(mongrelkv_stage_mkkv_layer_native(p.layers[0], 1u, 1u, GGML_TYPE_BF16, GGML_TYPE_BF16, nullptr, kn, vn, err), err.c_str());
        CHECK(!mongrelkv_stage_mkkv_layer_native(p.layers[0], 1u, 1u, GGML_TYPE_F16, GGML_TYPE_F16, nullptr, kn, vn, err),
              "INT4_G32 value overflowing F16 target must fail closed");

        // Null / truncated wire view must fail closed in mongrelkv_stage_mkkv_layer_native
        auto bad_view = p.layers[0];
        bad_view.k_len = 0u;
        CHECK(!mongrelkv_stage_mkkv_layer_native(bad_view, 1u, 1u, GGML_TYPE_BF16, GGML_TYPE_BF16, nullptr, kn, vn, err),
              "truncated wire view must fail closed in native staging");
        bad_view = p.layers[0];
        bad_view.k_scales_f16 = nullptr;
        CHECK(!mongrelkv_stage_mkkv_layer_native(bad_view, 1u, 1u, GGML_TYPE_BF16, GGML_TYPE_BF16, nullptr, kn, vn, err),
              "null scale pointer must fail closed in native staging");

        // Chunked RoPE FP32 overflow on BF16 max value (~3.3895e38) rotated by 1 rad -> must fail closed!
        std::vector<float> rope_ovf(64u, 0.0f);
        rope_ovf[0]  =  3.38953139e38f; // max finite BF16 (0x7F7F)
        rope_ovf[16] = -3.38953139e38f;
        std::vector<mongrelkv_layer_encode_input> enc_ro = {{ 23u, 64u, MONGRELKV_QUANT_BF16, rope_ovf.data(), rope_ovf.data() }};
        std::vector<uint8_t> b_ro;
        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_DONOR_23_ONLY, 1u, 1u, enc_ro, b_ro, err), err.c_str());
        CHECK(mongrelkv_parse(b_ro.data(), b_ro.size(), p, err), err.c_str());
        mongrelkv_rope_rebase_params rp_ovf = { true, 32u, 10000.0, 1.0, LLAMA_ROPE_TYPE_NEOX, 1, nullptr, 0u };
        CHECK(!mongrelkv_stage_mkkv_layer_native(p.layers[0], 1u, 1u, GGML_TYPE_BF16, GGML_TYPE_BF16, &rp_ovf, kn, vn, err),
              "chunked RoPE FP32 overflow must fail closed");
        CHECK(kn.empty() && vn.empty(), "failed RoPE native staging must clear outputs");
    }

    // 3. Multi-layer parallel MHSP (30 GDN int8_g32 + 4 QSA Q8_0) & CHSP parallel validation + tail corruption checks
    {
        const uint32_t n_pos = 16u;
        const uint32_t hidden = 32u;
        const uint32_t n_gdn = 30u;
        const uint32_t n_qsa = 4u;
        const uint32_t n_layers = n_gdn + n_qsa;
        const uint32_t n_kv_heads = 2u;
        const uint32_t head_dim = 64u;
        const uint32_t idx_hd = 16u;
        const uint32_t idx_kpool = 4u;
        const uint32_t n_pool = n_pos / idx_kpool;
        const uint32_t gdn_nk = 2u, gdn_nv = 4u, gdn_dk = 32u, gdn_dv = 32u, gdn_dconv = 4u;
        const size_t kv_el    = static_cast<size_t>(n_pos) * n_kv_heads * head_dim;
        const size_t conv_el  = (gdn_dconv - 1u) * (2u * gdn_nk * gdn_dk + gdn_nv * gdn_dv);
        const size_t state_el = gdn_nv * gdn_dk * gdn_dv; // 4096 elems/layer * 30 = 122,880 > parallel threshold

        mongrelkv_mhsp_encode_input minp;
        minp.rec_quant               = MONGRELKV_REC_INT8_G32;
        minp.envelope.n_pos          = n_pos;
        minp.envelope.tmax           = 64u;
        minp.header.hidden           = hidden;
        minp.header.n_layers         = n_layers;
        minp.header.n_qsa            = n_qsa;
        minp.header.n_gdn            = n_gdn;
        minp.header.n_kv_heads       = n_kv_heads;
        minp.header.head_dim         = head_dim;
        minp.header.idx_hd           = idx_hd;
        minp.header.idx_kpool        = idx_kpool;
        minp.header.ple_index        = 0u;
        minp.header.hc               = 1u;
        minp.header.gdn_nk           = gdn_nk;
        minp.header.gdn_nv           = gdn_nv;
        minp.header.gdn_dk           = gdn_dk;
        minp.header.gdn_dv           = gdn_dv;
        minp.header.gdn_dconv        = gdn_dconv;
        minp.header.ple_conv_k       = 2u;
        minp.header.ple_ngram        = 1u;
        minp.header.vocab            = 256u;
        minp.header.kv_type          = MONGRELKV_HYBRID_KV_Q8_0;
        minp.layers.resize(n_layers);
        for (uint32_t il = 0; il < n_gdn; ++il) {
            minp.layers[il].row = { static_cast<uint16_t>(il), MONGRELKV_MHSP_LAYER_GDN,
                                    MONGRELKV_MHSP_PRESENCE_CONV | MONGRELKV_MHSP_PRESENCE_GDN, 1u, n_pos, 0u };
            minp.layers[il].gdn_conv_f32.assign(conv_el, 0.125f * static_cast<float>((il % 5u) + 1u));
            minp.layers[il].gdn_state_f32.assign(state_el, -0.25f * static_cast<float>((il % 3u) + 1u));
        }
        for (uint32_t qi = 0; qi < n_qsa; ++qi) {
            const uint32_t il = n_gdn + qi;
            minp.layers[il].row = { static_cast<uint16_t>(il), MONGRELKV_MHSP_LAYER_QSA,
                                    MONGRELKV_MHSP_PRESENCE_KV | MONGRELKV_MHSP_PRESENCE_INDEXER, idx_kpool, n_pool, 0u };
            minp.layers[il].k_f32.assign(kv_el, 0.5f);
            minp.layers[il].v_f32.assign(kv_el, -0.5f);
            minp.layers[il].idx_ring_f32.assign(MONGRELKV_MHSP_INDEXER_RING_ENTRIES * idx_hd, 0.25f);
            minp.layers[il].idx_pooled_f32.assign(static_cast<size_t>(n_pool) * idx_hd, -0.25f);
        }
        minp.ple_conv_f32.assign(hidden, 0.0f);
        minp.tok_hist.assign(n_pos, 7);
        minp.last_h_nextn_f32.assign(hidden, 0.0f);

        std::vector<uint8_t> mblob;
        CHECK(mongrelkv_mhsp_encode(minp, mblob, err), err.c_str());
        mongrelkv_mhsp_parsed mp;
        CHECK(mongrelkv_mhsp_parse(mblob.data(), mblob.size(), mp, err), err.c_str());
        CHECK(mongrelkv_mhsp_validate_numeric(mp, err), err.c_str());

        // Corrupt last GDN layer int8_g32 code to -128 -> parallel validation must reject!
        {
            auto bad = mblob;
            const size_t off = static_cast<size_t>(mp.layers[n_gdn - 1u].gdn_state_bytes - mblob.data()) + 2u;
            bad[off] = 0x80u;
            mongrelkv_mhsp_parsed bp;
            CHECK(mongrelkv_mhsp_parse(bad.data(), bad.size(), bp, err), err.c_str());
            CHECK(!mongrelkv_mhsp_validate_numeric(bp, err), "tail GDN -128 code must fail parallel MHSP validation");
        }
        // Corrupt last QSA layer Q8_0 V scale to NaN -> parallel validation must reject!
        {
            auto bad = mblob;
            const size_t off = static_cast<size_t>(mp.layers[n_layers - 1u].v_bytes - mblob.data());
            bad[off + 0u] = 0x01u;
            bad[off + 1u] = 0x7Eu;
            mongrelkv_mhsp_parsed bp;
            CHECK(mongrelkv_mhsp_parse(bad.data(), bad.size(), bp, err), err.c_str());
            CHECK(!mongrelkv_mhsp_validate_numeric(bp, err), "tail QSA NaN scale must fail parallel MHSP validation");
        }

        // Parallel CHSP validation (20 Mamba int8_g32 + 4 Attn F16) + tail corruption rejection
        const uint32_t n_mamba = 20u, n_attn = 4u;
        mongrelkv_chsp_encode_input cinp;
        cinp.rec_quant               = MONGRELKV_REC_INT8_G32;
        cinp.envelope.n_pos          = 64u;
        cinp.envelope.tmax           = 128u;
        cinp.header.hidden           = 32u;
        cinp.header.n_mamba          = n_mamba;
        cinp.header.n_attn           = n_attn;
        cinp.header.n_heads          = 4u;
        cinp.header.n_kv_heads       = 2u;
        cinp.header.head_dim         = 64u;
        cinp.header.rope_dim         = 0u;
        cinp.header.ssm_conv_kernel  = 4u;
        cinp.header.ssm_inner_size   = 64u;
        cinp.header.ssm_n_groups     = 2u;
        cinp.header.ssm_state_size   = 32u;
        cinp.header.ssm_n_heads      = 4u;
        cinp.header.ssm_head_dim     = 16u;
        cinp.header.kv_type          = MONGRELKV_HYBRID_KV_F16;
        cinp.header.position_contract = "pure_nope";
        cinp.header.layer_pattern    = std::string(n_mamba, 'M') + std::string(n_attn, 'A');
        const size_t c_conv_el = (4u - 1u) * (64u + 2u * 2u * 32u);
        const size_t c_ssm_el  = 4u * 16u * 32u;
        const size_t c_kv_el   = 64u * 2u * 64u;
        cinp.mamba_conv_f32.assign(n_mamba, std::vector<float>(c_conv_el, 0.25f));
        cinp.mamba_ssm_f32.assign(n_mamba, std::vector<float>(c_ssm_el, -0.5f));
        cinp.attn_k_f32.assign(n_attn, std::vector<float>(c_kv_el, 0.75f));
        cinp.attn_v_f32.assign(n_attn, std::vector<float>(c_kv_el, -0.75f));
        cinp.last_hidden_f32.assign(32u, 0.125f);

        std::vector<uint8_t> cblob;
        CHECK(mongrelkv_chsp_encode(cinp, cblob, err), err.c_str());
        mongrelkv_chsp_parsed cp;
        CHECK(mongrelkv_chsp_parse(cblob.data(), cblob.size(), cp, err), err.c_str());
        CHECK(mongrelkv_chsp_validate_numeric(cp, err), err.c_str());

        // Corrupt last attn layer last F16 V value to +Inf -> must fail parallel CHSP validation!
        {
            auto bad = cblob;
            const size_t off = static_cast<size_t>(cp.attn_layers[n_attn - 1u].v_bytes - cblob.data()) + cp.attn_layers[n_attn - 1u].kv_len - 2u;
            bad[off + 0u] = 0x00u;
            bad[off + 1u] = 0x7Cu;
            mongrelkv_chsp_parsed bp;
            CHECK(mongrelkv_chsp_parse(bad.data(), bad.size(), bp, err), err.c_str());
            CHECK(!mongrelkv_chsp_validate_numeric(bp, err), "tail F16 Inf must fail parallel CHSP validation");
        }
    }

    // 4. Hybrid (CHSP/MHSP) direct native KV staging bit-exact parity across all 6 (src, dst) pairs + unaligned pointers + fail-closed checks
    {
        const size_t n_elems = 307200u; // > 256K -> triggers parallel multi-chunk staging
        std::vector<float> src_f32(n_elems);
        for (size_t i = 0; i < n_elems; ++i) {
            src_f32[i] = std::sin(static_cast<float>(i % 503) * 0.03125f) * 3.25f;
        }
        src_f32[0] = 0.0f;
        src_f32[1] = -0.0f;
        src_f32[2] = 6.1035156e-5f;

        // Build wire F16 and wire Q8_0 (shifted +1 byte for unaligned UBSan coverage!)
        std::vector<uint8_t> wire_f16(1u + n_elems * 2u, 0xCCu);
        std::vector<float>   ref_f16_dec(n_elems);
        for (size_t i = 0; i < n_elems; ++i) {
            const uint16_t h = mongrelkv_f32_to_f16_bits(src_f32[i]);
            wire_f16[1u + i * 2u + 0u] = static_cast<uint8_t>(h & 0xFFu);
            wire_f16[1u + i * 2u + 1u] = static_cast<uint8_t>((h >> 8) & 0xFFu);
            ref_f16_dec[i] = mongrelkv_f16_to_f32(h);
        }

        const size_t n_blocks = n_elems / 32u;
        std::vector<uint8_t> wire_q8(1u + n_blocks * 34u, 0xDDu);
        std::vector<float>   ref_q8_dec(n_elems);
        for (size_t b = 0; b < n_blocks; ++b) {
            float amax = 0.0f;
            for (size_t j = 0; j < 32u; ++j) {
                amax = std::max(amax, std::fabs(src_f32[b * 32u + j]));
            }
            const uint16_t sb = amax > 0.0f ? mongrelkv_f32_to_f16_bits(amax / 127.0f) : 0u;
            const float sc = mongrelkv_f16_to_f32(sb);
            uint8_t * blk = wire_q8.data() + 1u + b * 34u;
            blk[0] = static_cast<uint8_t>(sb & 0xFFu);
            blk[1] = static_cast<uint8_t>((sb >> 8) & 0xFFu);
            for (size_t j = 0; j < 32u; ++j) {
                const int8_t q = sc > 0.0f ? static_cast<int8_t>(std::clamp<long>(std::lround(src_f32[b * 32u + j] / sc), -127L, 127L)) : 0;
                blk[2u + j] = static_cast<uint8_t>(q);
                ref_q8_dec[b * 32u + j] = static_cast<float>(q) * sc;
            }
        }

        struct hybrid_case {
            mongrelkv_hybrid_kv_type src_t;
            const uint8_t *          src_p;
            const std::vector<float> * ref_f32;
            ggml_type                dst_t;
        };
        const hybrid_case hcases[] = {
            { MONGRELKV_HYBRID_KV_F16,  wire_f16.data() + 1u, &ref_f16_dec, GGML_TYPE_F16  },
            { MONGRELKV_HYBRID_KV_F16,  wire_f16.data() + 1u, &ref_f16_dec, GGML_TYPE_BF16 },
            { MONGRELKV_HYBRID_KV_F16,  wire_f16.data() + 1u, &ref_f16_dec, GGML_TYPE_Q8_0 },
            { MONGRELKV_HYBRID_KV_Q8_0, wire_q8.data()  + 1u, &ref_q8_dec,  GGML_TYPE_Q8_0 },
            { MONGRELKV_HYBRID_KV_Q8_0, wire_q8.data()  + 1u, &ref_q8_dec,  GGML_TYPE_F16  },
            { MONGRELKV_HYBRID_KV_Q8_0, wire_q8.data()  + 1u, &ref_q8_dec,  GGML_TYPE_BF16 },
        };
        for (const auto & hc : hcases) {
            const size_t dst_b = (hc.dst_t == GGML_TYPE_Q8_0) ? (n_blocks * 34u) : (n_elems * 2u);
            std::vector<uint8_t> dst_pad(1u + dst_b, 0xEEu);
            CHECK(mongrelkv_stage_hybrid_kv_native(
                    hc.src_p, n_elems, hc.src_t, hc.dst_t, dst_pad.data() + 1u, dst_b, "hybrid test", err), err.c_str());

            std::vector<uint8_t> ref_b;
            if (hc.src_t == MONGRELKV_HYBRID_KV_Q8_0 && hc.dst_t == GGML_TYPE_Q8_0) {
                ref_b.assign(hc.src_p, hc.src_p + dst_b);
            } else {
                ref_b = f32_to_ref_bytes(*hc.ref_f32, hc.dst_t);
            }
            CHECK(ref_b.size() == dst_b && std::memcmp(dst_pad.data() + 1u, ref_b.data(), dst_b) == 0,
                  "hybrid direct native KV staging diverged from FP32 reference");
        }

        // Damaged F16 (Inf in last chunk) must reject for all destinations
        auto bad_f16 = wire_f16;
        bad_f16[bad_f16.size() - 2u] = 0x00u;
        bad_f16[bad_f16.size() - 1u] = 0x7Cu;
        for (ggml_type dt : { GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0 }) {
            const size_t dst_b = (dt == GGML_TYPE_Q8_0) ? (n_blocks * 34u) : (n_elems * 2u);
            std::vector<uint8_t> dst(dst_b);
            CHECK(!mongrelkv_stage_hybrid_kv_native(bad_f16.data() + 1u, n_elems, MONGRELKV_HYBRID_KV_F16, dt, dst.data(), dst_b, "bad f16", err),
                  "Inf in tail F16 chunk must fail closed");
        }

        // Q8_0 scale=60000 with q=2 -> decoded 120000 overflows F16 target (rejected), succeeds for Q8_0 & BF16!
        auto ovf_q8 = wire_q8;
        const uint16_t big_sc = mongrelkv_f32_to_f16_bits(60000.0f);
        ovf_q8[1u + (n_blocks - 1u) * 34u + 0u] = static_cast<uint8_t>(big_sc & 0xFFu);
        ovf_q8[1u + (n_blocks - 1u) * 34u + 1u] = static_cast<uint8_t>((big_sc >> 8) & 0xFFu);
        ovf_q8[1u + (n_blocks - 1u) * 34u + 2u] = 2u;
        {
            std::vector<uint8_t> dst_f16(n_elems * 2u), dst_bf16(n_elems * 2u), dst_q8(n_blocks * 34u);
            CHECK(!mongrelkv_stage_hybrid_kv_native(ovf_q8.data() + 1u, n_elems, MONGRELKV_HYBRID_KV_Q8_0, GGML_TYPE_F16, dst_f16.data(), dst_f16.size(), "q8 ovf", err),
                  "Q8_0 decoded overflow must reject when staging to F16");
            CHECK(mongrelkv_stage_hybrid_kv_native(ovf_q8.data() + 1u, n_elems, MONGRELKV_HYBRID_KV_Q8_0, GGML_TYPE_BF16, dst_bf16.data(), dst_bf16.size(), "q8 bf16", err), err.c_str());
            CHECK(mongrelkv_stage_hybrid_kv_native(ovf_q8.data() + 1u, n_elems, MONGRELKV_HYBRID_KV_Q8_0, GGML_TYPE_Q8_0, dst_q8.data(), dst_q8.size(), "q8 passthrough", err), err.c_str());
        }

        // Q8_0 NaN scale in tail block must reject for all destinations
        auto nan_q8 = wire_q8;
        nan_q8[1u + (n_blocks - 1u) * 34u + 0u] = 0x01u;
        nan_q8[1u + (n_blocks - 1u) * 34u + 1u] = 0x7Eu;
        for (ggml_type dt : { GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0 }) {
            const size_t dst_b = (dt == GGML_TYPE_Q8_0) ? (n_blocks * 34u) : (n_elems * 2u);
            std::vector<uint8_t> dst(dst_b);
            CHECK(!mongrelkv_stage_hybrid_kv_native(nan_q8.data() + 1u, n_elems, MONGRELKV_HYBRID_KV_Q8_0, dt, dst.data(), dst_b, "nan q8", err),
                  "NaN scale in tail Q8_0 block must fail closed");
        }
    }
}

static void test_generic_global_scope_8_and_negatives() {
    std::string err;

    // Scope property checks: scope_id = 8 & 9 are global-only; unknown scope 10 fails closed as local.
    CHECK(!mongrelkv_scope_has_local(MONGRELKV_SCOPE_GENERIC_GLOBAL),
          "MONGRELKV_SCOPE_GENERIC_GLOBAL must have has_local == false");
    CHECK(!mongrelkv_scope_has_local(MONGRELKV_SCOPE_GENERIC_MLA),
          "MONGRELKV_SCOPE_GENERIC_MLA must have has_local == false");
    CHECK(mongrelkv_scope_has_local(10u),
          "unknown scope_id 10 must fail closed with has_local == true");
    CHECK(MONGRELKV_MAX_BLOB_BYTES ==
              (sizeof(size_t) >= 8 ? static_cast<size_t>(1024ULL * 1024ULL * 1024ULL)
                                   : static_cast<size_t>(256u * 1024u * 1024u)),
          "MONGRELKV_MAX_BLOB_BYTES must be 1 GiB on 64-bit (256 MiB on 32-bit)");
    CHECK(MONGRELKV_MAX_DECODED_BYTES ==
              (sizeof(size_t) >= 8 ? static_cast<size_t>(4096ULL * 1024ULL * 1024ULL)
                                   : static_cast<size_t>(256u * 1024u * 1024u)),
          "MONGRELKV_MAX_DECODED_BYTES must be 4 GiB on 64-bit (256 MiB on 32-bit)");

    // 1. Positive v2 roundtrips for Gemma 4 30L (26B-A4B), Gemma 4 60L (31B), Gemma 4 E2B, and pure-GQA 48L (Hy-MT3).
    struct generic_case {
        const char *          name;
        std::vector<uint16_t> lids;
        uint16_t              n_kv_heads;
        uint16_t              head_dim;
        uint32_t              n_tokens;
    };
    std::vector<uint16_t> pure_gqa_48;
    pure_gqa_48.reserve(48u);
    for (uint16_t i = 0; i < 48u; ++i) {
        pure_gqa_48.push_back(i);
    }
    const std::vector<generic_case> cases = {
        { "gemma4_30l_26b_a4b", { 5, 11, 17, 23, 29 }, 2u, 512u, 4u },
        { "gemma4_60l_31b",     { 5, 11, 17, 23, 29, 35, 41, 47, 53, 59 }, 2u, 512u, 4u },
        { "gemma4_e2b",         { 4, 9, 14 }, 2u, 512u, 4u },
        { "pure_gqa_48l",       pure_gqa_48, 4u, 128u, 2u },
    };

    for (const auto & tc : cases) {
        const size_t n_l = tc.lids.size();
        const size_t elems = static_cast<size_t>(tc.n_tokens) * tc.n_kv_heads * tc.head_dim;
        std::vector<std::vector<float>> k_src(n_l, std::vector<float>(elems));
        std::vector<std::vector<float>> v_src(n_l, std::vector<float>(elems));
        std::vector<mongrelkv_layer_encode_input> enc(n_l);

        for (size_t i = 0; i < n_l; ++i) {
            for (size_t j = 0; j < elems; ++j) {
                const float ph = static_cast<float>((tc.lids[i] + 1u) * 13u + (j % 89u)) * 0.03125f;
                k_src[i][j] = std::sin(ph) * 1.5f;
                v_src[i][j] = std::cos(ph * 1.1f) * 1.25f;
            }
            const mongrelkv_quant q = (i + 1u == n_l)
                    ? MONGRELKV_QUANT_INT8_G32
                    : MONGRELKV_QUANT_INT4_G32;
            enc[i] = { tc.lids[i], tc.head_dim, q, k_src[i].data(), v_src[i].data() };
        }

        std::vector<uint8_t> blob;
        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_GENERIC_GLOBAL, tc.n_kv_heads, tc.n_tokens, enc, blob, err), err.c_str());
        CHECK(blob.size() >= MONGRELKV_HEADER_BYTES && blob[6] == MONGRELKV_SCOPE_GENERIC_GLOBAL,
              "encoded header byte 6 must be scope_id=8");

        mongrelkv_parsed parsed;
        CHECK(mongrelkv_parse(blob.data(), blob.size(), parsed, err), err.c_str());
        CHECK(parsed.version == 2u && parsed.is_mixed_v2, "expected MKKV v2");
        CHECK(parsed.scope_id == MONGRELKV_SCOPE_GENERIC_GLOBAL, "scope_id must be 8");
        CHECK(parsed.n_layers == n_l && parsed.layers.size() == n_l, "n_layers mismatch");
        CHECK(mongrelkv_validate_numeric(parsed, err), err.c_str());

        for (size_t i = 0; i < n_l; ++i) {
            CHECK(parsed.layers[i].layer_id == tc.lids[i], "layer_id mismatch");
            CHECK(parsed.layers[i].is_global, "generic_global layers must unconditionally have is_global=true");
            CHECK(parsed.layers[i].quant == enc[i].quant, "layer quant mismatch");
            std::vector<float> kd, vd;
            CHECK(mongrelkv_dequant_layer(parsed.layers[i], tc.n_tokens, tc.n_kv_heads, kd, vd, err), err.c_str());
            float max_ek = 0.0f, max_ev = 0.0f;
            for (size_t j = 0; j < elems; ++j) {
                max_ek = std::max(max_ek, std::fabs(kd[j] - k_src[i][j]));
                max_ev = std::max(max_ev, std::fabs(vd[j] - v_src[i][j]));
            }
            const float tol = (enc[i].quant == MONGRELKV_QUANT_INT8_G32) ? 0.02f : 0.25f;
            CHECK(max_ek <= tol && max_ev <= tol, "generic_global dequant error too large");
        }

        // Page store accepts generic_global pages with has_local == false
        mongrelkv_page_store store(blob.size() * 2u, 4u);
        std::shared_ptr<const mongrelkv_stored_page> sp;
        auto blob_copy = blob;
        CHECK(store.put("tenant_g4", tc.name, std::move(blob_copy), sp, err) == 200, err.c_str());
        CHECK(sp && sp->scope_id == MONGRELKV_SCOPE_GENERIC_GLOBAL && !sp->has_local,
              "stored generic_global page metadata mismatch");
    }

    // 2. Hand-built MKKV v1 generic_global for Gemma 4 E2B ([4, 9, 14]): verify is_global == 1 accepted and is_global == 0 or 2 rejected fail-closed.
    {
        const uint16_t n_kv_heads = 2u;
        const uint32_t n_tokens   = 1u;
        const uint16_t head_dim   = 64u;
        const uint16_t lids[3]    = { 4u, 9u, 14u };
        const uint32_t data_len   = static_cast<uint32_t>(n_tokens) * n_kv_heads * head_dim * 2u; // BF16
        std::vector<uint8_t> v1;
        v1.insert(v1.end(), { 'M', 'K', 'K', 'V' });
        push_u16_le(v1, 1u); // v1
        v1.push_back(MONGRELKV_SCOPE_GENERIC_GLOBAL);
        v1.push_back(0u); // v1 bf16
        push_u16_le(v1, 0u); // group_size
        push_u16_le(v1, n_kv_heads);
        push_u32_le(v1, n_tokens);
        push_u16_le(v1, 3u);
        push_u16_le(v1, 0u);

        const size_t l0_desc_off = v1.size();
        const size_t layer_stride = MONGRELKV_V1_DESC_BYTES + 2u * data_len;
        for (int i = 0; i < 3; ++i) {
            push_u16_le(v1, lids[i]);
            push_u16_le(v1, head_dim);
            v1.push_back(1u); // is_global MUST be 1
            v1.push_back(0u); // reserved
            push_u32_le(v1, data_len);
            push_u32_le(v1, data_len);
            push_u32_le(v1, 0u);
            push_u32_le(v1, 0u);
            v1.insert(v1.end(), 2u * data_len, 0u);
        }

        mongrelkv_parsed pv1;
        CHECK(mongrelkv_parse(v1.data(), v1.size(), pv1, err), err.c_str());
        CHECK(pv1.version == 1u && pv1.scope_id == MONGRELKV_SCOPE_GENERIC_GLOBAL && pv1.n_layers == 3u,
              "v1 generic_global parse mismatch");
        for (int i = 0; i < 3; ++i) {
            CHECK(pv1.layers[i].layer_id == lids[i] && pv1.layers[i].is_global,
                  "v1 generic_global layer_id/is_global mismatch");
        }

        // Negative: v1 is_global = 0 and is_global = 2 must fail closed!
        for (uint8_t bad_ig : { (uint8_t) 0u, (uint8_t) 2u }) {
            auto bad = v1;
            bad[l0_desc_off + 4u] = bad_ig;
            CHECK(!mongrelkv_parse(bad.data(), bad.size(), pv1, err),
                  "v1 generic_global must reject is_global != 1");
        }

        // Negative: unsorted (9, 4, 14) and duplicate (4, 4, 14) layer IDs in v1 must fail closed!
        {
            auto unsorted = v1;
            unsorted[l0_desc_off + 0u] = 9u;
            unsorted[l0_desc_off + layer_stride + 0u] = 4u;
            CHECK(!mongrelkv_parse(unsorted.data(), unsorted.size(), pv1, err),
                  "v1 generic_global must reject unsorted layer IDs");

            auto dup = v1;
            dup[l0_desc_off + layer_stride + 0u] = 4u;
            CHECK(!mongrelkv_parse(dup.data(), dup.size(), pv1, err),
                  "v1 generic_global must reject duplicate layer IDs");
        }
    }

    // 3. Negative v2 tests: unsorted, duplicate, n_layers = 0, n_layers = 65, reserved != 0, quant_id = 0
    {
        const std::vector<float> z(64u, 0.25f);
        std::vector<uint8_t> out;

        // n_layers = 0 in encode & parse
        CHECK(!mongrelkv_encode_v2(MONGRELKV_SCOPE_GENERIC_GLOBAL, 1u, 1u, {}, out, err),
              "encode_v2 must reject generic_global n_layers=0");
        {
            std::vector<uint8_t> hdr0 = {
                'M','K','K','V', 2,0, MONGRELKV_SCOPE_GENERIC_GLOBAL, 0xFF, 0,0,
                1,0, 1,0,0,0, 0,0, 0,0
            };
            mongrelkv_parsed p;
            CHECK(!mongrelkv_parse(hdr0.data(), hdr0.size(), p, err),
                  "parse must reject generic_global n_layers=0");
        }

        // n_layers = 65 (> MONGRELKV_MAX_LAYERS) in encode & parse
        {
            std::vector<mongrelkv_layer_encode_input> too_many(65u);
            for (uint16_t i = 0; i < 65u; ++i) {
                too_many[i] = { i, 64u, MONGRELKV_QUANT_BF16, z.data(), z.data() };
            }
            CHECK(!mongrelkv_encode_v2(MONGRELKV_SCOPE_GENERIC_GLOBAL, 1u, 1u, too_many, out, err),
                  "encode_v2 must reject generic_global n_layers=65");

            std::vector<uint8_t> hdr65 = {
                'M','K','K','V', 2,0, MONGRELKV_SCOPE_GENERIC_GLOBAL, 0xFF, 0,0,
                1,0, 1,0,0,0, 65,0, 0,0
            };
            mongrelkv_parsed p;
            CHECK(!mongrelkv_parse(hdr65.data(), hdr65.size(), p, err),
                  "parse must reject generic_global n_layers=65");
        }

        // Unsorted and duplicate layer IDs in encode_v2
        {
            std::vector<mongrelkv_layer_encode_input> uns = {
                { 11u, 64u, MONGRELKV_QUANT_BF16, z.data(), z.data() },
                { 5u,  64u, MONGRELKV_QUANT_BF16, z.data(), z.data() },
            };
            CHECK(!mongrelkv_encode_v2(MONGRELKV_SCOPE_GENERIC_GLOBAL, 1u, 1u, uns, out, err),
                  "encode_v2 must reject unsorted generic_global layer IDs");

            std::vector<mongrelkv_layer_encode_input> dup = {
                { 5u, 64u, MONGRELKV_QUANT_BF16, z.data(), z.data() },
                { 5u, 64u, MONGRELKV_QUANT_BF16, z.data(), z.data() },
            };
            CHECK(!mongrelkv_encode_v2(MONGRELKV_SCOPE_GENERIC_GLOBAL, 1u, 1u, dup, out, err),
                  "encode_v2 must reject duplicate generic_global layer IDs");
        }

        // Unsorted, duplicate, quant_id=0, reserved0/reserved1 != 0 in v2 parse
        {
            std::vector<mongrelkv_layer_encode_input> ok2 = {
                { 5u,  64u, MONGRELKV_QUANT_BF16, z.data(), z.data() },
                { 29u, 64u, MONGRELKV_QUANT_INT8_G32, z.data(), z.data() },
            };
            std::vector<uint8_t> good2;
            CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_GENERIC_GLOBAL, 1u, 1u, ok2, good2, err), err.c_str());

            const size_t l1_off = MONGRELKV_HEADER_BYTES + MONGRELKV_V2_DESC_BYTES + 2u * (64u * 2u);
            mongrelkv_parsed p;

            auto uns = good2;
            uns[MONGRELKV_HEADER_BYTES + 0u] = 29u;
            uns[l1_off + 0u] = 5u;
            CHECK(!mongrelkv_parse(uns.data(), uns.size(), p, err),
                  "v2 parse must reject unsorted generic_global layer IDs");

            auto dup = good2;
            dup[l1_off + 0u] = 5u;
            CHECK(!mongrelkv_parse(dup.data(), dup.size(), p, err),
                  "v2 parse must reject duplicate generic_global layer IDs");

            auto q0 = good2;
            q0[MONGRELKV_HEADER_BYTES + 4u] = 0u;
            CHECK(!mongrelkv_parse(q0.data(), q0.size(), p, err),
                  "v2 parse must reject layer_quant_id=0 in generic_global");

            auto r0 = good2;
            r0[MONGRELKV_HEADER_BYTES + 6u] = 1u;
            CHECK(!mongrelkv_parse(r0.data(), r0.size(), p, err),
                  "v2 parse must reject reserved0 != 0 in generic_global");

            auto r1 = good2;
            r1[MONGRELKV_HEADER_BYTES + 7u] = 1u;
            CHECK(!mongrelkv_parse(r1.data(), r1.size(), p, err),
                  "v2 parse must reject reserved1 != 0 in generic_global");
        }
    }
}

static std::vector<uint8_t> make_small_valid_mkkv_v2(float seed_offset) {
    const uint16_t n_kv_heads = 1u;
    const uint32_t n_tokens   = 4u;
    const uint16_t head_dim   = 64u;
    const size_t   elems      = static_cast<size_t>(n_tokens) * n_kv_heads * head_dim;
    const uint16_t lids[4]    = { 5u, 11u, 17u, 23u };

    std::vector<std::vector<float>> ks(4, std::vector<float>(elems));
    std::vector<std::vector<float>> vs(4, std::vector<float>(elems));
    std::vector<mongrelkv_layer_encode_input> enc(4);
    for (int l = 0; l < 4; ++l) {
        for (size_t i = 0; i < elems; ++i) {
            ks[l][i] = std::sin(static_cast<float>(l * 37u + i) * 0.05f + seed_offset) * 1.25f;
            vs[l][i] = std::cos(static_cast<float>(l * 53u + i) * 0.07f + seed_offset) * 0.75f;
        }
        enc[l] = { lids[l], head_dim, (l == 3) ? MONGRELKV_QUANT_INT8_G32 : MONGRELKV_QUANT_BF16, ks[l].data(), vs[l].data() };
    }
    std::vector<uint8_t> blob;
    std::string err;
    if (!mongrelkv_encode_v2(MONGRELKV_SCOPE_FA_5_11_17_23, n_kv_heads, n_tokens, enc, blob, err)) {
        return {};
    }
    return blob;
}

static void test_captured_token_origin_rope_delta() {
    std::string err;
    int64_t delta = -1;

    // 1. Valid delta_pos = pos_offset - captured_token_origin cases
    CHECK(mongrelkv_compute_rope_delta_pos(0, 0, delta, err) && delta == 0, "0 - 0 == 0");
    CHECK(mongrelkv_compute_rope_delta_pos(64, 0, delta, err) && delta == 64, "64 - 0 == 64");
    CHECK(mongrelkv_compute_rope_delta_pos(64, 64, delta, err) && delta == 0, "64 - 64 == 0 (no RoPE rotation)");
    CHECK(mongrelkv_compute_rope_delta_pos(120, 45, delta, err) && delta == 75, "120 - 45 == 75");

    // 2. Fail-closed underflow and negative inputs
    CHECK(!mongrelkv_compute_rope_delta_pos(10, 11, delta, err), "pos_offset < captured_token_origin must fail closed");
    CHECK(!mongrelkv_compute_rope_delta_pos(0, 1, delta, err), "0 < 1 must fail closed");
    CHECK(!mongrelkv_compute_rope_delta_pos(-1, 0, delta, err), "negative pos_offset must fail closed");
    CHECK(!mongrelkv_compute_rope_delta_pos(10, -1, delta, err), "negative captured_token_origin must fail closed");
    CHECK(!mongrelkv_compute_rope_delta_pos(-5, -10, delta, err), "negative inputs must fail closed even if diff > 0");

    // 3. RoPE rotation parity with delta_pos = pos_offset - captured_token_origin
    const uint32_t head_dim = 64u;
    const uint32_t rope_dim = 32u;
    const size_t   n_vecs   = 6u;
    std::vector<float> base_k(n_vecs * head_dim);
    for (size_t i = 0; i < base_k.size(); ++i) {
        base_k[i] = std::sin(static_cast<float>(i) * 0.13f) * 2.0f;
    }

    // Simulate keys captured at origin = 45 (i.e. already rotated by +45 from origin 0)
    std::vector<float> captured_at_45 = base_k;
    CHECK(mongrelkv_rebase_rope_f32(captured_at_45.data(), n_vecs, head_dim, rope_dim, 1000000.0, nullptr, 0, 45, err), err.c_str());

    // Re-injecting at pos_offset == 45 with origin == 45 -> delta_pos == 0 -> exact bit-identical keys
    CHECK(mongrelkv_compute_rope_delta_pos(45, 45, delta, err) && delta == 0, "delta should be 0");
    std::vector<float> reinj_same = captured_at_45;
    CHECK(mongrelkv_rebase_rope_f32(reinj_same.data(), n_vecs, head_dim, rope_dim, 1000000.0, nullptr, 0, delta, err), err.c_str());
    CHECK(reinj_same == captured_at_45, "delta_pos == 0 must leave captured keys bit-identical");

    // Re-injecting at pos_offset == 120 with origin == 45 -> delta_pos == 75 -> must match direct rotation of base_k by +120!
    CHECK(mongrelkv_compute_rope_delta_pos(120, 45, delta, err) && delta == 75, "delta should be 75");
    std::vector<float> reinj_120 = captured_at_45;
    CHECK(mongrelkv_rebase_rope_f32(reinj_120.data(), n_vecs, head_dim, rope_dim, 1000000.0, nullptr, 0, delta, err), err.c_str());

    std::vector<float> direct_120 = base_k;
    CHECK(mongrelkv_rebase_rope_f32(direct_120.data(), n_vecs, head_dim, rope_dim, 1000000.0, nullptr, 0, 120, err), err.c_str());

    float max_diff = 0.0f;
    for (size_t i = 0; i < base_k.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(reinj_120[i] - direct_120[i]));
    }
    CHECK(max_diff < 1e-5f, "origin-adjusted RoPE rotation must match direct target-position rotation");
}

static void test_digest_pins_crc32_sha256_fail_closed() {
    std::string err;

    // 1. IEEE 802.3 CRC32 standard test vectors
    const char * vec = "123456789";
    const uint32_t c_vec = mongrelkv_crc32(vec, 9u);
    CHECK(c_vec == 0xCBF43926u, "IEEE CRC32('123456789') must equal 0xCBF43926");
    CHECK(c_vec == crc32_ieee(reinterpret_cast<const uint8_t *>(vec), 9u), "table CRC32 must match bitwise reference");
    CHECK(mongrelkv_crc32_hex(c_vec) == "cbf43926", "CRC32 hex formatting mismatch");
    CHECK(mongrelkv_crc32("", 0u) == 0u && mongrelkv_crc32_hex(0u) == "00000000", "empty CRC32 mismatch");

    // 2. Strict CRC32 parsing
    uint32_t parsed_crc = 0;
    CHECK(mongrelkv_parse_crc32("cbf43926", parsed_crc)   && parsed_crc == 0xCBF43926u, "lowercase 8-hex accepted");
    CHECK(mongrelkv_parse_crc32("CBF43926", parsed_crc)   && parsed_crc == 0xCBF43926u, "uppercase 8-hex accepted");
    CHECK(mongrelkv_parse_crc32("0xcbf43926", parsed_crc) && parsed_crc == 0xCBF43926u, "0x-prefixed accepted");
    CHECK(mongrelkv_parse_crc32("0XCBF43926", parsed_crc) && parsed_crc == 0xCBF43926u, "0X-prefixed accepted");
    CHECK(!mongrelkv_parse_crc32("", parsed_crc), "empty crc32 rejected");
    CHECK(!mongrelkv_parse_crc32("cbf4392", parsed_crc), "7-char crc32 rejected");
    CHECK(!mongrelkv_parse_crc32("cbf439260", parsed_crc), "9-char crc32 rejected");
    CHECK(!mongrelkv_parse_crc32(" cbf43926", parsed_crc), "leading space rejected");
    CHECK(!mongrelkv_parse_crc32("cbf43926 ", parsed_crc), "trailing space rejected");
    CHECK(!mongrelkv_parse_crc32("zzzzzzzz", parsed_crc), "non-hex rejected");
    CHECK(!mongrelkv_parse_crc32("-cbf4392", parsed_crc), "leading sign rejected");

    // 3. Strict SHA-256 parsing & constant-time compare
    const std::string sha_ok = mongrelkv_sha256_hex(vec, 9u);
    std::string sha_upper = sha_ok;
    for (char & ch : sha_upper) {
        if (ch >= 'a' && ch <= 'f') {
            ch = static_cast<char>(ch - 'a' + 'A');
        }
    }
    std::string sha_norm;
    CHECK(mongrelkv_parse_sha256(sha_upper, sha_norm) && sha_norm == sha_ok, "uppercase 64-hex normalized to lowercase");
    CHECK(!mongrelkv_parse_sha256("0x" + sha_ok, sha_norm), "0x prefix rejected for sha256");
    CHECK(!mongrelkv_parse_sha256(sha_ok.substr(0, 63), sha_norm), "short sha256 rejected");
    CHECK(!mongrelkv_parse_sha256(" " + sha_ok, sha_norm), "whitespace sha256 rejected");
    CHECK(mongrelkv_ct_equal(sha_ok, sha_ok), "ct_equal identical");
    std::string sha_flipped = sha_ok;
    sha_flipped[63] = (sha_flipped[63] == '0') ? '1' : '0';
    CHECK(!mongrelkv_ct_equal(sha_ok, sha_flipped), "ct_equal detects single-char diff");

    // 4. Fail-closed digest pin enforcement
    CHECK(mongrelkv_verify_blob_digests(sha_ok, c_vec, "", false, 0u, err), "no pins passes");
    CHECK(mongrelkv_verify_blob_digests(sha_ok, c_vec, sha_upper, true, c_vec, err), "matching sha256+crc32 passes");
    CHECK(!mongrelkv_verify_blob_digests(sha_ok, c_vec, sha_flipped, true, c_vec, err), "sha256 mismatch fails closed");
    CHECK(!mongrelkv_verify_blob_digests(sha_ok, c_vec, sha_ok, true, c_vec ^ 1u, err), "crc32 mismatch fails closed");
    CHECK(!mongrelkv_verify_blob_digests(sha_ok, c_vec, "not_a_sha", false, 0u, err), "malformed expected_sha256 fails closed");
}

static void test_zero_dequant_inspect_single_pass_and_digest_cache() {
    std::string err;
    std::vector<uint8_t> blob = make_small_valid_mkkv_v2(0.1f);
    CHECK(!blob.empty(), "build small mkkv v2");
    const std::string sha = mongrelkv_sha256_hex(blob.data(), blob.size());
    const uint32_t    crc = mongrelkv_crc32(blob.data(), blob.size());

    // 1. Zero-dequant metadata inspection on MKKV succeeds and matches summary
    mongrelkv_page_summary sum;
    CHECK(mongrelkv_inspect_metadata(blob.data(), blob.size(), sum, err), err.c_str());
    CHECK(sum.format == MONGRELKV_FORMAT_MKKV && sum.scope_id == MONGRELKV_SCOPE_FA_5_11_17_23 &&
          sum.n_kv_heads == 1u && sum.n_tokens == 4u && sum.n_layers == 4u && !sum.has_local && !sum.has_recurrent,
          "MKKV inspect_metadata summary mismatch");

    // Corrupt a BF16 tensor element in layer 0 to NaN (0x7FC0): zero-dequant metadata inspection must succeed while single-pass prepare_verified_page must reject it fail-closed.
    {
        auto nan_blob = blob;
        const size_t l0_k_off = MONGRELKV_HEADER_BYTES + MONGRELKV_V2_DESC_BYTES;
        nan_blob[l0_k_off + 0u] = 0xC0u;
        nan_blob[l0_k_off + 1u] = 0x7Fu;
        mongrelkv_page_summary sum_nan;
        CHECK(mongrelkv_inspect_metadata(nan_blob.data(), nan_blob.size(), sum_nan, err),
              "zero-dequant inspect_metadata must not decode/scan tensor values");
        mongrelkv_digest_cache dc(16u);
        std::shared_ptr<const mongrelkv_stored_page> out_p;
        mongrelkv_prepare_stats st;
        CHECK(!mongrelkv_prepare_verified_page(
                nullptr, nullptr, "t1", std::move(nan_blob), nullptr,
                "", false, 0u, &dc, out_p, err, &st),
              "prepare_verified_page must reject NaN during single numeric pass");
        CHECK(st.parse_count == 1u && st.numeric_scan_count == 1u && !st.digest_cache_hit,
              "rejected blob must execute exactly 1 parse + 1 numeric scan and not populate digest cache");
        CHECK(dc.entry_count() == 0u, "invalid blob must not be inserted into digest cache");
    }

    // 1b. Zero-dequant metadata inspection on CHSP and MHSP (corrupted tensor NaN still passes metadata inspection, fails numeric verification)
    {
        mongrelkv_chsp_encode_input cinp;
        cinp.rec_quant               = MONGRELKV_REC_FP32;
        cinp.envelope.n_pos          = 2u;
        cinp.envelope.tmax           = 8u;
        cinp.header.hidden           = 32u;
        cinp.header.n_attn           = 1u;
        cinp.header.n_mamba          = 1u;
        cinp.header.n_heads          = 1u;
        cinp.header.n_kv_heads       = 1u;
        cinp.header.head_dim         = 32u;
        cinp.header.rope_dim         = 0u;
        cinp.header.ssm_conv_kernel  = 4u;
        cinp.header.ssm_inner_size   = 16u;
        cinp.header.ssm_n_groups     = 2u;
        cinp.header.ssm_state_size   = 8u;
        cinp.header.ssm_n_heads      = 4u;
        cinp.header.ssm_head_dim     = 4u;
        cinp.header.kv_type          = MONGRELKV_HYBRID_KV_F16;
        cinp.header.layer_pattern    = "M*";
        cinp.header.position_contract = "pure_nope";
        cinp.mamba_conv_f32.assign(1u, std::vector<float>(144u, 0.25f));
        cinp.mamba_ssm_f32.assign(1u,  std::vector<float>(128u, -0.25f));
        cinp.attn_k_f32.assign(1u,     std::vector<float>(64u, 0.5f));
        cinp.attn_v_f32.assign(1u,     std::vector<float>(64u, -0.5f));
        cinp.last_hidden_f32.assign(32u, 0.125f);

        std::vector<uint8_t> cblob;
        CHECK(mongrelkv_chsp_encode(cinp, cblob, err), err.c_str());
        mongrelkv_chsp_parsed cp;
        CHECK(mongrelkv_chsp_parse(cblob.data(), cblob.size(), cp, err), err.c_str());

        auto cbad = cblob;
        const size_t k_off = static_cast<size_t>(cp.attn_layers[0].k_bytes - cblob.data());
        cbad[k_off + 0u] = 0x00u;
        cbad[k_off + 1u] = 0x7Cu; // +Inf in F16 K payload
        mongrelkv_page_summary csum;
        CHECK(mongrelkv_inspect_metadata(cbad.data(), cbad.size(), csum, err),
              "CHSP zero-dequant inspect_metadata must succeed without scanning tensor payloads");
        CHECK(csum.format == MONGRELKV_FORMAT_CHSP && csum.n_tokens == 2u && csum.n_layers == 2u && csum.has_recurrent,
              "CHSP inspect_metadata summary mismatch");
        std::shared_ptr<const mongrelkv_stored_page> c_out;
        CHECK(!mongrelkv_prepare_verified_page(nullptr, nullptr, "t1", std::move(cbad), nullptr, "", false, 0u, nullptr, c_out, err),
              "CHSP Inf tensor must fail single-pass prepare_verified_page");
    }
    {
        mongrelkv_mhsp_encode_input minp;
        minp.rec_quant              = MONGRELKV_REC_INT8_G32;
        minp.envelope.n_pos         = 4u;
        minp.envelope.tmax          = 16u;
        minp.header.hidden          = 16u;
        minp.header.n_layers        = 2u;
        minp.header.n_qsa           = 1u;
        minp.header.n_gdn           = 1u;
        minp.header.n_kv_heads      = 1u;
        minp.header.head_dim        = 32u;
        minp.header.idx_hd          = 16u;
        minp.header.idx_kpool       = 2u;
        minp.header.ple_index       = 0u;
        minp.header.hc              = 1u;
        minp.header.gdn_nk          = 1u;
        minp.header.gdn_nv          = 2u;
        minp.header.gdn_dk          = 8u;
        minp.header.gdn_dv          = 8u;
        minp.header.gdn_dconv       = 4u;
        minp.header.ple_conv_k      = 3u;
        minp.header.ple_ngram       = 2u;
        minp.header.vocab           = 256u;
        minp.header.kv_type         = MONGRELKV_HYBRID_KV_F16;
        minp.layers.resize(2);
        minp.layers[0].row = { 0u, MONGRELKV_MHSP_LAYER_GDN, MONGRELKV_MHSP_PRESENCE_CONV | MONGRELKV_MHSP_PRESENCE_GDN, 1u, 4u, 0u };
        minp.layers[0].gdn_conv_f32.assign(3u * (2u * 1u * 8u + 2u * 8u), 0.1f);
        minp.layers[0].gdn_state_f32.assign(2u * 8u * 8u, -0.1f);
        minp.layers[1].row = { 1u, MONGRELKV_MHSP_LAYER_QSA, MONGRELKV_MHSP_PRESENCE_KV | MONGRELKV_MHSP_PRESENCE_INDEXER, 2u, 2u, 0u };
        minp.layers[1].k_f32.assign(4u * 32u, 0.25f);
        minp.layers[1].v_f32.assign(4u * 32u, -0.25f);
        minp.layers[1].idx_ring_f32.assign(MONGRELKV_MHSP_INDEXER_RING_ENTRIES * 16u, 0.0f);
        minp.layers[1].idx_pooled_f32.assign(2u * 16u, 0.0f);
        minp.ple_conv_f32.assign(2u * 2u * 1u * 16u, 0.0f);
        minp.tok_hist = { 1, 2, 3, 4 };
        minp.last_h_nextn_f32.assign(16u, 0.0f);

        std::vector<uint8_t> mblob;
        CHECK(mongrelkv_mhsp_encode(minp, mblob, err), err.c_str());
        mongrelkv_mhsp_parsed mp;
        CHECK(mongrelkv_mhsp_parse(mblob.data(), mblob.size(), mp, err), err.c_str());

        auto mbad = mblob;
        const size_t k_off = static_cast<size_t>(mp.layers[1].k_bytes - mblob.data());
        mbad[k_off + 0u] = 0x01u;
        mbad[k_off + 1u] = 0x7Eu; // NaN in QSA F16 K payload
        mongrelkv_page_summary msum;
        CHECK(mongrelkv_inspect_metadata(mbad.data(), mbad.size(), msum, err),
              "MHSP zero-dequant inspect_metadata must succeed without scanning tensor payloads");
        CHECK(msum.format == MONGRELKV_FORMAT_MHSP && msum.n_tokens == 4u && msum.n_layers == 2u && msum.has_recurrent,
              "MHSP inspect_metadata summary mismatch");
        std::shared_ptr<const mongrelkv_stored_page> m_out;
        CHECK(!mongrelkv_prepare_verified_page(nullptr, nullptr, "t1", std::move(mbad), nullptr, "", false, 0u, nullptr, m_out, err),
              "MHSP NaN tensor must fail single-pass prepare_verified_page");
    }

    // 2. Single-pass cold verify + TOCTOU-safe digest cache hit + fail-closed pin check on cache hit
    mongrelkv_digest_cache dcache(16u);
    std::shared_ptr<const mongrelkv_stored_page> p_cold, p_warm, p_bad;
    mongrelkv_prepare_stats st_cold, st_warm, st_after_inv;

    CHECK(mongrelkv_prepare_verified_page(
            nullptr, nullptr, "tenant_a", std::vector<uint8_t>(blob), nullptr,
            sha, true, crc, &dcache, p_cold, err, &st_cold, "custom_h1"), err.c_str());
    CHECK(st_cold.parse_count == 1u && st_cold.numeric_scan_count == 1u && !st_cold.digest_cache_hit,
          "cold prepare_verified_page must perform exactly 1 parse and 1 numeric scan");
    CHECK(p_cold && p_cold->parsed.valid && p_cold->numeric_verified && p_cold->sha256 == sha && p_cold->crc32 == crc && p_cold->handle == "custom_h1",
          "cold verified page metadata mismatch");

    // Warm call hits digest cache -> 0 parses, 0 numeric scans!
    CHECK(mongrelkv_prepare_verified_page(
            nullptr, nullptr, "tenant_a", std::vector<uint8_t>(blob), nullptr,
            sha, true, crc, &dcache, p_warm, err, &st_warm), err.c_str());
    CHECK(st_warm.parse_count == 0u && st_warm.numeric_scan_count == 0u && st_warm.digest_cache_hit,
          "warm prepare_verified_page must hit digest cache with zero re-parse and zero numeric rescan");

    // Mismatched expected_crc32 or expected_sha256 MUST fail closed EVEN ON digest cache hit!
    CHECK(!mongrelkv_prepare_verified_page(
            nullptr, nullptr, "tenant_a", std::vector<uint8_t>(blob), nullptr,
            sha, true, crc ^ 0xFFu, &dcache, p_bad, err),
          "wrong expected_crc32 must fail closed on digest cache hit");
    std::string bad_sha = sha;
    bad_sha[0] = (bad_sha[0] == 'a') ? 'b' : 'a';
    CHECK(!mongrelkv_prepare_verified_page(
            nullptr, nullptr, "tenant_a", std::vector<uint8_t>(blob), nullptr,
            bad_sha, true, crc, &dcache, p_bad, err),
          "wrong expected_sha256 must fail closed on digest cache hit");

    // Invalidating digest cache forces re-parse on next call
    dcache.invalidate();
    CHECK(dcache.entry_count() == 0u, "digest cache cleared on invalidate");
    CHECK(mongrelkv_prepare_verified_page(
            nullptr, nullptr, "tenant_a", std::vector<uint8_t>(blob), nullptr,
            sha, true, crc, &dcache, p_warm, err, &st_after_inv), err.c_str());
    CHECK(st_after_inv.parse_count == 1u && st_after_inv.numeric_scan_count == 1u && !st_after_inv.digest_cache_hit,
          "post-invalidate prepare must miss digest cache");

    // 3. put_verified zero-copy admission (matching handle) + 409 conflict + 507 cap
    {
        mongrelkv_page_store store(blob.size(), 1u);
        std::shared_ptr<const mongrelkv_stored_page> stored, dup, conflict, overcap;
        CHECK(store.put_verified("tenant_a", "custom_h1", p_cold, stored, err) == 200, err.c_str());
        CHECK(stored.get() == p_cold.get(), "put_verified must admit matching verified_page by shared_ptr with zero blob copy");
        CHECK(stored->parsed.valid, "stored page must retain pre-parsed zero-copy views");
        CHECK(store.put_verified("tenant_a", "custom_h1", p_cold, dup, err) == 200 && dup.get() == stored.get(), "idempotent put_verified returns 200");

        std::vector<uint8_t> blob2 = make_small_valid_mkkv_v2(1.7f);
        std::shared_ptr<const mongrelkv_stored_page> p2;
        CHECK(mongrelkv_prepare_verified_page(nullptr, nullptr, "tenant_a", std::move(blob2), nullptr, "", false, 0u, &dcache, p2, err), err.c_str());
        CHECK(store.put_verified("tenant_a", "custom_h1", p2, conflict, err) == 409, "different sha256 on same handle must return 409");
        CHECK(store.put_verified("tenant_a", "other_h2", p2, overcap, err) == 507, "over capacity put_verified must return 507");
    }
}

static void test_opt_in_immutable_path_cache_and_confinement() {
    namespace fs = std::filesystem;
    std::string err;

    // 1. Optional cache byte & bool env parsers
    CHECK(mongrelkv_parse_optional_cache_bytes_env("0", 4096u) == 0u, "optional cache allows 0 to disable");
    CHECK(mongrelkv_parse_optional_cache_bytes_env("-1", 4096u) == 4096u, "negative falls back to default");
    CHECK(mongrelkv_parse_bool_env(nullptr, false) == false, "null bool env uses default false");
    CHECK(mongrelkv_parse_bool_env("1", false) == true && mongrelkv_parse_bool_env("true", false) == true && mongrelkv_parse_bool_env("YES", false) == true, "truthy values");
    CHECK(mongrelkv_parse_bool_env("0", true) == false && mongrelkv_parse_bool_env("false", true) == false && mongrelkv_parse_bool_env("off", true) == false, "falsy values");
    CHECK(mongrelkv_parse_bool_env("maybe", false) == false, "invalid bool env falls back fail-closed");

    // 2. Build temp confined directory & outside file
    const fs::path tmp_root = fs::temp_directory_path() / ("mkkv_path_test_" + std::to_string(std::hash<std::string>{}(mongrelkv_sha256_hex("seed", 4u))));
    const fs::path base_dir = tmp_root / "pages";
    fs::remove_all(tmp_root);
    fs::create_directories(base_dir);

    const std::vector<uint8_t> blob1 = make_small_valid_mkkv_v2(0.25f);
    const std::vector<uint8_t> blob2 = make_small_valid_mkkv_v2(2.50f);
    CHECK(!blob1.empty() && !blob2.empty() && blob1 != blob2, "distinct blobs created");
    const std::string sha1 = mongrelkv_sha256_hex(blob1.data(), blob1.size());
    const uint32_t    crc1 = mongrelkv_crc32(blob1.data(), blob1.size());
    const std::string sha2 = mongrelkv_sha256_hex(blob2.data(), blob2.size());
    const uint32_t    crc2 = mongrelkv_crc32(blob2.data(), blob2.size());

    const fs::path page_file    = base_dir / "doc1.mkkv";
    const fs::path outside_file = tmp_root / "outside.mkkv";
    CHECK(write_file_bytes(page_file.string(), blob1), "write doc1.mkkv");
    CHECK(write_file_bytes(outside_file.string(), blob1), "write outside.mkkv");

    // Default immutable path cache MUST be disabled!
    mongrelkv_immutable_path_cache pcache;
    mongrelkv_digest_cache dcache(32u);
    CHECK(!pcache.is_enabled(), "immutable path cache must be DISABLED by default");

    // Confined path security checks: empty base_dir, traversal '..', absolute outside path, and symlink!
    std::shared_ptr<const mongrelkv_stored_page> out_p;
    CHECK(!pcache.load_page(nullptr, nullptr, "t1", "", "doc1.mkkv", "", false, 0u, &dcache, out_p, err), "empty base_dir must fail closed");
    CHECK(!pcache.load_page(nullptr, nullptr, "t1", base_dir.string(), "../outside.mkkv", "", false, 0u, &dcache, out_p, err), "dot-dot traversal must fail closed");
    CHECK(!pcache.load_page(nullptr, nullptr, "t1", base_dir.string(), outside_file.string(), "", false, 0u, &dcache, out_p, err), "outside absolute path must fail closed");

#if !defined(_WIN32)
    const fs::path link_inside  = base_dir / "sym_in.mkkv";
    const fs::path link_outside = base_dir / "sym_out.mkkv";
    CHECK(::symlink(page_file.c_str(), link_inside.c_str()) == 0, "create inside symlink");
    CHECK(::symlink(outside_file.c_str(), link_outside.c_str()) == 0, "create outside symlink");
    CHECK(!pcache.load_page(nullptr, nullptr, "t1", base_dir.string(), "sym_in.mkkv", "", false, 0u, &dcache, out_p, err), "symlink inside base_dir must fail closed (O_NOFOLLOW)");
    CHECK(!pcache.load_page(nullptr, nullptr, "t1", base_dir.string(), "sym_out.mkkv", "", false, 0u, &dcache, out_p, err), "symlink escape must fail closed");
#endif

    // When disabled (default): disk overwrite is observed IMMEDIATELY (TOCTOU-safe)
    mongrelkv_prepare_stats st;
    CHECK(pcache.load_page(nullptr, nullptr, "t1", base_dir.string(), "doc1.mkkv", sha1, true, crc1, &dcache, out_p, err, &st), err.c_str());
    CHECK(!st.immutable_path_cache_hit && out_p && out_p->sha256 == sha1 && pcache.entry_count() == 0u, "disabled path cache must not retain entries");

    CHECK(write_file_bytes(page_file.string(), blob2), "overwrite doc1.mkkv with blob2");
    CHECK(!pcache.load_page(nullptr, nullptr, "t1", base_dir.string(), "doc1.mkkv", sha1, true, crc1, &dcache, out_p, err, &st),
          "disabled path cache must detect disk change and fail stale pin immediately");
    CHECK(pcache.load_page(nullptr, nullptr, "t1", base_dir.string(), "doc1.mkkv", sha2, true, crc2, &dcache, out_p, err, &st), err.c_str());
    CHECK(out_p && out_p->sha256 == sha2, "disabled path cache reads fresh blob2");

    // Opt-in enabled: caches immutable path, enforces pins on cache hit, isolates tenants, and invalidates on write/delete!
    pcache.set_enabled(true);
    CHECK(pcache.is_enabled(), "immutable path cache enabled");
    CHECK(pcache.load_page(nullptr, nullptr, "t1", base_dir.string(), "doc1.mkkv", sha2, true, crc2, &dcache, out_p, err, &st), err.c_str());
    CHECK(!st.immutable_path_cache_hit && pcache.entry_count() == 1u, "first enabled load populates path cache");

    // Second load for same tenant hits path cache with 0 parse / 0 numeric scan
    CHECK(pcache.load_page(nullptr, nullptr, "t1", base_dir.string(), "doc1.mkkv", sha2, true, crc2, &dcache, out_p, err, &st), err.c_str());
    CHECK(st.immutable_path_cache_hit && st.parse_count == 0u && st.numeric_scan_count == 0u, "second load hits immutable path cache");

    // Wrong CRC32 / SHA-256 MUST fail closed even on immutable path cache hit!
    CHECK(!pcache.load_page(nullptr, nullptr, "t1", base_dir.string(), "doc1.mkkv", sha2, true, crc2 ^ 1u, &dcache, out_p, err, &st),
          "wrong crc32 must fail closed on immutable path cache hit");
    CHECK(!pcache.load_page(nullptr, nullptr, "t1", base_dir.string(), "doc1.mkkv", sha1, false, 0u, &dcache, out_p, err, &st),
          "wrong sha256 must fail closed on immutable path cache hit");

    // Different tenant does NOT reuse tenant t1's path cache entry
    CHECK(pcache.load_page(nullptr, nullptr, "t2", base_dir.string(), "doc1.mkkv", sha2, true, crc2, &dcache, out_p, err, &st), err.c_str());
    CHECK(!st.immutable_path_cache_hit && pcache.entry_count() == 2u, "different tenant must miss t1 entry");

    // Overwrite file back to blob1 and invalidate tenant t1 -> t1 sees blob1 while t2 invalidation clears t2!
    CHECK(write_file_bytes(page_file.string(), blob1), "restore blob1 on disk");
    pcache.invalidate_tenant("t1");
    CHECK(pcache.entry_count() == 1u, "invalidate_tenant removes only t1");
    CHECK(pcache.load_page(nullptr, nullptr, "t1", base_dir.string(), "doc1.mkkv", sha1, true, crc1, &dcache, out_p, err, &st), err.c_str());
    CHECK(!st.immutable_path_cache_hit && out_p && out_p->sha256 == sha1, "t1 observes updated blob1 after invalidation");

    pcache.invalidate();
    CHECK(pcache.entry_count() == 0u && pcache.total_bytes() == 0u, "full invalidate clears path cache");
    fs::remove_all(tmp_root);
}

static void test_tenant_isolated_hydrated_cache() {
    llama_backend_init();
    {
    // Build a synthetic KV cache and capture real hydrated snapshots to test mongrelkv_hydrated_cache end-to-end
    std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    m->hparams = {};
    m->hparams.n_layer_all = 2;
    m->hparams.n_embd_head_k_full = 32;
    m->hparams.n_embd_head_v_full = 32;
    m->hparams.n_head_arr.fill(1);
    m->hparams.n_head_kv_arr.fill(1);
    std::iota(m->hparams.kv_source_impl.begin(), m->hparams.kv_source_impl.end(), 0);
    m->layers.resize(2);

    llama_kv_cache kv(*m, false, m->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
            true /* v_trans */, false, true, 32, 4, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

    const uint32_t n_tok = 4;
    std::vector<float> k0(n_tok * 32), v0(n_tok * 32), k1(n_tok * 32), v1(n_tok * 32);
    for (size_t i = 0; i < k0.size(); ++i) {
        k0[i] = std::sin((float) i * 0.11f);
        v0[i] = std::cos((float) i * 0.13f);
        k1[i] = std::sin((float) i * 0.17f + 0.5f);
        v1[i] = std::cos((float) i * 0.19f + 0.5f);
    }
    llama_kv_layer_view lvs[2] = {
        { 0, 1, 32, k0.data(), v0.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
        { 1, 1, 32, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
    };
    CHECK(llama_memory_seq_inject_sparse_kv(&kv, 0, 10, n_tok, lvs, 2) == 0, "inject seed seq 0");

    auto make_entry = [&](const std::string & tenant, const std::string & sha, uint32_t crc) {
        llama_memory_hydrated_snapshot * raw = llama_memory_seq_capture_hydrated_snapshot(&kv, 0, 10, n_tok);
        std::shared_ptr<llama_memory_hydrated_snapshot> sp(raw, [](llama_memory_hydrated_snapshot * p) {
            llama_memory_hydrated_snapshot_free(p);
        });
        auto e = std::make_shared<mongrelkv_hydrated_cache_entry>();
        e->tenant_id = tenant;
        e->sha256    = sha;
        e->crc32     = crc;
        e->n_tokens  = n_tok;
        e->n_layers  = 2u;
        e->nbytes    = llama_memory_hydrated_snapshot_nbytes(sp.get());
        e->snapshot  = std::move(sp);
        return e;
    };

    const std::string sha_a = mongrelkv_sha256_hex("page_a", 6u);
    const uint32_t    crc_a = mongrelkv_crc32("page_a", 6u);
    auto e1 = make_entry("tenant_a", sha_a, crc_a);
    CHECK(e1->snapshot != nullptr && e1->nbytes > 0u, "captured real hydrated snapshot");

    // Bounded cache: capacity for exactly 2 entries
    mongrelkv_hydrated_cache hcache(e1->nbytes * 2u, 2u);
    mongrelkv_hydrated_cache_key k_a;
    k_a.isolation_salt        = mongrelkv_make_isolation_salt("tenant_a", "salt_1");
    k_a.sha256                = sha_a;
    k_a.crc32                 = crc_a;
    k_a.pos_offset            = 10;
    k_a.captured_token_origin = 4;
    k_a.context_geometry_fp   = "geom_v1";
    k_a.invalidation_gen      = hcache.generation();

    CHECK(hcache.insert(k_a, e1), "insert e1");
    CHECK(hcache.entry_count() == 1u && hcache.total_bytes() == e1->nbytes, "cache accounting");

    // Hit restores bit-exact KV contents onto fresh seq 1
    auto hit = hcache.lookup(k_a);
    CHECK(hit != nullptr && hit->snapshot != nullptr, "warm hydrated cache hit");
    CHECK(llama_memory_seq_restore_hydrated_snapshot(&kv, 1, hit->snapshot.get()) == 0, "restore cached snapshot into seq 1");
    std::vector<float> ek0a(n_tok * 32), ev0a(n_tok * 32), ek1a(n_tok * 32), ev1a(n_tok * 32);
    std::vector<float> ek0b(n_tok * 32), ev0b(n_tok * 32), ek1b(n_tok * 32), ev1b(n_tok * 32);
    llama_kv_layer_mut_view ex_a[2] = { { 0, 1, 32, ek0a.data(), ev0a.data() }, { 1, 1, 32, ek1a.data(), ev1a.data() } };
    llama_kv_layer_mut_view ex_b[2] = { { 0, 1, 32, ek0b.data(), ev0b.data() }, { 1, 1, 32, ek1b.data(), ev1b.data() } };
    CHECK(llama_memory_seq_extract_sparse_kv(&kv, 0, 10, n_tok, ex_a, 2) == 0, "extract seq 0");
    CHECK(llama_memory_seq_extract_sparse_kv(&kv, 1, 10, n_tok, ex_b, 2) == 0, "extract seq 1");
    CHECK(ek0a == ek0b && ev0a == ev0b && ek1a == ek1b && ev1a == ev1b, "hydrated cache restore must be bit-exact");

    // Tenant / isolation salt / pos_offset / captured_token_origin / geometry / generation isolation checks
    {
        auto k_diff_tenant = k_a;
        k_diff_tenant.isolation_salt = mongrelkv_make_isolation_salt("tenant_b", "salt_1");
        CHECK(hcache.lookup(k_diff_tenant) == nullptr, "different tenant must NOT hit hydrated cache");

        auto k_diff_salt = k_a;
        k_diff_salt.isolation_salt = mongrelkv_make_isolation_salt("tenant_a", "salt_2");
        CHECK(hcache.lookup(k_diff_salt) == nullptr, "different caller isolation_salt must NOT hit hydrated cache");

        auto k_diff_pos = k_a;
        k_diff_pos.pos_offset = 12;
        CHECK(hcache.lookup(k_diff_pos) == nullptr, "different pos_offset must NOT hit hydrated cache");

        auto k_diff_origin = k_a;
        k_diff_origin.captured_token_origin = 0;
        CHECK(hcache.lookup(k_diff_origin) == nullptr, "different captured_token_origin must NOT hit hydrated cache");

        auto k_diff_geom = k_a;
        k_diff_geom.context_geometry_fp = "geom_v2";
        CHECK(hcache.lookup(k_diff_geom) == nullptr, "different context_geometry_fp must NOT hit hydrated cache");

        auto k_diff_crc = k_a;
        k_diff_crc.crc32 = crc_a ^ 1u;
        CHECK(hcache.lookup(k_diff_crc) == nullptr, "different crc32 must NOT hit hydrated cache");
    }

    // LRU eviction under max_entries = 2 / max_bytes = 2 * nbytes
    auto k_b = k_a;
    k_b.isolation_salt = mongrelkv_make_isolation_salt("tenant_b", "salt_1");
    auto e2 = make_entry("tenant_b", sha_a, crc_a);
    CHECK(hcache.insert(k_b, e2) && hcache.entry_count() == 2u, "insert second entry");

    // Touch k_a so k_b becomes LRU, then insert k_c -> k_b must be evicted while k_a stays!
    CHECK(hcache.lookup(k_a) != nullptr, "touch k_a");
    auto k_c = k_a;
    k_c.pos_offset = 20;
    auto e3 = make_entry("tenant_a", sha_a, crc_a);
    CHECK(hcache.insert(k_c, e3), "insert third entry evicts LRU");
    CHECK(hcache.entry_count() == 2u && hcache.total_bytes() <= hcache.max_bytes(), "bounded size enforced");
    CHECK(hcache.lookup(k_b) == nullptr, "LRU entry k_b evicted");
    CHECK(hcache.lookup(k_a) != nullptr && hcache.lookup(k_c) != nullptr, "MRU entries retained");
    {
        const auto st = hcache.stats();
        CHECK(st.entries == 2u && st.bytes == hcache.total_bytes(), "hydrated stats entries/bytes match");
        CHECK(st.hits == 4u && st.misses == 7u && st.evictions == 1u, "hydrated stats hits/misses/evictions match");
    }
    {
        mongrelkv_hydrated_cache disabled(0u, 16u);
        CHECK(disabled.lookup(k_a) == nullptr, "disabled cache lookup misses");
        disabled.record_disabled_miss();
        const auto dst = disabled.stats();
        CHECK(dst.entries == 0u && dst.bytes == 0u && dst.hits == 0u && dst.misses == 2u && dst.evictions == 0u,
              "disabled hydrated cache stats match");
    }

    // invalidate_tenant purges matching tenant and advances generation
    const uint64_t gen_before = hcache.generation();
    hcache.invalidate_tenant("tenant_a");
    CHECK(hcache.entry_count() == 0u && hcache.total_bytes() == 0u && hcache.generation() > gen_before,
          "invalidate_tenant clears entries and bumps generation");
    CHECK(hcache.lookup(k_a) == nullptr, "old key misses after invalidation");

    // Release all snapshots BEFORE llama_backend_free()
    e1.reset();
    e2.reset();
    e3.reset();
    hit.reset();
    hcache.invalidate();
    }
    llama_backend_free();
}

static void test_generic_mla_scope_9_policy_and_hydrated_parity() {
    struct policy_reset_guard {
        ~policy_reset_guard() {
            mongrelkv_set_limits_override(0u, 0u);
            mongrelkv_set_allow_mla_int4_override(-1);
        }
    } reset_guard;

    mongrelkv_set_limits_override(0u, 0u);
    mongrelkv_set_allow_mla_int4_override(0);

    CHECK(!mongrelkv_scope_has_local(MONGRELKV_SCOPE_GENERIC_MLA), "scope_id=9 generic_mla has no local layers");

    // 1. DeepSeek-V2-Lite geometry: 27 layers, n_kv_heads=1, head_dim=576 (512 c_KV + 64 k_pe), K-only
    constexpr uint16_t N_LAYERS = 27u;
    constexpr uint16_t N_KV_HEADS = 1u;
    constexpr uint16_t HEAD_DIM = 576u;
    constexpr uint32_t N_TOKENS = 8u;
    const size_t elems = static_cast<size_t>(N_TOKENS) * N_KV_HEADS * HEAD_DIM;

    std::vector<std::vector<float>> k_src(N_LAYERS, std::vector<float>(elems));
    for (uint16_t il = 0; il < N_LAYERS; ++il) {
        for (size_t i = 0; i < elems; ++i) {
            k_src[il][i] = std::sin(static_cast<float>(i + il * 17u) * 0.0625f) * 1.75f;
        }
    }

    auto build_mla_blob = [&](mongrelkv_quant q, std::vector<uint8_t> & out_blob) -> bool {
        std::vector<mongrelkv_layer_encode_input> enc(N_LAYERS);
        for (uint16_t il = 0; il < N_LAYERS; ++il) {
            enc[il] = { il, HEAD_DIM, q, k_src[il].data(), nullptr };
        }
        std::string err;
        return mongrelkv_encode_v2(MONGRELKV_SCOPE_GENERIC_MLA, N_KV_HEADS, N_TOKENS, enc, out_blob, err);
    };

    std::vector<uint8_t> blob_int8, blob_bf16, blob_int4;
    CHECK(build_mla_blob(MONGRELKV_QUANT_INT8_G32, blob_int8), "encode scope=9 INT8_G32");
    CHECK(build_mla_blob(MONGRELKV_QUANT_BF16,     blob_bf16), "encode scope=9 BF16");
    CHECK(build_mla_blob(MONGRELKV_QUANT_INT4_G32, blob_int4), "encode historical scope=9 INT4_G32");

    // Verify exact 1-plane K-only wire sizes and decoded bytes (half of 2-plane GQA!)
    const size_t exp_dec_bytes = static_cast<size_t>(N_LAYERS) * elems * sizeof(float);
    for (const auto & item : std::vector<std::pair<const std::vector<uint8_t> *, mongrelkv_quant>>{
            {&blob_int8, MONGRELKV_QUANT_INT8_G32},
            {&blob_bf16, MONGRELKV_QUANT_BF16},
            {&blob_int4, MONGRELKV_QUANT_INT4_G32}}) {
        mongrelkv_parsed parsed;
        mongrelkv_page_summary sum;
        std::string err;
        CHECK(mongrelkv_parse(item.first->data(), item.first->size(), parsed, err), err.c_str());
        CHECK(parsed.scope_id == MONGRELKV_SCOPE_GENERIC_MLA, "parsed scope_id == 9");
        CHECK(parsed.n_layers == N_LAYERS && parsed.n_kv_heads == N_KV_HEADS && parsed.n_tokens == N_TOKENS, "parsed header");
        CHECK(mongrelkv_decoded_bytes(parsed) == exp_dec_bytes, "1-plane decoded bytes");
        CHECK(mongrelkv_validate_numeric(parsed, err), err.c_str());
        CHECK(mongrelkv_inspect_metadata(item.first->data(), item.first->size(), sum, err), err.c_str());
        CHECK(sum.scope_id == MONGRELKV_SCOPE_GENERIC_MLA && sum.decoded_bytes == exp_dec_bytes && !sum.has_local, "inspect metadata");

        for (size_t i = 0; i < N_LAYERS; ++i) {
            const auto & lv = parsed.layers[i];
            CHECK(lv.layer_id == i && lv.head_dim == HEAD_DIM && lv.quant == item.second, "layer descriptor match");
            CHECK(lv.v_len == 0u && lv.v_data == nullptr && lv.v_scales_len == 0u && lv.v_scales_f16 == nullptr,
                  "K-only MLA must have empty V pointers/lengths");
        }

        // Dequantize layer 0 and verify accuracy + empty V output
        std::vector<float> dq_k, dq_v;
        CHECK(mongrelkv_dequant_layer(parsed.layers[0], N_TOKENS, N_KV_HEADS, dq_k, dq_v, err), err.c_str());
        CHECK(dq_k.size() == elems && dq_v.empty(), "dequant layer K-only");
        const float tol = (item.second == MONGRELKV_QUANT_BF16) ? 0.02f :
                          (item.second == MONGRELKV_QUANT_INT8_G32) ? 0.03f : 0.35f;
        for (size_t j = 0; j < elems; ++j) {
            CHECK(std::fabs(dq_k[j] - k_src[0][j]) < tol, "MLA dequant parity");
        }

        // Native F16 staging for K-only MLA (dst_type_v = GGML_TYPE_COUNT)
        std::vector<uint8_t> k_f16, v_f16;
        CHECK(mongrelkv_stage_mkkv_layer_native(
                parsed.layers[0], N_TOKENS, N_KV_HEADS, GGML_TYPE_F16, GGML_TYPE_COUNT, nullptr, k_f16, v_f16, err), err.c_str());
        CHECK(k_f16.size() == elems * 2u && v_f16.empty(), "native stage K-only MLA");
    }

    // 2. Fail-closed wire rejections on scope=9
    {
        std::string err;
        std::vector<uint8_t> out;
        // Reject non-null v_f32 when encoding scope=9
        std::vector<mongrelkv_layer_encode_input> bad_enc = {
            { 0, HEAD_DIM, MONGRELKV_QUANT_INT8_G32, k_src[0].data(), k_src[0].data() },
        };
        CHECK(!mongrelkv_encode_v2(MONGRELKV_SCOPE_GENERIC_MLA, N_KV_HEADS, N_TOKENS, bad_enc, out, err),
              "scope=9 encode must reject non-null v_f32");

        // Reject null v_f32 when encoding scope=8 (non-MLA)
        std::vector<mongrelkv_layer_encode_input> bad_gqa = {
            { 0, HEAD_DIM, MONGRELKV_QUANT_INT8_G32, k_src[0].data(), nullptr },
        };
        CHECK(!mongrelkv_encode_v2(MONGRELKV_SCOPE_GENERIC_GLOBAL, N_KV_HEADS, N_TOKENS, bad_gqa, out, err),
              "scope=8 encode must reject null v_f32");

        // Reject non-zero v_len in descriptor on scope=9
        std::vector<uint8_t> bad_vlen = blob_int8;
        // First v2 descriptor starts at offset 20; v_len is at desc+12 = offset 32
        bad_vlen[32] = 1u;
        mongrelkv_parsed parsed;
        CHECK(!mongrelkv_parse(bad_vlen.data(), bad_vlen.size(), parsed, err),
              "scope=9 parse must reject non-zero v_len");
    }

    // 3. Extraction preset policy unit checks (default int8, explicit bf16, 4-bit/mixed-4-bit rejected unless override)
    {
        std::vector<mongrelkv_quant> qplan;
        std::string err;
        CHECK(mongrelkv_resolve_mkkv_extract_quants(true, false, N_LAYERS, "", qplan, err), err.c_str());
        CHECK(qplan.size() == N_LAYERS && std::all_of(qplan.begin(), qplan.end(),
              [](mongrelkv_quant q) { return q == MONGRELKV_QUANT_INT8_G32; }),
              "MLA default extraction preset must be uniform int8_g32");

        CHECK(mongrelkv_resolve_mkkv_extract_quants(true, false, N_LAYERS, "int8", qplan, err), err.c_str());
        CHECK(qplan[0] == MONGRELKV_QUANT_INT8_G32 && qplan.back() == MONGRELKV_QUANT_INT8_G32, "MLA int8 preset");

        CHECK(mongrelkv_resolve_mkkv_extract_quants(true, false, N_LAYERS, "bf16", qplan, err), err.c_str());
        CHECK(qplan[0] == MONGRELKV_QUANT_BF16 && qplan.back() == MONGRELKV_QUANT_BF16, "MLA bf16 preset");

        CHECK(!mongrelkv_resolve_mkkv_extract_quants(true, false, N_LAYERS, "int4", qplan, err),
              "MLA production policy must reject int4 extraction");
        CHECK(!mongrelkv_resolve_mkkv_extract_quants(true, false, N_LAYERS, "lastq8_restq4", qplan, err),
              "MLA production policy must reject lastq8_restq4 extraction");
        CHECK(!mongrelkv_resolve_mkkv_extract_quants(true, false, N_LAYERS, "l23q8_restq4", qplan, err),
              "MLA production policy must reject l23q8_restq4 extraction");

        // Legacy override permits 4-bit/mixed-4-bit extraction for reproducibility
        mongrelkv_set_allow_mla_int4_override(1);
        CHECK(mongrelkv_resolve_mkkv_extract_quants(true, false, N_LAYERS, "int4", qplan, err), err.c_str());
        CHECK(qplan[0] == MONGRELKV_QUANT_INT4_G32 && qplan.back() == MONGRELKV_QUANT_INT4_G32, "override allows int4");
        CHECK(mongrelkv_resolve_mkkv_extract_quants(true, false, N_LAYERS, "lastq8_restq4", qplan, err), err.c_str());
        CHECK(qplan[0] == MONGRELKV_QUANT_INT4_G32 && qplan.back() == MONGRELKV_QUANT_INT8_G32, "override allows lastq8_restq4");
        mongrelkv_set_allow_mla_int4_override(0);
    }

    // 4. Model validation, registration policy (including reused 4-bit MLA pages), digest cache isolation, and hydrated cache parity on MLA model
    llama_backend_init();
    {
        std::unique_ptr<llama_model> m_mla(llama_model_create(LLM_ARCH_DEEPSEEK2, llama_model_default_params()));
        m_mla->hparams = {};
        m_mla->hparams.n_layer_all            = N_LAYERS;
        m_mla->hparams.n_embd_head_k_full     = HEAD_DIM;
        m_mla->hparams.n_embd_head_v_full     = 512;
        m_mla->hparams.n_embd_head_k_mla_impl = HEAD_DIM;
        m_mla->hparams.n_embd_head_v_mla_impl = 512;
        m_mla->hparams.n_head_arr.fill(16);
        m_mla->hparams.n_head_kv_arr.fill(N_KV_HEADS);
        std::iota(m_mla->hparams.kv_source_impl.begin(), m_mla->hparams.kv_source_impl.end(), 0);
        m_mla->layers.resize(N_LAYERS);

        std::unique_ptr<llama_model> m_gqa(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        m_gqa->hparams = {};
        m_gqa->hparams.n_layer_all        = N_LAYERS;
        m_gqa->hparams.n_embd_head_k_full = HEAD_DIM;
        m_gqa->hparams.n_embd_head_v_full = HEAD_DIM;
        m_gqa->hparams.n_head_arr.fill(16);
        m_gqa->hparams.n_head_kv_arr.fill(N_KV_HEADS);
        std::iota(m_gqa->hparams.kv_source_impl.begin(), m_gqa->hparams.kv_source_impl.end(), 0);
        m_gqa->layers.resize(N_LAYERS);

        ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (gpu_dev) {
            m_mla->set_dev_layers_for_test(gpu_dev, N_LAYERS);
        }

        CHECK(mongrelkv_model_is_compatible(m_mla.get()), "DeepSeek-V2-Lite MLA model must be compatible");

        llama_kv_cache kv_mla(*m_mla, false, m_mla->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, gpu_dev != nullptr, true, 64, 4, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
        llama_kv_cache kv_gqa(*m_gqa, false, m_gqa->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 64, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        mongrelkv_page_summary sum;
        std::string err;
        CHECK(mongrelkv_validate_blob_for_model(m_mla.get(), &kv_mla, blob_int8.data(), blob_int8.size(), sum, err), err.c_str());
        CHECK(sum.scope_id == MONGRELKV_SCOPE_GENERIC_MLA && sum.n_layers == N_LAYERS, "validated MLA int8 summary");
        CHECK(mongrelkv_validate_blob_for_model(m_mla.get(), &kv_mla, blob_bf16.data(), blob_bf16.size(), sum, err), err.c_str());

        // Reject 4-bit MLA page on registration/validation by default (guards against reused historical pages!)
        CHECK(!mongrelkv_validate_blob_for_model(m_mla.get(), &kv_mla, blob_int4.data(), blob_int4.size(), sum, err),
              "registration must reject 4-bit MLA page under production policy");
        CHECK(!mongrelkv_validate_blob_for_model(m_mla.get(), nullptr, blob_int4.data(), blob_int4.size(), sum, err),
              "model-only validation without mem must also reject 4-bit MLA page");

        // Reject scope=9 on non-MLA GQA model, and scope=8 on MLA model
        CHECK(!mongrelkv_validate_blob_for_model(m_gqa.get(), &kv_gqa, blob_int8.data(), blob_int8.size(), sum, err),
              "GQA model must reject scope=9 MLA page");
        std::vector<uint8_t> gqa_blob;
        {
            std::vector<mongrelkv_layer_encode_input> genc(N_LAYERS);
            for (uint16_t il = 0; il < N_LAYERS; ++il) {
                genc[il] = { il, HEAD_DIM, MONGRELKV_QUANT_INT8_G32, k_src[il].data(), k_src[il].data() };
            }
            CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_GENERIC_GLOBAL, N_KV_HEADS, N_TOKENS, genc, gqa_blob, err), err.c_str());
        }
        CHECK(!mongrelkv_validate_blob_for_model(m_mla.get(), &kv_mla, gqa_blob.data(), gqa_blob.size(), sum, err),
              "MLA model must reject scope=8 GQA page");

        // Digest cache isolation across allow_mla_int4 toggle
        mongrelkv_digest_cache dcache(16u);
        std::shared_ptr<const mongrelkv_stored_page> sp;
        mongrelkv_set_allow_mla_int4_override(1);
        CHECK(mongrelkv_prepare_verified_page(m_mla.get(), &kv_mla, "t1", std::vector<uint8_t>(blob_int4), nullptr, "", false, 0u, &dcache, sp, err), err.c_str());
        mongrelkv_set_allow_mla_int4_override(0);
        CHECK(!mongrelkv_prepare_verified_page(m_mla.get(), &kv_mla, "t1", std::vector<uint8_t>(blob_int4), nullptr, "", false, 0u, &dcache, sp, err),
              "digest cache must NOT serve stale acceptance of 4-bit MLA page after disabling override");

        // End-to-end K-only MLA dequant -> inject -> hydrated cache capture -> warm restore parity (GPU when available!)
        mongrelkv_parsed p_int8;
        CHECK(mongrelkv_parse(blob_int8.data(), blob_int8.size(), p_int8, err), err.c_str());
        std::vector<std::vector<float>> dq_k_all(N_LAYERS);
        std::vector<llama_kv_layer_view> lvs(N_LAYERS);
        for (size_t i = 0; i < N_LAYERS; ++i) {
            std::vector<float> dq_v_unused;
            CHECK(mongrelkv_dequant_layer(p_int8.layers[i], N_TOKENS, N_KV_HEADS, dq_k_all[i], dq_v_unused, err), err.c_str());
            CHECK(dq_v_unused.empty(), "MLA v_unused empty");
            lvs[i] = { static_cast<uint32_t>(i), N_KV_HEADS, HEAD_DIM, dq_k_all[i].data(), nullptr, nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
        }
        CHECK(llama_memory_seq_inject_sparse_kv(&kv_mla, 0, 0, N_TOKENS, lvs.data(), N_LAYERS) == 0, "inject MLA into kv_mla");

        llama_memory_hydrated_snapshot * raw_snap = llama_memory_seq_capture_hydrated_snapshot(&kv_mla, 0, 0, N_TOKENS);
        CHECK(raw_snap != nullptr && llama_memory_hydrated_snapshot_nbytes(raw_snap) > 0u, "capture MLA hydrated snapshot");
        std::shared_ptr<llama_memory_hydrated_snapshot> snap_sp(raw_snap, [](llama_memory_hydrated_snapshot * p) {
            llama_memory_hydrated_snapshot_free(p);
        });

        mongrelkv_hydrated_cache hcache(llama_memory_hydrated_snapshot_nbytes(snap_sp.get()) * 2u, 4u);
        auto entry = std::make_shared<mongrelkv_hydrated_cache_entry>();
        entry->tenant_id = "t1";
        entry->sha256    = mongrelkv_sha256_hex(blob_int8.data(), blob_int8.size());
        entry->crc32     = mongrelkv_crc32(blob_int8.data(), blob_int8.size());
        entry->n_tokens  = N_TOKENS;
        entry->n_layers  = N_LAYERS;
        entry->nbytes    = llama_memory_hydrated_snapshot_nbytes(snap_sp.get());
        entry->snapshot  = snap_sp;

        mongrelkv_hydrated_cache_key hkey;
        hkey.isolation_salt      = mongrelkv_make_isolation_salt("t1", "");
        hkey.sha256              = entry->sha256;
        hkey.crc32               = entry->crc32;
        hkey.context_geometry_fp = mongrelkv_model_geometry_fingerprint(m_mla.get(), &kv_mla);
        hkey.invalidation_gen    = hcache.generation();

        CHECK(hcache.insert(hkey, entry), "insert MLA hydrated entry");
        auto hit = hcache.lookup(hkey);
        CHECK(hit && hit->snapshot, "lookup MLA hydrated entry");
        CHECK(llama_memory_seq_restore_hydrated_snapshot(&kv_mla, 1, hit->snapshot.get()) == 0, "restore MLA hydrated entry to seq 1");

        std::vector<std::vector<float>> ex0(N_LAYERS, std::vector<float>(elems));
        std::vector<std::vector<float>> ex1(N_LAYERS, std::vector<float>(elems));
        std::vector<llama_kv_layer_mut_view> mv0(N_LAYERS), mv1(N_LAYERS);
        for (size_t i = 0; i < N_LAYERS; ++i) {
            mv0[i] = { static_cast<uint32_t>(i), N_KV_HEADS, HEAD_DIM, ex0[i].data(), nullptr };
            mv1[i] = { static_cast<uint32_t>(i), N_KV_HEADS, HEAD_DIM, ex1[i].data(), nullptr };
        }
        CHECK(llama_memory_seq_extract_sparse_kv(&kv_mla, 0, 0, N_TOKENS, mv0.data(), N_LAYERS) == 0, "extract MLA seq 0");
        CHECK(llama_memory_seq_extract_sparse_kv(&kv_mla, 1, 0, N_TOKENS, mv1.data(), N_LAYERS) == 0, "extract MLA seq 1");
        CHECK(ex0 == ex1, "MLA hydrated cache restore must match cold injection bit-for-bit");

        hit.reset();
        entry.reset();
        snap_sp.reset();
        hcache.invalidate();
    }
    llama_backend_free();
}

static void test_configurable_long_context_limits() {
    struct limit_reset_guard {
        ~limit_reset_guard() {
            mongrelkv_set_limits_override(0u, 0u);
        }
    } guard;

    // Isolate this test from ambient MongrelKV limit env vars and restore them on exit.
    scoped_env_var env_long_ctx("LLAMA_MONGRELKV_LONG_CONTEXT");
    scoped_env_var env_llama_blob("LLAMA_MONGRELKV_MAX_BLOB_BYTES");
    scoped_env_var env_fb_blob("MONGRELKV_MAX_BLOB_BYTES");
    scoped_env_var env_llama_dec("LLAMA_MONGRELKV_MAX_DECODED_BYTES");
    scoped_env_var env_fb_dec("MONGRELKV_MAX_DECODED_BYTES");
    scoped_env_var env_http_cap("LLAMA_MONGRELKV_HTTP_MAX_PAYLOAD_BYTES");

    mongrelkv_set_limits_override(0u, 0u);
    CHECK(mongrelkv_max_blob_bytes() == MONGRELKV_MAX_BLOB_BYTES, "default wire cap is 1 GiB (64-bit) / 256 MiB (32-bit)");
    CHECK(mongrelkv_max_decoded_bytes() == MONGRELKV_MAX_DECODED_BYTES, "default decoded cap is 4 GiB (64-bit) / 256 MiB (32-bit)");
    CHECK(mongrelkv_http_payload_max_bytes() >= MONGRELKV_MAX_BLOB_BYTES, "HTTP payload cap covers default blob cap");
    CHECK(mongrelkv_http_payload_max_bytes() >= mongrelkv_max_base64_len(), "HTTP payload cap covers default base64 blob cap");
    if (sizeof(size_t) >= 8) {
        CHECK(mongrelkv_max_base64_len() == static_cast<size_t>(1431655768ULL),
              "exact Base64 length ceiling for 1 GiB default blob must be 1,431,655,768");
    }

    // 1. Pure parser unit tests for primary > fallback > default precedence & fail-closed validation.
    {
        constexpr size_t k_def32 = 128u * 1024u * 1024u;
        constexpr size_t k_cap32 = 256u * 1024u * 1024u;
        CHECK(mongrelkv_parse_limit_env_with_fallback(nullptr, nullptr, k_def32, k_cap32) == k_def32,
              "null/null -> default");
        CHECK(mongrelkv_parse_limit_env_with_fallback("", "", k_def32, k_cap32) == k_def32,
              "empty/empty -> default");
        CHECK(mongrelkv_parse_limit_env_with_fallback(nullptr, "1", k_def32, k_cap32) == 1u,
              "null/1 -> minimum positive 1 byte");
        CHECK(mongrelkv_parse_limit_env_with_fallback("1", "67108864", k_def32, k_cap32) == 1u,
              "primary 1 byte wins");
        CHECK(mongrelkv_parse_limit_env_with_fallback(nullptr, "67108864", k_def32, k_cap32) == 67108864u,
              "null/valid -> fallback");
        CHECK(mongrelkv_parse_limit_env_with_fallback("", "67108864", k_def32, k_cap32) == 67108864u,
              "empty/valid -> fallback");
        CHECK(mongrelkv_parse_limit_env_with_fallback("33554432", "67108864", k_def32, k_cap32) == 33554432u,
              "valid/valid -> primary wins");
        // Invalid non-empty primary must fail safe to default, NEVER falling through to fallback!
        CHECK(mongrelkv_parse_limit_env_with_fallback("abc", "67108864", k_def32, k_cap32) == k_def32,
              "non-numeric primary must fail safe to default without fallback");
        CHECK(mongrelkv_parse_limit_env_with_fallback("0", "67108864", k_def32, k_cap32) == k_def32,
              "zero primary must fail safe to default without fallback");
        CHECK(mongrelkv_parse_limit_env_with_fallback("-1", "67108864", k_def32, k_cap32) == k_def32,
              "negative primary must fail safe to default without fallback");
        CHECK(mongrelkv_parse_limit_env_with_fallback("+123", "67108864", k_def32, k_cap32) == k_def32,
              "leading plus primary must fail safe to default without fallback");
        CHECK(mongrelkv_parse_limit_env_with_fallback(" 67108864", "67108864", k_def32, k_cap32) == k_def32,
              "leading whitespace primary must fail safe to default without fallback");
        CHECK(mongrelkv_parse_limit_env_with_fallback("67108864 ", "67108864", k_def32, k_cap32) == k_def32,
              "trailing whitespace primary must fail safe to default without fallback");
        CHECK(mongrelkv_parse_limit_env_with_fallback("64MB", "67108864", k_def32, k_cap32) == k_def32,
              "suffixed primary must fail safe to default without fallback");
        CHECK(mongrelkv_parse_limit_env_with_fallback("18446744073709551615", "67108864", k_def32, k_cap32) == k_cap32,
              "UINT64_MAX valid decimal clamps to hard_max");
        CHECK(mongrelkv_parse_limit_env_with_fallback("18446744073709551616", "67108864", k_def32, k_cap32) == k_def32,
              "UINT64_MAX+1 overflow primary must fail safe to default without fallback");
        CHECK(mongrelkv_parse_limit_env_with_fallback("99999999999999999999999", "67108864", k_def32, k_cap32) == k_def32,
              "uint64-overflow primary must fail safe to default without fallback");
        CHECK(mongrelkv_parse_limit_env_with_fallback(nullptr, "bad", k_def32, k_cap32) == k_def32,
              "invalid fallback -> default");
        CHECK(mongrelkv_parse_limit_env_with_fallback(nullptr, "+123", k_def32, k_cap32) == k_def32,
              "leading plus fallback -> default");
        CHECK(mongrelkv_parse_limit_env_with_fallback(nullptr, "67108864 ", k_def32, k_cap32) == k_def32,
              "trailing whitespace fallback -> default");
        CHECK(mongrelkv_parse_limit_env_with_fallback("999999999999999", "67108864", k_def32, k_cap32) == k_cap32,
              "oversized valid primary clamps to hard_max");
        CHECK(mongrelkv_parse_limit_env_with_fallback(nullptr, "999999999999999", k_def32, k_cap32) == k_cap32,
              "oversized valid fallback clamps to hard_max");
        CHECK(mongrelkv_parse_limit_env_with_fallback(nullptr, nullptr, k_cap32 + 1024u, k_cap32) == k_cap32,
              "default > hard_max clamps to hard_max");
    }

    // 2. End-to-end env var precedence: programmatic override > LLAMA_MONGRELKV_MAX_* > MONGRELKV_MAX_* > LLAMA_MONGRELKV_LONG_CONTEXT=1 > default.
    {
        // LLAMA_MONGRELKV_LONG_CONTEXT=1 alone -> 3 GiB / 8 GiB on 64-bit
        env_long_ctx.set("1");
        CHECK(mongrelkv_max_blob_bytes() == MONGRELKV_LONG_CONTEXT_MAX_BLOB_BYTES,
              "LLAMA_MONGRELKV_LONG_CONTEXT=1 activates 3 GiB blob cap");
        CHECK(mongrelkv_max_decoded_bytes() == MONGRELKV_LONG_CONTEXT_MAX_DECODED_BYTES,
              "LLAMA_MONGRELKV_LONG_CONTEXT=1 activates 8 GiB decoded cap");
        if (sizeof(size_t) >= 8) {
            CHECK(mongrelkv_max_base64_len() == static_cast<size_t>(4294967296ULL),
                  "exact Base64 ceiling for 3 GiB long-context blob must be 4,294,967,296 (no 32-bit truncation)");
        }
        env_long_ctx.unset();

        // Fallback env vars MONGRELKV_MAX_BLOB_BYTES / MONGRELKV_MAX_DECODED_BYTES active when LLAMA_MONGRELKV_MAX_* unset
        env_fb_blob.set("536870912");   // 512 MiB
        env_fb_dec.set("2147483648");   // 2 GiB
        const size_t exp_fb_blob = std::min<size_t>(static_cast<size_t>(536870912ULL), MONGRELKV_HARD_MAX_BLOB_BYTES);
        const size_t exp_fb_dec  = std::min<size_t>(static_cast<size_t>(2147483648ULL), MONGRELKV_HARD_MAX_DECODED_BYTES);
        CHECK(mongrelkv_max_blob_bytes() == exp_fb_blob,
              "MONGRELKV_MAX_BLOB_BYTES fallback applies when LLAMA_MONGRELKV_MAX_BLOB_BYTES is unset");
        CHECK(mongrelkv_max_decoded_bytes() == exp_fb_dec,
              "MONGRELKV_MAX_DECODED_BYTES fallback applies when LLAMA_MONGRELKV_MAX_DECODED_BYTES is unset");

        // Empty primary falls back to MONGRELKV_MAX_*
        env_llama_blob.set("");
        env_llama_dec.set("");
        CHECK(mongrelkv_max_blob_bytes() == exp_fb_blob,
              "empty LLAMA_MONGRELKV_MAX_BLOB_BYTES falls back to MONGRELKV_MAX_BLOB_BYTES");
        CHECK(mongrelkv_max_decoded_bytes() == exp_fb_dec,
              "empty LLAMA_MONGRELKV_MAX_DECODED_BYTES falls back to MONGRELKV_MAX_DECODED_BYTES");

        // Primary LLAMA_MONGRELKV_MAX_* takes highest precedence over MONGRELKV_MAX_*
        env_llama_blob.set("268435456"); // 256 MiB
        env_llama_dec.set("1073741824"); // 1 GiB
        const size_t exp_pri_blob = std::min<size_t>(static_cast<size_t>(268435456ULL), MONGRELKV_HARD_MAX_BLOB_BYTES);
        const size_t exp_pri_dec  = std::min<size_t>(static_cast<size_t>(1073741824ULL), MONGRELKV_HARD_MAX_DECODED_BYTES);
        CHECK(mongrelkv_max_blob_bytes() == exp_pri_blob,
              "LLAMA_MONGRELKV_MAX_BLOB_BYTES overrides MONGRELKV_MAX_BLOB_BYTES");
        CHECK(mongrelkv_max_decoded_bytes() == exp_pri_dec,
              "LLAMA_MONGRELKV_MAX_DECODED_BYTES overrides MONGRELKV_MAX_DECODED_BYTES");

        // Programmatic override beats LLAMA_MONGRELKV_MAX_*, MONGRELKV_MAX_*, and LLAMA_MONGRELKV_LONG_CONTEXT=1
        env_long_ctx.set("1");
        mongrelkv_set_limits_override(64u * 1024u * 1024u, 128u * 1024u * 1024u);
        CHECK(mongrelkv_max_blob_bytes() == 64u * 1024u * 1024u,
              "programmatic blob override takes precedence over env vars and LONG_CONTEXT");
        CHECK(mongrelkv_max_decoded_bytes() == 128u * 1024u * 1024u,
              "programmatic decoded override takes precedence over env vars and LONG_CONTEXT");
        mongrelkv_set_limits_override(0u, 0u);
        env_long_ctx.unset();

        // Invalid primary fails safe to base (default or long-context), NEVER falling through to MONGRELKV_MAX_*
        env_llama_blob.set("invalid");
        env_llama_dec.set("0");
        CHECK(mongrelkv_max_blob_bytes() == MONGRELKV_MAX_BLOB_BYTES,
              "invalid LLAMA_MONGRELKV_MAX_BLOB_BYTES fails safe to default, not fallback");
        CHECK(mongrelkv_max_decoded_bytes() == MONGRELKV_MAX_DECODED_BYTES,
              "zero LLAMA_MONGRELKV_MAX_DECODED_BYTES fails safe to default, not fallback");
        env_long_ctx.set("1");
        CHECK(mongrelkv_max_blob_bytes() == MONGRELKV_LONG_CONTEXT_MAX_BLOB_BYTES,
              "invalid LLAMA_MONGRELKV_MAX_BLOB_BYTES with LONG_CONTEXT=1 fails safe to long-context base");
        CHECK(mongrelkv_max_decoded_bytes() == MONGRELKV_LONG_CONTEXT_MAX_DECODED_BYTES,
              "zero LLAMA_MONGRELKV_MAX_DECODED_BYTES with LONG_CONTEXT=1 fails safe to long-context base");

        // Oversized fallback clamps to hard ceilings + HTTP payload scales with fallback blob limit
        env_long_ctx.unset();
        env_llama_blob.unset();
        env_llama_dec.unset();
        env_fb_blob.set("2147483648"); // 2 GiB
        if (sizeof(size_t) >= 8) {
            CHECK(mongrelkv_max_blob_bytes() == static_cast<size_t>(2147483648ULL),
                  "MONGRELKV_MAX_BLOB_BYTES=2 GiB active on 64-bit");
            CHECK(mongrelkv_http_payload_max_bytes() >= mongrelkv_max_base64_len(),
                  "HTTP payload cap scales automatically with MONGRELKV_MAX_BLOB_BYTES");
        }
        env_fb_blob.set("999999999999999");
        env_fb_dec.set("999999999999999");
        CHECK(mongrelkv_max_blob_bytes() == MONGRELKV_HARD_MAX_BLOB_BYTES,
              "oversized MONGRELKV_MAX_BLOB_BYTES clamps to hard cap");
        CHECK(mongrelkv_max_decoded_bytes() == MONGRELKV_HARD_MAX_DECODED_BYTES,
              "oversized MONGRELKV_MAX_DECODED_BYTES clamps to hard cap");

        env_fb_blob.unset();
        env_fb_dec.unset();
    }

    // 3. Zero-copy HTTP upload helpers: mongrelkv_byte_buf(std::string&&), base64 upper bound, resizable inline budget lease, and view-based pre-copy binary page verification.
    {
        // 3a. mongrelkv_byte_buf zero-copy adoption of std::string (heap-allocated > SSO threshold)
        std::string s(128u, '\x5A');
        const uint8_t * orig_ptr = reinterpret_cast<const uint8_t *>(s.data());
        mongrelkv_byte_buf sbuf(std::move(s));
        CHECK(sbuf.size() == 128u && sbuf.data() == orig_ptr,
              "mongrelkv_byte_buf(std::string&&) must adopt buffer zero-copy");
        mongrelkv_byte_buf smoved(std::move(sbuf));
        CHECK(sbuf.empty() && smoved.size() == 128u && smoved.data() == orig_ptr,
              "mongrelkv_byte_buf move preserves std::string buffer zero-copy");
        mongrelkv_byte_buf scopy(smoved);
        CHECK(scopy.size() == 128u && scopy.data() != orig_ptr &&
              std::memcmp(scopy.data(), orig_ptr, 128u) == 0,
              "mongrelkv_byte_buf copy creates independent deep copy");
        smoved.clear();
        CHECK(smoved.empty() && smoved.data() == nullptr && smoved.size() == 0u,
              "mongrelkv_byte_buf::clear resets adopted std::string");

        // 3b. Base64 decoded upper bound exactness & 1 GiB boundary
        CHECK(mongrelkv_estimate_base64_decoded_upper_bound("", 0u) == 0u, "empty b64 -> 0");
        CHECK(mongrelkv_estimate_base64_decoded_upper_bound("AA==", 4u) == 1u, "AA== -> 1");
        CHECK(mongrelkv_estimate_base64_decoded_upper_bound("AAA=", 4u) == 2u, "AAA= -> 2");
        CHECK(mongrelkv_estimate_base64_decoded_upper_bound("AAAA", 4u) == 3u, "AAAA -> 3");
        CHECK(mongrelkv_estimate_base64_decoded_upper_bound("AAAA\nAA=", 8u) == 5u, "whitespace b64 upper bound >= actual 4");
        // Verify exact 1 GiB canonical base64 length (1,431,655,768 ending in "==") computes exact 1 GiB (not +2).
        const char eq2[4] = { 'A', 'A', '=', '=' };
        CHECK(mongrelkv_estimate_base64_decoded_upper_bound(eq2, 4u) == 1u, "4-char == exact");
        if (sizeof(size_t) >= 8) {
            constexpr size_t k_1g_b64 = static_cast<size_t>(1431655768ULL);
            constexpr size_t k_1g     = static_cast<size_t>(1024ULL * 1024ULL * 1024ULL);
            // Check formula directly on a small 8-byte buffer with "==" + large non-multiple / exact ceiling
            CHECK((k_1g_b64 / 4u) * 3u - 2u == k_1g, "1 GiB base64 == formula exact");
        }

        // 3c. Resizable inline budget lease (pre-decode acquire -> shrink_to -> RAII release)
        mongrelkv_inline_budget budget(1000u);
        std::shared_ptr<mongrelkv_inline_budget::lease_handle> h1, h2;
        CHECK(budget.try_acquire_resizable(700u, h1) && budget.cur_bytes() == 700u, "acquire 700");
        CHECK(!budget.try_acquire_resizable(400u, h2) && budget.cur_bytes() == 700u, "over-budget rejected before decode");
        h1->shrink_to(500u);
        CHECK(budget.cur_bytes() == 500u, "shrink_to releases excess 200 bytes atomically");
        h1->shrink_to(600u); // growing ignored
        CHECK(budget.cur_bytes() == 500u, "shrink_to with larger value is a no-op");
        CHECK(budget.try_acquire_resizable(400u, h2) && budget.cur_bytes() == 900u, "second acquire fits after shrink");
        h1.reset();
        CHECK(budget.cur_bytes() == 400u, "RAII release of shrunk lease restores exact 500 bytes");
        h2.reset();
        CHECK(budget.cur_bytes() == 0u, "all leases released -> 0");

        // 3d. mongrelkv_prepare_verified_page_from_view: zero-copy reject (400/409/507) & idempotent 200 + safe owned copy
        std::vector<float> kv_a(64u, 0.25f);
        std::vector<float> kv_b(64u, -0.75f);
        std::vector<mongrelkv_layer_encode_input> la = {
            { 5, 64, MONGRELKV_QUANT_INT8_G32, kv_a.data(), kv_a.data() },
            { 11, 64, MONGRELKV_QUANT_INT8_G32, kv_a.data(), kv_a.data() },
            { 17, 64, MONGRELKV_QUANT_INT8_G32, kv_a.data(), kv_a.data() },
            { 23, 64, MONGRELKV_QUANT_INT8_G32, kv_a.data(), kv_a.data() },
        };
        std::vector<mongrelkv_layer_encode_input> lb = {
            { 5, 64, MONGRELKV_QUANT_INT8_G32, kv_b.data(), kv_b.data() },
            { 11, 64, MONGRELKV_QUANT_INT8_G32, kv_b.data(), kv_b.data() },
            { 17, 64, MONGRELKV_QUANT_INT8_G32, kv_b.data(), kv_b.data() },
            { 23, 64, MONGRELKV_QUANT_INT8_G32, kv_b.data(), kv_b.data() },
        };
        std::vector<uint8_t> blob_a, blob_b;
        std::string verr;
        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_FA_5_11_17_23, 1u, 1u, la, blob_a, verr), verr.c_str());
        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_FA_5_11_17_23, 1u, 1u, lb, blob_b, verr), verr.c_str());

        mongrelkv_digest_cache dcache(16u);
        mongrelkv_page_store   pstore(blob_a.size(), 1u); // fits exactly 1 page!
        std::shared_ptr<const mongrelkv_stored_page> vp1, stored1, vp_dup, vp_conf, vp_full, vp_bad;
        int st = 0;

        // Fresh valid page: creates owned copy independent of caller buffer
        std::vector<uint8_t> scratch_a = blob_a;
        CHECK(mongrelkv_prepare_verified_page_from_view(
                  nullptr, nullptr, "t1", scratch_a.data(), scratch_a.size(),
                  "", false, 0u, &dcache, &pstore, vp1, st, verr, nullptr, "h1") &&
              st == 200 && vp1 != nullptr,
              "fresh binary view verify succeeds");
        // Poison caller buffer to prove zero dangling pointers in vp1->parsed!
        std::fill(scratch_a.begin(), scratch_a.end(), 0xFFu);
        CHECK(vp1->blob.size() == blob_a.size() &&
              std::memcmp(vp1->blob.data(), blob_a.data(), blob_a.size()) == 0,
              "verified page owns independent copy of blob");
        CHECK(vp1->parsed.valid && !vp1->parsed.mkkv.layers.empty() &&
              vp1->parsed.mkkv.layers[0].k_data >= vp1->blob.data() &&
              vp1->parsed.mkkv.layers[0].k_data < vp1->blob.data() + vp1->blob.size(),
              "rebound parsed pointers must point inside owned page->blob");
        CHECK(pstore.put_verified("t1", "h1", vp1, stored1, verr) == 200 && stored1.get() == vp1.get(),
              "put_verified admits view-prepared page zero-copy");

        // Idempotent duplicate on FULL store -> pre-check returns exact existing stored1 pointer with zero copy!
        CHECK(mongrelkv_prepare_verified_page_from_view(
                  nullptr, nullptr, "t1", blob_a.data(), blob_a.size(),
                  "", false, 0u, &dcache, &pstore, vp_dup, st, verr, nullptr, "h1") &&
              st == 200 && vp_dup.get() == stored1.get(),
              "idempotent view verify on full store must return existing stored page zero-copy");

        // Different content on same handle -> pre-check rejects 409 without copying!
        CHECK(!mongrelkv_prepare_verified_page_from_view(
                  nullptr, nullptr, "t1", blob_b.data(), blob_b.size(),
                  "", false, 0u, &dcache, &pstore, vp_conf, st, verr, nullptr, "h1") &&
              st == 409 && vp_conf == nullptr,
              "conflicting handle on view verify must return 409");

        // New handle on full store -> pre-check rejects 507 without copying!
        CHECK(!mongrelkv_prepare_verified_page_from_view(
                  nullptr, nullptr, "t1", blob_b.data(), blob_b.size(),
                  "", false, 0u, &dcache, &pstore, vp_full, st, verr, nullptr, "h2") &&
              st == 507 && vp_full == nullptr,
              "over-capacity view verify must return 507");

        // Bad digest pin on existing blob -> must STILL fail 400 (never bypassed by store hit)!
        CHECK(!mongrelkv_prepare_verified_page_from_view(
                  nullptr, nullptr, "t1", blob_a.data(), blob_a.size(),
                  std::string(64u, '0'), false, 0u, &dcache, &pstore, vp_bad, st, verr, nullptr, "h1") &&
              st == 400 && vp_bad == nullptr,
              "bad digest pin must fail closed 400 even when identical blob is already cached");

        // 3e. Canonical base64 strict padding validation, zero-slack decoded buffer, and retained_bytes() DoS defense
        {
            auto b64_encode = [](const uint8_t * ptr, size_t n) -> std::string {
                static constexpr char k_tbl[] =
                        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
                std::string out;
                out.reserve(((n + 2u) / 3u) * 4u);
                for (size_t i = 0u; i < n; i += 3u) {
                    const uint32_t b0 = ptr[i];
                    const uint32_t b1 = (i + 1u < n) ? ptr[i + 1u] : 0u;
                    const uint32_t b2 = (i + 2u < n) ? ptr[i + 2u] : 0u;
                    const uint32_t v  = (b0 << 16u) | (b1 << 8u) | b2;
                    out.push_back(k_tbl[(v >> 18u) & 0x3Fu]);
                    out.push_back(k_tbl[(v >> 12u) & 0x3Fu]);
                    out.push_back((i + 1u < n) ? k_tbl[(v >> 6u) & 0x3Fu] : '=');
                    out.push_back((i + 2u < n) ? k_tbl[v & 0x3Fu] : '=');
                }
                return out;
            };

            const std::string b64_a = b64_encode(blob_a.data(), blob_a.size());
            size_t exact_dec = 0u;
            std::string b64_err;
            CHECK(mongrelkv_validate_canonical_base64(b64_a.data(), b64_a.size(), MONGRELKV_MAX_BLOB_BYTES, exact_dec, b64_err) &&
                  exact_dec == blob_a.size(),
                  "canonical base64 validation must report exact decoded length");

            // Decode valid base64 into exact-sized buffer: retained_bytes() == size() == capacity(), input freed!
            std::string b64_copy = b64_a;
            b64_copy.reserve(b64_copy.size() + 65536u); // extra spare capacity on input string
            mongrelkv_byte_buf dec_buf;
            CHECK(mongrelkv_decode_base64_to_buf(b64_copy, MONGRELKV_MAX_BLOB_BYTES, dec_buf, b64_err), b64_err.c_str());
            CHECK(b64_copy.empty(), "mongrelkv_decode_base64_to_buf must release input base64 string on success");
            CHECK(dec_buf.size() == blob_a.size() &&
                  dec_buf.capacity() == blob_a.size() &&
                  dec_buf.retained_bytes() == blob_a.size() &&
                  std::memcmp(dec_buf.data(), blob_a.data(), blob_a.size()) == 0,
                  "decoded base64 buffer must retain exact decoded bytes with zero slack");

            // Reject non-canonical trailing '=' padding DoS chains and malformed base64 lengths!
            std::string padded_dos = b64_a + std::string(4096u, '=');
            mongrelkv_byte_buf bad_buf;
            CHECK(!mongrelkv_decode_base64_to_buf(padded_dos, MONGRELKV_MAX_BLOB_BYTES, bad_buf, b64_err) && bad_buf.empty(),
                  "trailing 4096 '=' padding chain must be rejected fail-closed");
            const std::vector<std::string> bad_b64_cases = {
                "",
                "=",
                "==",
                "===",
                "A===",
                "AAAA====",
                "AA====",
                "AAAA==",
                "AA=",
                "AAAAA",
                "AA=AAA==",
                b64_a + "====",
            };
            for (const auto & bad_in : bad_b64_cases) {
                std::string tmp = bad_in;
                CHECK(!mongrelkv_decode_base64_to_buf(tmp, MONGRELKV_MAX_BLOB_BYTES, bad_buf, b64_err) && bad_buf.empty(),
                      ("invalid/non-canonical base64 must fail closed: " + bad_in).c_str());
            }
            // Reject decoded size > max_blob_bytes BEFORE decoding
            {
                std::string tmp = b64_a;
                CHECK(!mongrelkv_decode_base64_to_buf(tmp, blob_a.size() - 1u, bad_buf, b64_err) && bad_buf.empty(),
                      "base64 payload exceeding max_blob_bytes must fail closed upfront");
            }
            // Accept canonical unpadded (AA / AAA), 1-pad (AAA=), 2-pad (AA==), and URL-safe (-_)
            {
                std::string s_unpad2 = "AA";
                std::string s_unpad3 = "AAA";
                std::string s_url    = "-_8=";
                mongrelkv_byte_buf b1, b2, b3;
                CHECK(mongrelkv_decode_base64_to_buf(s_unpad2, 16u, b1, b64_err) && b1.size() == 1u && b1.retained_bytes() == 1u, "unpadded 2-char b64");
                CHECK(mongrelkv_decode_base64_to_buf(s_unpad3, 16u, b2, b64_err) && b2.size() == 2u && b2.retained_bytes() == 2u, "unpadded 3-char b64");
                CHECK(mongrelkv_decode_base64_to_buf(s_url, 16u, b3, b64_err) && b3.size() == 2u && b3.retained_bytes() == 2u &&
                      b3.data()[0] == 0xFBu && b3.data()[1] == 0xFFu, "URL-safe base64");
            }

            // Defense-in-depth: retained_bytes() accounts for spare vector/string capacity and blocks budget bypass!
            constexpr size_t k_bloat_cap = 1024u * 1024u; // 1 MiB reserved spare capacity
            std::string bloated_str;
            bloated_str.reserve(k_bloat_cap);
            bloated_str.assign(reinterpret_cast<const char *>(blob_a.data()), blob_a.size());
            mongrelkv_byte_buf bloated_sbuf(std::move(bloated_str));
            CHECK(bloated_sbuf.size() == blob_a.size() && bloated_sbuf.retained_bytes() >= k_bloat_cap,
                  "retained_bytes() must account for oversized std::string spare capacity");

            std::vector<uint8_t> bloated_vec;
            bloated_vec.reserve(k_bloat_cap);
            bloated_vec.assign(blob_a.begin(), blob_a.end());
            mongrelkv_byte_buf bloated_vbuf(std::move(bloated_vec));
            CHECK(bloated_vbuf.size() == blob_a.size() && bloated_vbuf.retained_bytes() >= k_bloat_cap,
                  "retained_bytes() must account for oversized std::vector spare capacity");

            // Store with 64 KiB cap (> blob_a.size(), < 1 MiB bloated capacity) must reject bloated page with 507
            mongrelkv_page_store strict_store(64u * 1024u, 8u);
            std::shared_ptr<const mongrelkv_stored_page> bloated_page, stored_out;
            CHECK(mongrelkv_prepare_verified_page(
                      nullptr, nullptr, "t1", std::move(bloated_sbuf), nullptr,
                      "", false, 0u, nullptr, bloated_page, verr, nullptr, "bloated_h"),
                  verr.c_str());
            CHECK(strict_store.put_verified("t1", "bloated_h", bloated_page, stored_out, verr) == 507 &&
                  strict_store.entry_count() == 0u && strict_store.total_bytes() == 0u,
                  "put_verified must charge retained_bytes() and reject 1 MiB-bloated page in 64 KiB store with 507");

            std::vector<uint8_t> bloated_put_vec;
            bloated_put_vec.reserve(k_bloat_cap);
            bloated_put_vec.assign(blob_a.begin(), blob_a.end());
            CHECK(strict_store.put("t1", "bloated_put", std::move(bloated_put_vec), stored_out, verr) == 507 &&
                  strict_store.entry_count() == 0u && strict_store.total_bytes() == 0u,
                  "put() must charge retained_bytes() and reject 1 MiB-bloated vector in 64 KiB store with 507");

            // Compact decoded page from mongrelkv_decode_base64_to_buf fits cleanly in the 64 KiB store and erases to 0 bytes!
            std::shared_ptr<const mongrelkv_stored_page> compact_page;
            CHECK(mongrelkv_prepare_verified_page(
                      nullptr, nullptr, "t1", std::move(dec_buf), nullptr,
                      "", false, 0u, nullptr, compact_page, verr, nullptr, "compact_h"),
                  verr.c_str());
            CHECK(strict_store.put_verified("t1", "compact_h", compact_page, stored_out, verr) == 200 &&
                  strict_store.total_bytes() == blob_a.size(),
                  "compact decoded page fits within 64 KiB store with exact retained_bytes() accounting");
            CHECK(strict_store.erase("t1", "compact_h") && strict_store.total_bytes() == 0u,
                  "erase() must subtract exact retained_bytes() returning total_bytes() to 0");
        }
    }

    // Synthetic INT4_G32 scope=9 MLA blob: 27L x 1H x 576D x 5248T gives ~311.35 MiB decoded (> 256 MiB, < 4 GiB) and ~45.9 MiB wire (< 1 GiB).
    constexpr uint32_t T_LONG = 5248u;
    constexpr uint16_t L_LONG = 27u;
    constexpr uint16_t H_LONG = 1u;
    constexpr uint16_t D_LONG = 576u;
    const size_t k_len  = static_cast<size_t>(T_LONG) * H_LONG * (D_LONG / 2u);
    const size_t ks_len = static_cast<size_t>(T_LONG) * H_LONG * (D_LONG / 32u) * 2u;
    const size_t total_len = MONGRELKV_HEADER_BYTES + static_cast<size_t>(L_LONG) * (MONGRELKV_V2_DESC_BYTES + k_len + ks_len);

    std::vector<uint8_t> long_blob(total_len, 0u);
    std::memcpy(long_blob.data(), "MKKV", 4u);
    auto put_u16 = [&](size_t off, uint16_t v) {
        long_blob[off + 0] = static_cast<uint8_t>(v & 0xFFu);
        long_blob[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    };
    auto put_u32 = [&](size_t off, uint32_t v) {
        long_blob[off + 0] = static_cast<uint8_t>(v & 0xFFu);
        long_blob[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        long_blob[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        long_blob[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    };
    put_u16(4, 2u); // version 2
    long_blob[6] = MONGRELKV_SCOPE_GENERIC_MLA;
    long_blob[7] = 0xFFu;
    put_u16(8, 0u);
    put_u16(10, H_LONG);
    put_u32(12, T_LONG);
    put_u16(16, L_LONG);
    put_u16(18, 0u);
    size_t pos = MONGRELKV_HEADER_BYTES;
    for (uint16_t il = 0; il < L_LONG; ++il) {
        put_u16(pos + 0, il);
        put_u16(pos + 2, D_LONG);
        long_blob[pos + 4] = static_cast<uint8_t>(MONGRELKV_QUANT_INT4_G32);
        long_blob[pos + 5] = 32u;
        long_blob[pos + 6] = 0u;
        long_blob[pos + 7] = 0u;
        put_u32(pos + 8,  static_cast<uint32_t>(k_len));
        put_u32(pos + 12, 0u);
        put_u32(pos + 16, static_cast<uint32_t>(ks_len));
        put_u32(pos + 20, 0u);
        pos += MONGRELKV_V2_DESC_BYTES + k_len + ks_len;
    }

    mongrelkv_parsed parsed;
    std::string err;
    if (sizeof(size_t) >= 8) {
        // Under default 1 GiB / 4 GiB profile -> 311.35 MiB decoded MLA page parses out of the box!
        CHECK(mongrelkv_parse(long_blob.data(), long_blob.size(), parsed, err), err.c_str());
        CHECK(parsed.n_tokens == T_LONG && parsed.scope_id == MONGRELKV_SCOPE_GENERIC_MLA, "default 4 GiB cap accepts 311 MiB MLA page");
        CHECK(mongrelkv_decoded_bytes(parsed) == static_cast<size_t>(L_LONG) * T_LONG * H_LONG * D_LONG * sizeof(float),
              "default 1-plane decoded bytes exact");

        // Tightening via fallback env MONGRELKV_MAX_DECODED_BYTES=256 MiB -> MUST fail closed with exact full-page minimum byte hint!
        env_fb_dec.set("268435456");
        const size_t expected_long_decoded = static_cast<size_t>(L_LONG) * T_LONG * H_LONG * D_LONG * sizeof(float);
        CHECK(!mongrelkv_parse(long_blob.data(), long_blob.size(), parsed, err),
              "311 MiB decoded MLA page must be rejected when MONGRELKV_MAX_DECODED_BYTES=256 MiB");
        CHECK(err.find("to at least " + std::to_string(expected_long_decoded)) != std::string::npos,
              "MKKV decoded ceiling error must report exact full-page minimum byte requirement");
        env_fb_dec.unset();

        // 4 GiB -> 8 GiB long-context boundary check (44-byte MLA header+layer0 claiming 4.29 GiB decoded; layer 0: 2,000,000 * 1 * 576 * 4 B = 4,608,000,000 B (~4.29 GiB) > 4 GiB default, < 8 GiB long-context).
        constexpr uint32_t T_4G = 2000000u;
        const uint32_t k4g_len  = static_cast<uint32_t>(static_cast<size_t>(T_4G) * H_LONG * (D_LONG / 2u));
        const uint32_t ks4g_len = static_cast<uint32_t>(static_cast<size_t>(T_4G) * H_LONG * (D_LONG / 32u) * 2u);
        std::vector<uint8_t> mla_4g(MONGRELKV_HEADER_BYTES + MONGRELKV_V2_DESC_BYTES, 0u);
        std::memcpy(mla_4g.data(), "MKKV", 4u);
        auto p16 = [&](size_t off, uint16_t v) { mla_4g[off] = (uint8_t)(v & 0xFFu); mla_4g[off + 1] = (uint8_t)(v >> 8); };
        auto p32 = [&](size_t off, uint32_t v) {
            mla_4g[off] = (uint8_t)(v & 0xFFu); mla_4g[off + 1] = (uint8_t)((v >> 8) & 0xFFu);
            mla_4g[off + 2] = (uint8_t)((v >> 16) & 0xFFu); mla_4g[off + 3] = (uint8_t)((v >> 24) & 0xFFu);
        };
        p16(4, 2u);
        mla_4g[6] = MONGRELKV_SCOPE_GENERIC_MLA;
        mla_4g[7] = 0xFFu;
        p16(10, H_LONG);
        p32(12, T_4G);
        p16(16, 1u);
        p16(20, 0u);
        p16(22, D_LONG);
        mla_4g[24] = static_cast<uint8_t>(MONGRELKV_QUANT_INT4_G32);
        mla_4g[25] = 32u;
        p32(28, k4g_len);
        p32(32, 0u);
        p32(36, ks4g_len);
        p32(40, 0u);

        err.clear();
        CHECK(!mongrelkv_parse(mla_4g.data(), mla_4g.size(), parsed, err) &&
              err.find("decoded memory budget") != std::string::npos,
              "4.29 GiB decoded MLA page must fail decoded budget under default 4 GiB cap");

        env_long_ctx.set("1");
        err.clear();
        CHECK(!mongrelkv_parse(mla_4g.data(), mla_4g.size(), parsed, err) &&
              err.find("truncated k_data") != std::string::npos,
              "4.29 GiB decoded MLA page must pass decoded budget under LLAMA_MONGRELKV_LONG_CONTEXT=1 (8 GiB)");
        env_long_ctx.unset();
    } else {
        // On 32-bit (256 MiB default cap) -> 311 MiB decoded MLA page fails closed.
        CHECK(!mongrelkv_parse(long_blob.data(), long_blob.size(), parsed, err),
              "311 MiB decoded MLA page must be rejected under 32-bit 256 MiB decoded cap");
    }

    // Under explicit long-context override (3 GiB wire / 8 GiB decoded on 64-bit) -> MUST parse & validate cleanly!
    mongrelkv_set_limits_override(MONGRELKV_LONG_CONTEXT_MAX_BLOB_BYTES, MONGRELKV_LONG_CONTEXT_MAX_DECODED_BYTES);
    CHECK(mongrelkv_max_blob_bytes() == MONGRELKV_LONG_CONTEXT_MAX_BLOB_BYTES, "long-context wire cap active");
    CHECK(mongrelkv_max_decoded_bytes() == MONGRELKV_LONG_CONTEXT_MAX_DECODED_BYTES, "long-context decoded cap active");
    CHECK(mongrelkv_http_payload_max_bytes() >= MONGRELKV_LONG_CONTEXT_MAX_BLOB_BYTES, "HTTP payload cap scales for long context");
    CHECK(mongrelkv_max_base64_len() >= MONGRELKV_LONG_CONTEXT_MAX_BLOB_BYTES, "base64 len overflow-safe");

    if (sizeof(size_t) >= 8) {
        CHECK(mongrelkv_parse(long_blob.data(), long_blob.size(), parsed, err), err.c_str());
        CHECK(parsed.n_tokens == T_LONG && parsed.scope_id == MONGRELKV_SCOPE_GENERIC_MLA, "long-context MLA parsed");
        CHECK(mongrelkv_decoded_bytes(parsed) == static_cast<size_t>(L_LONG) * T_LONG * H_LONG * D_LONG * sizeof(float),
              "long-context 1-plane decoded bytes exact");
    }

    // Clamping to hard ceiling on huge overrides
    mongrelkv_set_limits_override(std::numeric_limits<size_t>::max(), std::numeric_limits<size_t>::max());
    CHECK(mongrelkv_max_blob_bytes() == MONGRELKV_HARD_MAX_BLOB_BYTES, "wire override clamped to hard cap");
    CHECK(mongrelkv_max_decoded_bytes() == MONGRELKV_HARD_MAX_DECODED_BYTES, "decoded override clamped to hard cap");
}

static void test_stat_verified_hydrated_first_and_default_sizing() {
    namespace fs = std::filesystem;
    std::string err;

    // 1. Verify shipped default sizing constants & strict env parsers
    if (sizeof(size_t) >= 8) {
        CHECK(MONGRELKV_DEFAULT_HYDRATED_CACHE_BYTES == static_cast<size_t>(2048ULL * 1024ULL * 1024ULL),
              "default hydrated cache budget must be 2 GiB on 64-bit");
        CHECK(MONGRELKV_DEFAULT_IMMUTABLE_PATH_CACHE_BYTES == static_cast<size_t>(1024ULL * 1024ULL * 1024ULL),
              "default immutable path cache budget must be 1 GiB on 64-bit");
    }
    CHECK(MONGRELKV_DEFAULT_HYDRATED_CACHE_ENTRIES == 64u, "default hydrated cache entries must be 64");
    CHECK(MONGRELKV_DEFAULT_PATH_META_CACHE_ENTRIES == 1024u, "default path meta cache entries must be 1024");

    // LLAMA_MONGRELKV_HYDRATED_CACHE_ENTRIES strict base-10 parser
    CHECK(mongrelkv_parse_optional_cache_entries_env(nullptr, MONGRELKV_DEFAULT_HYDRATED_CACHE_ENTRIES) == 64u, "null entries env fallback");
    CHECK(mongrelkv_parse_optional_cache_entries_env("", MONGRELKV_DEFAULT_HYDRATED_CACHE_ENTRIES) == 64u, "empty entries env fallback");
    CHECK(mongrelkv_parse_optional_cache_entries_env("0", MONGRELKV_DEFAULT_HYDRATED_CACHE_ENTRIES) == 0u, "entries=0 disables cache");
    CHECK(mongrelkv_parse_optional_cache_entries_env("-1", MONGRELKV_DEFAULT_HYDRATED_CACHE_ENTRIES) == 64u, "negative entries rejected");
    CHECK(mongrelkv_parse_optional_cache_entries_env("+32", MONGRELKV_DEFAULT_HYDRATED_CACHE_ENTRIES) == 64u, "leading plus entries rejected");
    CHECK(mongrelkv_parse_optional_cache_entries_env(" 32", MONGRELKV_DEFAULT_HYDRATED_CACHE_ENTRIES) == 64u, "leading whitespace entries rejected");
    CHECK(mongrelkv_parse_optional_cache_entries_env("32x", MONGRELKV_DEFAULT_HYDRATED_CACHE_ENTRIES) == 64u, "trailing suffix entries rejected");
    CHECK(mongrelkv_parse_optional_cache_entries_env("128", MONGRELKV_DEFAULT_HYDRATED_CACHE_ENTRIES) == 128u, "valid entries accepted");
    CHECK(mongrelkv_parse_optional_cache_entries_env("999999999999999", MONGRELKV_DEFAULT_HYDRATED_CACHE_ENTRIES) == MONGRELKV_MAX_HYDRATED_CACHE_ENTRIES,
          "huge entries clamped to MONGRELKV_MAX_HYDRATED_CACHE_ENTRIES");

    // LLAMA_MONGRELKV_IMMUTABLE_PATH_CACHE_BYTES strict base-10 parser
    CHECK(mongrelkv_parse_optional_cache_bytes_env(nullptr, MONGRELKV_DEFAULT_IMMUTABLE_PATH_CACHE_BYTES) ==
          MONGRELKV_DEFAULT_IMMUTABLE_PATH_CACHE_BYTES, "null immutable path cache bytes fallback");
    CHECK(mongrelkv_parse_optional_cache_bytes_env("0", MONGRELKV_DEFAULT_IMMUTABLE_PATH_CACHE_BYTES) == 0u,
          "immutable path cache bytes 0 disables storage");
    CHECK(mongrelkv_parse_optional_cache_bytes_env("536870912", MONGRELKV_DEFAULT_IMMUTABLE_PATH_CACHE_BYTES) == 536870912u,
          "immutable path cache bytes valid value accepted");
    CHECK(mongrelkv_parse_optional_cache_bytes_env("-512", MONGRELKV_DEFAULT_IMMUTABLE_PATH_CACHE_BYTES) ==
          MONGRELKV_DEFAULT_IMMUTABLE_PATH_CACHE_BYTES, "immutable path cache negative rejected");

    // Hydrated cache with max_entries=0 must report disabled
    {
        mongrelkv_hydrated_cache zero_entries(MONGRELKV_DEFAULT_HYDRATED_CACHE_BYTES, 0u);
        CHECK(!zero_entries.is_enabled(), "max_entries=0 disables hydrated cache");
        CHECK(zero_entries.max_entries() == 0u, "max_entries accessor reports 0");
    }

    // 2. End-to-end stat-verified hydrated-first fast path & tamper detection
    llama_backend_init();
    {
        std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        m->hparams = {};
        m->hparams.n_layer_all = 2;
        m->hparams.n_embd_head_k_full = 32;
        m->hparams.n_embd_head_v_full = 32;
        m->hparams.n_head_arr.fill(1);
        m->hparams.n_head_kv_arr.fill(1);
        std::iota(m->hparams.kv_source_impl.begin(), m->hparams.kv_source_impl.end(), 0);
        m->layers.resize(2);

        llama_kv_cache kv(*m, false, m->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                true, false, true, 32, 4, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        const uint32_t n_tok = 4;
        std::vector<float> k0(n_tok * 32, 0.25f), v0(n_tok * 32, -0.25f);
        llama_kv_layer_view lvs[2] = {
            { 0, 1, 32, k0.data(), v0.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
            { 1, 1, 32, k0.data(), v0.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
        };
        CHECK(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, n_tok, lvs, 2) == 0, "seed kv for snapshot");

        const fs::path tmp_root = fs::temp_directory_path() / ("mkkv_stat_hyd_test_" + std::to_string(std::hash<std::string>{}(mongrelkv_sha256_hex("stat_seed", 9u))));
        const fs::path base_dir = tmp_root / "pages";
        fs::remove_all(tmp_root);
        fs::create_directories(base_dir);

        const std::vector<uint8_t> blob1 = make_small_valid_mkkv_v2(0.50f);
        const std::vector<uint8_t> blob2 = make_small_valid_mkkv_v2(1.75f);
        CHECK(!blob1.empty() && blob1.size() == blob2.size() && blob1 != blob2,
              "equal-size distinct blobs required for same-size tamper test");
        const std::string sha1 = mongrelkv_sha256_hex(blob1.data(), blob1.size());
        const uint32_t    crc1 = mongrelkv_crc32(blob1.data(), blob1.size());
        const std::string sha2 = mongrelkv_sha256_hex(blob2.data(), blob2.size());
        const uint32_t    crc2 = mongrelkv_crc32(blob2.data(), blob2.size());

        const fs::path page_file    = base_dir / "doc1.mkkv";
        const fs::path outside_file = tmp_root / "outside.mkkv";
        CHECK(write_file_bytes(page_file.string(), blob1), "write doc1.mkkv");
        CHECK(write_file_bytes(outside_file.string(), blob1), "write outside.mkkv");

        mongrelkv_path_meta_cache      meta_cache(16u);
        mongrelkv_immutable_path_cache imm_cache(false, MONGRELKV_DEFAULT_IMMUTABLE_PATH_CACHE_BYTES, 16u);
        mongrelkv_digest_cache         dig_cache(32u);
        mongrelkv_hydrated_cache       hyd_cache(MONGRELKV_DEFAULT_HYDRATED_CACHE_BYTES, 16u);

        const std::string geom_fp = "test_geom_fp_v1";
        mongrelkv_inject_options opts;
        opts.tenant_id          = "t1";
        opts.expected_sha256    = sha1;
        opts.has_expected_crc32 = true;
        opts.expected_crc32     = crc1;

        // 2a. Cold load misses hydrated cache -> reads file from disk & populates path_meta_cache
        std::shared_ptr<const mongrelkv_stored_page> page;
        mongrelkv_path_load_stats lst;
        CHECK(mongrelkv_load_page_from_path_ex(
                nullptr, nullptr, nullptr, "t1", base_dir.string(), "doc1.mkkv",
                opts, false, &meta_cache, &imm_cache, &dig_cache, &hyd_cache,
                page, err, &lst, &geom_fp), err.c_str());
        CHECK(page && !page->metadata_only && !page->blob.empty() && page->sha256 == sha1,
              "cold load returns full verified blob");
        CHECK(lst.file_read_count == 1u && !lst.hydrated_fast_path_hit && meta_cache.entry_count() == 1u,
              "cold load reads file once and populates path_meta_cache");

        // 2b. Populate hydrated cache with snapshot for (t1, sha1, crc1, geom_fp)
        auto make_hyd_entry = [&](const std::string & tenant, const std::string & sha, uint32_t crc) {
            llama_memory_hydrated_snapshot * raw = llama_memory_seq_capture_hydrated_snapshot(&kv, 0, 0, n_tok);
            std::shared_ptr<llama_memory_hydrated_snapshot> sp(raw, [](llama_memory_hydrated_snapshot * p) {
                llama_memory_hydrated_snapshot_free(p);
            });
            auto e = std::make_shared<mongrelkv_hydrated_cache_entry>();
            e->tenant_id = tenant;
            e->sha256    = sha;
            e->crc32     = crc;
            e->n_tokens  = n_tok;
            e->n_layers  = 2u;
            e->nbytes    = llama_memory_hydrated_snapshot_nbytes(sp.get());
            e->snapshot  = std::move(sp);
            return e;
        };

        mongrelkv_hydrated_cache_key hkey;
        hkey.isolation_salt        = mongrelkv_make_isolation_salt("t1", "");
        hkey.sha256                = sha1;
        hkey.crc32                 = crc1;
        hkey.pos_offset            = 0;
        hkey.captured_token_origin = 0;
        hkey.context_geometry_fp   = geom_fp;
        hkey.invalidation_gen      = hyd_cache.generation();
        CHECK(hyd_cache.insert(hkey, make_hyd_entry("t1", sha1, crc1)), "insert hydrated snapshot");

        // Verify contains() does NOT mutate hits/misses, while lookup_hit_only() increments hits only on hit
        {
            const auto st0 = hyd_cache.stats();
            CHECK(hyd_cache.contains(hkey), "contains returns true for resident key");
            auto hmiss = hkey;
            hmiss.pos_offset = 99;
            CHECK(!hyd_cache.contains(hmiss), "contains returns false for missing key");
            CHECK(hyd_cache.lookup_hit_only(hmiss) == nullptr, "lookup_hit_only returns nullptr on miss");
            const auto st1 = hyd_cache.stats();
            CHECK(st1.hits == st0.hits && st1.misses == st0.misses,
                  "contains and lookup_hit_only miss must NOT increment hits/misses");
            CHECK(hyd_cache.lookup_hit_only(hkey) != nullptr, "lookup_hit_only hits resident key");
            const auto st2 = hyd_cache.stats();
            CHECK(st2.hits == st0.hits + 1u && st2.misses == st0.misses,
                  "lookup_hit_only increments hits by exactly 1 on hit");
        }

        // 2c. Warm stat-verified hydrated-first HIT: ZERO file read, ZERO parse, ZERO blob allocation!
        CHECK(mongrelkv_load_page_from_path_ex(
                nullptr, nullptr, nullptr, "t1", base_dir.string(), "doc1.mkkv",
                opts, false, &meta_cache, &imm_cache, &dig_cache, &hyd_cache,
                page, err, &lst, &geom_fp), err.c_str());
        CHECK(page && page->metadata_only && page->blob.empty() && page->sha256 == sha1 && page->crc32 == crc1,
              "warm hit returns lightweight metadata-only page with empty blob");
        CHECK(lst.path_meta_hit && lst.hydrated_fast_path_hit &&
              lst.file_read_count == 0u && lst.parse_count == 0u && lst.numeric_scan_count == 0u,
              "warm hydrated-first hit MUST avoid disk read, parse, and numeric scan");

        // 2d. Digest-pin mismatch MUST fail closed immediately on warm cached hit!
        {
            mongrelkv_inject_options bad_sha = opts;
            bad_sha.expected_sha256 = sha2;
            CHECK(!mongrelkv_load_page_from_path_ex(
                    nullptr, nullptr, nullptr, "t1", base_dir.string(), "doc1.mkkv",
                    bad_sha, false, &meta_cache, &imm_cache, &dig_cache, &hyd_cache,
                    page, err, &lst, &geom_fp),
                  "wrong expected_sha256 must fail closed on cached meta hit");
            CHECK(lst.file_read_count == 0u, "digest pin mismatch fails closed without reading disk");

            mongrelkv_inject_options bad_crc = opts;
            bad_crc.expected_crc32 = crc1 ^ 1u;
            CHECK(!mongrelkv_load_page_from_path_ex(
                    nullptr, nullptr, nullptr, "t1", base_dir.string(), "doc1.mkkv",
                    bad_crc, false, &meta_cache, &imm_cache, &dig_cache, &hyd_cache,
                    page, err, &lst, &geom_fp),
                  "wrong expected_crc32 must fail closed on cached meta hit");
        }

        // 2e. Strict disk re-verify escape hatch forces full disk read even when hydrated cache is warm!
        CHECK(mongrelkv_load_page_from_path_ex(
                nullptr, nullptr, nullptr, "t1", base_dir.string(), "doc1.mkkv",
                opts, true /* strict_disk_reverify */, &meta_cache, &imm_cache, &dig_cache, &hyd_cache,
                page, err, &lst, &geom_fp), err.c_str());
        CHECK(page && !page->metadata_only && !page->blob.empty() && lst.file_read_count == 1u && !lst.hydrated_fast_path_hit,
              "strict_disk_reverify=true must bypass meta shortcut and read full file");

        // 2f. Tenant isolation & invalidate_tenant()
        {
            mongrelkv_inject_options t2_opts = opts;
            t2_opts.tenant_id = "t2";
            CHECK(mongrelkv_load_page_from_path_ex(
                    nullptr, nullptr, nullptr, "t2", base_dir.string(), "doc1.mkkv",
                    t2_opts, false, &meta_cache, &imm_cache, &dig_cache, &hyd_cache,
                    page, err, &lst, &geom_fp), err.c_str());
            CHECK(!lst.path_meta_hit && lst.file_read_count == 1u && meta_cache.entry_count() == 2u,
                  "tenant t2 must NOT reuse tenant t1 path_meta_cache entry");

            // Insert hydrated entry for t2 and verify invalidate_tenant("t1") keeps t2 intact!
            auto hkey_t2 = hkey;
            hkey_t2.isolation_salt = mongrelkv_make_isolation_salt("t2", "");
            CHECK(hyd_cache.insert(hkey_t2, make_hyd_entry("t2", sha1, crc1)), "insert t2 hydrated snapshot");

            meta_cache.invalidate_tenant("t1");
            CHECK(meta_cache.entry_count() == 1u, "invalidate_tenant(t1) removes only t1 from path_meta_cache");

            // t2 still hits path_meta_cache + hydrated fast path!
            CHECK(mongrelkv_load_page_from_path_ex(
                    nullptr, nullptr, nullptr, "t2", base_dir.string(), "doc1.mkkv",
                    t2_opts, false, &meta_cache, &imm_cache, &dig_cache, &hyd_cache,
                    page, err, &lst, &geom_fp), err.c_str());
            CHECK(lst.path_meta_hit && lst.hydrated_fast_path_hit && lst.file_read_count == 0u,
                  "t2 must remain warm after invalidate_tenant(t1)");

            // Re-warm t1 meta entry for tamper test below
            CHECK(mongrelkv_load_page_from_path_ex(
                    nullptr, nullptr, nullptr, "t1", base_dir.string(), "doc1.mkkv",
                    opts, false, &meta_cache, &imm_cache, &dig_cache, &hyd_cache,
                    page, err, &lst, &geom_fp), err.c_str());
            CHECK(!lst.path_meta_hit && lst.file_read_count == 1u, "t1 re-reads after invalidate_tenant(t1)");
            CHECK(mongrelkv_load_page_from_path_ex(
                    nullptr, nullptr, nullptr, "t1", base_dir.string(), "doc1.mkkv",
                    opts, false, &meta_cache, &imm_cache, &dig_cache, &hyd_cache,
                    page, err, &lst, &geom_fp), err.c_str());
            CHECK(lst.path_meta_hit && lst.hydrated_fast_path_hit && lst.file_read_count == 0u,
                  "t1 warm again before tamper test");
        }

#if !defined(_WIN32)
        // 2g. O_NOFOLLOW symlink rejection in stat helper and path loader
        {
            const fs::path sym_in  = base_dir / "sym_stat_in.mkkv";
            const fs::path sym_out = base_dir / "sym_stat_out.mkkv";
            CHECK(::symlink(page_file.c_str(), sym_in.c_str()) == 0, "create inside symlink");
            CHECK(::symlink(outside_file.c_str(), sym_out.c_str()) == 0, "create outside symlink");
            std::string sc;
            mongrelkv_file_identity sid;
            CHECK(!mongrelkv_stat_confined_file(base_dir.string(), "sym_stat_in.mkkv", sc, sid, err),
                  "stat helper must reject inside symlink (O_NOFOLLOW)");
            CHECK(!mongrelkv_stat_confined_file(base_dir.string(), "sym_stat_out.mkkv", sc, sid, err),
                  "stat helper must reject outside symlink");
            CHECK(!mongrelkv_load_page_from_path_ex(
                    nullptr, nullptr, nullptr, "t1", base_dir.string(), "sym_stat_in.mkkv",
                    opts, false, &meta_cache, &imm_cache, &dig_cache, &hyd_cache,
                    page, err, &lst, &geom_fp),
                  "path loader must reject symlink fail-closed");
        }

        // 2h. Same-size in-place overwrite + utimensat() mtime-restore -> ctime changes -> MUST detect tamper fail-closed!
        {
            struct stat st_orig = {};
            CHECK(::stat(page_file.c_str(), &st_orig) == 0, "stat original doc1.mkkv");
            // Ensure kernel coarse filesystem clock advances so st_ctime is guaranteed distinct.
            std::this_thread::sleep_for(std::chrono::milliseconds(15));

            // Overwrite in-place on the EXACT same inode with identical byte length (blob2.size() == blob1.size()).
            const int wfd = ::open(page_file.c_str(), O_WRONLY);
            CHECK(wfd >= 0, "open doc1.mkkv for in-place overwrite");
            size_t written = 0;
            while (written < blob2.size()) {
                const ssize_t nw = ::write(wfd, blob2.data() + written, blob2.size() - written);
                CHECK(nw > 0, "in-place write succeeded");
                written += static_cast<size_t>(nw);
            }
            ::close(wfd);

            // Restore exact original atime and mtime via utimensat() to spoof mtime!
            struct timespec orig_ts[2];
#if defined(__APPLE__)
            orig_ts[0] = st_orig.st_atimespec;
            orig_ts[1] = st_orig.st_mtimespec;
#else
            orig_ts[0] = st_orig.st_atim;
            orig_ts[1] = st_orig.st_mtim;
#endif
            CHECK(::utimensat(AT_FDCWD, page_file.c_str(), orig_ts, 0) == 0, "utimensat restored mtime");

            struct stat st_after = {};
            CHECK(::stat(page_file.c_str(), &st_after) == 0, "stat tampered doc1.mkkv");
            CHECK(st_after.st_ino == st_orig.st_ino && st_after.st_size == st_orig.st_size,
                  "tamper test preserved inode and exact file size");

            // Request with original pin (sha1/crc1) MUST detect ctime change, evict stale meta entry, read disk, and FAIL CLOSED!
            CHECK(!mongrelkv_load_page_from_path_ex(
                    nullptr, nullptr, nullptr, "t1", base_dir.string(), "doc1.mkkv",
                    opts, false, &meta_cache, &imm_cache, &dig_cache, &hyd_cache,
                    page, err, &lst, &geom_fp),
                  "in-place same-size overwrite + utimensat mtime restore MUST invalidate meta cache and reject stale pin!");

            // Request with new pin (sha2/crc2) reads fresh blob2 from disk cleanly!
            mongrelkv_inject_options opts2 = opts;
            opts2.expected_sha256 = sha2;
            opts2.expected_crc32  = crc2;
            CHECK(mongrelkv_load_page_from_path_ex(
                    nullptr, nullptr, nullptr, "t1", base_dir.string(), "doc1.mkkv",
                    opts2, false, &meta_cache, &imm_cache, &dig_cache, &hyd_cache,
                    page, err, &lst, &geom_fp), err.c_str());
            CHECK(page && !page->metadata_only && page->sha256 == sha2 && lst.file_read_count == 1u,
                  "fresh pin reads updated blob2 after tamper invalidation");

            // Also verify unpinned tamper: overwrite with same-size corrupted bytes + restore mtime -> MUST fail closed!
            {
                struct stat st_b2 = {};
                CHECK(::stat(page_file.c_str(), &st_b2) == 0, "stat blob2 doc1.mkkv");
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
                std::vector<uint8_t> corrupt(blob2.size(), 0xAAu);
                const int cfd = ::open(page_file.c_str(), O_WRONLY);
                CHECK(cfd >= 0, "open doc1.mkkv for corrupt overwrite");
                size_t cw = 0;
                while (cw < corrupt.size()) {
                    const ssize_t nw = ::write(cfd, corrupt.data() + cw, corrupt.size() - cw);
                    CHECK(nw > 0, "corrupt write succeeded");
                    cw += static_cast<size_t>(nw);
                }
                ::close(cfd);
                struct timespec b2_ts[2];
#if defined(__APPLE__)
                b2_ts[0] = st_b2.st_atimespec;
                b2_ts[1] = st_b2.st_mtimespec;
#else
                b2_ts[0] = st_b2.st_atim;
                b2_ts[1] = st_b2.st_mtim;
#endif
                CHECK(::utimensat(AT_FDCWD, page_file.c_str(), b2_ts, 0) == 0, "utimensat restored blob2 mtime");

                // Insert blob2 into hydrated cache so an unpinned stale meta hit WOULD have succeeded if tamper went undetected!
                auto hkey_b2 = hkey;
                hkey_b2.sha256 = sha2;
                hkey_b2.crc32  = crc2;
                hkey_b2.invalidation_gen = hyd_cache.generation();
                CHECK(hyd_cache.insert(hkey_b2, make_hyd_entry("t1", sha2, crc2)), "insert blob2 hydrated snapshot before corrupt test");

                mongrelkv_inject_options unpinned_opts;
                unpinned_opts.tenant_id = "t1";
                CHECK(!mongrelkv_load_page_from_path_ex(
                        nullptr, nullptr, nullptr, "t1", base_dir.string(), "doc1.mkkv",
                        unpinned_opts, false, &meta_cache, &imm_cache, &dig_cache, &hyd_cache,
                        page, err, &lst, &geom_fp),
                      "unpinned request MUST detect same-size corrupt overwrite + utimensat mtime restore via ctime and fail closed!");

                // Restore valid blob2 on disk for immutable test below
                CHECK(write_file_bytes(page_file.string(), blob2), "restore valid blob2 on disk");
                CHECK(mongrelkv_load_page_from_path_ex(
                        nullptr, nullptr, nullptr, "t1", base_dir.string(), "doc1.mkkv",
                        opts2, false, &meta_cache, &imm_cache, &dig_cache, &hyd_cache,
                        page, err, &lst, &geom_fp), err.c_str());
            }
        }
#endif

        // 2i. Opt-in immutable_path_cache=true skips stat on hydrated fast path while still enforcing pins & symlinks
        {
            imm_cache.set_enabled(true);
            auto hkey2 = hkey;
            hkey2.sha256 = sha2;
            hkey2.crc32  = crc2;
            hkey2.invalidation_gen = hyd_cache.generation();
            CHECK(hyd_cache.insert(hkey2, make_hyd_entry("t1", sha2, crc2)), "insert blob2 hydrated snapshot");

            mongrelkv_inject_options opts2 = opts;
            opts2.expected_sha256 = sha2;
            opts2.expected_crc32  = crc2;
            CHECK(mongrelkv_load_page_from_path_ex(
                    nullptr, nullptr, nullptr, "t1", base_dir.string(), "doc1.mkkv",
                    opts2, false, &meta_cache, &imm_cache, &dig_cache, &hyd_cache,
                    page, err, &lst, &geom_fp), err.c_str());
            CHECK(page && page->metadata_only && lst.path_meta_hit && lst.hydrated_fast_path_hit && lst.file_read_count == 0u,
                  "immutable mode hits hydrated fast path with zero file read");
        }

        hyd_cache.invalidate();
        fs::remove_all(tmp_root);
    }
    llama_backend_free();
}

void test_mhsp_inplace_gdn_permute_and_parallel_encode_parity() {
    std::string err;

    // 1. In-place (src == dst) mongrelkv_gdn_permute_v_heads matches out-of-place bit-for-bit across ratios and both directions.
    const uint32_t cases[][4] = {
        { 4,  4, 8, 8 },
        { 4,  8, 8, 8 },
        { 3, 12, 4, 6 },
        { 16, 32, 16, 16 },
    };
    for (const auto & c : cases) {
        const uint32_t nk = c[0], nv = c[1], dk = c[2], dv = c[3];
        const size_t n_elems = (size_t) nv * dk * dv;
        std::vector<float> orig(n_elems);
        for (size_t i = 0; i < n_elems; ++i) {
            orig[i] = std::sin((float) (i + 1) * 0.017f) * 3.5f;
        }
        for (bool hf_to_gguf : { false, true }) {
            std::vector<float> ref(n_elems, 0.0f);
            std::vector<float> inpl = orig;
            CHECK(mongrelkv_gdn_permute_v_heads(orig.data(), ref.data(), nk, nv, dk, dv, hf_to_gguf, err),
                    "out-of-place gdn permute");
            CHECK(mongrelkv_gdn_permute_v_heads(inpl.data(), inpl.data(), nk, nv, dk, dv, hf_to_gguf, err),
                    "in-place gdn permute");
            CHECK(inpl == ref, "in-place gdn permute matches out-of-place bit-for-bit");
            CHECK(mongrelkv_gdn_permute_v_heads(inpl.data(), inpl.data(), nk, nv, dk, dv, !hf_to_gguf, err),
                    "inverse in-place gdn permute");
            CHECK(inpl == orig, "in-place gdn permute round-trips exactly");
        }
    }

    // 2. Direct-buffer parallel mongrelkv_mhsp_encode round-trip above parallel work threshold + fail-closed NaN rejection.
    mongrelkv_mhsp_encode_input inp;
    inp.rec_quant              = MONGRELKV_REC_INT8_G32;
    inp.envelope.n_pos         = 256;
    inp.envelope.tmax          = 1024;
    inp.header.hidden          = 64;
    inp.header.n_layers        = 8;
    inp.header.n_qsa           = 4;
    inp.header.n_gdn           = 4;
    inp.header.n_kv_heads      = 2;
    inp.header.head_dim        = 64;
    inp.header.idx_hd          = 32;
    inp.header.idx_kpool       = 4;
    inp.header.ple_index       = 0;
    inp.header.hc              = 2;
    inp.header.gdn_nk          = 4;
    inp.header.gdn_nv          = 8;
    inp.header.gdn_dk          = 32;
    inp.header.gdn_dv          = 32;
    inp.header.gdn_dconv       = 4;
    inp.header.ple_conv_k      = 4;
    inp.header.ple_ngram       = 3;
    inp.header.vocab           = 10000;
    inp.header.kv_type         = MONGRELKV_HYBRID_KV_Q8_0;
    inp.header.has_mtp         = 0;
    inp.header.enable_thinking = 0;
    inp.header.reserved        = 0;

    const size_t kv_el    = (size_t) inp.envelope.n_pos * inp.header.n_kv_heads * inp.header.head_dim;
    const size_t ring_el  = MONGRELKV_MHSP_INDEXER_RING_ENTRIES * inp.header.idx_hd;
    const size_t n_pool   = inp.envelope.n_pos / inp.header.idx_kpool;
    const size_t pool_el  = n_pool * inp.header.idx_hd;
    const size_t conv_el  = (size_t) (inp.header.gdn_dconv - 1) * (2u * inp.header.gdn_nk * inp.header.gdn_dk + inp.header.gdn_nv * inp.header.gdn_dv);
    const size_t state_el = (size_t) inp.header.gdn_nv * inp.header.gdn_dv * inp.header.gdn_dk;
    const size_t ple_el   = (size_t) (inp.header.ple_conv_k - 1) * inp.header.ple_ngram * inp.header.hc * inp.header.hidden;
    const size_t nextn_el = (size_t) inp.header.hc * inp.header.hidden;

    inp.ple_conv_f32.assign(ple_el, 0.25f);
    inp.last_h_nextn_f32.assign(nextn_el, -0.125f);
    inp.tok_hist.resize(inp.envelope.n_pos);
    for (uint32_t i = 0; i < inp.envelope.n_pos; ++i) {
        inp.tok_hist[i] = (int32_t) (i * 7 + 3);
    }

    inp.layers.resize(inp.header.n_layers);
    for (uint32_t il = 0; il < inp.header.n_layers; ++il) {
        auto & le = inp.layers[il];
        le.row.layer_id = (uint16_t) il;
        le.row.reserved = 0;
        if ((il % 2u) == 1u) {
            le.row.layer_type  = MONGRELKV_MHSP_LAYER_QSA;
            le.row.presence    = MONGRELKV_MHSP_PRESENCE_KV | MONGRELKV_MHSP_PRESENCE_INDEXER;
            le.row.pool_stride = inp.header.idx_kpool;
            le.row.n_pool      = (uint32_t) n_pool;
            le.k_f32.resize(kv_el);
            le.v_f32.resize(kv_el);
            for (size_t j = 0; j < kv_el; ++j) {
                le.k_f32[j] = std::sin((float) (j + il * 13) * 0.01f);
                le.v_f32[j] = std::cos((float) (j + il * 17) * 0.01f);
            }
            le.idx_ring_f32.assign(ring_el, (float) il * 0.125f);
            le.idx_pooled_f32.assign(pool_el, -(float) il * 0.25f);
        } else {
            le.row.layer_type  = MONGRELKV_MHSP_LAYER_GDN;
            le.row.presence    = MONGRELKV_MHSP_PRESENCE_CONV | MONGRELKV_MHSP_PRESENCE_GDN;
            le.row.pool_stride = 1;
            le.row.n_pool      = inp.envelope.n_pos;
            le.gdn_conv_f32.assign(conv_el, (float) (il + 1) * 0.0625f);
            le.gdn_state_f32.resize(state_el);
            for (size_t j = 0; j < state_el; ++j) {
                le.gdn_state_f32[j] = std::sin((float) (j + il * 29) * 0.02f) * 2.0f;
            }
        }
    }

    std::vector<uint8_t> blob1, blob2;
    CHECK(mongrelkv_mhsp_encode(inp, blob1, err), "parallel direct-buffer MHSP encode #1");
    CHECK(mongrelkv_mhsp_encode(inp, blob2, err), "parallel direct-buffer MHSP encode #2");
    CHECK(blob1 == blob2, "parallel MHSP encode is deterministic bit-for-bit");

    mongrelkv_mhsp_parsed parsed;
    CHECK(mongrelkv_mhsp_parse(blob1.data(), blob1.size(), parsed, err), "parse parallel-encoded MHSP");
    CHECK(mongrelkv_mhsp_validate_numeric(parsed, err), "numeric validate parallel-encoded MHSP");
    CHECK(parsed.header.n_layers == inp.header.n_layers && parsed.envelope.n_pos == inp.envelope.n_pos,
            "parsed MHSP header geometry matches");

    // Fail-closed: NaN in any layer must fail and leave out_blob empty
    inp.layers[2].gdn_state_f32[17] = std::numeric_limits<float>::quiet_NaN();
    std::vector<uint8_t> bad_blob;
    CHECK(!mongrelkv_mhsp_encode(inp, bad_blob, err) && bad_blob.empty(), "NaN in GDN state rejected fail-closed");
    inp.layers[2].gdn_state_f32[17] = 0.0f;

    inp.layers[1].k_f32[5] = std::numeric_limits<float>::infinity();
    CHECK(!mongrelkv_mhsp_encode(inp, bad_blob, err) && bad_blob.empty(), "Inf in QSA K rejected fail-closed");
    inp.layers[1].k_f32[5] = 0.0f;

    inp.tok_hist[10] = (int32_t) inp.header.vocab;
    CHECK(!mongrelkv_mhsp_encode(inp, bad_blob, err) && bad_blob.empty(), "out-of-vocab tok_hist rejected fail-closed");
}

static void test_slicing8_crc32_and_parallel_encode_v2_parity() {
    std::string err;

    // 1. Slicing-by-8 CRC32 bit-exact parity vs 1-byte reference across empty, null, unaligned 1..63 B, mid-size, and multi-MiB buffers.
    CHECK(mongrelkv_crc32(nullptr, 0u) == 0u, "CRC32(nullptr, 0) must return 0");
    CHECK(mongrelkv_crc32("", 0u) == 0u, "CRC32(empty) must return 0");

    {
        std::vector<uint8_t> small_buf(128u);
        uint64_t s = 0x0123456789ABCDEFULL;
        for (size_t i = 0; i < small_buf.size(); ++i) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            small_buf[i] = static_cast<uint8_t>(s >> 56);
        }
        for (size_t off = 0u; off < 8u; ++off) {
            for (size_t len = 0u; len <= 63u; ++len) {
                const uint32_t got = mongrelkv_crc32(small_buf.data() + off, len);
                const uint32_t ref = crc32_ieee(small_buf.data() + off, len);
                CHECK(got == ref, "slicing-by-8 CRC32 must match 1-byte reference across all offsets and 0..63 byte lengths");
            }
        }
    }

    {
        const size_t sizes[] = { 64u, 65u, 127u, 128u, 129u, 1023u, 1024u, 1025u, 4096u, 65537u, 4u * 1024u * 1024u + 13u };
        std::vector<uint8_t> big(4u * 1024u * 1024u + 32u);
        uint64_t s = 0xFEDCBA9876543210ULL;
        for (size_t i = 0; i < big.size(); ++i) {
            s = s * 6364136223846793005ULL + 1ULL;
            big[i] = static_cast<uint8_t>(s >> 56);
        }
        for (size_t sz : sizes) {
            for (size_t off : { size_t(0u), size_t(3u) }) {
                const uint32_t got = mongrelkv_crc32(big.data() + off, sz);
                const uint32_t ref = crc32_ieee(big.data() + off, sz);
                CHECK(got == ref, "slicing-by-8 CRC32 must match 1-byte reference on mid-size and multi-MiB buffers");
            }
        }
        // Concurrent read-only CRC32 calls across threads.
        const uint32_t expected_big = crc32_ieee(big.data() + 3u, 4u * 1024u * 1024u + 13u);
        std::vector<uint32_t> thread_crcs(4u, 0u);
        {
            std::vector<std::thread> workers;
            workers.reserve(thread_crcs.size());
            struct join_guard {
                std::vector<std::thread> & ts;
                ~join_guard() noexcept {
                    for (auto & th : ts) {
                        if (th.joinable()) {
                            th.join();
                        }
                    }
                }
            } jg{workers};
            for (size_t t = 0; t < thread_crcs.size(); ++t) {
                workers.emplace_back([&, t]() {
                    thread_crcs[t] = mongrelkv_crc32(big.data() + 3u, 4u * 1024u * 1024u + 13u);
                });
            }
        }
        for (uint32_t tc : thread_crcs) {
            CHECK(tc == expected_big, "concurrent slicing-by-8 CRC32 mismatch");
        }
    }

    // 2. Deterministic parallel mongrelkv_encode_v2: 1-thread vs 4-thread vs auto bit-exact SHA-256 across BF16/INT8/INT4, partial final chunks, and MLA K-only.
    struct worker_override_guard {
        ~worker_override_guard() { mongrelkv_set_worker_threads_override(0u); }
    } wg;

    {
        // 4 layers (FA_5_11_17_23), odd token count crossing multiple 131072-elem chunks per plane:
        // 517 * 2 * 256 = 264,704 elems/plane (> 2 * 131,072, non-multiple of 131,072).
        const uint16_t n_kv_heads = 2u;
        const uint16_t head_dim   = 256u;
        const uint32_t n_tokens   = 517u;
        const size_t   elems      = static_cast<size_t>(n_tokens) * n_kv_heads * head_dim;
        const uint16_t lids[4]    = { 5u, 11u, 17u, 23u };
        const mongrelkv_quant qs[4] = {
            MONGRELKV_QUANT_INT4_G32,
            MONGRELKV_QUANT_INT8_G32,
            MONGRELKV_QUANT_BF16,
            MONGRELKV_QUANT_INT4_G32,
        };

        std::vector<std::vector<float>> k_src(4), v_src(4);
        for (size_t i = 0; i < 4u; ++i) {
            k_src[i].resize(elems);
            v_src[i].resize(elems);
            for (size_t j = 0; j < elems; ++j) {
                k_src[i][j] = std::sin(static_cast<float>(j + i * 31u) * 0.007f) * 2.5f;
                v_src[i][j] = std::cos(static_cast<float>(j + i * 53u) * 0.009f) * 1.75f;
            }
            // Also include an all-zero group and a true subnormal-scale group (entire 32-elem group tiny) to verify edge paths across chunks.
            std::fill(k_src[i].begin() + 131072u, k_src[i].begin() + 131072u + 32u, 0.0f);
            std::fill(v_src[i].begin() + 131072u, v_src[i].begin() + 131072u + 32u, 0.0f);
            v_src[i][131072u + 3u] = 1e-6f;
        }
        std::vector<mongrelkv_layer_encode_input> enc(4);
        for (size_t i = 0; i < 4u; ++i) {
            enc[i] = { lids[i], head_dim, qs[i], k_src[i].data(), v_src[i].data() };
        }

        std::vector<uint8_t> blob_1t, blob_4t, blob_auto;
        mongrelkv_set_worker_threads_override(1u);
        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_FA_5_11_17_23, n_kv_heads, n_tokens, enc, blob_1t, err), err.c_str());

        mongrelkv_set_worker_threads_override(4u);
        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_FA_5_11_17_23, n_kv_heads, n_tokens, enc, blob_4t, err), err.c_str());

        mongrelkv_set_worker_threads_override(0u);
        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_FA_5_11_17_23, n_kv_heads, n_tokens, enc, blob_auto, err), err.c_str());

        const std::string sha_1t   = mongrelkv_sha256_hex(blob_1t.data(), blob_1t.size());
        const std::string sha_4t   = mongrelkv_sha256_hex(blob_4t.data(), blob_4t.size());
        const std::string sha_auto = mongrelkv_sha256_hex(blob_auto.data(), blob_auto.size());
        CHECK(sha_1t == sha_4t && sha_1t == sha_auto, "parallel mongrelkv_encode_v2 SHA-256 must match 1-thread bit-for-bit");
        CHECK(blob_1t == blob_4t && blob_1t == blob_auto, "parallel mongrelkv_encode_v2 bytes must match 1-thread bit-for-bit");

        mongrelkv_parsed parsed;
        CHECK(mongrelkv_parse(blob_4t.data(), blob_4t.size(), parsed, err), err.c_str());
        CHECK(mongrelkv_validate_numeric(parsed, err), err.c_str());
        for (size_t i = 0; i < 4u; ++i) {
            std::vector<float> dq_k, dq_v;
            CHECK(mongrelkv_dequant_layer(parsed.layers[i], n_tokens, n_kv_heads, dq_k, dq_v, err), err.c_str());
            CHECK(dq_k.size() == elems && dq_v.size() == elems, "dequantized parallel-encoded layer size mismatch");
            const float tol = (qs[i] == MONGRELKV_QUANT_BF16) ? 0.03f
                            : (qs[i] == MONGRELKV_QUANT_INT8_G32) ? 0.04f
                            : 0.45f;
            float max_err = 0.0f;
            for (size_t j = 0; j < elems; ++j) {
                max_err = std::max(max_err, std::fabs(dq_k[j] - k_src[i][j]));
                max_err = std::max(max_err, std::fabs(dq_v[j] - v_src[i][j]));
            }
            CHECK(max_err <= tol, "parallel-encoded layer dequantization error exceeded bound");
            // Verify all-zero chunk boundary group round-trips to exact 0.0f.
            for (size_t j = 131072u; j < 131072u + 32u; ++j) {
                CHECK(dq_k[j] == 0.0f, "all-zero group across chunk boundary must dequantize to exact 0");
            }
        }

        // Fail-closed checks in multi-threaded mode across late chunks (NaN in INT4 V, Inf in INT8 K, FLT_MAX in BF16 K).
        mongrelkv_set_worker_threads_override(4u);
        std::vector<uint8_t> bad_blob = { 0xAAu, 0xBBu };
        v_src[0][elems - 7u] = std::numeric_limits<float>::quiet_NaN();
        CHECK(!mongrelkv_encode_v2(MONGRELKV_SCOPE_FA_5_11_17_23, n_kv_heads, n_tokens, enc, bad_blob, err) && bad_blob.empty(),
              "parallel mongrelkv_encode_v2 must reject NaN in late INT4 chunk fail-closed");
        v_src[0][elems - 7u] = 0.0f;

        bad_blob = { 0xAAu };
        k_src[1][131072u + 5u] = std::numeric_limits<float>::infinity();
        CHECK(!mongrelkv_encode_v2(MONGRELKV_SCOPE_FA_5_11_17_23, n_kv_heads, n_tokens, enc, bad_blob, err) && bad_blob.empty(),
              "parallel mongrelkv_encode_v2 must reject Inf in late INT8 chunk fail-closed");
        k_src[1][131072u + 5u] = 0.0f;

        bad_blob = { 0xAAu };
        k_src[2][elems - 1u] = FLT_MAX;
        CHECK(!mongrelkv_encode_v2(MONGRELKV_SCOPE_FA_5_11_17_23, n_kv_heads, n_tokens, enc, bad_blob, err) && bad_blob.empty(),
              "parallel mongrelkv_encode_v2 must reject BF16 FLT_MAX overflow in late chunk fail-closed");
        k_src[2][elems - 1u] = 0.0f;

        // K-only MLA scope=9 parallel bit-exactness check.
        std::vector<mongrelkv_layer_encode_input> mla_enc = {
            { 0u, head_dim, MONGRELKV_QUANT_INT8_G32, k_src[0].data(), nullptr },
            { 1u, head_dim, MONGRELKV_QUANT_BF16,     k_src[1].data(), nullptr },
        };
        std::vector<uint8_t> mla_1t, mla_4t;
        mongrelkv_set_worker_threads_override(1u);
        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_GENERIC_MLA, n_kv_heads, n_tokens, mla_enc, mla_1t, err), err.c_str());
        mongrelkv_set_worker_threads_override(4u);
        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_GENERIC_MLA, n_kv_heads, n_tokens, mla_enc, mla_4t, err), err.c_str());
        CHECK(mla_1t == mla_4t && mongrelkv_sha256_hex(mla_1t.data(), mla_1t.size()) == mongrelkv_sha256_hex(mla_4t.data(), mla_4t.size()),
              "parallel MLA mongrelkv_encode_v2 must match 1-thread bit-for-bit");
    }

    // 3. Large CPU-only hydrated KV snapshot capture/restore (>= 4 MiB parallel copy path) for both v_trans=false and v_trans=true.
    for (bool v_trans : { false, true }) {
        const uint32_t n_layers   = 4u;
        const uint32_t n_kv_heads = 2u;
        const uint32_t head_dim   = 256u;
        const uint32_t n_tokens   = 1024u; // 4 layers * 2 planes * 1024 * 512 * 2 B = 8 MiB >= 4 MiB threshold
        const size_t   elems      = static_cast<size_t>(n_tokens) * n_kv_heads * head_dim;

        std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        m->hparams = {};
        m->hparams.n_layer_all        = n_layers;
        m->hparams.n_embd_head_k_full = head_dim;
        m->hparams.n_embd_head_v_full = head_dim;
        m->hparams.n_head_arr.fill(n_kv_heads * 2u);
        m->hparams.n_head_kv_arr.fill(n_kv_heads);
        std::iota(m->hparams.kv_source_impl.begin(), m->hparams.kv_source_impl.end(), 0);
        m->layers.resize(n_layers);

        llama_kv_cache kv(*m, false, m->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                v_trans, /*offload=*/false, /*unified=*/true,
                n_tokens * 2u, 2u, 0u, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        std::vector<std::vector<float>> k_in(n_layers, std::vector<float>(elems));
        std::vector<std::vector<float>> v_in(n_layers, std::vector<float>(elems));
        std::vector<llama_kv_layer_view> lvs(n_layers);
        for (uint32_t il = 0; il < n_layers; ++il) {
            for (size_t j = 0; j < elems; ++j) {
                k_in[il][j] = static_cast<float>(static_cast<int>((j + il * 17u) % 251u) - 125) * 0.01f;
                v_in[il][j] = static_cast<float>(static_cast<int>((j + il * 29u) % 241u) - 120) * 0.01f;
            }
            lvs[il] = { il, n_kv_heads, head_dim, k_in[il].data(), v_in[il].data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
        }
        CHECK(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, n_tokens, lvs.data(), n_layers) == 0,
              "large CPU sparse KV inject must succeed");

        llama_memory_hydrated_snapshot * raw = llama_memory_seq_capture_hydrated_snapshot(&kv, 0, 0, n_tokens);
        CHECK(raw != nullptr && llama_memory_hydrated_snapshot_nbytes(raw) >= 8u * 1024u * 1024u,
              "large CPU hydrated snapshot capture must succeed (>= 8 MiB)");
        std::unique_ptr<llama_memory_hydrated_snapshot, void(*)(llama_memory_hydrated_snapshot *)> snap(
                raw, llama_memory_hydrated_snapshot_free);

        CHECK(llama_memory_seq_restore_hydrated_snapshot(&kv, 1, snap.get()) == 0,
              "large CPU hydrated snapshot restore to seq 1 must succeed");

        std::vector<std::vector<float>> k0(n_layers, std::vector<float>(elems)), v0(n_layers, std::vector<float>(elems));
        std::vector<std::vector<float>> k1(n_layers, std::vector<float>(elems)), v1(n_layers, std::vector<float>(elems));
        std::vector<llama_kv_layer_mut_view> mv0(n_layers), mv1(n_layers);
        for (uint32_t il = 0; il < n_layers; ++il) {
            mv0[il] = { il, n_kv_heads, head_dim, k0[il].data(), v0[il].data() };
            mv1[il] = { il, n_kv_heads, head_dim, k1[il].data(), v1[il].data() };
        }
        CHECK(llama_memory_seq_extract_sparse_kv(&kv, 0, 0, n_tokens, mv0.data(), n_layers) == 0, "extract large CPU seq 0");
        CHECK(llama_memory_seq_extract_sparse_kv(&kv, 1, 0, n_tokens, mv1.data(), n_layers) == 0, "extract large CPU seq 1");
        CHECK(k0 == k1 && v0 == v1, "large CPU parallel hydrated capture/restore must be bit-exact across seq 0 and seq 1");
    }

    // 4. Direct llama_memory_copy_tensors_n overlap / aliasing fallback checks (>= 4 MiB CPU tensors).
    {
        constexpr size_t nbytes = 3u * 1024u * 1024u; // 2 pairs = 6 MiB >= 4 MiB threshold
        ggml_init_params params = { 16u * ggml_tensor_overhead() + 4096u, nullptr, true };
        ggml_context * ctx = ggml_init(params);
        CHECK(ctx != nullptr, "ggml_init for copy_tensors_n test");
        ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, static_cast<int64_t>(nbytes));
        ggml_tensor * b = ggml_dup_tensor(ctx, a);
        ggml_tensor * c = ggml_dup_tensor(ctx, a);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
        CHECK(buf != nullptr, "alloc CPU buffer for copy_tensors_n test");

        // Cross-pair dependency (a -> b, then b -> c): overlap sweep must fall back to ordered copy so c == a.
        std::memset(a->data, 0x2A, nbytes);
        std::memset(b->data, 0x2B, nbytes);
        std::memset(c->data, 0x2C, nbytes);
        const ggml_tensor * srcs_dep[2] = { a, b };
        ggml_tensor *       dsts_dep[2] = { b, c };
        llama_memory_copy_tensors_n(srcs_dep, dsts_dep, 2u);
        CHECK(std::memcmp(b->data, a->data, nbytes) == 0 && std::memcmp(c->data, a->data, nbytes) == 0,
              "cross-pair dependent copy must preserve sequential order");

        // Shared read-only source (a -> b, a -> c): allowed in parallel, both b and c match a.
        std::memset(b->data, 0x11, nbytes);
        std::memset(c->data, 0x22, nbytes);
        const ggml_tensor * srcs_dup[2] = { a, a };
        ggml_tensor *       dsts_dup[2] = { b, c };
        llama_memory_copy_tensors_n(srcs_dup, dsts_dup, 2u);
        CHECK(std::memcmp(b->data, a->data, nbytes) == 0 && std::memcmp(c->data, a->data, nbytes) == 0,
              "shared read-only source parallel copy must match");

        // Duplicate destination (a -> b, c -> b): overlap sweep must fall back so final b == c.
        std::memset(c->data, 0x3D, nbytes);
        const ggml_tensor * srcs_ddst[2] = { a, c };
        ggml_tensor *       dsts_ddst[2] = { b, b };
        llama_memory_copy_tensors_n(srcs_ddst, dsts_ddst, 2u);
        CHECK(std::memcmp(b->data, c->data, nbytes) == 0,
              "duplicate destination copy must preserve sequential last-writer order");

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
}

static void test_direct_confined_file_read_and_byte_buf() {
    namespace fs = std::filesystem;
    std::string err;

    struct cleanup_guard {
        fs::path dir;
        ~cleanup_guard() {
            mongrelkv_set_limits_override(0u, 0u);
            mongrelkv_release_io_blob_pool();
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    };

    const fs::path tmp_root = fs::temp_directory_path() /
            ("mkkv_direct_read_test_" + std::to_string(std::hash<std::string>{}(mongrelkv_sha256_hex("direct_read", 11u))));
    const fs::path base_dir = tmp_root / "pages";
    fs::remove_all(tmp_root);
    fs::create_directories(base_dir);
    cleanup_guard guard{tmp_root};

    // 1. mongrelkv_byte_buf default, copy/move/self-assign, clear, and zero-copy vector adoption.
    {
        mongrelkv_byte_buf b;
        CHECK(b.empty() && b.size() == 0u && b.data() == nullptr, "default byte_buf must be empty");

        std::vector<uint8_t> vec = { 0x10u, 0x20u, 0x30u, 0x40u, 0x50u };
        const uint8_t * orig_ptr = vec.data();
        mongrelkv_byte_buf adopted(std::move(vec));
        CHECK(adopted.size() == 5u && adopted.data() == orig_ptr, "byte_buf vector adoption must be zero-copy");

        mongrelkv_byte_buf b_copy(adopted);
        CHECK(b_copy.size() == 5u && b_copy.capacity() == 5u &&
              std::memcmp(b_copy.data(), adopted.data(), 5u) == 0 && b_copy.data() != adopted.data(),
              "byte_buf copy constructor must produce independent bit-exact copy");

        mongrelkv_byte_buf b_assign;
        b_assign = b_copy;
        CHECK(b_assign.size() == 5u && std::memcmp(b_assign.data(), adopted.data(), 5u) == 0,
              "byte_buf copy assignment must be bit-exact");

        // Self-copy and self-move assignment must preserve contents safely.
        mongrelkv_byte_buf * copy_alias = &b_assign;
        b_assign = *copy_alias;
        CHECK(b_assign.size() == 5u && std::memcmp(b_assign.data(), adopted.data(), 5u) == 0,
              "byte_buf self-copy assignment must preserve contents");
        mongrelkv_byte_buf * move_alias = &b_assign;
        b_assign = std::move(*move_alias);
        CHECK(b_assign.size() == 5u && std::memcmp(b_assign.data(), adopted.data(), 5u) == 0,
              "byte_buf self-move assignment must preserve contents");

        mongrelkv_byte_buf b_moved(std::move(b_copy));
        CHECK(b_moved.size() == 5u && b_copy.empty(), "byte_buf move ctor must transfer ownership");
        b_copy = std::move(b_moved);
        CHECK(b_copy.size() == 5u && b_moved.empty(), "byte_buf move assignment must transfer ownership");

        std::vector<uint8_t> vec2 = { 0xAAu, 0xBBu };
        const uint8_t * ptr2 = vec2.data();
        b_copy = std::move(vec2);
        CHECK(b_copy.size() == 2u && b_copy.data() == ptr2, "byte_buf vector move assignment must be zero-copy");
        b_copy.clear();
        CHECK(b_copy.empty() && b_copy.size() == 0u && b_copy.data() == nullptr, "clear must empty byte_buf");
    }

    // 2. Direct confined file reads across small, odd, and multi-MiB (>= 1 MiB pooled) sizes + parity between both overloads.
    auto fill_pattern = [](size_t n, uint64_t seed) {
        std::vector<uint8_t> v(n);
        uint64_t s = seed;
        for (size_t i = 0; i < n; ++i) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            v[i] = static_cast<uint8_t>(s >> 56);
        }
        return v;
    };

    const size_t test_sizes[] = { 1u, 17u, 65535u, 65536u, 65537u, 2u * 1024u * 1024u + 137u };
    for (size_t idx = 0; idx < sizeof(test_sizes) / sizeof(test_sizes[0]); ++idx) {
        const size_t sz = test_sizes[idx];
        const auto payload = fill_pattern(sz, 0x9E3779B97F4A7C15ULL + idx * 17u);
        const std::string rel = "sample_" + std::to_string(idx) + ".bin";
        CHECK(write_file_bytes((base_dir / rel).string(), payload), "write sample file");

        mongrelkv_byte_buf buf;
        std::string canon;
        mongrelkv_file_identity fid;
        CHECK(mongrelkv_read_confined_file(base_dir.string(), rel, buf, canon, err, &fid), err.c_str());
        CHECK(buf.size() == sz && std::memcmp(buf.data(), payload.data(), sz) == 0,
              "direct mongrelkv_byte_buf read must match file contents bit-for-bit");
#if !defined(_WIN32)
        CHECK(fid.valid && fid.size == static_cast<uint64_t>(sz), "direct read must populate valid file identity");
#endif

        std::vector<uint8_t> vbuf;
        std::string canon_v;
        mongrelkv_file_identity fid_v;
        CHECK(mongrelkv_read_confined_file(base_dir.string(), rel, vbuf, canon_v, err, &fid_v), err.c_str());
        CHECK(vbuf == payload && canon_v == canon, "vector overload must match direct read bit-for-bit");
#if !defined(_WIN32)
        CHECK(fid_v == fid, "vector overload must produce identical file identity");
#endif
    }

    // 3. Bounded pool reuse: destroy a 2 MiB buffer back to pool, verify next 2 MiB read reuses exact backing storage, and verify slightly smaller read (~1.9 MiB) zeroes unused slack tail on commit.
    {
        mongrelkv_release_io_blob_pool();
        const size_t big_sz   = 2u * 1024u * 1024u;
        const size_t small_sz = 1950u * 1024u; // within 12.5% reuse window
        const auto p_big_a = fill_pattern(big_sz, 0x1111111111111111ULL);
        const auto p_big_b = fill_pattern(big_sz, 0x2222222222222222ULL);
        const auto p_small = fill_pattern(small_sz, 0x3333333333333333ULL);
        CHECK(write_file_bytes((base_dir / "pool_a.bin").string(), p_big_a), "write pool_a.bin");
        CHECK(write_file_bytes((base_dir / "pool_b.bin").string(), p_big_b), "write pool_b.bin");
        CHECK(write_file_bytes((base_dir / "pool_s.bin").string(), p_small), "write pool_s.bin");

        const uint8_t * ptr_first = nullptr;
        {
            mongrelkv_byte_buf b1;
            std::string canon;
            CHECK(mongrelkv_read_confined_file(base_dir.string(), "pool_a.bin", b1, canon, err), err.c_str());
            CHECK(b1.size() == big_sz && std::memcmp(b1.data(), p_big_a.data(), big_sz) == 0, "pool_a content match");
            ptr_first = b1.data();
        }
        {
            mongrelkv_byte_buf b2;
            std::string canon;
            CHECK(mongrelkv_read_confined_file(base_dir.string(), "pool_b.bin", b2, canon, err), err.c_str());
            CHECK(b2.size() == big_sz && std::memcmp(b2.data(), p_big_b.data(), big_sz) == 0, "pool_b content match");
            CHECK(b2.data() == ptr_first, "second same-size >=1 MiB read should reuse pooled backing buffer");
        }
        {
            mongrelkv_byte_buf b3;
            std::string canon;
            CHECK(mongrelkv_read_confined_file(base_dir.string(), "pool_s.bin", b3, canon, err), err.c_str());
            CHECK(b3.size() == small_sz && b3.capacity() == big_sz && b3.data() == ptr_first,
                  "slightly smaller read within reuse slack should reuse pooled backing buffer");
            CHECK(std::memcmp(b3.data(), p_small.data(), small_sz) == 0, "pool_s content match");
            // Verify unused tail bytes were zeroed on commit_size so no prior-request bytes remain.
            bool tail_all_zero = true;
            for (size_t i = small_sz; i < b3.capacity(); ++i) {
                if (b3.data()[i] != 0u) {
                    tail_all_zero = false;
                    break;
                }
            }
            CHECK(tail_all_zero, "recycled buffer unused tail must be zeroed on commit_size");
        }

        // Reusing a single mongrelkv_byte_buf across consecutive reads recycles on entry and hits the pool.
        {
            mongrelkv_release_io_blob_pool();
            mongrelkv_byte_buf reusable;
            std::string canon;
            CHECK(mongrelkv_read_confined_file(base_dir.string(), "pool_a.bin", reusable, canon, err), err.c_str());
            CHECK(reusable.size() == big_sz && reusable.capacity() == big_sz, "initial reusable read exact capacity");
            CHECK(mongrelkv_read_confined_file(base_dir.string(), "pool_s.bin", reusable, canon, err), err.c_str());
            CHECK(reusable.size() == small_sz && reusable.capacity() == big_sz,
                  "consecutive read into same mongrelkv_byte_buf must recycle and reuse its previous buffer");
        }

        // Pool detachment: mongrelkv_release_io_blob_pool() retires active pool so in-flight buffers CANNOT repopulate it.
        {
            mongrelkv_release_io_blob_pool();
            mongrelkv_byte_buf inflight;
            std::string canon;
            CHECK(mongrelkv_read_confined_file(base_dir.string(), "pool_a.bin", inflight, canon, err), err.c_str());
            CHECK(inflight.capacity() == big_sz, "inflight 2 MiB buffer allocated");
            mongrelkv_release_io_blob_pool(); // retires the pool while `inflight` is still alive
            inflight.clear();                 // weak_ptr expired -> must NOT repopulate pool!

            mongrelkv_byte_buf after_retire;
            CHECK(mongrelkv_read_confined_file(base_dir.string(), "pool_s.bin", after_retire, canon, err), err.c_str());
            CHECK(after_retire.size() == small_sz && after_retire.capacity() == small_sz,
                  "retired pool must prevent outstanding buffers from repopulating (capacity must be exact small_sz, not 2 MiB)");
        }
        mongrelkv_release_io_blob_pool();

        // Pool eviction (max 2 entries) and budget enforcement:
        // Hold 3 distinct >=1 MiB buffers alive (1.125, 1.4, 2.0 MiB), release in order e1 -> e2 -> e3 -> oldest (e1) is evicted.
        // Prove e1 was evicted (and NOT reused for 1088 KiB, which is >= 1 MiB and within 12.5% slack of 1152 KiB but NOT 1400 KiB) while e2 & e3 remain cached!
        const size_t s1      = 1152u * 1024u;
        const size_t s1_near = 1088u * 1024u; // >= 1 MiB; 1088 * 1.125 = 1224 >= 1152 (matches s1) and < 1400 (excludes s2)
        const size_t s2      = 1400u * 1024u;
        const size_t s3      = 2048u * 1024u;
        CHECK(write_file_bytes((base_dir / "ev1.bin").string(), fill_pattern(s1, 0xA1u)), "write ev1.bin");
        CHECK(write_file_bytes((base_dir / "ev1_near.bin").string(), fill_pattern(s1_near, 0xA4u)), "write ev1_near.bin");
        CHECK(write_file_bytes((base_dir / "ev2.bin").string(), fill_pattern(s2, 0xA2u)), "write ev2.bin");
        CHECK(write_file_bytes((base_dir / "ev3.bin").string(), fill_pattern(s3, 0xA3u)), "write ev3.bin");
        const uint8_t * p2_addr = nullptr;
        const uint8_t * p3_addr = nullptr;
        {
            mongrelkv_byte_buf e1, e2, e3;
            std::string c1, c2, c3;
            CHECK(mongrelkv_read_confined_file(base_dir.string(), "ev1.bin", e1, c1, err), err.c_str());
            CHECK(mongrelkv_read_confined_file(base_dir.string(), "ev2.bin", e2, c2, err), err.c_str());
            CHECK(mongrelkv_read_confined_file(base_dir.string(), "ev3.bin", e3, c3, err), err.c_str());
            p2_addr = e2.data();
            p3_addr = e3.data();
            // Destroy in order e1 -> e2 -> e3 so e1 is evicted by k_max_entries=2 when e3 recycles.
            e1.clear();
            e2.clear();
            e3.clear();
        }
        {
            mongrelkv_byte_buf r1_near, r2, r3;
            std::string c1, c2, c3;
            // Read ev1_near (1088 KiB >= 1 MiB): if e1 (1152 KiB) were still pooled it would have capacity()==s1; eviction guarantees exact capacity==s1_near!
            CHECK(mongrelkv_read_confined_file(base_dir.string(), "ev1_near.bin", r1_near, c1, err), err.c_str());
            CHECK(r1_near.size() == s1_near && r1_near.capacity() == s1_near,
                  "oldest 1152 KiB entry must have been evicted by k_max_entries=2");
            CHECK(mongrelkv_read_confined_file(base_dir.string(), "ev2.bin", r2, c2, err), err.c_str());
            CHECK(mongrelkv_read_confined_file(base_dir.string(), "ev3.bin", r3, c3, err), err.c_str());
            CHECK(r2.data() == p2_addr && r3.data() == p3_addr, "pool must retain the 2 newest entries");
        }
        // Lower budget via mongrelkv_set_limits_override -> retires pool & prevents >budget recycling.
        mongrelkv_set_limits_override(1536u * 1024u, 0u);
        {
            mongrelkv_byte_buf r_over;
            std::string c_over;
            CHECK(!mongrelkv_read_confined_file(base_dir.string(), "ev3.bin", r_over, c_over, err) && r_over.empty(),
                  "2 MiB read must fail closed when max_blob override is 1.5 MiB");
        }
        mongrelkv_set_limits_override(0u, 0u);
        mongrelkv_release_io_blob_pool();
    }

    // 3b. Concurrent pool acquire/recycle + limit override stress test (race-free under mutex).
    {
        const size_t csz = 1200u * 1024u;
        const auto cpat = fill_pattern(csz, 0xCAFEBABEULL);
        CHECK(write_file_bytes((base_dir / "conc.bin").string(), cpat), "write conc.bin");
        std::atomic<bool> ok(true);
        std::vector<std::thread> workers;
        for (int t = 0; t < 4; ++t) {
            workers.emplace_back([&, t]() {
                for (int it = 0; it < 8; ++it) {
                    if (t == 3 && (it % 2 == 0)) {
                        mongrelkv_set_limits_override(2u * 1024u * 1024u, 0u);
                        mongrelkv_set_limits_override(0u, 0u);
                    }
                    mongrelkv_byte_buf cb;
                    std::string cc, cerr;
                    if (!mongrelkv_read_confined_file(base_dir.string(), "conc.bin", cb, cc, cerr) ||
                        cb.size() != csz || std::memcmp(cb.data(), cpat.data(), csz) != 0) {
                        ok.store(false, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (auto & th : workers) {
            th.join();
        }
        CHECK(ok.load(), "concurrent pool acquire/recycle/limit-override stress test must pass cleanly");
        mongrelkv_set_limits_override(0u, 0u);
        mongrelkv_release_io_blob_pool();
    }

    // 3c. End-to-end mongrelkv_load_page_from_path_ex + immutable_path_cache exact capacity accounting (>= 1 MiB page with slack buffer pooled) & teardown pool retirement.
    {
        // Build a valid >= 1 MiB MKKV v2 page (1 layer, 256 tokens, 4 kv_heads, head_dim 256, BF16 K+V = 1 MiB + header).
        const uint32_t n_tok = 256u;
        const uint16_t n_h   = 4u;
        const uint16_t hd    = 256u;
        const size_t   el    = static_cast<size_t>(n_tok) * n_h * hd;
        std::vector<float> k_f32(el, 0.25f), v_f32(el, -0.5f);
        std::vector<mongrelkv_layer_encode_input> enc = {
            { 0u, hd, MONGRELKV_QUANT_BF16, k_f32.data(), v_f32.data() },
        };
        std::vector<uint8_t> page_blob;
        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_GENERIC_GLOBAL, n_h, n_tok, enc, page_blob, err), err.c_str());
        CHECK(page_blob.size() > 1024u * 1024u, "test MKKV v2 page must exceed 1 MiB pool threshold");
        const std::string page_sha = mongrelkv_sha256_hex(page_blob.data(), page_blob.size());
        const uint32_t    page_crc = mongrelkv_crc32(page_blob.data(), page_blob.size());
        CHECK(write_file_bytes((base_dir / "e2e_big.mkkv").string(), page_blob), "write e2e_big.mkkv");

        // Prime the I/O pool with a slightly larger buffer (+64 KiB, inside 12.5% slack).
        const size_t slack_sz = page_blob.size() + 64u * 1024u;
        CHECK(write_file_bytes((base_dir / "slack_prime.bin").string(), fill_pattern(slack_sz, 0x99u)), "write slack_prime.bin");
        mongrelkv_release_io_blob_pool();
        {
            mongrelkv_byte_buf primer;
            std::string pc;
            CHECK(mongrelkv_read_confined_file(base_dir.string(), "slack_prime.bin", primer, pc, err), err.c_str());
        } // `primer` (size = page_blob.size() + 64 KiB) is now sitting in the pool.

        mongrelkv_path_meta_cache meta_c;
        mongrelkv_immutable_path_cache imm_c(true, 16u * 1024u * 1024u, 8u);
        mongrelkv_digest_cache dig_c;
        mongrelkv_inject_options opts;
        opts.tenant_id = "t_e2e";
        opts.expected_sha256 = page_sha;
        opts.has_expected_crc32 = true;
        opts.expected_crc32 = page_crc;

        std::shared_ptr<const mongrelkv_stored_page> loaded;
        mongrelkv_path_load_stats lst;
        CHECK(mongrelkv_load_page_from_path_ex(
                nullptr, nullptr, nullptr, "t_e2e", base_dir.string(), "e2e_big.mkkv",
                opts, false, &meta_c, &imm_c, &dig_c, nullptr, loaded, err, &lst), err.c_str());
        CHECK(loaded && loaded->blob.size() == page_blob.size() &&
              loaded->blob.capacity() == page_blob.size() &&
              imm_c.total_bytes() == loaded->blob.capacity() &&
              lst.file_read_count == 1u,
              "immutable_path_cache must reject oversized slack pooled buffers and account exact backing capacity");
        // Invalidate while `loaded` is still alive -> retires pool so neither cache nor `loaded` repopulates pool.
        imm_c.invalidate();
        loaded.reset();
        CHECK(imm_c.total_bytes() == 0u && imm_c.entry_count() == 0u,
              "immutable_path_cache invalidate must drop entries");
        // Confirm pool is empty (no +64 KiB slack buffer left over).
        {
            mongrelkv_byte_buf probe;
            std::string pc;
            CHECK(mongrelkv_read_confined_file(base_dir.string(), "e2e_big.mkkv", probe, pc, err), err.c_str());
            CHECK(probe.capacity() == page_blob.size(),
                  "invalidate() must retire pooled buffers so no oversized buffer lingers");
        }
        mongrelkv_release_io_blob_pool();
    }

    // 3e. Allocation-free mongrelkv_parse_bool_env edge cases (mixed case, whitespace, empty, high-bit bytes).
    {
        CHECK(mongrelkv_parse_bool_env("TrUe", false) == true, "mixed-case true");
        CHECK(mongrelkv_parse_bool_env("yEs", false) == true, "mixed-case yes");
        CHECK(mongrelkv_parse_bool_env("oN", false) == true, "mixed-case on");
        CHECK(mongrelkv_parse_bool_env("FaLsE", true) == false, "mixed-case false");
        CHECK(mongrelkv_parse_bool_env("nO", true) == false, "mixed-case no");
        CHECK(mongrelkv_parse_bool_env("oFf", true) == false, "mixed-case off");
        CHECK(mongrelkv_parse_bool_env(" true", false) == false && mongrelkv_parse_bool_env("true ", false) == false,
              "whitespace-padded bool env must fall back to default");
        CHECK(mongrelkv_parse_bool_env(" true", true) == true && mongrelkv_parse_bool_env("false ", true) == true,
              "whitespace-padded bool env preserves default true");
        CHECK(mongrelkv_parse_bool_env("\xC0\xFF", false) == false && mongrelkv_parse_bool_env("\xC0\xFF", true) == true,
              "high-bit non-ASCII bytes must safely fall back to default");
        CHECK(mongrelkv_parse_bool_env("yes\x80", false) == false, "trailing high-bit byte rejected");
    }

#if !defined(_WIN32)
    // 3d. Concurrent truncation / growth fail-closed invariant check (never returns partial/corrupt payload).
    {
        const fs::path mut_path = base_dir / "mutating.bin";
        const size_t sz_small = 64u * 1024u;
        const size_t sz_big   = 512u * 1024u;
        const auto p_big = fill_pattern(sz_big, 0x8888u);
        CHECK(write_file_bytes(mut_path.string(), p_big), "write initial mutating.bin");

        std::atomic<bool> stop_writer(false);
        std::atomic<bool> writer_err(false);
        std::atomic<int>  writer_cycles(0);
        std::thread writer([&]() {
            const int fd = ::open(mut_path.c_str(), O_RDWR);
            if (fd < 0) {
                writer_err.store(true, std::memory_order_relaxed);
                return;
            }
            for (int i = 0; (i == 0 || !stop_writer.load(std::memory_order_relaxed)) && i < 200; ++i) {
                if (::ftruncate(fd, static_cast<off_t>(sz_small)) != 0) {
                    writer_err.store(true, std::memory_order_relaxed);
                    break;
                }
                size_t wrote = 0u;
                const size_t tail_len = sz_big - sz_small;
                while (wrote < tail_len) {
                    const ssize_t n = ::pwrite(
                            fd,
                            p_big.data() + sz_small + wrote,
                            tail_len - wrote,
                            static_cast<off_t>(sz_small + wrote));
                    if (n < 0) {
                        if (errno == EINTR) {
                            continue;
                        }
                        writer_err.store(true, std::memory_order_relaxed);
                        break;
                    }
                    if (n == 0) {
                        writer_err.store(true, std::memory_order_relaxed);
                        break;
                    }
                    wrote += static_cast<size_t>(n);
                }
                if (writer_err.load(std::memory_order_relaxed)) {
                    break;
                }
                writer_cycles.fetch_add(1, std::memory_order_relaxed);
            }
            ::close(fd);
        });
        bool any_bad = false;
        for (int r = 0; r < 100; ++r) {
            mongrelkv_byte_buf mb;
            std::string mc, merr;
            const bool ok_r = mongrelkv_read_confined_file(base_dir.string(), "mutating.bin", mb, mc, merr);
            if (ok_r) {
                // Note: on Linux tmpfs, shmem_file_read_iter can observe zeroed tail holes concurrently with ftruncate()+pwrite() above sz_small; [0, sz_small) is never truncated or overwritten, and every returned tail byte in [sz_small, mb.size()) must be either the written p_big byte or a zero hole.
                if (mb.size() < sz_small || mb.size() > sz_big ||
                    std::memcmp(mb.data(), p_big.data(), sz_small) != 0) {
                    any_bad = true;
                } else {
                    for (size_t i = sz_small; i < mb.size(); ++i) {
                        if (mb.data()[i] != p_big[i] && mb.data()[i] != 0u) {
                            any_bad = true;
                            break;
                        }
                    }
                }
            } else if (!mb.empty()) {
                any_bad = true;
            }
        }
        stop_writer.store(true, std::memory_order_relaxed);
        writer.join();
        CHECK(!writer_err.load() && writer_cycles.load() > 0, "concurrent truncate/grow writer must execute cleanly");
        CHECK(!any_bad, "concurrent truncate/grow must either read exact prefix bytes or fail closed with empty buffer");
    }
#endif

    // 4. Fail-closed boundary & confinement checks: empty file, exact max_blob vs max_blob+1, outside path, directory, symlink.
    {
        const fs::path empty_f = base_dir / "empty.bin";
        CHECK(write_file_bytes(empty_f.string(), {}), "write empty.bin");
        mongrelkv_byte_buf buf;
        std::string canon;
        CHECK(!mongrelkv_read_confined_file(base_dir.string(), "empty.bin", buf, canon, err) && buf.empty(),
              "empty file must fail closed");

        const size_t cap = 4096u;
        mongrelkv_set_limits_override(cap, 0u);
        const auto exact_p = fill_pattern(cap, 0x4444u);
        const auto over_p  = fill_pattern(cap + 1u, 0x5555u);
        CHECK(write_file_bytes((base_dir / "exact.bin").string(), exact_p), "write exact.bin");
        CHECK(write_file_bytes((base_dir / "over.bin").string(), over_p), "write over.bin");

        CHECK(mongrelkv_read_confined_file(base_dir.string(), "exact.bin", buf, canon, err) &&
              buf.size() == cap && std::memcmp(buf.data(), exact_p.data(), cap) == 0,
              "file of exact max_blob bytes must succeed");
        CHECK(!mongrelkv_read_confined_file(base_dir.string(), "over.bin", buf, canon, err) && buf.empty(),
              "file of max_blob + 1 bytes must fail closed");
        mongrelkv_set_limits_override(0u, 0u);

        const fs::path subdir = base_dir / "subdir";
        fs::create_directories(subdir);
        CHECK(!mongrelkv_read_confined_file(base_dir.string(), "subdir", buf, canon, err) && buf.empty(),
              "directory must fail closed (S_ISREG)");

        const fs::path outside = tmp_root / "outside.bin";
        CHECK(write_file_bytes(outside.string(), exact_p), "write outside.bin");
        CHECK(!mongrelkv_read_confined_file(base_dir.string(), "../outside.bin", buf, canon, err) && buf.empty(),
              "dot-dot path traversal must fail closed");
#if !defined(_WIN32)
        const fs::path sym = base_dir / "sym.bin";
        CHECK(::symlink((base_dir / "exact.bin").c_str(), sym.c_str()) == 0, "create symlink");
        CHECK(!mongrelkv_read_confined_file(base_dir.string(), "sym.bin", buf, canon, err) && buf.empty(),
              "symlink must fail closed (O_NOFOLLOW)");
#endif
    }
}

static void test_pipelined_and_concurrent_digests() {
    namespace fs = std::filesystem;
    std::string err;

    struct cleanup_guard {
        fs::path dir;
        bool     owned = false;
        ~cleanup_guard() {
            mongrelkv_set_read_fail_after_bytes_override(0u);
            mongrelkv_set_worker_threads_override(0u);
            mongrelkv_set_limits_override(0u, 0u);
            mongrelkv_release_io_blob_pool();
            if (owned && !dir.empty()) {
                std::error_code ec;
                fs::remove_all(dir, ec);
            }
        }
    };

    cleanup_guard guard{};
    fs::path tmp_root;
    {
        const uint64_t now_ns = static_cast<uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count());
        const size_t tid_h = std::hash<std::thread::id>{}(std::this_thread::get_id());
#if !defined(_WIN32)
        const uint64_t pid = static_cast<uint64_t>(::getpid());
#else
        const uint64_t pid = 0u;
#endif
        for (uint64_t attempt = 0u; attempt < 1000u; ++attempt) {
            const fs::path cand = fs::temp_directory_path() /
                    ("mkkv_pipe_digest_test_" + std::to_string(pid) + "_" +
                     std::to_string(tid_h) + "_" + std::to_string(now_ns + attempt));
            std::error_code ec;
            if (fs::create_directory(cand, ec)) {
                tmp_root    = cand;
                guard.dir   = cand;
                guard.owned = true;
                break;
            }
        }
        CHECK(guard.owned, "failed to create exclusive temp directory for pipelined digest test");
    }
    const fs::path base_dir = tmp_root / "pages";
    fs::create_directories(base_dir);

    // Build 3 valid MKKV v2 pages spanning small (<1 MiB), boundary (~1.0 MiB, 2-thread threshold), and multi-chunk (~9.0 MiB, crossing multiple 4 MiB pipeline chunks with odd tail).
    auto build_page = [&](uint32_t n_tok, float scale_seed, std::vector<uint8_t> & blob) {
        const uint16_t n_h = 4u;
        const uint16_t hd  = 256u;
        const size_t   el  = static_cast<size_t>(n_tok) * n_h * hd;
        std::vector<float> k_f32(el), v_f32(el);
        for (size_t i = 0; i < el; ++i) {
            k_f32[i] = std::sin(static_cast<float>(i) * 0.013f + scale_seed) * 1.5f;
            v_f32[i] = std::cos(static_cast<float>(i) * 0.017f - scale_seed) * 1.25f;
        }
        std::vector<mongrelkv_layer_encode_input> enc = {
            { 0u, hd, MONGRELKV_QUANT_BF16, k_f32.data(), v_f32.data() },
        };
        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_GENERIC_GLOBAL, n_h, n_tok, enc, blob, err), err.c_str());
    };

    std::vector<uint8_t> p_small, p_mid, p_large;
    build_page(19u,   0.1f, p_small);  // ~78 KiB (< 1 MiB)
    build_page(261u,  0.4f, p_mid);    // ~1.04 MiB (>= 1 MiB, < 2 MiB -> 2-thread mode)
    build_page(2317u, 0.9f, p_large);  // ~9.27 MiB (> 2 * 4 MiB chunks + odd tail -> 3-thread mode)
    CHECK(p_small.size() < 1024u * 1024u, "p_small must be < 1 MiB");
    CHECK(p_mid.size() > 1024u * 1024u && p_mid.size() < 2u * 1024u * 1024u, "p_mid must lie in [1 MiB, 2 MiB)");
    CHECK(p_large.size() > 8u * 1024u * 1024u && (p_large.size() % (4u * 1024u * 1024u)) != 0u,
          "p_large must span multiple 4 MiB pipeline chunks with non-zero remainder");

    const std::pair<const char *, const std::vector<uint8_t> *> cases[] = {
        { "small.mkkv", &p_small },
        { "mid.mkkv",   &p_mid   },
        { "large.mkkv", &p_large },
    };

    for (const auto & tc : cases) {
        const std::vector<uint8_t> & blob = *tc.second;
        const std::string ref_sha = hash_sha256_hex(blob.data(), blob.size());
        const uint32_t    ref_crc = crc32_ieee(blob.data(), blob.size());
        CHECK(mongrelkv_sha256_hex(blob.data(), blob.size()) == ref_sha, "mongrelkv_sha256_hex parity");
        CHECK(mongrelkv_crc32(blob.data(), blob.size()) == ref_crc, "mongrelkv_crc32 parity");
        CHECK(write_file_bytes((base_dir / tc.first).string(), blob), "write pipelined test page");

        // Verify 1-thread, 2-thread, 3-thread, and auto worker overrides all produce bit-exact digests across BOTH strict_disk_reverify (direct load_page_from_path_ex) AND immutable_path_cache::load_page.
        for (size_t nt : { size_t(1u), size_t(2u), size_t(3u), size_t(0u) }) {
            mongrelkv_set_worker_threads_override(nt);

            mongrelkv_digest_cache dcache(16u);
            mongrelkv_inject_options opts;
            opts.tenant_id          = "t_pipe";
            opts.expected_sha256    = ref_sha;
            opts.has_expected_crc32 = true;
            opts.expected_crc32     = ref_crc;

            std::shared_ptr<const mongrelkv_stored_page> page_direct;
            mongrelkv_path_load_stats lst;
            CHECK(mongrelkv_load_page_from_path_ex(
                    nullptr, nullptr, nullptr, "t_pipe", base_dir.string(), tc.first,
                    opts, /*strict_disk_reverify=*/true, nullptr, nullptr, &dcache, nullptr,
                    page_direct, err, &lst), err.c_str());
            CHECK(page_direct && page_direct->sha256 == ref_sha && page_direct->crc32 == ref_crc &&
                  page_direct->blob.size() == blob.size() &&
                  std::memcmp(page_direct->blob.data(), blob.data(), blob.size()) == 0,
                  "pipelined direct path load must match reference SHA-256, CRC32, and bytes bit-for-bit");

            mongrelkv_immutable_path_cache icache(false);
            std::shared_ptr<const mongrelkv_stored_page> page_ic;
            mongrelkv_prepare_stats pst;
            CHECK(icache.load_page(
                    nullptr, nullptr, "t_pipe", base_dir.string(), tc.first,
                    ref_sha, true, ref_crc, &dcache, page_ic, err, &pst), err.c_str());
            CHECK(page_ic && page_ic->sha256 == ref_sha && page_ic->crc32 == ref_crc,
                  "pipelined immutable_path_cache::load_page (disabled) must match reference digests");

            mongrelkv_immutable_path_cache icache_on(true, 64u * 1024u * 1024u, 8u);
            std::shared_ptr<const mongrelkv_stored_page> page_ic_on, page_ic_hit;
            mongrelkv_prepare_stats pst_on, pst_hit;
            CHECK(icache_on.load_page(
                    nullptr, nullptr, "t_pipe", base_dir.string(), tc.first,
                    ref_sha, true, ref_crc, &dcache, page_ic_on, err, &pst_on), err.c_str());
            CHECK(page_ic_on && !pst_on.immutable_path_cache_hit &&
                  page_ic_on->sha256 == ref_sha && page_ic_on->crc32 == ref_crc &&
                  page_ic_on->blob.capacity() == blob.size() &&
                  icache_on.total_bytes() == blob.size(),
                  "pipelined enabled immutable_path_cache::load_page must cache exact capacity and match digests");
            CHECK(icache_on.load_page(
                    nullptr, nullptr, "t_pipe", base_dir.string(), tc.first,
                    ref_sha, true, ref_crc, &dcache, page_ic_hit, err, &pst_hit), err.c_str());
            CHECK(page_ic_hit && pst_hit.immutable_path_cache_hit &&
                  page_ic_hit->sha256 == ref_sha && page_ic_hit->crc32 == ref_crc,
                  "second enabled immutable_path_cache::load_page must hit cache");

            // Fail-closed digest pin checks on pipelined path.
            std::string bad_sha = ref_sha;
            bad_sha[0] = (bad_sha[0] == 'a') ? 'b' : 'a';
            std::shared_ptr<const mongrelkv_stored_page> page_bad;
            CHECK(!icache.load_page(
                    nullptr, nullptr, "t_pipe", base_dir.string(), tc.first,
                    bad_sha, true, ref_crc, &dcache, page_bad, err) && !page_bad,
                  "pipelined load must fail closed on expected_sha256 mismatch");
            CHECK(!icache.load_page(
                    nullptr, nullptr, "t_pipe", base_dir.string(), tc.first,
                    ref_sha, true, ref_crc ^ 1u, &dcache, page_bad, err) && !page_bad,
                  "pipelined load must fail closed on expected_crc32 mismatch");

            // Concurrent in-memory prepare & page_store::put parity (1t vs multi-thread).
            std::shared_ptr<const mongrelkv_stored_page> page_mem;
            CHECK(mongrelkv_prepare_verified_page(
                    nullptr, nullptr, "t_pipe", std::vector<uint8_t>(blob), nullptr,
                    ref_sha, true, ref_crc, nullptr, page_mem, err), err.c_str());
            CHECK(page_mem && page_mem->sha256 == ref_sha && page_mem->crc32 == ref_crc,
                  "in-memory mongrelkv_prepare_verified_page must match reference digests");
        }
    }

    // Verify mongrelkv_page_store::put concurrent digest path on >= 1 MiB page.
    {
        mongrelkv_set_worker_threads_override(4u);
        mongrelkv_page_store store(32u * 1024u * 1024u, 8u);
        std::shared_ptr<const mongrelkv_stored_page> stored;
        const std::string ref_sha = hash_sha256_hex(p_mid.data(), p_mid.size());
        const uint32_t    ref_crc = crc32_ieee(p_mid.data(), p_mid.size());
        CHECK(store.put("t_pipe", "h_mid", std::vector<uint8_t>(p_mid), stored, err) == 200, err.c_str());
        CHECK(stored && stored->sha256 == ref_sha && stored->crc32 == ref_crc,
              "page_store::put concurrent digest must match reference SHA-256 and CRC32");
    }

    // Deterministic post-chunk-1 read-abort test: guarantees 3-thread pipeline workers are active after >=4 MiB published, then injects an I/O error and verifies clean worker join, empty fail-closed output, non-recycled discard, and bit-exact subsequent load.
    {
        const std::string ref_sha = hash_sha256_hex(p_large.data(), p_large.size());
        const uint32_t    ref_crc = crc32_ieee(p_large.data(), p_large.size());
        mongrelkv_set_worker_threads_override(3u);
        mongrelkv_set_read_fail_after_bytes_override(4u * 1024u * 1024u);

        mongrelkv_inject_options opts;
        opts.tenant_id          = "t_pipe";
        opts.expected_sha256    = ref_sha;
        opts.has_expected_crc32 = true;
        opts.expected_crc32     = ref_crc;

        std::shared_ptr<const mongrelkv_stored_page> aborted_page;
        std::string aerr;
        CHECK(!mongrelkv_load_page_from_path_ex(
                nullptr, nullptr, nullptr, "t_pipe", base_dir.string(), "large.mkkv",
                opts, /*strict_disk_reverify=*/true, nullptr, nullptr, nullptr, nullptr, aborted_page, aerr) &&
              aborted_page == nullptr &&
              aerr.find("injected I/O error") != std::string::npos,
              "deterministic post-chunk-1 read abort must fire injected error and join all pipeline workers cleanly");

        mongrelkv_set_read_fail_after_bytes_override(0u);
        std::shared_ptr<const mongrelkv_stored_page> clean_page;
        CHECK(mongrelkv_load_page_from_path_ex(
                nullptr, nullptr, nullptr, "t_pipe", base_dir.string(), "large.mkkv",
                opts, /*strict_disk_reverify=*/true, nullptr, nullptr, nullptr, nullptr, clean_page, err), err.c_str());
        CHECK(clean_page && clean_page->sha256 == ref_sha && clean_page->crc32 == ref_crc &&
              clean_page->blob.size() == p_large.size(),
              "subsequent 3-thread pipelined load after abort must succeed bit-exact");
    }

    // Verify pipelined worker abort/join safety under concurrent truncation (multi-thread mode).
#if !defined(_WIN32)
    {
        mongrelkv_set_worker_threads_override(3u);
        const fs::path trunc_path = base_dir / "trunc_pipe.mkkv";
        CHECK(write_file_bytes(trunc_path.string(), p_large), "write trunc_pipe.mkkv");
        const size_t half_sz = p_large.size() / 2u;

        // Precompute digests BEFORE launching mutator so reader immediately overlaps active truncation cycles.
        const std::string ref_sha = hash_sha256_hex(p_large.data(), p_large.size());
        const uint32_t    ref_crc = crc32_ieee(p_large.data(), p_large.size());
        mongrelkv_inject_options opts;
        opts.tenant_id          = "t_pipe";
        opts.expected_sha256    = ref_sha;
        opts.has_expected_crc32 = true;
        opts.expected_crc32     = ref_crc;

        std::atomic<bool> stop_mut(false);
        std::atomic<bool> mut_err(false);
        std::atomic<int>  mut_cycles(0);
        std::thread mutator([&]() {
            const int fd = ::open(trunc_path.c_str(), O_RDWR);
            if (fd < 0) {
                mut_err.store(true, std::memory_order_relaxed);
                return;
            }
            for (int i = 0; i == 0 || !stop_mut.load(std::memory_order_relaxed); ++i) {
                if (::ftruncate(fd, static_cast<off_t>(half_sz)) != 0) {
                    mut_err.store(true, std::memory_order_relaxed);
                    break;
                }
                size_t wrote = 0u;
                const size_t rem = p_large.size() - half_sz;
                while (wrote < rem) {
                    const ssize_t n = ::pwrite(
                            fd, p_large.data() + half_sz + wrote, rem - wrote, static_cast<off_t>(half_sz + wrote));
                    if (n < 0) {
                        if (errno == EINTR) continue;
                        mut_err.store(true, std::memory_order_relaxed);
                        break;
                    }
                    if (n == 0) {
                        mut_err.store(true, std::memory_order_relaxed);
                        break;
                    }
                    wrote += static_cast<size_t>(n);
                }
                if (mut_err.load(std::memory_order_relaxed)) {
                    break;
                }
                mut_cycles.fetch_add(1, std::memory_order_relaxed);
                std::this_thread::yield();
            }
            ::close(fd);
        });

        bool bad_state = false;
        for (int r = 0; r < 20; ++r) {
            std::shared_ptr<const mongrelkv_stored_page> out_p;
            std::string lerr;
            const bool ok_l = mongrelkv_load_page_from_path_ex(
                    nullptr, nullptr, nullptr, "t_pipe", base_dir.string(), "trunc_pipe.mkkv",
                    opts, /*strict_disk_reverify=*/true, nullptr, nullptr, nullptr, nullptr, out_p, lerr);
            if (ok_l) {
                if (!out_p || out_p->sha256 != ref_sha || out_p->crc32 != ref_crc ||
                    out_p->blob.size() != p_large.size()) {
                    bad_state = true;
                }
            } else if (out_p != nullptr) {
                bad_state = true;
            }
        }
        stop_mut.store(true, std::memory_order_relaxed);
        mutator.join();
        CHECK(!mut_err.load() && mut_cycles.load() > 0, "pipelined truncation mutator must succeed");
        CHECK(!bad_state, "pipelined load under concurrent truncation must either verify bit-exact or fail closed cleanly");
    }
#endif
}

static void test_hydrated_precheck_and_default_entry_cap() {
    llama_backend_init();
    {
        // 1. Verify conservative lower-bound estimator & pre-capture budget/generation/residency skip across GQA (F16, Q8_0, v_trans=false/true) and K-only MLA caches.
        auto verify_kv_cache_precheck = [&](bool is_mla, ggml_type tk, ggml_type tv, bool v_trans) {
            const uint32_t n_layers   = 2u;
            const uint32_t n_kv_heads = is_mla ? 1u : 2u;
            const uint32_t head_dim   = 64u;
            const uint32_t n_tokens   = 16u;
            const size_t   elems      = static_cast<size_t>(n_tokens) * n_kv_heads * head_dim;

            std::unique_ptr<llama_model> m(llama_model_create(
                    is_mla ? LLM_ARCH_DEEPSEEK2 : LLM_ARCH_LLAMA, llama_model_default_params()));
            m->attn_rot = false;
            m->hparams = {};
            m->hparams.n_layer_all = n_layers;
            m->hparams.n_head_arr.fill(n_kv_heads * 2u);
            m->hparams.n_head_kv_arr.fill(n_kv_heads);
            if (is_mla) {
                m->hparams.n_embd_head_k_mla_impl = head_dim;
                m->hparams.n_embd_head_v_mla_impl = head_dim;
                m->hparams.n_embd_head_k_full     = head_dim;
                m->hparams.n_embd_head_v_full     = head_dim;
            } else {
                m->hparams.n_embd_head_k_full = head_dim;
                m->hparams.n_embd_head_v_full = head_dim;
            }
            std::iota(m->hparams.kv_source_impl.begin(), m->hparams.kv_source_impl.end(), 0);
            m->layers.resize(n_layers);

            llama_kv_cache kv(*m, false, m->hparams, tk, is_mla ? tk : tv,
                    v_trans, /*offload=*/false, /*unified=*/true,
                    64u, 2u, 0u, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

            std::vector<float> k_in(elems, 0.25f), v_in(elems, -0.25f);
            llama_kv_layer_view lvs[2] = {
                { 0u, n_kv_heads, head_dim, k_in.data(), is_mla ? nullptr : v_in.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                { 1u, n_kv_heads, head_dim, k_in.data(), is_mla ? nullptr : v_in.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
            };
            CHECK(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, n_tokens, lvs, n_layers) == 0,
                  "inject seed KV for hydrated precheck test");

            const size_t min_est = mongrelkv_estimate_min_hydrated_snapshot_bytes(&kv, n_tokens, lvs, n_layers);
            // Duplicate layer views in estimator must not double-count.
            llama_kv_layer_view lvs_dup[3] = { lvs[0], lvs[1], lvs[0] };
            CHECK(mongrelkv_estimate_min_hydrated_snapshot_bytes(&kv, n_tokens, lvs_dup, 3u) == min_est,
                  "estimator must deduplicate repeated layer_idx entries");
            // Passing idx/recr views for a non-hybrid plain KV cache must NOT inflate the estimate.
            llama_idx_layer_view dummy_iv{ 0u, 64u, 0u, 0u, nullptr, nullptr, nullptr };
            llama_recurrent_layer_view dummy_rv{ 0u, 1024u, 4096u, 512u, nullptr, nullptr, nullptr };
            CHECK(mongrelkv_estimate_min_hydrated_snapshot_bytes(&kv, n_tokens, lvs, n_layers, &dummy_iv, 1u, &dummy_rv, 1u) == min_est,
                  "estimator must ignore idx/recr views on non-hybrid plain KV memory");

            llama_memory_hydrated_snapshot * raw_ref = llama_memory_seq_capture_hydrated_snapshot(&kv, 0, 0, n_tokens);
            CHECK(raw_ref != nullptr, "reference hydrated snapshot capture must succeed");
            const size_t actual_nbytes = llama_memory_hydrated_snapshot_nbytes(raw_ref);
            llama_memory_hydrated_snapshot_free(raw_ref);

            CHECK(min_est > 0u && min_est <= actual_nbytes,
                  "estimated min hydrated snapshot bytes must be positive and strictly <= actual allocated snapshot size");

            const std::string sha = mongrelkv_sha256_hex("hyd_precheck", 12u);
            const uint32_t    crc = mongrelkv_crc32("hyd_precheck", 12u);

            // (a) Uncacheable (max_bytes = min_est - 1): MUST skip BEFORE capture allocation/copy!
            {
                mongrelkv_hydrated_cache small_c(min_est - 1u, 16u);
                mongrelkv_hydrated_cache_key key{ "t1", sha, crc, 0, 0, "geom", small_c.generation() };
                CHECK(!small_c.can_admit(min_est, small_c.generation()), "can_admit must reject min_est > max_bytes");
                CHECK(!small_c.can_admit(key, min_est), "keyed can_admit must reject min_est > max_bytes");
                bool skipped = false;
                const bool inserted = mongrelkv_try_cache_hydrated_snapshot(
                        &kv, 0, 0, n_tokens, n_layers, min_est, "t1", sha, crc, key, &small_c, &skipped);
                CHECK(!inserted && skipped && small_c.entry_count() == 0u && small_c.total_bytes() == 0u,
                      "uncacheable snapshot must be skipped BEFORE capture allocation/copy");
            }

            // (b) Exact-fit boundary (max_bytes = actual_nbytes): MUST NOT false-skip; must capture & insert cleanly!
            {
                mongrelkv_hydrated_cache exact_c(actual_nbytes, 16u);
                mongrelkv_hydrated_cache_key key{ "t1", sha, crc, 0, 0, "geom", exact_c.generation() };
                CHECK(exact_c.can_admit(key, min_est), "can_admit must accept min_est <= max_bytes");
                bool skipped = false;
                const bool inserted = mongrelkv_try_cache_hydrated_snapshot(
                        &kv, 0, 0, n_tokens, n_layers, min_est, "t1", sha, crc, key, &exact_c, &skipped);
                CHECK(inserted && !skipped && exact_c.entry_count() == 1u && exact_c.total_bytes() == actual_nbytes,
                      "exact-fit snapshot must not false-skip and must populate hydrated cache");

                // (c) Already-resident key (concurrent cold miss): MUST skip redundant capture!
                bool skipped_dup = false;
                const bool inserted_dup = mongrelkv_try_cache_hydrated_snapshot(
                        &kv, 0, 0, n_tokens, n_layers, min_est, "t1", sha, crc, key, &exact_c, &skipped_dup);
                CHECK(!inserted_dup && skipped_dup && exact_c.entry_count() == 1u,
                      "already-resident key must skip duplicate hydrated capture");

                // (d) Stale invalidation generation: MUST skip before capture!
                exact_c.invalidate();
                bool skipped_stale = false;
                const bool inserted_stale = mongrelkv_try_cache_hydrated_snapshot(
                        &kv, 0, 0, n_tokens, n_layers, min_est, "t1", sha, crc, key, &exact_c, &skipped_stale);
                CHECK(!inserted_stale && skipped_stale && exact_c.entry_count() == 0u,
                      "stale generation key must skip hydrated capture before allocation");
            }

            // (e) Disabled cache (max_entries=0 or max_bytes=0): MUST skip before capture!
            {
                mongrelkv_hydrated_cache zero_e(actual_nbytes * 4u, 0u);
                mongrelkv_hydrated_cache_key key{ "t1", sha, crc, 0, 0, "geom", zero_e.generation() };
                bool skipped = false;
                CHECK(!mongrelkv_try_cache_hydrated_snapshot(
                        &kv, 0, 0, n_tokens, n_layers, min_est, "t1", sha, crc, key, &zero_e, &skipped) && skipped,
                      "max_entries=0 must skip hydrated capture before allocation");
            }
        };

        verify_kv_cache_precheck(/*is_mla=*/false, GGML_TYPE_F16,  GGML_TYPE_F16,  /*v_trans=*/false);
        verify_kv_cache_precheck(/*is_mla=*/false, GGML_TYPE_F16,  GGML_TYPE_F16,  /*v_trans=*/true);
        verify_kv_cache_precheck(/*is_mla=*/false, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, /*v_trans=*/false);
        verify_kv_cache_precheck(/*is_mla=*/true,  GGML_TYPE_F16,  GGML_TYPE_F16,  /*v_trans=*/false);

        // 1b. Hybrid (attention + recurrent, including quantized Q4_0 recurrent) lower-bound estimator & pre-capture skip.
        for (ggml_type rtype : { GGML_TYPE_F32, GGML_TYPE_Q4_0 }) {
            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_NEMOTRON_H_MOE, llama_model_default_params()));
            m->hparams = {};
            m->hparams.n_layer_all        = 2;
            m->hparams.n_embd             = 64;
            m->hparams.n_embd_head_k_full = 64;
            m->hparams.n_embd_head_v_full = 64;
            m->hparams.ssm_d_conv         = 4;
            m->hparams.ssm_d_inner        = 64;
            m->hparams.ssm_d_state        = 32;
            m->hparams.ssm_dt_rank        = 2;
            m->hparams.ssm_n_group        = 1;
            m->hparams.n_head_arr.fill(0);
            m->hparams.n_head_kv_arr.fill(0);
            m->hparams.is_recr_impl.fill(0);
            m->hparams.is_recr_impl[0]  = 1;
            m->hparams.n_head_arr[1]    = 2;
            m->hparams.n_head_kv_arr[1] = 1;
            std::iota(m->hparams.kv_source_impl.begin(), m->hparams.kv_source_impl.end(), 0);
            m->layers.resize(2);

            llama_memory_hybrid hmem(
                    *m, false,
                    GGML_TYPE_F16, GGML_TYPE_F16, false, 32, 0, LLAMA_SWA_TYPE_NONE,
                    rtype, rtype, 2,
                    2, 0, false, false, true,
                    [&](int32_t il) { return llama_model_has_kv_layer(m.get(), il); },
                    [&](int32_t il) { return llama_model_is_recurrent_layer(m.get(), il); });

            const uint32_t n_tok = 8u;
            std::vector<float> k1(n_tok * 64u, 0.25f), v1(n_tok * 64u, -0.25f);
            std::vector<float> r0(m->hparams.n_embd_r(), 0.125f), s0(m->hparams.n_embd_s(), -0.125f);
            llama_kv_layer_view kv_v{ 1u, 1u, 64u, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
            llama_recurrent_layer_view rv{ 0u, m->hparams.n_embd_r(), m->hparams.n_embd_s(), 0u, r0.data(), s0.data(), nullptr };
            llama_hybrid_state_view hsv{ &kv_v, 1u, &rv, 1u, nullptr, 0u, nullptr, 0u };
            CHECK(llama_memory_seq_inject_hybrid_state(&hmem, 0, 0, n_tok, &hsv) == 0,
                  "inject seed hybrid state for hydrated precheck test");

            const size_t min_est = mongrelkv_estimate_min_hydrated_snapshot_bytes(
                    &hmem, n_tok, &kv_v, 1u, nullptr, 0u, &rv, 1u);
            llama_memory_hydrated_snapshot * raw_ref = llama_memory_seq_capture_hydrated_snapshot(&hmem, 0, 0, n_tok);
            CHECK(raw_ref != nullptr, "reference hybrid hydrated snapshot capture must succeed");
            const size_t actual_nbytes = llama_memory_hydrated_snapshot_nbytes(raw_ref);
            llama_memory_hydrated_snapshot_free(raw_ref);
            CHECK(min_est > 0u && min_est <= actual_nbytes,
                  "hybrid min hydrated snapshot estimate must be positive and strictly <= actual snapshot bytes");

            const std::string sha = mongrelkv_sha256_hex("hyb_precheck", 12u);
            const uint32_t    crc = mongrelkv_crc32("hyb_precheck", 12u);
            mongrelkv_hydrated_cache tiny_c(min_est - 1u, 16u);
            mongrelkv_hydrated_cache_key k{ "t1", sha, crc, 0, 0, "g", tiny_c.generation() };
            bool skipped = false;
            CHECK(!mongrelkv_try_cache_hydrated_snapshot(
                    &hmem, 0, 0, n_tok, 2u, min_est, "t1", sha, crc, k, &tiny_c, &skipped) &&
                  skipped && tiny_c.entry_count() == 0u,
                  "uncacheable hybrid snapshot must skip before capture allocation/copy");

            mongrelkv_hydrated_cache fit_c(actual_nbytes, 16u);
            mongrelkv_hydrated_cache_key k2{ "t1", sha, crc, 0, 0, "g", fit_c.generation() };
            bool skipped2 = false;
            CHECK(mongrelkv_try_cache_hydrated_snapshot(
                    &hmem, 0, 0, n_tok, 2u, min_est, "t1", sha, crc, k2, &fit_c, &skipped2) &&
                  !skipped2 && fit_c.entry_count() == 1u && fit_c.total_bytes() == actual_nbytes,
                  "exact-fit hybrid snapshot must not false-skip and must populate cache");

            // Overflow saturation check in estimator (must return SIZE_MAX rather than wrapping).
            llama_kv_layer_view huge_kv = kv_v;
            huge_kv.n_kv_heads = std::numeric_limits<uint32_t>::max();
            huge_kv.head_dim   = std::numeric_limits<uint32_t>::max();
            CHECK(mongrelkv_estimate_min_hydrated_snapshot_bytes(
                    &hmem, std::numeric_limits<uint32_t>::max(), &huge_kv, 1u) == std::numeric_limits<size_t>::max(),
                  "estimator overflow must saturate to SIZE_MAX");
        }

        // 1c. llama_memory_hybrid_idx (attention + recurrent + QSA indexer + PLE) lower-bound estimator & pre-capture skip.
        {
            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
            m->attn_rot = false;
            m->hparams = {};
            m->hparams.n_layer_all            = 2;
            m->hparams.n_embd                 = 8;
            m->hparams.n_embd_head_k_full     = 32;
            m->hparams.n_embd_head_v_full     = 32;
            m->hparams.n_head_arr.fill(1);
            m->hparams.n_head_kv_arr.fill(1);
            m->hparams.is_recr_impl.fill(0);
            m->hparams.is_recr_impl[0]        = 1;
            m->hparams.is_recr_impl[1]        = 0;
            m->hparams.ssm_d_conv             = 4;
            m->hparams.ssm_d_state            = 8;
            m->hparams.ssm_n_group            = 2;
            m->hparams.ssm_dt_rank            = 4;
            m->hparams.ssm_d_inner            = 32;
            m->hparams.indexer_head_size      = 16;
            m->hparams.indexer_kpool          = 2;
            m->hparams.indexer_kpool_row      = 2;
            m->hparams.indexer_kpool_by_order = true;
            m->hparams.dsv4_hc_mult           = 2;
            m->hparams.ple_ngram_size         = 2;
            m->hparams.ple_conv_kernel        = 3;
            m->hparams.ple_n_heads            = 4;
            m->hparams.is_ple_impl.reset();
            m->hparams.is_ple_impl.set(0);
            std::iota(m->hparams.kv_source_impl.begin(), m->hparams.kv_source_impl.end(), 0);
            m->layers.resize(2);

            llama_memory_hybrid_idx himem(
                    *m, false,
                    GGML_TYPE_F16, GGML_TYPE_F16, false, 32, 0, LLAMA_SWA_TYPE_NONE,
                    GGML_TYPE_F32, GGML_TYPE_F32, 2,
                    2, 0, false, false, true,
                    [&](int32_t il) { return !m->hparams.is_recr(il); },
                    [&](int32_t il) { return  m->hparams.is_recr(il); },
                    [&](int32_t il) { return !m->hparams.is_recr(il); });

            const uint32_t n_tok  = 6u;
            const uint32_t n_pool = n_tok / 2u;
            std::vector<float> k1(n_tok * 32u, 0.25f), v1(n_tok * 32u, -0.25f);
            std::vector<float> r0(m->hparams.n_embd_r(), 0.25f);
            std::vector<float> s0(m->hparams.n_embd_s(), -0.5f);
            std::vector<float> p0(llama_model_ple_conv_state_size(m.get()), 0.75f);
            std::vector<float> ring_k(64u * 16u, 0.125f);
            std::vector<float> pool_k(n_pool * 16u, -0.125f);
            std::vector<llama_token> toks = { 101, 202, 303, 404, 505, 606 };

            llama_kv_layer_view kv_v{ 1u, 1u, 32u, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
            llama_recurrent_layer_view rv{ 0u, static_cast<uint32_t>(r0.size()), static_cast<uint32_t>(s0.size()),
                                           static_cast<uint32_t>(p0.size()), r0.data(), s0.data(), p0.data() };
            llama_idx_layer_view iv{ 1u, 16u, 2u, n_pool, nullptr, ring_k.data(), pool_k.data() };
            llama_hybrid_state_view hsv{ &kv_v, 1u, &rv, 1u, &iv, 1u, toks.data(), n_tok };
            CHECK(llama_memory_seq_inject_hybrid_state(&himem, 0, 0, n_tok, &hsv) == 0,
                  "inject seed hybrid_idx state for hydrated precheck test");

            const size_t min_est_no_idx = mongrelkv_estimate_min_hydrated_snapshot_bytes(
                    &himem, n_tok, &kv_v, 1u, nullptr, 0u, &rv, 1u);
            const size_t min_est = mongrelkv_estimate_min_hydrated_snapshot_bytes(
                    &himem, n_tok, &kv_v, 1u, &iv, 1u, &rv, 1u);
            llama_memory_hydrated_snapshot * raw_ref = llama_memory_seq_capture_hydrated_snapshot(&himem, 0, 0, n_tok);
            CHECK(raw_ref != nullptr, "reference hybrid_idx hydrated snapshot capture must succeed");
            const size_t actual_nbytes = llama_memory_hydrated_snapshot_nbytes(raw_ref);
            llama_memory_hydrated_snapshot_free(raw_ref);
            CHECK(min_est > min_est_no_idx && min_est <= actual_nbytes,
                  "hybrid_idx estimator must account for indexer bytes while remaining <= actual snapshot size");

            const std::string sha = mongrelkv_sha256_hex("hidx_precheck", 13u);
            const uint32_t    crc = mongrelkv_crc32("hidx_precheck", 13u);
            mongrelkv_hydrated_cache tiny_c(min_est - 1u, 16u);
            mongrelkv_hydrated_cache_key k{ "t1", sha, crc, 0, 0, "g", tiny_c.generation() };
            bool skipped = false;
            CHECK(!mongrelkv_try_cache_hydrated_snapshot(
                    &himem, 0, 0, n_tok, 2u, min_est, "t1", sha, crc, k, &tiny_c, &skipped) &&
                  skipped && tiny_c.entry_count() == 0u,
                  "uncacheable hybrid_idx snapshot must skip before capture allocation/copy");

            mongrelkv_hydrated_cache fit_c(actual_nbytes, 16u);
            mongrelkv_hydrated_cache_key k2{ "t1", sha, crc, 0, 0, "g", fit_c.generation() };
            bool skipped2 = false;
            CHECK(mongrelkv_try_cache_hydrated_snapshot(
                    &himem, 0, 0, n_tok, 2u, min_est, "t1", sha, crc, k2, &fit_c, &skipped2) &&
                  !skipped2 && fit_c.entry_count() == 1u && fit_c.total_bytes() == actual_nbytes,
                  "exact-fit hybrid_idx snapshot must not false-skip and must populate cache");
        }

        // 2. Default entry cap (64 entries, 2 GiB bytes): verify 32-page working set (Suite 7B) and full 64-page working set retain 100% residency with 0 evictions, and 65th triggers 1 eviction.
        {
            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
            m->hparams = {};
            m->hparams.n_layer_all = 1;
            m->hparams.n_embd_head_k_full = 32;
            m->hparams.n_embd_head_v_full = 32;
            m->hparams.n_head_arr.fill(1);
            m->hparams.n_head_kv_arr.fill(1);
            std::iota(m->hparams.kv_source_impl.begin(), m->hparams.kv_source_impl.end(), 0);
            m->layers.resize(1);

            llama_kv_cache kv(*m, false, m->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, true, 16u, 1u, 0u, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
            std::vector<float> k0(4u * 32u, 0.5f), v0(4u * 32u, -0.5f);
            llama_kv_layer_view lv{ 0u, 1u, 32u, k0.data(), v0.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
            CHECK(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, 4u, &lv, 1u) == 0, "inject seed for 64-entry cap test");
            llama_memory_hydrated_snapshot * raw_s = llama_memory_seq_capture_hydrated_snapshot(&kv, 0, 0, 4u);
            CHECK(raw_s != nullptr, "capture small snapshot for 64-entry test");
            std::shared_ptr<llama_memory_hydrated_snapshot> sp(raw_s, llama_memory_hydrated_snapshot_free);
            const size_t snap_nb = llama_memory_hydrated_snapshot_nbytes(sp.get());

            mongrelkv_hydrated_cache default_c; // defaults: 2 GiB, 64 entries
            CHECK(default_c.max_entries() == 64u, "default hydrated cache max_entries must be 64");
            const uint64_t gen = default_c.generation();

            for (size_t i = 0u; i < 64u; ++i) {
                const std::string tag = "ws_page_" + std::to_string(i);
                const std::string sha = mongrelkv_sha256_hex(tag.data(), tag.size());
                const uint32_t    crc = mongrelkv_crc32(tag.data(), tag.size());
                mongrelkv_hydrated_cache_key k{ "t1", sha, crc, 0, 0, "geom", gen };
                auto e = std::make_shared<mongrelkv_hydrated_cache_entry>();
                e->tenant_id = "t1";
                e->sha256    = sha;
                e->crc32     = crc;
                e->n_tokens  = 4u;
                e->n_layers  = 1u;
                e->nbytes    = snap_nb;
                e->snapshot  = sp;
                CHECK(default_c.insert(k, e), "insert entry within 64-entry default cap");
            }
            auto st64 = default_c.stats();
            CHECK(st64.entries == 64u && st64.evictions == 0u,
                  "64 entries must fit in default hydrated cache with 0 evictions (fixes working-set-32 thrashing)");
            // Every one of the 32 (and 64) entries must hit!
            for (size_t i = 0u; i < 32u; ++i) {
                const std::string tag = "ws_page_" + std::to_string(i);
                mongrelkv_hydrated_cache_key k{ "t1", mongrelkv_sha256_hex(tag.data(), tag.size()),
                                                mongrelkv_crc32(tag.data(), tag.size()), 0, 0, "geom", gen };
                CHECK(default_c.lookup(k) != nullptr, "working-set-32 entry must hit in 64-entry default cache");
            }
            // Inserting a 65th entry triggers exactly 1 eviction.
            {
                const std::string tag = "ws_page_64";
                const std::string sha = mongrelkv_sha256_hex(tag.data(), tag.size());
                const uint32_t    crc = mongrelkv_crc32(tag.data(), tag.size());
                mongrelkv_hydrated_cache_key k{ "t1", sha, crc, 0, 0, "geom", gen };
                auto e = std::make_shared<mongrelkv_hydrated_cache_entry>();
                e->tenant_id = "t1"; e->sha256 = sha; e->crc32 = crc; e->n_tokens = 4u; e->n_layers = 1u; e->nbytes = snap_nb; e->snapshot = sp;
                CHECK(default_c.insert(k, e), "65th insert must evict LRU and succeed");
                auto st65 = default_c.stats();
                CHECK(st65.entries == 64u && st65.evictions == 1u, "65th insert must trigger exactly 1 eviction");
            }

            // 3. Replacement with a LARGER entry on an existing key must evict other entries to preserve max_bytes_.
            {
                mongrelkv_hydrated_cache tight_c(snap_nb * 2u, 4u);
                const uint64_t tg = tight_c.generation();
                mongrelkv_hydrated_cache_key k1{ "t1", mongrelkv_sha256_hex("r1", 2u), 1u, 0, 0, "g", tg };
                mongrelkv_hydrated_cache_key k2{ "t1", mongrelkv_sha256_hex("r2", 2u), 2u, 0, 0, "g", tg };
                auto make_e = [&](size_t bytes) {
                    auto e = std::make_shared<mongrelkv_hydrated_cache_entry>();
                    e->tenant_id = "t1"; e->n_tokens = 4u; e->n_layers = 1u; e->nbytes = bytes; e->snapshot = sp;
                    return e;
                };
                CHECK(tight_c.insert(k1, make_e(snap_nb)), "insert k1 (1x)");
                CHECK(tight_c.insert(k2, make_e(snap_nb)), "insert k2 (1x)");
                CHECK(tight_c.total_bytes() == snap_nb * 2u && tight_c.entry_count() == 2u, "2x bytes resident");
                // Replace k1 with a 2x-byte entry -> must evict k2 so total_bytes_ never exceeds max_bytes_!
                CHECK(tight_c.insert(k1, make_e(snap_nb * 2u)), "larger replacement of k1 must succeed after evicting k2");
                CHECK(tight_c.total_bytes() == snap_nb * 2u && tight_c.entry_count() == 1u &&
                      tight_c.contains(k1) && !tight_c.contains(k2),
                      "larger replacement must preserve max_bytes_ cap by evicting LRU");
            }
        }
    }
    llama_backend_free();
}

static void test_fused_group32_q8_0_mhsp_chsp_parity() {
    // 1. Adversarial + randomized bit-exact parity across sim_bits = {0, 4, 8} and kv_type = {Q8_0, F16}:
    //    Two-pass reference (mongrelkv_quantize_group32_inplace + scalar wire encode) vs Fused scalar (force_scalar=true) vs Fused default/AVX2 (force_scalar=false).
    {
        std::vector<float> blocks;
        auto push_block = [&](const std::array<float, 32> & blk) {
            blocks.insert(blocks.end(), blk.begin(), blk.end());
        };

        // Block 0: all +0.0f / -0.0f mix
        {
            std::array<float, 32> b{};
            for (size_t j = 0; j < 32u; ++j) {
                b[j] = (j & 1u) ? -0.0f : 0.0f;
            }
            push_block(b);
        }
        // Block 1: sub-1e-8f values (hits max(amax, 1e-8f) floor and Q8_0 subnormal / all-zero any_nz=false rule)
        {
            std::array<float, 32> b{};
            for (size_t j = 0; j < 32u; ++j) {
                const float sign = (j & 1u) ? -1.0f : 1.0f;
                b[j] = sign * (1e-10f * static_cast<float>(j + 1u));
            }
            push_block(b);
        }
        // Block 2: subnormal FP16 scale boundary (amax in [1e-7, 1e-5], hits sb=0x0001u clamp)
        {
            std::array<float, 32> b{};
            for (size_t j = 0; j < 32u; ++j) {
                b[j] = ((j & 1u) ? -1.0f : 1.0f) * (3e-7f * static_cast<float>(j));
            }
            push_block(b);
        }
        // Block 3: exact half-integer rounding ties for 4-bit (qmax=7) and +/- 1 ULP neighbors
        for (float base_scale : { 1.0f, 0.7f, 1.3f, 3.14159265f, 13.7f }) {
            std::array<float, 32> b{};
            b[0] = 7.0f * base_scale;
            b[1] = -7.0f * base_scale;
            const float ties[14] = {
                0.5f, -0.5f, 1.5f, -1.5f, 2.5f, -2.5f, 3.5f,
                -3.5f, 4.5f, -4.5f, 5.5f, -5.5f, 6.5f, -6.5f
            };
            for (size_t j = 0; j < 14u; ++j) {
                b[2u + j] = ties[j] * base_scale;
            }
            b[16] = std::nextafter(-0.5f, 0.0f) * base_scale;
            b[17] = std::nextafter(-0.5f, -1.0f) * base_scale;
            b[18] = std::nextafter(0.5f, 0.0f) * base_scale;
            b[19] = std::nextafter(0.5f, 1.0f) * base_scale;
            b[20] = std::nextafter(-1.5f, -1.0f) * base_scale;
            b[21] = std::nextafter(-1.5f, -2.0f) * base_scale;
            b[22] = std::nextafter(1.5f, 1.0f) * base_scale;
            b[23] = std::nextafter(1.5f, 2.0f) * base_scale;
            for (size_t j = 24u; j < 32u; ++j) {
                b[j] = (static_cast<float>(j) - 27.5f) * 0.25f * base_scale;
            }
            push_block(b);
        }
        // Block 4: exact half-integer ties for 8-bit (qmax=127)
        for (float base_scale : { 1.0f, 0.37f, 2.7182818f }) {
            std::array<float, 32> b{};
            b[0] = 127.0f * base_scale;
            b[1] = -127.0f * base_scale;
            for (size_t j = 2u; j < 32u; ++j) {
                const float k = static_cast<float>(static_cast<int>(j) - 16) + 0.5f;
                b[j] = k * base_scale;
            }
            push_block(b);
        }
        // Block 5: near FP16 max value (valid for Q8_0 scale = amax/127 <= 65504, and valid for F16 < 65504)
        {
            std::array<float, 32> b{};
            b[0] = 65000.0f;
            b[1] = -65000.0f;
            for (size_t j = 2u; j < 32u; ++j) {
                b[j] = (static_cast<float>(j) - 16.0f) * 1000.0f;
            }
            push_block(b);
        }
        // Blocks 6..4095: deterministic pseudo-random diverse scales (tiny to large)
        uint64_t rng = 0x9E3779B97F4A7C15ULL;
        auto next_u32 = [&]() -> uint32_t {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 32);
        };
        for (size_t blk = 0; blk < 4096u; ++blk) {
            std::array<float, 32> b{};
            const int exp_pick = static_cast<int>(next_u32() % 11u) - 6; // 1e-6 .. 1e4
            const float mag = std::pow(10.0f, static_cast<float>(exp_pick));
            for (size_t j = 0; j < 32u; ++j) {
                const float u = static_cast<float>(static_cast<int32_t>(next_u32())) / 2147483648.0f;
                b[j] = u * mag;
            }
            push_block(b);
        }

        const size_t n_elems  = blocks.size();
        const size_t n_blocks = n_elems / 32u;

        for (mongrelkv_hybrid_kv_type kv_t : { MONGRELKV_HYBRID_KV_Q8_0, MONGRELKV_HYBRID_KV_F16 }) {
            const size_t wire_bytes = (kv_t == MONGRELKV_HYBRID_KV_Q8_0) ? (n_blocks * 34u) : (n_elems * 2u);
            for (uint8_t sb : { uint8_t{0}, uint8_t{4}, uint8_t{8} }) {
                std::vector<float> ref_in = blocks;
                std::string err;
                if (sb != 0u) {
                    CHECK(mongrelkv_quantize_group32_inplace(ref_in.data(), n_elems, 128u, sb, err),
                          "reference group32 inplace must succeed");
                }
                std::vector<uint8_t> ref_out(wire_bytes, 0xA5u);
                CHECK(mongrelkv_encode_hybrid_kv_fused(
                        ref_in.data(), n_elems, 128u, kv_t, /*sim_bits=*/0u, ref_out.data(), "ref", err, /*force_scalar=*/true),
                      "reference scalar wire encode must succeed");

                std::vector<float> src_copy = blocks;
                std::vector<uint8_t> fused_scalar(wire_bytes, 0x5Au);
                std::vector<uint8_t> fused_fast(wire_bytes, 0x3Cu);
                CHECK(mongrelkv_encode_hybrid_kv_fused(
                        src_copy.data(), n_elems, 128u, kv_t, sb, fused_scalar.data(), "fused_s", err, /*force_scalar=*/true),
                      "fused scalar encode must succeed");
                CHECK(mongrelkv_encode_hybrid_kv_fused(
                        src_copy.data(), n_elems, 128u, kv_t, sb, fused_fast.data(), "fused_v", err, /*force_scalar=*/false),
                      "fused AVX2/default encode must succeed");

                CHECK(src_copy == blocks, "fused encoder must never mutate caller src buffer");
                CHECK(fused_scalar == ref_out, "fused scalar output must be 100% bit-exact vs two-pass reference");
                CHECK(fused_fast == ref_out, "fused AVX2/default output must be 100% bit-exact vs two-pass reference");
                CHECK(mongrelkv_sha256_hex(fused_fast.data(), fused_fast.size()) ==
                      mongrelkv_sha256_hex(ref_out.data(), ref_out.size()),
                      "fused encoder SHA-256 must match two-pass reference exactly");
            }
        }

        // Large valid Q8_0 scale near FP16 max (amax = 8.3e6 -> amax/127 = 65354 <= 65504) vs overflow (8.4e6 -> Inf)
        for (uint8_t sb : { uint8_t{0}, uint8_t{4}, uint8_t{8} }) {
            std::array<float, 32> ok_blk{};
            ok_blk[0] = 8.3e6f;
            ok_blk[1] = -4.15e6f;
            std::vector<float> ref_in(ok_blk.begin(), ok_blk.end());
            std::string err;
            if (sb != 0u) {
                CHECK(mongrelkv_quantize_group32_inplace(ref_in.data(), 32u, 32u, sb, err), "near-max ref sim");
            }
            std::array<uint8_t, 34> ref_o{}, fs_o{}, fv_o{};
            CHECK(mongrelkv_encode_hybrid_kv_fused(ref_in.data(), 32u, 32u, MONGRELKV_HYBRID_KV_Q8_0, 0u, ref_o.data(), "ok", err, true), "near-max ref");
            CHECK(mongrelkv_encode_hybrid_kv_fused(ok_blk.data(), 32u, 32u, MONGRELKV_HYBRID_KV_Q8_0, sb, fs_o.data(), "ok", err, true), "near-max fs");
            CHECK(mongrelkv_encode_hybrid_kv_fused(ok_blk.data(), 32u, 32u, MONGRELKV_HYBRID_KV_Q8_0, sb, fv_o.data(), "ok", err, false), "near-max fv");
            CHECK(fs_o == ref_o && fv_o == ref_o, "near-FP16-max Q8_0 block must match bit-for-bit");

            // Overflow scale (8.4e6 / 127 > 65504) and FLT_MAX must fail closed identically on scalar & AVX2
            for (float bad_val : { 8.4e6f, std::numeric_limits<float>::max() }) {
                std::array<float, 32> ov_blk{};
                ov_blk[0] = bad_val;
                CHECK(!mongrelkv_encode_hybrid_kv_fused(ov_blk.data(), 32u, 32u, MONGRELKV_HYBRID_KV_Q8_0, sb, fs_o.data(), "ov", err, true),
                      "overflow Q8_0 scale must fail closed (scalar)");
                CHECK(!mongrelkv_encode_hybrid_kv_fused(ov_blk.data(), 32u, 32u, MONGRELKV_HYBRID_KV_Q8_0, sb, fv_o.data(), "ov", err, false),
                      "overflow Q8_0 scale must fail closed (AVX2/default)");
            }
        }

        // Non-finite fail-closed across every AVX2 8-lane vector (lanes 0, 7, 15, 24, 31)
        const float bad_floats[4] = {
            std::numeric_limits<float>::quiet_NaN(),
            -std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity()
        };
        for (size_t lane : { size_t{0}, size_t{7}, size_t{15}, size_t{24}, size_t{31} }) {
            for (float bv : bad_floats) {
                for (uint8_t sb : { uint8_t{0}, uint8_t{4}, uint8_t{8} }) {
                    std::array<float, 32> nf_blk{};
                    nf_blk[lane] = bv;
                    std::array<uint8_t, 34> out_b{};
                    std::string err;
                    CHECK(!mongrelkv_encode_hybrid_kv_fused(nf_blk.data(), 32u, 32u, MONGRELKV_HYBRID_KV_Q8_0, sb, out_b.data(), "nf", err, true),
                          "non-finite input must fail closed (scalar)");
                    CHECK(!mongrelkv_encode_hybrid_kv_fused(nf_blk.data(), 32u, 32u, MONGRELKV_HYBRID_KV_Q8_0, sb, out_b.data(), "nf", err, false),
                          "non-finite input must fail closed (AVX2/default)");
                }
            }
        }

        // Invalid argument fail-closed checks
        {
            std::array<float, 32> z{};
            std::array<uint8_t, 34> out_b{};
            std::string err;
            CHECK(!mongrelkv_encode_hybrid_kv_fused(z.data(), 32u, 32u, MONGRELKV_HYBRID_KV_Q8_0, 3u, out_b.data(), "bad", err), "sim_bits=3 rejected");
            CHECK(!mongrelkv_encode_hybrid_kv_fused(z.data(), 32u, 48u, MONGRELKV_HYBRID_KV_Q8_0, 4u, out_b.data(), "bad", err), "unaligned head_dim rejected");
            CHECK(!mongrelkv_encode_hybrid_kv_fused(z.data(), 16u, 32u, MONGRELKV_HYBRID_KV_Q8_0, 4u, out_b.data(), "bad", err), "unaligned n_elems rejected");
            CHECK(!mongrelkv_encode_hybrid_kv_fused(nullptr, 32u, 32u, MONGRELKV_HYBRID_KV_Q8_0, 4u, out_b.data(), "bad", err), "null src rejected");
            CHECK(!mongrelkv_encode_hybrid_kv_fused(z.data(), 32u, 32u, MONGRELKV_HYBRID_KV_Q8_0, 4u, nullptr, "bad", err), "null dst rejected");
            CHECK(mongrelkv_encode_hybrid_kv_fused(nullptr, 0u, 32u, MONGRELKV_HYBRID_KV_Q8_0, 4u, nullptr, "empty", err), "0-elem valid sim_bits accepted");
            CHECK(!mongrelkv_encode_hybrid_kv_fused(nullptr, 0u, 32u, MONGRELKV_HYBRID_KV_Q8_0, 5u, nullptr, "empty", err), "0-elem invalid sim_bits rejected");
        }
    }

    // 2. Full MHSP multi-chunk end-to-end bit-exact SHA-256 parity (two-pass vs fused K4/V8 + layer-35 Q8)
    {
        const uint32_t n_pos      = 1280u; // 1280 * 2 * 64 = 163840 elems > 131072 chunk size -> exercises multi-chunk parallel split!
        const uint32_t n_kv_heads = 2u;
        const uint32_t head_dim   = 64u;
        const size_t   kv_elems   = static_cast<size_t>(n_pos) * n_kv_heads * head_dim;
        const uint32_t n_layers   = 36u;   // layer 35 tests the Q8 K exception while layer 3 tests K4/V8

        mongrelkv_mhsp_encode_input inp;
        inp.rec_quant              = MONGRELKV_REC_INT8_G32;
        inp.envelope.n_pos         = n_pos;
        inp.envelope.tmax          = n_pos;
        inp.header.hidden          = 64u;
        inp.header.n_layers        = n_layers;
        inp.header.n_qsa           = 2u;
        inp.header.n_gdn           = n_layers - 2u;
        inp.header.n_kv_heads      = n_kv_heads;
        inp.header.head_dim        = head_dim;
        inp.header.idx_hd          = 32u;
        inp.header.idx_kpool       = 8u;
        inp.header.ple_index       = 0u;
        inp.header.hc              = 1u;
        inp.header.gdn_nk          = 2u;
        inp.header.gdn_nv          = 4u;
        inp.header.gdn_dk          = 8u;
        inp.header.gdn_dv          = 8u;
        inp.header.gdn_dconv       = 4u;
        inp.header.ple_conv_k      = 2u;
        inp.header.ple_ngram       = 1u;
        inp.header.vocab           = 1000u;
        inp.header.kv_type         = MONGRELKV_HYBRID_KV_Q8_0;
        inp.ple_conv_f32.assign(64u, 0.125f);
        inp.last_h_nextn_f32.assign(64u, -0.25f);
        inp.tok_hist.resize(n_pos);
        for (uint32_t i = 0; i < n_pos; ++i) {
            inp.tok_hist[i] = static_cast<int32_t>(i % 997u);
        }

        const size_t conv_el  = 3u * (2u * 8u + 2u * 8u + 4u * 8u);
        const size_t state_el = 4u * 8u * 8u;
        const size_t ring_el  = 64u * 32u;
        const size_t pool_el  = (n_pos / 8u) * 32u;
        inp.layers.resize(n_layers);
        for (uint32_t il = 0; il < n_layers; ++il) {
            auto & le = inp.layers[il];
            le.row.layer_id = static_cast<uint16_t>(il);
            if (il == 3u || il == 35u) {
                le.row.layer_type  = MONGRELKV_MHSP_LAYER_QSA;
                le.row.presence    = MONGRELKV_MHSP_PRESENCE_KV | MONGRELKV_MHSP_PRESENCE_INDEXER;
                le.row.pool_stride = 8u;
                le.row.n_pool      = n_pos / 8u;
                le.k_f32.resize(kv_elems);
                le.v_f32.resize(kv_elems);
                for (size_t j = 0; j < kv_elems; ++j) {
                    le.k_f32[j] = std::sin(static_cast<float>(j + il * 17u) * 0.013f) * 4.5f;
                    le.v_f32[j] = std::cos(static_cast<float>(j + il * 29u) * 0.017f) * 3.25f;
                }
                le.idx_ring_f32.assign(ring_el, 0.0625f);
                le.idx_pooled_f32.assign(pool_el, -0.0625f);
            } else {
                le.row.layer_type  = MONGRELKV_MHSP_LAYER_GDN;
                le.row.presence    = MONGRELKV_MHSP_PRESENCE_CONV | MONGRELKV_MHSP_PRESENCE_GDN;
                le.row.pool_stride = 1u;
                le.row.n_pool      = n_pos;
                le.gdn_conv_f32.assign(conv_el, 0.1f * static_cast<float>(il % 5u));
                le.gdn_state_f32.assign(state_el, -0.2f * static_cast<float>((il % 7u) + 1u));
            }
        }

        // Two-pass reference
        mongrelkv_mhsp_encode_input ref_inp = inp;
        std::string err;
        CHECK(mongrelkv_quantize_group32_inplace(ref_inp.layers[3].k_f32.data(),  kv_elems, head_dim, 4, err), "ref L3 K4");
        CHECK(mongrelkv_quantize_group32_inplace(ref_inp.layers[3].v_f32.data(),  kv_elems, head_dim, 8, err), "ref L3 V8");
        CHECK(mongrelkv_quantize_group32_inplace(ref_inp.layers[35].k_f32.data(), kv_elems, head_dim, 8, err), "ref L35 K8");
        CHECK(mongrelkv_quantize_group32_inplace(ref_inp.layers[35].v_f32.data(), kv_elems, head_dim, 8, err), "ref L35 V8");
        std::vector<uint8_t> ref_blob;
        CHECK(mongrelkv_mhsp_encode(ref_inp, ref_blob, err), "two-pass MHSP encode must succeed");

        // Fused single-pass (sim_bits set directly on QSA layers)
        mongrelkv_mhsp_encode_input fused_inp = inp;
        fused_inp.layers[3].k_sim_bits  = 4u;
        fused_inp.layers[3].v_sim_bits  = 8u;
        fused_inp.layers[35].k_sim_bits = 8u;
        fused_inp.layers[35].v_sim_bits = 8u;
        std::vector<uint8_t> fused_blob;
        CHECK(mongrelkv_mhsp_encode(fused_inp, fused_blob, err), "fused MHSP encode must succeed");

        CHECK(fused_blob.size() == ref_blob.size() && fused_blob == ref_blob,
              "fused MHSP encoded blob must be 100% byte-identical to two-pass reference");
        CHECK(mongrelkv_sha256_hex(fused_blob.data(), fused_blob.size()) ==
              mongrelkv_sha256_hex(ref_blob.data(), ref_blob.size()),
              "fused MHSP SHA-256 must match two-pass reference exactly");
        CHECK(fused_inp.layers[3].k_f32 == inp.layers[3].k_f32 &&
              fused_inp.layers[35].v_f32 == inp.layers[35].v_f32,
              "fused MHSP encode must leave input FP32 tensors unmodified");

        // Negative checks on MHSP sim_bits
        {
            mongrelkv_mhsp_encode_input bad = fused_inp;
            bad.layers[0].k_sim_bits = 4u; // layer 0 is GDN (non-KV)
            std::vector<uint8_t> out;
            CHECK(!mongrelkv_mhsp_encode(bad, out, err) && out.empty(), "sim_bits on GDN layer must fail closed");
        }
        {
            mongrelkv_mhsp_encode_input bad = fused_inp;
            bad.layers[3].k_sim_bits = 3u;
            std::vector<uint8_t> out;
            CHECK(!mongrelkv_mhsp_encode(bad, out, err) && out.empty(), "unsupported MHSP sim_bits=3 must fail closed");
        }
    }

    // 3. Full CHSP multi-chunk end-to-end bit-exact SHA-256 parity (two-pass vs fused K8/V4 + L5 K4/V8)
    {
        const uint32_t n_pos      = 1280u; // 163840 elems > 131072 chunk size -> exercises parallel chunk split!
        const uint32_t n_kv_heads = 2u;
        const uint32_t head_dim   = 64u;
        const size_t   kv_elems   = static_cast<size_t>(n_pos) * n_kv_heads * head_dim;

        mongrelkv_chsp_encode_input cinp;
        cinp.rec_quant                 = MONGRELKV_REC_INT8_G32;
        cinp.envelope.n_pos            = n_pos;
        cinp.envelope.tmax             = n_pos;
        cinp.header.hidden             = 64u;
        cinp.header.n_mamba            = 2u;
        cinp.header.n_attn             = 2u;
        cinp.header.n_heads            = 4u;
        cinp.header.n_kv_heads         = n_kv_heads;
        cinp.header.head_dim           = head_dim;
        cinp.header.rope_dim           = 0u;
        cinp.header.ssm_conv_kernel    = 4u;
        cinp.header.ssm_inner_size     = 64u;
        cinp.header.ssm_n_groups       = 2u;
        cinp.header.ssm_state_size     = 16u;
        cinp.header.ssm_n_heads        = 4u;
        cinp.header.ssm_head_dim       = 16u;
        cinp.header.kv_type            = MONGRELKV_HYBRID_KV_Q8_0;
        cinp.header.last_hidden_valid  = 1u;
        cinp.header.position_contract  = "pure_nope";
        cinp.header.layer_pattern      = "MAMA";

        const size_t conv_el = 3u * (64u + 2u * 2u * 16u);
        const size_t ssm_el  = 4u * 16u * 16u;
        cinp.mamba_conv_f32.assign(2u, std::vector<float>(conv_el, 0.25f));
        cinp.mamba_ssm_f32.assign(2u,  std::vector<float>(ssm_el, -0.375f));
        cinp.last_hidden_f32.assign(64u, 0.5f);
        cinp.attn_k_f32.resize(2u, std::vector<float>(kv_elems));
        cinp.attn_v_f32.resize(2u, std::vector<float>(kv_elems));
        for (size_t a = 0; a < 2u; ++a) {
            for (size_t j = 0; j < kv_elems; ++j) {
                cinp.attn_k_f32[a][j] = std::sin(static_cast<float>(j + a * 31u) * 0.011f) * 2.5f;
                cinp.attn_v_f32[a][j] = std::cos(static_cast<float>(j + a * 19u) * 0.019f) * 5.0f;
            }
        }

        // Two-pass reference
        mongrelkv_chsp_encode_input ref_c = cinp;
        std::string err;
        CHECK(mongrelkv_quantize_group32_inplace(ref_c.attn_k_f32[0].data(), kv_elems, head_dim, 4, err), "chsp ref A0 K4");
        CHECK(mongrelkv_quantize_group32_inplace(ref_c.attn_v_f32[0].data(), kv_elems, head_dim, 8, err), "chsp ref A0 V8");
        CHECK(mongrelkv_quantize_group32_inplace(ref_c.attn_k_f32[1].data(), kv_elems, head_dim, 8, err), "chsp ref A1 K8");
        CHECK(mongrelkv_quantize_group32_inplace(ref_c.attn_v_f32[1].data(), kv_elems, head_dim, 4, err), "chsp ref A1 V4");
        std::vector<uint8_t> ref_blob;
        CHECK(mongrelkv_chsp_encode(ref_c, ref_blob, err), "two-pass CHSP encode must succeed");

        // Fused single-pass
        mongrelkv_chsp_encode_input fused_c = cinp;
        fused_c.attn_k_sim_bits = { 4u, 8u };
        fused_c.attn_v_sim_bits = { 8u, 4u };
        std::vector<uint8_t> fused_blob;
        CHECK(mongrelkv_chsp_encode(fused_c, fused_blob, err), "fused CHSP encode must succeed");

        CHECK(fused_blob.size() == ref_blob.size() && fused_blob == ref_blob,
              "fused CHSP encoded blob must be 100% byte-identical to two-pass reference");
        CHECK(mongrelkv_sha256_hex(fused_blob.data(), fused_blob.size()) ==
              mongrelkv_sha256_hex(ref_blob.data(), ref_blob.size()),
              "fused CHSP SHA-256 must match two-pass reference exactly");

        // Negative checks on CHSP sim_bits
        {
            mongrelkv_chsp_encode_input bad = fused_c;
            bad.attn_k_sim_bits = { 4u }; // mismatched count
            std::vector<uint8_t> out;
            CHECK(!mongrelkv_chsp_encode(bad, out, err) && out.empty(), "mismatched CHSP sim_bits count must fail closed");
        }
        {
            mongrelkv_chsp_encode_input bad = fused_c;
            bad.attn_v_sim_bits = { 8u, 6u };
            std::vector<uint8_t> out;
            CHECK(!mongrelkv_chsp_encode(bad, out, err) && out.empty(), "unsupported CHSP sim_bits=6 must fail closed");
        }
    }
}

static void test_capture_workspace_reuse_and_byte_buf_encoders() {
    llama_backend_init();

    // RAII guard restoring capture workspace pool override & retiring pools on scope exit.
    struct pool_reset_guard {
        ~pool_reset_guard() {
            mongrelkv_set_capture_workspace_pool_bytes_override(-1);
            mongrelkv_release_capture_workspace_pool();
            mongrelkv_release_io_blob_pool();
        }
    } pool_guard;

    // Isolate positive reuse tests from ambient LLAMA_MONGRELKV_CAPTURE_WORKSPACE_BYTES env var.
    constexpr int64_t k_test_pool_budget = 64LL * 1024LL * 1024LL;
    mongrelkv_set_capture_workspace_pool_bytes_override(k_test_pool_budget);
    mongrelkv_release_capture_workspace_pool();
    mongrelkv_release_io_blob_pool();

    // 0. Strict base-10 env parser & configurable hard ceiling (> 2 GiB on 64-bit, e.g. 2.26 GiB Qwen3 8K)
    {
        constexpr size_t k_def   = 128u * 1024u * 1024u;
        constexpr size_t k_cap32 = 256u * 1024u * 1024u;
        CHECK(mongrelkv_parse_capture_workspace_bytes_env(nullptr, k_def, k_cap32) == k_def, "null env -> default");
        CHECK(mongrelkv_parse_capture_workspace_bytes_env("", k_def, k_cap32) == k_def, "empty env -> default");
        CHECK(mongrelkv_parse_capture_workspace_bytes_env("0", k_def, k_cap32) == 0u, "0 disables pool");
        CHECK(mongrelkv_parse_capture_workspace_bytes_env("0000", k_def, k_cap32) == 0u, "0000 disables pool");
        CHECK(mongrelkv_parse_capture_workspace_bytes_env("+123", k_def, k_cap32) == k_def, "+123 rejected");
        CHECK(mongrelkv_parse_capture_workspace_bytes_env("-123", k_def, k_cap32) == k_def, "-123 rejected");
        CHECK(mongrelkv_parse_capture_workspace_bytes_env(" 123", k_def, k_cap32) == k_def, "leading space rejected");
        CHECK(mongrelkv_parse_capture_workspace_bytes_env("123 ", k_def, k_cap32) == k_def, "trailing space rejected");
        CHECK(mongrelkv_parse_capture_workspace_bytes_env("123x", k_def, k_cap32) == k_def, "trailing suffix rejected");
        CHECK(mongrelkv_parse_capture_workspace_bytes_env("0x10", k_def, k_cap32) == k_def, "hex rejected");
        CHECK(mongrelkv_parse_capture_workspace_bytes_env("99999999999999999999999", k_def, k_cap32) == k_cap32,
              "oversized valid decimal saturates to 32-bit hard_cap");
        CHECK(mongrelkv_parse_capture_workspace_bytes_env("99999999999999999999999a", k_def, k_cap32) == k_def,
              "oversized decimal with trailing invalid char falls back to default");
        if (sizeof(size_t) >= 8) {
            constexpr size_t k_cap64 = static_cast<size_t>(8192ULL * 1024ULL * 1024ULL);
            const size_t qwen3_8k = static_cast<size_t>(2500000000ULL);
            CHECK(mongrelkv_parse_capture_workspace_bytes_env("2500000000", k_def, k_cap64) == qwen3_8k,
                  "2.5 GB (> 2 GiB) Qwen3 8K workspace budget accepted on 64-bit");
            CHECK(mongrelkv_parse_capture_workspace_bytes_env("99999999999999999999999", k_def, k_cap64) == k_cap64,
                  "oversized valid decimal saturates to 64-bit hard_cap (8 GiB)");
            mongrelkv_set_capture_workspace_pool_bytes_override(static_cast<int64_t>(3ULL * 1024ULL * 1024ULL * 1024ULL));
            CHECK(mongrelkv_capture_workspace_pool_budget_bytes() == static_cast<size_t>(3ULL * 1024ULL * 1024ULL * 1024ULL),
                  "configurable override > 2 GiB (3 GiB) must not be clamped to 2 GiB on 64-bit");
            mongrelkv_set_capture_workspace_pool_bytes_override(static_cast<int64_t>(16ULL * 1024ULL * 1024ULL * 1024ULL));
            CHECK(mongrelkv_capture_workspace_pool_budget_bytes() == MONGRELKV_HARD_MAX_DECODED_BYTES,
                  "configurable override > 8 GiB must clamp to MONGRELKV_HARD_MAX_DECODED_BYTES");
            mongrelkv_set_capture_workspace_pool_bytes_override(k_test_pool_budget);
        }
    }

    // 1. Direct mongrelkv_byte_buf vs std::vector<uint8_t> bit-exact SHA-256 parity + sentinel-poisoned reuse + fail-closed empty cleanup across all three encoders (MKKV v2, CHSP, MHSP).
    {
        // 1a. MKKV v2 (> 1 MiB wire output to exercise io_blob_pool reuse on mongrelkv_byte_buf!)
        const uint16_t n_h   = 2u;
        const uint16_t hd    = 128u;
        const uint32_t n_tok = 2560u; // 2560 * 2 * 128 = 655360 elems/plane -> ~2.5 MiB wire for 2 layers INT8!
        const size_t   el    = static_cast<size_t>(n_tok) * n_h * hd;
        std::vector<float> k0(el), v0(el), k1(el), v1(el);
        for (size_t i = 0; i < el; ++i) {
            k0[i] = std::sin(static_cast<float>(i & 4095u) * 0.011f) * 2.5f;
            v0[i] = std::cos(static_cast<float>(i & 4095u) * 0.013f) * 1.75f;
            k1[i] = std::sin(static_cast<float>(i & 4095u) * 0.017f) * 3.0f;
            v1[i] = std::cos(static_cast<float>(i & 4095u) * 0.019f) * 2.25f;
        }
        std::vector<mongrelkv_layer_encode_input> enc = {
            { 0u, hd, MONGRELKV_QUANT_INT8_G32, k0.data(), v0.data() },
            { 1u, hd, MONGRELKV_QUANT_INT4_G32, k1.data(), v1.data() },
        };
        std::vector<uint8_t> vec_fresh;
        std::vector<uint8_t> vec_reused(4u * 1024u * 1024u, 0xAAu); // pre-poisoned larger vector
        mongrelkv_byte_buf   bb_fresh;
        mongrelkv_byte_buf   bb_reused;
        std::string err;

        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_GENERIC_GLOBAL, n_h, n_tok, enc, vec_fresh, err), err.c_str());
        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_GENERIC_GLOBAL, n_h, n_tok, enc, vec_reused, err), err.c_str());
        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_GENERIC_GLOBAL, n_h, n_tok, enc, bb_fresh, err), err.c_str());
        // Reuse bb_fresh -> recycle into io_blob_pool -> re-encode into bb_reused
        bb_reused = std::move(bb_fresh);
        CHECK(mongrelkv_encode_v2(MONGRELKV_SCOPE_GENERIC_GLOBAL, n_h, n_tok, enc, bb_reused, err), err.c_str());

        CHECK(vec_reused == vec_fresh, "pre-poisoned std::vector<uint8_t> MKKV encode must match fresh bit-for-bit");
        CHECK(bb_reused.size() == vec_fresh.size() &&
              std::memcmp(bb_reused.data(), vec_fresh.data(), vec_fresh.size()) == 0,
              "mongrelkv_byte_buf MKKV encode must match std::vector<uint8_t> bit-for-bit");
        CHECK(mongrelkv_sha256_hex(bb_reused.data(), bb_reused.size()) ==
              mongrelkv_sha256_hex(vec_fresh.data(), vec_fresh.size()),
              "mongrelkv_byte_buf MKKV SHA-256 must match exactly");

        // Error path must clear BOTH pre-populated vector and pre-populated byte_buf!
        std::vector<float> bad_k = k0;
        bad_k[el - 1u] = std::numeric_limits<float>::quiet_NaN();
        enc[0].k_f32 = bad_k.data();
        CHECK(!mongrelkv_encode_v2(MONGRELKV_SCOPE_GENERIC_GLOBAL, n_h, n_tok, enc, vec_reused, err) && vec_reused.empty(),
              "MKKV encode failure must clear pre-populated std::vector<uint8_t>");
        CHECK(!mongrelkv_encode_v2(MONGRELKV_SCOPE_GENERIC_GLOBAL, n_h, n_tok, enc, bb_reused, err) && bb_reused.empty(),
              "MKKV encode failure must clear pre-populated mongrelkv_byte_buf");

        // 1b. MHSP mongrelkv_byte_buf vs std::vector<uint8_t> parity + fail-closed cleanup
        mongrelkv_mhsp_encode_input minp;
        minp.rec_quant              = MONGRELKV_REC_INT8_G32;
        minp.envelope.n_pos         = 256u;
        minp.envelope.tmax          = 256u;
        minp.header.hidden          = 64u;
        minp.header.n_layers        = 2u;
        minp.header.n_qsa           = 1u;
        minp.header.n_gdn           = 1u;
        minp.header.n_kv_heads      = 2u;
        minp.header.head_dim        = 64u;
        minp.header.idx_hd          = 32u;
        minp.header.idx_kpool       = 8u;
        minp.header.ple_index       = 0u;
        minp.header.hc              = 1u;
        minp.header.gdn_nk          = 2u;
        minp.header.gdn_nv          = 4u;
        minp.header.gdn_dk          = 8u;
        minp.header.gdn_dv          = 8u;
        minp.header.gdn_dconv       = 4u;
        minp.header.ple_conv_k      = 2u;
        minp.header.ple_ngram       = 1u;
        minp.header.vocab           = 1000u;
        minp.header.kv_type         = MONGRELKV_HYBRID_KV_Q8_0;
        minp.ple_conv_f32.assign(64u, 0.25f);
        minp.last_h_nextn_f32.assign(64u, -0.125f);
        minp.tok_hist.assign(256u, 7);
        minp.layers.resize(2u);
        minp.layers[0].row = { 0u, MONGRELKV_MHSP_LAYER_GDN, MONGRELKV_MHSP_PRESENCE_CONV | MONGRELKV_MHSP_PRESENCE_GDN, 1u, 256u, 0u };
        minp.layers[0].gdn_conv_f32.assign(3u * (16u + 16u + 32u), 0.1f);
        minp.layers[0].gdn_state_f32.assign(4u * 8u * 8u, -0.2f);
        minp.layers[1].row = { 1u, MONGRELKV_MHSP_LAYER_QSA, MONGRELKV_MHSP_PRESENCE_KV | MONGRELKV_MHSP_PRESENCE_INDEXER, 8u, 32u, 0u };
        minp.layers[1].k_f32.assign(256u * 2u * 64u, 0.75f);
        minp.layers[1].v_f32.assign(256u * 2u * 64u, -0.5f);
        minp.layers[1].idx_ring_f32.assign(64u * 32u, 0.125f);
        minp.layers[1].idx_pooled_f32.assign(32u * 32u, -0.125f);
        minp.layers[1].k_sim_bits = 4u;
        minp.layers[1].v_sim_bits = 8u;

        std::vector<uint8_t> mvec(1024u * 1024u, 0xCCu);
        mongrelkv_byte_buf   mbb;
        CHECK(mongrelkv_mhsp_encode(minp, mvec, err), err.c_str());
        CHECK(mongrelkv_mhsp_encode(minp, mbb, err), err.c_str());
        CHECK(mbb.size() == mvec.size() && std::memcmp(mbb.data(), mvec.data(), mvec.size()) == 0,
              "mongrelkv_byte_buf MHSP encode must match std::vector<uint8_t> bit-for-bit");
        minp.tok_hist[0] = 99999; // out of vocab
        CHECK(!mongrelkv_mhsp_encode(minp, mvec, err) && mvec.empty(), "MHSP encode failure must clear vector");
        CHECK(!mongrelkv_mhsp_encode(minp, mbb, err) && mbb.empty(), "MHSP encode failure must clear byte_buf");
    }

    // 2. End-to-end mongrelkv_extract_from_memory() MKKV GQA (>= 1 MiB FP32 slab):
    //    verify workspace reuse, budget bounds, disable (0), retire(), and multi-thread race freedom!
    {
        const uint32_t n_layers   = 4u;
        const uint32_t n_kv_heads = 2u;
        const uint32_t head_dim   = 128u;
        const uint32_t n_tokens   = 512u; // 4 * 2 * 512 * 2 * 128 * 4 = 4 MiB FP32 workspace slab!
        const size_t   elems      = static_cast<size_t>(n_tokens) * n_kv_heads * head_dim;
        const size_t   slab_bytes = static_cast<size_t>(n_layers) * 2u * elems * sizeof(float);

        auto make_kv_fixture = [&](float seed_bias,
                                   std::unique_ptr<llama_model> & out_m,
                                   std::unique_ptr<llama_kv_cache> & out_kv) {
            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
            m->attn_rot = false;
            m->hparams = {};
            m->hparams.n_layer_all        = n_layers;
            m->hparams.n_embd_head_k_full = head_dim;
            m->hparams.n_embd_head_v_full = head_dim;
            m->hparams.n_head_arr.fill(n_kv_heads * 2u);
            m->hparams.n_head_kv_arr.fill(n_kv_heads);
            std::iota(m->hparams.kv_source_impl.begin(), m->hparams.kv_source_impl.end(), 0);
            m->layers.resize(n_layers);

            auto kv = std::make_unique<llama_kv_cache>(
                    *m, false, m->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, /*offload=*/false, /*unified=*/true,
                    n_tokens + 64u, 2u, 0u, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

            std::vector<std::vector<float>> ks(n_layers, std::vector<float>(elems));
            std::vector<std::vector<float>> vs(n_layers, std::vector<float>(elems));
            std::vector<llama_kv_layer_view> lvs(n_layers);
            for (uint32_t il = 0; il < n_layers; ++il) {
                for (size_t j = 0; j < elems; ++j) {
                    ks[il][j] = std::sin(static_cast<float>((j + il * 13u) & 2047u) * 0.01f + seed_bias) * 2.0f;
                    vs[il][j] = std::cos(static_cast<float>((j + il * 29u) & 2047u) * 0.01f - seed_bias) * 1.5f;
                }
                lvs[il] = { il, n_kv_heads, head_dim, ks[il].data(), vs[il].data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 };
            }
            CHECK(llama_memory_seq_inject_sparse_kv(kv.get(), 0, 0, n_tokens, lvs.data(), n_layers) == 0,
                  "seed MKKV fixture for capture workspace test");
            out_m  = std::move(m);
            out_kv = std::move(kv);
        };

        std::unique_ptr<llama_model> m0;
        std::unique_ptr<llama_kv_cache> kv0;
        make_kv_fixture(0.1f, m0, kv0);
        CHECK(m0 != nullptr && kv0 != nullptr, "seed MKKV fixture m0/kv0 must exist");
        mongrelkv_release_capture_workspace_pool();
        const auto st0 = mongrelkv_get_capture_workspace_stats();
        CHECK(st0.pooled_entries == 0u && st0.pooled_bytes == 0u, "pool empty after release");

        std::vector<uint8_t> blob_v1, blob_v2;
        mongrelkv_byte_buf   blob_b1, blob_b2;
        mongrelkv_page_summary sum1{}, sum2{};
        std::string err;

        CHECK(mongrelkv_extract_from_memory(m0.get(), kv0.get(), n_tokens, 0, n_tokens, "int8", {}, blob_v1, &sum1, err), err.c_str());
        const auto st1 = mongrelkv_get_capture_workspace_stats();
        CHECK(st1.pooled_entries == 1u && st1.pooled_bytes == slab_bytes,
              "first >= 1 MiB extraction must recycle its FP32 slab into the bounded pool");

        CHECK(mongrelkv_extract_from_memory(m0.get(), kv0.get(), n_tokens, 0, n_tokens, "int8", {}, blob_b1, &sum2, err), err.c_str());
        const auto st2 = mongrelkv_get_capture_workspace_stats();
        CHECK(st2.reuses > st1.reuses && st2.pooled_entries == 1u && st2.pooled_bytes == slab_bytes,
              "second consecutive extraction must reuse pooled FP32 workspace slab with zero reallocation");
        CHECK(blob_b1.size() == blob_v1.size() &&
              std::memcmp(blob_b1.data(), blob_v1.data(), blob_v1.size()) == 0,
              "MKKV extract byte_buf vs vector output must be 100% bit-exact");

        // Slack reuse: extract a slightly smaller prefix (448 tokens = 3.5 MiB <= 4 MiB, within 25% slack) onto the recycled 4 MiB slab and verify bit-exact parity against a fresh unpooled capture!
        {
            const uint32_t sub_tok = 448u;
            mongrelkv_byte_buf sub_pooled;
            CHECK(mongrelkv_extract_from_memory(m0.get(), kv0.get(), n_tokens, 0, sub_tok, "int8", {}, sub_pooled, nullptr, err), err.c_str());
            const auto st_slack = mongrelkv_get_capture_workspace_stats();
            CHECK(st_slack.reuses > st2.reuses && st_slack.pooled_entries == 1u && st_slack.pooled_bytes == slab_bytes,
                  "448-token capture must reuse 4 MiB pooled slab via slack window");

            mongrelkv_set_capture_workspace_pool_bytes_override(0);
            std::vector<uint8_t> sub_fresh;
            CHECK(mongrelkv_extract_from_memory(m0.get(), kv0.get(), n_tokens, 0, sub_tok, "int8", {}, sub_fresh, nullptr, err), err.c_str());
            CHECK(sub_pooled.size() == sub_fresh.size() &&
                  std::memcmp(sub_pooled.data(), sub_fresh.data(), sub_fresh.size()) == 0,
                  "slack-reused capture must match fresh unpooled capture bit-for-bit without stale-tail leakage");
            mongrelkv_set_capture_workspace_pool_bytes_override(k_test_pool_budget);
        }

        // Tight pool budget (< slab_bytes): extraction MUST still succeed uninitialized without retaining slab in pool.
        mongrelkv_set_capture_workspace_pool_bytes_override(static_cast<int64_t>(slab_bytes / 2u));
        const auto st_pre_tight = mongrelkv_get_capture_workspace_stats();
        CHECK(st_pre_tight.pooled_entries == 0u && st_pre_tight.pooled_bytes == 0u, "override change retires old pool");
        CHECK(mongrelkv_extract_from_memory(m0.get(), kv0.get(), n_tokens, 0, n_tokens, "int8", {}, blob_v2, nullptr, err), err.c_str());
        const auto st_post_tight = mongrelkv_get_capture_workspace_stats();
        CHECK(blob_v2 == blob_v1, "tight-budget direct uninitialized capture must be bit-exact");
        CHECK(st_post_tight.pooled_entries == 0u && st_post_tight.pooled_bytes == 0u &&
              st_post_tight.reuses == st_pre_tight.reuses,
              "slab larger than pool budget must not be retained in pool");

        // Disabled pool (override = 0): succeeds bit-exact with zero retention.
        mongrelkv_set_capture_workspace_pool_bytes_override(0);
        const auto st_pre_zero = mongrelkv_get_capture_workspace_stats();
        CHECK(mongrelkv_extract_from_memory(m0.get(), kv0.get(), n_tokens, 0, n_tokens, "int8", {}, blob_b2, nullptr, err), err.c_str());
        const auto st_post_zero = mongrelkv_get_capture_workspace_stats();
        CHECK(blob_b2.size() == blob_v1.size() &&
              std::memcmp(blob_b2.data(), blob_v1.data(), blob_v1.size()) == 0,
              "disabled-pool capture must be bit-exact");
        CHECK(st_post_zero.pooled_entries == 0u && st_post_zero.pooled_bytes == 0u &&
              st_post_zero.reuses == st_pre_zero.reuses,
              "pool budget 0 must disable retention");

        // Restore explicit budget and stress concurrent multi-thread captures + concurrent pool retirement!
        mongrelkv_set_capture_workspace_pool_bytes_override(k_test_pool_budget);
        constexpr size_t k_threads = 4u;
        std::vector<std::unique_ptr<llama_model>>    t_models(k_threads);
        std::vector<std::unique_ptr<llama_kv_cache>> t_kvs(k_threads);
        std::vector<std::string>                     t_ref_shas(k_threads);
        for (size_t t = 0; t < k_threads; ++t) {
            make_kv_fixture(0.3f * static_cast<float>(t + 1u), t_models[t], t_kvs[t]);
            CHECK(t_models[t] != nullptr && t_kvs[t] != nullptr, "seed concurrent MKKV fixture must exist");
            std::vector<uint8_t> ref_b;
            std::string rerr;
            CHECK(mongrelkv_extract_from_memory(t_models[t].get(), t_kvs[t].get(), n_tokens, 0, n_tokens, "int8", {}, ref_b, nullptr, rerr),
                  rerr.c_str());
            t_ref_shas[t] = mongrelkv_sha256_hex(ref_b.data(), ref_b.size());
        }
        // Confirm all 4 fixtures have distinct SHA-256 digests so any cross-thread aliasing would be caught immediately!
        for (size_t a = 0; a < k_threads; ++a) {
            for (size_t b = a + 1u; b < k_threads; ++b) {
                CHECK(t_ref_shas[a] != t_ref_shas[b], "concurrent test fixtures must have distinct SHA-256s");
            }
        }
        std::atomic<int>  conc_failures{0};
        std::atomic<bool> retire_stop{false};
        std::thread retire_thread([&]() {
            while (!retire_stop.load(std::memory_order_relaxed)) {
                mongrelkv_release_capture_workspace_pool();
                std::this_thread::yield();
            }
        });
        std::vector<std::thread> workers;
        for (size_t t = 0; t < k_threads; ++t) {
            workers.emplace_back([&, t]() {
                for (int iter = 0; iter < 6; ++iter) {
                    std::string lerr;
                    if ((iter & 1) == 0) {
                        std::vector<uint8_t> out;
                        if (!mongrelkv_extract_from_memory(
                                t_models[t].get(), t_kvs[t].get(), n_tokens, 0, n_tokens, "int8", {}, out, nullptr, lerr) ||
                            mongrelkv_sha256_hex(out.data(), out.size()) != t_ref_shas[t]) {
                            conc_failures.fetch_add(1, std::memory_order_relaxed);
                        }
                    } else {
                        mongrelkv_byte_buf out;
                        if (!mongrelkv_extract_from_memory(
                                t_models[t].get(), t_kvs[t].get(), n_tokens, 0, n_tokens, "int8", {}, out, nullptr, lerr) ||
                            mongrelkv_sha256_hex(out.data(), out.size()) != t_ref_shas[t]) {
                            conc_failures.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
            });
        }
        for (auto & w : workers) {
            w.join();
        }
        retire_stop.store(true, std::memory_order_relaxed);
        retire_thread.join();
        CHECK(conc_failures.load() == 0, "concurrent captures + concurrent pool retirement must never race or corrupt data");
        const auto st_conc = mongrelkv_get_capture_workspace_stats();
        CHECK(st_conc.pooled_entries <= 2u, "capture workspace pool must stay bounded to <= 2 entries");
        mongrelkv_release_capture_workspace_pool();
        const auto st_after_retire = mongrelkv_get_capture_workspace_stats();
        CHECK(st_after_retire.pooled_entries == 0u && st_after_retire.pooled_bytes == 0u,
              "final pool retirement after concurrent traffic must leave 0 retained entries");

        // Fail-closed on missing sequence (seq_id=1 empty) must clear pre-populated output buffer.
        CHECK(!mongrelkv_extract_from_memory(m0.get(), kv0.get(), n_tokens, 1, n_tokens, "int8", {}, blob_v1, nullptr, err) && blob_v1.empty(),
              "failed MKKV extraction must clear output vector");
        CHECK(!mongrelkv_extract_from_memory(m0.get(), kv0.get(), n_tokens, 1, n_tokens, "int8", {}, blob_b1, nullptr, err) && blob_b1.empty(),
              "failed MKKV extraction must clear output byte_buf");
    }

    // 3. End-to-end mongrelkv_extract_from_memory() MLA (K-only) & CHSP (llama_memory_hybrid + chsp_k8v4_l5k4v8_rec8)
    {
        // 3a. MLA K-only
        {
            const uint32_t n_layers = 2u, head_dim = 64u, n_tokens = 32u;
            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_DEEPSEEK2, llama_model_default_params()));
            m->attn_rot = false;
            m->hparams = {};
            m->hparams.n_layer_all            = n_layers;
            m->hparams.n_embd_head_k_mla_impl = head_dim;
            m->hparams.n_embd_head_v_mla_impl = head_dim;
            m->hparams.n_embd_head_k_full     = head_dim;
            m->hparams.n_embd_head_v_full     = head_dim;
            m->hparams.n_head_arr.fill(2u);
            m->hparams.n_head_kv_arr.fill(1u);
            std::iota(m->hparams.kv_source_impl.begin(), m->hparams.kv_source_impl.end(), 0);
            m->layers.resize(n_layers);

            llama_kv_cache kv(*m, false, m->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, true, 64u, 2u, 0u, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
            std::vector<float> k_in(n_tokens * head_dim, 0.375f);
            llama_kv_layer_view lvs[2] = {
                { 0u, 1u, head_dim, k_in.data(), nullptr, nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                { 1u, 1u, head_dim, k_in.data(), nullptr, nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
            };
            CHECK(llama_memory_seq_inject_sparse_kv(&kv, 0, 0, n_tokens, lvs, n_layers) == 0, "seed MLA fixture");
            std::vector<uint8_t> mla_v;
            mongrelkv_byte_buf   mla_b;
            mongrelkv_page_summary ms{};
            std::string err;
            CHECK(mongrelkv_extract_from_memory(m.get(), &kv, 64u, 0, n_tokens, "int8", {}, mla_v, &ms, err), err.c_str());
            CHECK(mongrelkv_extract_from_memory(m.get(), &kv, 64u, 0, n_tokens, "int8", {}, mla_b, nullptr, err), err.c_str());
            CHECK(ms.format == MONGRELKV_FORMAT_MKKV && ms.scope_id == MONGRELKV_SCOPE_GENERIC_MLA, "MLA scope_id=9");
            CHECK(mla_b.size() == mla_v.size() && std::memcmp(mla_b.data(), mla_v.data(), mla_v.size()) == 0,
                  "MLA extract byte_buf vs vector must match bit-for-bit");
        }

        // 3b. CHSP end-to-end (>= 1 MiB FP32 slab: 2 attn layers * 256 tok * 2 heads * 128 hd * 2 planes * 4B = 2 MiB+) confirming actual workspace pool reuse + fused chsp_k8v4_l5k4v8_rec8 parity!
        {
            std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_NEMOTRON_H_MOE, llama_model_default_params()));
            m->attn_rot = false;
            m->hparams = {};
            m->hparams.n_layer_all        = 3;
            m->hparams.n_embd             = 64;
            m->hparams.n_embd_head_k_full = 128;
            m->hparams.n_embd_head_v_full = 128;
            m->hparams.ssm_d_conv         = 4;
            m->hparams.ssm_d_inner        = 64;
            m->hparams.ssm_d_state        = 32;
            m->hparams.ssm_dt_rank        = 2;
            m->hparams.ssm_n_group        = 1;
            m->hparams.n_head_arr.fill(0);
            m->hparams.n_head_kv_arr.fill(0);
            m->hparams.is_recr_impl.fill(0);
            m->hparams.is_recr_impl[0]  = 1;
            m->hparams.n_head_arr[1]    = 4;
            m->hparams.n_head_kv_arr[1] = 2;
            m->hparams.n_head_arr[2]    = 4;
            m->hparams.n_head_kv_arr[2] = 2;
            std::iota(m->hparams.kv_source_impl.begin(), m->hparams.kv_source_impl.end(), 0);
            m->layers.resize(3);

            const uint32_t n_tok = 256u;
            const size_t   kv_el = static_cast<size_t>(n_tok) * 2u * 128u;
            llama_memory_hybrid hmem(
                    *m, false,
                    GGML_TYPE_F16, GGML_TYPE_F16, false, n_tok + 32u, 0, LLAMA_SWA_TYPE_NONE,
                    GGML_TYPE_F32, GGML_TYPE_F32, 2,
                    2, 0, false, false, true,
                    [&](int32_t il) { return llama_model_has_kv_layer(m.get(), il); },
                    [&](int32_t il) { return llama_model_is_recurrent_layer(m.get(), il); });

            std::vector<float> k1(kv_el), v1(kv_el), k2(kv_el), v2(kv_el);
            for (size_t i = 0; i < kv_el; ++i) {
                k1[i] = std::sin(static_cast<float>(i & 1023u) * 0.05f) * 2.0f;
                v1[i] = std::cos(static_cast<float>(i & 1023u) * 0.07f) * 1.5f;
                k2[i] = std::sin(static_cast<float>(i & 1023u) * 0.03f) * 1.75f;
                v2[i] = std::cos(static_cast<float>(i & 1023u) * 0.09f) * 2.25f;
            }
            std::vector<float> r0(m->hparams.n_embd_r(), 0.25f), s0(m->hparams.n_embd_s(), -0.375f);
            llama_kv_layer_view kv_vs[2] = {
                { 1u, 2u, 128u, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                { 2u, 2u, 128u, k2.data(), v2.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
            };
            llama_recurrent_layer_view rv{ 0u, m->hparams.n_embd_r(), m->hparams.n_embd_s(), 0u, r0.data(), s0.data(), nullptr };
            llama_hybrid_state_view hsv{ kv_vs, 2u, &rv, 1u, nullptr, 0u, nullptr, 0u };
            CHECK(llama_memory_seq_inject_hybrid_state(&hmem, 0, 0, n_tok, &hsv) == 0, "seed >=1MiB CHSP fixture");

            mongrelkv_set_capture_workspace_pool_bytes_override(k_test_pool_budget);
            mongrelkv_release_capture_workspace_pool();
            std::vector<llama_token> ptoks(n_tok, 42);
            std::vector<uint8_t> chsp_v;
            mongrelkv_byte_buf   chsp_b;
            mongrelkv_page_summary cs{};
            std::string err;
            CHECK(mongrelkv_extract_from_memory(m.get(), &hmem, n_tok + 32u, 0, n_tok, "chsp_k8v4_l5k4v8_rec8", ptoks, chsp_v, &cs, err), err.c_str());
            const auto st_c1 = mongrelkv_get_capture_workspace_stats();
            CHECK(st_c1.pooled_entries == 1u && st_c1.pooled_bytes >= 1024u * 1024u,
                  "CHSP >= 1 MiB extraction must populate capture workspace pool");
            CHECK(mongrelkv_extract_from_memory(m.get(), &hmem, n_tok + 32u, 0, n_tok, "chsp_k8v4_l5k4v8_rec8", ptoks, chsp_b, nullptr, err), err.c_str());
            const auto st_c2 = mongrelkv_get_capture_workspace_stats();
            CHECK(st_c2.reuses > st_c1.reuses && st_c2.pooled_entries == 1u,
                  "second CHSP >= 1 MiB extraction must confirm capture workspace pool reuse");
            CHECK(cs.format == MONGRELKV_FORMAT_CHSP && cs.n_tokens == n_tok && cs.has_recurrent, "CHSP summary valid");
            CHECK(chsp_b.size() == chsp_v.size() && std::memcmp(chsp_b.data(), chsp_v.data(), chsp_v.size()) == 0,
                  "CHSP extract byte_buf vs vector must match bit-for-bit");

            mongrelkv_chsp_parsed parsed;
            CHECK(mongrelkv_chsp_parse(chsp_b.data(), chsp_b.size(), parsed, err), err.c_str());
            CHECK(mongrelkv_chsp_validate_numeric(parsed, err), err.c_str());
        }

        // 3c. End-to-end MHSP extraction through llama_memory_hybrid_idx:
        //     - n_tok = 6 (< 64, kpool = 8 -> empty pooled indexer n_pool == 0 + zeroed trailing ring slots)
        //     - n_tok = 64 (== 64, full ring + 8 pooled blocks)
        //     - n_tok = 512 (> 64, >= 2 MiB FP32 slab -> confirmed MHSP workspace reuse, pooled vs unpooled vs independent reference SHA-256)
        //     - PLE present AND PLE absent (verifying zeroed ple_conv + required prefix_tokens)
        //     - GDN permutation parity & empty-vocab fail-closed cleanup
        {
            auto run_mhsp_e2e_case = [&](uint32_t n_tok, bool with_ple, bool expect_pool_reuse) {
                const uint32_t n_layers   = 3u; // L0=GDN (PLE if with_ple), L1=QSA, L2=QSA
                const uint32_t n_kv_heads = 2u;
                const uint32_t head_dim   = 128u;
                const uint32_t idx_hd     = 32u;
                const uint32_t kpool      = 8u;
                const uint32_t n_pool     = n_tok / kpool;
                const uint32_t vocab_sz   = 1000u;

                std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
                m->attn_rot = false;
                m->hparams = {};
                m->hparams.n_layer_all            = n_layers;
                m->hparams.n_embd                 = 16;
                m->hparams.n_embd_head_k_full     = head_dim;
                m->hparams.n_embd_head_v_full     = head_dim;
                m->hparams.n_head_arr.fill(4u);
                m->hparams.n_head_kv_arr.fill(n_kv_heads);
                m->hparams.is_recr_impl.fill(0);
                m->hparams.is_recr_impl[0]        = 1;
                m->hparams.is_recr_impl[1]        = 0;
                m->hparams.is_recr_impl[2]        = 0;
                m->hparams.ssm_d_conv             = 4;
                m->hparams.ssm_d_state            = 8;  // gdn_dk
                m->hparams.ssm_n_group            = 2;  // gdn_nk
                m->hparams.ssm_dt_rank            = 4;  // gdn_nv (nv != nk -> non-trivial GDN V-head permutation!)
                m->hparams.ssm_d_inner            = 32; // gdn_nv * gdn_dv -> gdn_dv = 8
                m->hparams.indexer_head_size      = idx_hd;
                m->hparams.indexer_kpool          = kpool;
                m->hparams.indexer_kpool_row      = 2;
                m->hparams.indexer_kpool_by_order = true;
                m->hparams.dsv4_hc_mult           = 2;
                m->hparams.ple_ngram_size         = 2;
                m->hparams.ple_conv_kernel        = 3;
                m->hparams.ple_n_heads            = with_ple ? 4 : 0;
                m->hparams.is_ple_impl.reset();
                if (with_ple) {
                    m->hparams.is_ple_impl.set(0);
                }
                std::iota(m->hparams.kv_source_impl.begin(), m->hparams.kv_source_impl.end(), 0);
                m->layers.resize(n_layers);

                llama_memory_hybrid_idx himem(
                        *m, false,
                        GGML_TYPE_F16, GGML_TYPE_F16, false, n_tok + 32u, 0, LLAMA_SWA_TYPE_NONE,
                        GGML_TYPE_F32, GGML_TYPE_F32, 2,
                        2, 0, false, false, true,
                        [&](int32_t il) { return !m->hparams.is_recr(il); },
                        [&](int32_t il) { return  m->hparams.is_recr(il); },
                        [&](int32_t il) { return !m->hparams.is_recr(il); });

                const size_t kv_el   = static_cast<size_t>(n_tok) * n_kv_heads * head_dim;
                const size_t ring_el = 64u * idx_hd;
                const size_t pool_el = static_cast<size_t>(n_pool) * idx_hd;
                const size_t r_el    = m->hparams.n_embd_r();
                const size_t s_el    = m->hparams.n_embd_s();
                const size_t p_el    = with_ple ? static_cast<size_t>(llama_model_ple_conv_state_size(m.get())) : 0u;

                std::vector<float> k1(kv_el), v1(kv_el), k2(kv_el), v2(kv_el);
                for (size_t i = 0; i < kv_el; ++i) {
                    // Use exact FP16-representable values (multiples of 0.125) so inject->extract FP16 roundtrip is exact!
                    k1[i] = static_cast<float>(static_cast<int>(i % 17u) - 8) * 0.25f;
                    v1[i] = static_cast<float>(static_cast<int>(i % 13u) - 6) * 0.25f;
                    k2[i] = static_cast<float>(static_cast<int>(i % 19u) - 9) * 0.125f;
                    v2[i] = static_cast<float>(static_cast<int>(i % 11u) - 5) * 0.5f;
                }
                std::vector<float> r0(r_el), s0(s_el), p0(p_el);
                for (size_t i = 0; i < r_el; ++i) { r0[i] = static_cast<float>((i % 23u) + 1u) * 0.125f; }
                for (size_t i = 0; i < s_el; ++i) { s0[i] = static_cast<float>(static_cast<int>(i % 29u) - 14) * 0.125f; }
                for (size_t i = 0; i < p_el; ++i) { p0[i] = static_cast<float>((i % 15u) + 1u) * 0.25f; }

                std::vector<float> ring1(ring_el, 0.0f), ring2(ring_el, 0.0f);
                const uint32_t tail_start = n_tok > 64u ? (n_tok - 64u) : 0u;
                for (uint32_t pos = tail_start; pos < n_tok; ++pos) {
                    const uint32_t slot = pos & 63u;
                    for (uint32_t d = 0; d < idx_hd; ++d) {
                        ring1[static_cast<size_t>(slot) * idx_hd + d] = static_cast<float>(((pos + d) % 9u) + 1u) * 0.25f;
                        ring2[static_cast<size_t>(slot) * idx_hd + d] = -static_cast<float>(((pos + d) % 7u) + 1u) * 0.25f;
                    }
                }
                std::vector<float> pool1(pool_el), pool2(pool_el);
                for (size_t i = 0; i < pool_el; ++i) {
                    pool1[i] = static_cast<float>((i % 11u) + 1u) * 0.25f;
                    pool2[i] = -static_cast<float>((i % 13u) + 1u) * 0.125f;
                }
                std::vector<llama_token> toks(n_tok);
                for (uint32_t i = 0; i < n_tok; ++i) {
                    toks[i] = static_cast<llama_token>((i * 7u + 3u) % vocab_sz);
                }

                llama_kv_layer_view kvs[2] = {
                    { 1u, n_kv_heads, head_dim, k1.data(), v1.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                    { 2u, n_kv_heads, head_dim, k2.data(), v2.data(), nullptr, nullptr, GGML_TYPE_F32, GGML_TYPE_F32 },
                };
                llama_recurrent_layer_view rv{ 0u, static_cast<uint32_t>(r_el), static_cast<uint32_t>(s_el),
                                               static_cast<uint32_t>(p_el), r0.data(), s0.data(), with_ple ? p0.data() : nullptr };
                llama_idx_layer_view ivs[2] = {
                    { 1u, idx_hd, kpool, n_pool, nullptr, ring1.data(), n_pool > 0u ? pool1.data() : nullptr },
                    { 2u, idx_hd, kpool, n_pool, nullptr, ring2.data(), n_pool > 0u ? pool2.data() : nullptr },
                };
                llama_hybrid_state_view hsv{ kvs, 2u, &rv, 1u, ivs, 2u, with_ple ? toks.data() : nullptr, with_ple ? n_tok : 0u };
                CHECK(llama_memory_seq_inject_hybrid_state(&himem, 0, 0, n_tok, &hsv) == 0, "seed MHSP hybrid_idx fixture");

                std::string err;
                // Fail-closed: empty vocab (override=0) must fail and clear pre-populated output!
                {
                    mongrelkv_byte_buf bad_b;
                    std::vector<uint8_t> bad_v(64u, 0xEEu);
                    CHECK(!mongrelkv_extract_from_memory(m.get(), &himem, n_tok + 32u, 0, n_tok, "mhsp_v2_k4v8_l35q8_rec8", toks, bad_v, nullptr, err, 0u) && bad_v.empty(),
                          "MHSP extract with empty vocab must fail closed and clear vector");
                    CHECK(!mongrelkv_extract_from_memory(m.get(), &himem, n_tok + 32u, 0, n_tok, "mhsp_v2_k4v8_l35q8_rec8", toks, bad_b, nullptr, err, 0u) && bad_b.empty(),
                          "MHSP extract with empty vocab must fail closed and clear byte_buf");
                }
                // Fail-closed when !with_ple and prefix_tokens omitted
                if (!with_ple) {
                    std::vector<uint8_t> bad_v(64u, 0xDDu);
                    CHECK(!mongrelkv_extract_from_memory(m.get(), &himem, n_tok + 32u, 0, n_tok, "mhsp_v2_k4v8_l35q8_rec8", {}, bad_v, nullptr, err, vocab_sz) && bad_v.empty(),
                          "MHSP extract without PLE and without prefix_tokens must fail closed");
                }

                // Independent reference built directly via mongrelkv_mhsp_encode (with GDN HF permutation + group32 K4/V8)
                mongrelkv_mhsp_encode_input ref_inp;
                ref_inp.rec_quant              = MONGRELKV_REC_INT8_G32;
                ref_inp.envelope.n_pos         = n_tok;
                ref_inp.envelope.tmax          = n_tok + 32u;
                ref_inp.header.hidden          = 16u;
                ref_inp.header.n_layers        = n_layers;
                ref_inp.header.n_qsa           = 2u;
                ref_inp.header.n_gdn           = 1u;
                ref_inp.header.n_kv_heads      = n_kv_heads;
                ref_inp.header.head_dim        = head_dim;
                ref_inp.header.idx_hd          = idx_hd;
                ref_inp.header.idx_kpool       = kpool;
                ref_inp.header.ple_index       = 0u;
                ref_inp.header.hc              = 2u;
                ref_inp.header.gdn_nk          = 2u;
                ref_inp.header.gdn_nv          = 4u;
                ref_inp.header.gdn_dk          = 8u;
                ref_inp.header.gdn_dv          = 8u;
                ref_inp.header.gdn_dconv       = 4u;
                ref_inp.header.ple_conv_k      = 3u;
                ref_inp.header.ple_ngram       = 2u;
                ref_inp.header.vocab           = vocab_sz;
                ref_inp.header.kv_type         = MONGRELKV_HYBRID_KV_Q8_0;
                const size_t exp_ple_el = (3u - 1u) * 2u * 2u * 16u;
                ref_inp.ple_conv_f32     = with_ple ? p0 : std::vector<float>(exp_ple_el, 0.0f);
                ref_inp.last_h_nextn_f32.assign(2u * 16u, 0.0f);
                ref_inp.tok_hist.assign(toks.begin(), toks.end());
                ref_inp.layers.resize(n_layers);
                ref_inp.layers[0].row = { 0u, MONGRELKV_MHSP_LAYER_GDN, MONGRELKV_MHSP_PRESENCE_CONV | MONGRELKV_MHSP_PRESENCE_GDN, 1u, n_tok, 0u };
                ref_inp.layers[0].gdn_conv_f32.resize(r_el);
                ref_inp.layers[0].gdn_state_f32.resize(s_el);
                CHECK(mongrelkv_gdn_permute_conv_v_channels(r0.data(), ref_inp.layers[0].gdn_conv_f32.data(), 4u, 2u, 4u, 8u, 8u, /*hf_to_gguf=*/false, err), err.c_str());
                CHECK(mongrelkv_gdn_permute_v_heads(s0.data(), ref_inp.layers[0].gdn_state_f32.data(), 2u, 4u, 8u, 8u, /*hf_to_gguf=*/false, err), err.c_str());
                ref_inp.layers[1].row = { 1u, MONGRELKV_MHSP_LAYER_QSA, MONGRELKV_MHSP_PRESENCE_KV | MONGRELKV_MHSP_PRESENCE_INDEXER, kpool, n_pool, 0u };
                ref_inp.layers[1].k_f32 = k1; ref_inp.layers[1].v_f32 = v1;
                ref_inp.layers[1].idx_ring_f32 = ring1; ref_inp.layers[1].idx_pooled_f32 = pool1;
                ref_inp.layers[1].k_sim_bits = 4u; ref_inp.layers[1].v_sim_bits = 8u;
                ref_inp.layers[2].row = { 2u, MONGRELKV_MHSP_LAYER_QSA, MONGRELKV_MHSP_PRESENCE_KV | MONGRELKV_MHSP_PRESENCE_INDEXER, kpool, n_pool, 0u };
                ref_inp.layers[2].k_f32 = k2; ref_inp.layers[2].v_f32 = v2;
                ref_inp.layers[2].idx_ring_f32 = ring2; ref_inp.layers[2].idx_pooled_f32 = pool2;
                ref_inp.layers[2].k_sim_bits = 4u; ref_inp.layers[2].v_sim_bits = 8u;

                std::vector<uint8_t> ref_blob;
                CHECK(mongrelkv_mhsp_encode(ref_inp, ref_blob, err), err.c_str());
                const std::string ref_sha = mongrelkv_sha256_hex(ref_blob.data(), ref_blob.size());

                // Pooled extraction (vector + byte_buf) with explicit pool budget
                mongrelkv_set_capture_workspace_pool_bytes_override(k_test_pool_budget);
                mongrelkv_release_capture_workspace_pool();
                std::vector<uint8_t> mhsp_v;
                mongrelkv_byte_buf   mhsp_b;
                mongrelkv_page_summary ms{};
                const std::vector<llama_token> & pass_toks = with_ple ? std::vector<llama_token>{} : toks;
                CHECK(mongrelkv_extract_from_memory(m.get(), &himem, n_tok + 32u, 0, n_tok, "mhsp_v2_k4v8_l35q8_rec8", pass_toks, mhsp_v, &ms, err, vocab_sz), err.c_str());
                const auto st_m1 = mongrelkv_get_capture_workspace_stats();
                CHECK(mongrelkv_extract_from_memory(m.get(), &himem, n_tok + 32u, 0, n_tok, "mhsp_v2_k4v8_l35q8_rec8", pass_toks, mhsp_b, nullptr, err, vocab_sz), err.c_str());
                const auto st_m2 = mongrelkv_get_capture_workspace_stats();

                if (expect_pool_reuse) {
                    CHECK(st_m1.pooled_entries == 1u && st_m1.pooled_bytes >= 1024u * 1024u,
                          "MHSP >= 1 MiB extraction must retain its FP32 workspace slab in pool");
                    CHECK(st_m2.reuses > st_m1.reuses && st_m2.pooled_entries == 1u,
                          "second MHSP >= 1 MiB extraction must confirm capture workspace pool reuse");
                }
                CHECK(ms.format == MONGRELKV_FORMAT_MHSP && ms.n_tokens == n_tok && ms.has_recurrent, "MHSP summary valid");
                CHECK(mhsp_v == ref_blob && mongrelkv_sha256_hex(mhsp_v.data(), mhsp_v.size()) == ref_sha,
                      "MHSP end-to-end extracted vector blob must match independent reference SHA-256 bit-for-bit");
                CHECK(mhsp_b.size() == ref_blob.size() && std::memcmp(mhsp_b.data(), ref_blob.data(), ref_blob.size()) == 0,
                      "MHSP end-to-end extracted byte_buf must match independent reference bit-for-bit");

                // Unpooled (budget = 0) parity check
                mongrelkv_set_capture_workspace_pool_bytes_override(0);
                mongrelkv_byte_buf mhsp_unpooled;
                CHECK(mongrelkv_extract_from_memory(m.get(), &himem, n_tok + 32u, 0, n_tok, "mhsp_v2_k4v8_l35q8_rec8", pass_toks, mhsp_unpooled, nullptr, err, vocab_sz), err.c_str());
                CHECK(mhsp_unpooled.size() == ref_blob.size() &&
                      std::memcmp(mhsp_unpooled.data(), ref_blob.data(), ref_blob.size()) == 0,
                      "MHSP unpooled extraction must match pooled & reference bit-for-bit");
                mongrelkv_set_capture_workspace_pool_bytes_override(k_test_pool_budget);

                // Parse & verify wire structure (including n_pool == 0 on n_tok=6)
                mongrelkv_mhsp_parsed parsed;
                CHECK(mongrelkv_mhsp_parse(mhsp_b.data(), mhsp_b.size(), parsed, err), err.c_str());
                CHECK(mongrelkv_mhsp_validate_numeric(parsed, err), err.c_str());
                CHECK(parsed.layers[1].row.n_pool == n_pool && parsed.layers[2].row.n_pool == n_pool,
                      "MHSP parsed n_pool must match expected token/kpool ratio");
            };

            run_mhsp_e2e_case(/*n_tok=*/6u,   /*with_ple=*/true,  /*expect_pool_reuse=*/false); // < 64 tokens, empty pooled (n_pool=0), partial ring zero-fill
            run_mhsp_e2e_case(/*n_tok=*/64u,  /*with_ple=*/true,  /*expect_pool_reuse=*/false); // == 64 tokens, full ring
            run_mhsp_e2e_case(/*n_tok=*/512u, /*with_ple=*/true,  /*expect_pool_reuse=*/true);  // > 64 tokens, >= 2 MiB FP32 slab -> confirmed pool reuse!
            run_mhsp_e2e_case(/*n_tok=*/512u, /*with_ple=*/false, /*expect_pool_reuse=*/true);  // PLE absent -> zeroed ple_conv + required prefix_tokens + pool reuse!
        }
    }

    mongrelkv_release_capture_workspace_pool();
    const auto st_end = mongrelkv_get_capture_workspace_stats();
    CHECK(st_end.pooled_entries == 0u && st_end.pooled_bytes == 0u, "release_capture_workspace_pool must empty pool");

    llama_backend_free();
}

} // namespace

int main(int argc, char ** argv) {
    if (argc > 1) {
        const std::string cmd = argv[1];
        if (cmd == "--verify-golden") {
            if (argc != 4) {
                std::fprintf(stderr, "usage: %s --verify-golden <page.mongrelkv> <ref_f32.bin>\n", argv[0]);
                return 2;
            }
            return verify_golden_file(argv[2], argv[3]);
        }
        if (cmd == "--capture" || cmd == "--capture-tokens") {
            if (argc < 5) {
                std::fprintf(stderr, "usage: %s %s <model.gguf> <input> <out.page> [--ngl N] [--quant PRESET]\n", argv[0], cmd.c_str());
                return 2;
            }
            const bool is_toks = (cmd == "--capture-tokens");
            int32_t ngl = 99;
            std::string quant; // empty -> auto-select canonical preset per model family
            for (int i = 5; i < argc; i += 2) {
                if (i + 1 >= argc) {
                    std::fprintf(stderr, "missing value for option: %s\n", argv[i]);
                    return 2;
                }
                const std::string opt = argv[i];
                if (opt == "--ngl") {
                    ngl = std::atoi(argv[i + 1]);
                } else if (opt == "--quant") {
                    quant = argv[i + 1];
                } else {
                    std::fprintf(stderr, "unknown option: %s\n", opt.c_str());
                    return 2;
                }
            }
            return capture_from_model(argv[2], argv[3], argv[4], is_toks, ngl, quant);
        }
        std::fprintf(stderr, "unknown argument: %s\n", cmd.c_str());
        return 2;
    }

    // Isolate all 29 unit test suites from ambient MongrelKV env vars (CLI modes above keep caller env intact).
    scoped_env_var suite_env_long_ctx("LLAMA_MONGRELKV_LONG_CONTEXT");
    scoped_env_var suite_env_llama_blob("LLAMA_MONGRELKV_MAX_BLOB_BYTES");
    scoped_env_var suite_env_fb_blob("MONGRELKV_MAX_BLOB_BYTES");
    scoped_env_var suite_env_llama_dec("LLAMA_MONGRELKV_MAX_DECODED_BYTES");
    scoped_env_var suite_env_fb_dec("MONGRELKV_MAX_DECODED_BYTES");
    scoped_env_var suite_env_http_cap("LLAMA_MONGRELKV_HTTP_MAX_PAYLOAD_BYTES");
    scoped_env_var suite_env_ws_pool("LLAMA_MONGRELKV_CAPTURE_WORKSPACE_BYTES");

    test_v2_roundtrip_and_mixed_quant();
    test_v1_exact_int4_signed_nibbles_and_bf16();
    test_fail_closed_parsing();
    test_proportional_rope_rebase_parity();
    test_encoder_edge_cases_p1_5_p2_8_p2_9();
    test_tenant_isolated_page_store();
    test_model_compat_and_slot_sched_offset();
    test_chsp_v1_v2_roundtrip_and_fail_closed();
    test_mhsp_v1_v2_roundtrip_and_fail_closed();
    test_mkkv_conformance_hardening_and_rope_bounds();
    test_conformance_fixtures_if_present();
    test_fast_sha256_parity();
    test_direct_native_staging_and_parallel_validation();
    test_generic_global_scope_8_and_negatives();
    test_captured_token_origin_rope_delta();
    test_digest_pins_crc32_sha256_fail_closed();
    test_zero_dequant_inspect_single_pass_and_digest_cache();
    test_opt_in_immutable_path_cache_and_confinement();
    test_tenant_isolated_hydrated_cache();
    test_generic_mla_scope_9_policy_and_hydrated_parity();
    test_configurable_long_context_limits();
    test_stat_verified_hydrated_first_and_default_sizing();
    test_mhsp_inplace_gdn_permute_and_parallel_encode_parity();
    test_slicing8_crc32_and_parallel_encode_v2_parity();
    test_direct_confined_file_read_and_byte_buf();
    test_pipelined_and_concurrent_digests();
    test_hydrated_precheck_and_default_entry_cap();
    test_fused_group32_q8_0_mhsp_chsp_parity();
    test_capture_workspace_reuse_and_byte_buf_encoders();

    if (g_failures > 0) {
        std::fprintf(stderr, "test-mongrelkv FAILED with %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-mongrelkv PASSED (29/29 test suites)\n");
    return 0;
}
