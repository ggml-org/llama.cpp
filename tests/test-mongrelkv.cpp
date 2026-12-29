#include "server-mongrelkv.h"
#include "server-slot-sched.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"
#include "common.h"

#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

static int g_failures = 0;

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

static bool write_file_bytes(const std::string & path, const std::vector<uint8_t> & data) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    f.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
    return f.good();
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

    // Case 2: Partial rotary dim (head_dim=128, n_rot=64) + runtime freq_scale override (0.5)
    // across BOTH LLAMA_ROPE_TYPE_NEOX and LLAMA_ROPE_TYPE_NORM vs ggml_rope_ext!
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

    // P2-9: Small positive 1e-6 group underflow clamps to min positive FP16 subnormal (non-zero roundtrip!)
    // while explicit all-zero group stays exact zero.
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

// Capture a real MongrelKV v2 page from a loaded GGUF model by running llama_decode
// on token IDs (comma-separated file or raw text) and extracting layers [5, 11, 17, 23].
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

    // Extract canonical page (Bolt MKKV v2, Cascade 3 CHSP v1/v2, or Qwen4 MHSP v1/v2)
    const uint32_t n_tokens = static_cast<uint32_t>(tokens.size());
    std::vector<uint8_t> blob;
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
    if (!write_file_bytes(out_path, blob)) {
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

    // mongrelkv_encode_v2 upfront > 256 MiB rejection without encoding + clears out_blob on error
    {
        float dummy = 0.0f;
        // 4 layers * 2 * (n_tokens=400000 * 1 * 512 * 2 B BF16) >> 256 MiB
        std::vector<mongrelkv_layer_encode_input> huge = {
            {5,  512, MONGRELKV_QUANT_BF16, &dummy, &dummy},
            {11, 512, MONGRELKV_QUANT_BF16, &dummy, &dummy},
            {17, 512, MONGRELKV_QUANT_BF16, &dummy, &dummy},
            {23, 512, MONGRELKV_QUANT_BF16, &dummy, &dummy},
        };
        std::vector<uint8_t> out = { 1, 2, 3 };
        std::string err;
        CHECK(!mongrelkv_encode_v2(MONGRELKV_SCOPE_FA_5_11_17_23, 1, 400000u, huge, out, err), "oversized encode must fail upfront");
        CHECK(out.empty(), "out_blob must be cleared on encode error");
    }

    // mongrelkv_page_store::put() enforces MONGRELKV_MAX_DECODED_BYTES (400) directly
    // AND fast-rejects 507 on full store while preserving idempotent 200 retry!
    {
        // Build a synthetic valid int4_g32 blob whose decoded F32 > 512 MiB (e.g., 4 layers * 2 * 40000 * 1 * 512 * 4B = 655 MiB)
        // Wait: 40000 * 512 / 2 = 10.24 MB per tensor * 8 = ~82 MB wire (< 256 MiB) -> decoded F32 = 655 MiB (> 512 MiB)!
        // Use 20000 * 2 heads * 512 -> same 82 MB wire, 655 MiB decoded.
        const uint32_t nt = 34000u;
        const uint16_t nh = 1u;
        const uint16_t hd = 512u;
        const size_t data_len   = (size_t) nt * nh * hd / 2u;   // 8,704,000 B
        const size_t scales_len = ((size_t) nt * nh * hd / 32u) * 2u; // 1,088,000 B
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
        mongrelkv_page_store store(MONGRELKV_DEFAULT_CACHE_BYTES, 4u);
        std::shared_ptr<const mongrelkv_stored_page> out_p;
        std::string err;
        const int rc = store.put("t1", "ovf_dec", std::move(dec_ovf), out_p, err);
        CHECK(rc == 400, "put() must reject decoded_bytes > MONGRELKV_MAX_DECODED_BYTES with 400");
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

    // Slot 1 injected 120 physical MongrelKV cells (even if logical pos_offset was 4000!)
    // and has 29 undecoded prompt tokens.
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

    // When only MongrelKV slot 1 has cached cells (slot 0 has 0 cached cells), fall back to slot 1
    // (must count mkkv_n_tokens == 120, NOT skip as n_cached == 0!).
    const int victim_fb = sched.select_preempt_victim({s0, s1}, 0, {100, 29});
    CHECK(victim_fb == 1, "select_preempt_victim must count mkkv_n_tokens when no replayable victim exists");

    // P2-2: A paused slot needing 200 tokens CAN resume next to slot 1's 120 + 29 = 149 physical cells in n_ctx=500
    // (would have failed falsely if empty pos_offset gap 4000 were counted as occupied cells!),
    // while n_ctx=300 must still block resume (149 + 1 + 200 + 1 = 351 > 300).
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

    // 1. Recurrent int8_g32 codec edge cases matching student.py codec_probe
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
        inp.header.layer_pattern      = "M*EM*";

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
        CHECK(parsed.header.layer_pattern == "M*EM*", "CHSP layer_pattern mismatch");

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

            // [P1-1] Normative MHSP-v2.md §3 & §4.1 header / presence / pool_stride fail-closed checks
            // Header n_qsa + n_gdn != n_layers (n_qsa offset = 152 + 8)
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

static void test_conformance_fixtures_if_present() {
    const char * env_dir = std::getenv("MONGRELKV_CONFORMANCE_DIR");
    if (!env_dir || env_dir[0] == '\0') {
        return;
    }
    const std::string base(env_dir);
    std::string err;

    const char * pos_chsp[] = {
        "positive/chsp_v1.chsp",
        "positive/chsp_v2_bf16.chsp",
        "positive/chsp_v2_int8_g32.chsp",
    };
    for (const char * rel : pos_chsp) {
        const auto bytes = read_file_bytes(base + "/" + rel);
        CHECK(!bytes.empty(), (std::string("failed to read conformance fixture: ") + rel).c_str());
        mongrelkv_chsp_parsed p;
        CHECK(mongrelkv_chsp_parse(bytes.data(), bytes.size(), p, err), (std::string(rel) + ": " + err).c_str());
        CHECK(mongrelkv_chsp_validate_numeric(p, err), (std::string(rel) + ": " + err).c_str());
    }

    const char * pos_mhsp[] = {
        "positive/mhsp_v1.mhsp",
        "positive/mhsp_v2_bf16.mhsp",
        "positive/mhsp_v2_int8_g32.mhsp",
    };
    for (const char * rel : pos_mhsp) {
        const auto bytes = read_file_bytes(base + "/" + rel);
        CHECK(!bytes.empty(), (std::string("failed to read conformance fixture: ") + rel).c_str());
        mongrelkv_mhsp_parsed p;
        CHECK(mongrelkv_mhsp_parse(bytes.data(), bytes.size(), p, err), (std::string(rel) + ": " + err).c_str());
        CHECK(mongrelkv_mhsp_validate_numeric(p, err), (std::string(rel) + ": " + err).c_str());
    }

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
    std::printf("CONFORMANCE_HYBRID_FIXTURES_PASSED (6 positive + 17 negative)\n");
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

    test_v2_roundtrip_and_mixed_quant();
    test_v1_exact_int4_signed_nibbles_and_bf16();
    test_fail_closed_parsing();
    test_proportional_rope_rebase_parity();
    test_encoder_edge_cases_p1_5_p2_8_p2_9();
    test_tenant_isolated_page_store();
    test_model_compat_and_slot_sched_offset();
    test_chsp_v1_v2_roundtrip_and_fail_closed();
    test_mhsp_v1_v2_roundtrip_and_fail_closed();
    test_conformance_fixtures_if_present();

    if (g_failures > 0) {
        std::fprintf(stderr, "test-mongrelkv FAILED with %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-mongrelkv PASSED (10/10 test suites)\n");
    return 0;
}
