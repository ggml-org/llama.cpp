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

    // Extract fa_5_11_17_23 global layers
    const uint16_t lids[4] = {5, 11, 17, 23};
    const uint32_t n_tokens = static_cast<uint32_t>(tokens.size());
    const uint16_t n_kv_heads = static_cast<uint16_t>(llama_model_n_head_kv_layer(model, 5));
    const uint16_t head_dim   = static_cast<uint16_t>(llama_model_n_embd_head_k_layer(model, 5));
    const size_t   elems      = static_cast<size_t>(n_tokens) * n_kv_heads * head_dim;

    std::vector<std::vector<float>> k_bufs(4, std::vector<float>(elems));
    std::vector<std::vector<float>> v_bufs(4, std::vector<float>(elems));
    std::vector<llama_kv_layer_mut_view> mviews(4);
    for (int i = 0; i < 4; ++i) {
        mviews[i] = {lids[i], n_kv_heads, head_dim, k_bufs[i].data(), v_bufs[i].data()};
    }

    if (llama_context_memory_update(ctx, false) < 0) {
        std::fprintf(stderr, "llama_context_memory_update failed\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    llama_synchronize(ctx);
    if (llama_memory_seq_extract_sparse_kv(llama_get_memory(ctx), 0, 0, n_tokens, mviews.data(), 4) != 0) {
        std::fprintf(stderr, "llama_memory_seq_extract_sparse_kv failed\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    std::vector<mongrelkv_layer_encode_input> enc(4);
    for (int i = 0; i < 4; ++i) {
        mongrelkv_quant q = MONGRELKV_QUANT_INT4_G32;
        if (quant_preset == "bf16") {
            q = MONGRELKV_QUANT_BF16;
        } else if (quant_preset == "int8") {
            q = MONGRELKV_QUANT_INT8_G32;
        } else if (quant_preset == "l23q8_restq4") {
            q = (lids[i] == 23) ? MONGRELKV_QUANT_INT8_G32 : MONGRELKV_QUANT_INT4_G32;
        }
        enc[i] = {lids[i], head_dim, q, k_bufs[i].data(), v_bufs[i].data()};
    }

    std::vector<uint8_t> blob;
    std::string err;
    if (!mongrelkv_encode_v2(MONGRELKV_SCOPE_FA_5_11_17_23, n_kv_heads, n_tokens, enc, blob, err)) {
        std::fprintf(stderr, "mongrelkv_encode_v2 failed: %s\n", err.c_str());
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

    std::printf("{\"status\":\"ok\",\"n_tokens\":%u,\"n_layers\":4,\"n_kv_heads\":%u,\"head_dim\":%u,\"blob_bytes\":%zu,\"quant\":\"%s\",\"out_path\":\"%s\"}\n",
                n_tokens, n_kv_heads, head_dim, blob.size(), quant_preset.c_str(), out_path.c_str());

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
                std::fprintf(stderr, "usage: %s %s <model.gguf> <input> <out.mongrelkv> [--ngl N] [--quant bf16|int8|l23q8_restq4]\n", argv[0], cmd.c_str());
                return 2;
            }
            const bool is_toks = (cmd == "--capture-tokens");
            int32_t ngl = 99;
            std::string quant = "l23q8_restq4";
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

    if (g_failures > 0) {
        std::fprintf(stderr, "test-mongrelkv FAILED with %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-mongrelkv PASSED (7/7 test suites)\n");
    return 0;
}
