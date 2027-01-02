// Self-contained end-to-end GGUF test for universal baked d2t draft-vocabulary trimming:
//   1. llama: full vs I64 d2t vs I32 d2t (exact logits on kept IDs, exact -inf on OOV)
//   2. qwen2 with output.bias: verifies 1D output.bias auto-sizing alongside 2D output.weight
//   3. gemma3 (final_logit_softcapping = 30.0): proves build_logits() scatters AFTER softcap so OOV stays -inf
//   4. gemma2 (tied-embedding-only TENSOR_DUPLICATED path + softcap = 30.0): proves tied-only archs work via output.weight + d2t
//   5. Load-time validation refusals: duplicate ID, out-of-range ID, negative ID, invalid dtype (F32), oversized d2t

#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

static constexpr int32_t N_VOCAB  = 64;
static constexpr int32_t N_EMBD   = 32;
static constexpr int32_t N_FF     = 64;
static constexpr int32_t N_HEAD   = 2;
static constexpr int32_t N_HEAD_K = 2;
static constexpr int32_t HEAD_DIM = N_EMBD / N_HEAD;

struct synth_model {
    std::string arch;
    float softcap = 0.0f;
    bool has_output_bias = false;
    ggml_type d2t_type = GGML_TYPE_COUNT; // COUNT = full vocab (no d2t)
    std::vector<int64_t> d2t_ids;

    std::map<std::string, std::vector<float>> f32_weights;
};

static std::vector<float> make_weights(int64_t n, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> w(n);
    for (int64_t i = 0; i < n; ++i) {
        w[i] = dist(rng);
    }
    return w;
}

static std::vector<float> make_ones(int64_t n) {
    return std::vector<float>(n, 1.0f);
}

static void populate_weights(synth_model & sm) {
    sm.f32_weights["token_embd.weight"]       = make_weights(N_EMBD * N_VOCAB, 101, 0.35f);
    sm.f32_weights["output_norm.weight"]      = make_ones(N_EMBD);
    // For gemma2 (tied-embedding-only when untrimmed), reference output rows equal token_embd rows
    if (sm.arch == "gemma2") {
        sm.f32_weights["output.weight"]       = sm.f32_weights["token_embd.weight"];
    } else {
        sm.f32_weights["output.weight"]       = make_weights(N_EMBD * N_VOCAB, 102, 2.5f);
    }
    if (sm.has_output_bias) {
        sm.f32_weights["output.bias"]         = make_weights(N_VOCAB, 111, 0.7f);
    }
    sm.f32_weights["blk.0.attn_norm.weight"]   = make_ones(N_EMBD);
    sm.f32_weights["blk.0.attn_q.weight"]      = make_weights(N_EMBD * N_EMBD, 103, 0.15f);
    sm.f32_weights["blk.0.attn_k.weight"]      = make_weights(N_EMBD * N_EMBD, 104, 0.15f);
    sm.f32_weights["blk.0.attn_v.weight"]      = make_weights(N_EMBD * N_EMBD, 105, 0.15f);
    sm.f32_weights["blk.0.attn_output.weight"] = make_weights(N_EMBD * N_EMBD, 106, 0.15f);
    sm.f32_weights["blk.0.ffn_norm.weight"]    = make_ones(N_EMBD);
    sm.f32_weights["blk.0.ffn_gate.weight"]    = make_weights(N_EMBD * N_FF,   107, 0.15f);
    sm.f32_weights["blk.0.ffn_up.weight"]      = make_weights(N_EMBD * N_FF,   108, 0.15f);
    sm.f32_weights["blk.0.ffn_down.weight"]    = make_weights(N_FF   * N_EMBD, 109, 0.15f);
    if (sm.arch == "gemma2" || sm.arch == "gemma3") {
        sm.f32_weights["blk.0.post_attention_norm.weight"] = make_ones(N_EMBD);
        sm.f32_weights["blk.0.post_ffw_norm.weight"]       = make_ones(N_EMBD);
    }
    if (sm.arch == "gemma3") {
        sm.f32_weights["blk.0.attn_q_norm.weight"]         = make_ones(HEAD_DIM);
        sm.f32_weights["blk.0.attn_k_norm.weight"]         = make_ones(HEAD_DIM);
    }
}

static llama_model * load_synth_gguf(const synth_model & sm, int32_t n_gpu_layers) {
    gguf_context * meta = gguf_init_empty();
    gguf_set_val_str(meta, "general.architecture", sm.arch.c_str());
    gguf_set_val_u32(meta, (sm.arch + ".context_length").c_str(), 128);
    gguf_set_val_u32(meta, (sm.arch + ".embedding_length").c_str(), N_EMBD);
    gguf_set_val_u32(meta, (sm.arch + ".block_count").c_str(), 1);
    gguf_set_val_u32(meta, (sm.arch + ".feed_forward_length").c_str(), N_FF);
    gguf_set_val_u32(meta, (sm.arch + ".attention.head_count").c_str(), N_HEAD);
    gguf_set_val_u32(meta, (sm.arch + ".attention.head_count_kv").c_str(), N_HEAD_K);
    gguf_set_val_u32(meta, (sm.arch + ".attention.key_length").c_str(), HEAD_DIM);
    gguf_set_val_u32(meta, (sm.arch + ".attention.value_length").c_str(), HEAD_DIM);
    gguf_set_val_f32(meta, (sm.arch + ".attention.layer_norm_rms_epsilon").c_str(), 1e-6f);
    gguf_set_val_f32(meta, (sm.arch + ".rope.freq_base").c_str(), 10000.0f);
    if (sm.arch == "gemma2") {
        gguf_set_val_u32(meta, "gemma2.attention.sliding_window", 64);
        gguf_set_val_f32(meta, "gemma2.attn_logit_softcapping", 50.0f);
    }
    if (sm.softcap > 0.0f) {
        gguf_set_val_f32(meta, (sm.arch + ".final_logit_softcapping").c_str(), sm.softcap);
    }

    std::vector<std::string> tok_strs(N_VOCAB);
    std::vector<const char *> tok_ptrs(N_VOCAB);
    std::vector<float> scores(N_VOCAB, 0.0f);
    std::vector<int32_t> types(N_VOCAB, 1);
    for (int i = 0; i < N_VOCAB; ++i) {
        tok_strs[i] = "t" + std::to_string(i);
        tok_ptrs[i] = tok_strs[i].c_str();
    }
    gguf_set_val_str(meta, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(meta, "tokenizer.ggml.tokens", tok_ptrs.data(), N_VOCAB);
    gguf_set_arr_data(meta, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), N_VOCAB);
    gguf_set_arr_data(meta, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), N_VOCAB);

    // Allocate real tensor storage in ggml_context so gguf_write_to_file writes full GGUF binary
    ggml_init_params gip { /*mem_size=*/ 4 * 1024 * 1024, /*mem_buffer=*/ nullptr, /*no_alloc=*/ false };
    ggml_context * gctx = ggml_init(gip);

    auto add_1d = [&](const char * name, const std::vector<float> & data) {
        ggml_tensor * t = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, (int64_t) data.size());
        ggml_set_name(t, name);
        std::memcpy(t->data, data.data(), data.size() * sizeof(float));
        gguf_add_tensor(meta, t);
    };
    auto add_2d = [&](const char * name, int64_t n0, int64_t n1, const std::vector<float> & data) {
        GGML_ASSERT((int64_t) data.size() == n0 * n1);
        ggml_tensor * t = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name);
        std::memcpy(t->data, data.data(), data.size() * sizeof(float));
        gguf_add_tensor(meta, t);
    };

    const bool trimmed = (sm.d2t_type != GGML_TYPE_COUNT);
    add_2d("token_embd.weight", N_EMBD, N_VOCAB, sm.f32_weights.at("token_embd.weight"));
    add_1d("output_norm.weight", sm.f32_weights.at("output_norm.weight"));

    if (trimmed) {
        const auto & full = sm.f32_weights.at("output.weight");
        const size_t n_draft = sm.d2t_ids.size();
        std::vector<float> gathered(n_draft * N_EMBD);
        for (size_t r = 0; r < n_draft; ++r) {
            const int64_t src_row = (sm.d2t_ids[r] >= 0 && sm.d2t_ids[r] < N_VOCAB) ? sm.d2t_ids[r] : 0;
            std::memcpy(gathered.data() + r * N_EMBD, full.data() + src_row * N_EMBD, N_EMBD * sizeof(float));
        }
        add_2d("output.weight", N_EMBD, (int64_t) n_draft, gathered);
        if (sm.has_output_bias) {
            const auto & full_b = sm.f32_weights.at("output.bias");
            std::vector<float> gathered_b(n_draft);
            for (size_t r = 0; r < n_draft; ++r) {
                const int64_t src_row = (sm.d2t_ids[r] >= 0 && sm.d2t_ids[r] < N_VOCAB) ? sm.d2t_ids[r] : 0;
                gathered_b[r] = full_b[src_row];
            }
            add_1d("output.bias", gathered_b);
        }
    } else {
        if (sm.arch != "gemma2") {
            add_2d("output.weight", N_EMBD, N_VOCAB, sm.f32_weights.at("output.weight"));
        }
        if (sm.has_output_bias) {
            add_1d("output.bias", sm.f32_weights.at("output.bias"));
        }
    }

    add_1d("blk.0.attn_norm.weight", sm.f32_weights.at("blk.0.attn_norm.weight"));
    add_2d("blk.0.attn_q.weight", N_EMBD, N_EMBD, sm.f32_weights.at("blk.0.attn_q.weight"));
    add_2d("blk.0.attn_k.weight", N_EMBD, N_EMBD, sm.f32_weights.at("blk.0.attn_k.weight"));
    add_2d("blk.0.attn_v.weight", N_EMBD, N_EMBD, sm.f32_weights.at("blk.0.attn_v.weight"));
    add_2d("blk.0.attn_output.weight", N_EMBD, N_EMBD, sm.f32_weights.at("blk.0.attn_output.weight"));
    add_1d("blk.0.ffn_norm.weight", sm.f32_weights.at("blk.0.ffn_norm.weight"));
    add_2d("blk.0.ffn_gate.weight", N_EMBD, N_FF, sm.f32_weights.at("blk.0.ffn_gate.weight"));
    add_2d("blk.0.ffn_up.weight", N_EMBD, N_FF, sm.f32_weights.at("blk.0.ffn_up.weight"));
    add_2d("blk.0.ffn_down.weight", N_FF, N_EMBD, sm.f32_weights.at("blk.0.ffn_down.weight"));
    if (sm.arch == "gemma2" || sm.arch == "gemma3") {
        add_1d("blk.0.post_attention_norm.weight", sm.f32_weights.at("blk.0.post_attention_norm.weight"));
        add_1d("blk.0.post_ffw_norm.weight", sm.f32_weights.at("blk.0.post_ffw_norm.weight"));
    }
    if (sm.arch == "gemma3") {
        add_1d("blk.0.attn_q_norm.weight", sm.f32_weights.at("blk.0.attn_q_norm.weight"));
        add_1d("blk.0.attn_k_norm.weight", sm.f32_weights.at("blk.0.attn_k_norm.weight"));
    }

    if (trimmed) {
        ggml_tensor * t = ggml_new_tensor_1d(gctx, sm.d2t_type, (int64_t) sm.d2t_ids.size());
        ggml_set_name(t, "d2t");
        if (sm.d2t_type == GGML_TYPE_I64) {
            std::memcpy(t->data, sm.d2t_ids.data(), sm.d2t_ids.size() * sizeof(int64_t));
        } else if (sm.d2t_type == GGML_TYPE_I32) {
            int32_t * dst = static_cast<int32_t *>(t->data);
            for (size_t i = 0; i < sm.d2t_ids.size(); ++i) dst[i] = (int32_t) sm.d2t_ids[i];
        } else {
            float * dst = static_cast<float *>(t->data);
            for (size_t i = 0; i < sm.d2t_ids.size(); ++i) dst[i] = (float) sm.d2t_ids[i];
        }
        gguf_add_tensor(meta, t);
    }

    static int seq_no = 0;
    const auto tmp_path = std::filesystem::temp_directory_path() /
        ("llama-test-d2t-" + std::to_string(++seq_no) + ".gguf");
    GGML_ASSERT(gguf_write_to_file(meta, tmp_path.string().c_str(), false));

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = n_gpu_layers;
    mp.load_mode = LLAMA_LOAD_MODE_NONE; // avoid holding mmap after temp removal
    llama_model * model = llama_model_load_from_file(tmp_path.string().c_str(), mp);

    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
    ggml_free(gctx);
    gguf_free(meta);
    return model;
}

static std::vector<float> eval_logits(llama_model * model, const std::vector<llama_token> & toks, llama_token * out_last_greedy = nullptr) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64;
    cp.n_batch = 16;
    llama_context * ctx = llama_init_from_model(model, cp);
    GGML_ASSERT(ctx != nullptr);

    llama_sampler * smpl = nullptr;
    if (out_last_greedy != nullptr) {
        smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
        GGML_ASSERT(llama_set_sampler(ctx, 0, smpl));
    }

    llama_batch_ext * b = llama_batch_ext_init(ctx);
    GGML_ASSERT(b != nullptr);
    for (size_t i = 0; i < toks.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(b, 0, toks[i]);
        GGML_ASSERT(idx == (int32_t) i);
        const llama_pos pos = (llama_pos) i;
        GGML_ASSERT(llama_batch_ext_set_pos(b, idx, &pos));
        const bool want_out = (out_last_greedy == nullptr) || (i + 1 == toks.size());
        GGML_ASSERT(llama_batch_ext_set_output_logits(b, idx, want_out));
    }
    const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
    GGML_ASSERT(rc == 0);

    std::vector<float> out;
    if (out_last_greedy == nullptr) {
        out.resize(toks.size() * N_VOCAB);
        for (size_t i = 0; i < toks.size(); ++i) {
            const float * lg = llama_get_logits_ith(ctx, (int32_t) i);
            GGML_ASSERT(lg != nullptr);
            std::memcpy(out.data() + i * N_VOCAB, lg, N_VOCAB * sizeof(float));
        }
    }
    if (out_last_greedy != nullptr) {
        *out_last_greedy = llama_get_sampled_token_ith(ctx, (int32_t) (toks.size() - 1));
    }

    llama_batch_ext_free(b);
    if (smpl != nullptr) {
        llama_set_sampler(ctx, 0, nullptr);
        llama_sampler_free(smpl);
    }
    llama_free(ctx);
    return out;
}

static void check_trimmed_matches_ref(
        const char * label,
        const std::vector<float> & ref,
        const std::vector<float> & got,
        const std::vector<int64_t> & d2t_ids,
        size_t n_toks) {
    std::set<int64_t> kept(d2t_ids.begin(), d2t_ids.end());
    float max_err = 0.0f;
    int oov_checked = 0;
    for (size_t t = 0; t < n_toks; ++t) {
        for (int v = 0; v < N_VOCAB; ++v) {
            const float g = got[t * N_VOCAB + v];
            const float r = ref[t * N_VOCAB + v];
            if (kept.count(v)) {
                GGML_ASSERT(std::isfinite(g));
                const float err = std::fabs(g - r);
                if (err > max_err) max_err = err;
                if (err >= 1e-3f) {
                    fprintf(stderr, "[FAIL] %s tok=%zu id=%d got=%f ref=%f err=%f\n", label, t, v, g, r, err);
                    GGML_ABORT("kept logit mismatch");
                }
            } else {
                if (!(std::isinf(g) && g < 0.0f)) {
                    fprintf(stderr, "[FAIL] %s tok=%zu OOV id=%d expected -inf, got %f\n", label, t, v, g);
                    GGML_ABORT("OOV logit is not -INFINITY");
                }
                oov_checked++;
            }
        }
    }
    printf("[PASS] %-34s max_kept_err=%.2e oov_-inf=%d/%d\n",
            label, max_err, oov_checked, (int)(n_toks * (N_VOCAB - kept.size())));
}

int main(int argc, char ** argv) {
    int32_t ngl = 0; // default CPU so CI/shared GPU boxes never collide; pass --gpu for CUDA/Metal
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0) {
            ngl = 99;
        }
    }

    llama_backend_init();

    const std::vector<llama_token> toks = { 3, 17, 42 };
    const std::vector<int64_t> kept_ids = { 0, 3, 5, 11, 17, 19, 23, 29, 31, 37, 42, 47, 53, 58, 61, 63 };

    // 1. Standard llama architecture: full vs I64 d2t vs I32 d2t
    {
        synth_model ref_sm { "llama", 0.0f, false, GGML_TYPE_COUNT, {}, {} };
        populate_weights(ref_sm);
        llama_model * m_ref = load_synth_gguf(ref_sm, ngl);
        GGML_ASSERT(m_ref != nullptr);
        auto ref = eval_logits(m_ref, toks);
        llama_model_free(m_ref);

        for (auto tp : { GGML_TYPE_I64, GGML_TYPE_I32 }) {
            synth_model sm = ref_sm;
            sm.d2t_type = tp;
            sm.d2t_ids  = kept_ids;
            llama_model * m = load_synth_gguf(sm, ngl);
            GGML_ASSERT(m != nullptr);
            auto got = eval_logits(m, toks);
            llama_model_free(m);
            check_trimmed_matches_ref(tp == GGML_TYPE_I64 ? "llama + I64 d2t" : "llama + I32 d2t", ref, got, kept_ids, toks.size());
        }
    }

    // 2. qwen2 with 1D output.bias + I32 d2t
    {
        synth_model ref_sm { "qwen2", 0.0f, true, GGML_TYPE_COUNT, {}, {} };
        populate_weights(ref_sm);
        llama_model * m_ref = load_synth_gguf(ref_sm, ngl);
        GGML_ASSERT(m_ref != nullptr);
        auto ref = eval_logits(m_ref, toks);
        llama_model_free(m_ref);

        synth_model sm = ref_sm;
        sm.d2t_type = GGML_TYPE_I32;
        sm.d2t_ids  = kept_ids;
        llama_model * m = load_synth_gguf(sm, ngl);
        GGML_ASSERT(m != nullptr);
        auto got = eval_logits(m, toks);
        llama_model_free(m);
        check_trimmed_matches_ref("qwen2 + output.bias + I32 d2t", ref, got, kept_ids, toks.size());
    }

    // 3. Softcapped gemma3 (final_logit_softcapping = 30.0): OOV MUST remain exact -INFINITY
    {
        synth_model ref_sm { "gemma3", 30.0f, false, GGML_TYPE_COUNT, {}, {} };
        populate_weights(ref_sm);
        llama_model * m_ref = load_synth_gguf(ref_sm, ngl);
        GGML_ASSERT(m_ref != nullptr);
        auto ref = eval_logits(m_ref, toks);
        llama_model_free(m_ref);

        synth_model sm = ref_sm;
        sm.d2t_type = GGML_TYPE_I64;
        sm.d2t_ids  = kept_ids;
        llama_model * m = load_synth_gguf(sm, ngl);
        GGML_ASSERT(m != nullptr);
        auto got = eval_logits(m, toks);
        llama_model_free(m);
        check_trimmed_matches_ref("gemma3 + softcap=30 + I64 d2t", ref, got, kept_ids, toks.size());

        // Also check backend sampling over d2t-scattered logits (must match exact argmax over kept IDs)
        llama_model * m_bs = load_synth_gguf(sm, ngl);
        GGML_ASSERT(m_bs != nullptr);
        llama_token sampled_tok = LLAMA_TOKEN_NULL;
        auto got_bs = eval_logits(m_bs, toks, &sampled_tok);
        llama_model_free(m_bs);
        llama_token expected_tok = (llama_token) kept_ids[0];
        float best_logit = -INFINITY;
        const size_t last = toks.size() - 1;
        for (int64_t id : kept_ids) {
            const float v = ref[last * N_VOCAB + id];
            if (v > best_logit) {
                best_logit = v;
                expected_tok = (llama_token) id;
            }
        }
        GGML_ASSERT(sampled_tok == expected_tok);
        printf("[PASS] %-34s sampled=%d expected=%d\n", "gemma3 + d2t + backend greedy", sampled_tok, expected_tok);
    }

    // 4. Tied-embedding-only gemma2 (TENSOR_DUPLICATED path + softcap=30.0)
    {
        synth_model ref_sm { "gemma2", 30.0f, false, GGML_TYPE_COUNT, {}, {} };
        populate_weights(ref_sm);
        llama_model * m_ref = load_synth_gguf(ref_sm, ngl);
        GGML_ASSERT(m_ref != nullptr);
        auto ref = eval_logits(m_ref, toks);
        llama_model_free(m_ref);

        synth_model sm = ref_sm;
        sm.d2t_type = GGML_TYPE_I32;
        sm.d2t_ids  = kept_ids;
        llama_model * m = load_synth_gguf(sm, ngl);
        GGML_ASSERT(m != nullptr);
        auto got = eval_logits(m, toks);
        llama_model_free(m);
        check_trimmed_matches_ref("gemma2 tied + softcap=30 + I32 d2t", ref, got, kept_ids, toks.size());
    }

    // 5. Negative load-time validation fixtures
    {
        synth_model base { "llama", 0.0f, false, GGML_TYPE_I64, kept_ids, {} };
        populate_weights(base);

        synth_model dup = base;
        dup.d2t_ids[4] = dup.d2t_ids[0];
        GGML_ASSERT(load_synth_gguf(dup, ngl) == nullptr);
        printf("[PASS] %-34s refused cleanly\n", "reject duplicate d2t id");

        synth_model oob = base;
        oob.d2t_ids[2] = N_VOCAB;
        GGML_ASSERT(load_synth_gguf(oob, ngl) == nullptr);
        printf("[PASS] %-34s refused cleanly\n", "reject oob d2t id (>=vocab)");

        synth_model neg = base;
        neg.d2t_ids[1] = -1;
        GGML_ASSERT(load_synth_gguf(neg, ngl) == nullptr);
        printf("[PASS] %-34s refused cleanly\n", "reject negative d2t id");

        synth_model bad_tp = base;
        bad_tp.d2t_type = GGML_TYPE_F32;
        GGML_ASSERT(load_synth_gguf(bad_tp, ngl) == nullptr);
        printf("[PASS] %-34s refused cleanly\n", "reject F32 d2t dtype");

        synth_model big = base;
        big.d2t_ids.resize(N_VOCAB + 1);
        for (size_t i = 0; i < big.d2t_ids.size(); ++i) big.d2t_ids[i] = (int64_t)(i % N_VOCAB);
        GGML_ASSERT(load_synth_gguf(big, ngl) == nullptr);
        printf("[PASS] %-34s refused cleanly\n", "reject oversized d2t (>vocab)");
    }

    llama_backend_free();
    printf("\nALL UNIVERSAL D2T TESTS PASSED (ngl=%d)!\n", ngl);
    return 0;
}
