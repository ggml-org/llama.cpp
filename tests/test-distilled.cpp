#undef NDEBUG
#include "../src/llama-distilled.h"
#include "../src/llama-ext.h"

#include "ggml.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"

#if defined(_WIN32)
#    include <windows.h>
#else
#    include <unistd.h>
#endif

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static int32_t decode_batch(llama_context * ctx, const llama_batch & b) {
    llama_batch_ext * be = llama_batch_ext_init(ctx);
    for (int32_t i = 0; i < b.n_tokens; ++i) {
        const llama_seq_id seq0 = b.seq_id[i][0];
        const int32_t idx = llama_batch_ext_add_token(be, seq0, b.token[i]);
        for (int32_t s = 1; s < b.n_seq_id[i]; ++s) {
            llama_batch_ext_add_seq(be, idx, b.seq_id[i][s]);
        }
        llama_batch_ext_set_pos(be, idx, &b.pos[i]);
        if (b.logits) {
            llama_batch_ext_set_output_logits(be, idx, b.logits[i] != 0);
        }
    }
    const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, be);
    llama_batch_ext_free(be);
    return rc;
}

static void set_env_var(const char * key, const char * val) {
#if defined(_WIN32)
    _putenv_s(key, val ? val : "");
#else
    if (val) {
        setenv(key, val, 1);
    } else {
        unsetenv(key);
    }
#endif
}

static void write_synthetic_qwen35_gguf(const fs::path & out_path) {
    constexpr int64_t n_vocab     = 64;
    constexpr int64_t n_embd      = 32;
    constexpr int64_t n_ff        = 64;
    constexpr int64_t n_layer     = 2;
    constexpr int64_t n_head      = 4;
    constexpr int64_t n_head_kv   = 2;
    constexpr int64_t head_dim    = 16;
    constexpr int64_t n_rot       = 8;
    constexpr int64_t ssm_conv    = 4;
    constexpr int64_t ssm_state   = 16;
    constexpr int64_t ssm_group   = 2;
    constexpr int64_t ssm_dt_rank = 4;
    constexpr int64_t ssm_inner   = 64;

    gguf_context_ptr gguf(gguf_init_empty());
    gguf_set_val_str(gguf.get(), "general.architecture", "qwen35");
    gguf_set_val_str(gguf.get(), "general.name", "synthetic-qwen35");
    gguf_set_val_u32(gguf.get(), "qwen35.context_length", 32768);
    gguf_set_val_u32(gguf.get(), "qwen35.embedding_length", (uint32_t) n_embd);
    gguf_set_val_u32(gguf.get(), "qwen35.feed_forward_length", (uint32_t) n_ff);
    gguf_set_val_u32(gguf.get(), "qwen35.block_count", (uint32_t) n_layer);
    gguf_set_val_u32(gguf.get(), "qwen35.attention.head_count", (uint32_t) n_head);
    gguf_set_val_u32(gguf.get(), "qwen35.attention.head_count_kv", (uint32_t) n_head_kv);
    gguf_set_val_u32(gguf.get(), "qwen35.attention.key_length", (uint32_t) head_dim);
    gguf_set_val_u32(gguf.get(), "qwen35.attention.value_length", (uint32_t) head_dim);
    gguf_set_val_f32(gguf.get(), "qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_u32(gguf.get(), "qwen35.rope.dimension_count", (uint32_t) n_rot);
    gguf_set_val_f32(gguf.get(), "qwen35.rope.freq_base", 10000.0f);
    const int32_t rope_secs[4] = { 2, 1, 1, 0 };
    gguf_set_arr_data(gguf.get(), "qwen35.rope.dimension_sections", GGUF_TYPE_INT32, rope_secs, 4);

    gguf_set_val_u32(gguf.get(), "qwen35.ssm.conv_kernel", (uint32_t) ssm_conv);
    gguf_set_val_u32(gguf.get(), "qwen35.ssm.inner_size", (uint32_t) ssm_inner);
    gguf_set_val_u32(gguf.get(), "qwen35.ssm.state_size", (uint32_t) ssm_state);
    gguf_set_val_u32(gguf.get(), "qwen35.ssm.time_step_rank", (uint32_t) ssm_dt_rank);
    gguf_set_val_u32(gguf.get(), "qwen35.ssm.group_count", (uint32_t) ssm_group);
    gguf_set_val_u32(gguf.get(), "qwen35.full_attention_interval", 2);

    gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(gguf.get(), "tokenizer.ggml.pre", "default");
    std::vector<std::string> tok_strs(n_vocab);
    std::vector<const char *> tok_ptrs(n_vocab);
    std::vector<int32_t> tok_types(n_vocab, 1);
    for (int64_t i = 0; i < n_vocab; ++i) {
        tok_strs[i] = "t" + std::to_string(i);
        tok_ptrs[i] = tok_strs[i].c_str();
    }
    tok_strs[3] = "t0t1";
    tok_ptrs[3] = tok_strs[3].c_str();
    gguf_set_arr_str(gguf.get(), "tokenizer.ggml.tokens", tok_ptrs.data(), n_vocab);
    const char * merges[1] = { "t0 t1" };
    gguf_set_arr_str(gguf.get(), "tokenizer.ggml.merges", merges, 1);
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(), n_vocab);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.eos_token_id", 2);

    ggml_context_ptr ctx(ggml_init({ 128 * ggml_tensor_overhead(), nullptr, true }));
    std::vector<std::vector<uint8_t>> storage;

    auto add_f32_1d = [&](const std::string & name, int64_t n0, float fill_val) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n0);
        ggml_set_name(t, name.c_str());
        std::vector<float> vals((size_t) n0, fill_val);
        storage.emplace_back(vals.size() * sizeof(float));
        std::memcpy(storage.back().data(), vals.data(), storage.back().size());
        t->data = storage.back().data();
        gguf_add_tensor(gguf.get(), t);
    };

    auto add_f32_2d = [&](const std::string & name, int64_t n0, int64_t n1, float fill_val) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name.c_str());
        std::vector<float> vals((size_t) (n0 * n1), fill_val);
        storage.emplace_back(vals.size() * sizeof(float));
        std::memcpy(storage.back().data(), vals.data(), storage.back().size());
        t->data = storage.back().data();
        gguf_add_tensor(gguf.get(), t);
    };

    auto add_q4_0_2d = [&](const std::string & name, int64_t n0, int64_t n1) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_0, n0, n1);
        ggml_set_name(t, name.c_str());
        std::vector<float> vals((size_t) (n0 * n1));
        for (size_t i = 0; i < vals.size(); ++i) {
            vals[i] = 0.01f * (float) ((int) (i % 7) - 3);
        }
        storage.emplace_back(ggml_nbytes(t));
        const auto * traits = ggml_get_type_traits(GGML_TYPE_Q4_0);
        traits->from_float_ref(vals.data(), storage.back().data(), (int64_t) vals.size());
        t->data = storage.back().data();
        gguf_add_tensor(gguf.get(), t);
    };

    // Tied embedding/output (no output.weight tensor)
    add_q4_0_2d("token_embd.weight", n_embd, n_vocab);
    add_f32_1d("output_norm.weight", n_embd, 1.0f);

    // Layer 0: GDN recurrent layer
    const int64_t key_dim   = ssm_state * ssm_group;   // 32
    const int64_t value_dim = ssm_state * ssm_dt_rank; // 64
    const int64_t conv_dim  = key_dim * 2 + value_dim; // 128
    add_f32_1d("blk.0.attn_norm.weight", n_embd, 1.0f);
    add_f32_1d("blk.0.post_attention_norm.weight", n_embd, 1.0f);
    add_q4_0_2d("blk.0.attn_qkv.weight", n_embd, conv_dim);
    add_q4_0_2d("blk.0.attn_gate.weight", n_embd, value_dim);
    add_f32_2d("blk.0.ssm_conv1d.weight", ssm_conv, conv_dim, 0.05f);
    add_f32_1d("blk.0.ssm_dt.bias", ssm_dt_rank, 0.1f);
    add_f32_1d("blk.0.ssm_a", ssm_dt_rank, -1.0f);
    add_f32_2d("blk.0.ssm_beta.weight", n_embd, ssm_dt_rank, 0.01f);
    add_f32_2d("blk.0.ssm_alpha.weight", n_embd, ssm_dt_rank, 0.01f);
    add_f32_1d("blk.0.ssm_norm.weight", ssm_state, 1.0f);
    add_q4_0_2d("blk.0.ssm_out.weight", value_dim, n_embd);
    add_q4_0_2d("blk.0.ffn_gate.weight", n_embd, n_ff);
    add_q4_0_2d("blk.0.ffn_up.weight", n_embd, n_ff);
    add_q4_0_2d("blk.0.ffn_down.weight", n_ff, n_embd);

    // Layer 1: Full-attention layer
    add_f32_1d("blk.1.attn_norm.weight", n_embd, 1.0f);
    add_f32_1d("blk.1.post_attention_norm.weight", n_embd, 1.0f);
    add_q4_0_2d("blk.1.attn_q.weight", n_embd, head_dim * n_head * 2);
    add_q4_0_2d("blk.1.attn_k.weight", n_embd, head_dim * n_head_kv);
    add_q4_0_2d("blk.1.attn_v.weight", n_embd, head_dim * n_head_kv);
    add_q4_0_2d("blk.1.attn_output.weight", head_dim * n_head, n_embd);
    add_f32_1d("blk.1.attn_q_norm.weight", head_dim, 1.0f);
    add_f32_1d("blk.1.attn_k_norm.weight", head_dim, 1.0f);
    add_q4_0_2d("blk.1.ffn_gate.weight", n_embd, n_ff);
    add_q4_0_2d("blk.1.ffn_up.weight", n_embd, n_ff);
    add_q4_0_2d("blk.1.ffn_down.weight", n_ff, n_embd);

    const bool ok = gguf_write_to_file(gguf.get(), out_path.string().c_str(), false);
    assert(ok);
}

static void test_spec_matcher() {
    std::string reason;

    const char * rt = "arch=qwen35;l=32;ctx=4096;kv=f16:f16;rope=none:1e+07:1;w=f32,q4_0;embd=0";
    const char * p_tight = "id=tight;dev=htp;ver>=81;arch=qwen35;l=32;ctx<=4096;kv=f16:f16;rope=none:10000000:1;w=f32|q4_0;embd=0";
    const char * p_wide  = "id=wide;dev=htp;ver>=81;arch=qwen35;l=32;ctx<=32768;kv=f16:f16|q8_0:q8_0;rope=none:1e7:1;w=f32|q4_0|q8_0;embd=0";

    const int s_tight = llama_distilled_match_spec(rt, p_tight, &reason);
    const int s_wide  = llama_distilled_match_spec(rt, p_wide,  &reason);
    assert(s_tight > 0);
    assert(s_wide > 0);
    assert(s_tight > s_wide);

    const char * rt_embd = "arch=qwen35;l=32;ctx=4096;kv=f16:f16;rope=none:1e+07:1;w=f32,q4_0;embd=1";
    assert(llama_distilled_match_spec(rt_embd, p_tight, &reason) < 0);
    assert(reason.find("embd=0") != std::string::npos);

    const char * p_missing = "arch=qwen35;l=32;ctx<=4096;kv=f16:f16;rope=none:1e7:1;w=f32|q4_0";
    assert(llama_distilled_match_spec(rt, p_missing, &reason) < 0);
    assert(reason.find("missing clause") != std::string::npos);

    // moe=, ple=, mtp=1 spec matching
    const char * rt_q4 = "arch=qwen4exp;l=40;moe=256x8;ple=1;mtp=1;w=f32,iq4_nl,q8_0,q4_0";
    const char * p_q4_ok = "id=q4;dev=metal;ver=1;arch=qwen4exp;l=40;moe=256x8;ple=1;mtp=0|1;w=f32,iq4_nl,q8_0,q4_0";
    const char * p_q4_no_mtp = "id=q4-nomtp;dev=metal;ver=1;arch=qwen4exp;l=40;moe=256x8;ple=1;w=f32,iq4_nl,q8_0,q4_0";
    const char * p_q4_bad_moe = "id=q4-badmoe;dev=metal;ver=1;arch=qwen4exp;l=40;moe=128x8;ple=1;mtp=1;w=f32,iq4_nl,q8_0,q4_0";
    const char * p_q4_bad_ple = "id=q4-badple;dev=metal;ver=1;arch=qwen4exp;l=40;moe=256x8;ple=0;mtp=1;w=f32,iq4_nl,q8_0,q4_0";

    assert(llama_distilled_match_spec(rt_q4, p_q4_ok, &reason) > 0);
    assert(llama_distilled_match_spec(rt_q4, p_q4_no_mtp, &reason) < 0);
    assert(reason.find("mtp=1") != std::string::npos);
    assert(llama_distilled_match_spec(rt_q4, p_q4_bad_moe, &reason) < 0);
    assert(reason.find("moe=128x8") != std::string::npos);
    assert(llama_distilled_match_spec(rt_q4, p_q4_bad_ple, &reason) < 0);
    assert(reason.find("ple=0") != std::string::npos);

    // When runtime omits mtp=1 (load_mtp=false), plugin with mtp=0|1 still matches
    const char * rt_q4_nomtp = "arch=qwen4exp;l=40;moe=256x8;ple=1;w=f32,iq4_nl,q8_0,q4_0";
    assert(llama_distilled_match_spec(rt_q4_nomtp, p_q4_ok, &reason) > 0);
}

int main(int argc, char ** argv) {
    assert(argc >= 2 && "usage: test-distilled <path-to-stub-plugin>");
    const std::string plugin_path = argv[1];

    llama_backend_init();
    test_spec_matcher();

    const std::string pid_str = std::to_string(
#if defined(_WIN32)
            GetCurrentProcessId()
#else
            (long) getpid()
#endif
    );
    const fs::path tmp_gguf = fs::temp_directory_path() / ("test-distilled-qwen35-" + pid_str + ".gguf");
    write_synthetic_qwen35_gguf(tmp_gguf);

    set_env_var("LLAMA_DISTILLED_PATH", plugin_path.c_str());
    set_env_var("LLAMA_DISTILLED", "1");

    // 1. Verify no_alloc memory breakdown
    {
        llama_model_params mp = llama_model_default_params();
        mp.no_alloc = true;
        llama_model_ptr model(llama_model_load_from_file(tmp_gguf.string().c_str(), mp));
        assert(model != nullptr);

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx    = 512;
        cp.n_batch  = 64;
        cp.n_ubatch = 32;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        assert(ctx != nullptr);

        auto mb = llama_get_memory_breakdown(ctx.get());
        size_t total_model = 0;
        size_t total_ctx   = 0;
        size_t total_comp  = 0;
        for (const auto & [buft, d] : mb) {
            (void) buft;
            total_model += d.model;
            total_ctx   += d.context;
            total_comp  += d.compute;
        }
        assert(total_model == 131072 + 4096);
        assert(total_ctx   == 512 * 64);
        assert(total_comp  == 32 * 128);
    }

    // 2. Closest-variant selection, ubatch decode, sequence memory ops & state save/restore
    {
        llama_model_params mp = llama_model_default_params();
        llama_model_ptr model(llama_model_load_from_file(tmp_gguf.string().c_str(), mp));
        assert(model != nullptr);

        // n_ctx=512 <= 4096 -> must pick stub-qwen35-tight (variant_tag = 2)
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx     = 512;
        cp.n_batch   = 16;
        cp.n_ubatch  = 2;
        cp.n_seq_max = 2;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        assert(ctx != nullptr);

        llama_token toks[3] = { 5, 7, 9 };
        llama_pos   pos[3]  = { 0, 1, 2 };
        int32_t     n_seq[3] = { 1, 1, 1 };
        llama_seq_id s0 = 0;
        llama_seq_id * seq_ptrs[3] = { &s0, &s0, &s0 };
        int8_t      out_flags[3] = { 0, 1, 1 };

        llama_batch batch = {};
        batch.n_tokens = 3;
        batch.token    = toks;
        batch.pos      = pos;
        batch.n_seq_id = n_seq;
        batch.seq_id   = seq_ptrs;
        batch.logits   = out_flags;

        // 3 tokens passed in a single distilled batch decode call (plugin chunks internally)
        assert(decode_batch(ctx.get(), batch) == 0);

        const float * l1 = llama_get_logits_ith(ctx.get(), 1);
        const float * l2 = llama_get_logits_ith(ctx.get(), 2);
        assert(l1 != nullptr && l2 != nullptr);
        // accum after pos 0 (tok 5): 5+0+1 = 6; pos 1 (tok 7): 6 + (7+1+1) = 15; pos 2 (tok 9): 15 + (9+2+1) = 27
        assert(std::fabs(l1[0] - (2000.0f + 150.0f)) < 1e-4f);
        assert(std::fabs(l2[3] - (2000.0f + 270.0f + 3.0f)) < 1e-4f);

        llama_memory_t mem = llama_get_memory(ctx.get());
        assert(mem != nullptr);
        assert(!llama_memory_can_shift(mem));
        assert(llama_memory_seq_pos_min(mem, 0) == 0);
        assert(llama_memory_seq_pos_max(mem, 0) == 2);

        llama_memory_seq_cp(mem, 0, 1, 0, -1);
        assert(llama_memory_seq_pos_max(mem, 1) == 2);

        const size_t st_sz = llama_state_seq_get_size(ctx.get(), 0);
        assert(st_sz > 0);
        std::vector<uint8_t> st_buf(st_sz);
        assert(llama_state_seq_get_data(ctx.get(), st_buf.data(), st_buf.size(), 0) == st_sz);

        // Save seq 1 and verify corrupt header and out-of-range seq_id are rejected
        const size_t st1_sz = llama_state_seq_get_size(ctx.get(), 1);
        assert(st1_sz > 0);
        std::vector<uint8_t> st1_buf(st1_sz);
        assert(llama_state_seq_get_data(ctx.get(), st1_buf.data(), st1_buf.size(), 1) == st1_sz);
        assert(llama_state_seq_get_size(ctx.get(), 99) == 0);
        std::vector<uint8_t> bad_buf = st_buf;
        bad_buf[0] ^= 0xff;
        assert(llama_state_seq_set_data(ctx.get(), bad_buf.data(), bad_buf.size(), 0) == 0);

        llama_memory_clear(mem, true);
        assert(llama_memory_seq_pos_max(mem, 0) == -1);
        assert(llama_state_seq_set_data(ctx.get(), st_buf.data(), st_buf.size(), 0) == st_sz);
        assert(llama_memory_seq_pos_max(mem, 0) == 2);

        // Single-seq context (n_seq_max=1) must accept state blob saved from seq 1 into dst seq 0
        {
            llama_context_params cp1 = llama_context_default_params();
            cp1.n_ctx     = 512;
            cp1.n_batch   = 16;
            cp1.n_ubatch  = 2;
            cp1.n_seq_max = 1;
            llama_context_ptr ctx1(llama_init_from_model(model.get(), cp1));
            assert(ctx1 != nullptr);
            assert(llama_state_seq_set_data(ctx1.get(), st1_buf.data(), st1_buf.size(), 0) == st1_sz);
            assert(llama_memory_seq_pos_max(llama_get_memory(ctx1.get()), 0) == 2);
        }

        // Single-token decode step updates n_eval perf counter
        llama_token t_next = 4;
        llama_pos   p_next = 3;
        int8_t      o_next = 1;
        llama_batch b1 = {};
        b1.n_tokens = 1;
        b1.token    = &t_next;
        b1.pos      = &p_next;
        b1.n_seq_id = n_seq;
        b1.seq_id   = seq_ptrs;
        b1.logits   = &o_next;
        assert(decode_batch(ctx.get(), b1) == 0);

        const auto perf = llama_perf_context(ctx.get());
        assert(perf.n_p_eval == 3);
        assert(perf.n_eval   == 1);

        // Fused MTP callbacks and partial-tail mem_seq_rm rollback on VARIANT_TIGHT
        assert(llama_distilled_has_mtp(ctx.get()));
        {
            // Greedy mode with p_min early stop: probs are 0.9, 0.7, 0.5, 0.3 -> stops at 2 tokens for p_min=0.6
            llama_token draft_toks[4] = {};
            float       draft_probs[4] = {};
            llama_distilled_mtp_draft_req req = {};
            req.seq_id      = 0;
            req.last_token  = 10;
            req.pos0        = 4;
            req.n_draft_max = 4;
            req.top_k       = 4;
            req.p_min       = 0.6f;
            req.sample_mode = LLAMA_DISTILLED_MTP_SAMPLE_GREEDY;
            req.rng_seed    = 42;

            llama_distilled_mtp_draft_out out = {};
            out.tokens = draft_toks;
            out.probs  = draft_probs;

            assert(llama_distilled_mtp_draft(ctx.get(), &req, &out) == 0);
            assert(out.n_drafted == 2);
            assert(draft_toks[0] == 11);
            assert(draft_toks[1] == 12);
            assert(std::fabs(draft_probs[0] - 0.9f) < 1e-5f);
            assert(std::fabs(draft_probs[1] - 0.7f) < 1e-5f);

            // mtp_accept updates plugin state; TOPK mode returns sparse top-k distribution
            llama_distilled_mtp_accept(ctx.get(), 0, 2);

            llama_token topk_toks[4 * 4] = {};
            float       topk_probs[4 * 4] = {};
            req.p_min       = 0.0f;
            req.n_draft_max = 3;
            req.sample_mode = LLAMA_DISTILLED_MTP_SAMPLE_TOPK;

            out = {};
            out.tokens      = draft_toks;
            out.probs       = draft_probs;
            out.topk_stride = 4;
            out.topk_tokens = topk_toks;
            out.topk_probs  = topk_probs;

            assert(llama_distilled_mtp_draft(ctx.get(), &req, &out) == 0);
            assert(out.n_drafted == 3);
            // last_token=10, acc_off=2 -> first drafted token is 10 + 2 + 1 = 13
            assert(draft_toks[0] == 13);
            assert(topk_toks[0] == 13);
            assert(topk_toks[1] == 14);
            assert(std::fabs(topk_probs[0] - 0.9f) < 1e-5f);
            assert(std::fabs(topk_probs[1] - 0.1f) < 1e-5f);

            // Partial-tail rollback via mem_seq_rm(0, 2, -1): pos_max was 3 -> becomes 1
            assert(llama_memory_seq_pos_max(mem, 0) == 3);
            assert(llama_memory_seq_rm(mem, 0, 2, -1));
            assert(llama_memory_seq_pos_max(mem, 0) == 1);

            // No-op tail and empty-range seq_rm return true without altering bounds
            assert(llama_memory_seq_rm(mem, 0, 5, -1));
            assert(llama_memory_seq_rm(mem, 0, 1, 1));
            assert(llama_memory_seq_pos_max(mem, 0) == 1);

            // seq_id < 0 applies [p0, p1) to all sequences
            llama_memory_seq_cp(mem, 0, 1, 0, -1);
            assert(llama_memory_seq_rm(mem, -1, 1, -1));
            assert(llama_memory_seq_pos_max(mem, 0) == 0);
            assert(llama_memory_seq_pos_max(mem, 1) == 0);

            // Interior hole is rejected; head trim [0, 1) updates pos_min
            llama_token t_extra[2] = { 6, 8 };
            llama_pos   p_extra[2] = { 1, 2 };
            int32_t     ns_extra[2] = { 1, 1 };
            llama_seq_id * sp_extra[2] = { &s0, &s0 };
            int8_t      o_extra[2] = { 0, 1 };
            llama_batch b_extra = { 2, t_extra, nullptr, p_extra, ns_extra, sp_extra, o_extra };
            assert(decode_batch(ctx.get(), b_extra) == 0);
            assert(!llama_memory_seq_rm(mem, 0, 1, 2));
            assert(llama_memory_seq_pos_min(mem, 0) == 0);
            assert(llama_memory_seq_pos_max(mem, 0) == 2);
            assert(llama_memory_seq_rm(mem, 0, 0, 1));
            assert(llama_memory_seq_pos_min(mem, 0) == 1);
            assert(llama_memory_seq_pos_max(mem, 0) == 2);

            // Empty-sequence state save/restore clears target sequence cleanly
            assert(llama_memory_seq_rm(mem, 1, -1, -1));
            const size_t empty_sz = llama_state_seq_get_size(ctx.get(), 1);
            assert(empty_sz > 0);
            std::vector<uint8_t> empty_buf(empty_sz);
            assert(llama_state_seq_get_data(ctx.get(), empty_buf.data(), empty_buf.size(), 1) == empty_sz);
            assert(llama_state_seq_set_data(ctx.get(), empty_buf.data(), empty_buf.size(), 0) == empty_sz);
            assert(llama_memory_seq_pos_max(mem, 0) == -1);

            // Unsupported ggml-only APIs return cleanly on active distilled context
            assert(llama_graph_reserve(ctx.get(), 4, 1, 1) == nullptr);
            assert(llama_set_adapter_cvec(ctx.get(), nullptr, 0, 0, 0, 0) == -1);
        }

        // Runtime mutation guard: toggling embeddings on active distilled context rejects cleanly
        llama_set_embeddings(ctx.get(), true);
        assert(decode_batch(ctx.get(), b1) < 0);
        llama_set_embeddings(ctx.get(), false);

        // n_ctx=8192 > 4096 -> must route to stub-qwen35-wide (variant_tag = 1) on the same loaded model!
        llama_context_params cp_wide = llama_context_default_params();
        cp_wide.n_ctx    = 8192;
        cp_wide.n_batch  = 16;
        cp_wide.n_ubatch = 16;
        llama_context_ptr ctx_wide(llama_init_from_model(model.get(), cp_wide));
        assert(ctx_wide != nullptr);
        assert(!llama_distilled_has_mtp(ctx_wide.get()));
        p_next = 0;
        assert(decode_batch(ctx_wide.get(), b1) == 0);
        const float * lw = llama_get_logits_ith(ctx_wide.get(), 0);
        assert(lw != nullptr);
        assert(std::fabs(lw[0] - (1000.0f + 50.0f)) < 1e-4f);
    }

    // 3. Regex filtering via LLAMA_DISTILLED
    {
        set_env_var("LLAMA_DISTILLED", "id=stub-qwen35-wide");
        llama_model_params mp = llama_model_default_params();
        llama_model_ptr model(llama_model_load_from_file(tmp_gguf.string().c_str(), mp));
        assert(model != nullptr);

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 512;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        assert(ctx != nullptr);

        llama_token tok = 2;
        llama_pos   pos = 0;
        int32_t     ns  = 1;
        llama_seq_id s0 = 0;
        llama_seq_id * sp = &s0;
        int8_t      out = 1;
        llama_batch b = { 1, &tok, nullptr, &pos, &ns, &sp, &out };
        assert(decode_batch(ctx.get(), b) == 0);
        const float * l = llama_get_logits_ith(ctx.get(), 0);
        assert(std::fabs(l[0] - (1000.0f + 30.0f)) < 1e-4f);
    }

    // 4. Automatic lazy fallback to standard ggml when context requests unsupported embeddings=true
    // Also verify borrowed progress_callback is cleared before fallback load_tensors runs
    {
        set_env_var("LLAMA_DISTILLED", "1");
        bool progress_called = false;
        llama_model_ptr model;
        {
            llama_model_params mp = llama_model_default_params();
            mp.progress_callback_user_data = &progress_called;
            mp.progress_callback = [](float, void * ud) -> bool {
                *static_cast<bool *>(ud) = true;
                return true;
            };
            model.reset(llama_model_load_from_file(tmp_gguf.string().c_str(), mp));
        }
        assert(model != nullptr);

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx        = 256;
        cp.n_batch      = 16;
        cp.n_ubatch     = 16;
        cp.embeddings   = true;
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        assert(ctx != nullptr);
        assert(!progress_called);

        llama_token tok = 3;
        llama_pos   pos = 0;
        int32_t     ns  = 1;
        llama_seq_id s0 = 0;
        llama_seq_id * sp = &s0;
        int8_t      out = 1;
        llama_batch b = { 1, &tok, nullptr, &pos, &ns, &sp, &out };
        assert(decode_batch(ctx.get(), b) == 0);
        const float * embd = llama_get_embeddings_ith(ctx.get(), 0);
        assert(embd != nullptr);
        assert(std::isfinite(embd[0]));
    }

    // 5. Partial offload (n_gpu_layers <= n_layer) skips distilled plugin
    {
        set_env_var("LLAMA_DISTILLED", "1");
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 1; // partial offload (< 2 layers + output)
        llama_model_ptr model(llama_model_load_from_file(tmp_gguf.string().c_str(), mp));
        assert(model != nullptr);

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx    = 256;
        cp.n_batch  = 16;
        cp.n_ubatch = 16;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        assert(ctx != nullptr);

        llama_token tok = 2;
        llama_pos   pos = 0;
        int32_t     ns  = 1;
        llama_seq_id s0 = 0;
        llama_seq_id * sp = &s0;
        int8_t      out = 1;
        llama_batch b = { 1, &tok, nullptr, &pos, &ns, &sp, &out };
        assert(decode_batch(ctx.get(), b) == 0);
        const float * l = llama_get_logits_ith(ctx.get(), 0);
        assert(l != nullptr);
        // Stub plugin produces >= 1000.0f; standard ggml logits are small
        assert(std::fabs(l[0]) < 100.0f);
    }

    // 6. Spec matching rejects required absent model keys, accepts explicit absent defaults
    {
        const char * rt_no_opt = "arch=qwen35;l=2;e=32;w=f32";
        assert(llama_distilled_match_spec(rt_no_opt, "arch=qwen35;l=2;e=32;w=f32;layout=htp-v1") < 0);
        assert(llama_distilled_match_spec(rt_no_opt, "arch=qwen35;l=2;e=32;w=f32;mtp=1") < 0);
        assert(llama_distilled_match_spec(rt_no_opt, "arch=qwen35;l=2;e=32;w=f32;layout=none|htp-v1;mtp=0|1") > 0);
    }

    // 7. LLAMA_DISTILLED=0 disables distilled routing
    {
        set_env_var("LLAMA_DISTILLED", "0");
        llama_model_params mp = llama_model_default_params();
        llama_model_ptr model(llama_model_load_from_file(tmp_gguf.string().c_str(), mp));
        assert(model != nullptr);

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 256;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        assert(ctx != nullptr);
        assert(!llama_distilled_has_mtp(ctx.get()));

        llama_token tok = 2;
        llama_pos   pos = 0;
        int32_t     ns  = 1;
        llama_seq_id s0 = 0;
        llama_seq_id * sp = &s0;
        int8_t      out = 1;
        llama_batch b = { 1, &tok, nullptr, &pos, &ns, &sp, &out };
        assert(decode_batch(ctx.get(), b) == 0);
        const float * l = llama_get_logits_ith(ctx.get(), 0);
        assert(l != nullptr && std::fabs(l[0]) < 100.0f);
    }

    // 8. Concurrent distilled context + fallback ggml context on the same llama_model (no UAF)
    {
        set_env_var("LLAMA_DISTILLED", "1");
        llama_model_params mp = llama_model_default_params();
        llama_model_ptr model(llama_model_load_from_file(tmp_gguf.string().c_str(), mp));
        assert(model != nullptr);

        llama_context_params cp_dist = llama_context_default_params();
        cp_dist.n_ctx = 512;
        llama_context_ptr ctx_dist(llama_init_from_model(model.get(), cp_dist));
        assert(ctx_dist != nullptr);

        // Second context requests embeddings=true -> triggers fallback_reload_ggml_tensors while ctx_dist is alive
        llama_context_params cp_embd = llama_context_default_params();
        cp_embd.n_ctx        = 256;
        cp_embd.embeddings   = true;
        cp_embd.pooling_type = LLAMA_POOLING_TYPE_NONE;
        llama_context_ptr ctx_embd(llama_init_from_model(model.get(), cp_embd));
        assert(ctx_embd != nullptr);

        // ctx_dist must still decode cleanly without UAF
        llama_token tok = 2;
        llama_pos   pos = 0;
        int32_t     ns  = 1;
        llama_seq_id s0 = 0;
        llama_seq_id * sp = &s0;
        int8_t      out = 1;
        llama_batch b = { 1, &tok, nullptr, &pos, &ns, &sp, &out };
        assert(decode_batch(ctx_dist.get(), b) == 0);
        const float * ld = llama_get_logits_ith(ctx_dist.get(), 0);
        assert(ld != nullptr && std::fabs(ld[0] - (2000.0f + 30.0f)) < 1e-4f);

        // File-based state save/load round-trip
        const fs::path tmp_state = fs::temp_directory_path() / ("llama_test_distilled-" + pid_str + ".state");
        std::error_code sec;
        fs::remove(tmp_state, sec);
        assert(llama_state_seq_save_file(ctx_dist.get(), tmp_state.string().c_str(), 0, &tok, 1) > 0);
        llama_memory_clear(llama_get_memory(ctx_dist.get()), true);
        llama_token loaded_tok = LLAMA_TOKEN_NULL;
        size_t n_loaded = 0;
        assert(llama_state_seq_load_file(ctx_dist.get(), tmp_state.string().c_str(), 0, &loaded_tok, 1, &n_loaded) > 0);
        assert(n_loaded == 1 && loaded_tok == tok);
        assert(llama_memory_seq_pos_max(llama_get_memory(ctx_dist.get()), 0) == 0);
        fs::remove(tmp_state, sec);
    }

    // 9. Offline model repacking via llama_distilled_repack_model (explicit + auto-named output)
    {
        const fs::path tmp_repacked = fs::temp_directory_path() / ("llama_test_distilled_repacked-" + pid_str + ".gguf");
        std::error_code rec;
        fs::remove(tmp_repacked, rec);
        char out_path[512] = {};
        char err_buf[256]  = {};
        const int32_t rc = llama_distilled_repack_model(
                tmp_gguf.string().c_str(),
                tmp_repacked.string().c_str(),
                "stub-qwen35-tight",
                nullptr,
                false,
                out_path,
                sizeof(out_path),
                err_buf,
                sizeof(err_buf));
        assert(rc == 0);
        assert(fs::exists(tmp_repacked, rec) && fs::file_size(tmp_repacked, rec) == fs::file_size(tmp_gguf, rec));
        fs::remove(tmp_repacked, rec);

        // Auto-named sidecar and auto-detected plugin via full model_spec + probe_model
        out_path[0] = '\0';
        const int32_t rc_auto = llama_distilled_repack_model(
                tmp_gguf.string().c_str(),
                nullptr,
                nullptr,
                nullptr,
                false,
                out_path,
                sizeof(out_path),
                err_buf,
                sizeof(err_buf));
        assert(rc_auto == 0);
        assert(std::string(out_path).find("-repacked-stub-qwen35-tight.gguf") != std::string::npos);
        assert(fs::exists(out_path, rec));
        fs::remove(out_path, rec);
    }

    std::error_code ec;
    fs::remove(tmp_gguf, ec);
    llama_backend_free();
    std::printf("test-distilled: all checks passed\n");
    return 0;
}
