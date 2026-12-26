#include "lfm3-kkk.h"
#include "lfm3-kkk-gpu-state.h"
#include "lfm3-kkk-gpu-ops.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>

namespace lfm3_kkk {


namespace {

VocabRouter & global_router() {
    static VocabRouter r;
    return r;
}

} // namespace

void init_vocab_router(const llama_vocab * vocab) {
    global_router().bind_vocab(vocab);
}

void register_layer_weights(
        int           il,
        ggml_tensor * w_compress,
        ggml_tensor * w_ocean_gate,
        ggml_tensor * w_harbor_gate,
        int64_t       n_embd_head,
        int64_t       n_head_il,
        int64_t       n_head_kv) {
    register_gpu_layer(il, w_compress, w_ocean_gate, w_harbor_gate, n_embd_head, n_head_il, n_head_kv);
}

void free_all_layers() {
    free_all_gpu_layers();
}

PreparedKkkStep prepare_kkk_memory(
        ggml_context *        ctx0,
        ggml_cgraph  *        gf,
        const llama_hparams & hparams,
        const llama_layer   & layer,
        ggml_tensor *         q_nope_raw,
        ggml_tensor *         k_nope_raw,
        ggml_tensor *         v_cur,
        int64_t               n_tokens,
        int                   il,
        const llama_token *   ubatch_token,
        int64_t               ubatch_n_tokens,
        const llama_pos *     ubatch_pos) {
    PreparedKkkStep prep;
    GpuLayerContext * lr_ptr = get_gpu_layer(il);
    if (!lr_ptr || !lr_ptr->w_compress) {
        return prep;
    }
    GpuLayerContext & lr = *lr_ptr;

    bool allow_state_update = true;
    if (ubatch_n_tokens > 0 && ubatch_pos != nullptr) {
        const llama_pos p0 = ubatch_pos[0];
        const llama_pos p1 = ubatch_pos[ubatch_n_tokens - 1];
        if (p0 == 0 && lr.fw_total_pos > 0 && !(lr.applied_pos_start == 0 && lr.applied_pos_end == p1 && lr.applied_n_tokens == ubatch_n_tokens)) {
            lr.reset_session();
            if (il == 2) {
                global_router().reset_session();
            }
        }
        if (lr.applied_pos_start == p0 && lr.applied_pos_end == p1 && lr.applied_n_tokens == ubatch_n_tokens) {
            allow_state_update = false;
        } else {
            lr.applied_pos_start = p0;
            lr.applied_pos_end   = p1;
            lr.applied_n_tokens  = ubatch_n_tokens;
        }
        lr.last_pos = p1;
    }

    ggml_tensor * m_sys_1d = nullptr;
    ggml_tensor * m_ws_1d  = nullptr;

    double sys_tok_in_batch = 0.0;
    if (n_tokens > 1 && ubatch_token != nullptr && ubatch_n_tokens >= n_tokens && n_tokens <= GpuLayerContext::MAX_BATCH_TOKENS) {
        std::vector<float> h_sys, h_ws;
        global_router().build_masks(ubatch_token, n_tokens, h_sys, h_ws);
        for (float v : h_sys) sys_tok_in_batch += double(v);
        ggml_backend_tensor_set(lr.inp_m_sys, h_sys.data(), 0, size_t(n_tokens) * sizeof(float));
        ggml_backend_tensor_set(lr.inp_m_ws,  h_ws.data(),  0, size_t(n_tokens) * sizeof(float));
        m_sys_1d = ggml_view_1d(ctx0, lr.inp_m_sys, n_tokens, 0);
        m_ws_1d  = ggml_view_1d(ctx0, lr.inp_m_ws,  n_tokens, 0);
    }
    if (allow_state_update && sys_tok_in_batch > 0.0) {
        lr.harbor_seen += sys_tok_in_batch;
    } else {
        m_sys_1d = nullptr;
    }

    build_eviction_single_pass(
        ctx0, gf, lr, q_nope_raw, k_nope_raw, v_cur, m_sys_1d, m_ws_1d,
        n_tokens, KKK_DEFAULT_N_CTX, /*flush_min=*/512, allow_state_update,
        hparams.n_rot(il), hparams.rope_type, hparams.n_ctx_orig_yarn,
        hparams.rope_freq_base_train, hparams.rope_freq_scale_train, layer.rope_freqs,
        prep.out_hb, prep.out_oc, prep.has_bcn);

    prep.q_nope_raw = q_nope_raw;
    prep.rope_freqs = layer.rope_freqs;
    prep.n_rot      = hparams.n_rot(il);
    prep.rope_type  = hparams.rope_type;
    prep.n_ctx_orig = hparams.n_ctx_orig_yarn;
    prep.freq_base  = hparams.rope_freq_base_train;
    prep.freq_scale = hparams.rope_freq_scale_train;
    prep.enabled    = (prep.out_oc != nullptr) || (prep.out_hb != nullptr) || prep.has_bcn;
    return prep;
}

ggml_tensor * fuse_kkk_streams(
        ggml_context *          ctx0,
        ggml_tensor *           attn_out_fw,
        ggml_tensor *           q_roped,
        const PreparedKkkStep & prep,
        int64_t                 n_tokens,
        int64_t                 n_embd_head,
        int64_t                 n_head_il,
        int                     il) {
    if (!prep.enabled) {
        return attn_out_fw;
    }
    GpuLayerContext * lr_ptr = get_gpu_layer(il);
    if (!lr_ptr) {
        return attn_out_fw;
    }
    GpuLayerContext & lr = *lr_ptr;

    ggml_tensor * delta_3d = nullptr;
    if (lr.use_ocean && prep.out_oc != nullptr) {
        ggml_tensor * out_oc = ggml_reshape_3d(ctx0, prep.out_oc, n_embd_head, n_head_il, n_tokens);
        delta_3d = ggml_mul(ctx0, out_oc, lr.gate_oc_3d);
    }

    if (lr.use_harbor && prep.out_hb != nullptr) {
        ggml_tensor * out_hb  = ggml_reshape_3d(ctx0, prep.out_hb, n_embd_head, n_head_il, n_tokens);
        ggml_tensor * hb_term = ggml_mul(ctx0, out_hb, lr.gate_hb_3d);
        delta_3d = (delta_3d != nullptr) ? ggml_add(ctx0, delta_3d, hb_term) : hb_term;
    }

    float t_eff = get_gguf_sys_temp();
    if (get_runtime_temp() >= 0.0f) {
        t_eff = std::min(t_eff, get_runtime_temp());
    }
    t_eff = std::max(0.05f, t_eff);

    ggml_tensor * bcn_3d   = nullptr;
    ggml_tensor * alpha_3d = nullptr;
    ggml_tensor * maxl_3d  = nullptr;
    if (lr.use_beacons && n_tokens == 1 && prep.has_bcn) {
        const float   kq_scale = 1.0f / (std::sqrt(float(n_embd_head)) * t_eff);
        const int64_t k_top    = compute_sdpa_top_k(get_gguf_sys_temp(), get_runtime_temp());
        ggml_tensor * q_src = (prep.q_nope_raw != nullptr) ? prep.q_nope_raw : q_roped;
        build_beacon_topk_read(
            ctx0, lr, q_src, q_roped, prep.n_rot, prep.rope_type, prep.n_ctx_orig,
            prep.freq_base, prep.freq_scale, prep.rope_freqs, kq_scale, k_top,
            bcn_3d, alpha_3d, maxl_3d);
        delta_3d = (delta_3d != nullptr) ? ggml_add(ctx0, delta_3d, bcn_3d) : bcn_3d;
    }

    if (delta_3d == nullptr) {
        return attn_out_fw;
    }

    ggml_tensor * fw_scaled = attn_out_fw;
    if (alpha_3d != nullptr) {
        ggml_tensor * fw_3d     = ggml_reshape_3d(ctx0, attn_out_fw, n_embd_head, n_head_il, n_tokens);
        ggml_tensor * fw_f32    = (fw_3d->type == GGML_TYPE_F32) ? fw_3d : ggml_cast(ctx0, fw_3d, GGML_TYPE_F32);
        ggml_tensor * keep_fw   = ggml_scale_bias(ctx0, alpha_3d, -1.0f, 1.0f);
        ggml_tensor * fw_adj_2d = ggml_reshape_2d(ctx0, ggml_mul(ctx0, fw_f32, keep_fw), n_embd_head * n_head_il, n_tokens);
        fw_scaled = (fw_adj_2d->type == attn_out_fw->type) ? fw_adj_2d : ggml_cast(ctx0, fw_adj_2d, attn_out_fw->type);
    }

    ggml_tensor * delta_2d = ggml_reshape_2d(ctx0, delta_3d, n_embd_head * n_head_il, n_tokens);
    if (delta_2d->type != attn_out_fw->type) {
        delta_2d = ggml_cast(ctx0, delta_2d, attn_out_fw->type);
    }
    return ggml_add(ctx0, fw_scaled, delta_2d);
}

} // namespace lfm3_kkk
