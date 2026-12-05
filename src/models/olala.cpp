#include "models.h"
#include "llama-memory-recurrent.h"

#include <cmath>

static constexpr float OLALA_PI = 3.14159265358979323846f;

// Mamba-3 keeps the decay rate away from zero
static constexpr float OLALA_A_FLOOR = 1e-4f;

// the geodesic residual update rotates the stream by at most this angle
static constexpr float OLALA_GEO_MAX_ANGLE = OLALA_PI / 4.0f;

// tokens per chunk of the Mamba-3 scan
static constexpr int64_t OLALA_CHUNK = 64;

// the reference adds this constant to the attention gate projection (zero centered gate)
static constexpr float OLALA_GATE_BIAS = 1.15f;

void llama_model_olala::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTN_LOGIT_SOFTCAPPING,      hparams.f_attn_logit_softcapping);
    ml.get_key(LLM_KV_ATTENTION_SCALE,             hparams.f_attention_scale);
    ml.get_key(LLM_KV_ATTENTION_TPA_RANK,          hparams.n_tpa_rank);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);

    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;

    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_MIMO_RANK,      hparams.ssm_mimo_rank);

    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,                   hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,              hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,               hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,                hparams.expert_gating_func);

    hparams.attn_soft_cap = true;

    // the scalable softmax and the token shift read log(pos + 1) from the attention temperature input
    hparams.n_attn_temp_floor_scale = 1;
    hparams.f_attn_temp_scale       = 1.0f;
    hparams.f_attn_temp_offset      = 0.0f;

    // the Mamba-3 layers have no kv head, every attention layer slides
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        hparams.is_recr_impl[il] = hparams.n_head_kv(il) == 0;
        hparams.is_swa_impl[il]  = !hparams.is_recr_impl[il];
    }

    if (hparams.ssm_n_group != 1) {
        throw std::runtime_error("olala: only ssm.group_count == 1 is supported");
    }
    if (hparams.n_tpa_rank == 0 || hparams.ssm_mimo_rank == 0 || hparams.ssm_dt_rank == 0 || hparams.ssm_d_inner % hparams.ssm_dt_rank != 0) {
        throw std::runtime_error("olala: invalid TPA rank, MIMO rank or Mamba-3 head count");
    }
    if (hparams.n_rot() > hparams.ssm_d_state) {
        throw std::runtime_error("olala: the rotary dims do not fit in the state");
    }
    // each kv group holds at least one signal head and its noise head
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        const uint32_t n_head_kv = hparams.n_head_kv(il);
        if (n_head_kv > 0 && (hparams.n_head(il) <= n_head_kv || hparams.n_head(il) % n_head_kv != 0)) {
            throw std::runtime_error("olala: the head count must be a multiple of the kv head count, and larger");
        }
    }

    // the attention layers keep the raw K and V of the previous token in the same recurrent row
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.is_recr(il) && 2*hparams.n_embd_k_gqa(il) > hparams.n_embd_r()) {
            throw std::runtime_error("olala: the token shift state does not fit in the recurrent row");
        }
    }

    switch (hparams.n_layer()) {
        case 36: type = LLM_TYPE_7B_A1B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_olala::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t d_inner    = hparams.ssm_d_inner;
    const int64_t d_state    = hparams.ssm_d_state;
    const int64_t n_ssm_head = hparams.ssm_dt_rank;
    const int64_t head_dim   = d_inner / n_ssm_head;
    const int64_t n_mimo     = hparams.ssm_mimo_rank;
    const int64_t n_angle    = n_rot / 2;
    // z, x, dt, A and trap per head, then B, C and the angles
    const int64_t d_in_proj  = 2*d_inner + 3*n_ssm_head + 2*n_mimo*d_state + n_angle;

    const int64_t n_tpa      = hparams.n_tpa_rank;
    const int64_t n_embd_moe = hparams.moe_latent_size;
    const int64_t n_ff_exp   = hparams.n_ff_exp();
    const int64_t n_ff_shexp = hparams.n_ff_shexp;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);
    output   = create_tensor(tn(LLM_TENSOR_OUTPUT,     "weight"), {n_embd, n_vocab}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];
        auto & o     = layer.olala;

        if (hparams.is_recr(i)) {
            layer.ssm_in     = create_tensor(tn(LLM_TENSOR_SSM_IN,     "weight", i), {n_embd, d_in_proj}, 0);
            layer.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   i), {n_ssm_head}, 0);
            layer.ssm_b_norm = create_tensor(tn(LLM_TENSOR_SSM_B_NORM, "weight", i), {d_state}, 0);
            layer.ssm_c_norm = create_tensor(tn(LLM_TENSOR_SSM_C_NORM, "weight", i), {d_state}, 0);
            o.ssm_b_b        = create_tensor(tn(LLM_TENSOR_SSM_B,      "bias",   i), {d_state, n_mimo, n_ssm_head}, 0);
            o.ssm_c_b        = create_tensor(tn(LLM_TENSOR_SSM_C,      "bias",   i), {d_state, n_mimo, n_ssm_head}, 0);
            layer.ssm_d      = create_tensor(tn(LLM_TENSOR_SSM_D,                i), {n_ssm_head}, 0);
            o.ssm_mimo_x     = create_tensor(tn(LLM_TENSOR_SSM_MIMO_X,           i), {head_dim, n_mimo, n_ssm_head}, 0);
            o.ssm_mimo_z     = create_tensor(tn(LLM_TENSOR_SSM_MIMO_Z,           i), {head_dim, n_mimo, n_ssm_head}, 0);
            o.ssm_mimo_out   = create_tensor(tn(LLM_TENSOR_SSM_MIMO_OUT,         i), {head_dim, n_mimo, n_ssm_head}, 0);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", i), {d_inner, n_embd}, 0);
        } else {
            const int64_t n_head_kv_l = hparams.n_head_kv(i);
            const int64_t n_signal    = n_head - n_head_kv_l;

            layer.wq           = create_tensor(tn(LLM_TENSOR_ATTN_Q,           "weight", i), {n_embd, n_embd_head_k * n_head}, 0);
            layer.attn_q_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM,      "weight", i), {n_embd_head_k}, 0);
            layer.attn_k_norm  = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM,      "weight", i), {n_embd_head_k}, 0);
            o.tpa_k_a          = create_tensor(tn(LLM_TENSOR_ATTN_TPA_K_A,     "weight", i), {n_embd, n_tpa * n_head_kv_l}, 0);
            o.tpa_k_b          = create_tensor(tn(LLM_TENSOR_ATTN_TPA_K_B,     "weight", i), {n_embd, n_tpa * n_embd_head_k}, 0);
            o.tpa_v_a          = create_tensor(tn(LLM_TENSOR_ATTN_TPA_V_A,     "weight", i), {n_embd, n_tpa * n_head_kv_l}, 0);
            o.tpa_v_b          = create_tensor(tn(LLM_TENSOR_ATTN_TPA_V_B,     "weight", i), {n_embd, n_tpa * n_embd_head_v}, 0);
            o.shift_k          = create_tensor(tn(LLM_TENSOR_ATTN_SHIFT_K,     "weight", i), {n_embd, n_head_kv_l}, 0);
            o.shift_v          = create_tensor(tn(LLM_TENSOR_ATTN_SHIFT_V,     "weight", i), {n_embd, n_head_kv_l}, 0);
            layer.attn_ssmax_s = create_tensor(tn(LLM_TENSOR_ATTN_SSMAX,       "weight", i), {n_head}, 0);
            o.diff_lambda      = create_tensor(tn(LLM_TENSOR_ATTN_DIFF_LAMBDA, "weight", i), {n_embd, n_head_kv_l}, 0);
            layer.wqkv_gate    = create_tensor(tn(LLM_TENSOR_ATTN_GATE,        "weight", i), {n_embd, n_embd_head_v * n_signal}, 0);
            layer.wo           = create_tensor(tn(LLM_TENSOR_ATTN_OUT,         "weight", i), {n_embd_head_v * n_signal, n_embd}, 0);
        }

        o.attn_geo   = create_tensor(tn(LLM_TENSOR_ATTN_GEO, "weight", i), {1}, 0);
        o.attn_geo_b = create_tensor(tn(LLM_TENSOR_ATTN_GEO, "bias",   i), {1}, 0);
        o.ffn_geo    = create_tensor(tn(LLM_TENSOR_FFN_GEO,  "weight", i), {1}, 0);
        o.ffn_geo_b  = create_tensor(tn(LLM_TENSOR_FFN_GEO,  "bias",   i), {1}, 0);

        // the router reads the full stream, the experts run in the latent space
        layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, 0);
        layer.ffn_latent_down = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN, "weight", i), {n_embd, n_embd_moe}, 0);
        layer.ffn_up_exps     = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,     "weight", i), {n_embd_moe, n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,   "weight", i), {n_ff_exp, n_embd_moe, n_expert}, 0);
        layer.ffn_latent_up   = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,   "weight", i), {n_embd_moe, n_embd}, 0);
        layer.ffn_up_shexp    = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,    "weight", i), {n_embd, n_ff_shexp}, 0);
        layer.ffn_down_shexp  = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,  "weight", i), {n_ff_shexp, n_embd}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_olala::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

// rotates x towards g on the sphere of radius |x|; the plane of the rotation is spanned by x and g, so it is not a rope
ggml_tensor * llama_model_olala::graph::build_geodesic(ggml_tensor * x, ggml_tensor * g, ggml_tensor * scale, ggml_tensor * bias, int il) {
    ggml_tensor * xx = ggml_sum_rows(ctx0, ggml_sqr(ctx0, x));
    ggml_tensor * xg = ggml_sum_rows(ctx0, ggml_mul(ctx0, x, g));

    ggml_tensor * tangent = ggml_sub(ctx0, g, ggml_mul(ctx0, x, ggml_div(ctx0, xg, ggml_clamp(ctx0, xx, 1e-12f, INFINITY))));
    ggml_tensor * t_norm  = ggml_clamp(ctx0, ggml_sqrt(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, tangent))), 1e-8f, INFINITY);
    ggml_tensor * r       = ggml_clamp(ctx0, ggml_sqrt(ctx0, xx), 1e-6f, INFINITY);

    ggml_tensor * theta = ggml_clamp(ctx0, ggml_div(ctx0, t_norm, r), -INFINITY, OLALA_GEO_MAX_ANGLE);
    theta = ggml_add(ctx0, ggml_mul(ctx0, theta, scale), bias);
    theta = ggml_clamp(ctx0, theta, -INFINITY, OLALA_GEO_MAX_ANGLE);
    cb(theta, "geo_theta", il);

    ggml_tensor * cs   = ggml_cos(ctx0, theta);
    ggml_tensor * step = ggml_div(ctx0, ggml_mul(ctx0, r, ggml_sin(ctx0, theta)), t_norm);

    // keep the scalar chain in one run of nodes, so a backend can fuse it
    ggml_build_forward_expand(gf, cs);
    ggml_build_forward_expand(gf, step);

    return ggml_add(ctx0, ggml_mul(ctx0, x, cs), ggml_mul(ctx0, tangent, step));
}

ggml_tensor * llama_model_olala::graph::build_mamba3_layer(const llama_model & model, ggml_tensor * cur, llm_graph_input_rs * inp, int il) {
    const auto & layer = model.layers[il];
    const auto & o     = layer.olala;

    const auto * mctx_cur = inp->mctx;
    const uint32_t kv_head = mctx_cur->get_head();

    const int64_t d_inner  = hparams.ssm_d_inner;
    const int64_t d_state  = hparams.ssm_d_state;
    const int64_t n_head   = hparams.ssm_dt_rank;
    const int64_t head_dim = d_inner / n_head;
    const int64_t n_mimo   = hparams.ssm_mimo_rank;
    const int64_t n_angle  = hparams.n_rot() / 2;
    const int64_t n_inp_h  = 2*head_dim + 3;

    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_seqs       = ubatch.n_seqs;
    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    // heads and sequences share one dim, heads first
    const int64_t n_hs = n_head * n_seqs;

    // recurrent row: the cumulative angles, then the B and x of the previous token
    ggml_tensor * r_all = mctx_cur->get_r_l(il);
    ggml_tensor * s_all = mctx_cur->get_s_l(il);
    ggml_tensor * r_rs  = build_rs(inp, r_all, hparams.n_embd_r(), n_seqs);
    ggml_tensor * s_rs  = build_rs(inp, s_all, hparams.n_embd_s(), n_seqs);

    const size_t es_r  = ggml_element_size(r_all);
    const size_t off_k = n_angle*n_head*es_r;
    const size_t off_x = off_k + n_mimo*n_head*d_state*es_r;

    ggml_tensor * angle_state = ggml_cont(ctx0, ggml_view_2d(ctx0, r_rs, n_angle*n_head, n_seqs, r_rs->nb[1], 0));
    ggml_tensor * k_state     = ggml_cont(ctx0, ggml_view_2d(ctx0, r_rs, n_mimo*n_head*d_state, n_seqs, r_rs->nb[1], off_k));
    ggml_tensor * x_state     = ggml_cont(ctx0, ggml_view_2d(ctx0, r_rs, head_dim*n_head, n_seqs, r_rs->nb[1], off_x));
    angle_state = ggml_reshape_3d(ctx0, angle_state, 1, n_angle, n_hs);
    k_state     = ggml_reshape_4d(ctx0, k_state, d_state, n_mimo, 1, n_hs);
    x_state     = ggml_reshape_3d(ctx0, x_state, head_dim, 1, n_hs);

    ggml_tensor * ssm_state = ggml_reshape_3d(ctx0, s_rs, d_state, head_dim, n_hs);

    ggml_tensor * zxbc = build_lora_mm(layer.ssm_in, cur);
    cb(zxbc, "ssm_in", il);
    zxbc = ggml_reshape_3d(ctx0, zxbc, zxbc->ne[0], n_seq_tokens, n_seqs);
    const size_t es = ggml_element_size(zxbc);

    // per head inputs, {ne0, n_seq_tokens, n_hs}
    auto head_input = [&](int64_t ne0, int64_t off) {
        ggml_tensor * t = ggml_view_4d(ctx0, zxbc, ne0, n_head, n_seq_tokens, n_seqs, n_inp_h*es, zxbc->nb[1], zxbc->nb[2], off*es);
        t = ggml_cont(ctx0, ggml_permute(ctx0, t, 0, 2, 1, 3));
        return ggml_reshape_3d(ctx0, t, ne0, n_seq_tokens, n_hs);
    };
    ggml_tensor * z    = head_input(head_dim, 0);
    ggml_tensor * x    = head_input(head_dim, head_dim);
    ggml_tensor * dt   = head_input(1, 2*head_dim);
    ggml_tensor * a    = head_input(1, 2*head_dim + 1);
    ggml_tensor * trap = head_input(1, 2*head_dim + 2);

    dt = ggml_softplus(ctx0, ggml_add(ctx0, dt, ggml_reshape_3d(ctx0, layer.ssm_dt_b, 1, 1, n_head)));
    a  = ggml_clamp(ctx0, ggml_neg(ctx0, ggml_softplus(ctx0, a)), -INFINITY, -OLALA_A_FLOOR);

    // log decay of the state, and the trapezoid weights of B_t x_t and B_{t-1} x_{t-1}
    ggml_tensor * adt = ggml_mul(ctx0, a, dt);
    ggml_tensor * gam = ggml_mul(ctx0, ggml_sigmoid(ctx0, trap), dt);
    ggml_tensor * dlt = ggml_mul(ctx0, ggml_sub(ctx0, dt, gam), ggml_exp(ctx0, adt));
    cb(adt, "ssm_adt", il);

    const int64_t off_bc = n_head*n_inp_h;

    // B and C are shared by the heads, {d_state, n_mimo, n_seq_tokens, n_hs} with a per head bias
    auto build_bc = [&](int64_t off, ggml_tensor * norm, ggml_tensor * bias) {
        ggml_tensor * t = ggml_view_4d(ctx0, zxbc, d_state, n_mimo, n_seq_tokens, n_seqs, d_state*es, zxbc->nb[1], zxbc->nb[2], off*es);
        t = build_norm(ggml_cont(ctx0, t), norm, nullptr, LLM_NORM_RMS, il);
        t = ggml_reshape_3d(ctx0, t, d_state*n_mimo*n_seq_tokens, 1, n_seqs);
        t = ggml_repeat_4d(ctx0, t, t->ne[0], n_head, n_seqs, 1);
        t = ggml_reshape_4d(ctx0, t, d_state, n_mimo, n_seq_tokens, n_hs);
        return ggml_add(ctx0, t, ggml_reshape_4d(ctx0, bias, d_state, n_mimo, 1, n_head));
    };
    ggml_tensor * k = build_bc(off_bc,                  layer.ssm_b_norm, o.ssm_b_b);
    ggml_tensor * q = build_bc(off_bc + n_mimo*d_state, layer.ssm_c_norm, o.ssm_c_b);

    // data-dependent rotary angles, accumulated along the sequence, {n_seq_tokens, n_angle, n_hs}
    ggml_tensor * angle = ggml_view_3d(ctx0, zxbc, n_angle, n_seq_tokens, n_seqs, zxbc->nb[1], zxbc->nb[2], (off_bc + 2*n_mimo*d_state)*es);
    angle = ggml_tanh(ctx0, ggml_cont(ctx0, angle));
    angle = ggml_reshape_3d(ctx0, angle, n_angle*n_seq_tokens, 1, n_seqs);
    angle = ggml_repeat_4d(ctx0, angle, angle->ne[0], n_head, n_seqs, 1);
    angle = ggml_reshape_3d(ctx0, angle, n_angle, n_seq_tokens, n_hs);
    angle = ggml_mul(ctx0, angle, ggml_scale(ctx0, dt, OLALA_PI));
    angle = ggml_cumsum(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, angle, 1, 0, 2, 3)));
    angle = ggml_add(ctx0, angle, angle_state);
    cb(angle, "ssm_angle", il);

    ggml_tensor * angle_last = ggml_view_3d(ctx0, angle, 1, n_angle, n_hs, angle->nb[1], angle->nb[2], (n_seq_tokens - 1)*ggml_element_size(angle));
    angle_last = ggml_cont(ctx0, angle_last);
    angle_last = ggml_sub(ctx0, angle_last, ggml_scale(ctx0, ggml_floor(ctx0, ggml_scale(ctx0, angle_last, 0.5f/OLALA_PI)), 2.0f*OLALA_PI));

    angle = ggml_cont(ctx0, ggml_permute(ctx0, angle, 1, 0, 2, 3));
    ggml_tensor * cos_a = ggml_reshape_4d(ctx0, ggml_cos(ctx0, angle), n_angle, 1, n_seq_tokens, n_hs);
    ggml_tensor * sin_a = ggml_reshape_4d(ctx0, ggml_sin(ctx0, angle), n_angle, 1, n_seq_tokens, n_hs);

    // emit cos and sin first, so that each rotation below is one run of nodes a backend can fuse
    ggml_build_forward_expand(gf, cos_a);
    ggml_build_forward_expand(gf, sin_a);

    // rotates the pairs (i, i + d_state/2) for i < n_angle; each pair has its own data-dependent angle, not a position times a frequency, so it is not a rope
    auto rotate = [&](ggml_tensor * t) {
        const size_t off_hi = (d_state/2)*ggml_element_size(t);
        ggml_tensor * t0 = ggml_view_4d(ctx0, t, n_angle, t->ne[1], t->ne[2], t->ne[3], t->nb[1], t->nb[2], t->nb[3], 0);
        ggml_tensor * t1 = ggml_view_4d(ctx0, t, n_angle, t->ne[1], t->ne[2], t->ne[3], t->nb[1], t->nb[2], t->nb[3], off_hi);
        ggml_tensor * r0 = ggml_sub(ctx0, ggml_mul(ctx0, t0, cos_a), ggml_mul(ctx0, t1, sin_a));
        ggml_tensor * r1 = ggml_add(ctx0, ggml_mul(ctx0, t0, sin_a), ggml_mul(ctx0, t1, cos_a));
        t = ggml_set(ctx0, t, r0, t->nb[1], t->nb[2], t->nb[3], 0);
        return ggml_set_inplace(ctx0, t, r1, t->nb[1], t->nb[2], t->nb[3], off_hi);
    };
    k = rotate(k);
    q = rotate(q);
    cb(k, "ssm_k", il);
    cb(q, "ssm_q", il);

    // the MIMO ranks see x and z through per rank scales, {head_dim, n_mimo, n, n_hs}
    auto expand_mimo = [&](ggml_tensor * t, ggml_tensor * w) {
        t = ggml_reshape_4d(ctx0, t, head_dim, 1, t->ne[1], n_hs);
        t = ggml_repeat_4d(ctx0, t, head_dim, n_mimo, t->ne[2], n_hs);
        return ggml_mul(ctx0, t, ggml_reshape_4d(ctx0, w, head_dim, n_mimo, 1, n_head));
    };

    // B and x of the previous token, the state for the first one
    ggml_tensor * k_prev = k_state;
    ggml_tensor * x_prev = x_state;
    if (n_seq_tokens > 1) {
        k_prev = ggml_concat(ctx0, ggml_reshape_3d(ctx0, k_state, d_state*n_mimo, 1, n_hs),
                ggml_view_3d(ctx0, k, d_state*n_mimo, n_seq_tokens - 1, n_hs, k->nb[2], k->nb[3], 0), 1);
        x_prev = ggml_concat(ctx0, x_state, ggml_view_3d(ctx0, x, head_dim, n_seq_tokens - 1, n_hs, x->nb[1], x->nb[2], 0), 1);
    }

    ggml_tensor * v      = expand_mimo(x,      o.ssm_mimo_x);
    ggml_tensor * v_prev = expand_mimo(x_prev, o.ssm_mimo_x);

    // the trapezoid rule makes the state update a rank 2*n_mimo product, {ne0, 2*n_mimo, n_seq_tokens*n_hs}
    const int64_t n_kx = 2*n_mimo;
    ggml_tensor * gam4 = ggml_reshape_4d(ctx0, gam, 1, 1, n_seq_tokens, n_hs);
    ggml_tensor * dlt4 = ggml_reshape_4d(ctx0, dlt, 1, 1, n_seq_tokens, n_hs);
    ggml_tensor * kx = ggml_concat(ctx0,
            ggml_reshape_3d(ctx0, k,      d_state, n_mimo, n_seq_tokens*n_hs),
            ggml_reshape_3d(ctx0, k_prev, d_state, n_mimo, n_seq_tokens*n_hs), 1);
    ggml_tensor * vx = ggml_concat(ctx0,
            ggml_reshape_3d(ctx0, ggml_mul(ctx0, v,      gam4), head_dim, n_mimo, n_seq_tokens*n_hs),
            ggml_reshape_3d(ctx0, ggml_mul(ctx0, v_prev, dlt4), head_dim, n_mimo, n_seq_tokens*n_hs), 1);

    ggml_tensor * y;
    ggml_tensor * state;
    if (n_seq_tokens == 1) {
        // one step: h = exp(adt) h + kx vx^T, y = h^T q
        kx = ggml_cont(ctx0, ggml_transpose(ctx0, kx));
        vx = ggml_cont(ctx0, ggml_transpose(ctx0, vx));
        state = ggml_mul(ctx0, ssm_state, ggml_reshape_3d(ctx0, ggml_exp(ctx0, adt), 1, 1, n_hs));
        state = ggml_add(ctx0, state, ggml_mul_mat(ctx0, kx, vx));
        y = ggml_mul_mat(ctx0, state, ggml_reshape_3d(ctx0, q, d_state, n_mimo, n_hs));
        y = ggml_reshape_4d(ctx0, y, head_dim, n_mimo, 1, n_hs);
    } else {
        // chunked scan, the zero padding leaves the state unchanged
        const int64_t chunk    = std::min(n_seq_tokens, OLALA_CHUNK);
        const int64_t n_chunks = (n_seq_tokens + chunk - 1)/chunk;
        const int64_t n_pad    = n_chunks*chunk - n_seq_tokens;
        const int64_t n_b      = n_chunks*n_hs;

        ggml_tensor * qc = q;
        kx = ggml_reshape_4d(ctx0, kx, d_state,  n_kx, n_seq_tokens, n_hs);
        vx = ggml_reshape_4d(ctx0, vx, head_dim, n_kx, n_seq_tokens, n_hs);
        if (n_pad > 0) {
            qc  = ggml_pad(ctx0, qc,  0, 0, n_pad, 0);
            kx  = ggml_pad(ctx0, kx,  0, 0, n_pad, 0);
            vx  = ggml_pad(ctx0, vx,  0, 0, n_pad, 0);
            adt = ggml_pad(ctx0, adt, 0, n_pad, 0, 0);
        }
        qc = ggml_reshape_3d(ctx0, qc, d_state, n_mimo*chunk, n_b);
        kx = ggml_reshape_3d(ctx0, kx, d_state, n_kx*chunk,   n_b);
        vx = ggml_reshape_4d(ctx0, vx, head_dim, n_kx, chunk, n_b);
        vx = ggml_cont(ctx0, ggml_permute(ctx0, vx, 2, 0, 1, 3));
        vx = ggml_reshape_3d(ctx0, vx, n_kx*chunk, head_dim, n_b);

        // decay[s, t] = exp(cs_t - cs_s) for s <= t, from the cumulated log decays cs {n, nb}
        auto build_decay = [&](ggml_tensor * cs) {
            const int64_t n  = cs->ne[0];
            const int64_t nb = cs->ne[1];
            ggml_tensor * decay = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, cs, 1, n, nb), n, n, nb, 1);
            decay = ggml_sub(ctx0, decay, ggml_reshape_3d(ctx0, cs, n, 1, nb));
            return ggml_tri(ctx0, ggml_exp(ctx0, ggml_tri(ctx0, decay, GGML_TRI_TYPE_LOWER_DIAG)), GGML_TRI_TYPE_LOWER_DIAG);
        };
        ggml_tensor * cs    = ggml_cumsum(ctx0, ggml_reshape_2d(ctx0, adt, chunk, n_b));
        ggml_tensor * decay = build_decay(cs);

        // within the chunk
        ggml_tensor * kq = ggml_mul_mat(ctx0, kx, qc);
        kq = ggml_reshape_4d(ctx0, kq, n_kx, chunk, n_mimo, chunk*n_b);
        kq = ggml_mul(ctx0, kq, ggml_reshape_4d(ctx0, decay, 1, chunk, 1, chunk*n_b));
        kq = ggml_reshape_3d(ctx0, kq, n_kx*chunk, n_mimo*chunk, n_b);
        y = ggml_mul_mat(ctx0, vx, kq);

        // state that each chunk alone leaves at its end
        ggml_tensor * cs_end = ggml_view_2d(ctx0, cs, 1, n_b, cs->nb[1], (chunk - 1)*ggml_element_size(cs));
        ggml_tensor * to_end = ggml_exp(ctx0, ggml_neg(ctx0, ggml_sub(ctx0, cs, cs_end)));
        ggml_tensor * kw = ggml_mul(ctx0, ggml_reshape_4d(ctx0, kx, d_state, n_kx, chunk, n_b), ggml_reshape_4d(ctx0, to_end, 1, 1, chunk, n_b));
        kw = ggml_cont(ctx0, ggml_permute(ctx0, kw, 2, 0, 1, 3));
        kw = ggml_reshape_3d(ctx0, kw, n_kx*chunk, d_state, n_b);
        ggml_tensor * s_chunk = ggml_mul_mat(ctx0, kw, vx);

        // the states at the start of each chunk and at the end are one decay product over the sources: the initial state, then each chunk alone
        ggml_tensor * cs_chunk = ggml_cumsum(ctx0, ggml_reshape_2d(ctx0, ggml_cont(ctx0, cs_end), n_chunks, n_hs));
        cs_chunk = ggml_concat(ctx0, ggml_scale(ctx0, ggml_view_2d(ctx0, cs_chunk, 1, n_hs, cs_chunk->nb[1], 0), 0.0f), cs_chunk, 0);
        ggml_tensor * sources = ggml_concat(ctx0,
                ggml_reshape_3d(ctx0, ssm_state, d_state*head_dim, 1,        n_hs),
                ggml_reshape_3d(ctx0, s_chunk,   d_state*head_dim, n_chunks, n_hs), 1);
        sources = ggml_cont(ctx0, ggml_transpose(ctx0, sources));
        ggml_tensor * states = ggml_mul_mat(ctx0, sources, build_decay(cs_chunk));

        state = ggml_view_3d(ctx0, states, d_state, head_dim, n_hs, ggml_row_size(states->type, d_state), states->nb[2], n_chunks*states->nb[1]);
        states = ggml_cont(ctx0, ggml_view_3d(ctx0, states, d_state*head_dim, n_chunks, n_hs, states->nb[1], states->nb[2], 0));

        // from the state at the chunk start
        states = ggml_reshape_3d(ctx0, states, d_state, head_dim, n_b);
        ggml_tensor * y_state = ggml_mul_mat(ctx0, states, qc);
        y_state = ggml_mul(ctx0, ggml_reshape_4d(ctx0, y_state, head_dim, n_mimo, chunk, n_b), ggml_reshape_4d(ctx0, ggml_exp(ctx0, cs), 1, 1, chunk, n_b));
        y = ggml_add(ctx0, ggml_reshape_4d(ctx0, y, head_dim, n_mimo, chunk, n_b), y_state);

        y = ggml_reshape_4d(ctx0, y, head_dim, n_mimo, n_seq_tokens + n_pad, n_hs);
        if (n_pad > 0) {
            y = ggml_view_4d(ctx0, y, head_dim, n_mimo, n_seq_tokens, n_hs, y->nb[1], y->nb[2], y->nb[3], 0);
        }
    }
    cb(state, "ssm_state", il);

    // skip connection, gate and the sum over the ranks
    y = ggml_add(ctx0, y, ggml_mul(ctx0, v, ggml_reshape_4d(ctx0, layer.ssm_d, 1, 1, 1, n_head)));
    y = ggml_mul(ctx0, y, ggml_silu(ctx0, expand_mimo(z, o.ssm_mimo_z)));
    y = ggml_mul(ctx0, y, ggml_reshape_4d(ctx0, o.ssm_mimo_out, head_dim, n_mimo, 1, n_head));
    y = ggml_sum_rows(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, y, 1, 0, 2, 3)));
    y = ggml_reshape_4d(ctx0, y, head_dim, n_seq_tokens, n_head, n_seqs);
    y = ggml_cont(ctx0, ggml_permute(ctx0, y, 0, 2, 1, 3));
    y = ggml_reshape_2d(ctx0, y, d_inner, n_seq_tokens*n_seqs);
    cb(y, "ssm_y", il);

    // y reaches 3e17 in a few layers: project it divided by its RMS and scale the result back, so the Q8 blocks of a quantized ssm_out stay in F16 range
    // the squares are taken on y/2^20 since y^2 can pass the F32 max, a power of two leaves the RMS exact
    const float y_pre = 1.0f/(1 << 20);
    ggml_tensor * y_rms = ggml_sqrt(ctx0, ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, ggml_scale(ctx0, y, y_pre))), 1.0f/d_inner));
    y_rms = ggml_scale(ctx0, y_rms, 1.0f/y_pre);
    y_rms = ggml_clamp(ctx0, y_rms, 1e-30f, INFINITY);
    cur = build_lora_mm(layer.ssm_out, ggml_div(ctx0, y, y_rms));
    cur = ggml_mul(ctx0, cur, y_rms);
    cb(cur, "ssm_out", il);

    // the states are read in place: store the new ones once the output is built
    ggml_build_forward_expand(gf, cur);

    ggml_tensor * k_last = ggml_view_4d(ctx0, k, d_state, n_mimo, 1, n_hs, k->nb[1], k->nb[2], k->nb[3], (n_seq_tokens - 1)*k->nb[2]);
    ggml_tensor * x_last = ggml_view_3d(ctx0, x, head_dim, 1, n_hs, x->nb[1], x->nb[2], (n_seq_tokens - 1)*x->nb[1]);

    auto store_r = [&](ggml_tensor * t, int64_t n, size_t off) {
        t = ggml_reshape_2d(ctx0, ggml_cont(ctx0, t), n, n_seqs);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, t, ggml_view_2d(ctx0, r_all, n, n_seqs, r_all->nb[1], kv_head*r_all->nb[1] + off)));
    };
    store_r(angle_last, n_angle*n_head,         0);
    store_r(k_last,     n_mimo*n_head*d_state,  off_k);
    store_r(x_last,     head_dim*n_head,        off_x);

    ggml_build_forward_expand(gf, ggml_cpy(ctx0, state,
            ggml_view_1d(ctx0, s_all, hparams.n_embd_s()*n_seqs, kv_head*s_all->nb[1])));

    return cur;
}

ggml_tensor * llama_model_olala::graph::build_attn_layer(const llama_model & model, ggml_tensor * cur, ggml_tensor * ssmax_pos,
        llm_graph_input_mem_hybrid_iswa * inp, int il) {
    const auto & layer = model.layers[il];
    const auto & o     = layer.olala;

    const auto * mctx_cur = inp->get_recr()->mctx;
    const uint32_t kv_head = mctx_cur->get_head();

    const int64_t n_embd_head = hparams.n_embd_head_k();
    const int64_t n_head_kv   = hparams.n_head_kv(il);
    const int64_t n_embd_kv   = n_embd_head*n_head_kv;
    const int64_t n_tpa       = hparams.n_tpa_rank;
    // each kv group holds its signal heads, then one noise head
    const int64_t n_group     = n_head/n_head_kv;

    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_seqs       = ubatch.n_seqs;
    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    ggml_tensor * Qcur = build_lora_mm(layer.wq, cur);
    Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head, n_tokens);
    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);

    // scalable softmax: s * log(pos + 1) per head
    ggml_tensor * ssmax = ggml_repeat_4d(ctx0, ssmax_pos, 1, n_head, n_tokens, 1);
    ssmax = ggml_mul(ctx0, ssmax, ggml_reshape_3d(ctx0, layer.attn_ssmax_s, 1, n_head, 1));
    Qcur = ggml_mul(ctx0, Qcur, ssmax);
    cb(Qcur, "Qcur", il);

    // tensor product K and V: per head factors times shared bases, {n_embd_head, n_head_kv, n_tokens}
    auto build_tpa = [&](ggml_tensor * wa, ggml_tensor * wb) {
        ggml_tensor * fa = ggml_reshape_3d(ctx0, build_lora_mm(wa, cur), n_tpa, n_head_kv, n_tokens);
        ggml_tensor * fb = ggml_reshape_3d(ctx0, build_lora_mm(wb, cur), n_embd_head, n_tpa, n_tokens);
        fb = ggml_cont(ctx0, ggml_transpose(ctx0, fb));
        return ggml_mul_mat(ctx0, fb, fa);
    };
    ggml_tensor * k_raw = build_tpa(o.tpa_k_a, o.tpa_k_b);
    ggml_tensor * v_raw = build_tpa(o.tpa_v_a, o.tpa_v_b);
    cb(k_raw, "k_raw", il);
    cb(v_raw, "v_raw", il);

    // recurrent row: the raw K and V of the previous token
    ggml_tensor * r_all = mctx_cur->get_r_l(il);
    ggml_tensor * r_rs  = build_rs(inp->get_recr(), r_all, hparams.n_embd_r(), n_seqs);
    const size_t es_r = ggml_element_size(r_all);

    // no shift on the first token of a sequence
    ggml_tensor * not_first = ggml_step(ctx0, ssmax_pos);

    // mixes in the previous token: t + alpha * (t_prev - t)
    auto token_shift = [&](ggml_tensor * t, size_t off, ggml_tensor * w) {
        t = ggml_reshape_4d(ctx0, t, n_embd_head, n_head_kv, n_seq_tokens, n_seqs);
        ggml_tensor * prev = ggml_view_4d(ctx0, r_rs, n_embd_head, n_head_kv, 1, n_seqs, n_embd_head*es_r, n_embd_kv*es_r, r_rs->nb[1], off);
        prev = ggml_cont(ctx0, prev);
        if (n_seq_tokens > 1) {
            prev = ggml_concat(ctx0, prev, ggml_view_4d(ctx0, t, n_embd_head, n_head_kv, n_seq_tokens - 1, n_seqs, t->nb[1], t->nb[2], t->nb[3], 0), 2);
        }
        ggml_tensor * alpha = ggml_sigmoid(ctx0, build_lora_mm(w, cur));
        alpha = ggml_mul(ctx0, ggml_reshape_3d(ctx0, alpha, 1, n_head_kv, n_tokens), not_first);
        alpha = ggml_reshape_4d(ctx0, alpha, 1, n_head_kv, n_seq_tokens, n_seqs);
        t = ggml_add(ctx0, t, ggml_mul(ctx0, ggml_sub(ctx0, prev, t), alpha));
        return ggml_reshape_3d(ctx0, t, n_embd_head, n_head_kv, n_tokens);
    };
    ggml_tensor * Kcur = token_shift(k_raw, 0,              o.shift_k);
    ggml_tensor * Vcur = token_shift(v_raw, n_embd_kv*es_r, o.shift_v);

    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_tensor * attn = build_attn(inp->get_attn(),
            nullptr, nullptr,
            Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, hparams.f_attention_scale, il);

    // differential attention: signal heads minus the weighted noise head of their group
    attn = ggml_reshape_4d(ctx0, attn, n_embd_head, n_group, n_head_kv, n_tokens);
    ggml_tensor * sig = ggml_view_4d(ctx0, attn, n_embd_head, n_group - 1, n_head_kv, n_tokens, attn->nb[1], attn->nb[2], attn->nb[3], 0);
    ggml_tensor * noi = ggml_view_4d(ctx0, attn, n_embd_head, 1,           n_head_kv, n_tokens, attn->nb[1], attn->nb[2], attn->nb[3], (n_group - 1)*attn->nb[1]);
    ggml_tensor * lambda = ggml_sigmoid(ctx0, build_lora_mm(o.diff_lambda, cur));
    noi  = ggml_mul(ctx0, noi, ggml_reshape_4d(ctx0, lambda, 1, 1, n_head_kv, n_tokens));
    attn = ggml_sub(ctx0, sig, noi);
    attn = ggml_reshape_2d(ctx0, attn, n_embd_head*(n_group - 1)*n_head_kv, n_tokens);
    cb(attn, "attn_diff", il);

    ggml_tensor * gate = ggml_scale_bias(ctx0, build_lora_mm(layer.wqkv_gate, cur), 1.0f, OLALA_GATE_BIAS);
    attn = ggml_mul(ctx0, attn, ggml_silu(ctx0, gate));

    cur = build_lora_mm(layer.wo, attn);
    cb(cur, "attn_out", il);

    // the state is read in place: store the new one once the output is built
    ggml_build_forward_expand(gf, cur);

    auto store_last = [&](ggml_tensor * t, size_t off) {
        t = ggml_reshape_4d(ctx0, t, n_embd_kv, n_seq_tokens, n_seqs, 1);
        t = ggml_cont(ctx0, ggml_view_2d(ctx0, t, n_embd_kv, n_seqs, t->nb[2], (n_seq_tokens - 1)*t->nb[1]));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, t, ggml_view_2d(ctx0, r_all, n_embd_kv, n_seqs, r_all->nb[1], kv_head*r_all->nb[1] + off)));
    };
    store_last(k_raw, 0);
    store_last(v_raw, n_embd_kv*es_r);

    return cur;
}

llama_model_olala::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params) {
    // the residual stream lives on the unit sphere
    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    inpL = ggml_l2_norm(ctx0, inpL, 1e-12f);
    cb(inpL, "inp_norm", -1);

    auto * inp = build_inp_mem_hybrid_iswa();

    // log(pos + 1) capped at log(window) like the reference, {1, 1, n_tokens}
    ggml_tensor * ssmax_pos = ggml_scale_bias(ctx0, build_inp_attn_scale(), 1.0f, -1.0f);
    ssmax_pos = ggml_clamp(ctx0, ssmax_pos, -INFINITY, logf(hparams.n_swa - 1));
    cb(ssmax_pos, "ssmax_pos", -1);

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        const auto & o     = layer.olala;

        res->t_layer_inp[il] = inpL;

        ggml_tensor * cur = hparams.is_recr(il)
            ? build_mamba3_layer(model, inpL, inp->get_recr(), il)
            : build_attn_layer(model, inpL, ssmax_pos, inp, il);

        if (il == n_layer - 1 && inp_out_ids) {
            cur  = ggml_get_rows(ctx0, cur,  inp_out_ids);
            inpL = ggml_get_rows(ctx0, inpL, inp_out_ids);
        }

        inpL = build_geodesic(inpL, cur, o.attn_geo, o.attn_geo_b, il);
        cb(inpL, "attn_geo_out", il);

        ggml_tensor * logits = build_lora_mm(layer.ffn_gate_inp, inpL);
        cb(logits, "ffn_moe_logits", il);

        ggml_tensor * latent = build_lora_mm(layer.ffn_latent_down, inpL);
        cb(latent, "ffn_latent_down", il);

        ggml_tensor * moe = build_moe_ffn(latent,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                nullptr,
                layer.ffn_down_exps,
                layer.ffn_exp_probs_b,
                n_expert, n_expert_used,
                LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il,
                logits);
        moe = build_lora_mm(layer.ffn_latent_up, moe);
        cb(moe, "ffn_moe_out", il);

        ggml_tensor * shexp = build_ffn(inpL,
                layer.ffn_up_shexp,   nullptr,
                nullptr,              nullptr,
                layer.ffn_down_shexp, nullptr,
                nullptr,
                LLM_FFN_RELU_SQR, LLM_FFN_SEQ, il);
        cb(shexp, "ffn_shexp", il);

        cur = ggml_add(ctx0, moe, shexp);
        cb(cur, "ffn_out", il);

        inpL = build_geodesic(inpL, cur, o.ffn_geo, o.ffn_geo_b, il);
        inpL = build_cvec(inpL, il);
        cb(inpL, "l_out", il);
    }

    res->t_embd = inpL;

    ggml_tensor * cur = build_lora_mm(model.output, inpL);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
