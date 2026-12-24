#include "models.h"

#include <cmath>
#include <cstdlib>

// conv subsampling + macaron conformer with rope and qk norm, then a linear bridge to the decoder width
ggml_cgraph * mtmd_graph_cohere_asr_v2::build() {
    const int   n_layer = hparams.n_layer;
    const int   n_embd  = hparams.n_embd;
    const int   n_head  = hparams.n_head;
    const int   d_head  = n_embd / n_head;
    const int   dw_pad  = (hparams.audio_conv_kernel_size - 1) / 2;
    const float eps     = hparams.eps;

    // [time, freq] -> [freq, time]
    ggml_tensor * inp = build_inp_raw(1);
    ggml_tensor * cur = ggml_cont(ctx0, ggml_transpose(ctx0, inp));

    // [freq, time, chan]
    cur = ggml_conv_2d(ctx0, model.pre_encode_conv_X_w[0], cur, 2, 2, 1, 1, 1, 1);
    cur = ggml_silu(ctx0, ggml_add(ctx0, cur, model.pre_encode_conv_X_b[0]));
    for (int i : {2, 5}) {
        cur = ggml_conv_2d_dw_direct(ctx0, model.pre_encode_conv_X_w[i], cur, 2, 2, 1, 1, 1, 1);
        cur = ggml_add(ctx0, cur, model.pre_encode_conv_X_b[i]);
        cur = ggml_conv_2d(ctx0, model.pre_encode_conv_X_w[i + 1], cur, 1, 1, 0, 0, 1, 1);
        cur = ggml_silu(ctx0, ggml_add(ctx0, cur, model.pre_encode_conv_X_b[i + 1]));
    }
    cb(cur, "pre_conv", -1);

    // [freq, time, chan] -> [freq * chan, time]
    cur = ggml_cont(ctx0, ggml_permute(ctx0, cur, 0, 2, 1, 3));
    cur = ggml_reshape_2d(ctx0, cur, cur->ne[0] * cur->ne[1], cur->ne[2]);
    cur = ggml_add(ctx0, build_mm(model.pre_encode_out_w, cur), model.pre_encode_out_b);
    cb(cur, "pre_enc_out", -1);

    const int64_t n_pos = cur->ne[1];
    ggml_tensor * pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pos);
    ggml_set_name(pos, "positions");
    ggml_set_input(pos);

    for (int il = 0; il < n_layer; il++) {
        const auto & layer = model.layers[il];

        // ffn 1, half step
        ggml_tensor * x = build_norm(cur, layer.ff_norm_w, nullptr, NORM_TYPE_RMS, eps, il);
        x = build_ffn(x, layer.ff_up_w, layer.ff_up_b, layer.ff_gate_w, layer.ff_gate_b, layer.ff_down_w, layer.ff_down_b, FFN_SILU, il);
        cur = ggml_add(ctx0, cur, ggml_scale(ctx0, x, 0.5f));
        cb(cur, "ffn1_out", il);

        // self attention, qk norm is applied before rope
        x = build_norm(cur, layer.ln_1_w, nullptr, NORM_TYPE_RMS, eps, il);
        ggml_tensor * q = ggml_reshape_3d(ctx0, build_mm(layer.q_w, x), d_head, n_head, n_pos);
        ggml_tensor * k = ggml_reshape_3d(ctx0, build_mm(layer.k_w, x), d_head, n_head, n_pos);
        ggml_tensor * v = ggml_reshape_3d(ctx0, build_mm(layer.v_w, x), d_head, n_head, n_pos);
        q = build_norm(q, layer.q_norm, nullptr, NORM_TYPE_RMS, eps, il);
        k = build_norm(k, layer.k_norm, nullptr, NORM_TYPE_RMS, eps, il);
        q = ggml_rope_ext(ctx0, q, pos, nullptr, d_head, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(ctx0, k, pos, nullptr, d_head, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        x = build_attn(layer.o_w, layer.o_b, q, k, v, nullptr, 1.0f / sqrtf((float) d_head), il);
        cur = ggml_add(ctx0, cur, x);
        cb(cur, "attn_out", il);

        // conv module
        x = build_norm(cur, layer.norm_conv_w, nullptr, NORM_TYPE_RMS, eps, il);
        x = ggml_add(ctx0, build_mm(layer.conv_pw1_w, x), layer.conv_pw1_b);
        {
            const int64_t d = x->ne[0] / 2;
            ggml_tensor * val  = ggml_view_2d(ctx0, x, d, x->ne[1], x->nb[1], 0);
            ggml_tensor * gate = ggml_view_2d(ctx0, x, d, x->ne[1], x->nb[1], d * x->nb[0]);
            x = ggml_mul(ctx0, val, ggml_sigmoid(ctx0, gate));
        }
        // use ggml_ssm_conv for f32 precision
        x = ggml_cont(ctx0, ggml_transpose(ctx0, x));
        x = ggml_pad_ext(ctx0, x, dw_pad, dw_pad, 0, 0, 0, 0, 0, 0);
        x = ggml_ssm_conv(ctx0, x, layer.conv_dw_w);
        x = ggml_add(ctx0, x, layer.conv_dw_b);
        // batch norm, folded into conv_norm at conversion
        x = ggml_add(ctx0, ggml_mul(ctx0, x, layer.conv_norm_w), layer.conv_norm_b);
        x = ggml_silu(ctx0, x);
        x = ggml_add(ctx0, build_mm(layer.conv_pw2_w, x), layer.conv_pw2_b);
        cur = ggml_add(ctx0, cur, x);
        cb(cur, "conv_out", il);

        // ffn 2, half step
        x = build_norm(cur, layer.ff_norm_1_w, nullptr, NORM_TYPE_RMS, eps, il);
        x = build_ffn(x, layer.ff_up_1_w, layer.ff_up_1_b, layer.ff_gate_1_w, layer.ff_gate_1_b, layer.ff_down_1_w, layer.ff_down_1_b, FFN_SILU, il);
        cur = ggml_add(ctx0, cur, ggml_scale(ctx0, x, 0.5f));
        cb(cur, "layer_out", il);

        if (il == word_timestamp_layer && model.ctc_out_w != nullptr && std::getenv("MTMD_WORD_TIMESTAMPS") != nullptr) {
            ggml_tensor * ctc_logits = ggml_add(ctx0, build_mm(model.ctc_out_w, cur), model.ctc_out_b);
            cb(ctc_logits, "ctc_logits", -1);
            ggml_build_forward_expand(gf, ctc_logits);
        }
    }

    cur = build_norm(cur, model.post_ln_w, nullptr, NORM_TYPE_RMS, eps, -1);
    cb(cur, "encoder_out", -1);

    cur = build_mm(model.mm_fc_w, cur);
    cb(cur, "projected", -1);

    ggml_build_forward_expand(gf, cur);

    return gf;
}
