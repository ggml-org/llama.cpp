#include "models.h"

// Fish Audio Realtime1 thinker: the Qwen3-Omni audio tower, with RoPE and a causal sliding window
// instead of the position embedding, see audio_encoder_fish_atd.py (fishaudio/realtime1-mini-atd)
ggml_cgraph * mtmd_graph_fish_rt_a::build() {
    ggml_tensor * inp = build_inp_raw(1);
    const int64_t n_pre_pad = inp->ne[0];
    const int64_t n_out     = qwen3a_tokens_for_frames(n_pre_pad);

    ggml_tensor * pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_out);
    ggml_set_name(pos, "inp_pos");
    ggml_set_input(pos);

    build_vit_opts opts;
    opts.attn_mask = build_inp_attn_mask(n_out, n_out);

    inp = build_conv_stem(inp);

    // drop the outputs of the padding in the last chunk
    inp = ggml_view_2d(ctx0, inp, inp->ne[0], n_out, inp->nb[1], 0);

    auto add_pos = [&](ggml_tensor * x, const mtmd_layer &) {
        return ggml_rope_ext(ctx0, x, pos, nullptr, d_head, GGML_ROPE_TYPE_NORMAL, 0, hparams.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    };
    ggml_tensor * cur = build_vit(inp, n_out, NORM_TYPE_NORMAL, hparams.ffn_op, nullptr, add_pos, opts);
    cb(cur, "after_transformer", -1);

    cur = build_projector(cur);

    ggml_build_forward_expand(gf, cur);
    return gf;
}
