#include "models.h"

// rows of [n, n_codebooks, n_rows] summed over the codebooks -> [n, n_rows]
static ggml_tensor * sum_codebooks(ggml_context * ctx0, ggml_tensor * x, int n_codebooks, int n_rows) {
    x = ggml_reshape_3d(ctx0, x, x->ne[0], n_codebooks, n_rows);
    x = ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 0, 2, 3)); // [n_codebooks, n, n_rows]
    x = ggml_sum_rows(ctx0, x);
    return ggml_reshape_2d(ctx0, x, x->ne[1], n_rows);
}

ggml_cgraph * mtmd_graph_reverb_gen::build() {
    const auto & r = model.reverb;

    if (gen_process == MTMD_SUBCTX_GEN_PROCESS_LATENT_IN) {
        // ids include the codebook offsets, see mtmd_subcontext::encode()
        ggml_tensor * ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t) n_codebooks * n_rows);
        ggml_set_name(ids, "inp_codes");
        ggml_set_input(ids);
        ggml_tensor * table = ggml_reshape_2d(ctx0, r.code_embd, r.code_embd->ne[0], (int64_t) n_codebooks * n_codes);
        ggml_tensor * cur = sum_codebooks(ctx0, ggml_get_rows(ctx0, table, ids), n_codebooks, n_rows);
        ggml_set_name(cur, "out_feats");
        ggml_set_output(cur);
        ggml_build_forward_expand(gf, cur);
        return gf;
    }

    if (gen_process == MTMD_SUBCTX_GEN_PROCESS_LATENT_OUT) {
        ggml_tensor * cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, r.code_head->ne[0], n_rows);
        ggml_set_name(cur, "inp_feats");
        ggml_set_input(cur);
        cur = build_mm(ggml_reshape_2d(ctx0, r.code_head, r.code_head->ne[0], (int64_t) n_codebooks * n_codes), cur);
        ggml_set_name(cur, "out_feats");
        ggml_set_output(cur);
        ggml_build_forward_expand(gf, cur);
        return gf;
    }

    GGML_ASSERT(gen_process == MTMD_SUBCTX_GEN_PROCESS_GEN_WAV);

    ggml_tensor * ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t) n_codebooks * n_rows);
    ggml_set_name(ids, "inp_codes");
    ggml_set_input(ids);

    // RVQ decode, out_proj and fc2 are folded into rvq_w
    ggml_tensor * x = sum_codebooks(ctx0, ggml_get_rows(ctx0, r.rvq_w, ids), n_codebooks, n_rows);
    x = ggml_add(ctx0, x, r.rvq_b);
    cb(x, "rvq_out", -1);

    x = ggml_cont(ctx0, ggml_transpose(ctx0, x)); // [T, n_latent]
    x = build_snake_vae(x, model.snake_vae);      // [T * hop, 1]
    x = ggml_reshape_1d(ctx0, x, ggml_nelements(x));
    ggml_set_name(x, "out_audio");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    return gf;
}

// the reference codec runs in F32 and the VQ flips on rounding: F32 activations
ggml_tensor * mtmd_graph_reverb_spkenc::mm(ggml_tensor * w, ggml_tensor * x) const {
    ggml_tensor * y = ggml_mul_mat(ctx0, w, x);
    ggml_prec_set_src(y, GGML_PREC_F32, 1);
    return y;
}

ggml_tensor * mtmd_graph_reverb_spkenc::build_mm(ggml_tensor * w, ggml_tensor * x) const {
    return mm(w, x);
}

ggml_tensor * mtmd_graph_reverb_spkenc::conv(ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, int stride, int dilation, int pad_l, int pad_r) const {
    const int64_t IC = w->ne[0];
    const int64_t OC = w->ne[1];
    const int64_t K  = w->ne[2];
    GGML_ASSERT(x->ne[0] == IC);
    if (pad_l > 0 || pad_r > 0) {
        x = ggml_pad_ext(ctx0, x, 0, 0, pad_l, pad_r, 0, 0, 0, 0);
    }
    const int64_t n_out = (x->ne[1] - (K - 1) * dilation - 1) / stride + 1;
    ggml_tensor * y = nullptr;
    if (IC == 1) {
        // waveform: im2col is small, one matmul for all taps
        // [1, T] and [T, 1] have the same layout, im2col only reads the kernel shape
        ggml_tensor * shape = ggml_reshape_3d(ctx0, w, K, 1, OC);
        ggml_tensor * col = ggml_im2col(ctx0, shape, ggml_reshape_2d(ctx0, x, x->ne[1], 1), stride, 0, 0, 0, dilation, 0, false, GGML_TYPE_F32);
        ggml_tensor * wt  = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_2d(ctx0, w, OC, K))); // [K, OC]
        y = mm(wt, ggml_reshape_2d(ctx0, col, col->ne[0], col->ne[1] * col->ne[2]));
    } else {
        for (int64_t k = 0; k < K; k++) {
            ggml_tensor * wk = ggml_view_2d(ctx0, w, IC, OC, w->nb[1], (size_t) k * w->nb[2]);
            ggml_tensor * xk = ggml_view_2d(ctx0, x, IC, n_out, x->nb[1] * stride, (size_t) k * dilation * x->nb[1]);
            ggml_tensor * yk = mm(wk, xk);
            y = y ? ggml_add(ctx0, y, yk) : yk;
        }
    }
    if (b) {
        y = ggml_add(ctx0, y, b);
    }
    return y;
}

// x + sin(alpha * x)^2 / alpha, beta = 1 / alpha is folded at conversion
ggml_tensor * mtmd_graph_reverb_spkenc::snake(ggml_tensor * x, ggml_tensor * alpha, ggml_tensor * beta) const {
    ggml_tensor * s = ggml_sqr(ctx0, ggml_sin(ctx0, ggml_mul(ctx0, x, alpha)));
    return ggml_add(ctx0, x, ggml_mul(ctx0, s, beta));
}

ggml_tensor * mtmd_graph_reverb_spkenc::layer_norm(ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) const {
    return build_norm(x, w, b, NORM_TYPE_NORMAL, eps, -1);
}

// DAC encoder: conv, then per stride (3 residual units, Snake, strided conv), Snake, conv
ggml_tensor * mtmd_graph_reverb_spkenc::build_dac_enc(ggml_tensor * wav) const {
    static constexpr int dilations[3] = { 1, 3, 9 };
    const auto & r = model.reverb;
    const int pad_in = (int) (r.enc_in_w->ne[2] - 1) / 2;
    ggml_tensor * x = conv(wav, r.enc_in_w, r.enc_in_b, 1, 1, pad_in, pad_in);
    for (size_t ib = 0; ib < r.enc.size(); ib++) {
        const auto & blk = r.enc[ib];
        for (size_t ir = 0; ir < blk.res.size(); ir++) {
            const auto & ru  = blk.res[ir];
            const int    dil = dilations[ir];
            const int    pad = (int) (ru.conv1_w->ne[2] - 1) / 2 * dil;
            ggml_tensor * h = snake(x, ru.snake1_alpha, ru.snake1_beta);
            h = conv(h, ru.conv1_w, ru.conv1_b, 1, dil, pad, pad);
            h = snake(h, ru.snake2_alpha, ru.snake2_beta);
            h = conv(h, ru.conv2_w, ru.conv2_b, 1, 1, 0, 0);
            x = ggml_add(ctx0, x, h);
        }
        x = snake(x, blk.snake_alpha, blk.snake_beta);
        const int stride = (int) (blk.down_w->ne[2] / 2);
        const int pad    = (stride + 1) / 2;
        x = conv(x, blk.down_w, blk.down_b, stride, 1, pad, pad);
        cb(x, "dac_enc_block", (int) ib);
    }
    x = snake(x, r.enc_post_alpha, r.enc_post_beta);
    const int pad_out = (int) (r.enc_out_w->ne[2] - 1) / 2;
    return conv(x, r.enc_out_w, r.enc_out_b, 1, 1, pad_out, pad_out);
}

// HuBERT at 16 kHz: mean of all hidden states, every other row
ggml_tensor * mtmd_graph_reverb_spkenc::build_hubert(ggml_tensor * wav16, int64_t n_frames) {
    static constexpr int fe_strides[7] = { 5, 2, 2, 2, 2, 2, 2 };
    const auto & r = model.reverb;

    ggml_tensor * x = conv(wav16, r.fe_w[0], nullptr, fe_strides[0], 1, pad_sem, pad_sem); // [512, T]
    // group norm, one group per channel: normalize each channel over time
    x = ggml_norm(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, x)), 1e-5f);
    x = ggml_cont(ctx0, ggml_transpose(ctx0, x));
    x = ggml_add(ctx0, ggml_mul(ctx0, x, r.fe_norm_w), r.fe_norm_b);
    x = ggml_gelu_erf(ctx0, x);
    for (size_t i = 1; i < r.fe_w.size(); i++) {
        x = ggml_gelu_erf(ctx0, conv(x, r.fe_w[i], nullptr, fe_strides[i], 1, 0, 0));
    }
    const int64_t n_pos = x->ne[1];
    GGML_ASSERT(n_pos == 2 * n_frames);

    x = layer_norm(x, r.fp_norm_w, r.fp_norm_b);
    x = ggml_add(ctx0, build_mm(r.fp_w, x), r.fp_b); // [n_embd, n_pos]

    // grouped positional conv, even kernel so the last output is dropped
    {
        const int64_t K  = r.pos_conv_w->ne[3];
        const int64_t G  = r.pos_conv_w->ne[2];
        const int64_t CG = n_embd / G;
        ggml_tensor * xp = ggml_reshape_3d(ctx0, x, CG, G, n_pos);
        xp = ggml_cont(ctx0, ggml_permute(ctx0, xp, 0, 2, 1, 3)); // [CG, n_pos, G]
        xp = ggml_pad_ext(ctx0, xp, 0, 0, (int) K / 2, (int) K / 2 - 1, 0, 0, 0, 0);
        ggml_tensor * pos = nullptr;
        for (int64_t k = 0; k < K; k++) {
            ggml_tensor * wk = ggml_view_3d(ctx0, r.pos_conv_w, CG, CG, G, r.pos_conv_w->nb[1], r.pos_conv_w->nb[2], (size_t) k * r.pos_conv_w->nb[3]);
            ggml_tensor * xk = ggml_view_3d(ctx0, xp, CG, n_pos, G, xp->nb[1], xp->nb[2], (size_t) k * xp->nb[1]);
            ggml_tensor * yk = mm(wk, xk); // [CG, n_pos, G]
            pos = pos ? ggml_add(ctx0, pos, yk) : yk;
        }
        pos = ggml_cont(ctx0, ggml_permute(ctx0, pos, 0, 2, 1, 3)); // [CG, G, n_pos]
        pos = ggml_reshape_2d(ctx0, pos, n_embd, n_pos);
        pos = ggml_gelu_erf(ctx0, ggml_add(ctx0, pos, r.pos_conv_b));
        x = ggml_add(ctx0, x, pos);
    }
    x = layer_norm(x, r.norm_w, r.norm_b);

    // post-norm layers
    ggml_tensor * acc = x;
    for (int il = 0; il < n_layer; il++) {
        const auto & layer = model.layers[il];
        ggml_tensor * q = ggml_add(ctx0, build_mm(layer.q_w, x), layer.q_b);
        ggml_tensor * k = ggml_add(ctx0, build_mm(layer.k_w, x), layer.k_b);
        ggml_tensor * v = ggml_add(ctx0, build_mm(layer.v_w, x), layer.v_b);
        q = ggml_reshape_3d(ctx0, q, d_head, n_head, n_pos);
        k = ggml_reshape_3d(ctx0, k, d_head, n_head, n_pos);
        v = ggml_reshape_3d(ctx0, v, d_head, n_head, n_pos);
        ggml_tensor * attn = build_attn(layer.o_w, layer.o_b, q, k, v, nullptr, kq_scale, il);
        x = layer_norm(ggml_add(ctx0, x, attn), layer.ln_1_w, layer.ln_1_b);
        ggml_tensor * ffn = build_ffn(x, layer.ff_up_w, layer.ff_up_b, nullptr, nullptr, layer.ff_down_w, layer.ff_down_b, FFN_GELU_ERF, il);
        x = layer_norm(ggml_add(ctx0, x, ffn), layer.ln_2_w, layer.ln_2_b);
        acc = ggml_add(ctx0, acc, x);
        cb(x, "hubert_layer", il);
    }
    acc = ggml_scale(ctx0, acc, 1.0f / (float) (n_layer + 1));

    // every other row: 50 Hz -> 25 Hz
    return ggml_cont(ctx0, ggml_view_2d(ctx0, acc, n_embd, n_frames, acc->nb[1] * 2, 0));
}

// see HiggsAudioV2TokenizerModel.encode()
ggml_cgraph * mtmd_graph_reverb_spkenc::build() {
    using g = mtmd_graph_reverb_gen;
    const auto & r = model.reverb;

    // the preprocessor hands over the waveform as a single-row "mel", whole frames
    ggml_tensor * inp_raw = build_inp_raw(1);
    const int64_t n_samples = inp_raw->ne[0];
    GGML_ASSERT(n_samples % g::hop == 0);
    const int64_t n_frames = n_samples / g::hop;
    ggml_tensor * wav = ggml_reshape_2d(ctx0, inp_raw, 1, n_samples);

    ggml_tensor * acoustic = build_dac_enc(wav); // [256, n_frames]
    GGML_ASSERT(acoustic->ne[1] == n_frames);
    cb(acoustic, "acoustic", -1);

    // torchaudio resample 24 kHz -> 16 kHz: 2 outputs per 3 samples
    ggml_tensor * wav16 = nullptr;
    {
        const int64_t K     = r.resample_w->ne[2];
        const int     width = (int) (K - 3) / 2;
        ggml_tensor * y = conv(wav, r.resample_w, nullptr, 3, 1, width, width + 3); // [2, n]
        const int64_t n16 = n_samples * 2 / 3;
        y = ggml_reshape_2d(ctx0, y, 1, ggml_nelements(y));
        wav16 = ggml_view_2d(ctx0, y, 1, n16, y->nb[1], 0);
    }

    ggml_tensor * semantic = build_hubert(wav16, n_frames); // [768, n_frames]
    cb(semantic, "hubert", -1);

    // semantic encoder, ELU convs
    ggml_tensor * s = conv(semantic, r.sem_in_w, nullptr, 1, 1, 1, 1);
    for (const auto & blk : r.sem) {
        for (const auto & [c1, c2] : blk.res) {
            ggml_tensor * h = conv(ggml_elu(ctx0, s), c1, nullptr, 1, 1, 1, 1);
            h = conv(ggml_elu(ctx0, h), c2, nullptr, 1, 1, 0, 0);
            s = ggml_add(ctx0, s, h);
        }
        s = conv(s, blk.conv_w, blk.conv_b, 1, 1, 1, 1);
    }
    cb(s, "semantic", -1);

    ggml_tensor * z = ggml_concat(ctx0, acoustic, s, 0);
    z = ggml_add(ctx0, build_mm(r.fc_w, z), r.fc_b); // [n_latent, n_frames]

    // RVQ, nearest entry by euclidean distance: argmax of 2 * e.c - |c|^2
    std::vector<ggml_tensor *> idx(r.rvq.size());
    for (size_t c = 0; c < r.rvq.size(); c++) {
        const auto & vq = r.rvq[c];
        ggml_tensor * e = ggml_add(ctx0, build_mm(vq.in_w, z), vq.in_b);
        ggml_tensor * score = ggml_scale(ctx0, mm(vq.codebook, e), 2.0f);
        ggml_tensor * norm2 = ggml_sum_rows(ctx0, ggml_sqr(ctx0, vq.codebook)); // [1, n_entries]
        score = ggml_sub(ctx0, score, ggml_reshape_2d(ctx0, norm2, norm2->ne[1], 1));
        idx[c] = ggml_argmax(ctx0, score);
        z = ggml_sub(ctx0, z, ggml_get_rows(ctx0, vq.out, idx[c]));
        ggml_set_name(idx[c], ("out_ref_code_" + std::to_string(c)).c_str());
        ggml_set_output(idx[c]);
        ggml_build_forward_expand(gf, idx[c]);
    }

    // backbone row: sum of the codebook embeddings
    ggml_tensor * out = nullptr;
    for (size_t c = 0; c < idx.size(); c++) {
        ggml_tensor * table = ggml_view_2d(ctx0, r.code_embd, r.code_embd->ne[0], g::n_codes, r.code_embd->nb[1], c * r.code_embd->nb[2]);
        ggml_tensor * rows = ggml_get_rows(ctx0, table, idx[c]);
        out = out ? ggml_add(ctx0, out, rows) : rows;
    }
    cb(out, "spk_rows", -1);
    ggml_build_forward_expand(gf, out);
    return gf;
}
