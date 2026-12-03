#include "models.h"

/*
 * Granite Docling V2 (2B) vision graph
 *
 *   Stage 1: SigLIP-style ViT tower (27 layers, LN, tanh-GELU FFN, learned pos)
 *   Stage 2: coarse connector (ln_in -> 2x2 pixel shuffle -> projection ->
 *            2D sinusoidal pos -> ln_mid -> exact-GELU MLP -> ln_out)
 *   Stage 3: one deepstack merger per tapped encoder layer (pixel shuffle ->
 *            LN -> linear_1 -> exact-GELU -> linear_2)
 *
 * The base stream and the deepstack streams are concatenated on the feature
 * dim, so every output row is [base | ds_0 | ds_1 | ds_2].
 *
 * ref: https://huggingface.co/ibm-granite/granite-docling-v2-2b
 */

ggml_cgraph * mtmd_graph_granite_docling_v2::build() {
    GGML_ASSERT(model.patch_embeddings_0 != nullptr);
    GGML_ASSERT(model.position_embeddings != nullptr);
    GGML_ASSERT(model.class_embedding == nullptr);
    GGML_ASSERT(model.mm_input_norm_w != nullptr);
    GGML_ASSERT(model.mm_input_proj_w != nullptr);
    GGML_ASSERT(hparams.n_merge > 1);

    // HF uses the nn.LayerNorm default (1e-5) for every connector norm, while the
    // vision tower uses the config layer_norm_eps carried by hparams.eps
    const float proj_eps = 1e-5f;
    const int sf = hparams.n_merge;

    // --- Stage 1: ViT, collecting the full output of every tapped layer ---
    std::vector<ggml_tensor *> taps(hparams.feature_layers.size(), nullptr);
    build_vit_opts opts;
    opts.callback_layer_out_after_ffn = [&](ggml_tensor * cur, int il) {
        for (size_t i = 0; i < hparams.feature_layers.size(); ++i) {
            if (hparams.feature_layers[i] == il) {
                taps[i] = cur;
            }
        }
    };

    ggml_tensor * inp = build_inp();
    ggml_tensor * cur = build_vit(inp, n_patches, NORM_TYPE_NORMAL, FFN_GELU,
                                  model.position_embeddings, nullptr, opts);
    cb(cur, "vit_out", -1);

    ggml_tensor * base = ggml_reshape_2d(ctx0, cur, n_embd, n_patches);

    // --- Stage 2: coarse connector ---
    base = build_norm(base, model.mm_input_norm_w, model.mm_input_norm_b, NORM_TYPE_NORMAL, proj_eps, -1);
    base = build_patch_merge_permute(base, sf);
    base = build_mm(model.mm_input_proj_w, base);

    // fixed 2D sinusoidal position embedding of the merged token grid, filled on
    // the host in mtmd_subcontext::encode()
    ggml_tensor * pos_embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, base->ne[0], base->ne[1]);
    ggml_set_name(pos_embd, "gdv2_pos_embd");
    ggml_set_input(pos_embd);
    base = ggml_add(ctx0, base, pos_embd);
    cb(base, "proj_pos", -1);

    base = build_norm(base, model.mm_pre_norm_w, model.mm_pre_norm_b, NORM_TYPE_NORMAL, proj_eps, -1);
    base = ggml_gelu_erf(ctx0, base);
    base = build_mm(model.mm_ffn_down_w, base);
    base = build_norm(base, model.mm_post_fc_norm_w, model.mm_post_fc_norm_b, NORM_TYPE_NORMAL, proj_eps, -1);
    cb(base, "mmproj_out", -1);

    // the text model scales its full input embedding (image rows included) by the
    // embedding multiplier; fold it in here so raw embeddings stay pre-scaled,
    // while the deepstack planes are added unscaled as in the reference
    base = ggml_scale(ctx0, base, hparams.f_embedding_scale);

    // --- Stage 3: deepstack mergers, concatenated on the feature dim ---
    ggml_tensor * merged = base;
    for (size_t i = 0; i < hparams.feature_layers.size(); ++i) {
        const int il = hparams.feature_layers[i];
        GGML_ASSERT(taps[i] != nullptr);
        const auto & layer = model.layers[il];
        GGML_ASSERT(layer.has_deepstack());

        ggml_tensor * ds = build_patch_merge_permute(taps[i], sf);
        ds = build_norm(ds, layer.deepstack_norm_w, layer.deepstack_norm_b, NORM_TYPE_NORMAL, proj_eps, il);
        ds = build_mm(layer.deepstack_fc1_w, ds);
        ds = ggml_add(ctx0, ds, layer.deepstack_fc1_b);
        ds = ggml_gelu_erf(ctx0, ds);
        ds = build_mm(layer.deepstack_fc2_w, ds);
        ds = ggml_add(ctx0, ds, layer.deepstack_fc2_b);
        cb(ds, "deepstack_out", il);

        merged = ggml_concat(ctx0, merged, ds, 0);
    }

    ggml_build_forward_expand(gf, merged);
    return gf;
}
