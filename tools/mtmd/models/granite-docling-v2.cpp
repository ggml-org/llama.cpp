#include "models.h"

#include <string>

/*
 * Granite Docling V2 vision graph, three stages:
 *   1. SigLIP-style ViT tower (LN, tanh-GELU FFN, learned pos).
 *   2. Connector: ln_in -> pixel shuffle -> projection -> 2D sinusoidal pos -> ln_mid -> exact-GELU MLP -> ln_out.
 *   3. One deepstack merger per tapped encoder layer: pixel shuffle -> LN -> linear_1 -> exact-GELU -> linear_2.
 *
 * Models may include fine connector tensors, but this graph uses the coarse path.
 *
 * Every output row is [base | ds_0 | ds_1 | ...]: the base stream followed by the deepstack streams on the feature dim.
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

    const int sf = hparams.n_merge;

    // HF uses the nn.LayerNorm default (1e-5) for every connector norm, while the vision tower uses the config layer_norm_eps carried by hparams.eps
    const float proj_eps = 1e-5f;

    // --- Stage 1: ViT, collecting the full output of every tapped layer ---
    std::vector<ggml_tensor *> taps(hparams.feature_layers.size(), nullptr);
    build_vit_opts opts;

    ggml_tensor * inp = build_inp();
    ggml_tensor * cur = build_vit(inp, n_patches, NORM_TYPE_NORMAL, FFN_GELU,
                                  model.position_embeddings, nullptr, opts);

    for (size_t i = 0; i < hparams.feature_layers.size(); ++i) {
        const int il = hparams.feature_layers[i];
        const std::string layer_suffix = "-" + std::to_string(il);
        const std::string scaled_name = "layer_out_scaled" + layer_suffix;
        taps[i] = ggml_get_tensor(ctx0, scaled_name.c_str());
        if (taps[i] == nullptr) {
            const std::string unscaled_name = "layer_out" + layer_suffix;
            taps[i] = ggml_get_tensor(ctx0, unscaled_name.c_str());
        }
        GGML_ASSERT(taps[i] != nullptr);
    }

    for (size_t i = 0; i < hparams.feature_layers.size(); ++i) {
        const int il = hparams.feature_layers[i];
        cb(taps[i], "tap", il);
    }
    cb(cur, "vit_out", -1);

    ggml_tensor * base = ggml_reshape_2d(ctx0, cur, n_embd, n_patches);

    // --- Stage 2: coarse connector path ---

    base = build_norm(base, model.mm_input_norm_w, model.mm_input_norm_b, NORM_TYPE_NORMAL, proj_eps, -1);
    base = build_patch_merge_permute(base, sf);
    base = build_mm(model.mm_input_proj_w, base);

    // fixed 2D sinusoidal position embedding of the merged token grid, filled on the host in mtmd_subcontext::encode()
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
