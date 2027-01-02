#include "models.h"

ggml_cgraph * mtmd_graph_deepseekvl2::build() {
    ggml_tensor * inp_raw = build_inp_raw();

    const bool is_overview = img.add_viewsep;
    // number of images in this graph call: overviews, or "row" images that hold n_tiles_per_row tiles stacked on Y
    const int n_rows_batch = n_batch;
    int n_tiles_per_row = 0;
    int n_tiles = n_batch;

    if (!is_overview) {
        for (auto & entry : img_batch->entries) {
            if (entry.add_viewsep) {
                throw std::runtime_error("DeepSeek-VL2: mixed overview and non-overview images in batch");
            }
            if (entry.nx() != img.nx() || entry.ny() != img.ny()) {
                throw std::runtime_error("DeepSeek-VL2: mixed image sizes in batch");
            }
        }
        GGML_ASSERT(img.ny() >= img.nx() && img.ny() % img.nx() == 0);
        n_tiles_per_row = img.ny() / img.nx();

        // [tile, tile * n_tiles_per_row, 3, n_rows_batch] -> [tile, tile, 3, n_tiles_per_row * n_rows_batch]
        inp_raw = ggml_reshape_4d(ctx0, inp_raw, img.nx() * img.nx(), n_tiles_per_row, 3, n_rows_batch);
        inp_raw = ggml_cont(ctx0, ggml_permute(ctx0, inp_raw, 0, 2, 1, 3));
        inp_raw = ggml_reshape_4d(ctx0, inp_raw, img.nx(), img.nx(), 3, n_tiles_per_row * n_rows_batch);
        n_tiles = n_tiles_per_row * n_rows_batch;
    }

    const int side = img.nx() / patch_size;

    ggml_tensor * inp = ggml_conv_2d(ctx0, model.patch_embeddings_0, inp_raw, patch_size, patch_size, 0, 0, 1, 1);
    inp = ggml_reshape_3d(ctx0, inp, side * side, n_embd, n_tiles);
    inp = ggml_cont(ctx0, ggml_transpose(ctx0, inp));
    inp = ggml_add(ctx0, inp, model.patch_bias);

    ggml_tensor * cur = build_vit(inp, side * side, NORM_TYPE_NORMAL, hparams.ffn_op, model.position_embeddings, nullptr);

    // merge each 2x2 block of patches into one token, zero-padding an odd side (27 -> 28)
    const int merge  = hparams.n_merge;
    const int side_m = (side + merge - 1) / merge;
    const int side_p = side_m * merge;
    cur = ggml_reshape_4d(ctx0, cur, n_embd, side, side, n_tiles);
    cur = ggml_pad(ctx0, cur, 0, side_p - side, side_p - side, 0);
    cur = ggml_reshape_4d(ctx0, cur, n_embd * merge, side_m, side_p, n_tiles);
    cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
    cur = ggml_cont_4d(ctx0, cur, n_embd * merge * merge, side_m, side_m, n_tiles);
    cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
    cur = ggml_cont_3d(ctx0, cur, n_embd * merge * merge, side_m * side_m, n_tiles);
    cb(cur, "dsvl2_merged", -1);

    cur = build_ffn(cur,
            model.mm_1_w, model.mm_1_b,
            nullptr, nullptr,
            model.mm_2_w, model.mm_2_b,
            FFN_GELU_ERF, -1);

    cur = build_layout(cur, is_overview, n_tiles_per_row, n_rows_batch);
    cb(cur, "dsvl2_output", -1);

    ggml_build_forward_expand(gf, cur);
    return gf;
}
