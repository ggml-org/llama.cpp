#include "models.h"

// tinycnn: 2-conv + 2-fc tower, one embedding per image (n_patches == 1)

// ggml_add broadcasts on trailing dims, so reshape a per-channel [C] bias to [1, 1, C, 1]
static ggml_tensor * tc_add_channel_bias(ggml_context * ctx, ggml_tensor * x, ggml_tensor * b) {
    GGML_ASSERT(b != nullptr);
    ggml_tensor * b4 = ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1);
    return ggml_add(ctx, x, b4);
}

ggml_cgraph * mtmd_graph_tinycnn::build() {
    const int64_t n_ch = 32;
    const int64_t sz   = 4; // spatial side of the last feature map (64 / 4 / 4)

    ggml_tensor * inp = build_inp_raw(3);

    ggml_tensor * cur = ggml_conv_2d_direct(ctx0, model.tc_conv1_w, inp, 4, 4, 0, 0, 1, 1);
    cur = tc_add_channel_bias(ctx0, cur, model.tc_conv1_b);
    cur = ggml_relu(ctx0, cur);
    cb(cur, "tc_conv1", 0);

    cur = ggml_conv_2d_direct(ctx0, model.tc_conv2_w, cur, 4, 4, 0, 0, 1, 1);
    cur = tc_add_channel_bias(ctx0, cur, model.tc_conv2_b);
    cur = ggml_relu(ctx0, cur);
    cb(cur, "tc_conv2", 1);

    cur = ggml_reshape_2d(ctx0, cur, n_ch * sz * sz, n_batch);

    cur = build_mm(model.tc_fc1_w, cur);
    cur = ggml_add(ctx0, cur, model.tc_fc1_b);
    cur = ggml_relu(ctx0, cur);
    cb(cur, "tc_fc1", 2);

    cur = build_mm(model.tc_fc2_w, cur);
    cur = ggml_add(ctx0, cur, model.tc_fc2_b);
    cb(cur, "tc_fc2", 3);

    GGML_ASSERT(cur->ne[0] == n_mmproj_embd);
    GGML_ASSERT(cur->ne[1] == n_batch);

    ggml_build_forward_expand(gf, cur);
    return gf;
}
