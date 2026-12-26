#include "models.h"

static constexpr int strides[] = {8, 6, 5, 4};

std::vector<c2w_state_slot> list_neutts_state_slots() {
    std::vector<c2w_state_slot> slots = {{"pos", 1, 1}, {"up", 512, 2}, {"conv0", 512, 2}, {"out.conv", 32, 6}};
    for (int i = 0; i < 2; ++i) {
        slots.push_back({"tfm_k_" + std::to_string(i), 512, 95});
        slots.push_back({"tfm_v_" + std::to_string(i), 512, 95});
    }
    int c = 512;
    for (int i = 0; i < 4; ++i) {
        c /= 2;
        const std::string p = "st" + std::to_string(i) + ".";
        slots.push_back({p + "up", c, strides[i]});
        for (int j = 0, d = 1; j < 3; ++j, d *= 3) {
            slots.push_back({p + "res" + std::to_string(j) + ".conv1", c, 2*d});
        }
    }
    return slots;
}

ggml_tensor * mtmd_graph_pockettts_gen::neutts_decode(ggml_tensor * feats) {
    mtmd_graph_pockettts_seanet net(*this);
    net.state_inputs(list_neutts_state_slots());
    auto weight = [&](const std::string & key) {
        return model.neutts.at("wav." + key);
    };
    auto linear = [&](ggml_tensor * x, const std::string & p) {
        return ggml_add(ctx0, build_mm(weight(p + ".weight"), x), weight(p + ".bias"));
    };
    auto snake = [&](ggml_tensor * x, const std::string & p) {
        auto * s = ggml_sin(ctx0, ggml_mul(ctx0, x, weight(p + ".alpha")));
        return ggml_add(ctx0, x, ggml_mul(ctx0, ggml_sqr(ctx0, s), weight(p + ".inv")));
    };
    auto conv = [&](ggml_tensor * x, const std::string & p, int dilation) {
        auto * w = weight(p + ".weight");
        auto * past = net.state_in.at(p);
        auto * full = ggml_concat(ctx0, past, x, 1);
        auto * tail = ggml_view_2d(ctx0, full, past->ne[0], past->ne[1], full->nb[1], x->ne[1]*full->nb[1]);
        net.state_out.emplace_back(p, ggml_cont(ctx0, tail));
        ggml_tensor * sum = nullptr;
        for (int k = 0; k < w->ne[2]; ++k) {
            auto * tap = ggml_view_2d(ctx0, w, w->ne[0], w->ne[1], w->nb[1], k*w->nb[2]);
            auto * row = ggml_view_2d(ctx0, full, x->ne[0], x->ne[1], full->nb[1], k*dilation*full->nb[1]);
            auto * y = build_mm(tap, row);
            sum = sum ? ggml_add(ctx0, sum, y) : y;
        }
        return ggml_add(ctx0, sum, weight(p + ".bias"));
    };
    auto overlap = [&](ggml_tensor * x, const std::string & p) {
        auto * prev = net.state_in.at(p);
        const int64_t c = prev->ne[0], stride = prev->ne[1];
        const int64_t n = ggml_nelements(x) / (2*c*stride);
        auto * pairs = ggml_reshape_3d(ctx0, x, c*stride, 2, n);
        auto half = [&](int i) {
            return ggml_cont_2d(ctx0, ggml_view_2d(ctx0, pairs, c*stride, n, pairs->nb[2], i*pairs->nb[1]), c, stride*n);
        };
        auto * shifted = ggml_concat(ctx0, prev, half(1), 1);
        auto * tail = ggml_view_2d(ctx0, shifted, c, stride, shifted->nb[1], n*stride*shifted->nb[1]);
        net.state_out.emplace_back(p, ggml_cont(ctx0, tail));
        auto * y = ggml_add(ctx0, half(0), ggml_view_2d(ctx0, shifted, c, stride*n, shifted->nb[1], 0));
        return ggml_add(ctx0, y, weight(p + ".bias"));
    };

    auto * x = linear(linear(feats, "proj"), "inp");
    x = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, x, 512, 1, n_frames), 512, 4, n_frames, 1);
    x = overlap(ggml_mul(ctx0, x, weight("up.weight")), "up");
    x = net.transformer(x, model.gen_tfm_layers, 8, 1e-6f);
    x = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, 1e-6f), weight("tf.norm"));
    x = conv(x, "conv0", 1);
    for (int i = 0; i < 4; ++i) {
        const std::string p = "st" + std::to_string(i) + ".";
        x = overlap(build_mm(weight(p + "up.weight"), snake(x, p + "act")), p + "up");
        for (int j = 0, d = 1; j < 3; ++j, d *= 3) {
            const std::string b = p + "res" + std::to_string(j) + ".";
            auto * h = conv(snake(x, b + "a1"), b + "conv1", d);
            x = ggml_add(ctx0, x, linear(snake(h, b + "a2"), b + "conv2"));
        }
    }
    x = conv(snake(x, "out.act"), "out.conv", 1);
    net.state_outputs(gf);
    return ggml_tanh(ctx0, ggml_reshape_1d(ctx0, x, ggml_nelements(x)));
}
