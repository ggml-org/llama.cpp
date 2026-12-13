#include "models.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

static constexpr uint32_t max_sinkhorn_iterations = 20;

void llama_model_sensenova_loop::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, true);
    llama_model_qwen35::load_arch_hparams(ml);
    ml.get_key(LLM_KV_LOOP_START, loop_start);
    ml.get_key(LLM_KV_LOOP_END,   loop_end);
    ml.get_key(LLM_KV_LOOP_COUNT, loop_count);
    ml.get_key(LLM_KV_HYPER_CONNECTION_START,               mhc_start);
    ml.get_key(LLM_KV_HYPER_CONNECTION_END,                 mhc_end);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,               hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, hparams.dsv4_hc_sinkhorn_iters);
    ml.get_key(LLM_KV_HYPER_CONNECTION_PRE_SCALE,           mhc_pre_scale);
    ml.get_key(LLM_KV_HYPER_CONNECTION_FIXED_IDENTITY,      mhc_fixed_identity);

    const uint32_t n_layer = hparams.n_layer();
    if (hparams.n_layer_nextn > 1 || loop_count == 0 || loop_start >= loop_end || loop_end > n_layer) {
        throw std::runtime_error("invalid SenseNova Loop layer range or count");
    }
    const uint64_t extra = uint64_t(loop_count - 1) * (loop_end - loop_start);
    if (extra > n_layer - loop_end) {
        throw std::runtime_error("SenseNova Loop execution plan exceeds the block count");
    }
    const uint32_t n_physical = n_layer - extra;
    if (hparams.n_layer_nextn && hparams.is_recr(n_layer)) {
        throw std::runtime_error("SenseNova Loop MTP requires a full-attention layer");
    }
    if (mhc_start >= mhc_end || mhc_end > n_physical || hparams.dsv4_hc_mult != 2 ||
            hparams.dsv4_hc_sinkhorn_iters == 0 || hparams.dsv4_hc_sinkhorn_iters > max_sinkhorn_iterations || !std::isfinite(mhc_pre_scale) || mhc_pre_scale <= 0.0f) {
        throw std::runtime_error("unsupported SenseNova mHC configuration");
    }
    if (!((mhc_end <= loop_start) ||
          (mhc_start >= loop_start && mhc_end <= loop_end) ||
          (mhc_start >= loop_end))) {
        throw std::runtime_error("SenseNova mHC range crosses a Loop boundary");
    }

    layer_tensor_sources.resize(n_layer);
    for (uint32_t il = 0; il < n_layer; ++il) {
        const uint32_t physical = physical_layer(il);
        layer_tensor_sources[il] = physical < loop_end ? physical : il;
        if (hparams.is_recr(il) != hparams.is_recr(layer_tensor_sources[il])) {
            throw std::runtime_error("SenseNova Loop visits have different attention types");
        }
    }
    type = LLM_TYPE_UNKNOWN;
}

uint32_t llama_model_sensenova_loop::graph_nodes_per_tensor() const {
    uint32_t n_mhc = mhc_end - mhc_start;
    if (mhc_start >= loop_start && mhc_end <= loop_end) {
        n_mhc *= loop_count;
    }
    // Each visit has two Sinkhorn graphs, bounded by 80 nodes each for up to 20 iterations.
    const uint32_t sinkhorn_nodes = mhc_fixed_identity ? 0 : 160u * n_mhc;
    const uint32_t layer_nodes = 128u * hparams.n_layer() + sinkhorn_nodes;
    const size_t n_weights = std::max<size_t>(1, n_tensors());
    return 64u + uint32_t((layer_nodes + n_weights - 1) / n_weights);
}

uint32_t llama_model_sensenova_loop::physical_layer(uint32_t il) const {
    const uint32_t width = loop_end - loop_start;
    const uint32_t extra = (loop_count - 1) * width;
    if (il < loop_start) {
        return il;
    }
    if (il < loop_end + extra) {
        return loop_start + (il - loop_start) % width;
    }
    return il - extra;
}

void llama_model_sensenova_loop::load_arch_tensors(llama_model_loader & ml) {
    llama_model_qwen35::load_arch_tensors(ml);
    LLAMA_LOAD_LOCALS;
    const int flags = nextn_flags(ml).trunk;
    for (int il = 0; il < n_layer; ++il) {
        const uint32_t physical = physical_layer(il);
        if (layer_tensor_sources[il] != (uint32_t) il || physical < mhc_start || physical >= mhc_end) {
            continue;
        }
        auto & layer = layers[il];
        const int64_t n_route = mhc_fixed_identity ? 4 : 8;
        layer.hc_attn_fn   = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN, "weight", il), {2*n_embd, n_route}, flags);
        layer.hc_attn_base = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN, "bias",   il), {n_route}, flags);
        layer.hc_ffn_fn    = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,  "weight", il), {2*n_embd, n_route}, flags);
        layer.hc_ffn_base  = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,  "bias",   il), {n_route}, flags);
        for (const auto * router : {layer.hc_attn_fn, layer.hc_attn_base, layer.hc_ffn_fn, layer.hc_ffn_base}) {
            if (router && router->type != GGML_TYPE_F32) {
                throw std::runtime_error("SenseNova mHC router tensors must be F32");
            }
        }
    }
}

void llama_model_sensenova_loop::post_arch_tensors(llama_model_loader &) {
    // Share the physical layer after loading KV scales, keeping any scale supplied for the logical slot.
    for (uint32_t il = 0; il < layer_tensor_sources.size(); ++il) {
        const uint32_t source = layer_tensor_sources[il];
        if (source != il) {
            auto & layer = layers[il];
            auto * k_scale = layer.k_cache_s;
            auto * v_scale = layer.v_cache_s;
            layer = layers[source];
            if (k_scale) {
                layer.k_cache_s = k_scale;
            }
            if (v_scale) {
                layer.v_cache_s = v_scale;
            }
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_sensenova_loop::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        if (!layers[hparams.n_layer()].nextn.eh_proj) {
            throw std::runtime_error("SenseNova Loop MTP weights are not loaded");
        }
        return std::make_unique<llama_model_qwen35::graph_mtp>(params);
    }
    if (layers.empty() || !layers.front().attn_norm) {
        throw std::runtime_error("SenseNova Loop main model weights are not loaded");
    }
    return std::make_unique<graph>(params);
}

static void build_sinkhorn(ggml_context * ctx, ggml_tensor * mix[4], uint32_t iterations) {
    ggml_tensor * d0 = ggml_sub(ctx, mix[0], mix[1]);
    ggml_tensor * d1 = ggml_sub(ctx, mix[2], mix[3]);
    ggml_tensor * a = ggml_sub(ctx, ggml_softplus(ctx, ggml_neg(ctx, d1)), ggml_softplus(ctx, ggml_neg(ctx, d0)));
    ggml_tensor * b = ggml_sub(ctx, ggml_softplus(ctx, d1), ggml_softplus(ctx, d0));

    if (iterations > 1) {
        ggml_tensor * hi = ggml_add(ctx, ggml_relu(ctx, a), ggml_relu(ctx, b));
        ggml_tensor * lo = ggml_neg(ctx, ggml_add(ctx, ggml_relu(ctx, ggml_neg(ctx, a)), ggml_relu(ctx, ggml_neg(ctx, b))));
        ggml_tensor * range = ggml_sub(ctx, hi, lo);
        const float log_two = std::log(2.0f);
        ggml_tensor * power = ggml_scale_bias(ctx, ggml_neg(ctx, ggml_softplus(ctx, ggml_neg(ctx, range))), 1.0f, log_two);
        ggml_tensor * sum = nullptr;

        // Power the two-stream normalization map without replacing the finite iteration count by its limit.
        for (uint32_t n = iterations - 1; n; n >>= 1) {
            if (n & 1) {
                sum = sum ? ggml_sub(ctx,
                        ggml_add(ctx, sum, ggml_softplus(ctx, ggml_sub(ctx, power, sum))),
                        ggml_softplus(ctx, ggml_sub(ctx, ggml_add(ctx, sum, power), range))) : power;
            }
            if (n > 1) {
                power = ggml_scale_bias(ctx, ggml_sub(ctx, power,
                        ggml_softplus(ctx, ggml_sub(ctx, ggml_scale(ctx, power, 2.0f), range))), 1.0f, log_two);
            }
        }
        ggml_tensor * shift = ggml_sub(ctx, ggml_softplus(ctx, ggml_sub(ctx, sum, hi)), ggml_softplus(ctx, ggml_add(ctx, sum, lo)));
        a = ggml_add(ctx, a, shift);
        b = ggml_add(ctx, b, shift);
    }

    mix[0] = ggml_sigmoid(ctx, a);
    mix[1] = ggml_sigmoid(ctx, b);
    mix[2] = ggml_sigmoid(ctx, ggml_neg(ctx, a));
    mix[3] = ggml_sigmoid(ctx, ggml_neg(ctx, b));
}

llama_model_sensenova_loop::graph::routing llama_model_sensenova_loop::graph::build_route(
        ggml_tensor * residual, ggml_tensor * weight, ggml_tensor * bias, int il) {
    const auto & loop = static_cast<const llama_model_sensenova_loop &>(model);
    const int64_t nt = residual->ne[2];
    ggml_tensor * flat = ggml_reshape_2d(ctx0, residual, 2*n_embd, nt);
    // The reference uses a separate RMS epsilon for the mHC router.
    flat = ggml_rms_norm(ctx0, flat, 1e-6f);
    ggml_tensor * logits = build_lora_mm(weight, flat);
    if (logits->op == GGML_OP_MUL_MAT) {
        ggml_prec_set_acc(logits, GGML_PREC_F32);
    }
    logits = ggml_add(ctx0, logits, bias);
    auto row = [&](int i) {
        return ggml_view_2d(ctx0, logits, 1, nt, logits->nb[1], i*logits->nb[0]);
    };

    routing result{};
    ggml_tensor * a = ggml_view_2d(ctx0, residual, n_embd, nt, residual->nb[2], 0);
    ggml_tensor * b = ggml_view_2d(ctx0, residual, n_embd, nt, residual->nb[2], residual->nb[1]);
    result.input = ggml_add(ctx0, ggml_mul(ctx0, a, ggml_sigmoid(ctx0, row(0))), ggml_mul(ctx0, b, ggml_sigmoid(ctx0, row(1))));
    if (loop.mhc_pre_scale != 1.0f) {
        result.input = ggml_scale(ctx0, result.input, loop.mhc_pre_scale);
    }
    result.post = ggml_scale(ctx0, ggml_sigmoid(ctx0, ggml_view_2d(ctx0, logits, 2, nt, logits->nb[1], 2*sizeof(float))), 2.0f);
    if (!loop.mhc_fixed_identity) {
        ggml_tensor * mix[4];
        for (int i = 0; i < 4; ++i) {
            mix[i] = row(4 + i);
        }
        build_sinkhorn(ctx0, mix, hparams.dsv4_hc_sinkhorn_iters);
        result.mix = ggml_concat(ctx0, ggml_concat(ctx0, mix[0], mix[1], 0), ggml_concat(ctx0, mix[2], mix[3], 0), 0);
    }
    cb(result.input, "mhc_input", il);
    return result;
}

ggml_tensor * llama_model_sensenova_loop::graph::build_merge(
        ggml_tensor * residual, ggml_tensor * branch, const routing & route) {
    const int64_t nt = branch->ne[1];
    ggml_tensor * a = ggml_view_2d(ctx0, residual, n_embd, nt, residual->nb[2], 0);
    ggml_tensor * b = ggml_view_2d(ctx0, residual, n_embd, nt, residual->nb[2], residual->nb[1]);
    ggml_tensor * next_a = a;
    ggml_tensor * next_b = b;
    if (route.mix) {
        auto mix = [&](int i) { return ggml_view_2d(ctx0, route.mix, 1, nt, route.mix->nb[1], i*sizeof(float)); };
        next_a = ggml_add(ctx0, ggml_mul(ctx0, a, mix(0)), ggml_mul(ctx0, b, mix(1)));
        next_b = ggml_add(ctx0, ggml_mul(ctx0, a, mix(2)), ggml_mul(ctx0, b, mix(3)));
    }
    ggml_tensor * post_a = ggml_view_2d(ctx0, route.post, 1, nt, route.post->nb[1], 0);
    ggml_tensor * post_b = ggml_view_2d(ctx0, route.post, 1, nt, route.post->nb[1], sizeof(float));
    a = ggml_add(ctx0, next_a, ggml_mul(ctx0, branch, post_a));
    b = ggml_add(ctx0, next_b, ggml_mul(ctx0, branch, post_b));
    return ggml_reshape_3d(ctx0, ggml_concat(ctx0, a, b, 0), n_embd, 2, nt);
}

llama_model_sensenova_loop::graph::graph(const llm_graph_params & params) : graph_base(params) {
    const auto & loop = static_cast<const llama_model_sensenova_loop &>(model);
    auto * inp = build_inp_mem_hybrid();
    ggml_tensor * inp_pos = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();
    ggml_tensor * cur = build_inp_embd(model.tok_embd);
    ggml_tensor * streams = nullptr;

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        const uint32_t physical = loop.physical_layer(il);
        const bool mhc = physical >= loop.mhc_start && physical < loop.mhc_end;
        res->t_layer_inp[il] = cur;
        // Start each visit to the mHC range from the reduced output of the previous visit.
        if (mhc && physical == loop.mhc_start) {
            streams = ggml_reshape_3d(ctx0, ggml_concat(ctx0, cur, cur, 0), n_embd, 2, cur->ne[1]);
        }
        routing attn_route{};
        ggml_tensor * residual = cur;
        if (mhc) {
            attn_route = build_route(streams, layer.hc_attn_fn, layer.hc_attn_base, il);
            cur = attn_route.input;
        }
        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), cur, inp_pos, nullptr, il);
        }
        if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            if (mhc) {
                streams = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, streams, 2*n_embd, streams->ne[2]), inp_out_ids);
                streams = ggml_reshape_3d(ctx0, streams, n_embd, 2, cur->ne[1]);
                attn_route.post = ggml_get_rows(ctx0, attn_route.post, inp_out_ids);
                if (attn_route.mix) {
                    attn_route.mix = ggml_get_rows(ctx0, attn_route.mix, inp_out_ids);
                }
            } else {
                residual = ggml_get_rows(ctx0, residual, inp_out_ids);
            }
        }
        if (mhc) {
            streams = build_merge(streams, cur, attn_route);
            const routing ffn_route = build_route(streams, layer.hc_ffn_fn, layer.hc_ffn_base, il);
            cur = build_norm(ffn_route.input, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
            cur = build_layer_ffn(cur, il);
            streams = build_cvec(build_merge(streams, cur, ffn_route), il);
            ggml_tensor * a = ggml_view_2d(ctx0, streams, n_embd, streams->ne[2], streams->nb[2], 0);
            ggml_tensor * b = ggml_view_2d(ctx0, streams, n_embd, streams->ne[2], streams->nb[2], streams->nb[1]);
            cur = ggml_scale(ctx0, ggml_add(ctx0, a, b), 0.5f);
        } else {
            residual = ggml_add(ctx0, cur, residual);
            cur = build_norm(residual, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
            cur = ggml_add(ctx0, build_layer_ffn(cur, il), residual);
            cur = build_cvec(cur, il);
        }
        cb(cur, "l_out", il);
    }
    build_output(cur, inp_out_ids);
}
