// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Looped recurrent depth for qwen4exp (--loop-adapter): reading the adapter, and the extra passes over the core.
// The method and the math are Jason Titus' (Looped-Qwen4, MIT: github.com/jasontitus/loopedqwen-next,
// src/looped_qwen_next/loop_math.py and model.py forward_from_anchor; the v4 delta_rms_match path). This file is our
// own ggml implementation of it; no code is copied.
#include "models.h"

#include "llama-impl.h"

#include <cinttypes>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

void llama_model_qwen4exp::load_loop_adapter_hparams() {
    gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * g = gguf_init_from_file(params.loop_adapter, gp);
    if (g == nullptr) {
        throw std::runtime_error(format("loop adapter %s: not a readable GGUF", params.loop_adapter));
    }
    auto key = [&](const char * k) {
        const int64_t id = gguf_find_key(g, k);
        if (id < 0) {
            gguf_free(g);
            throw std::runtime_error(format("loop adapter %s: missing %s", params.loop_adapter, k));
        }
        return id;
    };
    const int64_t type_id = gguf_find_key(g, "adapter.type");
    if (type_id < 0 || std::string(gguf_get_val_str(g, type_id)) != "loop") {
        gguf_free(g);
        throw std::runtime_error(format("loop adapter %s: adapter.type is not \"loop\"", params.loop_adapter));
    }
    const uint32_t T  = gguf_get_val_u32(g, key("loop.num_passes"));
    const uint32_t cs = gguf_get_val_u32(g, key("loop.core_start"));
    const uint32_t ce = gguf_get_val_u32(g, key("loop.core_end"));
    const uint32_t hc = gguf_get_val_u32(g, key("loop.hc_count"));
    const uint32_t hs = gguf_get_val_u32(g, key("loop.hidden_size"));
    loop.cd_omega     = gguf_get_val_f32(g, key("loop.cd_omega"));
    const int64_t mid = key("loop.mixer_layers");
    const enum gguf_type mtype = gguf_get_kv_type(g, mid) == GGUF_TYPE_ARRAY ? gguf_get_arr_type(g, mid) : GGUF_TYPE_COUNT;
    if (mtype != GGUF_TYPE_INT32 && mtype != GGUF_TYPE_UINT32) {
        gguf_free(g);
        throw std::runtime_error(format("loop adapter %s: loop.mixer_layers is not an INT32/UINT32 array", params.loop_adapter));
    }
    std::vector<int> mixer_layers;
    const void * mdata = gguf_get_arr_data(g, mid);
    for (size_t i = 0; i < gguf_get_arr_n(g, mid); ++i) {
        mixer_layers.push_back(mtype == GGUF_TYPE_INT32 ? ((const int32_t *) mdata)[i] : (int) ((const uint32_t *) mdata)[i]);
    }
    gguf_free(g);

    if (T < 1 || cs >= ce || ce > hparams.n_layer() || hc != hparams.dsv4_hc_mult || hs != hparams.n_embd) {
        throw std::runtime_error(format("loop adapter %s: T %u core %u..%u hc %u hidden %u does not fit this model "
                "(%u layers, hc %u, hidden %u)", params.loop_adapter, T, cs, ce, hc, hs, hparams.n_layer(),
                (uint32_t) hparams.dsv4_hc_mult, hparams.n_embd));
    }
    for (int m : mixer_layers) {
        if (m < (int) cs || m >= (int) ce) {
            throw std::runtime_error(format("loop adapter %s: mixer layer %d outside the core", params.loop_adapter, m));
        }
    }
    loop.n_pass     = T;
    loop.core_start = cs;
    loop.core_end   = ce;
    for (int m : mixer_layers) {
        qwen4exp_loop_mixer lm;
        lm.layer = m;
        loop.mixers.push_back(lm);
    }
    hparams.loop_core_start = cs;
    hparams.loop_core_len   = ce - cs;
    hparams.n_layer_loop    = (T - 1) * (ce - cs);
    if (hparams.n_layer_mem() > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("loop adapter %s: %u passes need %u layer ids, more than %d",
                params.loop_adapter, T, hparams.n_layer_mem(), LLAMA_MAX_LAYERS));
    }
    hparams.alias_loop_layers();
    LLAMA_LOG_INFO("%s: loop adapter %s: T = %u over layers %u..%u, mixers at", __func__, params.loop_adapter, T,
            cs, ce - 1);
    for (int m : mixer_layers) {
        LLAMA_LOG_CONT(" %d", m);
    }
    LLAMA_LOG_CONT(", LoopCD omega %.3f; %u virtual layers for the extra passes' caches\n", loop.cd_omega,
            hparams.n_layer_loop);
}

void llama_model_qwen4exp::load_loop_adapter() {
    // each extra pass's copy of a core layer runs that layer's weights (its own caches come from the virtual id)
    layers.resize(hparams.n_layer_mem());
    for (uint32_t v = hparams.n_layer_all; v < hparams.n_layer_mem(); ++v) {
        layers[v] = layers[hparams.loop_base(v)];
    }

    const char * path = params.loop_adapter;
    ggml_context * meta = nullptr;
    gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ &meta };
    gguf_context * g = gguf_init_from_file(path, gp);
    if (g == nullptr || meta == nullptr) {
        throw std::runtime_error(format("loop adapter %s: cannot read its tensors", path));
    }
    loop.ctx.reset(meta);

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t stream = hc * hparams.n_embd;
    auto get = [&](const std::string & name, int64_t ne0, int64_t ne1) {
        ggml_tensor * t = ggml_get_tensor(meta, name.c_str());
        if (t == nullptr || t->type != GGML_TYPE_F32 || t->ne[0] != ne0 || t->ne[1] != ne1 || t->ne[2] != 1) {
            gguf_free(g);
            throw std::runtime_error(format("loop adapter %s: tensor %s missing, not F32 or not [%" PRId64 ", %" PRId64 "]",
                    path, name.c_str(), ne0, ne1));
        }
        return t;
    };
    const int64_t rank = 128;
    loop.entry_a = get("loop.entry.a", 2 * stream, rank);
    loop.entry_b = get("loop.entry.b", rank, stream);
    loop.norm_s  = get("loop.entry.norm_s", hparams.n_embd, hc);
    loop.norm_a  = get("loop.entry.norm_a", hparams.n_embd, hc);
    for (uint32_t p = 1; p < loop.n_pass; ++p) {
        loop.gs.push_back(get(format("loop.pass.%u.entry.gs", p), hparams.n_embd, hc));
        loop.gm.push_back(get(format("loop.pass.%u.entry.gm", p), hparams.n_embd, hc));
    }
    for (auto & m : loop.mixers) {
        m.a    = get(format("loop.mixer.%d.a", m.layer), stream, rank);
        m.b    = get(format("loop.mixer.%d.b", m.layer), rank, stream);
        m.norm = get(format("loop.mixer.%d.norm", m.layer), hparams.n_embd, hc);
        for (uint32_t p = 1; p < loop.n_pass; ++p) {
            m.gamma.push_back(get(format("loop.pass.%u.mixer.%d.gamma", p, m.layer), hparams.n_embd, hc));
            m.kappa.push_back(get(format("loop.pass.%u.mixer.%d.kappa", p, m.layer), hparams.n_embd, hc));
        }
    }

    // on the device of the first core layer, with the weights the loop re-runs
    ggml_backend_dev_t dev = dev_layer((int) loop.core_start);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    loop.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(meta, buft));
    if (!loop.buf) {
        gguf_free(g);
        throw std::runtime_error(format("loop adapter %s: cannot allocate its tensors on %s", path, ggml_backend_dev_name(dev)));
    }

    FILE * f = std::fopen(path, "rb");
    if (f == nullptr) {
        gguf_free(g);
        throw std::runtime_error(format("loop adapter %s: cannot open", path));
    }
    std::vector<uint8_t> data;
    const size_t base = gguf_get_data_offset(g);
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        ggml_tensor * t = ggml_get_tensor(meta, gguf_get_tensor_name(g, i));
        const size_t n = ggml_nbytes(t);
        data.resize(n);
        if (std::fseek(f, (long) (base + gguf_get_tensor_offset(g, i)), SEEK_SET) != 0 || std::fread(data.data(), 1, n, f) != n) {
            std::fclose(f);
            gguf_free(g);
            throw std::runtime_error(format("loop adapter %s: short read on %s", path, ggml_get_name(t)));
        }
        ggml_backend_tensor_set(t, data.data(), 0, n);
    }
    std::fclose(f);
    const int64_t n_tensors = gguf_get_n_tensors(g);
    gguf_free(g);
    LLAMA_LOG_INFO("%s: loop adapter: %" PRId64 " tensors, %.1f MiB on %s\n", __func__, n_tensors,
            ggml_backend_buffer_get_size(loop.buf.get()) / 1048576.0, ggml_backend_dev_name(dev));
}

ggml_tensor * llama_model_qwen4exp::build_loop_passes(ggml_context * ctx0, ggml_tensor * a, ggml_tensor * s0,
        const std::function<ggml_tensor *(ggml_tensor *, int)> & run_layer,
        const std::function<void(ggml_tensor *, const char *, int)> & cb) const {
    const auto &  lp     = loop;
    const int64_t n_embd = hparams.n_embd;
    const int64_t hc     = hparams.dsv4_hc_mult;
    // Looped recurrent depth (Looped-Qwen4, MIT: github.com/jasontitus/loopedqwen-next, src/looped_qwen_next/
    // loop_math.py and model.py forward_from_anchor; the v4 delta_rms_match path). All in F32 on [n_embd, hc, T].
    const float loop_eps = 1e-6f;
    // sqrt(mean(x^2) + eps) per stream row: [1, hc, T]
    const auto loop_rms = [&](ggml_tensor * x) {
        return ggml_sqrt(ctx0, ggml_scale_bias(ctx0, ggml_mean(ctx0, ggml_sqr(ctx0, x)), 1.0f, loop_eps));
    };
    // rms_match(src, ref) = src * rms(ref) / rms(src), per stream
    const auto loop_rms_match = [&](ggml_tensor * src, ggml_tensor * ref) {
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, src, loop_eps), loop_rms(ref));
    };
    // GroupedRMSNorm: per stream, x * rsqrt(mean(x^2) + eps) * (1 + w), w [n_embd, hc]
    const auto loop_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * n = ggml_rms_norm(ctx0, x, loop_eps);
        return ggml_add(ctx0, ggml_mul(ctx0, n, w), n);
    };
    // (x_flat @ A^T) @ B^T back on [n_embd, hc, T]
    const auto loop_lowrank = [&](ggml_tensor * x_flat, ggml_tensor * w_a, ggml_tensor * w_b, int64_t n_tok) {
        ggml_tensor * d = ggml_mul_mat(ctx0, w_b, ggml_mul_mat(ctx0, w_a, x_flat));
        return ggml_reshape_3d(ctx0, d, n_embd, hc, n_tok);
    };
    const auto loop_flat = [&](ggml_tensor * x) {
        return ggml_reshape_2d(ctx0, ggml_cont(ctx0, x), n_embd*hc, x->ne[2]);
    };
    const int64_t nt = a->ne[2];
    ggml_tensor * na = loop_norm(a, lp.norm_a);
    ggml_tensor * s_prev = s0;
    for (uint32_t p = 1; p < lp.n_pass; ++p) {
        // workspace entry (loop_math.py FourStreamWorkspaceEntry.forward, v4):
        //   x = a + tanh(gs) (rms_match(norm_s(s), a) - a) + tanh(gm) rms_match(delta, a)
        ggml_tensor * ns    = loop_norm(s_prev, lp.norm_s);
        ggml_tensor * s_hat = loop_rms_match(ns, a);
        ggml_tensor * cat   = ggml_concat(ctx0, loop_flat(ns), loop_flat(na), 0);
        ggml_tensor * delta = loop_lowrank(cat, lp.entry_a, lp.entry_b, nt);
        ggml_tensor * h = ggml_add(ctx0, a, ggml_mul(ctx0, ggml_sub(ctx0, s_hat, a), lp.gs[p - 1]));
        h = ggml_add(ctx0, h, ggml_mul(ctx0, loop_rms_match(delta, a), lp.gm[p - 1]));
        cb(h, "loop_entry", (int) p);

        for (uint32_t L = lp.core_start; L < lp.core_end; ++L) {
            if (const auto * m = lp.mixer_at((int) L)) {
                // cross-pass mixer before layer L (GroupedCrossPassMixer.forward, v4, mixer_source core_exit):
                //   x = (1 + tanh(dk)) x + tanh(gamma) rms_match(B A norm(s_prev), x)
                ggml_tensor * md = loop_lowrank(loop_flat(loop_norm(s_prev, m->norm)), m->a, m->b, nt);
                h = ggml_add(ctx0, ggml_mul(ctx0, h, m->kappa[p - 1]),
                             ggml_mul(ctx0, loop_rms_match(md, h), m->gamma[p - 1]));
                cb(h, "loop_mixer", (int) hparams.loop_layer(p, L));
            }
            h = run_layer(h, (int) hparams.loop_layer(p, L));
        }
        s_prev = h;
    }
    if (lp.cd_omega != 0.0f) {
        // LoopCD-Hidden (apply_loop_cd_hidden, per_stream, ref "first" = s0): rms_match(s + w (s - s0), s)
        ggml_tensor * e = ggml_add(ctx0, s_prev, ggml_scale(ctx0, ggml_sub(ctx0, s_prev, s0), lp.cd_omega));
        s_prev = loop_rms_match(e, s_prev);
    }
    cb(s_prev, "loop_out", -1);
    return s_prev;
}
