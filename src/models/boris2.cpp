#include "models.h"

#include "llama-memory-hybrid.h"

void llama_model_boris2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT,        hparams.n_rot_full);
    ml.get_key(LLM_KV_SHORTCONV_L_CACHE,           hparams.n_shortconv_l_cache);
    ml.get_key(LLM_KV_EOS_RESETS_CONTEXT,          hparams.eos_resets_context);
    ml.get_key(LLM_KV_NGRAM_INSERT_AFTER,          hparams.ngram_insert_after);
    ml.get_key(LLM_KV_NGRAM_OOV_ROW,               hparams.ngram_oov_row);
    ml.get_key(LLM_KV_NGRAM_ROWS,                  hparams.ngram_rows);
    ml.get_key(LLM_KV_NGRAM_RANK,                  hparams.ngram_rank);
    ml.get_key(LLM_KV_NGRAM_BIGRAM_ENTRIES,        hparams.ngram_bigram_entries);
    ml.get_key(LLM_KV_NGRAM_TRIGRAM_ENTRIES,       hparams.ngram_trigram_entries);

    if (hparams.ngram_insert_after >= hparams.n_layer() || hparams.ngram_oov_row >= hparams.ngram_rows ||
        hparams.ngram_rows > INT32_MAX || !hparams.ngram_rank || !hparams.ngram_bigram_entries || !hparams.ngram_trigram_entries) {
        throw std::runtime_error("boris2: invalid n-gram parameters");
    }

    if (hparams.ngram_rank > INT32_MAX || hparams.ngram_rows > SIZE_MAX/sizeof(float)/hparams.ngram_rank ||
        hparams.n_embd > SIZE_MAX/sizeof(float)/hparams.ngram_rank ||
        hparams.ngram_bigram_entries > SIZE_MAX/sizeof(int64_t) || hparams.ngram_trigram_entries > SIZE_MAX/sizeof(int64_t)) {
        throw std::runtime_error("boris2: n-gram table too large");
    }

    const uint32_t d = hparams.n_embd_head_k();
    if (!d || !hparams.n_head() || uint64_t(d)*hparams.n_head() != hparams.n_embd || d != hparams.n_embd_head_v() ||
        !hparams.n_head_kv() || hparams.n_head() % hparams.n_head_kv() ||
        !hparams.n_rot() || hparams.n_rot() > d || hparams.n_rot() % 2) {
        throw std::runtime_error("boris2: invalid head or rotary dimensions");
    }

    if (!hparams.n_ff() || hparams.n_ff() > INT32_MAX/2 || !(hparams.f_norm_rms_eps > 0.0f) || !std::isfinite(hparams.f_norm_rms_eps)) {
        throw std::runtime_error("boris2: invalid feed-forward width or RMS epsilon");
    }
    for (uint32_t il = 1; il < hparams.n_layer(); ++il) {
        if (hparams.n_head(il) != hparams.n_head() || hparams.n_head_kv(il) != hparams.n_head_kv() || hparams.n_ff(il) != hparams.n_ff()) {
            throw std::runtime_error("boris2: expected uniform layer dimensions");
        }
    }

    const int64_t channels = hparams.n_embd + 2LL*d*hparams.n_head_kv();
    if (channels > INT32_MAX || size_t(channels) > SIZE_MAX/sizeof(float)/hparams.n_embd ||
        hparams.n_ff() > SIZE_MAX/sizeof(float)/2/hparams.n_embd) {
        throw std::runtime_error("boris2: projection too large");
    }

    if (hparams.n_shortconv_l_cache) {
        if (hparams.n_shortconv_l_cache != 3 || channels > INT32_MAX/2) {
            throw std::runtime_error("boris2: invalid Canon dimensions");
        }
        hparams.n_sconv_channels = channels;
    }

    uint32_t n_vocab;
    ml.get_arr_n(LLM_KV_TOKENIZER_LIST, n_vocab);
    // A trigram key must fit in a signed 64-bit integer.
    if (n_vocab == 0 || n_vocab > (1u << 21) || n_vocab > SIZE_MAX/sizeof(float)/hparams.n_embd) {
        throw std::runtime_error("boris2: invalid vocabulary size");
    }
    if (hparams.eos_resets_context) {
        uint32_t eos;
        ml.get_key(LLM_KV_TOKENIZER_EOS_ID, eos);
        if (eos >= n_vocab) {
            throw std::runtime_error("boris2: invalid EOS token");
        }
    }

    if (hparams.n_layer() == 31 && hparams.n_embd == 512) {
        switch (n_vocab) {
            case 32768: type = LLM_TYPE_144M; break;
            case 36864: type = LLM_TYPE_146M; break;
            default:    type = LLM_TYPE_UNKNOWN;
        }
    }
}

void llama_model_boris2::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (!output) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    ngram_table = create_tensor(tn(LLM_TENSOR_NGRAM_TABLE, "weight"), {hparams.ngram_rank, hparams.ngram_rows}, 0);
    ngram_proj  = create_tensor(tn(LLM_TENSOR_NGRAM_PROJ,  "weight"), {hparams.ngram_rank, n_embd}, 0);

    auto load_index = [&](llm_tensor id, uint32_t count) {
        const auto name = tn(id, "weight");
        ggml_tensor * tensor = create_tensor(name, {count}, 0);
        if (!tensor || tensor->type != GGML_TYPE_I64) {
            throw std::runtime_error("boris2: expected I64 tensor " + name.str());
        }
        return tensor;
    };
    bigram.keys  = load_index(LLM_TENSOR_NGRAM_BIGRAM_KEYS,  hparams.ngram_bigram_entries);
    bigram.rows  = load_index(LLM_TENSOR_NGRAM_BIGRAM_ROWS,  hparams.ngram_bigram_entries);
    trigram.keys = load_index(LLM_TENSOR_NGRAM_TRIGRAM_KEYS, hparams.ngram_trigram_entries);
    trigram.rows = load_index(LLM_TENSOR_NGRAM_TRIGRAM_ROWS, hparams.ngram_trigram_entries);

    const int64_t channels = n_embd + 2*n_embd_k_gqa;
    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        layer.wqkv      = create_tensor(tn(LLM_TENSOR_ATTN_QKV,  "weight", i), {n_embd, channels}, 0);
        layer.wo        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "weight", i), {n_embd, n_embd}, 0);

        if (hparams.n_shortconv_l_cache) {
            layer.shortconv.conv = create_tensor(tn(LLM_TENSOR_ATTN_QKV_CONV, "weight", i), {channels, 3}, 0);
        }

        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, TENSOR_NOT_REQUIRED);
        if (layer.attn_q_norm) {
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);
        }
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_head}, TENSOR_NOT_REQUIRED);
        if (i > 0) {
            layer.attn_value_mix = create_tensor(tn(LLM_TENSOR_ATTN_VALUE_MIX, "weight", i), {2}, TENSOR_NOT_REQUIRED);
        }

        if ((layer.shortconv.conv && layer.shortconv.conv->type != GGML_TYPE_F32) ||
            (layer.attn_value_mix && layer.attn_value_mix->type != GGML_TYPE_F32)) {
            throw std::runtime_error("boris2: expected F32 Canon and value mix weights");
        }

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, 2*n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
    }
}

llama_memory_i * llama_model_boris2::create_memory(const llama_memory_params & params, const llama_cparams & cparams) const {
    if (!hparams.n_shortconv_l_cache) {
        return create_memory_attn(params, cparams, {});
    }
    return llama_model::create_memory(params, cparams);
}

llama_model::memory_layers llama_model_boris2::get_memory_layers(const llama_memory_params &, const llama_cparams &) const {
    memory_layers res;
    res.attn = [](uint32_t) { return true; };
    res.recr = [](uint32_t) { return true; };
    return res;
}

std::unique_ptr<llm_graph_context> llama_model_boris2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

struct llm_graph_input_boris2 : public llm_graph_input_i {
    const llama_model & model;
    const llm_graph_input_attn_kv * attn;
    const llm_graph_input_mem_hybrid * hybrid;

    ggml_tensor * pos  = nullptr;
    ggml_tensor * rows = nullptr;
    ggml_tensor * taps[2] = {};

    llm_graph_input_boris2(const llama_model & model, llm_graph_input_attn_kv * attn, llm_graph_input_mem_hybrid * hybrid) :
        model(model), attn(attn), hybrid(hybrid) {}

    bool can_reuse(const llm_graph_params & params) override {
        return rows->ne[0] == params.ubatch.n_tokens;
    }

    int32_t lookup(const llama_model::ngram_lookup & table, int64_t key) const {
        auto read = [](const ggml_tensor * tensor, size_t i) {
            int64_t value;
            ggml_backend_tensor_get(tensor, &value, i*sizeof(value), sizeof(value));
            return value;
        };

        // A buffer override can place the index on a device.
        size_t lo = 0;
        size_t hi = table.keys->ne[0];
        while (lo < hi) {
            const size_t mid = lo + (hi - lo)/2;
            if (read(table.keys, mid) < key) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo < size_t(table.keys->ne[0]) && read(table.keys, lo) == key) {
            const int64_t row = read(table.rows, lo);
            if (row >= 0 && row < model.hparams.ngram_rows) {
                return int32_t(row);
            }
        }
        return int32_t(model.hparams.ngram_oov_row);
    }

    void set_input(const llama_ubatch * ubatch) override {
        const auto * kv = hybrid ? hybrid->mctx->get_attn() : attn->mctx;
        const auto & doc_start = attn->self_attn_mask.doc_start;
        const int64_t n_vocab = model.vocab.n_tokens();
        const int32_t oov = int32_t(model.hparams.ngram_oov_row);

        std::vector<llama_token> prev;
        kv->get_prev_tokens(*ubatch, 2, prev);

        const uint32_t n = ubatch->n_tokens;
        std::vector<int32_t> positions(n), indices(n, oov);
        std::vector<float> m1(n), m2(n);

        for (size_t i = 0; i < n; ++i) {
            const llama_token a = prev[2*i];
            const llama_token b = prev[2*i + 1];
            const llama_token c = ubatch->token && !(ubatch->is_mixed() && ubatch->type[i]) ? ubatch->token[i] : LLAMA_TOKEN_NULL;

            positions[i] = ubatch->pos[i] - (doc_start.empty() ? 0 : doc_start[i]);
            m1[i] = positions[i] >= 1;
            m2[i] = positions[i] >= 2;
            if (m1[i] && b >= 0 && b < n_vocab && c >= 0 && c < n_vocab) {
                if (m2[i] && a >= 0 && a < n_vocab) {
                    indices[i] = lookup(model.trigram, (a*n_vocab + b)*n_vocab + c);
                }
                if (indices[i] == oov) {
                    indices[i] = lookup(model.bigram, b*n_vocab + c);
                }
            }
        }

        ggml_backend_tensor_set(pos,  positions.data(), 0, ggml_nbytes(pos));
        ggml_backend_tensor_set(rows, indices.data(),   0, ggml_nbytes(rows));
        if (hybrid) {
            ggml_backend_tensor_set(taps[0], m1.data(), 0, ggml_nbytes(taps[0]));
            ggml_backend_tensor_set(taps[1], m2.data(), 0, ggml_nbytes(taps[1]));
        }
    }
};

llama_model_boris2::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t d = n_embd_head_k;

    ggml_tensor * cur = build_inp_embd(model.tok_embd);
    auto * hybrid = hparams.n_shortconv_l_cache ? build_inp_mem_hybrid() : nullptr;
    auto * attn = hybrid ? hybrid->get_attn() : build_attn_inp_kv();
    auto input = std::make_unique<llm_graph_input_boris2>(model, attn, hybrid);
    auto * inp = input.get();
    inp->pos  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->pos);
    ggml_set_input(inp->rows);
    if (hybrid) {
        for (auto & tap : inp->taps) {
            tap = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, ubatch.n_seq_tokens, ubatch.n_seqs);
            ggml_set_input(tap);
        }
    }
    res->add_input(std::move(input));
    ggml_tensor * inp_out_ids = build_inp_out_ids();
    ggml_tensor * v_first = nullptr;
    ggml_tensor * ngram = ggml_get_rows(ctx0, model.ngram_table, inp->rows);
    ngram = build_lora_mm(model.ngram_proj, ngram);
    const float kq_scale = 1.0f/sqrtf(float(d));

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        if (il == (int) hparams.ngram_insert_after) {
            cur = ggml_add(ctx0, cur, ngram);
            cb(cur, "ngram", il);
        }
        res->t_layer_inp[il] = cur;
        ggml_tensor * x = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(x, "attn_norm", il);
        ggml_tensor * qkv = build_lora_mm(layer.wqkv, x);

        if (hybrid) {
            const int64_t channels = qkv->ne[0];
            const int64_t nt = ubatch.n_seq_tokens;
            const int64_t ns = ubatch.n_seqs;
            auto * rs = hybrid->get_recr();
            ggml_tensor * state = hybrid->mctx->get_recr()->get_r_l(il);
            ggml_tensor * past = build_rs(rs, state, hparams.n_embd_r(), ns);
            past = ggml_reshape_3d(ctx0, past, 2, channels, ns);

            // Cache the raw projections. The two masks drop taps that cross a document boundary.
            ggml_tensor * history = ggml_transpose(ctx0, ggml_reshape_3d(ctx0, qkv, channels, nt, ns));
            history = ggml_concat(ctx0, past, history, 0);
            build_conv_state_store(rs, state, history, 2, 0);
            history = ggml_cont(ctx0, ggml_transpose(ctx0, history));

            ggml_tensor * w = layer.shortconv.conv;
            qkv = ggml_mul(ctx0, qkv, ggml_view_1d(ctx0, w, channels, 0));
            for (int t = 1; t <= 2; ++t) {
                ggml_tensor * s = ggml_view_3d(ctx0, history, channels, nt, ns, history->nb[1], history->nb[2], (2 - t)*history->nb[1]);
                s = ggml_mul(ctx0, s, inp->taps[t - 1]);
                s = ggml_mul(ctx0, s, ggml_view_1d(ctx0, w, channels, t*w->nb[1]));
                qkv = ggml_add(ctx0, qkv, ggml_reshape_2d(ctx0, s, channels, n_tokens));
            }
            cb(qkv, "canon", il);
        }

        ggml_tensor * q = ggml_view_3d(ctx0, qkv, d, n_head,    n_tokens, d*qkv->nb[0], qkv->nb[1], 0);
        ggml_tensor * k = ggml_view_3d(ctx0, qkv, d, n_head_kv, n_tokens, d*qkv->nb[0], qkv->nb[1], n_embd*qkv->nb[0]);
        ggml_tensor * v = ggml_view_3d(ctx0, qkv, d, n_head_kv, n_tokens, d*qkv->nb[0], qkv->nb[1], (n_embd + n_embd_k_gqa)*qkv->nb[0]);
        if (layer.attn_q_norm) {
            q = build_norm(q, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
            k = build_norm(k, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
        }
        q = build_rope(q, inp->pos, il);
        k = build_rope(k, inp->pos, il);

        if (il == 0) {
            v_first = v;
        } else if (layer.attn_value_mix) {
            ggml_tensor * mix = layer.attn_value_mix;
            v = ggml_add(ctx0, ggml_mul(ctx0, v,       ggml_view_1d(ctx0, mix, 1, 0)),
                               ggml_mul(ctx0, v_first, ggml_view_1d(ctx0, mix, 1, mix->nb[0])));
        }

        cb(q, "Qcur", il);
        cb(k, "Kcur", il);
        cb(v, "Vcur", il);

        ggml_tensor * y = build_attn(attn, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr, kq_scale, il);
        if (layer.wqkv_gate) {
            ggml_tensor * gate = ggml_sigmoid(ctx0, build_lora_mm(layer.wqkv_gate, x));
            y = ggml_mul(ctx0, ggml_reshape_3d(ctx0, y, d, n_head, n_tokens), ggml_reshape_3d(ctx0, gate, 1, n_head, n_tokens));
            y = ggml_reshape_2d(ctx0, y, n_embd, n_tokens);
        }
        y = build_lora_mm(layer.wo, y);
        cb(y, "attn_out", il);

        if (il == n_layer - 1 && inp_out_ids) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            y   = ggml_get_rows(ctx0, y,   inp_out_ids);
        }
        cur = ggml_add(ctx0, cur, y);

        x = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(x, "ffn_norm", il);
        x = build_ffn(x, layer.ffn_up, nullptr, nullptr, nullptr, layer.ffn_down, nullptr,
                nullptr, LLM_FFN_SWIGLU, LLM_FFN_SEQ, il);
        cb(x, "ffn_out", il);
        cur = build_cvec(ggml_add(ctx0, cur, x), il);
        cb(cur, "l_out", il);
    }

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
