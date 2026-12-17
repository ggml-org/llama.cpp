#include "models.h"

void llama_model_clef2::load_arch_hparams(llama_model_loader & ml) {
    llama_model_qwen4exp::load_arch_hparams(ml);
    head.load_hparams(ml, hparams);
}

void llama_model_clef2::load_arch_tensors(llama_model_loader & ml) {
    llama_model_qwen4exp::load_arch_tensors(ml);
    head.load_tensors(ml, *this);
}

std::unique_ptr<llm_graph_context> llama_model_clef2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// the trunk is copied from llama_model_qwen4exp::graph, without the memory module
// it also drops inp_out_ids (the head reads all tokens) and build_cvec(), as clef does
llama_model_clef2::graph::graph(const llm_graph_params & params) : llama_model_qwen4exp::graph(params, no_build{}) {
    const auto & model_clef = static_cast<const llama_model_clef2 &>(*params.model);

    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());
    GGML_ASSERT(hparams.indexer_kpool > 0 && "the full attention layers must have the QSA indexer");

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(nullptr);
        ggml_build_forward_expand(gf, ple_emb);
    }

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    auto * inp_kpool = build_inp_kpool_no_mem();

    ggml_tensor * inp_pos = build_inp_pos();

    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);

    for (int il = 0; il < n_layer; ++il) {
        if (hparams.is_ple(il)) {
            res_hc = build_ple(nullptr, ple_emb, res_hc, il);
        }

        hc_mix attn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                il);
        ggml_tensor * cur = attn_mix.cur;

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(nullptr, cur, il);
        } else {
            cur = build_layer_attn(nullptr, nullptr, inp_kpool, cur, inp_pos, il);
        }

        res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

        hc_mix ffn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                il);

        cur = build_layer_ffn(ffn_mix.cur, il);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);
        cb(res_hc, "l_last", il);
    }

    hc_mix head_mix = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;
    cb(cur, "result_norm", -1);

    // the head is always evaluated, so that the graph has the same nodes for every batch
    cur = model_clef.head.build(*this, cur);

    res->t_embd = cur;
}
