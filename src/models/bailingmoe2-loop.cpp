#include "models.h"

int llama_model_bailingmoe2_loop::layer_phys(int il) const {
    return il < n_phys ? il : (int) core_start + (il - n_phys) % (int) (core_end - core_start);
}

void llama_model_bailingmoe2_loop::load_arch_hparams(llama_model_loader & ml) {
    llama_model_bailingmoe2::load_arch_hparams(ml);

    ml.get_key(LLM_KV_LOOP_START,     core_start);
    ml.get_key(LLM_KV_LOOP_END,       core_end);
    ml.get_key(LLM_KV_LOOP_COUNT,     n_passes);
    ml.get_key(LLM_KV_LOOP_GATE_RANK, gate_rank);

    n_phys = (int) hparams.n_layer();
    if (n_passes < 1u || !gate_rank || core_start >= core_end || core_end > (uint32_t) n_phys || hparams.n_layer_nextn) {
        throw std::runtime_error(format("bailingmoe2_loop: invalid loop core [%u, %u) with %u passes or gate rank %u for %d layers",
                core_start, core_end, n_passes, gate_rank, n_phys));
    }
    const size_t n_slot = (size_t) n_phys + (size_t) (n_passes - 1) * (core_end - core_start);
    if (n_slot > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("bailingmoe2_loop: %zu cache slots exceed the maximum of %d", n_slot, LLAMA_MAX_LAYERS));
    }

    hparams.n_layer_all = (uint32_t) n_slot;
    for (int il = n_phys; il < (int) n_slot; ++il) {
        const int p = layer_phys(il);
        hparams.n_head_arr[il]        = hparams.n_head_arr[p];
        hparams.n_head_kv_arr[il]     = hparams.n_head_kv_arr[p];
        hparams.n_ff_arr[il]          = hparams.n_ff_arr[p];
        hparams.n_ff_exp_arr[il]      = hparams.n_ff_exp_arr[p];
        hparams.n_expert_used_arr[il] = hparams.n_expert_used_arr[p];
        hparams.is_swa_impl[il]       = hparams.is_swa_impl[p];
        hparams.is_recr_impl[il]      = hparams.is_recr_impl[p];
    }
}

void llama_model_bailingmoe2_loop::load_arch_tensors(llama_model_loader & ml) {
    llama_model_bailingmoe2::load_arch_tensors(ml);

    const int64_t n_embd = hparams.n_embd;
    const int64_t rank   = gate_rank;
    const llm_tensor down[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_ATTN_CTRL_DOWN,   LLM_TENSOR_LOOP_FFN_CTRL_DOWN };
    const llm_tensor gain[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_ATTN_CTRL_GAIN,   LLM_TENSOR_LOOP_FFN_CTRL_GAIN };
    const llm_tensor forget[LOOP_CTRL_COUNT] = { LLM_TENSOR_LOOP_ATTN_CTRL_FORGET, LLM_TENSOR_LOOP_FFN_CTRL_FORGET };

    loop_layers.resize(core_end - core_start);
    for (uint32_t il = core_start; il < core_end; ++il) {
        auto & l = loop_layers[il - core_start];
        l.msg_query = create_tensor(tn(LLM_TENSOR_LOOP_MSG_QUERY, "weight", il), {n_embd, LOOP_CTRL_COUNT}, TENSOR_NO_SCALE);
        for (int c = 0; c < LOOP_CTRL_COUNT; ++c) {
            l.ctrl_down[c]   = create_tensor(tn(down[c],   "weight", il), {2*n_embd, rank}, 0);
            l.ctrl_gain[c]   = create_tensor(tn(gain[c],   "weight", il), {rank, n_embd}, 0);
            l.ctrl_forget[c] = create_tensor(tn(forget[c], "weight", il), {rank, n_embd}, 0);
        }
    }
}

void llama_model_bailingmoe2_loop::post_arch_tensors(llama_model_loader &) {
    for (int il = n_phys; il < (int) hparams.n_layer(); ++il) {
        layers[il] = layers[layer_phys(il)];
    }
}

std::unique_ptr<llm_graph_context> llama_model_bailingmoe2_loop::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_bailingmoe2_loop::graph::graph(const llm_graph_params & params) :
    llama_model_bailingmoe2::graph(params, no_build{}) {
    const auto & m = static_cast<const llama_model_bailingmoe2_loop &>(model);
    const int start = (int) m.core_start;
    const int end   = (int) m.core_end;

    ggml_tensor * cur         = build_inp_embd(model.tok_embd);
    ggml_tensor * inp_pos     = build_inp_pos();
    auto        * inp_attn    = build_attn_inp_kv();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // Prelude layers 0..core_start-1
    for (int il = 0; il < start; ++il) {
        cur = build_layer(il, il, cur, inp_pos, inp_attn, inp_out_ids, false);
    }

    // Every pass restarts from the prelude output
    ggml_tensor * h_prelude = cur;
    std::vector<ggml_tensor *> prev_states;

    for (uint32_t pass = 0; pass < m.n_passes; ++pass) {
        cur = h_prelude;
        ggml_tensor * key_stack   = nullptr;
        ggml_tensor * raw_stack_t = nullptr;

        if (pass > 0) {
            GGML_ASSERT(!prev_states.empty());
            ggml_tensor * raw_stack = ggml_reshape_3d(ctx0, prev_states[0], n_embd, 1, n_tokens);
            for (size_t s = 1; s < prev_states.size(); ++s) {
                raw_stack = ggml_concat(ctx0, raw_stack, ggml_reshape_3d(ctx0, prev_states[s], n_embd, 1, n_tokens), 1);
            }
            key_stack   = ggml_rms_norm(ctx0, raw_stack, 1e-6f);
            raw_stack_t = ggml_cont(ctx0, ggml_transpose(ctx0, raw_stack));
        }

        std::vector<ggml_tensor *> cur_states;
        cur_states.reserve((size_t) (end - start));

        for (int ip = start; ip < end; ++ip) {
            const int il = pass == 0 ? ip : m.n_phys + (int) (pass - 1) * (end - start) + (ip - start);
            if (pass == 0) {
                cur = build_layer(il, ip, cur, inp_pos, inp_attn, inp_out_ids, false);
            } else {
                const auto & loop = m.loop_layers[(size_t) (ip - start)];
                ggml_tensor * messages = mix(key_stack, raw_stack_t, loop.msg_query);
                cur = build_layer(il, ip, cur, inp_pos, inp_attn, inp_out_ids, false, messages, &loop);
            }
            cur_states.push_back(cur);
        }
        prev_states = std::move(cur_states);
    }

    // Coda layers core_end..n_phys-1
    for (int il = end; il < m.n_phys; ++il) {
        cur = build_layer(il, il, cur, inp_pos, inp_attn, inp_out_ids, il == m.n_phys - 1);
    }

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
