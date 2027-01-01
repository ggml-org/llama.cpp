from __future__ import annotations

from typing import Sequence

from .constants import MODEL_ARCH, MODEL_TENSOR, MODEL_TENSORS, TENSOR_NAMES


class TensorNameMap:
    mappings_cfg: dict[MODEL_TENSOR, tuple[str, ...]] = {
        MODEL_TENSOR.LOOP_GATE_0: ("loop_region_gate_1_0",),
        MODEL_TENSOR.LOOP_GATE_1: ("loop_region_gate_1_1",),
        MODEL_TENSOR.HC_HEAD_READ: ("wide_residual_readout.read_logit",),

        MODEL_TENSOR.DFLY_FUSION_ENORM:     ("model.dfly_layers.mtp_fusion.enorm",),
        MODEL_TENSOR.DFLY_FUSION_HNORM:     ("model.dfly_layers.mtp_fusion.hnorm",),
        MODEL_TENSOR.DFLY_FUSION_EH:        ("model.dfly_layers.mtp_fusion.eh_proj",),
        MODEL_TENSOR.DFLY_FUSION_GATE:      ("model.dfly_layers.mtp_fusion.gate",),
        MODEL_TENSOR.DFLY_FUSION_GATE1:     ("model.dfly_layers.mtp_fusion.gate1",),
        MODEL_TENSOR.DFLY_FUSION_GATE2:     ("model.dfly_layers.mtp_fusion.gate2",),
        MODEL_TENSOR.DFLY_CORRECTION_ENORM: ("model.dfly_layers.hidden_correction.embed_norm", "model.dfly_layers.logit_correction.embed_norm"),
        MODEL_TENSOR.DFLY_CORRECTION_HNORM: ("model.dfly_layers.hidden_correction.hidden_norm", "model.dfly_layers.logit_correction.hidden_norm"),
        MODEL_TENSOR.DFLY_CORRECTION_GATE:  ("model.dfly_layers.hidden_correction.gate_proj", "model.dfly_layers.logit_correction.gate_proj"),
        MODEL_TENSOR.DFLY_CORRECTION_UP:    ("model.dfly_layers.hidden_correction.up_proj", "model.dfly_layers.logit_correction.up_proj"),
        MODEL_TENSOR.DFLY_CORRECTION_DOWN:  ("model.dfly_layers.hidden_correction.down_proj", "model.dfly_layers.logit_correction.down_proj"),
        MODEL_TENSOR.DFLY_CORRECTION_SCALE: ("model.dfly_layers.logit_correction.slot_scale",),
        MODEL_TENSOR.DFLY_CORRECTION_OUT:   ("model.dfly_layers.logit_correction.out_proj",),
        MODEL_TENSOR.DFLY_CONFIDENCE:       ("model.dfly_layers.confidence_head.proj",),

        # Token embeddings
        MODEL_TENSOR.TOKEN_EMBD_NORM_DOWN: (
            "embed.gated_norm.w_down",  # river1
        ),
        MODEL_TENSOR.TOKEN_EMBD_NORM_UP: (
            "embed.gated_norm.w_up",  # river1
        ),
        MODEL_TENSOR.OUTPUT_NORM_DOWN: (
            "final.gated_norm.w_down",  # river1
        ),
        MODEL_TENSOR.OUTPUT_NORM_UP: (
            "final.gated_norm.w_up",  # river1
        ),
        MODEL_TENSOR.TOKEN_EMBD: (
            "token_embed",  # river1
            "gpt_neox.embed_in",                         # gptneox
            "transformer.wte",                           # gpt2 gpt-j mpt refact qwen dbrx jais exaone
            "transformer.word_embeddings",               # falcon
            "word_embeddings",                           # bloom
            "model.embed_tokens",                        # llama-hf nemotron olmoe olmo2 rwkv6qwen2 glm4-0414 plamo2 granite-hybrid
            "embed_tokens",                              # embeddinggemma
            "tok_embeddings",                            # llama-pth
            "embeddings.word_embeddings",                # bert nomic-bert
            "embeddings.tok_embeddings",                 # modern-bert
            "wte",                                       # gpt2
            "transformer.embd.wte",                      # phi2
            "model.tok_embeddings",                      # internlm2
            "model.embedding",                           # mamba-qbert
            "backbone.embedding",                        # mamba
            "backbone.embeddings",                       # mamba-hf
            "transformer.in_out_embed",                  # Grok
            "embedding.word_embeddings",                 # chatglm
            "transformer.token_embeddings",              # openelm
            "shared",                                    # t5
            "rwkv.embeddings",                           # rwkv6
            "model.embeddings",                          # rwkv7
            "model.word_embeddings",                     # bailingmoe
            "encoder",                                   # neobert
            "model.transformer.wte",                     # llada
            "embed_tokens",                              # qwen3-embedding
            "model.embed",                               # talkie
            "embedding",                                 # metis16
            "transf_decoder._decoder.embedding.token_embedding", # cohere-asr-v2
        ),

        # Masked embeddings
        MODEL_TENSOR.MASKED_EMBD_CENTROIDS: (
            "masked_embedding.centroids",                # gemma-4 E2B/E4B assistants
        ),
        MODEL_TENSOR.MASKED_EMBD_ORDERING: (
            "masked_embedding.token_ordering",           # gemma-4 E2B/E4B assistants
        ),

        # Token type embeddings
        MODEL_TENSOR.TOKEN_TYPES: (
            "embeddings.token_type_embeddings",  # bert nomic-bert
            "type_emb",  # laya
            "joint_head.type_embedding",  # clef
        ),

        # Normalization of token embeddings
        MODEL_TENSOR.TOKEN_EMBD_NORM: (
            "embed.norm",  # river1
            "word_embeddings_layernorm",  # bloom
            "embeddings.LayerNorm",       # bert
            "embeddings.norm",            # modern-bert
            "emb_ln",                     # nomic-bert
            "transformer.norm",           # openelm
            "rwkv.blocks.0.pre_ln",       # rwkv
            "rwkv.blocks.0.pre_ln",       # rwkv6
            "model.pre_ln",               # rwkv7
            "model.layers.0.pre_norm",    # rwkv7
            "backbone.norm",              # wavtokenizer
            "model.embedding_norm",       # lfm2
            "model.embed_tokens.embed_norm", # inkling2
            "model.embed_norm",           # inkling2
            "model.norm_emb",             # quark
        ),

        # Position embeddings
        MODEL_TENSOR.POS_EMBD: (
            "transformer.wpe",                 # gpt2
            "embeddings.position_embeddings",  # bert
            "wpe",                             # gpt2
            "model.embed_positions",           # rugpt3xl
        ),

        # Output
        MODEL_TENSOR.OUTPUT: (
            "output_proj",  # river1
            "embed_out",                 # gptneox
            "lm_head",                   # gpt2 mpt falcon llama-hf baichuan qwen mamba dbrx jais nemotron exaone olmoe olmo2 phimoe plamo2 llama4
            "output",                    # llama-pth bloom internlm2
            "word_embeddings_for_head",  # persimmon
            "lm_head.linear",            # phi2
            "output_layer",              # chatglm
            "head",                      # rwkv
            "head.out",                  # wavtokenizer
            "model.lm_head",             # dflash
            "model.transformer.ff_out",  # llada
            "head.decoder",              # modern-bert
            "embedding_projection",      # embeddinggemma2
            "model.unembed",             # inkling2
        ),
        MODEL_TENSOR.DENSE_2_OUT: (
            "dense_2_out",  # embeddinggemma
        ),
        MODEL_TENSOR.DENSE_3_OUT: (
            "dense_3_out",  # embeddinggemma
        ),
        # Output norm
        MODEL_TENSOR.OUTPUT_NORM: (
            "final.norm",  # river1
            "model.dfly_layers.final_norm",            # hy_v4_next_dfly
            "gpt_neox.final_layer_norm",               # gptneox
            "transformer.ln_f",                        # gpt2 gpt-j falcon jais exaone
            "model.norm",                              # llama-hf baichuan internlm2 olmoe olmo2 phimoe plamo2
            "norm",                                    # llama-pth
            "transformer.norm_f",                      # mpt dbrx
            "ln_f",                                    # refact bloom qwen gpt2
            "model.final_layernorm",                   # persimmon
            "lm_head.ln",                              # phi2
            "model.norm_f",                            # mamba-qbert
            "backbone.norm_f",                         # mamba
            "transformer.rms_norm",                    # Grok
            "encoder.final_layernorm",                 # chatglm
            "transformer.norm",                        # openelm
            "model.norm",                              # nemotron
            "rwkv.ln_out",                             # rwkv6
            "model.ln_out",                            # rwkv7
            "backbone.final_layer_norm",               # wavtokenizer
            "model.norm",                              # llama4
            "model.transformer.ln_f",                  # llada
            "final_norm",                              # modern-bert
            "model.norm",                              # cogvlm
            "model.embedding_norm",                    # lfm3
            "transf_decoder._decoder.final_norm", # cohere-asr-v2
        ),

        MODEL_TENSOR.OUTPUT_RES_QUERY: (
            "model.final_input.query",      # inkling2
            "model.attn_res.output_query",  # inkling2
        ),

        # Rope frequencies
        MODEL_TENSOR.ROPE_FREQS: (
            "rope.freqs",  # llama-pth
            "rotary_pos_emb.inv_freq",  # chatglm
        ),

        MODEL_TENSOR.ROPE_FACTORS_LONG: (),
        MODEL_TENSOR.ROPE_FACTORS_SHORT: (),

        MODEL_TENSOR.CONV1D: (
            "backbone.embed", # roberta
        ),

        MODEL_TENSOR.V_MM_EMBEDDING: (
            "model.embed_vision.embedding", # gemma3n
        ),
        MODEL_TENSOR.V_MM_HARD_EMB_NORM: (
            "model.embed_vision.hard_embedding_norm", # gemma3n
        ),
        MODEL_TENSOR.V_MM_INP_PROJ: (
            "model.embed_vision.embedding_projection", # gemma3n
        ),
        MODEL_TENSOR.V_MM_SOFT_EMB_NORM: (
            "model.embed_vision.soft_embedding_norm", # gemma3n
        ),
        MODEL_TENSOR.V_ENC_CONV_STEM: (
            "model.vision_tower.timm_model.conv_stem.conv", # gemma3n
        ),
        MODEL_TENSOR.V_ENC_CONV_STEM_NORM: (
            "model.vision_tower.timm_model.conv_stem.bn", # gemma3n
        ),
        MODEL_TENSOR.V_ENC_MSFA_EXP: (
            "model.vision_tower.timm_model.msfa.ffn.pw_exp.conv", # gemma3n
        ),
        MODEL_TENSOR.V_ENC_MSFA_EXP_NORM: (
            "model.vision_tower.timm_model.msfa.ffn.pw_exp.bn", # gemma3n
        ),
        MODEL_TENSOR.V_ENC_MSFA_PROJ: (
            "model.vision_tower.timm_model.msfa.ffn.pw_proj.conv", # gemma3n
        ),
        MODEL_TENSOR.V_ENC_MSFA_PROJ_NORM: (
            "model.vision_tower.timm_model.msfa.ffn.pw_proj.bn", # gemma3n
        ),
        MODEL_TENSOR.V_ENC_MSFA_NORM: (
            "model.vision_tower.timm_model.msfa.norm", # gemma3n
        ),
        MODEL_TENSOR.A_CTC_OUT: (
            "encoder.out",
        ),
        MODEL_TENSOR.A_CTC_OUT_MID: (
            "encoder.out_mid",
        ),
        MODEL_TENSOR.A_QF_PROJ_QUERY: (
            "projector.query",
        ),
        MODEL_TENSOR.A_QF_PROJ_NORM: (
            "projector.qformer.layernorm",
        ),
        MODEL_TENSOR.A_QF_PROJ_LINEAR: (
            "projector.linear",
        ),
        MODEL_TENSOR.LILICORR_TOKEN_PROJ: (
            "model.lilicorr.token_proj",
        ),
        MODEL_TENSOR.LILICORR_PASS_HIDDEN_PROJ: (
            "model.lilicorr.pass_hidden_proj",
        ),
        MODEL_TENSOR.LILICORR_SLOT_EMBD: (
            "model.lilicorr.slot_embedding",
        ),
        MODEL_TENSOR.LILICORR_RANK_EMBD: (
            "model.lilicorr.rank_embedding",
        ),
        MODEL_TENSOR.LILICORR_ATTN_BIAS: (
            "model.lilicorr.attention_bias",
        ),
        MODEL_TENSOR.LILICORR_CONTEXT_PROJ: (
            "model.lilicorr.context_proj",
        ),
        MODEL_TENSOR.LILICORR_OUTPUT_NORM: (
            "model.lilicorr.output_norm",
        ),
        MODEL_TENSOR.LILICORR_ANCHOR_NORM: (
            "model.lilicorr.anchor_norm",
        ),
        MODEL_TENSOR.LILICORR_FACTOR_INPUT_PROJ: (
            "model.lilicorr.factor_input_proj",
        ),
        MODEL_TENSOR.LILICORR_OUT_HEAD: (
            "model.lilicorr.out_head",
        ),
        MODEL_TENSOR.LILICORR_IN_HEAD: (
            "model.lilicorr.in_head",
        ),
        MODEL_TENSOR.LILICORR_ANCHOR_OUT_HEAD: (
            "model.lilicorr.anchor_out_head",
        ),
        MODEL_TENSOR.RES_SCALE_IN: (
            "model.input_hidden_states",  # zaya1
        ),
    }

    block_mappings_cfg: dict[MODEL_TENSOR, tuple[str, ...]] = {
        # Attention norm
        MODEL_TENSOR.ATTN_NORM: (
            "layers.{bid}.mixer_connection.norm",                   # metis16
            "model.lilicorr.layers.{bid}.attn_norm",                # lilicorr
            "gpt_neox.layers.{bid}.input_layernorm",                # gptneox
            "transformer.h.{bid}.ln_1",                             # gpt2 gpt-j refact qwen jais exaone
            "transformer.blocks.{bid}.norm_1",                      # mpt
            "transformer.h.{bid}.input_layernorm",                  # falcon7b
            "h.{bid}.input_layernorm",                              # bloom
            "transformer.h.{bid}.ln_mlp",                           # falcon40b
            "model.layers.{bid}.input_layernorm",                   # llama-hf nemotron olmoe phimoe granite-hybrid
            "layers.{bid}.attention_norm",                          # llama-pth
            "model.layers.{bid}.ln1",                               # yi
            "h.{bid}.ln_1",                                         # gpt2
            "transformer.h.{bid}.ln",                               # phi2
            "model.layers.layers.{bid}.norm",                       # plamo
            "model.layers.layers.{bid}.pre_mixer_norm",             # plamo2
            "model.layers.{bid}.attention_norm",                    # internlm2
            "model.layers.{bid}.norm",                              # mamba-qbert
            "backbone.layers.{bid}.norm",                           # mamba
            "transformer.decoder_layer.{bid}.rms_norm",             # Grok
            "model.layers.{bid}.pre_attn_norm",                     # grok-2
            "transformer.blocks.{bid}.norm_attn_norm.norm_1",       # dbrx
            "encoder.layers.{bid}.input_layernorm",                 # chatglm
            "transformer.layers.{bid}.attn_norm",                   # openelm
            "rwkv.blocks.{bid}.ln1",                                # rwkv6
            "model.layers.{bid}.ln1",                               # rwkv7
            "model.layers.{bid}.input_layernorm",                   # llama4
            "layers.{bid}.input_layernorm",                         # embeddinggemma
            "transformer_encoder.{bid}.attention_norm",             # neobert
            "layers.{bid}.attn_norm",                               # modern-bert
            "model.layers.{bid}.operator_norm",                     # lfm2
            "model.transformer.blocks.{bid}.attn_norm",             # llada
            "layers.{bid}.input_layernorm",                         # qwen3-embedding
            "model.layers.{bid}.attention_layernorm",               # apertus
            "model.layers.{bid}.pre_attention_layernorm",           # kormo
            "head.layers.{bid}.norm1",  # laya
            "model.layers.{bid}.attn_norm",                         # inkling2
            "model.layers.{bid}.pre_attention_norm",                # domynedge
            "transf_decoder._decoder.layers.{bid}.self_norm", # cohere-asr-v2
        ),

        # Attention norm 2
        MODEL_TENSOR.ATTN_NORM_2: (
            "transformer.h.{bid}.ln_attn",                  # falcon40b
            "encoder.layer.{bid}.layer_norm_1",             # jina-v2-code
            "rwkv.blocks.{bid}.ln2",                        # rwkv6
            "model.layers.{bid}.ln2",                       # rwkv7
            "model.layers.{bid}.post_attention_layernorm",  # cogvlm
            "model.layers.{bid}.self_attn.norm",            # minimax-01
        ),

        # Attention query-key-value
        MODEL_TENSOR.ATTN_QKV: (
            "gpt_neox.layers.{bid}.attention.query_key_value",                     # gptneox
            "transformer.h.{bid}.attn.c_attn",                                     # gpt2 qwen jais
            "transformer.blocks.{bid}.attn.Wqkv",                                  # mpt
            "transformer.blocks.{bid}.norm_attn_norm.attn.Wqkv",                   # dbrx
            "transformer.h.{bid}.self_attention.query_key_value",                  # falcon
            "h.{bid}.self_attention.query_key_value",                              # bloom
            "model.layers.{bid}.self_attn.query_key_value",                        # persimmon
            "model.layers.{bid}.attention.query_key_value",                        # bailingmoe2
            "h.{bid}.attn.c_attn",                                                 # gpt2
            "transformer.h.{bid}.mixer.Wqkv",                                      # phi2
            "encoder.layers.{bid}.attn.Wqkv",                                      # nomic-bert
            "encoder.layers.{bid}.mixer.Wqkv",                                     # jina
            "model.layers.{bid}.self_attn.qkv_proj",                               # phi3
            "model.layers.layers.{bid}.mixer.qkv_proj",                            # plamo2
            "encoder.layers.{bid}.self_attention.query_key_value",                 # chatglm
            "transformer.layers.{bid}.attn.qkv_proj",                              # openelm
            "transformer_encoder.{bid}.qkv",                                       # neobert
            "layers.{bid}.attn.Wqkv",                                              # modern-bert
            "model.layers.{bid}.self_attn.language_expert_query_key_value",        # cogvlm
            "model.layers.{bid}.linear_attn.in_proj_qkv",                          # qwen3.5
            "head.layers.{bid}.self_attn.in_proj",  # laya
            "layers.{bid}.linear_attn.in_proj_qkv",                                # qwen3.5 text
            "layers.{bid}.mixer.qkv",                                              # metis16
            "layers.{bid}.attention.wqkv",  # ergo
        ),

        # Attention query
        MODEL_TENSOR.ATTN_Q: (
            "model.layers.{bid}.self_attn.q_proj",                       # llama-hf nemotron olmoe olmo2 phimoe
            "model.layers.{bid}.attention.q_proj",                       # bailingmoe3
            "layers.{bid}.self_attn.q_proj",                             # embeddinggemma
            "model.layers.{bid}.self_attn.q_proj_no_perm",               # llama-custom
            "layers.{bid}.attention.wq",                                 # llama-pth
            "encoder.layer.{bid}.attention.self.query",                  # bert
            "transformer.layer.{bid}.attention.q_lin",                   # distillbert
            "transformer.h.{bid}.attn.q_proj",                           # gpt-j
            "model.layers.layers.{bid}.self_attn.q_proj",                # plamo
            "model.layers.{bid}.attention.wq",                           # internlm2
            "transformer.decoder_layer.{bid}.multi_head_attention.query",# Grok
            "transformer.h.{bid}.attn.attention.q_proj",                 # exaone
            "model.layers.{bid}.self_attn.q_proj",                       # llama4
            "model.transformer.blocks.{bid}.q_proj",                     # llada
            "layers.{bid}.self_attn.q_proj",                             # qwen3-embedding
            "backbone.layers.{bid}.mixer.q_proj",                        # nemotron-h
            "model.blocks.{bid}.attn.attn_query",                        # talkie
            "model.layers.{bid}.attn.wq_du",                             # inkling2
            "transf_decoder._decoder.layers.{bid}.self_attention.q_proj", # cohere-asr-v2
        ),

        # Attention key
        MODEL_TENSOR.ATTN_K: (
            "model.layers.{bid}.self_attn.k_proj",                     # llama-hf nemotron olmoe olmo2 phimoe
            "model.layers.{bid}.attention.k_proj",                     # bailingmoe3
            "layers.{bid}.self_attn.k_proj",                           # embeddinggemma
            "model.layers.{bid}.self_attn.k_proj_no_perm",             # llama-custom
            "layers.{bid}.attention.wk",                               # llama-pth
            "encoder.layer.{bid}.attention.self.key",                  # bert
            "transformer.layer.{bid}.attention.k_lin",                 # distillbert
            "transformer.h.{bid}.attn.k_proj",                         # gpt-j
            "transformer.h.{bid}.attn.k",                              # refact
            "model.layers.layers.{bid}.self_attn.k_proj",              # plamo
            "model.layers.{bid}.attention.wk",                         # internlm2
            "transformer.decoder_layer.{bid}.multi_head_attention.key",# Grok
            "transformer.h.{bid}.attn.attention.k_proj",               # exaone
            "model.layers.{bid}.self_attn.k_proj",                     # llama4
            "model.transformer.blocks.{bid}.k_proj",                   # llada
            "layers.{bid}.self_attn.k_proj",                           # qwen3-embedding
            "backbone.layers.{bid}.mixer.k_proj",                      # nemotron-h
            "model.blocks.{bid}.attn.attn_key",                        # talkie
            "model.layers.{bid}.attn.wk_dv",                           # inkling2
            "transf_decoder._decoder.layers.{bid}.self_attention.k_proj", # cohere-asr-v2
        ),

        # Attention value
        MODEL_TENSOR.ATTN_V: (
            "model.layers.{bid}.self_attn.v_proj",                       # llama-hf nemotron olmoe olmo2 phimoe
            "model.layers.{bid}.attention.v_proj",                       # bailingmoe3
            "layers.{bid}.self_attn.v_proj",                             # embeddinggemma
            "layers.{bid}.attention.wv",                                 # llama-pth
            "encoder.layer.{bid}.attention.self.value",                  # bert
            "transformer.layer.{bid}.attention.v_lin",                   # distillbert
            "transformer.h.{bid}.attn.v_proj",                           # gpt-j
            "transformer.h.{bid}.attn.v",                                # refact
            "model.layers.layers.{bid}.self_attn.v_proj",                # plamo
            "model.layers.{bid}.attention.wv",                           # internlm2
            "transformer.decoder_layer.{bid}.multi_head_attention.value",# Grok
            "transformer.h.{bid}.attn.attention.v_proj",                 # exaone
            "model.layers.{bid}.self_attn.v_proj",                       # llama4
            "model.transformer.blocks.{bid}.v_proj",                     # llada
            "layers.{bid}.self_attn.v_proj",                             # qwen3-embedding
            "backbone.layers.{bid}.mixer.v_proj",                        # nemotron-h
            "model.blocks.{bid}.attn.attn_value",                        # talkie
            "model.layers.{bid}.attn.wv_dv",                             # inkling2
            "transf_decoder._decoder.layers.{bid}.self_attention.v_proj", # cohere-asr-v2
        ),

        # Attention output
        MODEL_TENSOR.ATTN_OUT: (
            "model.lilicorr.layers.{bid}.attn.out_proj",                    # lilicorr
            "gpt_neox.layers.{bid}.attention.dense",                        # gptneox
            "transformer.h.{bid}.attn.c_proj",                              # gpt2 refact qwen jais
            "transformer.blocks.{bid}.attn.out_proj",                       # mpt
            "transformer.h.{bid}.self_attention.dense",                     # falcon
            "h.{bid}.self_attention.dense",                                 # bloom
            "model.layers.{bid}.self_attn.o_proj",                          # llama-hf nemotron olmoe olmo2 phimoe
            "model.layers.{bid}.attention.o_proj",                          # bailingmoe3
            "model.layers.{bid}.attention.dense",                           # bailingmoe3 MLA
            "layers.{bid}.self_attn.o_proj",                                # embeddinggemma
            "model.layers.{bid}.self_attn.out_proj",                        # lfm2 minimax-01
            "model.layers.{bid}.self_attn.linear_attn",                     # deci
            "layers.{bid}.attention.wo",                                    # llama-pth
            "encoder.layer.{bid}.attention.output.dense",                   # bert
            "layers.{bid}.attn.Wo",                                         # modern-bert
            "transformer.layer.{bid}.attention.out_lin",                    # distillbert
            "transformer.h.{bid}.attn.out_proj",                            # gpt-j
            "model.layers.{bid}.self_attn.dense",                           # persimmon
            "model.layers.{bid}.attention.dense",                           # bailingmoe2
            "h.{bid}.attn.c_proj",                                          # gpt2
            "transformer.h.{bid}.mixer.out_proj",                           # phi2
            "model.layers.layers.{bid}.self_attn.o_proj",                   # plamo
            "model.layers.layers.{bid}.mixer.o_proj",                       # plamo2
            "model.layers.{bid}.attention.wo",                              # internlm2
            "encoder.layers.{bid}.attn.out_proj",                           # nomic-bert
            "encoder.layers.{bid}.mixer.out_proj",                          # jina
            "transformer.decoder_layer.{bid}.multi_head_attention.linear",  # Grok
            "transformer.blocks.{bid}.norm_attn_norm.attn.out_proj",        # dbrx
            "encoder.layers.{bid}.self_attention.dense",                    # chatglm
            "transformer.layers.{bid}.attn.out_proj",                       # openelm
            "transformer.h.{bid}.attn.attention.out_proj",                  # exaone
            "model.layers.{bid}.self_attn.o_proj",                          # llama4
            "transformer_encoder.{bid}.wo",                                 # neobert
            "model.transformer.blocks.{bid}.attn_out",                      # llada
            "layers.{bid}.self_attn.o_proj",                                # qwen3-embedding
            "backbone.layers.{bid}.mixer.o_proj",                           # nemotron-h
            "model.layers.{bid}.self_attn.language_expert_dense",           # cogvlm
            "model.blocks.{bid}.attn.attn_resid",                           # talkie
            "head.layers.{bid}.self_attn.out_proj",  # laya
            "layers.{bid}.mixer.out",                                       # metis16
            "model.layers.{bid}.attn.wo_ud",                                # inkling2
            "transf_decoder._decoder.layers.{bid}.self_attention.o_proj", # cohere-asr-v2
        ),

        # Attention output norm
        MODEL_TENSOR.ATTN_OUT_NORM: (
            "encoder.layer.{bid}.attention.output.LayerNorm",  # bert
            "transformer.layer.{bid}.sa_layer_norm",           # distillbert
            "encoder.layers.{bid}.norm1",                      # nomic-bert
            "transformer.decoder_layer.{bid}.rms_norm_1",      # Grok
            "model.layers.{bid}.post_attn_norm",               # grok-2
            "transformer.blocks.{bid}.norm_attn_norm.norm_2",  # dbrx
        ),

        MODEL_TENSOR.ATTN_POST_NORM: (
            "model.layers.{bid}.post_attention_layernorm",       # gemma2 olmo2    # ge
            "layers.{bid}.post_attention_layernorm",             # embeddinggemma
            "model.layers.{bid}.post_self_attn_layernorm",       # glm-4-0414
            "model.layers.{bid}.post_attn_norm",                 # bienenelfe1
            "model.layers.layers.{bid}.post_mixer_norm.weight",  # plamo2
            "model.layers.{bid}.post_operator_norm",             # lfm3
            "model.layers.{bid}.post_attention_norm",            # domynedge
            "model.layers.{bid}.self_attn.post_proj_norm",       # hy-v4-flash
        ),

        # Rotary embeddings
        MODEL_TENSOR.ATTN_ROT_EMBD: (
            "model.layers.{bid}.self_attn.rotary_emb.inv_freq",        # llama-hf
            "layers.{bid}.attention.inner_attention.rope.freqs",       # llama-pth
            "model.layers.layers.{bid}.self_attn.rotary_emb.inv_freq", # plamo
            "transformer.h.{bid}.attn.rotary_emb.inv_freq",            # codeshell
        ),

        MODEL_TENSOR.ATTN_SINKS: (
            "model.layers.{bid}.self_attn.softmax_offset", # flint
            "model.layers.{bid}.self_attn.sinks", # openai-moe
            "model.layers.{bid}.self_attn.attention_sink_bias", # mimov2
            "model.layers.{bid}.self_attn.learnable_sink_param", # hy-v4
        ),

        MODEL_TENSOR.ATTN_GATE: (
            "model.layers.{bid}.self_attn.gate_proj", # afmoe muse-glimmer
            "model.layers.{bid}.linear_attn.in_proj_z",  # qwen3.5
            "layers.{bid}.linear_attn.in_proj_z",        # qwen3.5 text
            "model.layers.{bid}.self_attn.g_proj",    # step3.5 head-wise attention gate
            "model.layers.{bid}.self_attn.output_gate",  # minimax-01
            "model.layers.{bid}.self_attn.linear_gate",  # hy-v4
            "model.layers.{bid}.self_attn.attn_gate_proj",  # k2-horizon
            "model.layers.{bid}.attn.gate_attn",         # inkling2
        ),

        MODEL_TENSOR.ATTN_VRES_LAMBDA: (
            "model.layers.{bid}.self_attn.value_res_lambda",  # ricursive
        ),

        MODEL_TENSOR.ATTN_REL: (
            "model.layers.{bid}.self_attn.r_proj",  # inkling2
            "model.layers.{bid}.attn.wr_du",        # inkling2
        ),

        MODEL_TENSOR.ATTN_REL_BIAS: (
            "model.layers.{bid}.self_attn.rel_logits_proj.proj",  # inkling2
            "model.layers.{bid}.attn.rel_logits_proj.proj",       # inkling2
        ),

        MODEL_TENSOR.ATTN_Q_CLIP: (
            "model.layers.{bid}.self_attn.q_l2_clip.scale",  # inkling2
            "model.layers.{bid}.attn.q_l2_clip.scale",       # inkling2
        ),

        MODEL_TENSOR.ATTN_REL_CLIP: (
            "model.layers.{bid}.self_attn.rel_l2_clip.scale",  # inkling2
            "model.layers.{bid}.attn.rel_l2_clip.scale",       # inkling2
        ),

        MODEL_TENSOR.ATTN_SINK_PROJ: (
            "model.layers.{bid}.self_attn.sink_proj",  # inkling2
            "model.layers.{bid}.attn.attn_sink_proj",  # inkling2
        ),

        MODEL_TENSOR.ATTN_Q_INP_NORM: (
            "model.layers.{bid}.q_input_layernorm",  # inkling2
            "model.layers.{bid}.q_input_norm",       # inkling2
        ),

        MODEL_TENSOR.ATTN_K_INP_NORM: (
            "model.layers.{bid}.k_input_layernorm",  # inkling2
            "model.layers.{bid}.k_input_norm",       # inkling2
        ),

        MODEL_TENSOR.ATTN_V_INP_NORM: (
            "model.layers.{bid}.v_input_layernorm",  # inkling2
            "model.layers.{bid}.v_input_norm",       # inkling2
        ),

        MODEL_TENSOR.ATTN_K_CONV: (
            "model.layers.{bid}.self_attn.k_sconv.conv1d",  # inkling2
            "model.layers.{bid}.attn.k_sconv",              # inkling2
        ),

        MODEL_TENSOR.ATTN_V_CONV: (
            "model.layers.{bid}.self_attn.v_sconv.conv1d",  # inkling2
            "model.layers.{bid}.attn.v_sconv",              # inkling2
        ),

        MODEL_TENSOR.ATTN_K_CONV_PROJ: (
            "model.layers.{bid}.self_attn.k_sconv.weight_proj",  # inkling2
            "model.layers.{bid}.attn.k_sconv.weight_proj",       # inkling2
        ),

        MODEL_TENSOR.ATTN_V_CONV_PROJ: (
            "model.layers.{bid}.self_attn.v_sconv.weight_proj",  # inkling2
            "model.layers.{bid}.attn.v_sconv.weight_proj",       # inkling2
        ),

        MODEL_TENSOR.ATTN_POST_CONV: (
            "model.layers.{bid}.post_attention_convolution.conv1d",  # inkling2
            "model.layers.{bid}.attn_sconv",                         # inkling2
        ),

        MODEL_TENSOR.ATTN_RES_QUERY: (
            "model.layers.{bid}.attention_input.query",  # inkling2
        ),

        MODEL_TENSOR.LOOP_Q_CTRL_DOWN: (
            "model.layers.{bid}.q_controller.down_proj",       # inkling2_loop
            "model.layers.{bid}.controllers.attn.down_weight",  # inkling2_loop
        ),

        MODEL_TENSOR.LOOP_Q_CTRL_GAIN: (
            "model.layers.{bid}.q_controller.gain_proj",       # inkling2_loop
            "model.layers.{bid}.controllers.attn.gain_weight",  # inkling2_loop
        ),

        MODEL_TENSOR.LOOP_Q_CTRL_FORGET: (
            "model.layers.{bid}.q_controller.forget_proj",       # inkling2_loop
            "model.layers.{bid}.controllers.attn.forget_weight",  # inkling2_loop
        ),

        MODEL_TENSOR.LOOP_K_CTRL_DOWN: (
            "model.layers.{bid}.k_controller.down_proj",    # inkling2_loop
            "model.layers.{bid}.controllers.k.down_weight",  # inkling2_loop
        ),

        MODEL_TENSOR.LOOP_K_CTRL_GAIN: (
            "model.layers.{bid}.k_controller.gain_proj",    # inkling2_loop
            "model.layers.{bid}.controllers.k.gain_weight",  # inkling2_loop
        ),

        MODEL_TENSOR.LOOP_K_CTRL_FORGET: (
            "model.layers.{bid}.k_controller.forget_proj",    # inkling2_loop
            "model.layers.{bid}.controllers.k.forget_weight",  # inkling2_loop
        ),

        MODEL_TENSOR.LOOP_V_CTRL_DOWN: (
            "model.layers.{bid}.v_controller.down_proj",    # inkling2_loop
            "model.layers.{bid}.controllers.v.down_weight",  # inkling2_loop
        ),

        MODEL_TENSOR.LOOP_V_CTRL_GAIN: (
            "model.layers.{bid}.v_controller.gain_proj",    # inkling2_loop
            "model.layers.{bid}.controllers.v.gain_weight",  # inkling2_loop
        ),

        MODEL_TENSOR.LOOP_V_CTRL_FORGET: (
            "model.layers.{bid}.v_controller.forget_proj",    # inkling2_loop
            "model.layers.{bid}.controllers.v.forget_weight",  # inkling2_loop
        ),

        MODEL_TENSOR.LOOP_FFN_CTRL_DOWN: (
            "model.layers.{bid}.mlp_controller.down_proj",    # inkling2_loop
            "model.layers.{bid}.controllers.mlp.down_weight",  # inkling2_loop
        ),

        MODEL_TENSOR.LOOP_FFN_CTRL_GAIN: (
            "model.layers.{bid}.mlp_controller.gain_proj",    # inkling2_loop
            "model.layers.{bid}.controllers.mlp.gain_weight",  # inkling2_loop
        ),

        MODEL_TENSOR.LOOP_FFN_CTRL_FORGET: (
            "model.layers.{bid}.mlp_controller.forget_proj",    # inkling2_loop
            "model.layers.{bid}.controllers.mlp.forget_weight",  # inkling2_loop
        ),

        # Feed-forward norm
        MODEL_TENSOR.FFN_NORM: (
            "layers.{bid}.moe_connection.norm",                              # metis16
            "model.lilicorr.layers.{bid}.mlp_norm",                          # lilicorr
            "model.lilicorr.feature_mlp.{bid}.norm",                         # lilicorr
            "gpt_neox.layers.{bid}.post_attention_layernorm",                # gptneox
            "transformer.h.{bid}.ln_2",                                      # gpt2 refact qwen jais exaone
            "h.{bid}.post_attention_layernorm",                              # bloom
            "transformer.blocks.{bid}.norm_2",                               # mpt
            "model.layers.{bid}.post_attention_layernorm",                   # llama-hf nemotron olmoe phimoe
            "layers.{bid}.ffn_norm",                                         # llama-pth
            "model.layers.{bid}.ln2",                                        # yi
            "h.{bid}.ln_2",                                                  # gpt2
            "model.layers.{bid}.ffn_norm",                                   # internlm2
            "transformer.decoder_layer.{bid}.rms_norm_2",                    # Grok
            "model.layers.{bid}.pre_moe_norm",                               # grok-2
            "encoder.layers.{bid}.post_attention_layernorm",                 # chatglm
            "transformer.layers.{bid}.ffn_norm",                             # openelm
            "model.layers.{bid}.pre_ff_layernorm",                           # jamba granite-hybrid
            "model.layers.{bid}.pre_moe_layernorm",                          # mini-jamba
            "model.layers.{bid}.post_attention_layernorm",                   # llama4
            "transformer_encoder.{bid}.ffn_norm",                            # neobert
            "model.layers.layers.{bid}.pre_mlp_norm",                        # plamo2
            "model.transformer.blocks.{bid}.ff_norm",                        # llada
            "layers.{bid}.post_attention_layernorm",                         # qwen3-embedding
            "model.layers.{bid}.feedforward_layernorm",                      # apertus
            "model.layers.{bid}.pre_mlp_layernorm",                          # kormo
            "layers.{bid}.mlp_norm",                                         # modern-bert
            "head.layers.{bid}.norm2",  # laya
            "model.layers.{bid}.mlp_norm",                                   # inkling2
            "transf_decoder._decoder.layers.{bid}.ffn_norm", # cohere-asr-v2
        ),

        # Pre feed-forward norm
        MODEL_TENSOR.FFN_PRE_NORM: (
            "model.layers.{bid}.pre_feedforward_layernorm", # gemma2
            "layers.{bid}.pre_feedforward_layernorm",       # embeddinggemma
            "model.layers.{bid}.pre_ff_layernorm.weight",
            "model.layers.{bid}.pre_mlp_layernorm",        # afmoe
            "model.layers.{bid}.pre_feedforward_norm",     # domynedge
        ),

        MODEL_TENSOR.FFN_PRE_NORM_2: (
            "model.layers.{bid}.pre_feedforward_layernorm_2", # gemma4
        ),

        # Post feed-forward norm
        MODEL_TENSOR.FFN_NORM_ADA_DOWN: (
            "model.layers.{bid}.ada_rms_norm.linear1", # voxtral realtime
        ),

        MODEL_TENSOR.FFN_NORM_ADA_UP: (
            "model.layers.{bid}.ada_rms_norm.linear2", # voxtral realtime
        ),

        MODEL_TENSOR.FFN_POST_NORM: (
            "model.layers.{bid}.post_feedforward_layernorm",  # gemma2 olmo2
            "layers.{bid}.post_feedforward_layernorm",        # embeddinggemma
            "model.layers.{bid}.post_mlp_layernorm",          # glm-4-0414
            "model.layers.{bid}.post_ffn_norm",               # bienenelfe1
            "model.layers.layers.{bid}.post_mlp_norm.weight", # plamo2
            "model.layers.{bid}.mlp.combine_output_norm",     # hy-v4-flash (MoE layers)
            "model.layers.{bid}.mlp.post_fc2_norm",           # hy-v4-flash (dense layers)
            "model.layers.{bid}.feed_forward.up_proj",
            "model.layers.{bid}.post_moe_norm",               # grok-2
            "model.layers.{bid}.post_ffn_norm",               # lfm3
            "model.layers.{bid}.post_feedforward_norm",       # domynedge
        ),

        MODEL_TENSOR.FFN_POST_NORM_1: (
            "model.layers.{bid}.post_feedforward_layernorm_1", # gemma4
        ),

        MODEL_TENSOR.FFN_POST_NORM_2: (
            "model.layers.{bid}.post_feedforward_layernorm_2", # gemma4
        ),

        MODEL_TENSOR.FFN_GATE_INP: (
            "layers.{bid}.feed_forward.gate",                   # mixtral
            "model.layers.{bid}.block_sparse_moe.gate",         # mixtral phimoe
            "model.layers.{bid}.mlp.gate",                      # qwen2moe olmoe
            "transformer.decoder_layer.{bid}.router",           # Grok
            "transformer.blocks.{bid}.ffn.router.layer",        # dbrx
            "model.layers.{bid}.block_sparse_moe.router.layer", # granitemoe
            "model.layers.{bid}.block_sparse_moe.router",       # granite_swa
            "model.layers.{bid}.feed_forward.router",           # llama4 jamba
            "encoder.layers.{bid}.mlp.router.layer",            # nomic-bert-moe
            "model.layers.{bid}.mlp.router",                    # openai-moe
            "model.layers.{bid}.mlp.gate.wg",                   # hunyuan
            "model.layers.{bid}.block_sparse_moe.primary_router", # smallthinker
            "model.layers.{bid}.feed_forward.gate",               # lfm2moe
            "model.layers.{bid}.mlp.router.gate",               # afmoe
            "layers.{bid}.gate",                                # mistral-large
            "backbone.layers.{bid}.mixer.gate",                 # nemotron-h-moe
            "model.layers.{bid}.moe.gate",                      # step3.5
            "layers.{bid}.feed_forward.gate_kernel",            # ergo
            "model.layers.{bid}.router.proj",                   # gemma4
            "layers.{bid}.moe.expert_router",                   # metis16
        ),

        MODEL_TENSOR.FFN_GATE_INP_SHEXP: (
            "model.layers.{bid}.mlp.shared_expert_gate", # qwen2moe
        ),

        MODEL_TENSOR.FFN_EXP_PROBS_B: (
            "layers.{bid}.moe.selection_bias",                              # metis16
            "model.layers.{bid}.mlp.gate.e_score_correction",               # deepseek-v3 dots1
            "model.layers.{bid}.mlp.gate.e_score_correction_bias",          # muse-spark
            "model.layers.{bid}.mlp.moe_statics.e_score_correction",        # ernie4.5-moe
            "model.layers.{bid}.mlp.gate.expert_bias",                      # bailingmoe2
            "model.layers.{bid}.mlp.expert_bias",                           # afmoe
            "model.layers.{bid}.moe.router.expert_bias",                    # bienenelfe1
            "model.layers.{bid}.feed_forward.expert_bias",                  # lfm2moe
            "model.layers.{bid}.block_sparse_moe.e_score_correction",       # minimax-m2
            "backbone.layers.{bid}.mixer.gate.e_score_correction",          # nemotron-h-moe
            "model.layers.{bid}.mlp.e_score_correction",                    # exaone-moe
            "model.layers.{bid}.block_sparse_moe.gate.e_score_correction",  # kimi
            "model.layers.{bid}.moe.gate.e_score_correction",               # raon1_mini
            "model.layers.{bid}.moe.router_bias",                           # step3.5 expert selection bias
            "model.layers.{bid}.mlp.experts.e_score_correction",       # laguna
            "layers.{bid}.feed_forward.router_bias",  # ergo
        ),

        # Feed-forward up
        MODEL_TENSOR.FFN_UP: (
            "model.lilicorr.layers.{bid}.mlp.up_proj",                # lilicorr
            "model.lilicorr.feature_mlp.{bid}.up_proj",               # lilicorr
            "gpt_neox.layers.{bid}.mlp.dense_h_to_4h",                # gptneox
            "transformer.h.{bid}.mlp.c_fc",                           # gpt2 jais
            "transformer.blocks.{bid}.ffn.up_proj",                   # mpt
            "transformer.h.{bid}.mlp.dense_h_to_4h",                  # falcon
            "h.{bid}.mlp.dense_h_to_4h",                              # bloom
            "model.layers.{bid}.mlp.up_proj",                         # llama-hf refact nemotron olmo2
            "layers.{bid}.mlp.up_proj",                               # embeddinggemma
            "layers.{bid}.feed_forward.w3",                           # llama-pth
            "encoder.layer.{bid}.intermediate.dense",                 # bert
            "layers.{bid}.mlp.Wi",                                    # modern-bert
            "transformer.layer.{bid}.ffn.lin1",                       # distillbert
            "transformer.h.{bid}.mlp.fc_in",                          # gpt-j
            "transformer.h.{bid}.mlp.linear_3",                       # refact
            "model.layers.{bid}.mlp.dense_h_to_4h",                   # persimmon
            "transformer.h.{bid}.mlp.w1",                             # qwen
            "h.{bid}.mlp.c_fc",                                       # gpt2
            "transformer.h.{bid}.mlp.fc1",                            # phi2
            "model.layers.{bid}.mlp.fc1",                             # phi2
            "model.layers.{bid}.mlp.gate_up_proj",                    # phi3 glm-4-0414
            "model.layers.layers.{bid}.mlp.up_proj",                  # plamo
            "model.layers.layers.{bid}.mlp.gate_up_proj",             # plamo2
            "model.layers.{bid}.feed_forward.w3",                     # internlm2
            "encoder.layers.{bid}.mlp.fc11",                          # nomic-bert
            "encoder.layers.{bid}.mlp.fc1",                           # nomic-bert-moe
            "model.layers.{bid}.mlp.c_fc",                            # starcoder2
            "encoder.layer.{bid}.mlp.gated_layers_v",                 # jina-bert-v2 (split up/gate, no longer used)
            "encoder.layer.{bid}.mlp.gated_layers",                   # jina-bert-v2 (GEGLU)
            "encoder.layer.{bid}.mlp.up_gated_layer",                 # jina-v2-code (GEGLU)
            "model.layers.{bid}.residual_mlp.w3",                     # arctic
            "encoder.layers.{bid}.mlp.dense_h_to_4h",                 # chatglm
            "transformer.h.{bid}.mlp.c_fc_1",                         # exaone
            "model.layers.{bid}.feed_forward.up_proj",                # llama4 jamba granite-hybrid
            "model.layers.{bid}.feedforward.up_proj",                 # domynedge
            "transformer_encoder.{bid}.ffn.w12",                      # neobert
            "model.layers.{bid}.block_sparse_moe.up",                 # smallthinker
            "model.transformer.blocks.{bid}.up_proj",                 # llada
            "layers.{bid}.mlp.up_proj",                               # qwen3-embedding
            "backbone.layers.{bid}.mixer.up_proj",                    # nemotron-h
            "model.layers.{bid}.mlp.language_mlp.up_proj",            # cogvlm
            "model.blocks.{bid}.mlp.mlp_linear",                      # talkie
            "head.layers.{bid}.linear1",  # laya
            "layers.{bid}.feed_forward.up",  # ergo
            "transf_decoder._decoder.layers.{bid}.ffn.up_proj", # cohere-asr-v2
        ),

        MODEL_TENSOR.FFN_UP_EXP: (
            "layers.{bid}.feed_forward.experts.w3",                 # mixtral (merged)
            "transformer.decoder_layer.{bid}.moe.linear_v",         # Grok (merged)
            "transformer.blocks.{bid}.ffn.experts.mlp.v1",          # dbrx
            "model.layers.{bid}.mlp.experts.up_proj",               # qwen2moe olmoe (merged) ernie4.5-moe, nemotron-h-moe (merged)
            "model.layers.{bid}.block_sparse_moe.experts.w3",       # phimoe (merged)
            "model.layers.{bid}.feed_forward.experts.up_proj",      # llama4
            "encoder.layers.{bid}.mlp.experts.mlp.w1",              # nomic-bert-moe
            "model.layers.{bid}.block_sparse_moe.experts.up", # smallthinker
            "model.layers.{bid}.moe.up_proj",                       # step3.5
            "layers.{bid}.feed_forward.up_proj",  # ergo
        ),

        MODEL_TENSOR.FFN_UP_SHEXP: (
            "layers.{bid}.moe.shared_expert.up",                     # metis16
            "model.layers.{bid}.mlp.shared_expert.up_proj",          # qwen2moe
            "model.layers.{bid}.mlp.shared_experts.up_proj",         # deepseek deepseek2
            "model.layers.{bid}.feed_forward.shared_expert.up_proj", # llama4
            "model.layers.{bid}.feed_forward.down_proj",
            "model.layers.{bid}.mlp.shared_mlp.up_proj",             # hunyuan
            "layers.{bid}.shared_experts.w3",                        # mistral-large
            "backbone.layers.{bid}.mixer.shared_experts.up_proj",    # nemotron-h-moe
            "model.layers.{bid}.block_sparse_moe.shared_experts.up_proj", # kimi
            "model.layers.{bid}.moe.shared_experts.up_proj",              # raon1_mini
            "model.layers.{bid}.share_expert.up_proj",               # step3.5
            "layers.{bid}.feed_forward.shared_up_proj",  # ergo
        ),

        MODEL_TENSOR.FFN_UP_CHEXP: (
            "model.layers.{bid}.mlp.chunk_experts.up_proj",           # grovemoe
        ),

        # AWQ-activation gate
        MODEL_TENSOR.FFN_ACT: (
            "transformer.blocks.{bid}.ffn.act",  # mpt
        ),

        # Feed-forward gate
        MODEL_TENSOR.FFN_GATE: (
            "model.layers.{bid}.mlp.gate_proj",               # llama-hf refact olmo2
            "layers.{bid}.mlp.gate_proj",                     # embeddinggemma
            "layers.{bid}.feed_forward.w1",                   # llama-pth
            "transformer.h.{bid}.mlp.w2",                     # qwen
            "transformer.h.{bid}.mlp.c_fc2",                  # jais
            "model.layers.layers.{bid}.mlp.gate_proj",        # plamo
            "model.layers.{bid}.feed_forward.w1",             # internlm2
            "encoder.layers.{bid}.mlp.fc12",                  # nomic-bert
            "encoder.layer.{bid}.mlp.gated_layers_w",         # jina-bert-v2 (split up/gate, no longer used)
            "transformer.h.{bid}.mlp.linear_1",               # refact
            "model.layers.{bid}.residual_mlp.w1",             # arctic
            "transformer.h.{bid}.mlp.c_fc_0",                 # exaone
            "model.layers.{bid}.feed_forward.gate_proj",      # llama4 jamba granite-hybrid
            "model.transformer.blocks.{bid}.ff_proj",         # llada
            "layers.{bid}.mlp.gate_proj",                     # qwen3-embedding
            "model.layers.{bid}.mlp.language_mlp.gate_proj",  # cogvlm
            "model.blocks.{bid}.mlp.mlp_gate",                # talkie
            "model.layers.{bid}.feedforward.gate_proj",       # domynedge
            "transf_decoder._decoder.layers.{bid}.ffn.gate_proj", # cohere-asr-v2
        ),

        MODEL_TENSOR.FFN_GATE_EXP: (
            "layers.{bid}.feed_forward.experts.w1",                     # mixtral (merged)
            "transformer.decoder_layer.{bid}.moe.linear",               # Grok (merged)
            "transformer.blocks.{bid}.ffn.experts.mlp.w1",              # dbrx
            "model.layers.{bid}.mlp.experts.gate_proj",                 # qwen2moe olmoe (merged) ernie4.5-moe
            "model.layers.{bid}.block_sparse_moe.experts.w1",           # phimoe (merged)
            "model.layers.{bid}.feed_forward.experts.gate_proj",        # llama4
            "model.layers.{bid}.block_sparse_moe.experts.gate",         # smallthinker
            "model.layers.{bid}.moe.gate_proj",                         # step3.5
        ),

        MODEL_TENSOR.FFN_GATE_SHEXP: (
            "layers.{bid}.moe.shared_expert.gate",                     # metis16
            "model.layers.{bid}.mlp.shared_expert.gate_proj",          # qwen2moe
            "model.layers.{bid}.mlp.shared_experts.gate_proj",         # deepseek deepseek2
            "model.layers.{bid}.feed_forward.shared_expert.gate_proj", # llama4
            "model.layers.{bid}.mlp.shared_mlp.gate_proj",             # hunyuan
            "layers.{bid}.shared_experts.w1",                          # mistral-large
            "model.layers.{bid}.block_sparse_moe.shared_experts.gate_proj", # kimi
            "model.layers.{bid}.moe.shared_experts.gate_proj",              # raon1_mini
            "model.layers.{bid}.share_expert.gate_proj",               # step3.5
        ),

        MODEL_TENSOR.FFN_GATE_CHEXP: (
            "model.layers.{bid}.mlp.chunk_experts.gate_proj",           # grovemoe
        ),

        MODEL_TENSOR.FFN_GATE_UP_EXP: (
            "model.layers.{bid}.mlp.experts.gate_up_proj",
            "model.layers.{bid}.experts.gate_up_proj", # gemma4
            "layers.{bid}.moe.local_experts.gate_up",  # metis16
        ),

        MODEL_TENSOR.MOE_LATENT_DOWN: (
            "backbone.layers.{bid}.mixer.fc1_latent_proj",                 # nemotron 3 super
            "model.layers.{bid}.mlp.pre_expert_proj",                      # muse-spark
            "layers.{bid}.moe.latent_down",                                # metis16
        ),

        MODEL_TENSOR.MOE_LATENT_UP: (
            "backbone.layers.{bid}.mixer.fc2_latent_proj",                 # nemotron 3 super
            "model.layers.{bid}.mlp.post_expert_proj",                     # muse-spark
            "layers.{bid}.moe.latent_up",                                  # metis16
        ),

        MODEL_TENSOR.FFN_POST_CONV: (
            "model.layers.{bid}.post_mlp_convolution.conv1d",  # inkling2
            "model.layers.{bid}.mlp_sconv",                    # inkling2
        ),

        MODEL_TENSOR.FFN_RES_QUERY: (
            "model.layers.{bid}.mlp_input.query",  # inkling2
            "model.attn_res.mlp_queries.{bid}",    # inkling2
        ),

        MODEL_TENSOR.STREAM_EMBD: (
            "stream_embeddings",  # metis16
        ),
        MODEL_TENSOR.DEPTH_MEM_STATE_WRITE: (
            "depth_memory.state_write",  # metis16
        ),
        MODEL_TENSOR.DEPTH_MEM_META_WRITE: (
            "depth_memory.metadata_write",  # metis16
        ),
        MODEL_TENSOR.DEPTH_MEM_QUERY: (
            "depth_memory.query",  # metis16
        ),
        MODEL_TENSOR.DEPTH_MEM_KEY: (
            "depth_memory.key",  # metis16
        ),
        MODEL_TENSOR.DEPTH_MEM_VALUE: (
            "depth_memory.value",  # metis16
        ),
        MODEL_TENSOR.DEPTH_MEM_OUT: (
            "depth_memory.output",  # metis16
        ),
        MODEL_TENSOR.DEPTH_MEM_ROUTE_STATE: (
            "depth_memory.route_state",  # metis16
        ),
        MODEL_TENSOR.DEPTH_MEM_ROUTE_RETR: (
            "depth_memory.route_retr",  # metis16
        ),
        MODEL_TENSOR.DEPTH_MEM_ROUTE_DIFF: (
            "depth_memory.route_diff",  # metis16
        ),
        MODEL_TENSOR.DEPTH_MEM_ROUTE_HIST: (
            "depth_memory.route_hist",  # metis16
        ),
        MODEL_TENSOR.DEPTH_MEM_ROUTE: (
            "depth_memory.route_projection",  # metis16
        ),
        MODEL_TENSOR.DEPTH_MEM_STREAM_GATE: (
            "depth_memory.stream_gate",  # metis16
        ),
        MODEL_TENSOR.CONT_HIDDEN_STATE: (
            "continuation.hidden_state",  # metis16
        ),
        MODEL_TENSOR.CONT_HIDDEN_RETR: (
            "continuation.hidden_retr",  # metis16
        ),
        MODEL_TENSOR.CONT_HIDDEN_DIFF: (
            "continuation.hidden_diff",  # metis16
        ),
        MODEL_TENSOR.CONT_HIDDEN_ROUTE: (
            "continuation.hidden_route",  # metis16
        ),
        MODEL_TENSOR.CONT_HIDDEN: (
            "continuation.hidden",  # metis16
        ),
        MODEL_TENSOR.CONT_OUTPUT: (
            "continuation.output",  # metis16
        ),
        MODEL_TENSOR.ATTN_PASS_LORA_DOWN: (
            "layers.{bid}.mixer.pass_lora_down",  # metis16
        ),
        MODEL_TENSOR.ATTN_PASS_LORA_UP: (
            "layers.{bid}.mixer.pass_lora_up",  # metis16
        ),
        MODEL_TENSOR.ATTN_PASS_GATE: (
            "layers.{bid}.mixer.pass_gates",  # metis16
        ),
        MODEL_TENSOR.FFN_EXP_EMBD: (
            "layers.{bid}.moe.expert_embeddings",  # metis16
        ),




        MODEL_TENSOR.FFN_PRE_EXP_NORM: (
            "model.layers.{bid}.mlp.pre_expert_norm",                      # muse-spark
        ),

        MODEL_TENSOR.FFN_POST_EXP_NORM: (
            "model.layers.{bid}.mlp.experts.post_expert_norm",             # muse-spark
            "layers.{bid}.feed_forward.expert_output_norm",                # ergo
        ),

        MODEL_TENSOR.FFN_POST_SHEXP_NORM: (
            "layers.{bid}.feed_forward.shared_expert_output_norm",         # ergo
        ),

        # Feed-forward down
        MODEL_TENSOR.FFN_DOWN: (
            "model.lilicorr.layers.{bid}.mlp.down_proj",              # lilicorr
            "model.lilicorr.feature_mlp.{bid}.down_proj",             # lilicorr
            "gpt_neox.layers.{bid}.mlp.dense_4h_to_h",                # gptneox
            "transformer.h.{bid}.mlp.c_proj",                         # gpt2 refact qwen jais
            "transformer.blocks.{bid}.ffn.down_proj",                 # mpt
            "transformer.h.{bid}.mlp.dense_4h_to_h",                  # falcon
            "h.{bid}.mlp.dense_4h_to_h",                              # bloom
            "model.layers.{bid}.mlp.down_proj",                       # llama-hf nemotron olmo2
            "layers.{bid}.mlp.down_proj",                             # embeddinggemma
            "layers.{bid}.feed_forward.w2",                           # llama-pth
            "encoder.layer.{bid}.output.dense",                       # bert
            "layers.{bid}.mlp.Wo",                                    # modern-bert
            "transformer.layer.{bid}.ffn.lin2",                       # distillbert
            "transformer.h.{bid}.mlp.fc_out",                         # gpt-j
            "model.layers.{bid}.mlp.dense_4h_to_h",                   # persimmon
            "h.{bid}.mlp.c_proj",                                     # gpt2
            "transformer.h.{bid}.mlp.fc2",                            # phi2
            "model.layers.{bid}.mlp.fc2",                             # phi2
            "model.layers.layers.{bid}.mlp.down_proj",                # plamo
            "model.layers.{bid}.feed_forward.w2",                     # internlm2
            "encoder.layers.{bid}.mlp.fc2",                           # nomic-bert
            "model.layers.{bid}.mlp.c_proj",                          # starcoder2
            "encoder.layer.{bid}.mlp.wo",                             # jina-bert-v2
            "transformer.layers.{bid}.ffn.proj_2",                    # openelm
            "model.layers.{bid}.residual_mlp.w2",                     # arctic
            "encoder.layer.{bid}.mlp.down_layer",                     # jina-bert-v2
            "encoder.layers.{bid}.mlp.dense_4h_to_h",                 # chatglm
            "model.layers.h.{bid}.mlp.c_proj",                        # exaone
            "model.layers.{bid}.feed_forward.down_proj",              # llama4 jamba granite-hybrid
            "model.layers.{bid}.feedforward.down_proj",               # domynedge
            "transformer_encoder.{bid}.ffn.w3",                       # neobert
            "model.layers.{bid}.block_sparse_moe.down",               # smallthinker
            "model.transformer.blocks.{bid}.ff_out",                  # llada
            "layers.{bid}.mlp.down_proj",                             # qwen3-embedding
            "backbone.layers.{bid}.mixer.down_proj",                  # nemotron-h
            "model.layers.{bid}.mlp.language_mlp.down_proj",          # cogvlm
            "model.blocks.{bid}.mlp.mlp_resid",                       # talkie
            "head.layers.{bid}.linear2",  # laya
            "layers.{bid}.feed_forward.down",  # ergo
            "transf_decoder._decoder.layers.{bid}.ffn.down_proj", # cohere-asr-v2
        ),

        MODEL_TENSOR.FFN_DOWN_EXP: (
            "layers.{bid}.feed_forward.experts.w2",                 # mixtral (merged)
            "transformer.decoder_layer.{bid}.moe.linear_1",         # Grok (merged)
            "transformer.blocks.{bid}.ffn.experts.mlp.w2",          # dbrx
            "model.layers.{bid}.mlp.experts.down_proj",             # qwen2moe olmoe (merged) ernie4.5-moe nemotron-h-moe (merged)
            "model.layers.{bid}.block_sparse_moe.output_linear",    # granitemoe
            "model.layers.{bid}.block_sparse_moe.experts.w2",       # phimoe (merged)
            "model.layers.{bid}.feed_forward.experts.down_proj",    # llama4
            "encoder.layers.{bid}.mlp.experts.mlp.w2",              # nomic-bert-moe
            "model.layers.{bid}.block_sparse_moe.experts.down",     # smallthinker
            "model.layers.{bid}.moe.down_proj",                     # step3.5
            "model.layers.{bid}.experts.down_proj",                 # gemma4
            "layers.{bid}.moe.local_experts.down",                  # metis16
            "layers.{bid}.feed_forward.down_proj",  # ergo
        ),

        MODEL_TENSOR.FFN_DOWN_SHEXP: (
            "model.layers.{bid}.mlp.shared_expert.down_proj",          # qwen2moe
            "model.layers.{bid}.mlp.shared_experts.down_proj",         # deepseek deepseek2
            "model.layers.{bid}.feed_forward.shared_expert.down_proj", # llama4
            "model.layers.{bid}.shared_mlp.output_linear",             # granitemoe
            "model.layers.{bid}.mlp.shared_mlp.down_proj",             # hunyuan
            "layers.{bid}.shared_experts.w2",                          # mistral-large
            "backbone.layers.{bid}.mixer.shared_experts.down_proj",    # nemotron-h-moe
            "model.layers.{bid}.block_sparse_moe.shared_experts.down_proj", # kimi
            "model.layers.{bid}.moe.shared_experts.down_proj",              # raon1_mini
            "model.layers.{bid}.share_expert.down_proj",               # step3.5
            "layers.{bid}.moe.shared_expert.down",                     # metis16
            "layers.{bid}.feed_forward.shared_down_proj",  # ergo
        ),

        MODEL_TENSOR.FFN_DOWN_CHEXP: (
            "model.layers.{bid}.mlp.chunk_experts.down_proj",           # grovemoe
        ),

        MODEL_TENSOR.ATTN_Q_NORM: (
            "encoder.layers.{bid}.self_attention.q_layernorm",
            "model.layers.{bid}.self_attn.q_layernorm",                       # persimmon
            "model.layers.{bid}.self_attn.query_layernorm",                   # hunyuan
            "model.layers.{bid}.attention.query_layernorm",                   # bailingmoe2
            "model.layers.{bid}.self_attn.q_norm",                            # cohere olmoe chameleon olmo2
            "layers.{bid}.self_attn.q_norm",                                  # embeddinggemma
            "transformer.blocks.{bid}.attn.q_ln",                             # sea-lion
            "encoder.layer.{bid}.attention.self.layer_norm_q",                # jina-bert-v2
            "transformer.layers.{bid}.attn.q_norm",                           # openelm
            "model.layers.layers.{bid}.mixer.q",                              # plamo2
            "model.layers.layers.{bid}.mixer.q_norm",                         # plamo3
            "layers.{bid}.self_attn.q_norm",                                  # qwen3-embedding
            "model.layers.{bid}.attention.query_layernorm",                   # apertus
            "model.blocks.{bid}.attn.head_gain.head_g",                       # talkie
            "layers.{bid}.attention.q_norm",  # ergo
            "transf_decoder._decoder.layers.{bid}.self_attention.q_norm", # cohere-asr-v2
        ),

        MODEL_TENSOR.ATTN_K_NORM: (
            "encoder.layers.{bid}.self_attention.k_layernorm",
            "model.layers.{bid}.self_attn.k_layernorm",                       # persimmon
            "model.layers.{bid}.self_attn.key_layernorm",                     # hunyuan
            "model.layers.{bid}.attention.key_layernorm",                     # bailingmoe2
            "model.layers.{bid}.self_attn.k_norm",                            # cohere olmoe chameleon olmo2
            "layers.{bid}.self_attn.k_norm",                                  # embeddinggemma
            "transformer.blocks.{bid}.attn.k_ln",                             # sea-lion
            "encoder.layer.{bid}.attention.self.layer_norm_k",                # jina-bert-v2
            "transformer.layers.{bid}.attn.k_norm",                           # openelm
            "model.layers.layers.{bid}.mixer.k",                              # plamo2
            "model.layers.layers.{bid}.mixer.k_norm",                         # plamo3
            "layers.{bid}.self_attn.k_norm",                                  # qwen3-embedding
            "model.layers.{bid}.self_attn.k_rope_only_layernorm",             # dots3note
            "model.layers.{bid}.attention.key_layernorm",                     # apertus
            "model.layers.{bid}.attention.k_norm",                            # domynedge
            "layers.{bid}.attention.k_norm",  # ergo
            "transf_decoder._decoder.layers.{bid}.self_attention.k_norm", # cohere-asr-v2
        ),

        MODEL_TENSOR.ROPE_FREQS: (
            "encoder.layers.{bid}.self_attention.rotary_emb.inv_freq",  # persimmon
        ),

        MODEL_TENSOR.LAYER_OUT_NORM: (
            "encoder.layer.{bid}.output.LayerNorm",         # bert
            "transformer.layer.{bid}.output_layer_norm",    # distillbert
            "encoder.layers.{bid}.norm2",                   # nomic-bert
            "transformer.decoder_layer.{bid}.rms_norm_3",   # Grok
            "encoder.layer.{bid}.mlp.layernorm",            # jina-bert-v2
            "encoder.layer.{bid}.layer_norm_2",             # jina-v2-code
            "model.layers.{bid}.final_layernorm",           # bailingmoe2
        ),

        MODEL_TENSOR.LAYER_OUT_SCALE: (
            "model.layers.{bid}.layer_scalar", # gemma4
            "layers.{bid}.layer_scalar", # embeddinggemma2
            "model.blocks.{bid}.embed_skip.a_g", # talkie
        ),

        MODEL_TENSOR.PER_LAYER_TOKEN_EMBD: (
            "model.embed_tokens_per_layer",  # gemma3n
        ),

        MODEL_TENSOR.PER_LAYER_MODEL_PROJ: (
            "model.per_layer_model_projection",  # gemma3n
            "ple.per_layer_model_projection",    # embeddinggemma2
        ),

        MODEL_TENSOR.PER_LAYER_PROJ_NORM: (
            "model.per_layer_projection_norm",  # gemma3n
            "ple.per_layer_projection_norm",    # embeddinggemma2
        ),

        MODEL_TENSOR.ALTUP_PROJ: (
            "model.altup_projections",  # gemma3n
        ),

        MODEL_TENSOR.ALTUP_UNEMBD_PROJ: (
            "model.altup_unembed_projections",  # gemma3n
        ),

        MODEL_TENSOR.PER_LAYER_INP_GATE: (
            "model.layers.{bid}.per_layer_input_gate",  # gemma3n
            "layers.{bid}.ple_block.per_layer_input_gate",  # embeddinggemma2
        ),

        MODEL_TENSOR.PER_LAYER_PROJ: (
            "model.layers.{bid}.per_layer_projection",  # gemma3n
            "layers.{bid}.ple_block.per_layer_projection",  # embeddinggemma2
        ),

        MODEL_TENSOR.PER_LAYER_POST_NORM: (
            "model.layers.{bid}.post_per_layer_input_norm",  # gemma3n
            "layers.{bid}.ple_block.post_per_layer_input_norm",  # embeddinggemma2
        ),

        MODEL_TENSOR.ALTUP_CORRECT_COEF: (
            "model.layers.{bid}.altup.correction_coefs",  # gemma3n
        ),

        MODEL_TENSOR.ALTUP_CORRECT_SCALE: (
            "model.layers.{bid}.altup.correct_output_scale",  # gemma3n
        ),

        MODEL_TENSOR.ALTUP_PREDICT_COEF: (
            "model.layers.{bid}.altup.prediction_coefs",  # gemma3n
        ),

        MODEL_TENSOR.ALTUP_ROUTER: (
            "model.layers.{bid}.altup.modality_router",  # gemma3n
        ),

        MODEL_TENSOR.ALTUP_ROUTER_NORM: (
            "model.layers.{bid}.altup.router_norm",  # gemma3n
        ),

        MODEL_TENSOR.LAUREL_L: (
            "model.layers.{bid}.laurel.linear_left",  # gemma3n
        ),

        MODEL_TENSOR.LAUREL_R: (
            "model.layers.{bid}.laurel.linear_right",  # gemma3n
        ),

        MODEL_TENSOR.LAUREL_POST_NORM: (
            "model.layers.{bid}.laurel.post_laurel_norm",  # gemma3n
        ),

        MODEL_TENSOR.SSM_IN: (
            "model.layers.{bid}.in_proj",                   # mamba-hf
            "backbone.layers.{bid}.mixer.in_proj",          # mamba
            "model.layers.{bid}.mamba.in_proj",             # jamba falcon-h1 granite-hybrid
            "model.layers.layers.{bid}.mixer.in_proj",      # plamo2
            "model.layers.{bid}.linear_attn.in_proj_qkvz",  # qwen3next
            "layers.{bid}.mixer.impl.mixer.in_proj",        # metis16
        ),

        MODEL_TENSOR.SSM_CONV1D: (
            "model.layers.{bid}.conv1d",               # mamba-hf
            "backbone.layers.{bid}.mixer.conv1d",      # mamba
            "model.layers.{bid}.mamba.conv1d",         # jamba falcon-h1 granite-hybrid
            "model.layers.layers.{bid}.mixer.conv1d",  # plamo2
            "model.layers.{bid}.linear_attn.conv1d",   # qwen3next
            "layers.{bid}.linear_attn.conv1d",         # qwen3.5 text
            "layers.{bid}.mixer.impl.mixer.conv1d",    # metis16
        ),

        MODEL_TENSOR.SSM_X: (
            "model.layers.{bid}.x_proj",                  # mamba-hf
            "backbone.layers.{bid}.mixer.x_proj",         # mamba
            "model.layers.{bid}.mamba.x_proj",            # jamba
            "model.layers.layers.{bid}.mixer.bcdt_proj",  # plamo2
        ),

        MODEL_TENSOR.SSM_DT: (
            "layers.{bid}.mixer.impl.mixer.dt_bias",    # metis16
            "model.layers.{bid}.dt_proj",               # mamba-hf
            "backbone.layers.{bid}.mixer.dt_proj",      # mamba
            "model.layers.{bid}.mamba.dt_proj",         # jamba falcon-h1 granite-hybrid
            "model.layers.layers.{bid}.mixer.dt_proj",  # plamo2
            "model.layers.{bid}.linear_attn.dt_proj",   # qwen3next
            "layers.{bid}.linear_attn.dt_proj",         # qwen3.5 text
            "backbone.layers.{bid}.mixer.dt",           # nemotron-h-moe
            "model.layers.{bid}.self_attn.dt_proj",     # kimi
            "model.layers.{bid}.attention.dt_proj",     # bailingmoe3
        ),

        MODEL_TENSOR.SSM_DT_NORM: (
            "model.layers.layers.{bid}.mixer.dt_norm.weight",  # plamo2
            "model.layers.{bid}.mamba.dt_layernorm",  # jamba
        ),

        MODEL_TENSOR.SSM_A: (
            "layers.{bid}.mixer.impl.mixer.A_log",    # metis16
            "model.layers.{bid}.A_log",               # mamba-hf
            "backbone.layers.{bid}.mixer.A_log",      # mamba
            "model.layers.{bid}.mamba.A_log",         # jamba falcon-h1 granite-hybrid
            "model.layers.layers.{bid}.mixer.A_log",  # plamo2
            "model.layers.{bid}.linear_attn.A_log",   # qwen3next
            "layers.{bid}.linear_attn.A_log",         # qwen3.5 text
            "model.layers.{bid}.self_attn.A_log",     # kimi
            "model.layers.{bid}.attention.A_log",     # bailingmoe3
        ),

        MODEL_TENSOR.SSM_B_NORM: (
            "model.layers.{bid}.mamba.b_layernorm",           # jamba
            "model.layers.{bid}.mamba.B_layernorm",           # mini-jamba
            "model.layers.layers.{bid}.mixer.B_norm.weight",  # plamo2
        ),

        MODEL_TENSOR.SSM_C_NORM: (
            "model.layers.{bid}.mamba.c_layernorm",           # jamba
            "model.layers.{bid}.mamba.C_layernorm",           # mini-jamba
            "model.layers.layers.{bid}.mixer.C_norm.weight",  # plamo2
        ),

        MODEL_TENSOR.SSM_D: (
            "layers.{bid}.mixer.impl.mixer.D",    # metis16
            "model.layers.{bid}.D",               # mamba-hf
            "backbone.layers.{bid}.mixer.D",      # mamba
            "model.layers.{bid}.mamba.D",         # jamba falcon-h1 granite-hybrid
            "model.layers.layers.{bid}.mixer.D",  # plamo2
        ),

        MODEL_TENSOR.SSM_NORM: (
            "layers.{bid}.mixer.impl.mixer.norm",   # metis16
            "model.layers.{bid}.mamba.norm",        # falcon-h1 granite-hybrid
            "model.layers.{bid}.linear_attn.norm",  # qwen3next
            "layers.{bid}.linear_attn.norm",        # qwen3.5 text
            "backbone.layers.{bid}.mixer.norm",     # mamba2
            "model.layers.{bid}.self_attn.o_norm",  # kimi
            "model.layers.{bid}.attention.o_norm",  # bailingmoe3
        ),

        MODEL_TENSOR.SSM_OUT: (
            "model.layers.{bid}.out_proj",               # mamba-hf
            "backbone.layers.{bid}.mixer.out_proj",      # mamba
            "model.layers.{bid}.mamba.out_proj",         # jamba falcon-h1 granite-hybrid
            "model.layers.{bid}.linear_attn.out_proj",   # qwen3next
            "layers.{bid}.linear_attn.out_proj",         # qwen3.5 text
            "model.layers.layers.{bid}.mixer.out_proj",  # plamo2
            "layers.{bid}.mixer.impl.mixer.out_proj",    # metis16
        ),

        MODEL_TENSOR.SSM_ALPHA: (
            "model.layers.{bid}.linear_attn.in_proj_a",  # qwen3.5
            "layers.{bid}.linear_attn.in_proj_a",        # qwen3.5 text
        ),

        MODEL_TENSOR.SSM_BETA_ALPHA: (
            "model.layers.{bid}.linear_attn.in_proj_ba",  # qwen3next
        ),

        # Kimi Linear KDA (using SSM_ prefix for consistency)
        MODEL_TENSOR.SSM_CONV1D_Q: (
            "model.layers.{bid}.self_attn.q_conv1d",
            "model.layers.{bid}.attention.q_conv1d",
        ),
        MODEL_TENSOR.SSM_CONV1D_K: (
            "model.layers.{bid}.self_attn.k_conv1d",
            "model.layers.{bid}.attention.k_conv1d",
        ),
        MODEL_TENSOR.SSM_CONV1D_V: (
            "model.layers.{bid}.self_attn.v_conv1d",
            "model.layers.{bid}.attention.v_conv1d",
        ),
        MODEL_TENSOR.SSM_F_A: (
            "model.layers.{bid}.self_attn.f_a_proj",
        ),
        MODEL_TENSOR.SSM_F_B: (
            "model.layers.{bid}.self_attn.f_b_proj",
        ),
        MODEL_TENSOR.SSM_BETA: (
            "model.layers.{bid}.linear_attn.in_proj_b",  # qwen3.5
            "layers.{bid}.linear_attn.in_proj_b",        # qwen3.5 text
            "model.layers.{bid}.self_attn.b_proj",       # Kimi Linear
            "model.layers.{bid}.attention.b_proj",       # bailingmoe3
        ),
        # Raon-1 mini RDA: per-head write-gate offset
        MODEL_TENSOR.SSM_RDA: (
            "model.layers.{bid}.self_attn.rda_w_proj",
        ),
        # Kimi K3 latent MoE: routed experts operate in a down-projected space
        MODEL_TENSOR.FFN_ROUTED_DOWN: (
            "model.layers.{bid}.block_sparse_moe.routed_expert_down_proj",
            "model.layers.{bid}.mlp.routed_expert_down_proj",  # hy-v4-flash
        ),

        MODEL_TENSOR.FFN_ROUTED_UP: (
            "model.layers.{bid}.block_sparse_moe.routed_expert_up_proj",
            "model.layers.{bid}.mlp.routed_expert_up_proj",  # hy-v4-flash
        ),

        MODEL_TENSOR.FFN_ROUTED_NORM: (
            "model.layers.{bid}.block_sparse_moe.routed_expert_norm",
        ),

        MODEL_TENSOR.SSM_G_A: (
            "model.layers.{bid}.self_attn.g_a_proj",
        ),
        MODEL_TENSOR.SSM_G_B: (
            "model.layers.{bid}.self_attn.g_b_proj",
        ),
        MODEL_TENSOR.TIME_MIX_W0: (
            "model.layers.{bid}.attention.w0",            # rwkv7
        ),

        MODEL_TENSOR.TIME_MIX_W1: (
            "rwkv.blocks.{bid}.attention.time_maa_w1",    # rwkv6
            "model.layers.{bid}.self_attn.time_maa_w1",   # rwkv6qwen2
            "model.layers.{bid}.attention.w1",            # rwkv7
        ),

        MODEL_TENSOR.TIME_MIX_W2: (
            "rwkv.blocks.{bid}.attention.time_maa_w2",    # rwkv6
            "model.layers.{bid}.self_attn.time_maa_w2",   # rwkv6qwen2
            "model.layers.{bid}.attention.w2",            # rwkv7
        ),

        MODEL_TENSOR.TIME_MIX_A0: (
            "model.layers.{bid}.attention.a0",            # rwkv7
        ),

        MODEL_TENSOR.TIME_MIX_A1: (
            "model.layers.{bid}.attention.a1",            # rwkv7
        ),

        MODEL_TENSOR.TIME_MIX_A2: (
            "model.layers.{bid}.attention.a2",            # rwkv7
        ),

        MODEL_TENSOR.TIME_MIX_V0: (
            "model.layers.{bid}.attention.v0",            # rwkv7
        ),

        MODEL_TENSOR.TIME_MIX_V1: (
            "model.layers.{bid}.attention.v1",            # rwkv7
        ),

        MODEL_TENSOR.TIME_MIX_V2: (
            "model.layers.{bid}.attention.v2",            # rwkv7
        ),

        MODEL_TENSOR.TIME_MIX_G1: (
            "model.layers.{bid}.attention.g1",            # rwkv7
        ),

        MODEL_TENSOR.TIME_MIX_G2: (
            "model.layers.{bid}.attention.g2",            # rwkv7
        ),

        MODEL_TENSOR.TIME_MIX_K_K: (
            "model.layers.{bid}.attention.k_k",            # rwkv7
        ),

        MODEL_TENSOR.TIME_MIX_K_A: (
            "model.layers.{bid}.attention.k_a",            # rwkv7
        ),

        MODEL_TENSOR.TIME_MIX_R_K: (
            "model.layers.{bid}.attention.r_k",            # rwkv7
        ),

        MODEL_TENSOR.TIME_MIX_LERP_X: (
            "rwkv.blocks.{bid}.attention.time_maa_x",   # rwkv6
            "model.layers.{bid}.self_attn.time_maa_x",  # rwkv6qwen2
        ),

        MODEL_TENSOR.TIME_MIX_LERP_K: (
            "rwkv.blocks.{bid}.attention.time_maa_k",   # rwkv6
            "model.layers.{bid}.self_attn.time_maa_k",  # rwkv6qwen2
        ),

        MODEL_TENSOR.TIME_MIX_LERP_V: (
            "rwkv.blocks.{bid}.attention.time_maa_v",   # rwkv6
            "model.layers.{bid}.self_attn.time_maa_v",  # rwkv6qwen2
        ),

        MODEL_TENSOR.TIME_MIX_LERP_R: (
            "rwkv.blocks.{bid}.attention.time_maa_r",   # rwkv6
            "model.layers.{bid}.self_attn.time_maa_r",  # rwkv6qwen2
        ),

        MODEL_TENSOR.TIME_MIX_LERP_G: (
            "rwkv.blocks.{bid}.attention.time_maa_g",   # rwkv6
            "model.layers.{bid}.self_attn.time_maa_g",  # rwkv6qwen2
        ),

        MODEL_TENSOR.TIME_MIX_LERP_W: (
            "rwkv.blocks.{bid}.attention.time_maa_w",   # rwkv6
            "model.layers.{bid}.self_attn.time_maa_w",  # rwkv6qwen2
        ),

        MODEL_TENSOR.TIME_MIX_FIRST: (
            "rwkv.blocks.{bid}.attention.time_faaaa",   # rwkv6
        ),

        MODEL_TENSOR.TIME_MIX_DECAY: (
            "rwkv.blocks.{bid}.attention.time_decay",   # rwkv6
            "model.layers.{bid}.self_attn.time_decay",  # rwkv6qwen2
        ),

        MODEL_TENSOR.TIME_MIX_DECAY_W1: (
            "rwkv.blocks.{bid}.attention.time_decay_w1",  # rwkv6
            "model.layers.{bid}.self_attn.time_decay_w1", # rwkv6qwen2
        ),

        MODEL_TENSOR.TIME_MIX_DECAY_W2: (
            "rwkv.blocks.{bid}.attention.time_decay_w2",  # rwkv6
            "model.layers.{bid}.self_attn.time_decay_w2", # rwkv6qwen2
        ),

        MODEL_TENSOR.TIME_MIX_KEY: (
            "rwkv.blocks.{bid}.attention.key",     # rwkv6
            "model.layers.{bid}.self_attn.k_proj", # rwkv6qwen2
            "model.layers.{bid}.attention.key",    # rwkv7
            "model.layers.{bid}.attention.k_proj", # rwkv7
        ),

        MODEL_TENSOR.TIME_MIX_VALUE: (
            "rwkv.blocks.{bid}.attention.value",   # rwkv6
            "model.layers.{bid}.self_attn.v_proj", # rwkv6qwen2
            "model.layers.{bid}.attention.value",  # rwkv7
            "model.layers.{bid}.attention.v_proj", # rwkv7
        ),

        MODEL_TENSOR.TIME_MIX_RECEPTANCE: (
            "rwkv.blocks.{bid}.attention.receptance",  # rwkv6
            "model.layers.{bid}.self_attn.q_proj",     # rwkv6qwen2
            "model.layers.{bid}.attention.receptance", # rwkv7
            "model.layers.{bid}.attention.r_proj",     # rwkv7
        ),

        MODEL_TENSOR.TIME_MIX_GATE: (
            "rwkv.blocks.{bid}.attention.gate",        # rwkv6
            "model.layers.{bid}.self_attn.gate",       # rwkv6qwen2
        ),

        MODEL_TENSOR.TIME_MIX_LN: (
            "rwkv.blocks.{bid}.attention.ln_x", # rwkv6
            "model.layers.{bid}.attention.ln_x" # rwkv7
        ),

        MODEL_TENSOR.TIME_MIX_OUTPUT: (
            "rwkv.blocks.{bid}.attention.output",  # rwkv6
            "model.layers.{bid}.self_attn.o_proj", # rwkv6qwen2
            "model.layers.{bid}.attention.output", # rwkv7
            "model.layers.{bid}.attention.o_proj", # rwkv7
        ),

        MODEL_TENSOR.CHANNEL_MIX_LERP_K: (
            "rwkv.blocks.{bid}.feed_forward.time_maa_k", # rwkv6
            "model.layers.{bid}.feed_forward.x_k",       # rwkv7
        ),

        MODEL_TENSOR.CHANNEL_MIX_LERP_R: (
            "rwkv.blocks.{bid}.feed_forward.time_maa_r", # rwkv6
        ),

        MODEL_TENSOR.CHANNEL_MIX_KEY: (
            "rwkv.blocks.{bid}.feed_forward.key",  # rwkv6
            "model.layers.{bid}.feed_forward.key", # rwkv7
        ),

        MODEL_TENSOR.CHANNEL_MIX_RECEPTANCE: (
            "rwkv.blocks.{bid}.feed_forward.receptance", # rwkv6
        ),

        MODEL_TENSOR.CHANNEL_MIX_VALUE: (
            "rwkv.blocks.{bid}.feed_forward.value",  # rwkv6
            "model.layers.{bid}.feed_forward.value", # rwkv7
        ),

        MODEL_TENSOR.ATTN_Q_A: (
            "model.layers.{bid}.self_attn.q_a_proj", # deepseek2
            "model.layers.{bid}.attention.q_a_proj",  # bailingmoe3 (Ling-3.0-tiny)
            "layers.{bid}.attention.wq_a",           # mistral-large
        ),

        MODEL_TENSOR.ATTN_Q_B: (
            "model.layers.{bid}.self_attn.q_b_proj", # deepseek2
            "model.layers.{bid}.attention.q_b_proj",  # bailingmoe3 (Ling-3.0-tiny)
            "layers.{bid}.attention.wq_b",           # mistral-large
        ),

        MODEL_TENSOR.ATTN_KV_A_MQA: (
            "model.layers.{bid}.self_attn.kv_a_proj_with_mqa", # deepseek2
            "model.layers.{bid}.attention.kv_a_proj_with_mqa", # bailingmoe3
            "layers.{bid}.attention.wkv_a_with_mqa",           # mistral-large
        ),

        MODEL_TENSOR.ATTN_KV_B: (
            "model.layers.{bid}.self_attn.kv_b_proj", # deepseek2
            "model.layers.{bid}.attention.kv_b_proj", # bailingmoe3
        ),

        MODEL_TENSOR.ATTN_K_B: (
            "model.layers.{bid}.self_attn.k_b_proj",  # deepseek2
            "model.layers.{bid}.attention.k_b_proj",  # bailingmoe3
            "layers.{bid}.attention.k_b_proj",        # mistral-large
        ),

        MODEL_TENSOR.ATTN_V_B: (
            "model.layers.{bid}.self_attn.v_b_proj",  # deepseek2
            "model.layers.{bid}.attention.v_b_proj",  # bailingmoe3
            "layers.{bid}.attention.v_b_proj",        # mistral-large
        ),

        MODEL_TENSOR.ATTN_Q_A_NORM: (
            "model.layers.{bid}.self_attn.q_a_layernorm", # deepseek2
            "model.layers.{bid}.attention.q_a_layernorm", # bailingmoe3 (Ling-3.0-tiny)
            "layers.{bid}.attention.q_a_norm",            # mistral-large
        ),

        MODEL_TENSOR.ATTN_KV_A_NORM: (
            "model.layers.{bid}.self_attn.kv_a_layernorm", # deepseek2
            "model.layers.{bid}.attention.kv_a_layernorm", # bailingmoe3
            "layers.{bid}.attention.kv_a_norm",            # mistral-large
        ),

        MODEL_TENSOR.ATTN_SUB_NORM: (
            "model.layers.{bid}.self_attn.inner_attn_ln",  # bitnet
            "model.layers.{bid}.self_attn.attn_sub_norm",  # bitnet (microsoft)
        ),

        MODEL_TENSOR.FFN_SUB_NORM: (
            "model.layers.{bid}.mlp.ffn_layernorm",  # bitnet
            "model.layers.{bid}.mlp.ffn_sub_norm",  # bitnet (microsoft)
        ),

        MODEL_TENSOR.DEC_ATTN_NORM: (
            "decoder.block.{bid}.layer.0.layer_norm", # t5
            "joint_head.layers.{bid}.norm1",  # clef
        ),

        MODEL_TENSOR.DEC_ATTN_Q: (
            "decoder.block.{bid}.layer.0.SelfAttention.q", # t5
            "joint_head.layers.{bid}.self_attn.q",  # clef
        ),

        MODEL_TENSOR.DEC_ATTN_K: (
            "decoder.block.{bid}.layer.0.SelfAttention.k", # t5
            "joint_head.layers.{bid}.self_attn.k",  # clef
        ),

        MODEL_TENSOR.DEC_ATTN_V: (
            "decoder.block.{bid}.layer.0.SelfAttention.v", # t5
            "joint_head.layers.{bid}.self_attn.v",  # clef
        ),

        MODEL_TENSOR.DEC_ATTN_OUT: (
            "decoder.block.{bid}.layer.0.SelfAttention.o", # t5
            "joint_head.layers.{bid}.self_attn.out_proj",  # clef
        ),

        MODEL_TENSOR.DEC_ATTN_REL_B: (
            "decoder.block.{bid}.layer.0.SelfAttention.relative_attention_bias", # t5
        ),

        MODEL_TENSOR.DEC_CROSS_ATTN_NORM: (
            "decoder.block.{bid}.layer.1.layer_norm", # t5
            "joint_head.layers.{bid}.norm2",  # clef
            "joint_head.evidence_layers.{bid}.query_norm",  # clef
            "transf_decoder._decoder.layers.{bid}.cross_norm", # cohere-asr-v2
        ),

        MODEL_TENSOR.DEC_CROSS_ATTN_Q: (
            "decoder.block.{bid}.layer.1.EncDecAttention.q", # t5
            "joint_head.layers.{bid}.multihead_attn.q",  # clef
            "joint_head.evidence_layers.{bid}.attention.q",  # clef
            "transf_decoder._decoder.layers.{bid}.cross_attention.q_proj", # cohere-asr-v2
        ),

        MODEL_TENSOR.DEC_CROSS_ATTN_K: (
            "decoder.block.{bid}.layer.1.EncDecAttention.k", # t5
            "joint_head.layers.{bid}.multihead_attn.k",  # clef
            "joint_head.evidence_layers.{bid}.attention.k",  # clef
            "transf_decoder._decoder.layers.{bid}.cross_attention.k_proj", # cohere-asr-v2
        ),

        MODEL_TENSOR.DEC_CROSS_ATTN_V: (
            "decoder.block.{bid}.layer.1.EncDecAttention.v", # t5
            "joint_head.layers.{bid}.multihead_attn.v",  # clef
            "joint_head.evidence_layers.{bid}.attention.v",  # clef
            "transf_decoder._decoder.layers.{bid}.cross_attention.v_proj", # cohere-asr-v2
        ),

        MODEL_TENSOR.DEC_CROSS_ATTN_OUT: (
            "decoder.block.{bid}.layer.1.EncDecAttention.o", # t5
            "joint_head.layers.{bid}.multihead_attn.out_proj",  # clef
            "joint_head.evidence_layers.{bid}.attention.out_proj",  # clef
            "transf_decoder._decoder.layers.{bid}.cross_attention.o_proj", # cohere-asr-v2
        ),

        MODEL_TENSOR.DEC_CROSS_ATTN_REL_B: (
            "decoder.block.{bid}.layer.1.EncDecAttention.relative_attention_bias", # t5
        ),

        MODEL_TENSOR.DEC_CROSS_ATTN_Q_NORM: (
            "transf_decoder._decoder.layers.{bid}.cross_attention.q_norm", # cohere-asr-v2
        ),

        MODEL_TENSOR.DEC_CROSS_ATTN_K_NORM: (
            "transf_decoder._decoder.layers.{bid}.cross_attention.k_norm", # cohere-asr-v2
        ),

        MODEL_TENSOR.DEC_FFN_NORM: (
            "decoder.block.{bid}.layer.2.layer_norm", # t5
            "joint_head.layers.{bid}.norm3",  # clef
            "joint_head.evidence_layers.{bid}.feedforward_norm",  # clef
        ),

        MODEL_TENSOR.DEC_FFN_GATE: (
            "decoder.block.{bid}.layer.2.DenseReluDense.wi_0", # flan-t5
        ),

        MODEL_TENSOR.DEC_FFN_UP: (
            "decoder.block.{bid}.layer.2.DenseReluDense.wi",   # t5
            "decoder.block.{bid}.layer.2.DenseReluDense.wi_1", # flan-t5
            "joint_head.layers.{bid}.linear1",  # clef
            "joint_head.evidence_layers.{bid}.feedforward.0",  # clef
        ),

        MODEL_TENSOR.DEC_FFN_DOWN: (
            "decoder.block.{bid}.layer.2.DenseReluDense.wo", # t5
            "joint_head.layers.{bid}.linear2",  # clef
            "joint_head.evidence_layers.{bid}.feedforward.3",  # clef
        ),

        MODEL_TENSOR.DEC_OUTPUT_NORM: (
            "decoder.final_layer_norm", # t5
        ),

        MODEL_TENSOR.DEC_CROSS_ATTN_NORM_KV: (
            "joint_head.evidence_layers.{bid}.memory_norm",  # clef
        ),

        MODEL_TENSOR.DECISION_HIDDEN_NORM: (
            "joint_head.hidden_norm",  # clef
        ),

        MODEL_TENSOR.DECISION_PROJ_MEMORY: (
            "joint_head.memory_projection",  # clef
        ),

        MODEL_TENSOR.DECISION_PROJ_QUESTION: (
            "joint_head.question_projection",  # clef
        ),

        MODEL_TENSOR.DECISION_PROJ_OPTION_QUESTION: (
            "joint_head.option_question_projection",  # clef
        ),

        MODEL_TENSOR.DECISION_PROJ_GLOBAL: (
            "joint_head.global_projection",  # clef
        ),

        MODEL_TENSOR.DECISION_PROJ_OPTION_CONTEXT: (
            "joint_head.option_context_projection",  # clef
        ),

        MODEL_TENSOR.DECISION_PROJ_OPTION_LEXICAL: (
            "joint_head.option_lexical_projection",  # clef
        ),

        MODEL_TENSOR.DECISION_OPTION_SUMMARY_NORM: (
            "joint_head.option_summary_norm",  # clef
        ),

        MODEL_TENSOR.DECISION_FIELD_NORM: (
            "joint_head.field_norm",  # clef
        ),

        MODEL_TENSOR.DECISION_OPTION_NORM: (
            "joint_head.option_norm",        # clef
            "decision_head.candidate_norm",  # vllm-decision2
        ),

        MODEL_TENSOR.DECISION_SCORER: (
            "joint_head.residual_scorer.0",  # clef
        ),

        MODEL_TENSOR.DECISION_SCORER_OUT: (
            "joint_head.residual_scorer.3",  # clef
            "decision_head.scalar",          # vllm-decision2
        ),

        MODEL_TENSOR.DECISION_QUERY_NORM: (
            "decision_head.query_norm",  # vllm-decision2
        ),

        MODEL_TENSOR.DECISION_KEY: (
            "decision_head.key",  # vllm-decision2
        ),

        MODEL_TENSOR.DECISION_QUERY: (
            "decision_head.query",  # vllm-decision2
        ),

        MODEL_TENSOR.DECISION_OPTION_MLP: (
            "decision_head.candidate_mlp",  # vllm-decision2
        ),

        MODEL_TENSOR.DECISION_QUERY_MLP: (
            "decision_head.query_mlp",  # vllm-decision2
        ),

        MODEL_TENSOR.ENC_ATTN_NORM: (
            "encoder.block.{bid}.layer.0.layer_norm", # t5
        ),

        MODEL_TENSOR.ENC_ATTN_Q: (
            "encoder.block.{bid}.layer.0.SelfAttention.q", # t5
        ),

        MODEL_TENSOR.ENC_ATTN_K: (
            "encoder.block.{bid}.layer.0.SelfAttention.k", # t5
        ),

        MODEL_TENSOR.ENC_ATTN_V: (
            "encoder.block.{bid}.layer.0.SelfAttention.v", # t5
        ),

        MODEL_TENSOR.ENC_ATTN_OUT: (
            "encoder.block.{bid}.layer.0.SelfAttention.o", # t5
        ),

        MODEL_TENSOR.ENC_ATTN_REL_B: (
            "encoder.block.{bid}.layer.0.SelfAttention.relative_attention_bias", # t5
        ),

        MODEL_TENSOR.ENC_FFN_NORM: (
            "encoder.block.{bid}.layer.1.layer_norm", # t5
        ),

        MODEL_TENSOR.ENC_FFN_GATE: (
            "encoder.block.{bid}.layer.1.DenseReluDense.wi_0", # flan-t5
        ),

        MODEL_TENSOR.ENC_FFN_UP: (
            "encoder.block.{bid}.layer.1.DenseReluDense.wi",   # t5
            "encoder.block.{bid}.layer.1.DenseReluDense.wi_1", # flan-t5
        ),

        MODEL_TENSOR.ENC_FFN_DOWN: (
            "encoder.block.{bid}.layer.1.DenseReluDense.wo", # t5
        ),

        MODEL_TENSOR.VISEXP_UP: (
            "model.layers.{bid}.mlp.vision_mlp.up_proj",  # cogvlm
        ),

        MODEL_TENSOR.VISEXP_GATE: (
            "model.layers.{bid}.mlp.vision_mlp.gate_proj",  # cogvlm
        ),

        MODEL_TENSOR.VISEXP_DOWN: (
            "model.layers.{bid}.mlp.vision_mlp.down_proj",  # cogvlm
        ),

        MODEL_TENSOR.VISEXP_ATTN_OUT: (
            "model.layers.{bid}.self_attn.vision_expert_dense",  # cogvlm
        ),

        MODEL_TENSOR.VISEXP_ATTN_QKV: (
            "model.layers.{bid}.self_attn.vision_expert_query_key_value",  # cogvlm
        ),

        MODEL_TENSOR.INDEXER_K_NORM: (
            "model.layers.{bid}.self_attn.indexer.k_norm",  # DSA
            "model.layers.{bid}.self_attn.index_k_norm",    # MSA
        ),

        MODEL_TENSOR.INDEXER_PROJ: (
            "model.layers.{bid}.self_attn.indexer.weights_proj", # DSA
        ),

        MODEL_TENSOR.INDEXER_ATTN_K: (
            "model.layers.{bid}.self_attn.indexer.wk", # DSA
        ),

        MODEL_TENSOR.INDEXER_ATTN_Q_B: (
            "model.layers.{bid}.self_attn.indexer.wq_b", # DSA
        ),

        MODEL_TENSOR.INDEXER_KPOOL_GATE: (
            "model.layers.{bid}.self_attn.indexer.index_kpool_compress_gate", # glm5-next
        ),

        MODEL_TENSOR.INDEXER_KPOOL_APE: (
            "model.layers.{bid}.self_attn.indexer.index_kpool_compress_ape", # glm5-next
        ),

        MODEL_TENSOR.INDEXER_Q_PROJ: (
            "model.layers.{bid}.self_attn.index_q_proj", # MSA
        ),

        MODEL_TENSOR.INDEXER_K_PROJ: (
            "model.layers.{bid}.self_attn.index_k_proj", # MSA
        ),

        MODEL_TENSOR.INDEXER_Q_NORM: (
            "model.layers.{bid}.self_attn.index_q_norm", # MSA
        ),

        MODEL_TENSOR.HC_ATTN_FN: (
            "model.layers.{bid}.hc_attn_layer.hc_pre.hc_fn", # hy-v4
            "model.layers.{bid}.hc_attn_fn",                 # glm5-next
        ),

        MODEL_TENSOR.HC_ATTN_BASE: (
            "model.layers.{bid}.hc_attn_layer.hc_pre.hc_base", # hy-v4
            "model.layers.{bid}.hc_attn_base",                 # glm5-next
        ),

        MODEL_TENSOR.HC_ATTN_SCALE: (
            "model.layers.{bid}.hc_attn_layer.hc_pre.hc_scale", # hy-v4
            "model.layers.{bid}.hc_attn_scale",                 # glm5-next
        ),

        MODEL_TENSOR.HC_FFN_FN: (
            "model.layers.{bid}.hc_mlp_layer.hc_pre.hc_fn", # hy-v4
            "model.layers.{bid}.hc_ffn_fn",                 # glm5-next
        ),

        MODEL_TENSOR.HC_FFN_BASE: (
            "model.layers.{bid}.hc_mlp_layer.hc_pre.hc_base", # hy-v4
            "model.layers.{bid}.hc_ffn_base",                 # glm5-next
        ),

        MODEL_TENSOR.HC_FFN_SCALE: (
            "model.layers.{bid}.hc_mlp_layer.hc_pre.hc_scale", # hy-v4
            "model.layers.{bid}.hc_ffn_scale",                 # glm5-next
        ),

        MODEL_TENSOR.HC_HEAD_FN: (
            "final.mhc.projection",  # river1
            "model.hc_head.hc_head_fn",  # hy-v4
        ),

        MODEL_TENSOR.HC_HEAD_BASE: (
            "final.mhc.bias",  # river1
            "model.hc_head.hc_head_base", # hy-v4
        ),

        MODEL_TENSOR.HC_HEAD_SCALE: (
            "final.mhc.scale",  # river1
            "model.hc_head.hc_head_scale", # hy-v4
        ),

        ############################################################################
        # TODO: these do not belong to block_mappings_cfg - move them to mappings_cfg
        MODEL_TENSOR.ENC_OUTPUT_NORM: (
            "encoder.final_layer_norm", # t5
            "layer_norm",               # neobert
            "model.hidden_norm",        # dflash
            "encoder.output_norm_enc",  # dflash (transformers MuseGlimmerAssistant)
        ),

        MODEL_TENSOR.FC: (
            "model.fc",   # dflash
            "encoder.fc", # dflash (transformers MuseGlimmerAssistant)
        ),

        MODEL_TENSOR.DSPARK_MARKOV_W1: (
            "model.markov_head.markov_w1", # dspark
        ),

        MODEL_TENSOR.DSPARK_MARKOV_W2: (
            "model.markov_head.markov_w2", # dspark
        ),

        MODEL_TENSOR.DSPARK_CONF_PROJ: (
            "model.confidence_head.proj", # dspark
        ),

        MODEL_TENSOR.DFLASH_ATTN_CONV_BASE: (
            "model.layers.{bid}.attention_conv.base_kernel",
        ),

        MODEL_TENSOR.DFLASH_ATTN_CONV_PROJ: (
            "model.layers.{bid}.attention_conv.kernel_projection",
        ),

        MODEL_TENSOR.DFLASH_FFN_CONV_BASE: (
            "model.layers.{bid}.mlp_conv.base_kernel",
        ),

        MODEL_TENSOR.DFLASH_FFN_CONV_PROJ: (
            "model.layers.{bid}.mlp_conv.kernel_projection",
        ),

        MODEL_TENSOR.DFLASH_SELECTOR_PREV: (
            "model.candidate_selector.predecessor_codebook",
        ),

        MODEL_TENSOR.DFLASH_SELECTOR_NEXT: (
            "model.candidate_selector.successor_codebook",
        ),

        MODEL_TENSOR.DFLASH_SELECTOR_HIDDEN: (
            "model.candidate_selector.hidden_projection",
        ),
        MODEL_TENSOR.LILICORR_ATTN_IN_PROJ: (
            "model.lilicorr.layers.{bid}.attn.in_proj",
        ),

        MODEL_TENSOR.CLS: (
            "classifier",       # jina
            "classifier.dense", # roberta
            "pre_classifier",   # distillbert
            "dense",            # neobert
            "head.dense",       # modern-bert
            "scorer.1",  # laya
        ),

        MODEL_TENSOR.CLS_OUT: (
            "classifier.out_proj", # roberta
            "scorer.3",  # laya
        ),

        MODEL_TENSOR.CLS_NORM: (
            "head.norm", # modern-bert
            "scorer.0",  # laya
        ),
        #############################################################################

        MODEL_TENSOR.CONVNEXT_DW: (
            "backbone.convnext.{bid}.dwconv", # wavtokenizer
        ),

        MODEL_TENSOR.CONVNEXT_NORM: (
            "backbone.convnext.{bid}.norm", # wavtokenizer
        ),

        MODEL_TENSOR.CONVNEXT_PW1: (
            "backbone.convnext.{bid}.pwconv1", # wavtokenizer
        ),

        MODEL_TENSOR.CONVNEXT_PW2: (
            "backbone.convnext.{bid}.pwconv2", # wavtokenizer
        ),

        MODEL_TENSOR.CONVNEXT_GAMMA: (
            "backbone.convnext.{bid}.gamma", # wavtokenizer
        ),

        MODEL_TENSOR.POSNET_CONV1: (
            "backbone.posnet.{bid}.conv1", # wavtokenizer
        ),

        MODEL_TENSOR.POSNET_CONV2: (
            "backbone.posnet.{bid}.conv2", # wavtokenizer
        ),

        MODEL_TENSOR.POSNET_NORM: (
            "backbone.posnet.{bid}.norm", # wavtokenizer
        ),

        MODEL_TENSOR.POSNET_NORM1: (
            "backbone.posnet.{bid}.norm1", # wavtokenizer
        ),

        MODEL_TENSOR.POSNET_NORM2: (
            "backbone.posnet.{bid}.norm2", # wavtokenizer
        ),

        MODEL_TENSOR.POSNET_ATTN_NORM: (
            "backbone.posnet.{bid}.norm", # wavtokenizer
        ),

        MODEL_TENSOR.POSNET_ATTN_Q: (
            "backbone.posnet.{bid}.q", # wavtokenizer
        ),

        MODEL_TENSOR.POSNET_ATTN_K: (
            "backbone.posnet.{bid}.k", # wavtokenizer
        ),

        MODEL_TENSOR.POSNET_ATTN_V: (
            "backbone.posnet.{bid}.v", # wavtokenizer
        ),

        MODEL_TENSOR.POSNET_ATTN_OUT: (
            "backbone.posnet.{bid}.proj_out", # wavtokenizer
        ),

        MODEL_TENSOR.SHORTCONV_CONV: (
            "model.layers.{bid}.conv.conv",
        ),

        MODEL_TENSOR.SHORTCONV_INPROJ: (
            "model.layers.{bid}.conv.in_proj",
        ),

        MODEL_TENSOR.SHORTCONV_OUTPROJ: (
            "model.layers.{bid}.conv.out_proj",
        ),

        #############################################################################
        ## Vision encoder

        MODEL_TENSOR.V_MMPROJ: (
            "aligner.w{bid}", # deepseek4v (w1 -> mm.1, w2 -> mm.2)
            "multi_modal_projector.linear_{bid}",
            "model.multi_modal_projector.linear_{bid}", # cohere2v
            "mm_projector.proj.linear_{bid}", # Kimi-K2.5
            "visual.merger.mlp.{bid}", # qwen2vl
            "mlp_AR.linear_{bid}", # PaddleOCR-VL
            "merger.mlp.{bid}",
            "vision_tower.merger.mlp.{bid}", # dots.ocr
            "vision_encoder.adapter.mlp.{bid}", # dots3note
            "vit.perceive.proj.{bid}", # HunyuanVL (proj.0 = conv1, proj.2 = conv2)
        ),

        MODEL_TENSOR.V_MMPROJ_FC: (
            "model.connector.modality_projection.proj", # SmolVLM
            "model.vision.linear_proj.linear_proj", # cogvlm
            "model.projector.layers", # Deepseek-OCR
            "visual.merger.proj", # glm4v
            "vit.perceive.mlp", # HunyuanVL
        ),

        MODEL_TENSOR.V_MMPROJ_MLP: (
            "model.mm_projector.mlp.mlp.{bid}",
            "vision_model.vision_adapter.mlp.fc{bid}", # llama 4
            "mlp1.{bid}", # InternVL
            "model.aligner.fc1.hidden_layers.{bid}", # Janus Pro
        ),

        MODEL_TENSOR.V_MMPROJ_PEG: (
            "model.mm_projector.peg.peg.{bid}",
        ),

        MODEL_TENSOR.V_ENC_EMBD_CLS: (
            "vision_tower.vision_model.embeddings.class_embedding",
            "model.vision_tower.embeddings.cls_token", # Intern-S1
            "vision_model.class_embedding", # llama 4
            "model.vision.patch_embedding.cls_embedding", # cogvlm
            "vision_model.radio_model.model.patch_generator.cls_token.token", # Nemotron Nano v2 VL
            "vision_model.embeddings.cls_register_token", # Nemotron Omni
            "model.vision_model.embeddings.class_embedding", # Deepseek-OCR
            "model.vision_tower.embeddings.class_embedding", # inkling2
            "model.visual.backbone.embeddings.class_embedding", # inkling2
        ),

        MODEL_TENSOR.V_ENC_ROPE_FREQS: (
            "visual.rope_freqs",
        ),

        MODEL_TENSOR.V_ENC_EMBD_PATCH: (
            "visual.embeddings.patch_embedding", # mage-vl
            "vision.patch_embed.proj", # deepseek4v
            "model.vision_tower.vision_model.embeddings.patch_embedding", # Granite4Vision
            "vision_tower.vision_model.embeddings.patch_embedding",
            "model.vision_tower.embeddings.patch_embedding", # minicpmv4_6
            "model.vision_tower.embeddings.patch_embeddings.projection", # Intern-S1
            "vpm.embeddings.patch_embedding",
            "model.vision_model.embeddings.patch_embedding", # SmolVLM
            "vit.embeddings.patch_embedding", # HunyuanVL
            "vision_tower.patch_conv", # pixtral-hf
            "vision_encoder.patch_conv", # pixtral
            "vision_model.patch_embedding.linear", # llama 4
            "visual.patch_embed.proj", # qwen2vl
            "vision_tower.patch_embed.proj", # kimi-vl
            "model.vision.patch_embedding.proj", # cogvlm
            "model.vision_model.embeddings.patch_embedding", # Deepseek-OCR CLIP
            "siglip2.vision_model.embeddings.patch_embedding",
            "vision_model.radio_model.model.patch_generator.embedder", # Nemotron Nano v2 VL
            "vision_model.embeddings.patch_projection", # Nemotron Omni
            "model.vision_tower.patch_embedder.input_proj", # gemma4
            "vision_tower.patch_embed.patchifier.proj", # dots.ocr
            "vision_encoder.patch_embed.proj", # dots3note
            "vision_model.conv1", # Step3-VL
            "model.vision_embedder.patch_dense", # gemma4 unified
            "model.vision_tower.patch_embedder.patch_embedding", # muse-glimmer
            "model.visual.backbone.embeddings.patch_embedding", # inkling2
        ),

        MODEL_TENSOR.V_ENC_EMBD_NORM: (
            "visual.post_conv_layernorm", # glm4v
            "vision_tower.patch_embed.patchifier.norm", # dots.ocr
            "vision_encoder.patch_embed.norm", # dots3note
        ),

        MODEL_TENSOR.V_ENC_EMBD_PATCH_NORM: (
            "model.vision_embedder.patch_ln{bid}", # gemma4 unified
        ),

        MODEL_TENSOR.V_ENC_EMBD_CLS_POS: (
            "model.vision_tower.embeddings.cls_position_embedding", # inkling2
            "model.visual.backbone.embeddings.cls_position_embedding", # inkling2
        ),

        MODEL_TENSOR.V_ENC_EMBD_POS: (
            "model.vision_tower.vision_model.embeddings.position_embedding", # Granite4Vision
            "vision_tower.vision_model.embeddings.position_embedding",
            "model.vision_tower.embeddings.position_embedding", # minicpmv4_6
            "model.vision_tower.embeddings.position_embeddings", # Intern-S1
            "vpm.embeddings.position_embedding",
            "model.vision_model.embeddings.position_embedding", # SmolVLM
            "vit.embeddings.position_embedding", # HunyuanVL
            "vision_model.positional_embedding_vlm", # llama 4
            "vision_tower.patch_embed.pos_emb", # kimi-vl
            "visual.pos_embed", # qwen3vl
            "model.vision.patch_embedding.position_embedding", # cogvlm
            "visual.embeddings.position_embedding", # glm4v
            "vision_model.radio_model.model.patch_generator.pos_embed", # Nemotron Nano v2 VL
            "vision_model.embeddings.position_embedding", # Nemotron Omni
            "model.vision_tower.patch_embedder.position_embedding_table", # gemma4
            "vision_model.positional_embedding", # Step3-VL
            "model.vision_embedder.pos_embedding", # gemma4 unified
            "model.visual.backbone.embeddings.position_embedding", # inkling2
        ),

        # TODO: I think these should all be moved to mapping_cfg?
        MODEL_TENSOR.V_ENC_EMBD_IMGNL: (
            "image_newline", # deepseek4v
            "model.image_newline",  # Deepseek-OCR, Granite4Vision
            "vit.perceive.image_newline", # HunyuanVL
        ),

        MODEL_TENSOR.V_ENC_EMBD_VSEP: (
            "model.view_seperator",  # Deepseek-OCR
            "vit.perceive.image_sep", # HunyuanVL
        ),

        MODEL_TENSOR.V_ENC_ATTN_QKV: (
            "visual.encoder.layers.{bid}.self_attn.qkv", # mage-vl
            "vision.blocks.{bid}.attn.wqkv", # deepseek4v
            "visual.blocks.{bid}.attn.qkv", # qwen3vl
            "vision_tower.blocks.{bid}.attn.qkv", # dots.ocr
            "vision_encoder.blocks.{bid}.attn.qkv", # dots3note
            "model.vision.transformer.layers.{bid}.attention.query_key_value", # cogvlm
            "model.vision_model.transformer.layers.{bid}.self_attn.qkv_proj", # Deepseek-OCR CLIP
            "vision_tower.encoder.blocks.{bid}.wqkv", # Kimi-K2.5
            "vision_model.radio_model.model.blocks.{bid}.attn.qkv", # Nemotron Nano v2 VL
            "vision_model.transformer.resblocks.{bid}.attn.in_proj", # Step3-VL
        ),

        MODEL_TENSOR.V_ENC_ATTN_Q: (
            "vision_model.encoder.layer.{bid}.attention.attention.query", # Nemotron Omni
            "model.vision_tower.vision_model.encoder.layers.{bid}.self_attn.q_proj", # Granite4Vision
            "vision_tower.vision_model.encoder.layers.{bid}.self_attn.q_proj",
            "model.vision_tower.encoder.layers.{bid}.self_attn.q_proj", # minicpmv4_6
            "model.vision_tower.encoder.layer.{bid}.attention.q_proj", # Intern-S1
            "vpm.encoder.layers.{bid}.self_attn.q_proj",
            "model.vision_model.encoder.layers.{bid}.self_attn.q_proj", # SmolVLM
            "vit.layers.{bid}.self_attn.q_proj", # HunyuanVL
            "vision_model.model.layers.{bid}.self_attn.q_proj", # llama4
            "vision_tower.transformer.layers.{bid}.attention.q_proj", # pixtral-hf
            "vision_encoder.transformer.layers.{bid}.attention.wq", # pixtral
            "model.vision_tower.layers.{bid}.self_attn.q_proj", # lfm3vl
            "visual.blocks.{bid}.attn.q", # qwen2vl, generated
            "vision_tower.encoder.blocks.{bid}.wq", # kimi-vl, generated
            "siglip2.vision_model.encoder.layers.{bid}.self_attn.q_proj", # youtuvl
            "model.vision_model.transformer.layers.{bid}.self_attn.q_proj", # Deepseek-OCR CLIP, generated
            "vision_model.model.layers.{bid}.self_attn.q_proj.linear", # gemma4
            "model.qwen2_model.model.model.layers.{bid}.self_attn.q_proj", # Deepseek-OCR-2 qwen2
            "model.vision_tower.layers.{bid}.attn.q_proj", # muse-glimmer
            "model.visual.backbone.layers.{bid}.self_attn.q_proj", # inkling2
        ),

        MODEL_TENSOR.V_ENC_ATTN_Q_NORM: (
            "vision_encoder.blocks.{bid}.attn.q_norm", # dots3note
            "vision_tower.vision_model.encoder.layers.{bid}.attn.q_norm", # InternVL
            "model.vision_tower.encoder.layer.{bid}.attention.q_norm", # Intern-S1
            "visual.blocks.{bid}.attn.q_norm", # GLM-OCR
            "vision_model.model.layers.{bid}.self_attn.q_norm", # gemma4
            "model.vision_tower.layers.{bid}.self_attn.q_layernorm", # lfm3vl
        ),

        MODEL_TENSOR.V_ENC_ATTN_K: (
            "vision_model.encoder.layer.{bid}.attention.attention.key", # Nemotron Omni
            "model.vision_tower.vision_model.encoder.layers.{bid}.self_attn.k_proj", # Granite4Vision
            "vision_tower.vision_model.encoder.layers.{bid}.self_attn.k_proj",
            "model.vision_tower.encoder.layers.{bid}.self_attn.k_proj", # minicpmv4_6
            "model.vision_tower.encoder.layer.{bid}.attention.k_proj", # Intern-S1
            "vpm.encoder.layers.{bid}.self_attn.k_proj",
            "model.vision_model.encoder.layers.{bid}.self_attn.k_proj", # SmolVLM
            "vit.layers.{bid}.self_attn.k_proj", # HunyuanVL
            "vision_model.model.layers.{bid}.self_attn.k_proj", # llama4
            "vision_tower.transformer.layers.{bid}.attention.k_proj", # pixtral-hf
            "vision_encoder.transformer.layers.{bid}.attention.wk", # pixtral
            "model.vision_tower.layers.{bid}.self_attn.k_proj", # lfm3vl
            "visual.blocks.{bid}.attn.k", # qwen2vl, generated
            "vision_tower.encoder.blocks.{bid}.wk", # kimi-vl, generated
            "model.vision_model.transformer.layers.{bid}.self_attn.k_proj", # Deepseek-OCR CLIP, generated
            "siglip2.vision_model.encoder.layers.{bid}.self_attn.k_proj",
            "vision_model.model.layers.{bid}.self_attn.k_proj.linear", # gemma4
            "model.qwen2_model.model.model.layers.{bid}.self_attn.k_proj", # Deepseek-OCR-2 qwen2
            "model.vision_tower.layers.{bid}.attn.k_proj", # muse-glimmer
            "model.visual.backbone.layers.{bid}.self_attn.k_proj", # inkling2
        ),

        MODEL_TENSOR.V_ENC_ATTN_K_NORM: (
            "vision_encoder.blocks.{bid}.attn.k_norm", # dots3note
            "vision_tower.vision_model.encoder.layers.{bid}.attn.k_norm", # InternVL
            "model.vision_tower.encoder.layer.{bid}.attention.k_norm", # Intern-S1
            "visual.blocks.{bid}.attn.k_norm", # GLM-OCR
            "vision_model.model.layers.{bid}.self_attn.k_norm", # gemma4
            "model.vision_tower.layers.{bid}.self_attn.k_layernorm", # lfm3vl
        ),

        MODEL_TENSOR.V_ENC_ATTN_V: (
            "vision_model.encoder.layer.{bid}.attention.attention.value", # Nemotron Omni
            "model.vision_tower.vision_model.encoder.layers.{bid}.self_attn.v_proj", # Granite4Vision
            "vision_tower.vision_model.encoder.layers.{bid}.self_attn.v_proj",
            "model.vision_tower.encoder.layers.{bid}.self_attn.v_proj", # minicpmv4_6
            "model.vision_tower.encoder.layer.{bid}.attention.v_proj", # Intern-S1
            "vpm.encoder.layers.{bid}.self_attn.v_proj",
            "model.vision_model.encoder.layers.{bid}.self_attn.v_proj", # SmolVLM
            "vit.layers.{bid}.self_attn.v_proj", # HunyuanVL
            "vision_model.model.layers.{bid}.self_attn.v_proj", # llama4
            "vision_tower.transformer.layers.{bid}.attention.v_proj", # pixtral-hf
            "vision_encoder.transformer.layers.{bid}.attention.wv", # pixtral
            "model.vision_tower.layers.{bid}.self_attn.v_proj", # lfm3vl
            "visual.blocks.{bid}.attn.v", # qwen2vl, generated
            "vision_tower.encoder.blocks.{bid}.wv", # kimi-vl, generated
            "siglip2.vision_model.encoder.layers.{bid}.self_attn.v_proj",
            "model.vision_model.transformer.layers.{bid}.self_attn.v_proj", # Deepseek-OCR CLIP, generated
            "vision_model.model.layers.{bid}.self_attn.v_proj.linear", # gemma4
            "model.qwen2_model.model.model.layers.{bid}.self_attn.v_proj", # Deepseek-OCR-2 qwen2
            "model.vision_tower.layers.{bid}.attn.v_proj", # muse-glimmer
            "model.visual.backbone.layers.{bid}.self_attn.v_proj", # inkling2
        ),

        MODEL_TENSOR.V_ENC_INPUT_NORM: (
            "visual.encoder.layers.{bid}.layer_norm1", # mage-vl
            "vision_model.encoder.layer.{bid}.norm1", # Nemotron Omni
            "vision.blocks.{bid}.norm1", # deepseek4v
            "model.vision_tower.vision_model.encoder.layers.{bid}.layer_norm1", # Granite4Vision
            "vision_tower.vision_model.encoder.layers.{bid}.layer_norm1",
            "model.vision_tower.encoder.layers.{bid}.layer_norm1", # minicpmv4_6
            "vision_tower.vision_model.encoder.layers.{bid}.norm1", # InternVL
            "model.vision_tower.encoder.layer.{bid}.layernorm_before", # Intern-S1
            "vpm.encoder.layers.{bid}.layer_norm1",
            "model.vision_model.encoder.layers.{bid}.layer_norm1", # SmolVLM
            "vit.layers.{bid}.input_layernorm", # HunyuanVL
            "vision_tower.transformer.layers.{bid}.attention_norm", # pixtral-hf
            "vision_encoder.transformer.layers.{bid}.attention_norm", # pixtral
            "model.vision_tower.layers.{bid}.operator_norm", # lfm3vl
            "vision_model.model.layers.{bid}.input_layernorm", # llama4, gemma4
            "visual.blocks.{bid}.norm1", # qwen2vl
            "vision_tower.encoder.blocks.{bid}.norm0", # kimi-vl (norm0/norm1)
            "model.vision.transformer.layers.{bid}.input_layernorm", # cogvlm
            "model.vision_model.transformer.layers.{bid}.layer_norm1", # Deepseek-OCR CLIP
            "siglip2.vision_model.encoder.layers.{bid}.layer_norm1",
            "vision_model.radio_model.model.blocks.{bid}.norm1", # Nemotron Nano v2 VL
            "vision_tower.blocks.{bid}.norm1", # dots.ocr
            "vision_encoder.blocks.{bid}.norm_1", # dots3note
            "vision_model.transformer.resblocks.{bid}.ln_1", # Step3-VL
            "model.qwen2_model.model.model.layers.{bid}.input_layernorm", # Deepseek-OCR-2 qwen2
            "model.vision_tower.layers.{bid}.norm1", # muse-glimmer
            "model.vision_tower.layers.{bid}.layernorm_before", # inkling2
            "model.visual.backbone.layers.{bid}.ln_1", # inkling2
        ),

        MODEL_TENSOR.V_ENC_ATTN_O: (
            "visual.encoder.layers.{bid}.self_attn.proj", # mage-vl
            "vision_model.encoder.layer.{bid}.attention.output.dense", # Nemotron Omni
            "vision.blocks.{bid}.attn.wo", # deepseek4v
            "model.vision_tower.vision_model.encoder.layers.{bid}.self_attn.out_proj", # Granite4Vision
            "vision_tower.vision_model.encoder.layers.{bid}.self_attn.out_proj",
            "model.vision_tower.encoder.layers.{bid}.self_attn.out_proj", # minicpmv4_6
            "vision_tower.vision_model.encoder.layers.{bid}.attn.proj", # InternVL
            "model.vision_tower.encoder.layer.{bid}.attention.projection_layer", # Intern-S1
            "vpm.encoder.layers.{bid}.self_attn.out_proj",
            "model.vision_model.encoder.layers.{bid}.self_attn.out_proj", # SmolVLM
            "vit.layers.{bid}.self_attn.o_proj", # HunyuanVL
            "model.vision_model.encoder.layers.{bid}.self_attn.projection_layer", # Janus Pro
            "vision_model.model.layers.{bid}.self_attn.o_proj", # llama4
            "vision_tower.transformer.layers.{bid}.attention.o_proj", # pixtral-hf
            "vision_encoder.transformer.layers.{bid}.attention.wo", # pixtral
            "model.vision_tower.layers.{bid}.self_attn.out_proj", # lfm3vl
            "visual.blocks.{bid}.attn.proj", # qwen2vl
            "vision_tower.encoder.blocks.{bid}.wo", # kimi-vl
            "model.vision.transformer.layers.{bid}.attention.dense", # cogvlm
            "model.vision_model.transformer.layers.{bid}.self_attn.out_proj", # Deepseek-OCR CLIP
            "siglip2.vision_model.encoder.layers.{bid}.self_attn.out_proj", # youtuvl
            "vision_model.radio_model.model.blocks.{bid}.attn.proj", # Nemotron Nano v2 VL
            "model.qwen2_model.model.model.layers.{bid}.self_attn.o_proj", # Deepseek-OCR-2 qwen2
            "vision_model.model.layers.{bid}.self_attn.o_proj.linear", # gemma4
            "vision_tower.blocks.{bid}.attn.proj", # dots.ocr
            "vision_encoder.blocks.{bid}.attn.proj", # dots3note
            "vision_model.transformer.resblocks.{bid}.attn.out_proj", # Step3-VL
            "model.vision_tower.layers.{bid}.attn.proj", # muse-glimmer
            "model.visual.backbone.layers.{bid}.self_attn.out_proj", # inkling2
        ),

        MODEL_TENSOR.V_ENC_ATTN_SINKS: (
            "visual.blocks.{bid}.attn.sinks", # mimovl
        ),

        MODEL_TENSOR.V_ENC_POST_ATTN_NORM: (
            "visual.encoder.layers.{bid}.layer_norm2", # mage-vl
            "vision_model.encoder.layer.{bid}.norm2", # Nemotron Omni
            "vision.blocks.{bid}.norm2", # deepseek4v
            "model.vision_tower.vision_model.encoder.layers.{bid}.layer_norm2", # Granite4Vision
            "vision_tower.vision_model.encoder.layers.{bid}.layer_norm2",
            "model.vision_tower.encoder.layers.{bid}.layer_norm2", # minicpmv4_6
            "vision_tower.vision_model.encoder.layers.{bid}.norm2", # InternVL
            "model.vision_tower.encoder.layer.{bid}.layernorm_after", # Intern-S1
            "vpm.encoder.layers.{bid}.layer_norm2",
            "model.vision_model.encoder.layers.{bid}.layer_norm2", # SmolVLM
            "vit.layers.{bid}.post_attention_layernorm", # HunyuanVL
            "vision_model.model.layers.{bid}.post_attention_layernorm", # llama4
            "vision_tower.transformer.layers.{bid}.ffn_norm", # pixtral-hf
            "vision_encoder.transformer.layers.{bid}.ffn_norm", # pixtral
            "model.vision_tower.layers.{bid}.ffn_norm", # lfm3vl
            "visual.blocks.{bid}.norm2", # qwen2vl
            "vision_tower.encoder.blocks.{bid}.norm1", # kimi-vl (norm0/norm1)
            "model.vision.transformer.layers.{bid}.post_attention_layernorm", # cogvlm
            "model.vision_model.transformer.layers.{bid}.layer_norm2", # Deepseek-OCR CLIP
            "siglip2.vision_model.encoder.layers.{bid}.layer_norm2",
            "vision_model.radio_model.model.blocks.{bid}.norm2", # Nemotron Nano v2 VL
            "vision_model.model.layers.{bid}.pre_feedforward_layernorm", # gemma4
            "vision_tower.blocks.{bid}.norm2", # dots.ocr
            "vision_encoder.blocks.{bid}.norm_2", # dots3note
            "vision_model.transformer.resblocks.{bid}.ln_2", # Step3-VL
            "model.qwen2_model.model.model.layers.{bid}.post_attention_layernorm", # Deepseek-OCR-2 qwen2
            "model.vision_tower.layers.{bid}.norm2", # muse-glimmer
            "model.vision_tower.layers.{bid}.layernorm_after", # inkling2
            "model.visual.backbone.layers.{bid}.ln_2", # inkling2
        ),

        MODEL_TENSOR.V_ENC_FFN_UP: (
            "visual.encoder.layers.{bid}.mlp.fc1", # mage-vl
            "vision_model.encoder.layer.{bid}.mlp.fc1", # Nemotron Omni
            "vision.blocks.{bid}.mlp.w1_up", # deepseek4v (split from fused w1)
            "vision_encoder.blocks.{bid}.mlp.fc3", # dots3note
            "model.vision_tower.vision_model.encoder.layers.{bid}.mlp.fc1", # Granite4Vision
            "vision_tower.vision_model.encoder.layers.{bid}.mlp.fc1",
            "model.vision_tower.encoder.layers.{bid}.mlp.fc1", # minicpmv4_6
            "model.vision_tower.encoder.layer.{bid}.mlp.fc1", # Intern-S1
            "vpm.encoder.layers.{bid}.mlp.fc1",
            "model.vision_model.encoder.layers.{bid}.mlp.fc1", # SmolVLM, gemma3
            "vit.layers.{bid}.mlp.dense_h_to_4h", # HunyuanVL
            "vision_tower.transformer.layers.{bid}.feed_forward.up_proj", # pixtral-hf
            "vision_encoder.transformer.layers.{bid}.feed_forward.w3", # pixtral
            "model.vision_tower.layers.{bid}.feed_forward.w3", # lfm3vl
            "vision_model.model.layers.{bid}.mlp.fc1", # llama4
            "visual.blocks.{bid}.mlp.fc1", # qwen2vl
            "visual.blocks.{bid}.mlp.up_proj", # qwen2.5vl
            "visual.blocks.{bid}.mlp.linear_fc1", # qwen3vl
            "vision_tower.encoder.blocks.{bid}.mlp.fc0", # kimi-vl (fc0/fc1)
            "model.vision_model.transformer.layers.{bid}.mlp.fc1", # Deepseek-OCR CLIP
            "model.vision.transformer.layers.{bid}.mlp.fc1", # cogvlm
            "siglip2.vision_model.encoder.layers.{bid}.mlp.fc1",
            "vision_model.radio_model.model.blocks.{bid}.mlp.fc1", # Nemotron Nano v2 VL
            "vision_model.model.layers.{bid}.mlp.up_proj", # gemma4
            "vision_model.transformer.resblocks.{bid}.mlp.c_fc", # Step3-VL
            "model.qwen2_model.model.model.layers.{bid}.mlp.up_proj", # Deepseek-OCR-2 qwen2
            "model.vision_tower.layers.{bid}.mlp.fc1", # muse-glimmer
            "model.visual.backbone.layers.{bid}.mlp.c_fc", # inkling2
        ),

        MODEL_TENSOR.V_ENC_FFN_GATE: (
            "vision.blocks.{bid}.mlp.w1_gate", # deepseek4v (split from fused w1)
            "vision_encoder.blocks.{bid}.mlp.fc1", # dots3note
            "vision_tower.transformer.layers.{bid}.feed_forward.gate_proj", # pixtral-hf
            "vision_encoder.transformer.layers.{bid}.feed_forward.w1", # pixtral
            "model.vision_tower.layers.{bid}.feed_forward.w1", # lfm3vl
            "visual.blocks.{bid}.mlp.gate_proj", # qwen2.5vl
            "vision_model.model.layers.{bid}.mlp.gate_proj", # gemma4
            "model.qwen2_model.model.model.layers.{bid}.mlp.gate_proj", # Deepseek-OCR-2 qwen2
        ),

        MODEL_TENSOR.V_ENC_FFN_DOWN: (
            "visual.encoder.layers.{bid}.mlp.fc2", # mage-vl
            "vision_model.encoder.layer.{bid}.mlp.fc2", # Nemotron Omni
            "vision.blocks.{bid}.mlp.w2", # deepseek4v
            "vision_encoder.blocks.{bid}.mlp.fc2", # dots3note
            "model.vision_tower.vision_model.encoder.layers.{bid}.mlp.fc2", # Granite4Vision
            "vision_tower.vision_model.encoder.layers.{bid}.mlp.fc2",
            "model.vision_tower.encoder.layers.{bid}.mlp.fc2", # minicpmv4_6
            "model.vision_tower.encoder.layer.{bid}.mlp.fc2", # Intern-S1
            "vpm.encoder.layers.{bid}.mlp.fc2",
            "model.vision_model.encoder.layers.{bid}.mlp.fc2", # SmolVLM, gemma3
            "vit.layers.{bid}.mlp.dense_4h_to_h", # HunyuanVL
            "vision_tower.transformer.layers.{bid}.feed_forward.down_proj", # pixtral-hf
            "vision_encoder.transformer.layers.{bid}.feed_forward.w2", # pixtral
            "model.vision_tower.layers.{bid}.feed_forward.w2", # lfm3vl
            "vision_model.model.layers.{bid}.mlp.fc2", # llama4
            "visual.blocks.{bid}.mlp.fc2", # qwen2vl
            "visual.blocks.{bid}.mlp.down_proj", # qwen2.5vl
            "visual.blocks.{bid}.mlp.linear_fc2", # qwen3vl
            "vision_tower.encoder.blocks.{bid}.mlp.fc1", # kimi-vl (fc0/fc1)
            "model.vision.transformer.layers.{bid}.mlp.fc2", # cogvlm
            "model.vision_model.transformer.layers.{bid}.mlp.fc2", # Deepseek-OCR CLIP
            "siglip2.vision_model.encoder.layers.{bid}.mlp.fc2",
            "vision_model.radio_model.model.blocks.{bid}.mlp.fc2", # Nemotron Nano v2 VL
            "model.qwen2_model.model.model.layers.{bid}.mlp.down_proj" , # Deepseek-OCR-2 qwen2
            "vision_model.model.layers.{bid}.mlp.down_proj", # gemma4
            "vision_model.transformer.resblocks.{bid}.mlp.c_proj", # Step3-VL
            "model.vision_tower.layers.{bid}.mlp.fc2", # muse-glimmer
            "model.visual.backbone.layers.{bid}.mlp.c_proj", # inkling2
        ),


        MODEL_TENSOR.V_ENC_FFN_GATE_INP: (
            "vision_encoder.blocks.{bid}.mlp.gate_weight", # dots3note
        ),

        MODEL_TENSOR.V_ENC_FFN_EXP_PROBS_B: (
            "vision_encoder.blocks.{bid}.mlp.router_bias", # dots3note
        ),

        # note: expert weights are stacked into a single 3D tensor in conversion code,
        # which emits the pseudo-names below
        MODEL_TENSOR.V_ENC_FFN_GATE_EXPS: (
            "vision_encoder.blocks.{bid}.mlp.experts.fc1", # dots3note
        ),

        MODEL_TENSOR.V_ENC_FFN_UP_EXPS: (
            "vision_encoder.blocks.{bid}.mlp.experts.fc3", # dots3note
        ),

        MODEL_TENSOR.V_ENC_FFN_DOWN_EXPS: (
            "vision_encoder.blocks.{bid}.mlp.experts.fc2", # dots3note
        ),

        MODEL_TENSOR.V_ENC_ATTN_POST_NORM: (
            "vision_model.model.layers.{bid}.post_attention_layernorm", # gemma4
        ),

        MODEL_TENSOR.V_ENC_FFN_POST_NORM: (
            "vision_model.model.layers.{bid}.post_feedforward_layernorm", # gemma4
        ),

        MODEL_TENSOR.V_LAYER_SCALE_1: (
            "vision_model.encoder.layer.{bid}.layer_scale1", # Nemotron Omni
            "vision_tower.vision_model.encoder.layers.{bid}.ls1", # InternVL
            "model.vision_tower.encoder.layer.{bid}.lambda_1", # Intern-S1
            "vision_model.transformer.resblocks.{bid}.ls_1", # Step3-VL
            "model.vision_tower.layers.{bid}.lambda_1", # inkling2
            "model.visual.backbone.layers.{bid}.ls_1", # inkling2
        ),

        MODEL_TENSOR.V_LAYER_SCALE_2: (
            "vision_model.encoder.layer.{bid}.layer_scale2", # Nemotron Omni
            "vision_tower.vision_model.encoder.layers.{bid}.ls2", # InternVL
            "model.vision_tower.encoder.layer.{bid}.lambda_2", # Intern-S1
            "vision_model.transformer.resblocks.{bid}.ls_2", # Step3-VL
            "model.vision_tower.layers.{bid}.lambda_2", # inkling2
            "model.visual.backbone.layers.{bid}.ls_2", # inkling2
        ),

        MODEL_TENSOR.V_LAYER_OUT_SCALE: (
            "vision_model.model.layers.{bid}.layer_scalar", # gemma4
        ),

        MODEL_TENSOR.V_PRE_NORM: (
            "visual.layernorm_pre", # mage-vl
            "vision_tower.vision_model.pre_layrnorm",
            "vision_tower.ln_pre", # pixtral-hf
            "vision_encoder.ln_pre", # pixtral
            "vision_model.layernorm_pre", # llama4
            "model.vision_model.pre_layrnorm", # Deepseek-OCR CLIP
            "vision_tower.patch_embed.patchifier.norm", # dots.ocr
            "vision_encoder.patch_embed.norm", # dots3note
            "vision_model.ln_pre", # Step3-VL
            "model.vision_tower.ln_pre", # muse-glimmer
            "model.vision_tower.pre_layernorm", # inkling2
            "model.visual.backbone.ln_pre", # inkling2
        ),

        MODEL_TENSOR.V_POST_NORM: (
            "vision.norm", # deepseek4v
            "model.vision_tower.vision_model.post_layernorm", # Granite4Vision
            "vision_tower.vision_model.post_layernorm",
            "model.vision_tower.post_layernorm", # minicpmv4_6
            "vpm.post_layernorm", # minicpmo5_5
            "model.vision_model.post_layernorm", # SmolVLM
            "vision_model.layernorm_post", # llama4
            "visual.merger.ln_q", # qwen2vl
            "vision_tower.encoder.final_layernorm", # kimi-vl
            "visual.post_layernorm", # glm4v
            "siglip2.vision_model.post_layernorm",
            "model.qwen2_model.model.model.norm", # Deepseek-OCR-2 qwen2
            "model.vision_tower.ln_post", # muse-glimmer
            "vision_projector.vision_final_layernorm", # Nemotron Omni Reasoning V3
        ),

        MODEL_TENSOR.V_MM_POST_NORM: (
            "visual.merger.post_projection_norm", # glm4v
            "vision_tower.post_trunk_norm", # dots.ocr
            "vision_encoder.post_trunk_norm", # dots3note
            "vit.perceive.after_rms", # HunyuanVL
            "mm_projector.post_norm", # Kimi-K3.1
        ),

        MODEL_TENSOR.V_MM_INP_PROJ: (
            "multi_modal_projector.mm_input_projection",
        ),

        MODEL_TENSOR.V_MM_INP_NORM: (
            "multi_modal_projector.norm",
            "multi_modal_projector.layer_norm",
            "multi_modal_projector.pre_norm",
            "mm_projector.pre_norm", # Kimi-K2.5
            "pre_mm_projector_norm",
            "model.vision.linear_proj.norm1", # cogvlm
            "mlp_AR.pre_norm", # PaddleOCR-VL
            "merger.ln_q",
            "vision_tower.merger.ln_q", # dots.ocr
            "vision_encoder.adapter.ln_q", # dots3note
            "model.merger.mlp.0.pre_norm", # minicpmv4_6
            "resampler.mlp.0.pre_norm", # minicpmo5_5
        ),

        MODEL_TENSOR.V_MM_SOFT_EMB_NORM: (
            "multi_modal_projector.mm_soft_emb_norm",
        ),

        MODEL_TENSOR.V_RESMPL_POS_EMBD_K: (
            "resampler.pos_embed_k",
        ),

        MODEL_TENSOR.V_RESMPL_ATTN_Q: (
            "resampler.attn.in_proj_q", # tensor generated from resampler.attn.in_proj
        ),

        MODEL_TENSOR.V_RESMPL_ATTN_K: (
            "resampler.attn.in_proj_k", # tensor generated from resampler.attn.in_proj
        ),

        MODEL_TENSOR.V_RESMPL_ATTN_V: (
            "resampler.attn.in_proj_v", # tensor generated from resampler.attn.in_proj
        ),

        MODEL_TENSOR.V_RESMPL_ATTN_OUT: (
            "resampler.attn.out_proj",
            "model.vision_model.head.attention.out_proj",
        ),

        MODEL_TENSOR.V_RESMPL_KV: (
            "resampler.kv_proj",
        ),

        MODEL_TENSOR.V_RESMPL_POST_NORM: (
            "resampler.ln_post",
        ),

        MODEL_TENSOR.V_RESMPL_KV_NORM: (
            "resampler.ln_kv",
        ),

        MODEL_TENSOR.V_RESMPL_Q_NORM: (
            "resampler.ln_q",
        ),

        MODEL_TENSOR.V_RESMPL_PROJ: (
            "resampler.proj",
        ),

        MODEL_TENSOR.V_RESMPL_QUERY: (
            "resampler.query",
        ),

        MODEL_TENSOR.V_TOK_EMBD_IMG_BREAK: (
            "v.token_embd.img_break", # for pixtral, this is a generated vector
        ),

        MODEL_TENSOR.V_TOK_EMBD_IMG_START: (
            "image_start", # deepseek4v
        ),

        MODEL_TENSOR.V_TOK_EMBD_IMG_END: (
            "image_end", # deepseek4v
        ),

        MODEL_TENSOR.V_TOK_EMBD_IMG_PAD: (
            "image_pad", # deepseek4v
        ),

        MODEL_TENSOR.V_MM_PATCH_MERGER: (
            "multi_modal_projector.patch_merger.merging_layer", # mistral small 3.1 - hf
            "patch_merger.merging_layer", # mistral
            "visual.downsample", # glm4v
        ),

        MODEL_TENSOR.V_MM_MERGER_FC1: (
            "patch_merge_mlp.linear_1", # minimax-m3
        ),

        MODEL_TENSOR.V_MM_MERGER_FC2: (
            "patch_merge_mlp.linear_2", # minimax-m3
        ),

        MODEL_TENSOR.V_DS_NORM: (
            "model.visual.deepstack_merger_list.{bid}.norm", # deepstack in qwen3vl
        ),

        MODEL_TENSOR.V_DS_FC1: (
            "model.visual.deepstack_merger_list.{bid}.linear_fc1", # deepstack in qwen3vl
        ),

        MODEL_TENSOR.V_DS_FC2: (
            "model.visual.deepstack_merger_list.{bid}.linear_fc2", # deepstack in qwen3vl
        ),

        MODEL_TENSOR.V_MERGER_LN1: (
            "model.vision_tower.vit_merger.layer_norm1", # minicpmv4_6
            "vpm.vit_merger.layer_norm1", # minicpmo5_5
        ),

        MODEL_TENSOR.V_MERGER_ATTN_Q: (
            "model.vision_tower.vit_merger.self_attn.q_proj", # minicpmv4_6
            "vpm.vit_merger.self_attn.q_proj", # minicpmo5_5
        ),

        MODEL_TENSOR.V_MERGER_ATTN_K: (
            "model.vision_tower.vit_merger.self_attn.k_proj", # minicpmv4_6
            "vpm.vit_merger.self_attn.k_proj", # minicpmo5_5
        ),

        MODEL_TENSOR.V_MERGER_ATTN_V: (
            "model.vision_tower.vit_merger.self_attn.v_proj", # minicpmv4_6
            "vpm.vit_merger.self_attn.v_proj", # minicpmo5_5
        ),

        MODEL_TENSOR.V_MERGER_ATTN_O: (
            "model.vision_tower.vit_merger.self_attn.out_proj", # minicpmv4_6
            "vpm.vit_merger.self_attn.out_proj", # minicpmo5_5
        ),

        MODEL_TENSOR.V_MERGER_DS_LN: (
            "model.vision_tower.vit_merger.pre_norm", # minicpmv4_6
            "vpm.vit_merger.pre_norm", # minicpmo5_5
        ),

        MODEL_TENSOR.V_MERGER_DS_UP: (
            "model.vision_tower.vit_merger.linear_1", # minicpmv4_6
            "vpm.vit_merger.linear_1", # minicpmo5_5
        ),

        MODEL_TENSOR.V_MERGER_DS_DOWN: (
            "model.vision_tower.vit_merger.linear_2", # minicpmv4_6
            "vpm.vit_merger.linear_2", # minicpmo5_5
        ),

        MODEL_TENSOR.V_SAM_POS_EMBD: (
            "model.sam_model.pos_embed",
        ),

        MODEL_TENSOR.V_SAM_PATCH_EMBD: (
            "model.sam_model.patch_embed.proj",
        ),

        MODEL_TENSOR.V_SAM_PRE_NORM: (
            "model.sam_model.blocks.{bid}.norm1", # deepstack in qwen3vl
        ),

        MODEL_TENSOR.V_SAM_POST_NORM: (
            "model.sam_model.blocks.{bid}.norm2", # deepstack in qwen3vl
        ),

        MODEL_TENSOR.V_SAM_ATTN_POS_H: (
            "model.sam_model.blocks.{bid}.attn.rel_pos_h",
        ),

        MODEL_TENSOR.V_SAM_ATTN_POS_W: (
            "model.sam_model.blocks.{bid}.attn.rel_pos_w",
        ),

        MODEL_TENSOR.V_SAM_ATTN_QKV: (
            "model.sam_model.blocks.{bid}.attn.qkv",
        ),

        MODEL_TENSOR.V_SAM_ATTN_OUT: (
            "model.sam_model.blocks.{bid}.attn.proj",
        ),

        MODEL_TENSOR.V_SAM_MLP_LIN_1: (
            "model.sam_model.blocks.{bid}.mlp.lin1",
        ),

        MODEL_TENSOR.V_SAM_MLP_LIN_2: (
            "model.sam_model.blocks.{bid}.mlp.lin2",
        ),

        MODEL_TENSOR.V_SAM_NECK: (
            "model.sam_model.neck.{bid}",
        ),

        MODEL_TENSOR.V_SAM_NET_2: (
            "model.sam_model.net_2",
        ),

        MODEL_TENSOR.V_SAM_NET_3: (
            "model.sam_model.net_3",
        ),

        MODEL_TENSOR.V_RESMPL_QUERY_768: (
            "model.qwen2_model.query_768", # Deepseek-OCR-2 qwen2
        ),

        MODEL_TENSOR.V_RESMPL_QUERY_1024: (
            "model.qwen2_model.query_1024", # Deepseek-OCR-2 qwen2
        ),

        MODEL_TENSOR.V_MM_POST_FC_NORM: (
            "model.vision.linear_proj.norm1", # cogvlm
        ),

        MODEL_TENSOR.V_MM_UP: (
            "model.vision.linear_proj.dense_h_to_4h", # cogvlm
            "visual.merger.up_proj", # glm4v
            "model.merger.mlp.0.linear_1", # minicpmv4_6
            "resampler.mlp.0.linear_1", # minicpmo5_5
        ),

        MODEL_TENSOR.V_MM_DOWN: (
            "model.vision.linear_proj.dense_4h_to_h", # cogvlm
            "visual.merger.down_proj", # glm4v
            "model.merger.mlp.0.linear_2", # minicpmv4_6
            "resampler.mlp.0.linear_2", # minicpmo5_5
        ),

        MODEL_TENSOR.V_MM_GATE: (
            "model.vision.linear_proj.gate_proj", # cogvlm
            "visual.merger.gate_proj", # glm4v
        ),

        MODEL_TENSOR.V_TOK_BOI: (
            "model.vision.boi", # cogvlm
        ),

        MODEL_TENSOR.V_TOK_EOI: (
            "model.vision.eoi", # cogvlm
        ),

        MODEL_TENSOR.V_MM_PRE_NORM: (
            "vit.perceive.before_rms", # HunyuanVL
            "vit.perceive.norm",       # hy-v4-flash
        ),

        MODEL_TENSOR.V_TOK_IMG_BEGIN: (
            "vit.perceive.image_begin", # HunyuanVL
        ),

        MODEL_TENSOR.V_TOK_IMG_END: (
            "vit.perceive.image_end", # HunyuanVL
        ),

        MODEL_TENSOR.V_STD_BIAS: (
            "model.vision_tower.std_bias", # gemma4
        ),

        MODEL_TENSOR.V_STD_SCALE: (
            "model.vision_tower.std_scale", # gemma4
        ),

        # For these tensors, bid => projector ID
        MODEL_TENSOR.V_MULTI_PROJ_IMG_POS: (
            "model.layerwise_projectors.{bid}.image_positions", # Granite4 Vision
            "model.spatial_projectors.{bid}.image_positions",   # Granite4 Vision
        ),
        MODEL_TENSOR.V_MULTI_PROJ_QUERY: (
            "model.layerwise_projectors.{bid}.query", # Granite4 Vision
            "model.spatial_projectors.{bid}.query",   # Granite4 Vision
        ),
        MODEL_TENSOR.V_MULTI_PROJ_LINEAR: (
            "model.layerwise_projectors.{bid}.out_linear", # Granite4 Vision
            "model.spatial_projectors.{bid}.out_linear",   # Granite4 Vision
        ),
        MODEL_TENSOR.V_MULTI_PROJ_NORM: (
            "model.layerwise_projectors.{bid}.norm", # Granite4 Vision
            "model.spatial_projectors.{bid}.norm",   # Granite4 Vision
        ),
        MODEL_TENSOR.V_MULTI_PROJ_POST_NORM: (
            "model.layerwise_projectors.{bid}.qformer.layernorm", # Granite4 Vision
            "model.spatial_projectors.{bid}.qformer.layernorm",   # Granite4 Vision
        ),

        # For these tensors, bid => proj-id
        MODEL_TENSOR.V_QF_SELF_ATTN_Q: (
            "model.layerwise_projectors.qformer.encoder.layer.{bid}.attention.attention.query", # Granite4 Vision
            "model.spatial_projectors.qformer.encoder.layer.{bid}.attention.attention.query",   # Granite4 Vision
        ),
        MODEL_TENSOR.V_QF_SELF_ATTN_K: (
            "model.layerwise_projectors.qformer.encoder.layer.{bid}.attention.attention.key", # Granite4 Vision
            "model.spatial_projectors.qformer.encoder.layer.{bid}.attention.attention.key",   # Granite4 Vision
        ),
        MODEL_TENSOR.V_QF_SELF_ATTN_V: (
            "model.layerwise_projectors.qformer.encoder.layer.{bid}.attention.attention.value", # Granite4 Vision
            "model.spatial_projectors.qformer.encoder.layer.{bid}.attention.attention.value",   # Granite4 Vision
        ),
        MODEL_TENSOR.V_QF_SELF_ATTN_O: (
            "model.layerwise_projectors.qformer.encoder.layer.{bid}.attention.output.dense", # Granite4 Vision
            "model.spatial_projectors.qformer.encoder.layer.{bid}.attention.output.dense",   # Granite4 Vision
        ),
        MODEL_TENSOR.V_QF_SELF_ATTN_NORM: (
            "model.layerwise_projectors.qformer.encoder.layer.{bid}.attention.output.LayerNorm", # Granite4 Vision
            "model.spatial_projectors.qformer.encoder.layer.{bid}.attention.output.LayerNorm",   # Granite4 Vision
        ),
        MODEL_TENSOR.V_QF_CROSS_ATTN_Q: (
            "model.layerwise_projectors.qformer.encoder.layer.{bid}.crossattention.attention.query", # Granite4 Vision
            "model.spatial_projectors.qformer.encoder.layer.{bid}.crossattention.attention.query",   # Granite4 Vision
        ),
        MODEL_TENSOR.V_QF_CROSS_ATTN_K: (
            "model.layerwise_projectors.qformer.encoder.layer.{bid}.crossattention.attention.key", # Granite4 Vision
            "model.spatial_projectors.qformer.encoder.layer.{bid}.crossattention.attention.key",   # Granite4 Vision
        ),
        MODEL_TENSOR.V_QF_CROSS_ATTN_V: (
            "model.layerwise_projectors.qformer.encoder.layer.{bid}.crossattention.attention.value", # Granite4 Vision
            "model.spatial_projectors.qformer.encoder.layer.{bid}.crossattention.attention.value",   # Granite4 Vision
        ),
        MODEL_TENSOR.V_QF_CROSS_ATTN_O: (
            "model.layerwise_projectors.qformer.encoder.layer.{bid}.crossattention.output.dense", # Granite4 Vision
            "model.spatial_projectors.qformer.encoder.layer.{bid}.crossattention.output.dense",   # Granite4 Vision
        ),
        MODEL_TENSOR.V_QF_CROSS_ATTN_NORM: (
            "model.layerwise_projectors.qformer.encoder.layer.{bid}.crossattention.output.LayerNorm", # Granite4 Vision
            "model.spatial_projectors.qformer.encoder.layer.{bid}.crossattention.output.LayerNorm",   # Granite4 Vision
        ),
        MODEL_TENSOR.V_QF_FFN_UP: (
            "model.layerwise_projectors.qformer.encoder.layer.{bid}.intermediate_query.dense", # Granite4 Vision
            "model.spatial_projectors.qformer.encoder.layer.{bid}.intermediate_query.dense",   # Granite4 Vision
        ),
        MODEL_TENSOR.V_QF_FFN_DOWN: (
            "model.layerwise_projectors.qformer.encoder.layer.{bid}.output_query.dense", # Granite4 Vision
            "model.spatial_projectors.qformer.encoder.layer.{bid}.output_query.dense",   # Granite4 Vision
        ),
        MODEL_TENSOR.V_QF_FFN_NORM: (
            "model.layerwise_projectors.qformer.encoder.layer.{bid}.output_query.LayerNorm", # Granite4 Vision
            "model.spatial_projectors.qformer.encoder.layer.{bid}.output_query.LayerNorm",   # Granite4 Vision
        ),

        # audio (mtmd)

        MODEL_TENSOR.A_ENC_EMBD_POS: (
            "audio_tower.embed_positions", # ultravox
            "audio_embedding.embedding", # lfm2
        ),

        MODEL_TENSOR.A_ENC_EMBD_NORM: (
            "audio_embedding.embedding_norm", # lfm2
        ),

        MODEL_TENSOR.A_ENC_EMBD_TO_LOGITS: (
            "audio_embedding.to_logits", # lfm2
        ),

        MODEL_TENSOR.A_ENC_CONV1D: (
            "audio_tower.conv{bid}", # ultravox
            "audio_tower.embedder.conv{bid}", # voxtral realtime
            "conformer.pre_encode.conv.{bid}", # lfm2
            "model.audio_tower.subsample_conv_projection.conv_{bid}.conv", # gemma3n
            "conformer.subsample_conv_projection.layer{bid}.conv", # gemma4
            "sound_encoder.encoder.subsampling.layers.{bid}", # parakeet
            "encoder.conv{bid}", # mimo-audio-tokenizer
            "speaker_encoder.blocks.{bid}.conv", # qwen3tts speaker encoder (only bid=0, the stem TDNN)
            "encoder.pre_encode.conv.{bid}", # cohere-asr-v2
        ),

        MODEL_TENSOR.A_ENC_CONV1D_NORM: (
            "conformer.subsample_conv_projection.layer{bid}.norm", # gemma4
        ),

        MODEL_TENSOR.A_ENC_INP_PROJ: (
            "conformer.subsample_conv_projection.input_proj_linear", # gemma4
            "perception.encoder.asr_encoder.pre_encode.proj", # nemotron-transcribe (feature stacking)
            "encoder.input_linear",
        ),

        MODEL_TENSOR.A_ENC_CONV2D: (
            "audio_tower.conv2d{bid}", # qwen3omni
            "audio_encoder.dots_encoder.speech_encoder.conv2d{bid}", # dots3note
        ),

        MODEL_TENSOR.A_ENC_CONV_OUT: (
            "audio_tower.conv_out", # qwen3omni
            "audio_encoder.dots_encoder.speech_encoder.conv_out", # dots3note
            "speaker_encoder.mfa.conv", # qwen3tts speaker encoder: multi-layer feature aggregation
        ),

        MODEL_TENSOR.A_PRE_NORM: (
            "perception.encoder.asr_encoder.embed_norm", # nemotron-transcribe
        ),

        MODEL_TENSOR.A_POST_NORM: (
            "audio_tower.layer_norm", # ultravox
            "audio_tower.norm", # voxtral realtime
            "audio_encoder.dots_encoder.speech_encoder.layer_norm", # dots3note
            "audio_tower.ln_post", # qwen2omni
            "perception.encoder.asr_encoder.final_norm", # nemotron-transcribe
            "encoder.layer_norm", # mimo-audio-tokenizer
            "encoder.lfm.lfm.embedding_norm", # lfm3a
            "encoder.final_norm", # cohere-asr-v2
        ),

        MODEL_TENSOR.A_ENC_ATTN_Q: (
            "semantic_model.encoder.layers.{bid}.attention.q_proj", # reverb (hubert)
            "audio_tower.layers.{bid}.self_attn.q_proj", # ultravox
            "audio_encoder.dots_encoder.speech_encoder.layers.{bid}.self_attn.q_proj", # dots3note
            "conformer.layers.{bid}.self_attn.linear_q", # lfm2
            "encoder.lfm.lfm.layers.{bid}.self_attn.q_proj", # lfm3a
            "conformer.layers.{bid}.attention.attn.q_proj", # gemma3n
            "conformer.layers.{bid}.self_attn.q_proj", # gemma4
            "sound_encoder.encoder.layers.{bid}.self_attn.q_proj", # parakeet
            "encoder.layers.{bid}.attn.to_q", # granite_speech
            "encoder.layers.{bid}.self_attn.q_proj", # mimo-audio-tokenizer
            "encoder.layers.{bid}.self_attn.linear_q", # cohere-asr-v2
        ),

        MODEL_TENSOR.A_ENC_ATTN_K: (
            "semantic_model.encoder.layers.{bid}.attention.k_proj", # reverb (hubert)
            "audio_tower.layers.{bid}.self_attn.k_proj", # ultravox
            "audio_encoder.dots_encoder.speech_encoder.layers.{bid}.self_attn.k_proj", # dots3note
            "conformer.layers.{bid}.self_attn.linear_k", # lfm2
            "encoder.lfm.lfm.layers.{bid}.self_attn.k_proj", # lfm3a
            "conformer.layers.{bid}.attention.attn.k_proj", # gemma3n
            "conformer.layers.{bid}.self_attn.k_proj", # gemma4
            "sound_encoder.encoder.layers.{bid}.self_attn.k_proj", # parakeet
            "encoder.layers.{bid}.attn.to_k", # granite_speech (split from to_kv)
            "encoder.layers.{bid}.self_attn.k_proj", # mimo-audio-tokenizer
            "encoder.layers.{bid}.self_attn.linear_k", # cohere-asr-v2
        ),

        MODEL_TENSOR.A_ENC_ATTN_V: (
            "semantic_model.encoder.layers.{bid}.attention.v_proj", # reverb (hubert)
            "audio_tower.layers.{bid}.self_attn.v_proj", # ultravox
            "audio_encoder.dots_encoder.speech_encoder.layers.{bid}.self_attn.v_proj", # dots3note
            "conformer.layers.{bid}.self_attn.linear_v", # lfm2
            "encoder.lfm.lfm.layers.{bid}.self_attn.v_proj", # lfm3a
            "conformer.layers.{bid}.attention.attn.v_proj", # gemma3n
            "conformer.layers.{bid}.self_attn.v_proj", # gemma4
            "sound_encoder.encoder.layers.{bid}.self_attn.v_proj", # parakeet
            "encoder.layers.{bid}.attn.to_v", # granite_speech (split from to_kv)
            "encoder.layers.{bid}.self_attn.v_proj", # mimo-audio-tokenizer
            "encoder.layers.{bid}.self_attn.linear_v", # cohere-asr-v2
        ),

        MODEL_TENSOR.A_ENC_ATTN_Q_NORM: (
            "encoder.lfm.lfm.layers.{bid}.self_attn.q_layernorm", # lfm3a
            "perception.encoder.asr_encoder.layers.{bid}.attn.q_norm", # nemotron-transcribe
            "encoder.layers.{bid}.self_attn.q_norm", # cohere-asr-v2
        ),

        MODEL_TENSOR.A_ENC_ATTN_K_NORM: (
            "encoder.lfm.lfm.layers.{bid}.self_attn.k_layernorm", # lfm3a
            "perception.encoder.asr_encoder.layers.{bid}.attn.k_norm", # nemotron-transcribe
            "encoder.layers.{bid}.self_attn.k_norm", # cohere-asr-v2
        ),

        MODEL_TENSOR.A_ENC_ATTN_K_REL: (
            "conformer.layers.{bid}.self_attn.relative_k_proj", # gemma4
        ),

        MODEL_TENSOR.A_ENC_ATTN_POST_NORM: (
            "conformer.layers.{bid}.norm_post_attn", # gemma4
        ),

        MODEL_TENSOR.A_ENC_ATTN_PRE_NORM: (
            "conformer.layers.{bid}.norm_pre_attn", # gemma4
        ),

        MODEL_TENSOR.A_ENC_PER_DIM_SCALE: (
            "conformer.layers.{bid}.attention.attn.per_dim_scale", # gemma3n
            "conformer.layers.{bid}.self_attn.per_dim_scale", # gemma3n
        ),

        MODEL_TENSOR.A_ENC_LAYER_PRE_NORM: (
            "conformer.layers.{bid}.norm", # gemma3n
        ),

        MODEL_TENSOR.A_ENC_INPUT_NORM: (
            "semantic_model.encoder.layers.{bid}.layer_norm", # reverb (hubert)
            "audio_tower.layers.{bid}.self_attn_layer_norm", # ultravox
            "audio_encoder.dots_encoder.speech_encoder.layers.{bid}.self_attn_layer_norm", # dots3note
            "conformer.layers.{bid}.norm_self_att", # lfm2
            "encoder.lfm.lfm.layers.{bid}.operator_norm", # lfm3a
            "conformer.layers.{bid}.attention.pre_attn_norm", # gemma3n
            "sound_encoder.encoder.layers.{bid}.norm_self_att", # parakeet
            "perception.encoder.asr_encoder.layers.{bid}.norm1", # nemotron-transcribe
            "encoder.layers.{bid}.attn.pre_norm", # granite_speech
            "encoder.layers.{bid}.self_attn_layer_norm", # mimo-audio-tokenizer
            "encoder.layers.{bid}.norm_self_att", # cohere-asr-v2
        ),

        MODEL_TENSOR.A_ENC_OUTPUT: (
            "semantic_model.encoder.layers.{bid}.attention.out_proj", # reverb (hubert)
            "audio_tower.layers.{bid}.self_attn.out_proj", # ultravox
            "audio_tower.layers.{bid}.self_attn.o_proj", # voxtral realtime
            "audio_encoder.dots_encoder.speech_encoder.layers.{bid}.self_attn.out_proj", # dots3note
            "conformer.layers.{bid}.self_attn.linear_out", # lfm2
            "encoder.lfm.lfm.layers.{bid}.self_attn.out_proj", # lfm3a
            "conformer.layers.{bid}.attention.post", # gemma3n
            "conformer.layers.{bid}.self_attn.post", # gemma4
            "sound_encoder.encoder.layers.{bid}.self_attn.o_proj", # parakeet
            "perception.encoder.asr_encoder.layers.{bid}.attn.out_proj", # nemotron-transcribe
            "encoder.layers.{bid}.attn.to_out", # granite_speech
            "encoder.layers.{bid}.self_attn.out_proj", # mimo-audio-tokenizer
            "encoder.layers.{bid}.self_attn.linear_out", # cohere-asr-v2
        ),

        MODEL_TENSOR.A_ENC_OUTPUT_NORM: (
            "semantic_model.encoder.layers.{bid}.final_layer_norm", # reverb (hubert)
            "audio_tower.layers.{bid}.final_layer_norm", # ultravox
            "audio_encoder.dots_encoder.speech_encoder.layers.{bid}.final_layer_norm", # dots3note
            "conformer.layers.{bid}.norm_out", # lfm2
            "encoder.lfm.lfm.layers.{bid}.ffn_norm", # lfm3a
            "conformer.layers.{bid}.attention.post_norm", # gemma3n
            "sound_encoder.encoder.layers.{bid}.norm_out", # parakeet
            "perception.encoder.asr_encoder.layers.{bid}.norm2", # nemotron-transcribe
            "encoder.layers.{bid}.post_norm", # granite_speech
            "encoder.layers.{bid}.final_layer_norm", # mimo-audio-tokenizer
        ),

        MODEL_TENSOR.A_ENC_FFN_NORM: (
            "conformer.layers.{bid}.norm_feed_forward1", # lfm2
            "conformer.layers.{bid}.ffw_layer_start.pre_layer_norm", # gemma3n
            "conformer.layers.{bid}.feed_forward1.pre_layer_norm", # gemma4
            "sound_encoder.encoder.layers.{bid}.norm_feed_forward1", # parakeet
            "encoder.layers.{bid}.ff1.pre_norm", # granite_speech
            "encoder.layers.{bid}.norm_feed_forward1", # cohere-asr-v2
        ),

        MODEL_TENSOR.A_ENC_FFN_POST_NORM: (
            "conformer.layers.{bid}.ffw_layer_start.post_layer_norm", # gemma3n
            "conformer.layers.{bid}.feed_forward1.post_layer_norm", # gemma4
        ),

        MODEL_TENSOR.A_ENC_FFN_SCALE: (
            "conformer.layers.{bid}.ffw_layer_start.post_layer_scale", # gemma3n
        ),

        MODEL_TENSOR.A_ENC_FFN_UP: (
            "semantic_model.encoder.layers.{bid}.feed_forward.intermediate_dense", # reverb (hubert)
            "audio_encoder.dots_encoder.speech_encoder.layers.{bid}.fc1_up", # dots3note (split from fc1 in conversion code)
            "audio_tower.layers.{bid}.fc1", # ultravox
            "audio_tower.layers.{bid}.mlp.up_proj", # voxtral realtime
            "conformer.layers.{bid}.feed_forward1.linear1", # lfm2
            "encoder.lfm.lfm.layers.{bid}.feed_forward.w3", # lfm3a
            "conformer.layers.{bid}.ffw_layer_start.ffw_layer_1", # gemma3n
            "conformer.layers.{bid}.feed_forward1.ffw_layer_1", # gemma4
            "sound_encoder.encoder.layers.{bid}.feed_forward1.linear1", # parakeet
            "perception.encoder.asr_encoder.layers.{bid}.ffn.net.0", # nemotron-transcribe
            "encoder.layers.{bid}.ff1.up_proj", # granite_speech
            "encoder.layers.{bid}.fc1", # mimo-audio-tokenizer
            "encoder.layers.{bid}.feed_forward1.up_proj", # cohere-asr-v2
        ),

        MODEL_TENSOR.A_ENC_FFN_GATE: (
            "audio_encoder.dots_encoder.speech_encoder.layers.{bid}.fc1_gate", # dots3note (split from fc1 in conversion code)
            "encoder.lfm.lfm.layers.{bid}.feed_forward.w1", # lfm3a
            "audio_tower.layers.{bid}.mlp.gate_proj", # voxtral realtime
            "encoder.layers.{bid}.feed_forward1.gate_proj", # cohere-asr-v2
        ),

        MODEL_TENSOR.A_ENC_FFN_DOWN: (
            "semantic_model.encoder.layers.{bid}.feed_forward.output_dense", # reverb (hubert)
            "audio_encoder.dots_encoder.speech_encoder.layers.{bid}.fc2", # dots3note
            "audio_tower.layers.{bid}.fc2", # ultravox
            "audio_tower.layers.{bid}.mlp.down_proj", # voxtral realtime
            "conformer.layers.{bid}.feed_forward1.linear2", # lfm2
            "encoder.lfm.lfm.layers.{bid}.feed_forward.w2", # lfm3a
            "conformer.layers.{bid}.ffw_layer_start.ffw_layer_2", # gemma3n
            "conformer.layers.{bid}.feed_forward1.ffw_layer_2", # gemma4
            "sound_encoder.encoder.layers.{bid}.feed_forward1.linear2", # parakeet
            "perception.encoder.asr_encoder.layers.{bid}.ffn.net.3", # nemotron-transcribe
            "encoder.layers.{bid}.ff1.down_proj", # granite_speech
            "encoder.layers.{bid}.fc2", # mimo-audio-tokenizer
            "encoder.layers.{bid}.feed_forward1.down_proj", # cohere-asr-v2
        ),

        MODEL_TENSOR.A_ENC_FFN_UP_1: (
            "conformer.layers.{bid}.feed_forward2.linear1", # lfm2
            "conformer.layers.{bid}.ffw_layer_end.ffw_layer_1", # gemma3n
            "conformer.layers.{bid}.feed_forward2.ffw_layer_1", # gemma4
            "sound_encoder.encoder.layers.{bid}.feed_forward2.linear1", # parakeet
            "encoder.layers.{bid}.ff2.up_proj", # granite_speech
            "encoder.layers.{bid}.feed_forward2.up_proj", # cohere-asr-v2
        ),

        MODEL_TENSOR.A_ENC_FFN_GATE_1: (
            "encoder.layers.{bid}.feed_forward2.gate_proj", # cohere-asr-v2
        ),

        MODEL_TENSOR.A_ENC_FFN_DOWN_1: (
            "conformer.layers.{bid}.feed_forward2.linear2", # lfm2
            "conformer.layers.{bid}.ffw_layer_end.ffw_layer_2", # gemma3n
            "conformer.layers.{bid}.feed_forward2.ffw_layer_2", # gemma4
            "sound_encoder.encoder.layers.{bid}.feed_forward2.linear2", # parakeet
            "encoder.layers.{bid}.ff2.down_proj", # granite_speech
            "encoder.layers.{bid}.feed_forward2.down_proj", # cohere-asr-v2
        ),

        MODEL_TENSOR.A_ENC_FFN_NORM_1: (
            "conformer.layers.{bid}.norm_feed_forward2", # lfm2
            "conformer.layers.{bid}.ffw_layer_end.pre_layer_norm", # gemma3n
            "conformer.layers.{bid}.feed_forward2.pre_layer_norm", # gemma4
            "sound_encoder.encoder.layers.{bid}.norm_feed_forward2", # parakeet
            "encoder.layers.{bid}.ff2.pre_norm", # granite_speech
            "encoder.layers.{bid}.norm_feed_forward2", # cohere-asr-v2
        ),

        MODEL_TENSOR.A_ENC_DOWNSAMPLE_CONV: (
            "encoder.down_sample_layer.0", # mimo-audio-tokenizer
            "audio_encoder_proj.temporal", # higgs-audio
        ),

        MODEL_TENSOR.A_ENC_DOWNSAMPLE_NORM: (
            "encoder.down_sample_norm", # mimo-audio-tokenizer
        ),

        # note: the raw per-quantizer "encoder.quantizer.vq.layers.{i}._codebook.embed"
        # tensors are merged (padded + stacked, like MoE experts) into this single 3D
        # tensor in conversion code, so no raw-name mapping is registered here.
        MODEL_TENSOR.A_ENC_RVQ_CODEBOOK: (),

        MODEL_TENSOR.A_ENC_FFN_POST_NORM_1: (
            "conformer.layers.{bid}.ffw_layer_end.post_layer_norm", # gemma3n
            "conformer.layers.{bid}.feed_forward2.post_layer_norm", # gemma4
        ),

        MODEL_TENSOR.A_ENC_FFN_SCALE_1: (
            "conformer.layers.{bid}.ffw_layer_end.post_layer_scale", # gemma3n
        ),

        MODEL_TENSOR.A_ENC_LINEAR_POS: (
            "conformer.layers.{bid}.self_attn.linear_pos", # lfm2
            "conformer.layers.{bid}.attention.attn.relative_position_embedding.pos_proj", # gemma3n
            "sound_encoder.encoder.layers.{bid}.self_attn.relative_k_proj", # parakeet
        ),

        MODEL_TENSOR.A_ENC_POS_BIAS_U: (
            "conformer.layers.{bid}.self_attn.pos_bias_u", # lfm2
            "sound_encoder.encoder.layers.{bid}.self_attn.bias_u", # parakeet
        ),

        MODEL_TENSOR.A_ENC_POS_BIAS_V: (
            "conformer.layers.{bid}.self_attn.pos_bias_v", # lfm2
            "sound_encoder.encoder.layers.{bid}.self_attn.bias_v", # parakeet
        ),

        MODEL_TENSOR.A_ENC_OUT: (
            "conformer.pre_encode.out", # lfm2
            "model.audio_tower.subsample_conv_projection.input_proj_linear", # gemma3n (note: it should be A_ENC_INP_PROJ, this is a mistake; it should be corrected in C++ code when it's supported)
            "conformer.output_proj", # gemma4
            "sound_encoder.encoder.subsampling.linear", # parakeet
            "encoder.pre_encode.out", # cohere-asr-v2
        ),

        # note: some tensors below has "audio." pseudo-prefix, to prevent conflicts with vision tensors
        # this prefix is added in the conversion code in modify_tensors()

        MODEL_TENSOR.A_MMPROJ: (
            "audio.multi_modal_projector.linear_{bid}", # ultravox, meralion
            "audio_encoder.audio_adapter.proj.{bid}", # dots3note (proj.1, proj.3)
            "audio_adapter.model.{bid}", # lfm2
            "mlp.model.{bid}", # lfm3a
            "audio_tower.proj{bid}", # qwen3omni
            "sound_projection.linear{bid}", # parakeet (linear1, linear2)
            "audio_encoder_proj.linear{bid}", # higgs-audio (linear1, linear2)
        ),

        MODEL_TENSOR.A_MMPROJ_FC: (
            "audio.multi_modal_projector.linear", # qwen2audio
            "audio_tower.proj", # qwen2omni
            "model.audio_tower.output_proj", # gemma4
            "speaker_encoder.fc", # qwen3tts speaker encoder: final speaker embedding projection
            "perception.proj", # nemotron-transcribe
            "transf_decoder._decoder.encoder_bridge", # cohere-asr-v2
        ),

        MODEL_TENSOR.A_MM_NORM_PRE: (
            "audio.multi_modal_projector.ln_pre", # ultravox
            "audio_encoder.audio_adapter.proj.0", # dots3note
            "sound_projection.norm", # parakeet
        ),

        MODEL_TENSOR.A_MM_NORM_MID: (
            "audio.multi_modal_projector.ln_mid", # ultravox
        ),

        # note: the raw per-channel "speech_embeddings.{i}" tensors are merged
        # (stacked, like MoE experts) into this single 3D tensor in conversion
        # code, so no raw-name mapping is registered here.
        MODEL_TENSOR.A_MM_CODE_EMBD: (),

        MODEL_TENSOR.A_MM_LOCAL_ATTN_Q: (
            "audio_encoder.input_local_transformer.layers.{bid}.self_attn.q_proj", # mimo-v2.5
        ),
        MODEL_TENSOR.A_MM_LOCAL_ATTN_K: (
            "audio_encoder.input_local_transformer.layers.{bid}.self_attn.k_proj", # mimo-v2.5
        ),
        MODEL_TENSOR.A_MM_LOCAL_ATTN_V: (
            "audio_encoder.input_local_transformer.layers.{bid}.self_attn.v_proj", # mimo-v2.5
        ),
        MODEL_TENSOR.A_MM_LOCAL_ATTN_OUT: (
            "audio_encoder.input_local_transformer.layers.{bid}.self_attn.o_proj", # mimo-v2.5
        ),
        MODEL_TENSOR.A_MM_LOCAL_FFN_GATE: (
            "audio_encoder.input_local_transformer.layers.{bid}.mlp.gate_proj", # mimo-v2.5
        ),
        MODEL_TENSOR.A_MM_LOCAL_FFN_UP: (
            "audio_encoder.input_local_transformer.layers.{bid}.mlp.up_proj", # mimo-v2.5
        ),
        MODEL_TENSOR.A_MM_LOCAL_FFN_DOWN: (
            "audio_encoder.input_local_transformer.layers.{bid}.mlp.down_proj", # mimo-v2.5
        ),
        MODEL_TENSOR.A_MM_LOCAL_LN1: (
            "audio_encoder.input_local_transformer.layers.{bid}.input_layernorm", # mimo-v2.5
        ),
        MODEL_TENSOR.A_MM_LOCAL_LN2: (
            "audio_encoder.input_local_transformer.layers.{bid}.post_attention_layernorm", # mimo-v2.5
        ),
        MODEL_TENSOR.A_MM_LOCAL_NORM: (
            "audio_encoder.input_local_transformer.norm", # mimo-v2.5
        ),

        MODEL_TENSOR.A_ENC_CONV_DW: (
            "conformer.layers.{bid}.conv.depthwise_conv", # lfm2
            "encoder.lfm.lfm.layers.{bid}.conv.conv", # lfm3a
            "conformer.layers.{bid}.lconv1d.depthwise_conv1d", # gemma3n
            "sound_encoder.encoder.layers.{bid}.conv.depthwise_conv", # parakeet
            "encoder.layers.{bid}.conv.depth_conv.conv", # granite_speech
            "encoder.layers.{bid}.conv.depthwise_conv", # cohere-asr-v2
        ),

        MODEL_TENSOR.A_ENC_CONV_NORM: (
            "conformer.layers.{bid}.conv.batch_norm", # lfm2
            "conformer.layers.{bid}.lconv1d.pre_layer_norm", # gemma3n
            "sound_encoder.encoder.layers.{bid}.conv.norm", # parakeet
            "encoder.layers.{bid}.conv.batch_norm", # granite_speech
        ),

        MODEL_TENSOR.A_ENC_CONV_NORM_MEAN: (
            "sound_encoder.encoder.layers.{bid}.conv.norm.running_mean", # parakeet
        ),

        MODEL_TENSOR.A_ENC_CONV_NORM_VAR: (
            "sound_encoder.encoder.layers.{bid}.conv.norm.running_var", # parakeet
        ),

        MODEL_TENSOR.A_ENC_CONV_PW1: (
            "conformer.layers.{bid}.conv.pointwise_conv1", # lfm2
            "encoder.lfm.lfm.layers.{bid}.conv.in_proj", # lfm3a
            "conformer.layers.{bid}.lconv1d.linear_start", # gemma3n
            "sound_encoder.encoder.layers.{bid}.conv.pointwise_conv1", # parakeet
            "encoder.layers.{bid}.conv.up_conv", # granite_speech
            "speaker_encoder.blocks.{bid}.tdnn1.conv", # qwen3tts speaker encoder
            "encoder.layers.{bid}.conv.pointwise_conv1", # cohere-asr-v2
        ),

        MODEL_TENSOR.A_ENC_CONV_PW2: (
            "conformer.layers.{bid}.conv.pointwise_conv2", # lfm2
            "encoder.lfm.lfm.layers.{bid}.conv.out_proj", # lfm3a
            "conformer.layers.{bid}.lconv1d.linear_end", # gemma3n
            "sound_encoder.encoder.layers.{bid}.conv.pointwise_conv2", # parakeet
            "encoder.layers.{bid}.conv.down_conv", # granite_speech
            "speaker_encoder.blocks.{bid}.tdnn2.conv", # qwen3tts speaker encoder
            "encoder.layers.{bid}.conv.pointwise_conv2", # cohere-asr-v2
        ),

        MODEL_TENSOR.A_ENC_SE_CONV1: (
            "speaker_encoder.blocks.{bid}.se_block.conv1", # qwen3tts
        ),

        MODEL_TENSOR.A_ENC_SE_CONV2: (
            "speaker_encoder.blocks.{bid}.se_block.conv2", # qwen3tts
        ),

        MODEL_TENSOR.A_ENC_ASP_ATTN: (
            "speaker_encoder.asp.conv", # qwen3tts
        ),

        MODEL_TENSOR.A_ENC_ASP_TDNN: (
            "speaker_encoder.asp.tdnn.conv", # qwen3tts
        ),

        MODEL_TENSOR.A_ENC_NORM_CONV: (
            "conformer.layers.{bid}.norm_conv", # lfm2
            "conformer.layers.{bid}.lconv1d.conv_norm", # gemma3n
            "sound_encoder.encoder.layers.{bid}.norm_conv", # parakeet
            "encoder.layers.{bid}.conv.norm", # granite_speech
            "encoder.layers.{bid}.norm_conv", # cohere-asr-v2
        ),

        MODEL_TENSOR.A_PER_DIM_K_SCALE: (
            "conformer.layers.{bid}.attention.attn.per_dim_key_scale", # gemma4
        ),

        MODEL_TENSOR.A_PER_DIM_SCALE: (
            "conformer.layers.{bid}.attention.attn.per_dim_scale", # gemma4
        ),

        MODEL_TENSOR.A_ENC_MEL_FILTERS: (
            "sound_encoder.encoder.feature_extractor.featurizer.fb", # parakeet
            "perception.preprocessor.featurizer.fb", # nemotron-transcribe
        ),

        MODEL_TENSOR.A_ENC_WINDOW: (
            "sound_encoder.encoder.feature_extractor.featurizer.window", # parakeet
            "perception.preprocessor.featurizer.window", # nemotron-transcribe
        ),

        MODEL_TENSOR.A_ENC_ATTN_QKV: (
            "perception.encoder.asr_encoder.layers.{bid}.attn.w_qkv", # nemotron-transcribe
        ),

        MODEL_TENSOR.A_SPK_INP_PROJ: (
            "perception.encoder.diarization_model.encoder.pre_encode.proj", # nemotron-transcribe
        ),

        MODEL_TENSOR.A_SPK_PRE_NORM: (
            "perception.encoder.diarization_model.encoder.embed_norm", # nemotron-transcribe
        ),

        MODEL_TENSOR.A_SPK_POST_NORM: (
            "perception.encoder.diarization_model.encoder.final_norm", # nemotron-transcribe
        ),

        MODEL_TENSOR.A_SPK_ATTN_NORM: (
            "perception.encoder.diarization_model.encoder.layers.{bid}.norm1", # nemotron-transcribe
        ),

        MODEL_TENSOR.A_SPK_ATTN_QKV: (
            "perception.encoder.diarization_model.encoder.layers.{bid}.attn.w_qkv", # nemotron-transcribe
        ),

        MODEL_TENSOR.A_SPK_ATTN_OUT: (
            "perception.encoder.diarization_model.encoder.layers.{bid}.attn.out_proj", # nemotron-transcribe
        ),

        MODEL_TENSOR.A_SPK_FFN_NORM: (
            "perception.encoder.diarization_model.encoder.layers.{bid}.norm2", # nemotron-transcribe
        ),

        MODEL_TENSOR.A_SPK_FFN_UP: (
            "perception.encoder.diarization_model.encoder.layers.{bid}.ffn.net.0", # nemotron-transcribe
        ),

        MODEL_TENSOR.A_SPK_FFN_DOWN: (
            "perception.encoder.diarization_model.encoder.layers.{bid}.ffn.net.3", # nemotron-transcribe
        ),

        MODEL_TENSOR.A_SPK_HEAD_PROJ: (
            "perception.encoder.diarization_model.sortformer_modules.encoder_proj", # nemotron-transcribe
        ),

        MODEL_TENSOR.A_SPK_HEAD_UPSAMPLE: (
            "perception.encoder.diarization_model.sortformer_modules.subpixel_upsample", # nemotron-transcribe
        ),

        MODEL_TENSOR.A_SPK_HEAD_FC1: (
            "perception.encoder.diarization_model.sortformer_modules.first_hidden_to_hidden", # nemotron-transcribe
        ),

        MODEL_TENSOR.A_SPK_HEAD_FC2: (
            "perception.encoder.diarization_model.sortformer_modules.single_hidden_to_spks", # nemotron-transcribe
        ),

        MODEL_TENSOR.A_SPK_SIL_EMB: (
            "perception.encoder.diarization_model.sortformer_modules.learnable_sil_emb", # nemotron-transcribe
        ),

        MODEL_TENSOR.A_FUSION_ASR_NORM: (
            "perception.encoder.asr_norm", # nemotron-transcribe
        ),

        MODEL_TENSOR.A_FUSION_SPK_NORM: (
            "perception.encoder.diar_norm", # nemotron-transcribe
        ),

        # generated in conversion code (nemotron-transcribe)
        MODEL_TENSOR.A_FUSION_SPK_KERNEL: (),

        MODEL_TENSOR.A_MM_EMBEDDING: (
            "model.embed_audio.embedding", # gemma3n
        ),
        MODEL_TENSOR.A_MM_HARD_EMB_NORM: (
            "model.embed_audio.hard_embedding_norm", # gemma3n
        ),
        MODEL_TENSOR.A_MM_INP_PROJ: (
            "model.embed_audio.embedding_projection", # gemma3n
        ),
        MODEL_TENSOR.A_MM_SOFT_EMB_NORM: (
            "model.embed_audio.soft_embedding_norm", # gemma3n
        ),

        MODEL_TENSOR.A_ENC_ATTN_REL_POS_EMB: (
            "encoder.layers.{bid}.attn.rel_pos_emb.weight",
        ),

        MODEL_TENSOR.A_QF_SELF_ATTN_Q: (
            "projector.qformer.encoder.layer.{bid}.attention.attention.query",
        ),

        MODEL_TENSOR.A_QF_SELF_ATTN_K: (
            "projector.qformer.encoder.layer.{bid}.attention.attention.key",
        ),

        MODEL_TENSOR.A_QF_SELF_ATTN_V: (
            "projector.qformer.encoder.layer.{bid}.attention.attention.value",
        ),

        MODEL_TENSOR.A_QF_SELF_ATTN_O: (
            "projector.qformer.encoder.layer.{bid}.attention.output.dense",
        ),

        MODEL_TENSOR.A_QF_SELF_ATTN_NORM: (
            "projector.qformer.encoder.layer.{bid}.attention.output.LayerNorm",
        ),

        MODEL_TENSOR.A_QF_CROSS_ATTN_Q: (
            "projector.qformer.encoder.layer.{bid}.crossattention.attention.query",
        ),

        MODEL_TENSOR.A_QF_CROSS_ATTN_K: (
            "projector.qformer.encoder.layer.{bid}.crossattention.attention.key",
        ),

        MODEL_TENSOR.A_QF_CROSS_ATTN_V: (
            "projector.qformer.encoder.layer.{bid}.crossattention.attention.value",
        ),

        MODEL_TENSOR.A_QF_CROSS_ATTN_O: (
            "projector.qformer.encoder.layer.{bid}.crossattention.output.dense",
        ),

        MODEL_TENSOR.A_QF_CROSS_ATTN_NORM: (
            "projector.qformer.encoder.layer.{bid}.crossattention.output.LayerNorm",
        ),

        MODEL_TENSOR.A_QF_FFN_UP: (
            "projector.qformer.encoder.layer.{bid}.intermediate_query.dense",
        ),

        MODEL_TENSOR.A_QF_FFN_DOWN: (
            "projector.qformer.encoder.layer.{bid}.output_query.dense",
        ),

        MODEL_TENSOR.A_QF_FFN_NORM: (
            "projector.qformer.encoder.layer.{bid}.output_query.LayerNorm",
        ),

        # NextN/MTP tensors
        MODEL_TENSOR.NEXTN_PROJ_PRE: (
            "pre_projection",
        ),

        MODEL_TENSOR.NEXTN_PROJ_POST: (
            "post_projection",
        ),

        MODEL_TENSOR.NEXTN_EH_PROJ: (
            "model.layers.{bid}.eh_proj",
        ),

        MODEL_TENSOR.NEXTN_EMBED_TOKENS: (
            "model.layers.{bid}.embed_tokens",
        ),

        MODEL_TENSOR.NEXTN_ENORM: (
            "model.layers.{bid}.enorm",
        ),

        MODEL_TENSOR.NEXTN_HNORM: (
            "model.layers.{bid}.hnorm",
        ),

        MODEL_TENSOR.NEXTN_SHARED_HEAD_HEAD: (
            "model.layers.{bid}.shared_head.head",
        ),

        MODEL_TENSOR.NEXTN_SHARED_HEAD_NORM: (
            "model.layers.{bid}.shared_head.norm",
        ),

        MODEL_TENSOR.ATTN_V_GATE: (
            "model.layers.{bid}.self_attn.v_router",  # k2-horizon
        ),

        MODEL_TENSOR.ATTN_V_EXP: (
            "model.layers.{bid}.self_attn.v_experts",  # k2-horizon
        ),
    }

    # architecture-specific block mappings
    arch_block_mappings_cfg: dict[MODEL_ARCH, dict[MODEL_TENSOR, tuple[str, ...]]] = {
        MODEL_ARCH.RIVER1: {
            MODEL_TENSOR.ATTN_Q:              ("layers.{bid}.attn.w_q",),
            MODEL_TENSOR.ATTN_K:              ("layers.{bid}.attn.w_k",),
            MODEL_TENSOR.ATTN_V:              ("layers.{bid}.attn.w_v",),
            MODEL_TENSOR.ATTN_OUT:            ("layers.{bid}.attn.w_o",),
            MODEL_TENSOR.ATTN_KV_A_MQA:       ("layers.{bid}.attn.w_c",),
            MODEL_TENSOR.ATTN_GATE:           ("layers.{bid}.attn.attn_gate",),
            MODEL_TENSOR.ATTN_K_CONV:         ("layers.{bid}.attn.sconv_k",),
            MODEL_TENSOR.ATTN_POST_CONV:      ("layers.{bid}.sconv_attn",),
            MODEL_TENSOR.FFN_POST_CONV:       ("layers.{bid}.sconv_mlp",),
            MODEL_TENSOR.FFN_GATE_INP:        ("layers.{bid}.mlp.router",),
            MODEL_TENSOR.FFN_EXP_PROBS_B:     ("layers.{bid}.mlp.router_bias",),
            MODEL_TENSOR.MOE_LATENT_DOWN:     ("layers.{bid}.mlp.w_latent_down",),
            MODEL_TENSOR.MOE_LATENT_UP:       ("layers.{bid}.mlp.w_latent_up",),
            MODEL_TENSOR.FFN_NORM_EXP:        ("layers.{bid}.mlp.latent_norm",),
            MODEL_TENSOR.ENGRAM_KV:           ("layers.{bid}.engram.wkv",),
            MODEL_TENSOR.ENGRAM_GATE:         ("layers.{bid}.engram.gate",),
            MODEL_TENSOR.FFN_GATE_EXP:        ("layers.{bid}.mlp.expert_mlp.w_gate",),
            MODEL_TENSOR.FFN_GATE_SHEXP:      ("layers.{bid}.shared.w_gate",),
            MODEL_TENSOR.FFN_UP_EXP:          ("layers.{bid}.mlp.expert_mlp.w_up",),
            MODEL_TENSOR.FFN_UP_SHEXP:        ("layers.{bid}.shared.w_up",),
            MODEL_TENSOR.FFN_DOWN_EXP:        ("layers.{bid}.mlp.expert_mlp.w_down",),
            MODEL_TENSOR.FFN_DOWN_SHEXP:      ("layers.{bid}.shared.w_down",),
            MODEL_TENSOR.ATTN_NORM:           ("layers.{bid}.attn.norm",),
            MODEL_TENSOR.HC_ATTN_FN:          ("layers.{bid}.attn.mhc.projection",),
            MODEL_TENSOR.HC_ATTN_BASE:        ("layers.{bid}.attn.mhc.base",),
            MODEL_TENSOR.HC_ATTN_SCALE:       ("layers.{bid}.attn.mhc.scale",),
            MODEL_TENSOR.FFN_NORM:            ("layers.{bid}.mlp.norm",),
            MODEL_TENSOR.HC_FFN_FN:           ("layers.{bid}.mlp.mhc.projection",),
            MODEL_TENSOR.HC_FFN_BASE:         ("layers.{bid}.mlp.mhc.base",),
            MODEL_TENSOR.HC_FFN_SCALE:        ("layers.{bid}.mlp.mhc.scale",),
            MODEL_TENSOR.ATTN_NORM_DOWN:      ("layers.{bid}.attn.gated_norm.w_down",),
            MODEL_TENSOR.ATTN_NORM_UP:        ("layers.{bid}.attn.gated_norm.w_up",),
            MODEL_TENSOR.FFN_NORM_DOWN:       ("layers.{bid}.mlp.gated_norm.w_down",),
            MODEL_TENSOR.FFN_NORM_UP:         ("layers.{bid}.mlp.gated_norm.w_up",),
            MODEL_TENSOR.ENGRAM_TABLE:        ("layers.{bid}.engram.table",),
        },
        MODEL_ARCH.HY_V4_NEXT_DFLY: {
            MODEL_TENSOR.ATTN_NORM:       ("model.dfly_layers.{bid}.input_layernorm",),
            MODEL_TENSOR.ATTN_SINKS:      ("model.dfly_layers.{bid}.self_attn.learnable_sink_param",),
            MODEL_TENSOR.ATTN_Q_A:        ("model.dfly_layers.{bid}.self_attn.q_a_proj",),
            MODEL_TENSOR.ATTN_Q_A_NORM:   ("model.dfly_layers.{bid}.self_attn.q_a_layernorm",),
            MODEL_TENSOR.ATTN_Q_B:        ("model.dfly_layers.{bid}.self_attn.q_b_proj",),
            MODEL_TENSOR.ATTN_KV_A_MQA:   ("model.dfly_layers.{bid}.self_attn.kv_a_proj_with_mqa",),
            MODEL_TENSOR.ATTN_KV_A_NORM:  ("model.dfly_layers.{bid}.self_attn.kv_a_layernorm",),
            MODEL_TENSOR.ATTN_K_B:        ("model.dfly_layers.{bid}.self_attn.k_b_proj",),
            MODEL_TENSOR.ATTN_V_B:        ("model.dfly_layers.{bid}.self_attn.v_b_proj",),
            MODEL_TENSOR.ATTN_OUT:        ("model.dfly_layers.{bid}.self_attn.o_proj",),
            MODEL_TENSOR.ATTN_GATE:       ("model.dfly_layers.{bid}.self_attn.linear_gate",),
            MODEL_TENSOR.ATTN_POST_NORM:  ("model.dfly_layers.{bid}.self_attn.post_proj_norm",),
            MODEL_TENSOR.FFN_NORM:        ("model.dfly_layers.{bid}.post_attention_layernorm",),
            MODEL_TENSOR.FFN_GATE:        ("model.dfly_layers.{bid}.mlp.gate_proj",),
            MODEL_TENSOR.FFN_DOWN:        ("model.dfly_layers.{bid}.mlp.down_proj",),
            MODEL_TENSOR.FFN_UP:          ("model.dfly_layers.{bid}.mlp.up_proj",),
        },
        MODEL_ARCH.NEMOCHONK: {
            MODEL_TENSOR.HC_ATTN_READ:     ("layers.{bid}.attention_connection.reader.read_logit",),
            MODEL_TENSOR.HC_ATTN_WRITE:    ("layers.{bid}.attention_connection.writer.write_logit",),
            MODEL_TENSOR.HC_ATTN_MIX:      ("layers.{bid}.attention_connection.writer.discount.retention_logit",),
            MODEL_TENSOR.HC_FFN_READ:      ("layers.{bid}.ffn_connection.reader.read_logit",),
            MODEL_TENSOR.HC_FFN_WRITE:     ("layers.{bid}.ffn_connection.writer.write_logit",),
            MODEL_TENSOR.HC_FFN_MIX:       ("layers.{bid}.ffn_connection.writer.discount.retention_logit",),
            MODEL_TENSOR.HC_MOE_READ:      ("layers.{bid}.shortcut_moe_reader.read_logit",),
            MODEL_TENSOR.FFN_PRE_EXP_NORM: ("layers.{bid}.shortcut_moe_pre_norm",),
            MODEL_TENSOR.ATTN_GATE:        ("layers.{bid}.attention.wo_gate",),
            MODEL_TENSOR.SSM_ALPHA:        ("layers.{bid}.attention.w_decay",),
            MODEL_TENSOR.SSM_BETA:         ("layers.{bid}.attention.w_beta",),
            MODEL_TENSOR.SSM_A:            ("layers.{bid}.attention.decay.A_log",),
            MODEL_TENSOR.SSM_DT:           ("layers.{bid}.attention.decay.dt_bias",),
            MODEL_TENSOR.SSM_NORM:         ("layers.{bid}.attention.o_norm",),
            MODEL_TENSOR.SSM_CONV1D:       ("layers.{bid}.attention.conv1d",),
            MODEL_TENSOR.INDEXER_ATTN_Q_B: ("layers.{bid}.attention.indexer.wq_b",),
            MODEL_TENSOR.INDEXER_ATTN_K:   ("layers.{bid}.attention.indexer.wk",),
            MODEL_TENSOR.INDEXER_PROJ:     ("layers.{bid}.attention.indexer.weights_proj",),
            MODEL_TENSOR.INDEXER_K_NORM:   ("layers.{bid}.attention.indexer.k_norm",),
            MODEL_TENSOR.INDEXER_Q_NORM:   ("layers.{bid}.attention.indexer.q_input_norm",),
            MODEL_TENSOR.FFN_UP:           ("layers.{bid}.ffn.ffn.w1",),
            MODEL_TENSOR.FFN_DOWN:         ("layers.{bid}.ffn.ffn.w2",),
            MODEL_TENSOR.FFN_UP_SHEXP:     ("layers.{bid}.shared_experts.w1",),
            MODEL_TENSOR.MOE_LATENT_DOWN:  ("layers.{bid}.routed_expert_down_proj",),
            MODEL_TENSOR.MOE_LATENT_UP:    ("layers.{bid}.routed_expert_up_proj",),
            MODEL_TENSOR.FFN_ROUTED_NORM:  ("layers.{bid}.routed_expert_norm",),
            MODEL_TENSOR.FFN_EXP_PROBS_B:  ("layers.{bid}.router_biases",),
        },
        # local layers keep their attention under mixer.swa, global layers directly under mixer
        # kv_proj and w_gate_up are split by the converter
        MODEL_ARCH.QUARK: {
            MODEL_TENSOR.ATTN_NORM:             ("model.layers.{bid}.norm_mix",),
            MODEL_TENSOR.ATTN_POST_NORM:        ("model.layers.{bid}.post_mix",),
            MODEL_TENSOR.FFN_NORM:              ("model.layers.{bid}.norm_mlp",),
            MODEL_TENSOR.FFN_POST_NORM:         ("model.layers.{bid}.post_mlp",),
            MODEL_TENSOR.ATTN_Q:                ("model.layers.{bid}.mixer.swa.q_proj", "model.layers.{bid}.mixer.q_proj"),
            MODEL_TENSOR.ATTN_K:                ("model.layers.{bid}.mixer.swa.k_proj", "model.layers.{bid}.mixer.k_proj"),
            MODEL_TENSOR.ATTN_V:                ("model.layers.{bid}.mixer.swa.v_proj", "model.layers.{bid}.mixer.v_proj"),
            MODEL_TENSOR.ATTN_OUT:              ("model.layers.{bid}.mixer.swa.o_proj", "model.layers.{bid}.mixer.o_proj"),
            MODEL_TENSOR.ATTN_Q_NORM:           ("model.layers.{bid}.mixer.swa.q_norm", "model.layers.{bid}.mixer.q_norm"),
            MODEL_TENSOR.ATTN_K_NORM:           ("model.layers.{bid}.mixer.swa.k_norm", "model.layers.{bid}.mixer.k_norm"),
            MODEL_TENSOR.ATTN_SINKS:            ("model.layers.{bid}.mixer.swa.sink",),
            MODEL_TENSOR.ATTN_VALUE_RES_Z:      ("model.layers.{bid}.mixer.swa.mgvr.w_z", "model.layers.{bid}.mixer.mgvr.w_z"),
            MODEL_TENSOR.ATTN_VALUE_RES_LAMBDA: ("model.layers.{bid}.mixer.swa.mgvr.lam", "model.layers.{bid}.mixer.mgvr.lam"),
            MODEL_TENSOR.SHORTCONV_CONV:        ("model.layers.{bid}.mixer.conv.conv",),
            MODEL_TENSOR.SHORTCONV_INPROJ:      ("model.layers.{bid}.mixer.conv.in_proj",),
            MODEL_TENSOR.SHORTCONV_OUTPROJ:     ("model.layers.{bid}.mixer.conv.out_proj",),
            MODEL_TENSOR.LOCAL_MIX:             ("model.layers.{bid}.mixer.mix",),
            MODEL_TENSOR.FFN_GATE:              ("model.layers.{bid}.mlp.gate_proj",),
            MODEL_TENSOR.FFN_UP:                ("model.layers.{bid}.mlp.up_proj",),
            MODEL_TENSOR.FFN_DOWN:              ("model.layers.{bid}.mlp.w_down",),
        },
        MODEL_ARCH.ZAYA1: {
            MODEL_TENSOR.ATTN_Q:        ("model.layers.{bid}.self_attn.qkv_proj.q_proj",),
            MODEL_TENSOR.ATTN_K:        ("model.layers.{bid}.self_attn.qkv_proj.k_proj",),
            # the converter joins v_proj_delayed onto v_proj_current, attn_v holds both kv heads
            MODEL_TENSOR.ATTN_V:        ("model.layers.{bid}.self_attn.qkv_proj.v_proj_current",),
            MODEL_TENSOR.SSM_CONV1D:    ("model.layers.{bid}.self_attn.qkv_proj.conv_qk_depthwise",),
            MODEL_TENSOR.CCA_CONV_GRP:  ("model.layers.{bid}.self_attn.qkv_proj.conv_qk_grouped",),
            MODEL_TENSOR.CCA_TEMP:      ("model.layers.{bid}.self_attn.qk_norm.temp",),
            MODEL_TENSOR.FFN_GATE_INP:  ("model.layers.{bid}.mlp.gate.down_proj",),
            MODEL_TENSOR.FFN_EXP_PROBS_B: ("model.layers.{bid}.mlp.gate.balancing_biases",),
            MODEL_TENSOR.ROUTER_EDA:    ("model.layers.{bid}.mlp.gate.router_states_scale",),
            MODEL_TENSOR.ROUTER_NORM:   ("model.layers.{bid}.mlp.gate.router_mlp.norm",),
            MODEL_TENSOR.ROUTER_FC1:    ("model.layers.{bid}.mlp.gate.router_mlp.fc1",),
            MODEL_TENSOR.ROUTER_FC2:    ("model.layers.{bid}.mlp.gate.router_mlp.fc2",),
            MODEL_TENSOR.ROUTER_OUT:    ("model.layers.{bid}.mlp.gate.router_mlp.out_proj",),
        },
        MODEL_ARCH.ARCTIC: {
            MODEL_TENSOR.FFN_NORM: (
                "model.layers.{bid}.residual_layernorm",
            ),
            MODEL_TENSOR.FFN_NORM_EXP: (
                "model.layers.{bid}.post_attention_layernorm",
            ),
        },
        MODEL_ARCH.QWEN4EXP: {
            MODEL_TENSOR.HC_ATTN_NORM: (
                "model.layers.{bid}.attn_hyper_connection.hc_norm",
            ),
            MODEL_TENSOR.HC_ATTN_DOWN: (
                "model.layers.{bid}.attn_hyper_connection.input_mix_weight_down",
            ),
            MODEL_TENSOR.HC_ATTN_UP: (
                "model.layers.{bid}.attn_hyper_connection.input_mix_weight_up",
            ),
            MODEL_TENSOR.HC_ATTN_INJECT: (
                "model.layers.{bid}.attn_hyper_connection.block_inject_weight",
            ),
            MODEL_TENSOR.HC_FFN_NORM: (
                "model.layers.{bid}.mlp_hyper_connection.hc_norm",
            ),
            MODEL_TENSOR.HC_FFN_DOWN: (
                "model.layers.{bid}.mlp_hyper_connection.input_mix_weight_down",
            ),
            MODEL_TENSOR.HC_FFN_UP: (
                "model.layers.{bid}.mlp_hyper_connection.input_mix_weight_up",
            ),
            MODEL_TENSOR.HC_FFN_INJECT: (
                "model.layers.{bid}.mlp_hyper_connection.block_inject_weight",
            ),
            MODEL_TENSOR.HC_HEAD_NORM: (
                "model.hyper_connection_mixer.hc_norm",
            ),
            MODEL_TENSOR.HC_HEAD_DOWN: (
                "model.hyper_connection_mixer.input_mix_weight_down",
            ),
            MODEL_TENSOR.HC_HEAD_UP: (
                "model.hyper_connection_mixer.input_mix_weight_up",
            ),
            # the MTP block's own mixer, renamed to its layer by the converter
            MODEL_TENSOR.NEXTN_HC_HEAD_NORM: (
                "model.layers.{bid}.nextn_hc_head.hc_norm",
            ),
            MODEL_TENSOR.NEXTN_HC_HEAD_DOWN: (
                "model.layers.{bid}.nextn_hc_head.input_mix_weight_down",
            ),
            MODEL_TENSOR.NEXTN_HC_HEAD_UP: (
                "model.layers.{bid}.nextn_hc_head.input_mix_weight_up",
            ),
            MODEL_TENSOR.INDEXER_Q_NORM: (
                "model.layers.{bid}.self_attn.indexer.q_layernorm",
            ),
            MODEL_TENSOR.INDEXER_K_NORM: (
                "model.layers.{bid}.self_attn.indexer.k_layernorm",
            ),
            MODEL_TENSOR.PLE_KEY: (
                "model.layers.{bid}.ple.key_proj",
            ),
            MODEL_TENSOR.PLE_VALUE: (
                "model.layers.{bid}.ple.value_proj",
            ),
            MODEL_TENSOR.PLE_NORM_KEY: (
                "model.layers.{bid}.ple.norm_key",
            ),
            MODEL_TENSOR.PLE_NORM_QUERY: (
                "model.layers.{bid}.ple.norm_query",
            ),
            MODEL_TENSOR.PLE_NORM_CONV: (
                "model.layers.{bid}.ple.norm_conv",
            ),
            MODEL_TENSOR.PLE_CONV1D: (
                "model.layers.{bid}.ple.conv1d",
            ),
        },
    }
    # clef2 has the qwen4exp trunk
    arch_block_mappings_cfg[MODEL_ARCH.CLEF2] = arch_block_mappings_cfg[MODEL_ARCH.QWEN4EXP]

    mapping: dict[str, tuple[MODEL_TENSOR, str]]

    def __init__(self, arch: MODEL_ARCH, n_blocks: int):
        self.mapping = {}
        for tensor, keys in self.mappings_cfg.items():
            if tensor not in MODEL_TENSORS[arch]:
                continue
            tensor_name = TENSOR_NAMES[tensor]
            self.mapping[tensor_name] = (tensor, tensor_name)
            for key in keys:
                self.mapping[key] = (tensor, tensor_name)
        block_mappings = self.block_mappings_cfg | self.arch_block_mappings_cfg.get(arch, {})
        for bid in range(n_blocks):
            for tensor, keys in block_mappings.items():
                if tensor not in MODEL_TENSORS[arch]:
                    continue

                tensor_name = TENSOR_NAMES[tensor].format(bid = bid)
                self.mapping[tensor_name] = (tensor, tensor_name)
                for key in keys:
                    key = key.format(bid = bid)
                    self.mapping[key] = (tensor, tensor_name)

    def get_type_and_name(self, key: str, try_suffixes: Sequence[str] = ()) -> tuple[MODEL_TENSOR, str] | None:
        result = self.mapping.get(key)
        if result is not None:
            return result
        for suffix in try_suffixes:
            if key.endswith(suffix):
                result = self.mapping.get(key[:-len(suffix)])
                if result is not None:
                    return result[0], result[1] + suffix
        return None

    def get_name(self, key: str, try_suffixes: Sequence[str] = ()) -> str | None:
        result = self.get_type_and_name(key, try_suffixes = try_suffixes)
        if result is None:
            return None
        return result[1]

    def get_type(self, key: str, try_suffixes: Sequence[str] = ()) -> MODEL_TENSOR | None:
        result = self.get_type_and_name(key, try_suffixes = try_suffixes)
        if result is None:
            return None
        return result[0]

    def __getitem__(self, key: str) -> str:
        try:
            return self.mapping[key][1]
        except KeyError:
            raise KeyError(key)

    def __contains__(self, key: str) -> bool:
        return key in self.mapping

    def __repr__(self) -> str:
        return repr(self.mapping)


def get_tensor_name_map(arch: MODEL_ARCH, n_blocks: int) -> TensorNameMap:
    return TensorNameMap(arch, n_blocks)
