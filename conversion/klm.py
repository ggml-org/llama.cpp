from __future__ import annotations

import json

import torch

from .base import LazyTorchTensor, ModelBase, TextModel, gguf


@ModelBase.register("KLMForCausalLM")
@ModelBase.example("MinimaLabs/KLM-1.6-Chat")
class KLMModel(TextModel):
    model_arch = gguf.MODEL_ARCH.KLM

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        hp = self.hparams
        writer = self.gguf_writer
        writer.add_full_attention_interval(hp["attention_every"])
        writer.add_ssm_state_size(hp["gdn_head_dim"])
        writer.add_ssm_inner_size(hp["gdn_head_dim"] * hp["gdn_heads"])
        writer.add_ssm_norm_epsilon(hp["gdn_norm_eps"])
        writer.add_ssm_conv_kernel(4)
        writer.add_kda_gate_lower_bound(hp["decay_floor"])
        writer.add_uint32("klm.ngram.embedding_length", hp["ngram_dim"])
        for order, dtype in (("bigram", gguf.GGUFValueType.UINT32), ("trigram", gguf.GGUFValueType.UINT64)):
            name = f"model.memory.{order}_keys"
            keys = LazyTorchTensor.to_eager(self.model_tensors[name]())
            writer.add_key_value(f"klm.ngram.{order}_keys", keys.tolist(), gguf.GGUFValueType.ARRAY, dtype)
        if hp["yarn_factor"] != 1:
            writer.add_rope_scaling_type(gguf.RopeScalingType.YARN)
            writer.add_rope_scaling_factor(hp["yarn_factor"])
            writer.add_rope_scaling_orig_ctx_len(hp["yarn_original_max_position_embeddings"])

    def set_vocab(self):
        self._set_vocab_gpt2()
        generation = json.loads((self.dir_model / "generation_config.json").read_text())
        if suppress := generation.get("suppress_tokens"):
            self.gguf_writer.add_suppress_tokens(suppress)

    def modify_tensors(self, data_torch: torch.Tensor, name: str, bid: int | None):
        if name.endswith(("_keys", "attn_res_norm")):
            return
        if name == "model.attn_res_query":
            queries = data_torch * self.model_tensors["model.attn_res_norm"]()
            for i in range(self.block_count):
                yield self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_RES_QUERY, i), queries[2*i]
                yield self.format_tensor_name(gguf.MODEL_TENSOR.FFN_RES_QUERY, i), queries[2*i+1]
            yield self.format_tensor_name(gguf.MODEL_TENSOR.OUTPUT_RES_QUERY), queries[-1]
            return
        if name.endswith(".A_log"):
            yield self.format_tensor_name(gguf.MODEL_TENSOR.SSM_A, bid, suffix=""), -data_torch.exp()
            return
        if name.endswith(".dt_bias"):
            yield self.format_tensor_name(gguf.MODEL_TENSOR.SSM_DT, bid, suffix=".bias"), data_torch
            return
        if name.endswith("_conv1d.weight"):
            data_torch = data_torch.squeeze(1).transpose(0, 1).contiguous()
        if name.endswith(".value_mix"):
            name += ".weight"
        yield from super().modify_tensors(data_torch, name, bid)
