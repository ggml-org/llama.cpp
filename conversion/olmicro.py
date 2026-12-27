from __future__ import annotations

from typing import Iterable, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, TextModel, gguf


@ModelBase.register("OlmicroForCausalLM")
@ModelBase.example("allenai/olmicro-275m-base")
class OlmicroModel(TextModel):
    model_arch = gguf.MODEL_ARCH.OLMICRO

    _conv_kernels: dict[int, dict[str, Tensor]] | None = None

    def set_gguf_parameters(self):
        hp = self.hparams
        # config.json is read without configuration_olmicro.py, so apply its defaults
        for key, value in (("rms_norm_eps", 1e-6), ("embedding_norm_eps", 1e-6), ("head_dim", 128), ("linear_conv_kernel_dim", 4),
                           ("linear_allow_neg_eigval", True), ("use_attention_gate", True), ("use_head_qk_norm", True)):
            hp.setdefault(key, value)
        if hp.get("embed_scale") is None:
            hp["embed_scale"] = hp["hidden_size"] ** 0.5

        if hp.get("tie_word_embeddings", False):
            raise NotImplementedError("olmicro: tied output embeddings are not supported")
        if not hp["use_attention_gate"] or not hp["use_head_qk_norm"]:
            raise NotImplementedError("olmicro: only the attention gate + per-head q/k norm variant is supported")
        # the graph scales beta by 2
        if not hp["linear_allow_neg_eigval"]:
            raise NotImplementedError("olmicro: only linear_allow_neg_eigval = true is supported")
        # the embedding norm uses the model RMS norm epsilon
        if hp["embedding_norm_eps"] != hp["rms_norm_eps"]:
            raise NotImplementedError("olmicro: embedding_norm_eps must equal rms_norm_eps")
        if (hp.get("rope_parameters") or {}).get("rope_theta") is not None:
            raise NotImplementedError("olmicro: only the NoPE variant is supported")

        layer_types = hp["layer_types"]
        if len(layer_types) != hp["num_hidden_layers"] or any(t not in ("linear_attention", "full_attention") for t in layer_types):
            raise ValueError(f"olmicro: unexpected layer_types {layer_types}")

        super().set_gguf_parameters()

        self.gguf_writer.add_embedding_scale(hp["embed_scale"])
        self.gguf_writer.add_recurrent_layers([t == "linear_attention" for t in layer_types])

        self.gguf_writer.add_ssm_conv_kernel(hp["linear_conv_kernel_dim"])
        self.gguf_writer.add_ssm_state_size(hp["linear_key_head_dim"])
        self.gguf_writer.add_ssm_group_count(hp["linear_num_key_heads"])
        self.gguf_writer.add_ssm_time_step_rank(hp["linear_num_value_heads"])
        self.gguf_writer.add_ssm_inner_size(hp["linear_num_value_heads"] * hp["linear_value_head_dim"])
        # fla FusedRMSNormGated default, not rms_norm_eps
        self.gguf_writer.add_ssm_norm_epsilon(1e-5)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name.endswith(".A_log"):
            data_torch = -torch.exp(data_torch.float())
        elif name.endswith(".dt_bias"):
            name = name.rpartition(".dt_bias")[0] + ".dt_proj.bias"
        elif name.endswith("_conv1d.weight"):
            # one conv over the q, k, v channels, in the order of the q, k, v projections
            assert bid is not None
            if self._conv_kernels is None:
                self._conv_kernels = {}
            kernels = self._conv_kernels.setdefault(bid, {})
            kernels[name] = data_torch
            if len(kernels) < 3:
                return
            del self._conv_kernels[bid]
            # [channels, 1, kernel] -> [channels, kernel]
            data_torch = torch.cat([kernels[f"model.layers.{bid}.linear_attn.{p}_conv1d.weight"] for p in "qkv"]).squeeze(1)
            name = f"model.layers.{bid}.linear_attn.conv1d.weight"

        yield from super().modify_tensors(data_torch, name, bid)

    def prepare_tensors(self):
        super().prepare_tensors()

        if self._conv_kernels:
            raise ValueError(f"olmicro: unprocessed conv kernels in layers {sorted(self._conv_kernels)}")
