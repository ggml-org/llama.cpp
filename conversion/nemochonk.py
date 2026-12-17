from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

from .base import TextModel, gguf

T = gguf.MODEL_TENSOR


class NemoChonkModel(TextModel):
    model_arch = gguf.MODEL_ARCH.NEMOCHONK
    is_mistral_format = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        pattern = self.hparams["hybrid_layer_pattern"]
        if len(pattern) != self.block_count:
            raise ValueError("NemoChonk layer pattern length does not match n_layers")
        if self.hparams["gdp"]["num_householder"] != 3 or self.hparams["squared_relu_tanh_clamp_scale"] != 16:
            raise ValueError("Unsupported NemoChonk update count or activation")
        self.blocks = []
        self.mixers: list[str] = []
        self.ffns: list[str] = []
        for i, symbol in enumerate(pattern):
            if symbol in "M*":
                self.mixers.append(symbol)
                self.ffns.append("")
            elif symbol not in "-E" or i == 0 or pattern[i - 1] not in "M*":
                raise ValueError(f"Invalid NemoChonk sublayer {symbol!r} at index {i}")
            else:
                self.ffns[-1] = symbol
            self.blocks.append(len(self.mixers) - 1)
        self.block_count = len(self.mixers)
        self.hparams["n_kv_heads"] = [0 if m == "M" else self.hparams["n_kv_heads"] for m in self.mixers]
        self.hparams["hidden_dim"] = [self.hparams["hidden_dim"] if f == "-" else 0 for f in self.ffns]

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        if name.startswith("mtp_"):
            return None
        if name.endswith((".read_logit", ".write_logit", ".retention_logit", ".A_log")):
            name += ".weight"
        elif name.endswith((".dt_bias", ".router_biases")):
            name += ".bias"
        return super().filter_tensors((name, gen))

    def set_vocab(self):
        self.disable_mistral_community_chat_template = True
        self._set_vocab_mistral()

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        w = self.gguf_writer
        hp = self.hparams
        moe, gdp, dsa = hp["moe"], hp["gdp"], hp["dsa"]
        residual = hp["residual"]["wide_residual"]
        w.add_expert_count(moe["num_experts"])
        w.add_expert_used_count(moe["num_experts_per_tok"])
        w.add_expert_shared_count(moe["num_shared_experts"])
        w.add_expert_feed_forward_length([moe["expert_hidden_dim"] if f == "E" else 0 for f in self.ffns])
        w.add_expert_weights_scale(moe["routed_scale"])
        strategy = moe["renorm_strategy"]
        if strategy not in ("SIGMOID", "NORMALIZED_SIGMOID"):
            raise ValueError(f"Unsupported NemoChonk routing strategy: {strategy}")
        w.add_expert_weights_norm(strategy == "NORMALIZED_SIGMOID")
        w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
        w.add_moe_latent_size(moe["expert_latent_dim"])
        w.add_indexer_head_count(dsa["n_heads"])
        w.add_indexer_key_length(dsa["head_dim"])
        w.add_indexer_top_k(dsa["topk"])
        w.add_layer_norm_eps(dsa["norm_eps"])
        w.add_ssm_conv_kernel(gdp["conv_kernel_size"])
        w.add_ssm_group_count(gdp["n_qk_heads"])
        w.add_ssm_state_size(gdp["qk_head_dim"])
        w.add_ssm_time_step_rank(gdp["n_v_heads"])
        w.add_ssm_inner_size(gdp["n_v_heads"] * gdp["v_head_dim"])
        w.add_router_bias_space(moe["router_bias_space"])
        if gdp["decay"]["lower_bound"] is not None:
            w.add_ssm_decay_min(gdp["decay"]["lower_bound"])
        w.add_hyper_connection_count(residual["num_residuals"])

    def prepare_tensors(self):
        if q := self.hparams.get("quantization"):
            self.hparams["quantization_config"] = {
                "quant_method": "fp8",
                "weight_block_size": [q["block_size_out"], q["block_size_in"]],
            }
        for i, bid in enumerate(self.blocks):
            if not self.hparams["hybrid_layer_pattern"].startswith("E", i + 1):
                continue
            prefix = f"layers.{i}.experts."
            for proj, kind in (("w1", T.FFN_UP_EXP), ("w2", T.FFN_DOWN_EXP)):
                loaders = []
                for eid in range(self.hparams["moe"]["num_experts"]):
                    name = f"{prefix}{eid}.{proj}.weight"
                    loaders.append((self.model_tensors.pop(name), self.model_tensors.pop(name + "_scale")))
                self.gguf_writer.add_tensor(self.format_tensor_name(kind, bid), self._mxfp4_expert_tensor(loaders),
                                            raw_dtype=gguf.GGMLQuantizationType.MXFP4)
        tensors = {}
        for name, load in self.model_tensors.items():
            if name.startswith("layers."):
                _, idx, rest = name.split(".", 2)
                name = f"layers.{self.blocks[int(idx)]}.{rest}"
            if name in tensors:
                raise ValueError(f"Duplicate NemoChonk tensor: {name}")
            tensors[name] = load
        self.model_tensors = tensors
        super().prepare_tensors()

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None):
        # the stream weights are constant, so apply sigmoid once during conversion
        if name.endswith(".read_logit.weight"):
            data_torch = torch.sigmoid(data_torch)
        elif name.endswith(".write_logit.weight"):
            data_torch = 2 * torch.sigmoid(data_torch)
        elif name.endswith(".retention_logit.weight"):
            # each stream keeps its own residual, so the mixing matrix is diagonal
            max_forget = self.hparams["residual"]["wide_residual"]["retention"]["max_forget"]
            data_torch = torch.diag(1 - max_forget * torch.sigmoid(-data_torch))
        elif name.endswith(".attention.decay.A_log.weight"):
            data_torch = -torch.exp(data_torch)
        yield self.map_tensor_name(name), data_torch

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int) -> gguf.GGMLQuantizationType | bool:
        if name.endswith(".retention_logit.weight"):
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)
