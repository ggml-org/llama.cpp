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

    _names = {
        "wide_residual_readout.read_logit": T.HC_HEAD_READ,
        "attention_connection.reader.read_logit": T.HC_ATTN_READ,
        "attention_connection.writer.write_logit": T.HC_ATTN_WRITE,
        "attention_connection.writer.discount.retention_logit": T.HC_ATTN_MIX,
        "ffn_connection.reader.read_logit": T.HC_FFN_READ,
        "ffn_connection.writer.write_logit": T.HC_FFN_WRITE,
        "ffn_connection.writer.discount.retention_logit": T.HC_FFN_MIX,
        "shortcut_moe_reader.read_logit": T.HC_MOE_READ,
        "shortcut_moe_pre_norm": T.FFN_PRE_EXP_NORM,
        "attention.wo_gate": T.ATTN_GATE,
        "attention.w_decay": T.SSM_ALPHA,
        "attention.w_beta": T.SSM_BETA,
        "attention.decay.A_log": T.SSM_A,
        "attention.decay.dt_bias": T.SSM_DT,
        "attention.o_norm": T.SSM_NORM,
        "attention.q_conv1d": T.SSM_CONV1D_Q,
        "attention.k_conv1d": T.SSM_CONV1D_K,
        "attention.v_conv1d": T.SSM_CONV1D_V,
        "attention.indexer.wq_b": T.INDEXER_ATTN_Q_B,
        "attention.indexer.wk": T.INDEXER_ATTN_K,
        "attention.indexer.weights_proj": T.INDEXER_PROJ,
        "attention.indexer.k_norm": T.INDEXER_K_NORM,
        "attention.indexer.q_input_norm": T.INDEXER_Q_NORM,
        "ffn.ffn.w1": T.FFN_UP,
        "ffn.ffn.w2": T.FFN_DOWN,
        "shared_experts.w1": T.FFN_UP_SHEXP,
        "shared_experts.w2": T.FFN_DOWN_SHEXP,
        "routed_expert_down_proj": T.MOE_LATENT_DOWN,
        "routed_expert_up_proj": T.MOE_LATENT_UP,
        "routed_expert_norm": T.FFN_ROUTED_NORM,
        "gate": T.FFN_GATE_INP,
        "router_biases": T.FFN_EXP_PROBS_B,
    }

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        if item[0].startswith("mtp_"):
            return None
        return super().filter_tensors(item)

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
        w.add_expert_weights_norm(True)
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
        key = name.removeprefix(f"layers.{bid}.").removesuffix(".weight").removesuffix(".bias")
        if key.endswith(".read_logit"):
            data_torch = torch.sigmoid(data_torch)
        elif key.endswith(".write_logit"):
            data_torch = 2 * torch.sigmoid(data_torch)
        elif key.endswith(".retention_logit"):
            max_forget = self.hparams["residual"]["wide_residual"]["retention"]["max_forget"]
            data_torch = torch.diag(1 - max_forget * torch.sigmoid(-data_torch))
        elif key == "attention.decay.A_log":
            data_torch = -torch.exp(data_torch)
        if key in self._names:
            suffix = ".bias" if name.endswith((".bias", ".dt_bias", ".router_biases")) else ".weight"
            yield self.format_tensor_name(self._names[key], bid, suffix), data_torch
        else:
            yield self.map_tensor_name(name), data_torch

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int) -> gguf.GGMLQuantizationType | bool:
        if name.endswith(".retention_logit"):
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)
