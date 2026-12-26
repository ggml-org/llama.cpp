from __future__ import annotations

import re
from typing import Callable

import torch
from torch import Tensor

from .base import TextModel, gguf

T = gguf.MODEL_TENSOR


class NemoChonkModel(TextModel):
    model_arch = gguf.MODEL_ARCH.NEMOCHONK
    is_mistral_format = True
    supports_mtp_export = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        pattern = self.hparams["hybrid_layer_pattern"]
        if len(pattern) != self.block_count:
            raise ValueError("NemoChonk layer pattern length does not match n_layers")
        if self.hparams["gdp"]["num_householder"] != 3 or self.hparams["squared_relu_tanh_clamp_scale"] != 16:
            raise ValueError("Unsupported NemoChonk update count or activation")
        # each mixer (M or *) can have a dense (-) or expert (E) FFN
        self.blocks = re.findall(r"[M*][-E]?", pattern)
        if "".join(self.blocks) != pattern:
            raise ValueError(f"Invalid NemoChonk layer pattern: {pattern}")
        mtp = self.hparams.get("mtp") or {}
        self.has_mtp = self.mtp_only or (not self.no_mtp and bool(mtp))
        if self.has_mtp:
            if mtp.get("n_layers") != 1 or not mtp.get("is_moe") or mtp.get("norm_strategy") != "megatron":
                raise ValueError("Expected one NemoChonk MTP MoE layer with Megatron norms")
            if not self.mtp_only and any(mtp["dsa"][k] != self.hparams["dsa"][k] for k in ("n_heads", "head_dim", "topk", "norm_eps")):
                raise ValueError("NemoChonk MTP has different DSA parameters, export with --no-mtp and --mtp separately")
            self.blocks.append("*E")
        self.block_count = len(self.blocks)
        self.tensor_map = gguf.get_tensor_name_map(self.model_arch, self.block_count)
        self.hparams["n_kv_heads"] = [0 if "M" in b else self.hparams["n_kv_heads"] for b in self.blocks]
        self.hparams["hidden_dim"] = [self.hparams["hidden_dim"] if "-" in b else 0 for b in self.blocks]

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        if cls.mtp_only:
            if not name.startswith("mtp_") and name not in ("tok_embeddings.weight", "output.weight"):
                return None
        elif cls.no_mtp and name.startswith("mtp_"):
            return None
        if name.startswith("model."):
            name = name.removeprefix("model.")
        if name.endswith((".read_logit", ".write_logit", ".retention_logit", ".A_log", ".base_alpha_raw")):
            name += ".weight"
        elif name.endswith((".dt_bias", ".router_biases")):
            name += ".bias"
        return super().filter_tensors((name, gen))

    def set_vocab(self):
        self._set_vocab_mistral()

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        w = self.gguf_writer
        hp = self.hparams
        moe, gdp = hp["moe"], hp["gdp"]
        dsa = hp["mtp"]["dsa"] if self.mtp_only else hp["dsa"]
        if self.has_mtp:
            w.add_nextn_predict_layers(1)
        residual = hp["residual"]["wide_residual"]
        w.add_expert_count(moe["num_experts"])
        w.add_expert_used_count(moe["num_experts_per_tok"])
        w.add_expert_shared_count(moe["num_shared_experts"])
        w.add_expert_feed_forward_length([moe["expert_hidden_dim"] if "E" in b else 0 for b in self.blocks])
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
        if not self.mtp_only and "n_recurrent_layers" in hp:
            n_trunk = self.block_count - (1 if self.has_mtp else 0)
            b_ids = [bid for bid, blk in enumerate(self.blocks[:n_trunk]) for _ in blk]
            in_sub, rec_sub = hp["n_input_layers"], hp["n_recurrent_layers"]
            b_in  = b_ids[in_sub]
            b_out = n_trunk - (b_ids[in_sub + rec_sub] if in_sub + rec_sub < len(b_ids) else n_trunk)
            b_rec = n_trunk - b_in - b_out
            w.add_input_layer_count(b_in)
            w.add_recurrent_layer_count(b_rec)
            w.add_output_layer_count(b_out)
            w.add_num_loops(hp.get("n_recurrent_loops", 2))
            w.add_recurrent_kv_cache_mode(hp.get("recurrent_kv_cache_mode", "per_loop"))
            w.add_loop_conditioning_hidden_size(hp.get("loop_conditioning_hidden_size", 256))
            w.add_loop_conditioning_max_loops(hp.get("loop_conditioning_max_loops", 4))
            w.add_loop_adapter_rank(hp.get("loop_adapter_rank", 0))
            w.add_loop_input_mixing(hp.get("loop_input_mixing", True))

    def _reorder_updates(self, weight: Tensor) -> Tensor:
        # delta-net processes all heads of one update before the next update
        gdp = self.hparams["gdp"]
        return weight.reshape(gdp["n_qk_heads"], gdp["num_householder"], -1, weight.shape[1]).transpose(0, 1).reshape_as(weight)

    def prepare_tensors(self):
        if q := self.hparams.get("quantization"):
            self.hparams["quantization_config"] = {
                "quant_method": "fp8",
                "weight_block_size": [q["block_size_out"], q["block_size_in"]],
            }
        block_ids = [bid for bid, block in enumerate(self.blocks) for _ in block]
        tensors = {}
        for name, load in self.model_tensors.items():
            if name.endswith(".qscale_weight"):
                weight = self.model_tensors[name.removesuffix("qscale_weight") + "weight"]
                if weight().dtype == torch.bfloat16:
                    continue
            if name.startswith("mtp_layers.0."):
                name = f"layers.{self.block_count - 1}." + name.removeprefix("mtp_layers.0.")
            elif name.startswith("layers."):
                _, idx, rest = name.split(".", 2)
                name = f"layers.{block_ids[int(idx)]}.{rest}"
            if name in tensors:
                raise ValueError(f"Duplicate NemoChonk tensor: {name}")
            tensors[name] = load
        self.model_tensors = tensors

        for bid, block in enumerate(self.blocks):
            if self.mtp_only and bid != self.block_count - 1:
                continue
            if "M" in block:
                q, k, v = (tensors.pop(f"layers.{bid}.attention.{p}_conv1d.weight")() for p in "qkv")
                kernel = torch.cat((q, self._reorder_updates(k), self._reorder_updates(v)))
                tensors[f"layers.{bid}.attention.conv1d.weight"] = lambda kernel=kernel: kernel
            if "E" not in block:
                continue
            prefix = f"layers.{bid}.experts."
            for proj, kind in (("w1", T.FFN_UP_EXP), ("w2", T.FFN_DOWN_EXP)):
                loaders = []
                for eid in range(self.hparams["moe"]["num_experts"]):
                    name = f"{prefix}{eid}.{proj}.weight"
                    loaders.append((self.model_tensors.pop(name), self.model_tensors.pop(name + "_scale")))
                self.gguf_writer.add_tensor(self.format_tensor_name(kind, bid), self._mxfp4_expert_tensor(loaders),
                                            raw_dtype=gguf.GGMLQuantizationType.MXFP4)
        super().prepare_tensors()

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None):
        if name.startswith("mtp_"):
            kind = {
                "mtp_linear.weight": T.NEXTN_EH_PROJ,
                "mtp_norm_e.weight": T.NEXTN_ENORM,
                "mtp_norm_h.weight": T.NEXTN_HNORM,
                "mtp_norm.weight": T.NEXTN_SHARED_HEAD_NORM,
            }[name]
            yield self.format_tensor_name(kind, self.block_count - 1), data_torch
            return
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
        elif bid is not None and "M" in self.blocks[bid] and name.endswith((".attention.wk.weight", ".attention.wv.weight", ".attention.w_beta.weight")):
            data_torch = self._reorder_updates(data_torch)
        yield self.map_tensor_name(name), data_torch

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int) -> gguf.GGMLQuantizationType | bool:
        if name.endswith((".retention_logit.weight", "entry_norm.weight", "base_alpha_raw.weight")) or new_name.startswith("loop_cond_"):
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)
