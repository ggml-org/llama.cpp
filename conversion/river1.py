from __future__ import annotations

import json
import math
from functools import partial
from typing import Callable, Iterable, cast

import numpy as np
import torch
from torch import Tensor

from .base import LazyTorchTensor, ModelBase, TextModel, gguf


@ModelBase.register("River1ForCausalLM")
class River1Model(TextModel):
    model_arch = gguf.MODEL_ARCH.RIVER1

    def get_vocab_base_pre(self, tokenizer) -> str:
        # Kimi K2's split expression with BPE ignore_merges enabled.
        return "river1"

    def set_gguf_parameters(self):
        h = self.hparams
        if (h["dense_layers"] or not h["global_mla_projected"] or h["rope_on_global_layers"]
                or h["rotary_pairs"] != "adjacent" or h["global_mla_head_dim"] != h["head_dim"]
                or not h["mhc_pre_simplex"] or h["mhc_pre_softcap"] is not None or h["mhc_streams"] != 4
                or h["global_every"] <= 1 or h["short_conv_kernel"] != 4 or h["global_kv_heads"] > h["local_kv_heads"]
                or set(h["gated_norm_sites"]) != {"embedding", "attention", "mlp", "readout"}
                or h["mhc_post_softcap"] != 3.0 or not h["global_ssmax"] or not h["global_ssmax_clipped"]
                or not h["numerical_contract"]["engram_gate_smooth"] or h["router_combine_eps"] != 1e-9
                or h["qk_norm_eps"] != h["exclusive_self_attention_eps"]):
            raise ValueError("Unsupported River-1 configuration")

        swa = [(i + 1) % h["global_every"] != 0 for i in range(self.block_count)]
        if h["final_layer_global"]:
            swa[-1] = False
        if not any(swa) or all(swa):
            raise ValueError("River-1 requires both sliding and global attention layers")
        h["num_key_value_heads"] = [h["local_kv_heads"] if local else h["global_mla_kv_heads"] for local in swa]
        h["intermediate_size"] = h["shared_expert_intermediate_size"] * h["num_shared_experts"]
        h["rms_norm_eps"] = h.pop("layer_norm_eps")
        super().set_gguf_parameters()

        w = self.gguf_writer
        w.add_sliding_window(h["sliding_window"])
        w.add_sliding_window_pattern(swa)
        w.add_rope_dimension_count(0)
        w.add_rope_dimension_count_swa(h["rotary_dim"])
        w.add_rope_freq_base_swa(h["rope_theta"])
        w.add_kv_lora_rank(h["global_mla_latent_dim"])
        w.add_gate_lora_rank(h["gated_norm_rank"])
        w.add_xsa_eps(h["exclusive_self_attention_eps"])
        w.add_attention_scale(h["qk_mult"] / math.sqrt(h["head_dim"]))
        w.add_shortconv_l_cache(h["short_conv_kernel"])
        w.add_hyper_connection_count(h["mhc_streams"])
        w.add_hyper_connection_sinkhorn_iterations(h["mhc_sinkhorn_iters"])
        w.add_hyper_connection_epsilon(h["mhc_eps"])
        w.add_expert_latent_length(h["latent_dim"])
        w.add_expert_feed_forward_length(h["expert_intermediate_size"])
        w.add_expert_shared_count(h["num_shared_experts"])
        w.add_expert_weights_scale(h["router_combine_sum"])

        with (self.dir_model / "engram.json").open(encoding="utf-8") as f:
            e = json.load(f)
        layers = e["layers"]
        ids = [layer["layer"] for layer in layers]
        if (e["hash_algorithm"] != "splitmix64-multiplicative-xor-v1" or ids != h["engram_config"]["layers"]
                or len(e["token_map"]) != h["vocab_size"] or not 0 <= e["pad_token_id"] < h["vocab_size"]
                or e["token_map"][e["pad_token_id"]] != e["pad_compressed_id"]
                or e["max_ngram"] != h["engram_config"]["max_ngram"] or e["heads"] != h["engram_config"]["heads"]):
            raise ValueError("Invalid River-1 Engram metadata")
        w.add_key_value(gguf.Keys.PerLayerEmbedding.LAYERS.format(arch=w.arch), ids,
                        gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32)
        w.add_ple_ngram_size(e["max_ngram"])
        w.add_ple_heads_per_ngram(e["heads"])
        w.add_embedding_length_per_layer_input(h["engram_config"]["dim"])
        w.add_ple_layer_multipliers([m for layer in layers for m in layer["multipliers"]])
        w.add_ple_head_offsets([v for layer in layers for v in layer["offsets"]])
        w.add_ple_head_vocab_sizes([p for layer in layers for p in layer["primes"]])
        w.add_engram_pad_token_id(e["pad_token_id"])
        w.add_engram_token_map(e["token_map"])

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int) -> gguf.GGMLQuantizationType | bool:
        if ".mhc." in name or ".sconv_" in name or name.endswith((".engram.q", ".mlp.router")):
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def _stream_weight(self, name: str, t: Tensor, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # Map the original BF16 data before casting. Each Engram table is over 230 GB.
        experts = t.ndim == 3
        shape = tuple(t.transpose(-1, -2).shape if experts else t.shape)
        target = self.map_tensor_name(name + ".weight")
        fuse = self.fuse_gate_up_exps and experts and not name.endswith(".w_down")
        if fuse:
            if name.endswith(".w_up"):
                return
            target = self.format_tensor_name(gguf.MODEL_TENSOR.FFN_GATE_UP_EXP, bid)
            shape = (shape[0], 2 * shape[1], shape[2])

        step = max(1, (32 * 1024 * 1024) // math.prod(shape[1:]))

        def load(start: int) -> np.ndarray:
            def read(key: str) -> Tensor:
                raw = LazyTorchTensor.to_eager(self.model_tensors[key]())[start:start + step]
                return raw.transpose(-1, -2) if experts else raw

            data = read(name)
            if fuse:
                data = torch.cat([data, read(name.removesuffix("w_gate") + "w_up")], dim=1)
            return data.float().contiguous().numpy()

        chunks: list[Callable[[], np.ndarray]] = [partial(load, start) for start in range(0, shape[0], step)]
        yield target, cast(Tensor, gguf.LazyChunkedTensor(chunks, shape, np.float32))

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        t = data_torch
        if self.lazy and not self.remote_hf_model_id and (name.endswith(".engram.table") or ".expert_mlp." in name):
            yield from self._stream_weight(name, t, bid)
            return
        if ".sconv_" in name:
            prefix, tap = name.rsplit(".weight.", 1)
            if tap != "0":
                return
            # The checkpoint starts with the current token. ssm_conv starts with the oldest.
            t = torch.stack([self.model_tensors[f"{prefix}.weight.{i}"]()
                             for i in reversed(range(self.hparams["short_conv_kernel"]))], dim=1)
            name = prefix.replace("sconv_c", "sconv_k")
        elif ".shared." in name:
            prefix, idx, proj = name.rsplit(".", 2)
            if idx != "0":
                return
            t = torch.cat([self.model_tensors[f"{prefix}.{i}.{proj}"]()
                           for i in range(self.hparams["num_shared_experts"])], dim=0 if proj == "w_down" else 1).T
            name = f"{prefix}.{proj}"
        elif name.endswith(".mhc.pre_bias"):
            prefix = name.removesuffix("pre_bias")
            t = torch.cat([t, self.model_tensors[prefix + "post_bias"](),
                           self.model_tensors[prefix + "residual_bias"]().flatten()])
            name = prefix + "base"
        elif name.endswith((".mhc.post_bias", ".mhc.residual_bias", ".engram.k")):
            return
        elif name.endswith(".engram.q"):
            t = t.float() * self.model_tensors[name[:-1] + "k"]().float()
            name = name[:-1] + "gate"
        elif name.endswith(".router_bias"):
            yield self.map_tensor_name(name) + ".bias", t
            return
        elif t.ndim >= 2 and name != "token_embed" and not name.endswith((".mhc.projection", ".engram.table")):
            # River stores linear weights as [in, out], including each routed expert.
            t = t.transpose(-1, -2)
        yield from super().modify_tensors(t.float(), name if name.endswith(".weight") else name + ".weight", bid)
