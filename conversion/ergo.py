from __future__ import annotations

import re

from typing import Callable, Iterable, TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import LazyTorchTensor, ModelBase, TextModel, gguf, logger


@ModelBase.register("ErgoForCausalLM")
class ErgoModel(TextModel):
    model_arch = gguf.MODEL_ARCH.ERGO

    # checkpoint names -> transformers names, ref: "ergo" in transformers conversion_mapping.py
    _RENAMES = [
        (r"^tok_embeddings\.", "model.embed_tokens."),
        (r"^norm\.", "model.norm."),
        (r"^output\.", "lm_head."),
        (r"^layers\.", "model.layers."),
        (r"\.attention_norm\.", ".input_layernorm."),
        (r"\.post_attention_norm\.", ".post_attention_layernorm."),
        (r"\.ffn_norm\.", ".pre_feedforward_layernorm."),
        (r"\.post_ffn_norm\.", ".post_feedforward_layernorm."),
        (r"\.post_attention_residual\.scale$", ".attention_residual_gate.weight"),
        (r"\.post_ffn_residual\.scale$", ".feedforward_residual_gate.weight"),
        (r"\.attention\.wqkv\.", ".self_attn.qkv_proj."),
        (r"\.attention\.wo\.", ".self_attn.o_proj."),
        (r"\.attention\.q_norm\.", ".self_attn.q_norm."),
        (r"\.attention\.k_norm\.", ".self_attn.k_norm."),
        (r"\.feed_forward\.up\.", ".mlp.up_proj."),
        (r"\.feed_forward\.down\.", ".mlp.down_proj."),
        (r"\.feed_forward\.gate_kernel$", ".mlp.gate.linear.weight"),
        (r"\.feed_forward\.router_bias$", ".mlp.gate.e_score_correction.bias"),
        (r"\.feed_forward\.expert_output_norm\.scale$", ".mlp.experts.post_expert_norm.weight"),
        (r"\.feed_forward\.shared_expert_output_norm\.scale$", ".mlp.shared_experts.norm.weight"),
        (r"\.feed_forward\.shared_up_proj$", ".mlp.shared_experts.up_proj.weight"),
        (r"\.feed_forward\.shared_down_proj$", ".mlp.shared_experts.down_proj.weight"),
        (r"\.feed_forward\.(up|down)_proj$", r".mlp.experts.\1_proj.weight"),
        (r"\.feed_forward\.(up|down)_proj_scale$", r".mlp.experts.\1_proj.scale"),
    ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        hp = self.hparams
        if hp.get("global_attention_scale") is not None:
            raise NotImplementedError("Ergo: global_attention_scale is not supported yet")
        if hp.get("moe_latent_size", 0):
            raise NotImplementedError("Ergo: moe_latent_size is not supported")
        # gates and post norms are merged in modify_tensors
        self._gate_parts: dict[str, dict[str, Tensor]] = {}

    def set_vocab(self):
        from sentencepiece import sentencepiece_model_pb2 as model

        self._set_vocab_sentencepiece()

        sentencepiece_model = model.ModelProto()  # ty: ignore[unresolved-attribute]
        sentencepiece_model.ParseFromString(open(self.dir_model / "tokenizer.model", "rb").read())
        self.gguf_writer.add_add_space_prefix(sentencepiece_model.normalizer_spec.add_dummy_prefix)

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        hp = self.hparams
        n_layer = hp["num_hidden_layers"]

        self.gguf_writer.add_feed_forward_length(hp["first_dense_intermediate_size"])
        self.gguf_writer.add_leading_dense_block_count(hp["num_dense_blocks"])
        self.gguf_writer.add_expert_feed_forward_length(hp["moe_intermediate_size"])
        self.gguf_writer.add_expert_shared_feed_forward_length(hp["shared_intermediate_size"])
        self.gguf_writer.add_expert_shared_count(1)
        self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
        self.gguf_writer.add_expert_weights_norm(True)
        self.gguf_writer.add_expert_weights_scale(float(hp["moe_routed_scaling_factor"]))

        # every n-th layer is full attention without RoPE, the others are SWA with RoPE
        every_n = hp["global_attention_every_n_layers"]
        self.gguf_writer.add_sliding_window(hp["local_attention_window"])
        self.gguf_writer.add_sliding_window_pattern([(il + 1) % every_n != 0 for il in range(n_layer)])

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        for pattern, repl in cls._RENAMES:
            name = re.sub(pattern, repl, name)
        return super().filter_tensors((name, gen))

    def dequant_model(self):
        # MXFP4 experts are repacked in generate_extra_tensors
        if self._is_mxfp4:
            return
        return super().dequant_model()

    def _mxfp4_experts(self, packed: Callable[[], Tensor], scale: Callable[[], Tensor]):
        # packed [n_expert, out, in/2], scale [n_expert, out, in/32]
        n_expert, rows, packed_cols = packed().shape
        byte_shape = (n_expert, rows, packed_cols * 2 // 32 * 17)

        def load(fns) -> np.ndarray:
            p = LazyTorchTensor.to_eager(fns[0]())
            s = LazyTorchTensor.to_eager(fns[1]())
            out = np.empty(byte_shape, dtype=np.uint8)
            for e in range(n_expert):
                out[e] = self.repack_mxfp4_blocks(p[e], s[e])
            return out

        return gguf.LazyNumpyTensor(
            meta=gguf.LazyNumpyTensor.meta_with_dtype_and_shape(np.uint8, byte_shape),
            args=((packed, scale),),
            func=load,
        )

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        # not a generator: the expert tensors must leave model_tensors before get_tensors() runs
        if not self._is_mxfp4:
            return ()
        for name in [n for n in self.model_tensors if n.endswith(".mlp.experts.up_proj.scale") or n.endswith(".mlp.experts.down_proj.scale")]:
            weight_name = name.removesuffix(".scale") + ".weight"
            data = self._mxfp4_experts(self.model_tensors.pop(weight_name), self.model_tensors.pop(name))
            new_name = self.map_tensor_name(weight_name)
            logger.info(f"{new_name}: repacked to MXFP4, n_expert = {data.shape[0]}")
            self.gguf_writer.add_tensor(new_name, data, raw_dtype=gguf.GGMLQuantizationType.MXFP4)
        return ()

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # stored as [in, out]
        if name.endswith((".mlp.gate.linear.weight", ".mlp.shared_experts.up_proj.weight", ".mlp.shared_experts.down_proj.weight")):
            data_torch = data_torch.transpose(0, 1)
        # BF16 checkpoints store experts as [n_expert, in, out]
        elif name.endswith((".mlp.experts.up_proj.weight", ".mlp.experts.down_proj.weight")):
            data_torch = data_torch.transpose(1, 2)

        # residual gate: out = sigmoid(w) * branch + sqrt(1 + sigmoid(w)) * exp(-0.5 * softplus(w)) * residual
        # branch is the output of the post norm, so sigmoid(w) is merged into the post norm weight
        m = re.match(r"model\.layers\.(\d+)\.(post_attention_layernorm|post_feedforward_layernorm|attention_residual_gate|feedforward_residual_gate)\.weight$", name)
        if m:
            branch = "attn" if m.group(2) in ("post_attention_layernorm", "attention_residual_gate") else "ffn"
            key = f"{m.group(1)}.{branch}"
            parts = self._gate_parts.setdefault(key, {})
            parts["gate" if m.group(2).endswith("_gate") else "norm"] = data_torch
            if len(parts) < 2:
                return
            del self._gate_parts[key]
            w = parts["gate"].float()
            branch_scale = torch.sigmoid(w)
            resid_scale = torch.sqrt(1.0 + branch_scale) * torch.exp(-0.5 * torch.nn.functional.softplus(w))
            if branch == "attn":
                norm_tensor, resid_tensor = gguf.MODEL_TENSOR.ATTN_POST_NORM, gguf.MODEL_TENSOR.ATTN_RESID_SCALE
            else:
                norm_tensor, resid_tensor = gguf.MODEL_TENSOR.FFN_POST_NORM, gguf.MODEL_TENSOR.FFN_RESID_SCALE
            yield self.format_tensor_name(norm_tensor, bid), parts["norm"].float() * branch_scale
            yield self.format_tensor_name(resid_tensor, bid), resid_scale
            return

        yield from super().modify_tensors(data_torch, name, bid)

    def prepare_tensors(self):
        super().prepare_tensors()
        if self._gate_parts:
            raise ValueError(f"Ergo: unpaired residual gate tensors: {sorted(self._gate_parts)}")
