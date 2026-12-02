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

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.hparams.get("global_attention_scale") is not None:
            raise NotImplementedError("Ergo: global_attention_scale is not supported yet")
        # newer transformers split the rope params per layer type, full attention is NoPE (None)
        if "sliding_attention" in self.rope_parameters:
            self.rope_parameters = dict(self.rope_parameters["sliding_attention"])
        # post norm and residual gate of each branch, merged in modify_tensors
        self._gate_parts: dict[str, dict[str, Tensor]] = {}

    def set_vocab(self):
        from sentencepiece import sentencepiece_model_pb2 as model

        self._set_vocab_sentencepiece()

        sentencepiece_model = model.ModelProto()  # ty: ignore[missing-attribute]
        sentencepiece_model.ParseFromString(open(self.dir_model / "tokenizer.model", "rb").read())
        self.gguf_writer.add_add_space_prefix(sentencepiece_model.normalizer_spec.add_dummy_prefix)

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        hp = self.hparams

        # intermediate_size is the expert size, the dense layers use their own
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
        self.gguf_writer.add_sliding_window(self.find_hparam(["sliding_window", "local_attention_window"]))
        self.gguf_writer.add_sliding_window_pattern([(il + 1) % every_n != 0 for il in range(self.block_count)])

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        # many tensors have no .weight / .bias suffix
        if name.endswith("_proj_scale"):
            name = name.removesuffix("_scale") + ".scale"  # MXFP4 block scales
        elif name.endswith(".scale"):
            name = name.removesuffix(".scale") + ".weight"
        elif not name.endswith((".weight", ".bias")):
            name += ".bias" if name.endswith("_bias") else ".weight"
        return super().filter_tensors((name, gen))

    def dequant_model(self):
        # MXFP4 experts are repacked in generate_extra_tensors
        if self._is_mxfp4:
            return
        return super().dequant_model()

    def _mxfp4_experts(self, packed: Callable[[], Tensor], scale: Callable[[], Tensor]):
        # unlike _mxfp4_expert_tensor, the experts are stacked, so load them once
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
        # pair each .scale with its .weight -> one MXFP4 tensor
        # loop over a copy, as both are popped from model_tensors
        for name in [n for n in self.model_tensors if n.endswith(("feed_forward.up_proj.scale", "feed_forward.down_proj.scale"))]:
            weight_name = name.removesuffix(".scale") + ".weight"
            data = self._mxfp4_experts(self.model_tensors.pop(weight_name), self.model_tensors.pop(name))
            new_name = self.map_tensor_name(weight_name)
            logger.info(f"{new_name}: repacked to MXFP4, n_expert = {data.shape[0]}")
            self.gguf_writer.add_tensor(new_name, data, raw_dtype=gguf.GGMLQuantizationType.MXFP4)
        return ()

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # stored as [in, out]
        if name.endswith(("feed_forward.gate_kernel.weight", "feed_forward.shared_up_proj.weight", "feed_forward.shared_down_proj.weight")):
            data_torch = data_torch.transpose(0, 1)
        # BF16 checkpoints store the experts as [n_expert, in, out]
        elif name.endswith(("feed_forward.up_proj.weight", "feed_forward.down_proj.weight")):
            data_torch = data_torch.transpose(1, 2)

        # residual gate: out = sigmoid(w) * branch + sqrt(1 + sigmoid(w)) * exp(-0.5 * softplus(w)) * residual
        # branch is the post norm output, so sigmoid(w) is merged into the post norm weight
        m = re.match(r"layers\.\d+\.post_(attention|ffn)_(norm|residual)\.weight$", name)
        if m:
            assert bid is not None
            parts = self._gate_parts.setdefault(f"{bid}.{m.group(1)}", {})
            parts[m.group(2)] = data_torch
            if len(parts) < 2:
                return
            del self._gate_parts[f"{bid}.{m.group(1)}"]
            w = parts["residual"].float()
            branch_scale = torch.sigmoid(w)
            resid_scale = torch.sqrt(1.0 + branch_scale) * torch.exp(-0.5 * torch.nn.functional.softplus(w))
            if m.group(1) == "attention":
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
