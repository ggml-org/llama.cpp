from __future__ import annotations

import math

from typing import Callable, Iterable, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, TextModel, gguf, logger


@ModelBase.register("QuarkForCausalLM")
@ModelBase.example("empero-ai/Quark-150M-32K-Base")
class QuarkModel(TextModel):
    model_arch = gguf.MODEL_ARCH.QUARK

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # the 1M checkpoints have the YaRN dict of the global layers in rope_parameters: its rope_theta is the
        # transformers default (10000), not their base, and the base class would keep it and the yarn type.
        # The YaRN frequencies are written as rope_freqs, so only the two bases are kept and no scaling type is written.
        self.rope_parameters = {
            "rope_theta": self.hparams["rope_theta_global"],
            "sliding_attention": {"rope_theta": self.hparams["rope_theta_local"]},
        }

    def _is_global(self, il: int) -> bool:
        return (il + 1) % self.hparams["global_every"] == 0

    def _yarn(self) -> dict | None:
        # transformers 5 keeps the dict in rope_parameters, older versions in rope_scaling
        yarn = self.hparams.get("rope_scaling") or self.hparams.get("rope_parameters")
        if not yarn or yarn.get("type", yarn.get("rope_type", "yarn")) != "yarn" or float(yarn.get("factor", 1.0)) <= 1.0:
            return None
        return yarn

    def set_vocab(self):
        super().set_vocab()
        # generation stops at [/ASSISTANT] and [/TOOL_CALL] too (generation_config.json)
        eos_ids = self.hparams.get("eos_token_id")
        if isinstance(eos_ids, list):
            extra = [i for i in eos_ids if i != self.hparams.get("bos_token_id")]
            n_vocab = self.hparams["vocab_size"]
            for i in extra[:2]:
                if not 0 <= i < n_vocab:
                    raise ValueError(f"quark: stop token id {i} is outside the vocabulary (size {n_vocab})")
            if len(extra) > 0:
                self.gguf_writer.add_eot_token_id(extra[0])
            if len(extra) > 1:
                self.gguf_writer.add_eom_token_id(extra[1])
            if len(extra) > 2:
                logger.warning(f"quark: stop tokens {extra[2:]} are not written")

    def set_gguf_parameters(self):
        hp = self.hparams
        n_layer = hp["num_hidden_layers"]

        if hp.get("partial_rotary_factor", 1.0) != 1.0 or hp.get("partial_rotary_factor_local", 1.0) != 1.0:
            raise NotImplementedError("quark: partial RoPE is not supported")
        # lm_head.weight is dropped in filter_tensors, the output reuses token_embd
        if not hp.get("tie_word_embeddings", True):
            raise NotImplementedError("quark: untied output embeddings are not supported")

        hp["num_key_value_heads"] = [
            hp["num_key_value_heads"] if self._is_global(il) else hp["num_local_key_value_heads"]
            for il in range(n_layer)
        ]

        super().set_gguf_parameters()

        self.gguf_writer.add_sliding_window(hp["sliding_window"])
        self.gguf_writer.add_sliding_window_pattern([not self._is_global(il) for il in range(n_layer)])
        self.gguf_writer.add_shortconv_l_cache(hp["conv_kernel_size"])

        if (yarn := self._yarn()) is not None:
            mscale = (0.1 * math.log(float(yarn["factor"])) + 1.0) * float(yarn.get("mscale", 1.0))
            self.gguf_writer.add_rope_scaling_attn_factors(mscale)
            logger.info(f"gguf: global rope attn factor = {mscale}")

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        # YaRN of the global layers as rope_freqs, a ramp on the rotation count: ggml ramps on the dim index instead
        yarn = self._yarn()
        if yarn is None:
            return
        head_dim = self.hparams["head_dim"]
        theta = float(self.hparams["rope_theta_global"])
        scale = float(yarn["factor"])
        orig_len = int(yarn.get("original_max_position_embeddings", 1048576))
        beta_fast = float(yarn.get("beta_fast", 32.0))
        beta_slow = float(yarn.get("beta_slow", 1.0))

        inv_extrap = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
        inv_interp = inv_extrap / scale
        rotations = orig_len * inv_extrap / (2.0 * math.pi)
        if beta_fast == beta_slow:
            gamma = (rotations >= beta_fast).to(torch.float64)
        else:
            gamma = ((rotations - beta_slow) / (beta_fast - beta_slow)).clamp(0.0, 1.0)
        inv = (1.0 - gamma) * inv_interp + gamma * inv_extrap

        # ggml divides the angle by the factor
        yield (self.format_tensor_name(gguf.MODEL_TENSOR.ROPE_FREQS), (inv_extrap / inv).to(torch.float32))

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, _ = item
        # tied to the embedding
        if name == "lm_head.weight":
            return None
        return super().filter_tensors(item)

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int) -> gguf.GGMLQuantizationType | bool:
        if self.match_model_tensor_name(new_name, gguf.MODEL_TENSOR.ATTN_VALUE_RES_Z, bid) or \
           self.match_model_tensor_name(new_name, gguf.MODEL_TENSOR.ATTN_VALUE_RES_LAMBDA, bid):
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # bare parameters
        if name.endswith((".sink", ".mix", ".mgvr.w_z", ".mgvr.lam")):
            name += ".weight"

        if name.endswith(".mixer.mix.weight"):
            # stored as the share of the attention branch
            data_torch = torch.sigmoid(data_torch.float())

        if name.endswith(".conv.conv.weight"):
            data_torch = data_torch.squeeze(1)

        if name.endswith(".kv_proj.weight"):
            k, v = data_torch.chunk(2, dim=0)
            yield from super().modify_tensors(k, name.replace(".kv_proj.", ".k_proj."), bid)
            yield from super().modify_tensors(v, name.replace(".kv_proj.", ".v_proj."), bid)
            return

        if name.endswith(".mlp.w_gate_up.weight"):
            gate, up = data_torch.chunk(2, dim=0)
            yield from super().modify_tensors(gate, name.replace(".w_gate_up.", ".gate_proj."), bid)
            yield from super().modify_tensors(up, name.replace(".w_gate_up.", ".up_proj."), bid)
            return

        yield from super().modify_tensors(data_torch, name, bid)
