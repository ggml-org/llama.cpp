from __future__ import annotations

import re
from typing import Callable, Iterable, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, gguf
from .deepseek import DeepseekV2Model


@ModelBase.register("GigaChat35ForCausalLM")
@ModelBase.example("ai-sage/GigaChat3.5-432B-A28B")
class GigaChat35Model(DeepseekV2Model):
    model_arch = gguf.MODEL_ARCH.GIGACHAT35
    supports_mtp_export = True
    skip_mtp = False
    _n_main_layers: int

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.no_mtp:
            self.block_count += self.hparams.get("num_nextn_predict_layers", 0)
            self.tensor_map = gguf.get_tensor_name_map(self.model_arch, self.block_count)

    def index_tensors(self, remote_hf_model_id: str | None = None):
        type(self)._n_main_layers = self.hparams["num_hidden_layers"]
        return super().index_tensors(remote_hf_model_id=remote_hf_model_id)

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        filtered = super().filter_tensors(item)
        if filtered is None:
            return None
        name, _ = filtered
        layer = re.match(r"model\.layers\.(\d+)\.", name)
        if layer and int(layer[1]) >= cls._n_main_layers:
            return None if cls.no_mtp else filtered
        if cls.mtp_only and name.rpartition(".")[0] not in (
            "model.embed_tokens", "model.norm", "model.norm.gate_up_projection", "model.norm.gate_down_projection", "lm_head",
        ):
            return None
        return filtered

    def prepare_metadata(self, vocab_only: bool):
        from_dir = self.fname_out.is_dir()
        super().prepare_metadata(vocab_only=vocab_only)
        if self.mtp_only and from_dir:
            name = gguf.naming_convention(self.metadata.name, self.metadata.basename, self.metadata.finetune,
                                          self.metadata.version, size_label=None, output_type=self.ftype.name.partition("_")[2])
            self.fname_out = self.fname_out.parent / f"mtp-{name}.gguf"

    def set_vocab(self):
        self._set_vocab_gpt2()

    def set_gguf_parameters(self):
        if self.hparams.get("use_mla_scaling_factor") is not True:
            raise ValueError("GigaChat35 requires use_mla_scaling_factor=True")
        for key, value in {
            "rope_interleave": True,
            "hidden_act": "silu",
            "norm_type": "ZeroCenteredGatedNorm",
            "layernorm_type": "pre_post",
            "layernorm_gating_weight": 2.0,
            "gated_attention": True,
            "linear_attention_type": "GigaChat35GatedDeltaNet",
            "linear_gating_type": "gated_rmsnorm_sigmoid_zero_centered",
            "linear_sigmoid_gate_scale": 2.0,
        }.items():
            if self.hparams.get(key) != value:
                raise ValueError(f"GigaChat35 requires {key}={value!r}")
        for key, value in {
            "attention_bias": False,
            "use_shared_expert_sigmoid": False,
            "linear_use_short_conv": True,
            "linear_use_legacy_qkvz_layout": False,
            "final_logit_softcapping": None,
            "scoring_func": "sigmoid",
            "nextn_is_sparse": False,
        }.items():
            if self.hparams.get(key, value) != value:
                raise ValueError(f"GigaChat35 requires {key}={value!r}")
        norm_eps = self.hparams.get("linear_attn_o_norm_eps")
        # the base and Reasoning configs have different defaults for this key
        if "linear_attn_o_norm_eps" not in self.hparams and self.hparams["rms_norm_eps"] != 1e-6:
            raise ValueError("GigaChat35 requires explicit linear_attn_o_norm_eps when rms_norm_eps differs from 1e-6")
        if norm_eps is not None and norm_eps != self.hparams["rms_norm_eps"]:
            raise ValueError("GigaChat35 requires linear_attn_o_norm_eps to match rms_norm_eps")
        if self.rope_parameters.get("rope_type") != "yarn":
            raise ValueError("GigaChat35 only supports YaRN RoPE scaling")
        rope_factor = self.rope_parameters.get("factor")
        if rope_factor is None or rope_factor < 1:
            raise ValueError("GigaChat35 requires a RoPE scaling factor >= 1")
        if self.rope_parameters.get("mscale", 1.0) != 1.0:
            raise ValueError("GigaChat35 requires RoPE mscale=1")
        if self.rope_parameters.get("mscale_all_dim") != 1.0:
            raise ValueError("GigaChat35 requires RoPE mscale_all_dim=1")
        for key in ("n_group", "topk_group", "first_k_dense_replace", "routed_scaling_factor", "norm_topk_prob"):
            if self.hparams.get(key) is None:
                raise ValueError(f"GigaChat35 requires explicit {key}")
        if "q_lora_rank" not in self.hparams:
            raise ValueError("GigaChat35 requires explicit q_lora_rank")

        # drop head_dim (== qk_rope_head_dim) so the key/value lengths are not derived from it
        self.hparams.pop("head_dim", None)
        if self.hparams["routed_scaling_factor"] == 0:
            raise ValueError("GigaChat35 does not support routed_scaling_factor=0")
        self.hparams["scoring_func"] = "sigmoid"
        if self.hparams["q_lora_rank"] is None:
            self.hparams["q_lora_rank"] = 0
        super().set_gguf_parameters()
        hparams = self.hparams
        if not self.no_mtp and (n_nextn := hparams.get("num_nextn_predict_layers")) is not None:
            self.gguf_writer.add_nextn_predict_layers(n_nextn)

        self.gguf_writer.add_expert_shared_feed_forward_length(hparams["moe_intermediate_size"] * hparams["n_shared_experts"])

        # the norm gate rank is only known from the weights, which a vocab-only conversion may not have
        if (norm_gate := self.model_tensors.get("model.norm.gate_up_projection.weight")) is not None:
            self.gguf_writer.add_norm_gate_rank(norm_gate().shape[0])

        # gated delta net
        self.gguf_writer.add_ssm_conv_kernel(hparams["linear_conv_kernel_dim"])
        self.gguf_writer.add_ssm_state_size(hparams["linear_key_head_dim"])
        self.gguf_writer.add_ssm_group_count(hparams["linear_num_key_heads"])
        self.gguf_writer.add_ssm_time_step_rank(hparams["linear_num_value_heads"])
        self.gguf_writer.add_ssm_inner_size(hparams["linear_value_head_dim"] * hparams["linear_num_value_heads"])

        # main layers not listed in full_attention_layers are recurrent, the MTP layers are not
        full_attention_layers = set(hparams["full_attention_layers"])
        n_main_layers = hparams["num_hidden_layers"]
        self.gguf_writer.add_recurrent_layers(
            [il < n_main_layers and il not in full_attention_layers for il in range(self.block_count)])

        # the reference clamps dense layers too, not only experts
        swiglu_limit = float(hparams["swiglu_limit"])
        self.gguf_writer.add_swiglu_clamp_exp([swiglu_limit] * self.block_count)
        self.gguf_writer.add_swiglu_clamp_shexp([swiglu_limit] * self.block_count)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # all GigaChat norms are zero-centered, including self_attn.norm (unlike Qwen3-Next)
        if name.endswith("norm.weight"):
            data_torch = data_torch.to(torch.float32) + 1

        if name.endswith(".A_log"):
            data_torch = -torch.exp(data_torch)
        elif name.endswith(".dt_bias"):
            name = name.rpartition(".dt_bias")[0] + ".dt_proj.bias"
        elif name.endswith(".conv1d.weight"):
            data_torch = data_torch.squeeze()

        if name.endswith((".in_proj_qkvz.weight", ".in_proj_ba.weight")):
            n_k_heads = self.hparams["linear_num_key_heads"]
            n_v_per_k = self.hparams["linear_num_value_heads"] // n_k_heads
            groups = data_torch.reshape(n_k_heads, -1, data_torch.shape[1])

            if name.endswith(".in_proj_qkvz.weight"):
                k_dim = self.hparams["linear_key_head_dim"]
                v_dim = self.hparams["linear_value_head_dim"] * n_v_per_k
                q, k, v, z = groups.split((k_dim, k_dim, v_dim, v_dim), dim=1)
                qkv = torch.cat([part.flatten(0, 1) for part in (q, k, v)])
                yield self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_QKV,  bid, ".weight"), qkv
                yield self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_GATE, bid, ".weight"), z.flatten(0, 1)
            else:
                beta, alpha = groups.split(n_v_per_k, dim=1)
                yield self.format_tensor_name(gguf.MODEL_TENSOR.SSM_BETA,  bid, ".weight"), beta.flatten(0, 1)
                yield self.format_tensor_name(gguf.MODEL_TENSOR.SSM_ALPHA, bid, ".weight"), alpha.flatten(0, 1)
            return

        yield from super().modify_tensors(data_torch, name, bid)
