from __future__ import annotations

from typing import Iterable, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, TextModel, gguf


@ModelBase.register("OlalaForCausalLM")
@ModelBase.example("OVHaiLLM/Olala-v1.0-mini-7A1B")
class OlalaModel(TextModel):
    model_arch = gguf.MODEL_ARCH.OLALA

    # the graph implements this variant only
    _REQUIRED = {
        "normalization_type": "rmsnorm",
        "zero_centered_gamma": True,
        "normalize_embeddings_ngpt": True,
        "normalize_embeddings": False,
        "geodesic_update": True,
        "layer_norm_scaling": False,
        "final_norm": False,
        "normalize_lm_head": False,
        "logits_scaling_ngpt": False,
        "tie_lm_head": False,
        "cosnet": False,
        "mixer_gn": False,
        "use_value_embedding": False,
        "moe": True,
        "layers_mlp_config": "",
        "moe_shared_expert_gate": False,
        "gate_attn": True,
        "gate_type": "elementwise",
        "gate_act": "silu",
        "zero_centered_gate": True,
        "qk_norm": True,
        "token_shift_attn": True,
        "scalable_softmax": True,
        "xsa": False,
        "rope_theta": 0.0,
        "mamba_ngroups": 1,
        "mamba3_add_trapezoid": True,
        "mamba3_is_A_dd": True,
        "mamba3_remove_conv": True,
        "mamba3_rope": True,
        "mamba3_postgate_norm": False,
    }

    # the reference block adds this constant to the gate projection when zero_centered_gate is set
    _GATE_BIAS = 1.15

    # names of the checkpoint tensors without a .weight/.bias suffix
    _RENAME = {
        "mixer.dt_bias":        "mixer.dt.bias",
        "mixer.B_bias":         "mixer.B.bias",
        "mixer.C_bias":         "mixer.C.bias",
        "mixer.softmax_scaler": "mixer.softmax_scaler.weight",
        "mlp.expert_bias":      "mlp.expert.bias",
    }

    _IN_PROJ = ("mixer.in_proj.weight", "mixer.in_proj_dyn.weight")
    # mini 7A1B: layer -> (log2 a, log2 t), measured so the inputs of ffn_down_exps and ffn_latent_up stay ~10x under
    # the F16 block sum of the Q8 activation blocks. relu^2(a*x) = a^2*relu^2(x): ffn_up_exps *= a,
    # ffn_down_exps *= t/a^2 and ffn_latent_up *= 1/t give the same output, and powers of two scale BF16 exactly
    _EXPERT_FOLD = {0: (-6, -15), 1: (-5, -12), 3: (-1, -2), 5: (-3, -10), 19: (-2, -8)}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        bad = {k: self.hparams.get(k) for k, v in self._REQUIRED.items() if self.hparams.get(k) != v}
        if bad:
            raise ValueError(f"unsupported Olala config values: {bad}")
        self._parts: dict[tuple[int, str], dict[str, Tensor]] = {}

    def set_gguf_parameters(self):
        hparams = self.hparams
        n_embd = hparams["hidden_size"]
        head_dim = hparams["head_dim"]
        d_inner = hparams["expand_factor"] * n_embd
        d_state = hparams["mamba_d_state"]
        n_noise = hparams["num_attention_heads"] - hparams["num_signal_heads_diff"]

        self.gguf_writer.add_block_count(self.block_count)
        # the attention window of the reference implementation
        self.gguf_writer.add_context_length(hparams["slw_wsize"])
        self.gguf_writer.add_embedding_length(n_embd)
        self.gguf_writer.add_head_count(hparams["num_attention_heads"])
        # the noise heads of the differential attention are the kv heads, 0 marks a Mamba-3 layer
        self.gguf_writer.add_head_count_kv([n_noise if t == "V" else 0 for t in hparams["layers_config"]])
        self.gguf_writer.add_key_length(head_dim)
        self.gguf_writer.add_value_length(head_dim)
        self.gguf_writer.add_layer_norm_rms_eps(hparams["norm_epsilon"])
        self.gguf_writer.add_attn_logit_softcapping(hparams["softcap_attn"])
        self.gguf_writer.add_attention_scale(1.0 / head_dim if hparams["use_completed_p"] else head_dim ** -0.5)
        self.gguf_writer.add_tpa_rank(hparams["tpa_rank"])

        self.gguf_writer.add_expert_count(hparams["moe_num_routed_experts"])
        self.gguf_writer.add_expert_used_count(hparams["moe_num_active_experts"])
        self.gguf_writer.add_expert_feed_forward_length(hparams["moe_routed_intermediate_size"])
        self.gguf_writer.add_expert_shared_feed_forward_length(hparams["moe_shared_intermediate_size"])
        self.gguf_writer.add_moe_latent_size(hparams["moe_routed_input_dim"])
        self.gguf_writer.add_expert_weights_scale(hparams["moe_routed_scaling_factor"])
        self.gguf_writer.add_expert_weights_norm(True)
        self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)

        self.gguf_writer.add_ssm_inner_size(d_inner)
        self.gguf_writer.add_ssm_state_size(d_state)
        self.gguf_writer.add_ssm_time_step_rank(d_inner // hparams["mamba_headdim"])
        self.gguf_writer.add_ssm_group_count(hparams["mamba_ngroups"])
        self.gguf_writer.add_ssm_mimo_rank(hparams["mamba_mimo_dim"])
        # Mamba-3 rotates the first half of the B and C state dims by the data-dependent angles
        self.gguf_writer.add_rope_dimension_count(d_state // 2)

        self.gguf_writer.add_file_type(self.ftype)

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int) -> gguf.GGMLQuantizationType | bool:
        if any(self.match_model_tensor_name(new_name, key, bid, suffix=suffix) for key, suffix in (
                (gguf.MODEL_TENSOR.SSM_B,        ".bias"),
                (gguf.MODEL_TENSOR.SSM_C,        ".bias"),
                (gguf.MODEL_TENSOR.SSM_MIMO_X,   ""),
                (gguf.MODEL_TENSOR.SSM_MIMO_Z,   ""),
                (gguf.MODEL_TENSOR.SSM_MIMO_OUT, ""))):
            return gguf.GGMLQuantizationType.F32
        # weights scaled up by the expert fold below, and an input past the F16 range
        if self.match_model_tensor_name(new_name, gguf.MODEL_TENSOR.MOE_LATENT_UP, bid):
            return gguf.GGMLQuantizationType.F32 if self.ftype == gguf.LlamaFileType.ALL_F32 else gguf.GGMLQuantizationType.BF16
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if bid is not None:
            local = name.removeprefix(f"model.layers.{bid}.")
            if local.endswith(".prosres_scalar"):
                return
            if local in self._IN_PROJ:
                # one projection for z, x, dt, A, trap per head, then B, C and the angles
                p = self._parts.setdefault((bid, "in_proj"), {})
                p[local] = data_torch
                if len(p) == len(self._IN_PROJ):
                    del self._parts[(bid, "in_proj")]
                    data_torch = torch.cat([p[n] for n in self._IN_PROJ], dim=0)
                    yield self.map_tensor_name(f"model.layers.{bid}.{self._IN_PROJ[0]}"), data_torch
                return
            if local == "mixer_proj.weight":
                attn = self.hparams["layers_config"][bid] == "V"
                yield self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_OUT if attn else gguf.MODEL_TENSOR.SSM_OUT, bid), data_torch
                return
            if local.startswith(("geodesic_mixer.", "geodesic_mlp.")):
                # theta * scale + bias is divided by the layer number: fold it in
                suffix = ".weight" if local.endswith(".scale") else ".bias"
                name = f"model.layers.{bid}.{local.rsplit('.', 1)[0]}{suffix}"
                data_torch = data_torch.float().reshape(1) / (bid + 1)
            elif local in self._RENAME:
                name = f"model.layers.{bid}.{self._RENAME[local]}"

        new_name = self.map_tensor_name(name)

        if self.block_count == 36 and bid in self._EXPERT_FOLD:
            la, lt = self._EXPERT_FOLD[bid]
            for key, e in ((gguf.MODEL_TENSOR.FFN_UP_EXP, la), (gguf.MODEL_TENSOR.FFN_DOWN_EXP, lt - 2 * la), (gguf.MODEL_TENSOR.MOE_LATENT_UP, -lt)):
                if self.match_model_tensor_name(new_name, key, bid):
                    data_torch = data_torch * 2.0 ** e

        if any(self.match_model_tensor_name(new_name, key, bid) for key in (
                gguf.MODEL_TENSOR.SSM_B_NORM,
                gguf.MODEL_TENSOR.SSM_C_NORM,
                gguf.MODEL_TENSOR.ATTN_Q_NORM,
                gguf.MODEL_TENSOR.ATTN_K_NORM)):
            # zero-centered gamma
            data_torch = data_torch + 1
        elif any(self.match_model_tensor_name(new_name, key, bid) for key in (
                gguf.MODEL_TENSOR.ATTN_TPA_K_A,
                gguf.MODEL_TENSOR.ATTN_TPA_V_A)):
            # K and V are the product of the A and B factors divided by the rank: fold it into A
            data_torch = data_torch / self.hparams["tpa_rank"]
        elif self.match_model_tensor_name(new_name, gguf.MODEL_TENSOR.ATTN_GATE, bid):
            yield self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_GATE, bid, ".bias"), torch.full((data_torch.shape[0],), self._GATE_BIAS)

        yield new_name, data_torch
