from __future__ import annotations

import json
import os

import torch

from .base import ModelBase, TextModel, gguf


@ModelBase.register("Dory2ForCausalLM")
@ModelBase.example("nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16")
class Dory2Model(TextModel):
    model_arch = gguf.MODEL_ARCH.DORY2

    def set_vocab(self):
        self._set_vocab_gpt2()

    def set_gguf_parameters(self):
        if self.find_hparam(["hidden_act"]) != "relu2":
            raise ValueError("Dory 2.0 requires relu2 activation")
        if self.fuse_qkv:
            raise ValueError("Dory 2.0 requires separate Q/K/V projections")

        super().set_gguf_parameters()
        w = self.gguf_writer
        w.add_input_layer_count(self.find_hparam(["n_input_layers"]))
        w.add_recurrent_layer_count(self.find_hparam(["n_recurrent_layers"]))
        w.add_output_layer_count(self.find_hparam(["n_output_layers"]))
        w.add_num_loops(self.find_hparam(["n_recurrent_loops"]))
        patterns = {"linear_attention": "M", "full_attention": "*", "mlp": "-"}
        w.add_layer_pattern("".join(patterns[t] for t in self.find_hparam(["layer_types"])))
        w.add_recurrent_kv_cache_mode(self.hparams.get("recurrent_kv_cache_mode", "per_loop"))
        w.add_loop_conditioning_hidden_size(self.find_hparam(["loop_conditioning_hidden_size"]))
        w.add_loop_conditioning_max_loops(self.find_hparam(["loop_conditioning_max_loops"]))
        w.add_loop_adapter_rank(self.find_hparam(["loop_adapter_rank"]))
        w.add_loop_input_mixing(self.find_hparam(["loop_input_mixing"]))
        w.add_ssm_conv_kernel(self.find_hparam(["linear_conv_kernel_dim"]))
        w.add_ssm_inner_size(self.find_hparam(["linear_num_value_heads"]) * self.find_hparam(["linear_value_head_dim"]))
        w.add_ssm_state_size(self.find_hparam(["linear_key_head_dim"]))
        w.add_ssm_time_step_rank(self.find_hparam(["linear_num_value_heads"]))
        w.add_ssm_group_count(self.find_hparam(["linear_num_key_heads"]))
        w.add_ssm_householder_count(self.find_hparam(["linear_num_householder"]))

    # Per-matrix quantized checkpoints (config "per_tensor_quantization") mix BF16, NVFP4 and MXFP8
    # matrices. NVFP4 matrices and their per-tensor scale are written natively by the base class.
    # ggml has no MXFP8 type, so MXFP8 matrices are written as BF16: an MXFP8 value is an E4M3
    # value times a power of two, which BF16 holds exactly (checked for every element).
    # With --fp8-as-q8 they are written as Q8_0 instead, which is smaller but not exact.
    def prepare_tensors(self):
        self._prepare_per_matrix_quantization()
        super().prepare_tensors()

    def _prepare_per_matrix_quantization(self):
        spec = self.hparams.get("per_tensor_quantization")
        if not spec:
            return
        if self.ftype != gguf.LlamaFileType.MOSTLY_BF16:
            raise ValueError("Per-matrix quantized Dory 2.0 checkpoints must be converted with --outtype bf16")
        with open(self.dir_model / spec.get("allocation", "quantization_allocation.json"), encoding="utf-8") as f:
            formats = json.load(f)["formats"]
        tensors = self.model_tensors
        aux = {n for n in tensors if n.endswith((".weight_scale", ".weight_scale_2"))}
        if set(formats) != set(tensors) - aux:
            raise ValueError("quantization allocation does not match the checkpoint tensors")
        expected = set()
        for name, fmt in formats.items():
            scale, scale2 = name + "_scale", name + "_scale_2"
            if fmt == "NVFP4":
                if tensors[name]().dtype != torch.uint8 or tensors[scale]().dtype != torch.float8_e4m3fn:
                    raise ValueError(f"NVFP4 tensor {name!r} has unexpected storage")
                expected |= {scale, scale2}
            elif fmt == "MXFP8":
                weight, block_scale = tensors[name], tensors.pop(scale)
                if weight().dtype != torch.float8_e4m3fn or block_scale().dtype != torch.uint8:
                    raise ValueError(f"MXFP8 tensor {name!r} has unexpected storage")
                tensors[name] = lambda n=name, w=weight, s=block_scale: self._dequant_mxfp8(n, w(), s())
                if self._fp8_as_q8:
                    # opt-in (--fp8-as-q8): smaller, but these matrices are re-quantized and no longer exact
                    self._fp8_dequantized.add(name)
                aux.discard(scale)
            elif fmt != "BF16":
                raise ValueError(f"Unsupported format {fmt!r} for {name!r}")
        if aux != expected:
            raise ValueError("unexpected quantization scale tensors in the checkpoint")
        if receipt := os.environ.get("DORY2_QUANT_RECEIPT"):
            with open(receipt, "w", encoding="utf-8") as f:
                json.dump({n: {"gguf": self._gguf_name(n), "format": fmt} for n, fmt in formats.items()}, f, indent=1)
        # W4A16: 4-bit weights, activations stay in floating point
        self.hparams["quantization_config"] = {"quant_algo": "W4A16_NVFP4"}

    @staticmethod
    def _dequant_mxfp8(name, weight, block_scale):
        from .base import LazyTorchTensor
        weight = LazyTorchTensor.to_eager(weight)
        block_scale = LazyTorchTensor.to_eager(block_scale)
        n, k = weight.shape
        if tuple(block_scale.shape) != (n, k // 32) or k % 32:
            raise ValueError(f"MXFP8 tensor {name!r} has incompatible shapes")
        # value = E4M3 element * 2^(E8M0 block exponent - 127), one exponent per 32 elements of a row
        exponent = block_scale.to(torch.float64) - 127.0
        data = (weight.to(torch.float64).reshape(n, k // 32, 32) * torch.exp2(exponent).unsqueeze(-1)).reshape(n, k)
        out = data.to(torch.bfloat16)
        if not torch.isfinite(data).all() or not torch.equal(out.to(torch.float64), data):
            raise ValueError(f"MXFP8 tensor {name!r} is not exactly representable in BF16")
        return out.to(torch.float32)

    def _gguf_name(self, name):
        mapped = self.map_tensor_name(name)
        if name.endswith(".dt_bias"):
            mapped += ".bias"
        elif not name.endswith(".A_log") and not mapped.endswith((".weight", ".bias")):
            mapped += ".weight"
        return mapped

    def modify_tensors(self, data_torch, name, bid):
        mapped = self._gguf_name(name)
        if name.endswith(".A_log"):
            data_torch = -torch.exp(data_torch.float())
        if name.endswith(".conv1d.weight"):
            data_torch = data_torch.squeeze(1)
        yield mapped, data_torch
