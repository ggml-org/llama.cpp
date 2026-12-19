"""Test FP8 conversion with small synthetic checkpoints; no GPU or model downloads required.

Install dependencies and run from the repository root:
    python -m pip install -r requirements/requirements-convert_hf_to_gguf.txt
    python -m unittest discover -s tests -p 'test_conversion_fp8.py' -v

Use unittest discovery so the repository root is available for imports.
"""

from __future__ import annotations

import json
from itertools import permutations
from pathlib import Path
import tempfile
import traceback
import unittest

import numpy as np
import torch
from safetensors.torch import save_file

from conversion.base import LazyTorchTensor, gguf
from conversion.deepseek import DeepseekV2Model
from conversion.inkling2 import Inkling2Model, _E4M3, _E2M1
from conversion.limite import LimiteModel
from conversion.llama import LlamaModel
from conversion.nemotron import NemotronHModel
from conversion.phi import PhiMoeModel
from conversion.qwen import Qwen2MoeModel, Qwen3NextModel
from conversion.qwen4exp import Qwen4ExpTextModel
from conversion.rwkv import Rwkv6Model


class ForcedF16Model(Qwen2MoeModel):
    model_arch = gguf.MODEL_ARCH.QWEN2MOE

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        if name.endswith("q_proj.weight"):
            return gguf.GGMLQuantizationType.F16
        return super().tensor_force_quant(name, new_name, bid, n_dims)


class OffsetNormModel(Qwen2MoeModel):
    model_arch = gguf.MODEL_ARCH.QWEN2MOE

    def modify_tensors(self, data_torch, name, bid):
        if name.endswith("input_layernorm.weight"):
            data_torch = data_torch + 1.0
        yield from super().modify_tensors(data_torch, name, bid)


class ReorderedRowsModel(Qwen2MoeModel):
    model_arch = gguf.MODEL_ARCH.QWEN2MOE

    def modify_tensors(self, data_torch, name, bid):
        if name.endswith("q_proj.weight"):
            data_torch = data_torch.flip(0)
        yield from super().modify_tensors(data_torch, name, bid)


class ScaledKModel(LlamaModel):
    model_arch = gguf.MODEL_ARCH.LLAMA

    def set_vocab(self):
        pass

    def get_tensors(self):
        for name in self.hparams["order"]:
            yield name, self.model_tensors[name]()

    def modify_tensors(self, data_torch, name, bid):
        if name.endswith("k_proj.weight"):
            data_torch = data_torch * 0.5
        yield from super().modify_tensors(data_torch, name, bid)


class TestFP8Conversion(unittest.TestCase):
    def convert(self, model_class, tensors, eager=False, check_lazy=False, scan_nvfp4=False, ftype=gguf.LlamaFileType.GUESSED, hparams_override=None, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            try:
                return self._convert(Path(directory), model_class, tensors, eager, check_lazy, scan_nvfp4, ftype, hparams_override, **kwargs)
            except Exception as e:
                # traceback locals keep the safetensors mmap open, which blocks cleanup on Windows
                traceback.clear_frames(e.__traceback__)
                raise

    def _convert(self, path, model_class, tensors, eager, check_lazy, scan_nvfp4, ftype, hparams_override, expected_ftype=None, **kwargs):
        hparams = {
            "model_type": "qwen2_moe",
            "architectures": ["Qwen2MoeForCausalLM"],
            "num_hidden_layers": 1,
            "hidden_size": 4,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "num_experts": 2,
            "qk_nope_head_dim": 2,
            "v_head_dim": 2,
            "quantization_config": {"quant_method": "modelopt"},
        }
        hparams.update(hparams_override or {})
        (path / "config.json").write_text(json.dumps(hparams))
        save_file(tensors, str(path / "model.safetensors"))
        model = model_class(path, ftype, path / "out.gguf", hparams=hparams, eager=eager, **kwargs)
        reads: list[str] = []
        if check_lazy:
            self.assertFalse(eager)

            def track(name, gen):
                tensor = gen()

                def load(source):
                    reads.append(name)
                    return LazyTorchTensor.to_eager(source())

                return LazyTorchTensor(meta=torch.empty(tuple(tensor.shape), dtype=tensor.dtype, device="meta"), args=(gen,), func=load)

            model.model_tensors = {
                name: lambda name=name, gen=gen: track(name, gen)
                for name, gen in model.model_tensors.items()
            }
        if scan_nvfp4:
            model._generate_nvfp4_tensors()
            self.assertEqual(reads, [])
        model.prepare_tensors()
        if expected_ftype is not None:
            model.prepare_metadata(vocab_only=False)
            self.assertEqual(model.ftype, expected_ftype)
        if check_lazy:
            deferred = {model._source_tensor_names[name] for name, tensor in tensors.items()
                        if model._source_tensor_names.get(name) in model.model_tensors and (tensor.numel() != 1 or name.endswith((".weight", ".bias")))}
            self.assertFalse(deferred.intersection(reads), f"Materialized during preparation: {reads}")
            for name, info in model.gguf_writer.tensors[0].items():
                if name.endswith((".weight", ".bias")):
                    self.assertIsInstance(info.tensor, gguf.LazyNumpyTensor)
        result = {
            name: (info.dtype, gguf.LazyNumpyTensor.to_eager(info.tensor).copy())
            for name, info in model.gguf_writer.tensors[0].items()
        }
        if check_lazy:
            self.assertTrue(deferred.intersection(reads))
        return result

    def test_lazy_fp8_export(self):
        name = "model.layers.0.self_attn.q_proj.weight"
        weight = torch.tensor([[1., -1.], [2., -2.]]).to(torch.float8_e4m3fn)
        for channel_scale in (False, True):
            for scan_nvfp4 in (False, True):
                with self.subTest(channel_scale=channel_scale, scan_nvfp4=scan_nvfp4):
                    tensors = {
                        name: weight,
                        name + "_scale": torch.full((2, 1) if channel_scale else (1,), 0.25),
                    }
                    result = self.convert(Qwen2MoeModel, tensors, check_lazy=True, scan_nvfp4=scan_nvfp4)
                    dtype, data = result["blk.0.attn_q.weight"]
                    self.assertEqual(dtype, gguf.GGMLQuantizationType.F8_E4M3)
                    np.testing.assert_array_equal(gguf.dequantize(data, dtype), weight.float().numpy())
                    np.testing.assert_array_equal(result["blk.0.attn_q.scale"][1], [0.25, 0.25] if channel_scale else [0.25])

    def test_mixed_compressed_fp8_block_scale(self):
        name = "model.layers.0.self_attn.q_proj.weight"
        scale = torch.tensor([[0.25, 0.5], [1.0, 2.0]])
        tensors = {
            name: torch.ones((3, 32)).to(torch.float8_e4m3fn),
            name + "_scale": scale,
        }
        config = {
            "quant_method": "compressed-tensors",
            "format": "mixed-precision",
            "config_groups": {
                "nvfp4": {"format": "nvfp4-pack-quantized"},
                "fp8": {"format": "float-quantized", "weights": {
                    "type": "float", "num_bits": 8, "strategy": "block", "block_structure": [2, 16],
                }},
            },
        }
        result = self.convert(Qwen2MoeModel, tensors, check_lazy=True, hparams_override={"quantization_config": config})
        self.assertEqual(set(result), {"blk.0.attn_q.weight"})
        dtype, data = result["blk.0.attn_q.weight"]
        self.assertEqual(dtype, gguf.GGMLQuantizationType.F16)
        expected = scale.repeat_interleave(2, 0).repeat_interleave(16, 1)[:3, :32]
        np.testing.assert_array_equal(data, expected.numpy())

    def test_mixed_compressed_fp8_block_layout_errors(self):
        name = "model.layers.0.self_attn.q_proj.weight"
        tensors = {
            name: torch.ones((3, 32)).to(torch.float8_e4m3fn),
            name + "_scale": torch.ones((2, 2)),
        }
        for configs, message in (
            ([], "requires a block layout"),
            ([{"strategy": "block"}], "requires a block layout"),
            ([{"strategy": "block", "block_structure": [2, 16], "group_size": 16}], "requires a block layout"),
            ([{"strategy": "block", "block_structure": [2, 16]}, {"strategy": "block", "block_structure": [2, 32]}], "ambiguous block layouts"),
        ):
            with self.subTest(configs=configs):
                groups: dict[str, dict[str, object]] = {"nvfp4": {"format": "nvfp4-pack-quantized"}}
                for i, config in enumerate(configs):
                    groups[str(i)] = {"format": "float-quantized", "weights": {"type": "float", "num_bits": 8, **config}}
                config = {"quant_method": "compressed-tensors", "format": "mixed-precision", "config_groups": groups}
                with self.assertRaisesRegex(ValueError, message):
                    self.convert(Qwen2MoeModel, tensors, hparams_override={"quantization_config": config})

    def test_channel_scales_follow_rope_permutation(self):
        for n_head, n_kv_head in ((1, 1), (2, 1)):
            for proj in ("q", "k"):
                n_rows = 8 if proj == "q" else 8 * n_kv_head // n_head
                rows = [0, 4, 1, 5, 2, 6, 3, 7] if n_head == 1 else ([0, 2, 1, 3, 4, 6, 5, 7] if proj == "q" else [0, 2, 1, 3])
                weight = torch.arange(n_rows * 8, dtype=torch.float32).reshape(n_rows, 8).to(torch.float8_e4m3fn)
                for channel_scale in (False, True):
                    scales = (torch.arange(1, n_rows + 1, dtype=torch.float32).reshape(n_rows, 1) / 8) if channel_scale else torch.tensor([0.25])
                    for eager in (False, True):
                        with self.subTest(proj=proj, n_head=n_head, channel_scale=channel_scale, eager=eager):
                            name = f"model.layers.0.self_attn.{proj}_proj.weight"
                            hparams = {"hidden_size": 8, "num_attention_heads": n_head, "num_key_value_heads": n_kv_head}
                            result = self.convert(LlamaModel, {name: weight, name + "_scale": scales}, eager=eager,
                                                  check_lazy=not eager, hparams_override=hparams)
                            target = f"blk.0.attn_{proj}"
                            dtype, data = result[target + ".weight"]
                            self.assertEqual(dtype, gguf.GGMLQuantizationType.F8_E4M3)
                            actual_scale = result[target + ".scale"][1]
                            np.testing.assert_array_equal(actual_scale, scales.numpy().flatten()[rows] if channel_scale else [0.25])
                            np.testing.assert_array_equal(gguf.dequantize(data, dtype) * actual_scale.reshape(-1, 1), (weight.float() * scales).numpy()[rows])

    def test_channel_scales_follow_projection_split(self):
        name = "model.layers.0.linear_attn.in_proj_qkvz.weight"
        for n_v_heads, qkv_rows, z_rows in (
            (2, [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13], [6, 7, 14, 15]),
            (4, [0, 1, 12, 13, 2, 3, 14, 15, 4, 5, 6, 7, 16, 17, 18, 19], [8, 9, 10, 11, 20, 21, 22, 23]),
        ):
            n_rows = len(qkv_rows) + len(z_rows)
            weight = torch.arange(n_rows * 4, dtype=torch.float32).reshape(n_rows, 4).to(torch.float8_e4m3fn)
            hparams = {"mtp_num_hidden_layers": 1, "linear_key_head_dim": 2, "linear_value_head_dim": 2,
                       "linear_num_key_heads": 2, "linear_num_value_heads": n_v_heads}
            for channel_scale in (False, True):
                scales = torch.arange(1, n_rows + 1, dtype=torch.float32).reshape(n_rows, 1) / 32 if channel_scale else torch.tensor([0.25])
                expected = (weight.float() * scales).numpy()
                for eager in (False, True):
                    with self.subTest(n_v_heads=n_v_heads, channel_scale=channel_scale, eager=eager):
                        result = self.convert(Qwen3NextModel, {name: weight, name + "_scale": scales}, eager=eager,
                                              check_lazy=not eager, hparams_override=hparams)
                        for target, rows in (("blk.0.attn_qkv", qkv_rows), ("blk.0.attn_gate", z_rows)):
                            dtype, data = result[target + ".weight"]
                            self.assertEqual(dtype, gguf.GGMLQuantizationType.F8_E4M3)
                            actual_scale = result[target + ".scale"][1]
                            np.testing.assert_array_equal(actual_scale, scales.numpy().flatten()[rows] if channel_scale else [0.25])
                            np.testing.assert_array_equal(gguf.dequantize(data, dtype) * actual_scale.reshape(-1, 1), expected[rows])

    def test_channel_scales_unknown_transform_fallback(self):
        name = "model.layers.0.self_attn.q_proj.weight"
        weight = torch.arange(16, dtype=torch.float32).reshape(4, 4).to(torch.float8_e4m3fn)
        scales = torch.tensor([0.125, 0.25, 0.5, 1.]).reshape(4, 1)
        for eager in (False, True):
            with self.subTest(eager=eager):
                with self.assertLogs("hf-to-gguf", level="WARNING") as logs:
                    result = self.convert(ReorderedRowsModel, {name: weight, name + "_scale": scales}, eager=eager, check_lazy=not eager)
                self.assertIn(f"1 FP8 weights will be dequantized, ReorderedRowsModel cannot keep their per-channel scales (first: {name})", "\n".join(logs.output))
                dtype, data = result["blk.0.attn_q.weight"]
                self.assertEqual(dtype, gguf.GGMLQuantizationType.F16)
                np.testing.assert_array_equal(data, (weight.float() * scales).flip(0).numpy())
                self.assertNotIn("blk.0.attn_q.scale", result)

    def test_mla_scale_fallback(self):
        weight = torch.arange(16, dtype=torch.float32).reshape(4, 4).to(torch.float8_e4m3fn)
        prefix = "model.layers.0.self_attn."
        tensors = {}
        for proj in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj"):
            tensors[prefix + proj + ".weight"] = weight.clone()
            tensors[prefix + proj + ".weight_scale"] = torch.tensor([0.25])
        for eager in (False, True):
            with self.subTest(eager=eager):
                result = self.convert(DeepseekV2Model, tensors, eager=eager)
                self.assertFalse(any(name.endswith(".scale") for name in result))
                np.testing.assert_array_equal(result["blk.0.attn_k_b.weight"][1], (weight.float()[:2].T * 0.25).numpy()[None])
                np.testing.assert_array_equal(result["blk.0.attn_v_b.weight"][1], (weight.float()[2:] * 0.25).numpy()[None])

    def test_block_scales_rejected(self):
        name = "model.layers.0.mlp.down_proj.weight"
        weight = torch.ones((4, 16)).to(torch.float8_e4m3fn)
        for block, shape in (((4, 4), (1, 4)), ((2, 8), (2, 2)), ((1, 16), (4, 1)), ((4, 16), (1, 1))):
            scales = torch.arange(1, int(np.prod(shape)) + 1, dtype=torch.float32).reshape(shape) / 8
            for method in ("compressed-tensors", "fp8", "modelopt"):
                config = {"quant_method": method}
                suffix = "_scale"
                if method == "compressed-tensors":
                    config.update(format="float-quantized", config_groups={"group_0": {"weights": {"type": "float", "num_bits": 8, "strategy": "block", "block_structure": list(block)}}})
                elif method == "fp8":
                    config["weight_block_size"] = list(block)
                    suffix = "_scale_inv"
                elif shape in ((4, 1), (1, 1)):
                    continue
                tensors = {name: weight, name + suffix: scales}
                for eager in (False, True):
                    with self.subTest(block=block, method=method, eager=eager):
                        kwargs = {"eager": eager, "hparams_override": {"quantization_config": config}}
                        with self.assertRaisesRegex(ValueError, "unsupported block/group scale"):
                            self.convert(LlamaModel, tensors, **kwargs)
                        if method != "modelopt":
                            result = self.convert(LlamaModel, tensors, ftype=gguf.LlamaFileType.MOSTLY_F16, **kwargs)
                            expected = scales.repeat_interleave(block[0], 0).repeat_interleave(block[1], 1)
                            np.testing.assert_array_equal(result["blk.0.ffn_down.weight"][1], expected.numpy())

    def test_channel_scale_layouts(self):
        name = "model.layers.0.mlp.down_proj.weight"
        weight = torch.ones((4, 16)).to(torch.float8_e4m3fn)
        for shape in ((4,), (4, 1)):
            scales = torch.arange(1, 5, dtype=torch.float32).reshape(shape) / 8
            for eager in (False, True):
                with self.subTest(shape=shape, eager=eager):
                    config = {"quant_method": "compressed-tensors", "format": "float-quantized", "config_groups": {"group_0": {"weights": {"type": "float", "num_bits": 8, "strategy": "channel"}}}}
                    result = self.convert(LlamaModel, {name: weight, name + "_scale": scales}, eager=eager, hparams_override={"quantization_config": config})
                    self.assertEqual(result["blk.0.ffn_down.weight"][0], gguf.GGMLQuantizationType.F8_E4M3)
                    np.testing.assert_array_equal(result["blk.0.ffn_down.scale"][1], scales.numpy().flatten())

    def test_missing_weight_scale_rejected(self):
        name = "model.layers.0.self_attn.q_proj.weight"
        for nvfp4 in (False, True):
            for eager in (False, True):
                for scale in (None, 1.0, 0.25):
                    with self.subTest(nvfp4=nvfp4, eager=eager, scale=scale):
                        if nvfp4:
                            tensors = {
                                name: torch.zeros((4, 32), dtype=torch.uint8),
                                name + "_scale": torch.ones((4, 4)).to(torch.float8_e4m3fn),
                            }
                            scale_name = name + "_scale_2"
                            config = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
                        else:
                            tensors = {name: torch.ones((4, 4)).to(torch.float8_e4m3fn)}
                            scale_name = name + "_scale"
                            config = {"quant_method": "modelopt"}
                        if scale is not None:
                            tensors[scale_name] = torch.tensor([scale])
                        kwargs = {"eager": eager, "hparams_override": {"quantization_config": config}}
                        if scale is None:
                            with self.assertRaisesRegex(ValueError, "source weight scale is missing"):
                                self.convert(Qwen2MoeModel, tensors, **kwargs)
                        else:
                            result = self.convert(Qwen2MoeModel, tensors, **kwargs)
                            np.testing.assert_array_equal(result["blk.0.attn_q.scale"][1], [scale])

    def test_output_type_override(self):
        name = "model.layers.0.self_attn.q_proj.weight"
        weight = torch.tensor([[1., -1.], [2., -2.]]).to(torch.float8_e4m3fn)
        for eager in (False, True):
            for scaled in (False, True):
                with self.subTest(eager=eager, scaled=scaled):
                    tensors = {name: weight}
                    if scaled:
                        tensors[name + "_scale"] = torch.tensor([0.25])
                    else:
                        with self.assertRaisesRegex(ValueError, "source weight scale is missing"):
                            self.convert(ForcedF16Model, tensors, eager=eager)
                        continue
                    result = self.convert(ForcedF16Model, tensors, eager=eager, check_lazy=not eager)
                    dtype, data = result["blk.0.attn_q.weight"]
                    self.assertEqual(dtype, gguf.GGMLQuantizationType.F16)
                    self.assertNotIn("blk.0.attn_q.scale", result)
                    np.testing.assert_array_equal(data, weight.float().numpy() * (0.25 if scaled else 1.))

    def test_fp8_bias_is_numeric_f32(self):
        bias = torch.tensor([1., -1.]).to(torch.float8_e4m3fn)
        result = self.convert(Qwen2MoeModel, {"model.layers.0.self_attn.q_proj.bias": bias}, check_lazy=True)
        dtype, data = result["blk.0.attn_q.bias"]
        self.assertEqual(dtype, gguf.GGMLQuantizationType.F32)
        np.testing.assert_array_equal(data, [1., -1.])

    def test_fp8_mandatory_f32(self):
        for name, target, shape in (
            ("model.layers.0.linear_attn.conv1d.weight", "blk.0.ssm_conv1d.weight", (4, 1, 4)),
            ("model.layers.0.mlp.gate.weight", "blk.0.ffn_gate_inp.weight", (2, 4)),
        ):
            for eager in (False, True):
                for scaled in (False, True):
                    with self.subTest(name=name, eager=eager, scaled=scaled):
                        weight = torch.arange(int(np.prod(shape)), dtype=torch.float32).reshape(shape).to(torch.float8_e4m3fn)
                        tensors = {name: weight}
                        if scaled:
                            tensors[name + "_scale"] = torch.tensor([0.25])
                        else:
                            with self.assertRaisesRegex(ValueError, "source weight scale is missing"):
                                self.convert(Qwen3NextModel, tensors, eager=eager, hparams_override={"mtp_num_hidden_layers": 1})
                            continue
                        result = self.convert(Qwen3NextModel, tensors, eager=eager, check_lazy=not eager, hparams_override={"mtp_num_hidden_layers": 1})
                        dtype, data = result[target]
                        self.assertEqual(dtype, gguf.GGMLQuantizationType.F32)
                        np.testing.assert_array_equal(data, weight.float().squeeze().numpy() * (0.25 if scaled else 1.))
                        self.assertNotIn(target.removesuffix("weight") + "scale", result)

    def test_fp8_norm_transform(self):
        for shape in ((4,), (2, 2)):
            with self.subTest(shape=shape):
                weight = torch.ones(shape, dtype=torch.float32).to(torch.float8_e4m3fn)
                result = self.convert(OffsetNormModel, {"model.layers.0.input_layernorm.weight": weight, "model.layers.0.input_layernorm.weight_scale": torch.tensor([1.0])}, check_lazy=True)
                dtype, data = result["blk.0.attn_norm.weight"]
                self.assertEqual(dtype, gguf.GGMLQuantizationType.F32)
                np.testing.assert_array_equal(data, np.full(shape, 2.))

    def test_explicit_outtypes(self):
        name = "model.layers.0.self_attn.q_proj.weight"
        weight = torch.ones((4, 256), dtype=torch.float32).to(torch.float8_e4m3fn)
        for ftype, qtype in (
            (gguf.LlamaFileType.ALL_F32, gguf.GGMLQuantizationType.F32),
            (gguf.LlamaFileType.MOSTLY_F16, gguf.GGMLQuantizationType.F16),
            (gguf.LlamaFileType.MOSTLY_BF16, gguf.GGMLQuantizationType.BF16),
            (gguf.LlamaFileType.MOSTLY_Q8_0, gguf.GGMLQuantizationType.Q8_0),
            (gguf.LlamaFileType.MOSTLY_TQ1_0, gguf.GGMLQuantizationType.TQ1_0),
            (gguf.LlamaFileType.MOSTLY_TQ2_0, gguf.GGMLQuantizationType.TQ2_0),
        ):
            for eager in (False, True):
                for scaled in (False, True):
                    with self.subTest(ftype=ftype, eager=eager, scaled=scaled):
                        tensors = {name: weight}
                        if scaled:
                            tensors[name + "_scale"] = torch.tensor([0.25])
                            tensors[name.removesuffix("weight") + "input_scale"] = torch.tensor([0.5])
                        else:
                            with self.assertRaisesRegex(ValueError, "source weight scale is missing"):
                                self.convert(Qwen2MoeModel, tensors, ftype=ftype, eager=eager)
                            continue
                        result = self.convert(Qwen2MoeModel, tensors, ftype=ftype, eager=eager, check_lazy=not eager)
                        self.assertEqual(set(result), {"blk.0.attn_q.weight"})
                        dtype, data = result["blk.0.attn_q.weight"]
                        self.assertEqual(dtype, qtype)
                        np.testing.assert_allclose(gguf.dequantize(data, dtype), np.full((4, 256), 0.25 if scaled else 1.), atol=1e-4)

    def test_embedding_scale_fallback(self):
        name = "model.embed_tokens.weight"
        weight = torch.ones((4, 4), dtype=torch.float32).to(torch.float8_e4m3fn)
        for eager in (False, True):
            with self.subTest(eager=eager):
                result = self.convert(Qwen2MoeModel, {name: weight, name + "_scale": torch.tensor([0.25])}, eager=eager, check_lazy=not eager)
                self.assertEqual(set(result), {"token_embd.weight"})
                dtype, data = result["token_embd.weight"]
                self.assertEqual(dtype, gguf.GGMLQuantizationType.F16)
                np.testing.assert_array_equal(data, np.full((4, 4), 0.25))

    def test_fp8_scale_formats(self):
        name = "model.layers.0.self_attn.q_proj.weight"
        weight = torch.ones((4, 4), dtype=torch.float32).to(torch.float8_e4m3fn)
        for suffix, config in (
            ("_scale_inv", {"quant_method": "fp8"}),
            ("_scale", {"quant_method": "compressed-tensors", "format": "float-quantized", "config_groups": {"group_0": {"weights": {"type": "float", "num_bits": 8, "strategy": "tensor"}}}}),
        ):
            for ftype in (gguf.LlamaFileType.GUESSED, gguf.LlamaFileType.MOSTLY_F16):
                with self.subTest(suffix=suffix, ftype=ftype):
                    result = self.convert(Qwen2MoeModel, {name: weight, name + suffix: torch.tensor([0.25])}, ftype=ftype, hparams_override={"quantization_config": config}, check_lazy=True)
                    dtype, data = result["blk.0.attn_q.weight"]
                    if ftype == gguf.LlamaFileType.GUESSED:
                        self.assertEqual(dtype, gguf.GGMLQuantizationType.F8_E4M3)
                        np.testing.assert_array_equal(result["blk.0.attn_q.scale"][1], [0.25])
                    else:
                        self.assertEqual(dtype, gguf.GGMLQuantizationType.F16)
                        self.assertEqual(set(result), {"blk.0.attn_q.weight"})
                        np.testing.assert_array_equal(data, np.full((4, 4), 0.25))

    def test_expert_naming(self):
        for model_class, prefix, projections, hparams in (
            (LlamaModel, "model.layers.0.block_sparse_moe", (("w1", "gate"), ("w3", "up"), ("w2", "down")), {"num_local_experts": 2}),
            (PhiMoeModel, "model.layers.0.block_sparse_moe", (("w1", "gate"), ("w3", "up"), ("w2", "down")), {"max_position_embeddings": 16, "rope_scaling": {"original_max_position_embeddings": 16}}),
            (NemotronHModel, "backbone.layers.0.mixer", (("up_proj", "up"), ("down_proj", "down")), {"num_experts_per_tok": 1, "n_routed_experts": 2, "head_dim": 4, "num_heads": 1, "n_groups": 1, "hybrid_override_pattern": "E"}),
        ):
            for eager in (False, True):
                for mixed in (False, True):
                    with self.subTest(model=model_class.__name__, eager=eager, mixed=mixed):
                        tensors = {}
                        for expert in (1, 0):
                            for proj, _ in projections:
                                name = f"{prefix}.experts.{expert}.{proj}.weight"
                                dtype = torch.float16 if mixed and expert == 1 else torch.float8_e4m3fn
                                tensors[name] = torch.ones((4, 4), dtype=torch.float32).to(dtype)
                                tensors[name + "_scale"] = torch.tensor([0.25 * (expert + 1)])
                        result = self.convert(model_class, tensors, hparams_override=hparams, eager=eager, check_lazy=not eager)
                        for _, proj in projections:
                            dtype, data = result[f"blk.0.ffn_{proj}_exps.weight"]
                            if mixed:
                                self.assertEqual(dtype, gguf.GGMLQuantizationType.F16)
                                np.testing.assert_array_equal(data, np.array([np.full((4, 4), 0.25), np.full((4, 4), 0.5)]))
                                self.assertNotIn(f"blk.0.ffn_{proj}_exps.scale", result)
                            else:
                                self.assertEqual(dtype, gguf.GGMLQuantizationType.F8_E4M3)
                                np.testing.assert_array_equal(gguf.dequantize(data, dtype), np.ones((2, 4, 4)))
                                np.testing.assert_array_equal(result[f"blk.0.ffn_{proj}_exps.scale"][1], [0.25, 0.5])

    def test_mixed_experts(self):
        for eager in (False, True):
            for other in ("f16", "channel", "unscaled"):
                with self.subTest(eager=eager, other=other):
                    tensors = {}
                    for expert in range(2):
                        for proj in ("gate", "up", "down"):
                            name = f"model.layers.0.mlp.experts.{expert}.{proj}_proj.weight"
                            dtype = torch.float16 if expert == 1 and other == "f16" else torch.float8_e4m3fn
                            tensors[name] = torch.ones((4, 4), dtype=torch.float32).to(dtype)
                            if expert == 0:
                                tensors[name + "_scale"] = torch.tensor([0.25])
                            elif other == "channel":
                                tensors[name + "_scale"] = torch.full((4, 1), 0.5)
                    if other == "unscaled":
                        with self.assertRaisesRegex(ValueError, "source weight scale is missing"):
                            self.convert(Qwen2MoeModel, tensors, eager=eager)
                        continue
                    result = self.convert(Qwen2MoeModel, tensors, eager=eager, check_lazy=not eager)
                    self.assertEqual(len(result), 3)
                    for proj in ("gate", "up", "down"):
                        dtype, data = result[f"blk.0.ffn_{proj}_exps.weight"]
                        self.assertEqual(dtype, gguf.GGMLQuantizationType.F16)
                        np.testing.assert_array_equal(data[0], np.full((4, 4), 0.25))
                        np.testing.assert_array_equal(data[1], np.full((4, 4), 0.5 if other == "channel" else 1.))

    def test_uniform_experts_stay_fp8(self):
        tensors = {}
        for expert in range(2):
            for proj in ("gate", "up", "down"):
                name = f"model.layers.0.mlp.experts.{expert}.{proj}_proj.weight"
                tensors[name] = torch.ones((4, 4), dtype=torch.float32).to(torch.float8_e4m3fn)
                tensors[name + "_scale"] = torch.tensor([0.25 * (expert + 1)])
        result = self.convert(Qwen2MoeModel, tensors, fuse_gate_up_exps=True, check_lazy=True)
        for proj in ("gate", "up", "down"):
            dtype, data = result[f"blk.0.ffn_{proj}_exps.weight"]
            self.assertEqual(dtype, gguf.GGMLQuantizationType.F8_E4M3)
            np.testing.assert_array_equal(gguf.dequantize(data, dtype), np.ones((2, 4, 4)))
            np.testing.assert_array_equal(result[f"blk.0.ffn_{proj}_exps.scale"][1], [0.25, 0.5])

        unscaled = {name: tensor for name, tensor in tensors.items() if name.endswith(".weight")}
        with self.assertRaisesRegex(ValueError, "source weight scale is missing"):
            self.convert(Qwen2MoeModel, unscaled, check_lazy=True)

    def test_fp8_as_q8(self):
        name = "model.layers.0.self_attn.q_proj.weight"
        tensors = {
            name: torch.ones((4, 32), dtype=torch.float32).to(torch.float8_e4m3fn),
            name + "_scale": torch.tensor([0.25]),
        }
        result = self.convert(Qwen2MoeModel, tensors, fp8_as_q8=True)
        self.assertNotIn("blk.0.attn_q.scale", result)
        dtype, data = result["blk.0.attn_q.weight"]
        self.assertEqual(dtype, gguf.GGMLQuantizationType.Q8_0)
        np.testing.assert_allclose(gguf.dequantize(data, dtype), np.full((4, 32), 0.25), atol=1e-4)

    def test_modelopt_block_scale_inv(self):
        name = "model.layers.0.self_attn.q_proj.weight"
        weight = (torch.arange(32, dtype=torch.float32).reshape(4, 8) - 16).to(torch.float8_e4m3fn)
        scale = torch.tensor([[0.25, 0.5], [1.0, 2.0]])
        expected = weight.float() * scale.repeat_interleave(2, 0).repeat_interleave(4, 1)
        for eager in (False, True):
            with self.subTest(eager=eager):
                result = self.convert(Qwen2MoeModel, {name: weight, name + "_scale_inv": scale}, eager=eager, check_lazy=not eager)
                self.assertEqual(set(result), {"blk.0.attn_q.weight"})
                dtype, data = result["blk.0.attn_q.weight"]
                self.assertEqual(dtype, gguf.GGMLQuantizationType.F16)
                np.testing.assert_array_equal(data, expected.numpy())

        with self.assertRaisesRegex(ValueError, "not tiled"):
            self.convert(Qwen2MoeModel, {name: weight, name + "_scale_inv": torch.ones((3, 2))})

        # a scalar scale keeps the FP8 bytes, as with weight_scale
        result = self.convert(Qwen2MoeModel, {name: weight, name + "_scale_inv": torch.tensor([0.25])}, check_lazy=True)
        self.assertEqual(result["blk.0.attn_q.weight"][0], gguf.GGMLQuantizationType.F8_E4M3)
        np.testing.assert_array_equal(result["blk.0.attn_q.scale"][1], [0.25])

    def test_fp8_as_q8_requires_source_scale(self):
        name = "model.layers.0.self_attn.q_proj.weight"
        for dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            for eager in (False, True):
                with self.subTest(dtype=dtype, eager=eager):
                    tensors = {name: torch.ones((4, 32)).to(dtype)}
                    with self.assertRaisesRegex(ValueError, "source weight scale is missing"):
                        self.convert(Qwen2MoeModel, tensors, fp8_as_q8=True, eager=eager)

    def test_nvfp4_writes_unit_scales(self):
        for experts in (False, True):
            with self.subTest(experts=experts):
                names = ["model.layers.0.self_attn.q_proj.weight"]
                targets = ["blk.0.attn_q"]
                if experts:
                    names = [f"model.layers.0.mlp.experts.{expert}.{proj}_proj.weight"
                             for expert in range(2) for proj in ("gate", "up", "down")]
                    targets = [f"blk.0.ffn_{proj}_exps" for proj in ("gate", "up", "down")]
                tensors = {}
                for name in names:
                    tensors[name] = torch.zeros((2, 32), dtype=torch.uint8)
                    tensors[name + "_scale"] = torch.ones((2, 4)).to(torch.float8_e4m3fn)
                with self.assertRaisesRegex(ValueError, "source weight scale is missing"):
                    self.convert(Qwen2MoeModel, tensors, eager=True, scan_nvfp4=True)
                for name in names:
                    tensors[name + "_scale_2"] = torch.tensor([1.0])
                    tensors[name.removesuffix("weight") + "input_scale"] = torch.tensor([1.0])
                result = self.convert(Qwen2MoeModel, tensors, eager=True, scan_nvfp4=True)
                for target in targets:
                    np.testing.assert_array_equal(result[target + ".scale"][1], [1.0, 1.0] if experts else [1.0])
                    self.assertNotIn(target + ".input_scale", result)

    def test_nvfp4_requires_block_scale(self):
        name = "model.layers.0.self_attn.q_proj.weight"
        tensors = {name: torch.zeros((2, 32), dtype=torch.uint8), name + "_scale_2": torch.tensor([1.0])}
        with self.assertRaisesRegex(ValueError, "source block scale .* is missing"):
            self.convert(Qwen2MoeModel, tensors, hparams_override={"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}})

    def test_fp8_writes_expert_unit_scales(self):
        tensors = {}
        for expert in range(2):
            for proj in ("gate", "up", "down"):
                name = f"model.layers.0.mlp.experts.{expert}.{proj}_proj.weight"
                tensors[name] = torch.ones((4, 4)).to(torch.float8_e4m3fn)
                tensors[name + "_scale"] = torch.tensor([1.0])
                tensors[name.removesuffix("weight") + "input_scale"] = torch.tensor([1.0])
        for eager in (False, True):
            with self.subTest(eager=eager):
                result = self.convert(Qwen2MoeModel, tensors, eager=eager, check_lazy=not eager)
                for proj in ("gate", "up", "down"):
                    np.testing.assert_array_equal(result[f"blk.0.ffn_{proj}_exps.scale"][1], [1.0, 1.0])
                    self.assertNotIn(f"blk.0.ffn_{proj}_exps.input_scale", result)


class TestInkling2PackedConversion(unittest.TestCase):
    """Conversion of the packed Inkling2 expert weights (see _dequant_expert_chunk in conversion/inkling2.py).

    The checkpoint stores `mlp.experts.w13_weight` (gate and up rows) and `mlp.experts.w2_weight` (down rows) packed:
    - NVFP4: two 4-bit E2M1 codes per byte, one E4M3 scale per 16 weights, times amax[expert] / outer_scale_denominator
    - MXFP8: one E4M3 byte per weight, one power-of-two scale per 32 weights, stored as the exponent byte (2^(byte - 127))

    What the tests pin:
    - decode: packed_checkpoint() decodes the same bytes independently, with torch float8 views and a literal E2M1 table
    - bit-exactness: the converter output must equal that decode bit for bit, for every outtype
    - row interleave: w13 rows alternate gate, up, gate, up; the GGUF tensor holds all gate rows, then all up rows
    """

    N_EXPERT, N_EMBD, N_FF = 2, 64, 160
    E2M1_VALUES = [0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6]

    @staticmethod
    def gate_then_up(w13):
        """Reorders interleaved w13 rows (gate, up, gate, up) to the GGUF layout (all gate rows, then all up rows)."""
        n_expert, n_row, n_col = w13.shape
        return w13.reshape(n_expert, n_row // 2, 2, n_col).transpose(1, 2).reshape(w13.shape)

    @staticmethod
    def interleaved(gate_up):
        """Inverse of gate_then_up()."""
        n_expert, n_row, n_col = gate_up.shape
        return gate_up.reshape(n_expert, 2, n_row // 2, n_col).transpose(1, 2).reshape(gate_up.shape)

    @staticmethod
    def written_bytes(tensor, path):
        """Streams a lazy tensor to a file like the GGUF writer does and returns the bytes."""
        with path.open("wb") as f:
            tensor.tofile(f)
        return path.read_bytes()

    def nvfp4(self, shape, denominator):
        """Packs one NVFP4 projection. Returns the checkpoint tensors by name suffix and the decoded weights."""
        n_expert, n_row, n_col = shape
        index = torch.arange(n_expert * n_row * n_col).reshape(shape)
        codes = ((index * 7 + index // n_col) % 16).to(torch.uint8)
        packed = codes[:, :, ::2] | (codes[:, :, 1::2] << 4)  # low nibble first
        scales = (torch.arange(n_expert * n_row * (n_col // 16)).reshape(n_expert, n_row, n_col // 16) % 126 + 1).to(torch.uint8).view(torch.float8_e4m3fn)
        amax = torch.linspace(0.7, 1.9, n_expert)
        denominator = torch.tensor([denominator])
        decoded = torch.tensor(self.E2M1_VALUES)[codes.long()] * scales.float().repeat_interleave(16, -1)
        decoded *= (amax / denominator)[:, None, None]
        return {"_amax": amax, "_outer_scale_denominator": denominator, "": packed, "_scale": scales}, decoded

    def mxfp8(self, shape):
        """Packs one MXFP8 projection. Returns the checkpoint tensors by name suffix and the decoded weights."""
        n_expert, n_row, n_col = shape
        index = torch.arange(n_expert * n_row * n_col).reshape(shape)
        packed = ((index * 13 + index // n_col) % 256).to(torch.uint8)
        packed[(packed & 127) == 127] = 126  # 0x7f and 0xff are NaN in E4M3
        packed = packed.view(torch.float8_e4m3fn)
        scales = (torch.arange(n_expert * n_row * (n_col // 32)).reshape(n_expert, n_row, n_col // 32) % 7 + 123).to(torch.uint8)
        scales[0, 0, 0] = 0
        decoded = packed.float() * torch.exp2(scales.float() - 127).repeat_interleave(32, -1)
        return {"": packed, "_scale": scales}, decoded

    def packed_checkpoint(self, n_ff=None):
        """Layer 0 is NVFP4, layer 1 is MXFP8. Returns the checkpoint tensors, the hf_quant_config groups and the expected GGUF tensors."""
        n_ff = self.N_FF if n_ff is None else n_ff
        tensors, quant_groups, expected = {}, [], {}
        w13_shape = (self.N_EXPERT, 2 * n_ff, self.N_EMBD)
        w2_shape = (self.N_EXPERT, self.N_EMBD, n_ff)
        for layer, scheme in enumerate(("nvfp4_nearest", "mxfp8_nearest")):
            names = []
            for projection, shape, target in (("w13", w13_shape, "gate_up"), ("w2", w2_shape, "down")):
                name = f"model.llm.layers.{layer}.mlp.experts.{projection}_weight"
                names.append(name)
                if scheme == "nvfp4_nearest":
                    stored, decoded = self.nvfp4(shape, denominator=3.0 if projection == "w13" else 7.0)
                else:
                    stored, decoded = self.mxfp8(shape)
                for suffix, tensor in stored.items():
                    tensors[name + suffix] = tensor
                if projection == "w13":
                    decoded = self.gate_then_up(decoded)
                expected[f"blk.{layer}.ffn_{target}_exps.weight"] = decoded.numpy()
            # the MXFP8 group says [32, 32] but the scales are stored per [1, 32] block: the converter follows the stored shape and warns
            block_shape = [1, 16] if scheme == "nvfp4_nearest" else [32, 32]
            quant_groups.append({"tensors": names, "weight_transform": scheme, "weight_scale_format": "amax_denominator", "weight_block_shape": block_shape})
        return tensors, quant_groups, expected

    def converter(self, path, tensors, quant_groups, ftype=gguf.LlamaFileType.ALL_F32, eager=False, n_ff=None, fp8_as_q8=False, quant_config=None):
        """Writes the checkpoint to path and returns an Inkling2Model on it."""
        n_ff = self.N_FF if n_ff is None else n_ff
        hp = {"model_type": "inkling2_text", "architectures": ["Inkling2ForCausalLM"], "num_hidden_layers": 2, "hidden_size": self.N_EMBD, "moe_intermediate_size": n_ff, "n_routed_experts": self.N_EXPERT, "layer_types": ["hybrid_sliding", "hybrid"]}
        if quant_config is not None:
            hp["quantization_config"] = quant_config
        (path / "config.json").write_text(json.dumps(hp))
        (path / "hf_quant_config.json").write_text(json.dumps({"model": {"parameter_groups": quant_groups}}))
        save_file(tensors, path / "model.safetensors")
        return Inkling2Model(path, ftype, path / "unused.gguf", hparams=hp, eager=eager, fp8_as_q8=fp8_as_q8)

    def test_lookup_semantics(self):
        """The converter decode tables agree with torch.float8_e4m3fn; bytes 127 and 255 are NaN; E2M1 code 8 is -0."""
        reference = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().numpy()
        np.testing.assert_array_equal(_E4M3.view(np.uint32)[np.isfinite(reference)], reference.view(np.uint32)[np.isfinite(reference)])
        np.testing.assert_array_equal(np.flatnonzero(np.isnan(_E4M3)), [127, 255])
        self.assertTrue(np.signbit(_E2M1[8]))

    def test_mixed_schemes_and_streaming_outtypes(self):
        """Explicit outtypes dequantize both schemes bit-exact, lazily, in chunks of at most 128 rows."""
        tensors, quant_groups, expected = self.packed_checkpoint()
        outtypes = (
            (gguf.LlamaFileType.ALL_F32, gguf.GGMLQuantizationType.F32),
            (gguf.LlamaFileType.MOSTLY_F16, gguf.GGMLQuantizationType.F16),
            (gguf.LlamaFileType.MOSTLY_BF16, gguf.GGMLQuantizationType.BF16),
            (gguf.LlamaFileType.MOSTLY_Q8_0, gguf.GGMLQuantizationType.Q8_0),
        )
        quant_config = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
        for eager in (False, True):
            for ftype, qtype in outtypes:
                with self.subTest(eager=eager, outtype=qtype), tempfile.TemporaryDirectory() as directory:
                    path = Path(directory)
                    model = self.converter(path, tensors, quant_groups, ftype, eager, quant_config=quant_config)
                    with self.assertLogs("hf-to-gguf", level="WARNING") as logs:
                        model.prepare_tensors()
                    self.assertTrue(any("[32, 32]" in m and "[1, 32]" in m for m in logs.output))
                    self.assertFalse(model._is_nvfp4)
                    infos = model.gguf_writer.tensors[0]
                    self.assertEqual(infos.keys(), expected.keys())
                    for name, info in infos.items():
                        self.assertEqual(info.dtype, qtype)
                        self.assertEqual(tuple(info.shape), expected[name].shape)
                        # the tensor must stay lazy: it cannot be materialized as one array, only streamed
                        self.assertIsInstance(info.tensor, gguf.LazyChunkedTensor)
                        with self.assertRaises(TypeError):
                            np.asarray(info.tensor)
                        for load_chunk in info.tensor._chunks:
                            self.assertLessEqual(load_chunk().shape[0], 128)
                        reference = gguf.quantize(expected[name], qtype)
                        self.assertEqual(self.written_bytes(info.tensor, path / "tensor.bin"), reference.tobytes(), name)

    def test_auto_preserves_nvfp4_and_fp8_as_q8(self):
        """--outtype auto repacks NVFP4 experts lazily with per-expert scales; --fp8-as-q8 stores MXFP8 as Q8_0."""
        n_ff = 192
        tensors, quant_groups, expected = self.packed_checkpoint(n_ff=n_ff)
        for eager in (False, True):
            for fp8_as_q8 in (False, True):
                with self.subTest(eager=eager, fp8_as_q8=fp8_as_q8), tempfile.TemporaryDirectory() as directory:
                    path = Path(directory)
                    model = self.converter(path, tensors, quant_groups, gguf.LlamaFileType.GUESSED, eager, n_ff=n_ff, fp8_as_q8=fp8_as_q8)
                    with self.assertLogs("hf-to-gguf", level="WARNING"):
                        model.prepare_tensors()
                    self.assertTrue(model._is_nvfp4)
                    infos = model.gguf_writer.tensors[0]
                    expected_keys = set(expected.keys()) | {"blk.0.ffn_gate_up_exps.scale", "blk.0.ffn_down_exps.scale"}
                    self.assertEqual(infos.keys(), expected_keys)
                    for target in ("gate_up", "down"):
                        w_name = f"blk.0.ffn_{target}_exps.weight"
                        s_name = f"blk.0.ffn_{target}_exps.scale"
                        w_info, s_info = infos[w_name], infos[s_name]
                        self.assertEqual(w_info.dtype, gguf.GGMLQuantizationType.NVFP4)
                        self.assertEqual(tuple(w_info.shape), expected[w_name].shape)
                        self.assertIsInstance(w_info.tensor, gguf.LazyChunkedTensor)
                        self.assertEqual(len(w_info.tensor._chunks), self.N_EXPERT)
                        with self.assertRaises(TypeError):
                            np.asarray(w_info.tensor)
                        raw = np.frombuffer(self.written_bytes(w_info.tensor, path / "tensor.bin"), dtype=np.uint8)
                        byte_shape = (expected[w_name].shape[0], expected[w_name].shape[1], expected[w_name].shape[2] // 64 * 36)
                        dequant = gguf.dequantize(raw.reshape(byte_shape), gguf.GGMLQuantizationType.NVFP4)
                        scale = np.asarray(s_info.tensor, dtype=np.float32)
                        self.assertEqual(s_info.dtype, gguf.GGMLQuantizationType.F32)
                        self.assertEqual(tuple(s_info.shape), (self.N_EXPERT,))
                        np.testing.assert_array_equal(dequant * scale[:, None, None], expected[w_name])

                        mxfp8_name = f"blk.1.ffn_{target}_exps.weight"
                        mxfp8_info = infos[mxfp8_name]
                        expected_qtype = gguf.GGMLQuantizationType.Q8_0 if fp8_as_q8 else gguf.GGMLQuantizationType.F16
                        self.assertEqual(mxfp8_info.dtype, expected_qtype)
                        reference = gguf.quantize(expected[mxfp8_name], expected_qtype)
                        self.assertEqual(self.written_bytes(mxfp8_info.tensor, path / "tensor.bin"), reference.tobytes(), mxfp8_name)

    def test_auto_falls_back_when_nvfp4_cols_not_multiple_of_64(self):
        """NVFP4 projections whose row width is not a multiple of 64 fall back to dequantization on --outtype auto."""
        tensors, quant_groups, _ = self.packed_checkpoint(n_ff=160)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            model = self.converter(path, tensors, quant_groups, gguf.LlamaFileType.GUESSED, n_ff=160)
            with self.assertLogs("hf-to-gguf", level="WARNING") as logs:
                model.prepare_tensors()
            self.assertTrue(any("not a multiple of 64" in m for m in logs.output))
            infos = model.gguf_writer.tensors[0]
            self.assertEqual(infos["blk.0.ffn_gate_up_exps.weight"].dtype, gguf.GGMLQuantizationType.NVFP4)
            self.assertIn("blk.0.ffn_gate_up_exps.scale", infos)
            self.assertEqual(infos["blk.0.ffn_down_exps.weight"].dtype, gguf.GGMLQuantizationType.F16)
            self.assertNotIn("blk.0.ffn_down_exps.scale", infos)

    def test_auto_nvfp4_rejects_invalid_scales(self):
        """Native NVFP4 preservation rejects negative or NaN block scales and invalid outer scales."""
        for bad_byte in (0x80, 0x7F, 0xFF):
            tensors, quant_groups, _ = self.packed_checkpoint(n_ff=192)
            name = quant_groups[0]["tensors"][0]
            tensors[name + "_scale"].view(torch.uint8)[1, 0, 0] = bad_byte
            with self.subTest(bad_byte=hex(bad_byte)), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                model = self.converter(path, tensors, quant_groups, gguf.LlamaFileType.GUESSED, n_ff=192)
                model.prepare_tensors()
                tensor = model.gguf_writer.tensors[0]["blk.0.ffn_gate_up_exps.weight"].tensor
                with self.assertRaisesRegex(ValueError, r"w13_weight_scale expert 1"):
                    self.written_bytes(tensor, path / "tensor.bin")
        for suffix, bad_val in (("_amax", -1.0), ("_amax", float("nan")), ("_outer_scale_denominator", 0.0)):
            tensors, quant_groups, _ = self.packed_checkpoint(n_ff=192)
            name = quant_groups[0]["tensors"][0]
            tensors[name + suffix][-1] = bad_val
            with self.subTest(suffix=suffix, bad_val=bad_val), tempfile.TemporaryDirectory() as directory:
                model = self.converter(Path(directory), tensors, quant_groups, gguf.LlamaFileType.GUESSED, n_ff=192)
                with self.assertRaisesRegex(ValueError, "Inkling2:"):
                    model.prepare_tensors()

    def test_projection_and_companions_in_separate_shards(self):
        """A packed weight and its scale, amax and denominator can be in different safetensors shards."""
        tensors, quant_groups, expected = self.packed_checkpoint()
        name = quant_groups[0]["tensors"][0]
        tensors = {k: v for k, v in tensors.items() if k.startswith(name)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self.converter(path, tensors, quant_groups)
            (path / "model.safetensors").rename(path / "model-00001-of-00002.safetensors")
            save_file({name: tensors.pop(name)}, path / "model-00001-of-00002.safetensors")
            save_file(tensors, path / "model-00002-of-00002.safetensors")
            model = Inkling2Model(path, gguf.LlamaFileType.ALL_F32, path / "unused.gguf")
            model.prepare_tensors()
            key = "blk.0.ffn_gate_up_exps.weight"
            infos = model.gguf_writer.tensors[0]
            self.assertEqual(list(infos), [key])
            tensor = infos[key].tensor
            assert tensor is not None
            self.assertEqual(self.written_bytes(tensor, path / "tensor.bin"), expected[key].tobytes())

    def test_float_experts_with_stale_quant_config(self):
        """Float experts convert unchanged even when hf_quant_config.json still lists them as packed."""
        _, quant_groups, expected = self.packed_checkpoint()
        tensors = {}
        for layer in range(2):
            for projection, target in (("w13", "gate_up"), ("w2", "down")):
                values = torch.from_numpy(expected[f"blk.{layer}.ffn_{target}_exps.weight"]).double()
                if projection == "w13":
                    values = self.interleaved(values)
                tensors[f"model.llm.layers.{layer}.mlp.experts.{projection}_weight"] = values
        with tempfile.TemporaryDirectory() as directory:
            model = self.converter(Path(directory), tensors, quant_groups)
            model.prepare_tensors()
            for name, info in model.gguf_writer.tensors[0].items():
                actual = gguf.LazyNumpyTensor.to_eager(info.tensor)
                np.testing.assert_array_equal(actual.view(np.uint32), expected[name].view(np.uint32))

    def test_invalid_metadata_and_companions(self):
        """Missing, mistyped or misshapen companions and unknown schemes are rejected before any tensor is written."""
        cases = ("missing", "dtype", "amax_shape", "den_shape", "grid", "block", "scheme", "orphan", "mxfp8_amax")
        for case in cases:
            tensors, quant_groups, _ = self.packed_checkpoint()
            name = quant_groups[0]["tensors"][0]
            if case == "missing":
                del tensors[name + "_amax"]
            elif case == "dtype":
                tensors[name + "_scale"] = tensors[name + "_scale"].view(torch.uint8)
            elif case == "amax_shape":
                tensors[name + "_amax"] = torch.ones(1)
            elif case == "den_shape":
                tensors[name + "_outer_scale_denominator"] = torch.ones(2)
            elif case == "grid":
                tensors[name + "_scale"] = tensors[name + "_scale"][:, :, :3].contiguous()
            elif case == "block":
                tensors[name + "_scale"] = tensors[name + "_scale"][:, ::2].contiguous()
            elif case == "scheme":
                quant_groups[0]["weight_transform"] = "unknown"
            elif case == "orphan":
                del tensors[name]
            else:
                tensors[quant_groups[1]["tensors"][0] + "_amax"] = torch.ones(2)
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                model = self.converter(Path(directory), tensors, quant_groups)
                with self.assertRaisesRegex(ValueError, "Inkling2:"):
                    model.prepare_tensors()

    def test_invalid_values_name_expert(self):
        """NaN codes and bad scales fail when the tensor is written, and the error names the tensor and the expert."""
        bad_values = (
            (0, "_scale", 127), (0, "_scale", 255),  # NVFP4 scale is E4M3: NaN bytes
            (1, "", 127), (1, "", 255),              # MXFP8 weight is E4M3: NaN bytes
            (1, "_scale", 255),                      # MXFP8 scale exponent 255 is NaN
            (0, "_amax", float("nan")), (0, "_outer_scale_denominator", 0.0),
        )
        for layer, suffix, value in bad_values:
            tensors, quant_groups, _ = self.packed_checkpoint()
            name = quant_groups[layer]["tensors"][0]
            target = tensors[name + suffix]
            if suffix in ("_amax", "_outer_scale_denominator"):
                target[-1] = value
            else:
                target.view(torch.uint8)[1, 0, 0] = value
            with self.subTest(layer=layer, suffix=suffix, value=value), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                model = self.converter(path, tensors, quant_groups)
                model.prepare_tensors()
                tensor = model.gguf_writer.tensors[0][f"blk.{layer}.ffn_gate_up_exps.weight"].tensor
                with self.assertRaisesRegex(ValueError, r"w13_weight.*expert [01]"):
                    self.written_bytes(tensor, path / "tensor.bin")


class TestInkling2TextNames(unittest.TestCase):
    """The checkpoint names (model.llm.*) and the transformers names (model.language_model.*) give the same GGUF tensors."""

    # checkpoint name, transformers name, shape; a 4th entry is the transformers shape when it differs
    NAMES = (
        ("embed.weight", "embed_tokens.weight", (16, 8)),
        ("embed_norm.weight", "embed_tokens.embed_norm.weight", (8,)),
        ("norm.weight", "norm.weight", (8,)),
        ("unembed.weight", "lm_head.weight", (16, 8)),
        ("attn_res.attn_queries.0", "layers.1.attention_input.query", (3, 8)),
        ("attn_res.mlp_queries.0", "layers.0.mlp_input.query", (8,)),
        ("attn_res.mlp_queries.1", "layers.1.mlp_input.query", (8,)),
        ("attn_res.output_query", "final_input.query", (8,)),
        ("layers.0.attn.k_sconv.weight", "layers.0.self_attn.k_sconv.conv1d.weight", (4, 4), (4, 1, 4)),
        ("layers.1.attn.k_sconv.static_w", "layers.1.self_attn.k_sconv.static_weight", (3, 4)),
    ) + tuple((f"layers.{i}.{old}", f"layers.{i}.{new}", *shapes) for i in range(2) for old, new, *shapes in (
        ("attn_norm.weight", "input_layernorm.weight", (8,)),
        ("mlp_norm.weight", "post_attention_layernorm.weight", (8,)),
        ("q_input_norm.weight", "q_input_layernorm.weight", (8,)),
        ("k_input_norm.weight", "k_input_layernorm.weight", (8,)),
        ("v_input_norm.weight", "v_input_layernorm.weight", (8,)),
        ("attn.wq_du.weight", "self_attn.q_proj.weight", (8, 8)),
        ("attn.wk_dv.weight", "self_attn.k_proj.weight", (4, 8)),
        ("attn.wv_dv.weight", "self_attn.v_proj.weight", (4, 8)),
        ("attn.wr_du.weight", "self_attn.r_proj.weight", (4, 8)),
        ("attn.wo_ud.weight", "self_attn.o_proj.weight", (8, 8)),
        ("attn.gate_attn.weight", "self_attn.gate_proj.weight", (8, 8)),
        ("attn.attn_sink_proj.weight", "self_attn.sink_proj.weight", (2, 8)),
        ("attn.q_l2_clip.scale", "self_attn.q_l2_clip.scale", (2, 4)),
        ("attn.rel_l2_clip.scale", "self_attn.rel_l2_clip.scale", (2, 2)),
        ("attn.rel_logits_proj.proj", "self_attn.rel_logits_proj.proj", (2, 5)),
        ("attn.k_sconv.weight_proj", "self_attn.k_sconv.weight_proj.weight", (6, 8)),
        ("attn.v_sconv.weight", "self_attn.v_sconv.conv1d.weight", (4, 3), (4, 1, 3)),
        ("attn.v_sconv.weight_proj", "self_attn.v_sconv.weight_proj.weight", (6, 8)),
        ("attn_sconv.weight", "post_attention_convolution.conv1d.weight", (8, 3), (8, 1, 3)),
        ("mlp_sconv.weight", "post_mlp_convolution.conv1d.weight", (8, 3), (8, 1, 3)),
        ("mlp.gate.weight", "mlp.gate.weight", (2, 8)),
        ("mlp.gate.bias", "mlp.gate.e_score_correction_bias", (2,)),
    ))

    def convert(self, tensors):
        with tempfile.TemporaryDirectory() as directory:
            return self._convert(Path(directory), tensors)

    def _convert(self, path, tensors):
        hp = {"model_type": "inkling2_text", "architectures": ["Inkling2ForCausalLM"], "num_hidden_layers": 2, "hidden_size": 8, "layer_types": ["hybrid_sliding", "hybrid"]}
        (path / "config.json").write_text(json.dumps(hp))
        save_file(tensors, path / "model.safetensors")
        model = Inkling2Model(path, gguf.LlamaFileType.ALL_F32, path / "unused.gguf", hparams=hp)
        model.prepare_tensors()
        # copy: the tensors are views of the mmapped checkpoint, which must be closed before the directory is removed
        return {name: gguf.LazyNumpyTensor.to_eager(info.tensor).copy() for name, info in model.gguf_writer.tensors[0].items()}

    def test_checkpoint_and_transformers_names(self):
        checkpoint, transformers = {}, {}
        for index, (old, new, shape, *new_shape) in enumerate(self.NAMES):
            tensor = torch.arange(int(np.prod(shape)), dtype=torch.float32).reshape(shape) / 100 + index
            checkpoint["model.llm." + old] = tensor
            transformers[new if new.startswith("lm_head.") else "model.language_model." + new] = tensor.reshape(*new_shape) if new_shape else tensor
        actual = self.convert(checkpoint)
        self.assertEqual(len(actual), len(self.NAMES))
        source = {name: tensor.numpy() for name, tensor in checkpoint.items()}
        for target, expected in (
            ("token_embd.weight", source["model.llm.embed.weight"]),
            ("output.weight", source["model.llm.unembed.weight"]),
            ("output_res_query.weight", source["model.llm.attn_res.output_query"]),
            ("blk.1.attn_res_query.weight", source["model.llm.attn_res.attn_queries.0"]),  # attn_queries.{i} feeds block i + 1
            ("blk.1.ffn_res_query.weight", source["model.llm.attn_res.mlp_queries.1"]),
            ("blk.0.attn_q.weight", source["model.llm.layers.0.attn.wq_du.weight"]),
            ("blk.0.attn_rel.weight", source["model.llm.layers.0.attn.wr_du.weight"]),
            ("blk.0.attn_rel_bias.weight", source["model.llm.layers.0.attn.rel_logits_proj.proj"].T),
            ("blk.0.attn_k_conv.weight", source["model.llm.layers.0.attn.k_sconv.weight"]),
            ("blk.1.attn_k_conv.weight", source["model.llm.layers.1.attn.k_sconv.static_w"][::-1].T),  # static taps are [kernel, channels], newest first
            ("blk.0.attn_k_conv_proj.weight", source["model.llm.layers.0.attn.k_sconv.weight_proj"]),
            ("blk.0.attn_post_conv.weight", source["model.llm.layers.0.attn_sconv.weight"]),
            ("blk.0.ffn_post_conv.weight", source["model.llm.layers.0.mlp_sconv.weight"]),
            ("blk.0.attn_q_inp_norm.weight", source["model.llm.layers.0.q_input_norm.weight"]),
            ("blk.0.ffn_gate_inp.weight", source["model.llm.layers.0.mlp.gate.weight"]),
            ("blk.0.exp_probs_b.bias", source["model.llm.layers.0.mlp.gate.bias"]),
        ):
            np.testing.assert_array_equal(actual[target], expected, target)
        renamed = self.convert(transformers)
        self.assertEqual(renamed.keys(), actual.keys())
        for name in actual:
            np.testing.assert_array_equal(renamed[name], actual[name], name)


class TestQwen4ExpPleScale(unittest.TestCase):
    """FP8 checkpoints store the n-gram table as shards with one shared scale under the parent module name."""

    PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
    SHARDS = (torch.tensor([[1., -2.], [3., 4.]]), torch.tensor([[5., 6.], [-7., 8.]]))
    TABLE = "per_layer_token_embd.weight"
    SCALE = "per_layer_token_embd.scale"

    def convert(self, ftype=gguf.LlamaFileType.GUESSED, scaled=True, quant_method="modelopt", **kwargs):
        # shard 1 first: the row order must follow the shard index
        tensors = {self.PREFIX + f"shard_{i}.weight": self.SHARDS[i].to(torch.float8_e4m3fn) for i in (1, 0)}
        if scaled:
            tensors[self.PREFIX + "weight_scale"] = torch.tensor([0.25], dtype=torch.bfloat16)
        hparams = {
            "model_type": "qwen4exp",
            "architectures": ["Qwen4ExpForCausalLM"],
            "num_hidden_layers": 2,
            "mtp_num_hidden_layers": 1,
            "split_ngram_parts": 2,
            "quantization_config": {"quant_method": quant_method},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.json").write_text(json.dumps(hparams))
            save_file(tensors, str(path / "model.safetensors"))
            model = Qwen4ExpTextModel(path, ftype, path / "out.gguf", hparams=hparams, **kwargs)
            model.prepare_tensors()
            result = {}
            for name, info in model.gguf_writer.tensors[0].items():
                if isinstance(info.tensor, gguf.LazyChunkedTensor):
                    # written like the GGUF writer does, a chunked tensor has no other read path
                    with (path / "tensor.bin").open("wb") as f:
                        info.tensor.tofile(f)
                    data = np.frombuffer((path / "tensor.bin").read_bytes(), dtype=info.tensor.dtype).reshape(info.tensor.shape)
                else:
                    data = np.asarray(gguf.LazyNumpyTensor.to_eager(info.tensor))
                result[name] = (info.dtype, data)
            return result

    def test_fp8_table_keeps_bytes_and_scale(self):
        raw = torch.cat(self.SHARDS).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
        for kwargs, names in (
            ({}, {self.TABLE, self.SCALE}),
            ({"quant_method": "fp8"}, {self.TABLE, self.SCALE}),
            ({"ple_only": True}, {self.TABLE}),
            ({"no_ple": True}, {self.SCALE}),
        ):
            with self.subTest(**kwargs):
                result = self.convert(**kwargs)
                self.assertEqual(set(result), names)
                if self.TABLE in result:
                    dtype, data = result[self.TABLE]
                    self.assertEqual(dtype, gguf.GGMLQuantizationType.F8_E4M3)
                    np.testing.assert_array_equal(data, raw)
                if self.SCALE in result:
                    dtype, data = result[self.SCALE]
                    self.assertEqual(dtype, gguf.GGMLQuantizationType.F32)
                    np.testing.assert_array_equal(data, [0.25])

        with self.assertRaisesRegex(ValueError, "source weight scale is missing"):
            self.convert(scaled=False)

    def test_scale_is_folded_into_other_types(self):
        values = torch.cat(self.SHARDS).numpy()
        for kwargs, qtype in (
            ({"ftype": gguf.LlamaFileType.ALL_F32}, gguf.GGMLQuantizationType.F32),
            ({"ftype": gguf.LlamaFileType.MOSTLY_F16}, gguf.GGMLQuantizationType.F16),
            ({"fp8_as_q8": True}, gguf.GGMLQuantizationType.F16),
        ):
            with self.subTest(**kwargs):
                result = self.convert(**kwargs)
                self.assertEqual(set(result), {self.TABLE})
                dtype, data = result[self.TABLE]
                self.assertEqual(dtype, qtype)
                np.testing.assert_array_equal(data, values * 0.25)
                with self.assertRaisesRegex(ValueError, "source weight scale is missing"):
                    self.convert(scaled=False, **kwargs)


class TestMXFP8Conversion(unittest.TestCase):
    convert = TestFP8Conversion.convert
    _convert = TestFP8Conversion._convert

    @staticmethod
    def _make_mxfp8(shape, offset=0, use_e8m0_dtype=False, exp_span=17, exp_base=115):
        n_blocks = shape[-1] // 32
        idx = torch.arange(int(np.prod(shape)), dtype=torch.int64).reshape(shape)
        codes = ((idx * 13 + offset) % 256).to(torch.uint8)
        codes[(codes & 0x7F) == 0x7F] = 0x7E
        weight = codes.view(torch.float8_e4m3fn)
        scale_shape = (*shape[:-1], n_blocks)
        exps = (((torch.arange(int(np.prod(scale_shape)), dtype=torch.int64).reshape(scale_shape) * 11 + offset) % exp_span) + exp_base).to(torch.uint8)
        exps.reshape(-1)[0] = 0
        if exps.numel() > 1:
            exps.reshape(-1)[1] = 130
        scale = exps.view(torch.float8_e8m0fnu) if use_e8m0_dtype and hasattr(torch, "float8_e8m0fnu") else exps
        expected_raw = torch.cat((exps.unsqueeze(-1), codes.reshape(*shape[:-1], n_blocks, 32)), dim=-1).reshape(*shape[:-1], n_blocks * 33).numpy()
        expected_f32 = (weight.float() * (exps.float() - 127.0).exp2().repeat_interleave(32, dim=-1)).numpy()
        return weight, scale, expected_raw, expected_f32

    def test_mxfp8_nan_scale(self):
        codes = torch.arange(256, dtype=torch.uint8).reshape(8, 32)
        scale = torch.full((8, 1), 0xFF, dtype=torch.uint8)
        packed = codes.to(torch.int16) | (scale.to(torch.int16) << 8)
        raw = torch.cat((scale, codes), dim=1).numpy()
        self.assertTrue(np.isnan(gguf.dequantize(raw, gguf.GGMLQuantizationType.MXFP8_E4M3)).all())
        self.assertTrue(LlamaModel._decode_e8m0(scale).isnan().all())
        self.assertTrue(LlamaModel._unpack_mxfp8(packed).isnan().all())

    def test_mxfp8_native_widths_and_scales(self):
        for width in (32, 96, 256, 288, 512, 640):
            for use_e8m0 in (False, True):
                for eager in (False, True):
                    with self.subTest(width=width, use_e8m0=use_e8m0, eager=eager):
                        name = "model.layers.0.mlp.down_proj.weight"
                        w, s, expected_raw, expected_f32 = self._make_mxfp8((4, width), offset=width // 32, use_e8m0_dtype=use_e8m0)
                        result = self.convert(
                            LlamaModel,
                            {name: w, name + "_scale": s},
                            eager=eager,
                            check_lazy=not eager,
                            hparams_override={"hidden_size": width, "quantization_config": {"quant_method": "mxfp8"}},
                        )
                        self.assertEqual(set(result), {"blk.0.ffn_down.weight"})
                        dtype, data = result["blk.0.ffn_down.weight"]
                        self.assertEqual(dtype, gguf.GGMLQuantizationType.MXFP8_E4M3)
                        np.testing.assert_array_equal(data, expected_raw)
                        np.testing.assert_array_equal(gguf.dequantize(data, dtype).view(np.uint32), expected_f32.view(np.uint32))

    def test_qwen2moe_all_and_mixed_precision_mxfp8(self):
        n_experts, rows, cols = 2, 4, 64
        for mode in ("all_mxfp8", "down_bf16", "gate_up_bf16"):
            for eager in (False, True):
                with self.subTest(mode=mode, eager=eager):
                    tensors = {}
                    expected = {}
                    for proj in ("down_proj", "gate_proj", "up_proj"):
                        is_mxfp8 = (
                            mode == "all_mxfp8"
                            or (mode == "down_bf16" and proj != "down_proj")
                            or (mode == "gate_up_bf16" and proj == "down_proj")
                        )
                        parts = []
                        for xid in range(n_experts):
                            name = f"model.layers.0.mlp.experts.{xid}.{proj}.weight"
                            if is_mxfp8:
                                w, s, raw, f32 = self._make_mxfp8((rows, cols), offset=xid * 3 + len(proj))
                                tensors[name] = w
                                tensors[name + "_scale"] = s
                                parts.append(raw if mode == "all_mxfp8" else f32)
                            else:
                                vals = (torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols) / 16.0 - 1.5).to(torch.bfloat16)
                                tensors[name] = vals
                                parts.append(vals.float().numpy())
                        expected[proj] = np.stack(parts, axis=0)
                    result = self.convert(
                        Qwen2MoeModel,
                        tensors,
                        eager=eager,
                        check_lazy=not eager,
                        hparams_override={"hidden_size": cols, "num_experts": n_experts, "quantization_config": {"quant_method": "mxfp8"}},
                    )
                    for proj, gguf_name in (
                        ("down_proj", "blk.0.ffn_down_exps.weight"),
                        ("gate_proj", "blk.0.ffn_gate_exps.weight"),
                        ("up_proj", "blk.0.ffn_up_exps.weight"),
                    ):
                        dtype, data = result[gguf_name]
                        if mode == "all_mxfp8":
                            self.assertEqual(dtype, gguf.GGMLQuantizationType.MXFP8_E4M3)
                            np.testing.assert_array_equal(data, expected[proj])
                        else:
                            self.assertEqual(dtype, gguf.GGMLQuantizationType.BF16)
                            np.testing.assert_array_equal(data, gguf.quantize(expected[proj].astype(np.float32), gguf.GGMLQuantizationType.BF16))

    def test_mixed_experts_single_mxfp8_block(self):
        # A single E8M0 exponent of 126 means 0.5, not a scalar FP8 multiplier of 126
        tensors = {}
        for expert in range(2):
            for proj in ("gate", "up", "down"):
                name = f"model.layers.0.mlp.experts.{expert}.{proj}_proj.weight"
                tensors[name] = torch.ones((1, 32)).to(torch.float8_e4m3fn)
                tensors[name + "_scale"] = torch.tensor([0.5]) if proj == "down" else torch.tensor([[126]], dtype=torch.uint8)
        for eager in (False, True):
            with self.subTest(eager=eager):
                result = self.convert(Qwen2MoeModel, tensors, eager=eager, check_lazy=not eager, hparams_override={"hidden_size": 32})
                self.assertEqual(len(result), 3)
                for dtype, data in result.values():
                    self.assertEqual(dtype, gguf.GGMLQuantizationType.F16)
                    np.testing.assert_array_equal(data, np.full((2, 1, 32), 0.5, dtype=np.float16))

    def test_limite_numeric_scaling_fallback(self):
        hparams = {
            "model_type": "limite", "architectures": ["LimiteForCausalLM"],
            "hidden_size": 32, "num_attention_heads": 2, "head_dim": 16, "rope_n_pairs": 4,
            "pos_mode": "rope", "qk_norm": "rms_pre_rope", "rope_per_layer": False,
            "rope_style": "interleaved_pairs_odd_lane_sign_flip", "mlp_type": "swiglu",
            "rms_norm_has_weight": False, "rms_norm_eps_mode": "torch_finfo_default",
            "attn_gate_applied": "per_head_before_o_proj", "attn_gate_scale": 0.5,
            "ve_head_slice": "first_num_key_value_heads", "ve_applied_before_qk_norm": True,
            "global_nope": True, "global_window": -1, "mudd_r_site": "resid",
            "tie_word_embeddings": True, "final_softcap": 0.0, "softcap_logits": {"kind": "sigmoid"},
            "quantization_config": {"quant_method": "mxfp8"},
        }
        prefix = "model.layers.0."
        tensors = {
            prefix + "self_attn.qkv_scale": torch.tensor([0.25]),
            prefix + "self_attn.o_scale": torch.tensor([0.75]),
            prefix + "post_lambda_attn": torch.tensor([1.5]),
            prefix + "post_lambda_mlp": torch.tensor([0.625]),
        }
        expected = {}
        for proj, target, rows, factor in (
            ("self_attn.q", "attn_q", 32, 0.25), ("self_attn.k", "attn_k", 16, 0.25),
            ("self_attn.v", "attn_v", 16, 0.25), ("self_attn.o", "attn_output", 32, 0.75 * 1.5 * 0.5),
            ("mlp.down", "ffn_down", 32, 0.625), ("mlp.gate", "ffn_gate", 32, None),
        ):
            name = prefix + proj + "_proj.weight"
            weight, scale, raw, values = self._make_mxfp8((rows, 32), offset=len(expected) + 1)
            tensors[name], tensors[name + "_scale"] = weight, scale
            if target in ("attn_q", "attn_k"):
                # Swap the first four RoPE pairs in each head
                order = [1, 0, 3, 2, 5, 4, 7, 6, *range(8, 16)]
                values = values.reshape(-1, 16, 32)[:, order].reshape(rows, 32)
            expected[f"blk.0.{target}.weight"] = raw if factor is None else (values * factor).astype(np.float16)

        for eager in (False, True):
            with self.subTest(eager=eager):
                result = self.convert(LimiteModel, tensors, eager=eager, check_lazy=not eager, hparams_override=hparams)
                self.assertEqual(set(result), set(expected))
                for name, ref in expected.items():
                    dtype, data = result[name]
                    expected_type = gguf.GGMLQuantizationType.MXFP8_E4M3 if ref.dtype == np.uint8 else gguf.GGMLQuantizationType.F16
                    self.assertEqual(dtype, expected_type)
                    np.testing.assert_array_equal(data, ref)

        # The same scaling must work when the JSON value is an integer and the result is still block-aligned
        name = "model.value_embeds.weight"
        weight, scale, _, values = self._make_mxfp8((4, 64))
        hp = dict(hparams, num_key_value_heads=2, ve_dim=16, ve_gate_scale=2)
        for eager in (False, True):
            with self.subTest(eager=eager):
                result = self.convert(LimiteModel, {name: weight, name + "_scale": scale}, eager=eager, check_lazy=not eager, hparams_override=hp)
                dtype, data = result["value_embd.weight"]
                self.assertEqual(dtype, gguf.GGMLQuantizationType.F16)
                np.testing.assert_array_equal(data, (values[:, :32] * 2).astype(np.float16))

    def test_mxfp8_qwen4_mtp(self):
        hp = {"model_type": "qwen4exp", "architectures": ["Qwen4ExpForCausalLM"], "mtp_num_hidden_layers": 1,
              "hidden_size": 64, "quantization_config": {"quant_method": "mxfp8"}}
        for packed in ("embedding", "hidden", "both", "neither"):
            tensors, parts = {}, []
            for i, part in enumerate(("embedding", "hidden")):
                name = f"mtp.fc_{part}.weight"
                if packed in (part, "both"):
                    weight, scale, raw, values = self._make_mxfp8((4, 64), offset=i + 1)
                    tensors[name], tensors[name + "_scale"] = weight, scale
                    parts.append(raw if packed == "both" else values)
                else:
                    tensors[name] = torch.full((4, 64), i + 0.5, dtype=torch.bfloat16)
                    parts.append(tensors[name].float().numpy())
            expected = np.concatenate(parts, axis=1)
            if packed != "both":
                expected = gguf.quantize(expected, gguf.GGMLQuantizationType.BF16)
            for eager in (False, True):
                with self.subTest(packed=packed, eager=eager):
                    result = self.convert(Qwen4ExpTextModel, tensors, eager=eager, check_lazy=not eager, hparams_override=hp)
                    dtype, data = result["blk.1.nextn.eh_proj.weight"]
                    self.assertEqual(dtype, gguf.GGMLQuantizationType.MXFP8_E4M3 if packed == "both" else gguf.GGMLQuantizationType.BF16)
                    np.testing.assert_array_equal(data, expected)

    def test_mxfp8_rwkv_rescale(self):
        name = "rwkv.blocks.1.attention.output.weight"
        weight, scale, _, values = self._make_mxfp8((4, 32), offset=2)
        hp = {"num_hidden_layers": 2, "rescale_every": 1, "hidden_size": 32, "quantization_config": {"quant_method": "mxfp8"}}
        for eager in (False, True):
            with self.subTest(eager=eager):
                result = self.convert(Rwkv6Model, {name: weight, name + "_scale": scale}, eager=eager, check_lazy=not eager, hparams_override=hp)
                dtype, data = result["blk.1.time_mix_output.weight"]
                self.assertEqual(dtype, gguf.GGMLQuantizationType.F16)
                np.testing.assert_array_equal(data, (values / 2).astype(np.float16))

    def test_fuse_qkv_partial_numeric_fallback(self):
        tensors, values = {}, {}
        for i, proj in enumerate("qkv", 1):
            name = f"layers.0.self_attn.{proj}_proj.weight"
            weight, scale, _, values[proj] = self._make_mxfp8((8, 32), offset=i)
            tensors[name], tensors[name + "_scale"] = weight, scale
        rows = [0, 4, 1, 5, 2, 6, 3, 7]
        expected = np.concatenate([values["q"][rows], values["k"][rows] * 0.5, values["v"]]).astype(np.float16)
        # LlamaModel adds the model prefix in modify_tensors; LlamaForCausalLM already has it
        for arch, prefix in (("LlamaModel", ""), ("LlamaForCausalLM", "model.")):
            source = {prefix + name: t for name, t in tensors.items()}
            for order in permutations(name for name in source if name.endswith(".weight")):
                for eager in (False, True):
                    with self.subTest(arch=arch, order=order, eager=eager):
                        hp = {"model_type": "llama", "architectures": [arch], "hidden_size": 32, "vocab_size": 32,
                              "order": order, "quantization_config": {"quant_method": "mxfp8"}}
                        result = self.convert(ScaledKModel, source, eager=eager, check_lazy=not eager, fuse_qkv=True,
                                              hparams_override=hp, expected_ftype=gguf.LlamaFileType.MOSTLY_F16)
                        self.assertEqual(set(result), {"blk.0.attn_qkv.weight"})
                        dtype, data = result["blk.0.attn_qkv.weight"]
                        self.assertEqual(dtype, gguf.GGMLQuantizationType.F16)
                        np.testing.assert_array_equal(data, expected)


if __name__ == "__main__":
    unittest.main()
