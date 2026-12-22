"""Test ModelOpt PRQ conversion with small synthetic checkpoints; no GPU or model downloads required.

Install dependencies and run from the repository root:
    python -m pip install -r requirements/requirements-convert_hf_to_gguf.txt
    python -m unittest discover -s tests -p 'test_conversion_prq.py' -v

Use unittest discovery so the repository root is available for imports.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import traceback
import unittest

import numpy as np
import torch
from safetensors.torch import save_file

from conversion.base import LazyTorchTensor, gguf
from conversion.qwen import Qwen2MoeModel


class TestPRQConversion(unittest.TestCase):
    E2M1_VALUES = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
    # (quant_algo, group_size) -> (ggml type, seed bits per weight)
    RECIPES = {
        ("PRQ1", 128): (gguf.GGMLQuantizationType.PRQ1, 1),
        ("PRQ2", 128): (gguf.GGMLQuantizationType.PRQ2, 2),
        ("PRQ2",  32): (gguf.GGMLQuantizationType.PRQ2_G32, 2),
        ("PRQ2",  16): (gguf.GGMLQuantizationType.PRQ2_G16, 2),
        ("PRQ3", 128): (gguf.GGMLQuantizationType.PRQ3, 3),
        ("PRQ3",  16): (gguf.GGMLQuantizationType.PRQ3_G16, 3),
    }
    Q = "model.layers.0.self_attn.q_proj"

    @classmethod
    def decode(cls, algo, seeds, scales):
        """Decodes ModelOpt PRQ seed bytes and E4M3 scales independently of the converter and of gguf-py."""
        rows = seeds.shape[0]
        b = seeds.astype(np.uint64)
        if algo == "PRQ3":
            # pairs of 12-bit seeds in 3 bytes, a seed gives the 4 nibbles in the low 16 bits of its LCG word
            pairs = b[:, 0::3] | (b[:, 1::3] << 8) | (b[:, 2::3] << 16)
            s = np.stack((pairs & 0xFFF, pairs >> 12), axis=-1).reshape(rows, -1)
            words, n = (1664525 * s + 1013904223) & 0xFFFF, 4
        else:
            s = b[:, 0::2] | (b[:, 1::2] << 8)
            words, n = (1664525 * s + 1013904223) & 0xFFFFFFFF, 8
            if algo == "PRQ1":
                # dual32: the second word gives the weights 8-15 of the seed
                words, n = words | (((1103515245 * s + 12345) & 0xFFFFFFFF) << 32), 16
        codes = (words[..., None] >> (4 * np.arange(n, dtype=np.uint64))) & 0xF
        values = cls.E2M1_VALUES[codes.reshape(rows, -1)]
        d = torch.from_numpy(scales).view(torch.float8_e4m3fn).float().numpy()
        return values * np.repeat(d, values.shape[1] // d.shape[1], axis=1)

    @staticmethod
    def random_prq(rng, rows, cols, group, bits):
        """Random seed bytes and finite E4M3 scales of both signs."""
        seeds = rng.integers(0, 256, (rows, cols * bits // 8), dtype=np.uint8)
        scales = rng.integers(0, 256, (rows, cols // group), dtype=np.uint8)
        scales[(scales & 0x7F) == 0x7F] ^= 0x01
        return seeds, scales

    @classmethod
    def checkpoint(cls, module, seeds, scales, scale2=None, input_scale=None):
        tensors = {
            module + ".weight": torch.from_numpy(seeds),
            module + ".weight_scale": torch.from_numpy(scales).view(torch.float8_e4m3fn),
        }
        if scale2 is not None:
            tensors[module + ".weight_scale_2"] = torch.tensor([scale2])
        if input_scale is not None:
            tensors[module + ".input_scale"] = torch.tensor([input_scale])
        return tensors

    def convert(self, tensors, quantized_layers, quant_config=None):
        with tempfile.TemporaryDirectory() as directory:
            try:
                return self._convert(Path(directory), tensors, quantized_layers, quant_config)
            except Exception as e:
                # traceback locals keep the safetensors mmap open, which blocks cleanup on Windows
                traceback.clear_frames(e.__traceback__)
                raise

    def _convert(self, path, tensors, quantized_layers, quant_config):
        hparams = {
            "model_type": "qwen2_moe",
            "architectures": ["Qwen2MoeForCausalLM"],
            "num_hidden_layers": 1,
            "hidden_size": 4,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "num_experts": 2,
            "quantization_config": quant_config or {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": quantized_layers},
        }
        (path / "config.json").write_text(json.dumps(hparams))
        save_file(tensors, str(path / "model.safetensors"))
        model = Qwen2MoeModel(path, gguf.LlamaFileType.GUESSED, path / "out.gguf", hparams=hparams)

        reads: list[str] = []

        def track(name, gen):
            tensor = gen()

            def load(source):
                reads.append(name)
                return LazyTorchTensor.to_eager(source())

            return LazyTorchTensor(meta=torch.empty(tuple(tensor.shape), dtype=tensor.dtype, device="meta"), args=(gen,), func=load)

        model.model_tensors = {name: lambda name=name, gen=gen: track(name, gen) for name, gen in model.model_tensors.items()}
        model.prepare_tensors()
        # the PRQ weights are read when the GGUF is written, not while preparing
        prq_modules = tuple(module + "." for module, recipe in quantized_layers.items() if recipe["quant_algo"].startswith("PRQ"))
        early = [name for name in reads if name.startswith(prq_modules) and name.endswith((".weight", ".weight_scale"))]
        self.assertFalse(early, f"Materialized during preparation: {early}")
        return {
            name: (info.dtype, gguf.LazyNumpyTensor.to_eager(info.tensor).copy())
            for name, info in model.gguf_writer.tensors[0].items()
        }

    def test_dense_formats(self):
        rng = np.random.default_rng(0)
        for (algo, group), (qtype, bits) in self.RECIPES.items():
            with self.subTest(algo=algo, group=group):
                seeds, scales = self.random_prq(rng, 3, 384, group, bits)
                result = self.convert(self.checkpoint(self.Q, seeds, scales, 0.5, 0.25), {self.Q: {"quant_algo": algo, "group_size": group}})
                self.assertEqual(set(result), {"blk.0.attn_q.weight", "blk.0.attn_q.scale", "blk.0.attn_q.input_scale"})
                dtype, data = result["blk.0.attn_q.weight"]
                self.assertEqual(dtype, qtype)
                np.testing.assert_array_equal(gguf.dequantize(data, qtype), self.decode(algo, seeds, scales))
                np.testing.assert_array_equal(result["blk.0.attn_q.scale"][1], [0.5])
                np.testing.assert_array_equal(result["blk.0.attn_q.input_scale"][1], [0.25])

    def test_optional_scales(self):
        rng = np.random.default_rng(1)
        seeds, scales = self.random_prq(rng, 2, 128, 128, 2)
        result = self.convert(self.checkpoint(self.Q, seeds, scales), {self.Q: {"quant_algo": "PRQ2", "group_size": 128}})
        self.assertEqual(set(result), {"blk.0.attn_q.weight"})
        result = self.convert(self.checkpoint(self.Q, seeds, scales, 1.0, 1.0), {self.Q: {"quant_algo": "PRQ2", "group_size": 128}})
        self.assertEqual(set(result), {"blk.0.attn_q.weight", "blk.0.attn_q.scale"})

    def test_experts(self):
        rng = np.random.default_rng(2)
        tensors, expected = {}, {}
        for proj in ("gate", "up", "down"):
            decoded = []
            for expert in range(2):
                seeds, scales = self.random_prq(rng, 4, 256, 16, 3)
                tensors.update(self.checkpoint(f"model.layers.0.mlp.experts.{expert}.{proj}_proj", seeds, scales, 0.5 * (expert + 1), 0.125 * (expert + 1)))
                decoded.append(self.decode("PRQ3", seeds, scales))
            expected[proj] = np.stack(decoded)
        result = self.convert(tensors, {"model.layers.0.mlp.experts": {"quant_algo": "PRQ3", "group_size": 16}})
        for proj in ("gate", "up", "down"):
            dtype, data = result[f"blk.0.ffn_{proj}_exps.weight"]
            self.assertEqual(dtype, gguf.GGMLQuantizationType.PRQ3_G16)
            np.testing.assert_array_equal(gguf.dequantize(data, dtype), expected[proj])
            np.testing.assert_array_equal(result[f"blk.0.ffn_{proj}_exps.scale"][1], [0.5, 1.0])
            np.testing.assert_array_equal(result[f"blk.0.ffn_{proj}_exps.input_scale"][1], [0.125, 0.25])

    def test_with_nvfp4(self):
        # PRQ2 with a scale per 32 weights has the NVFP4 shapes, the recipe decides
        rng = np.random.default_rng(3)
        seeds, scales = self.random_prq(rng, 2, 128, 32, 2)
        tensors = self.checkpoint(self.Q, seeds, scales, 1.0)
        tensors.update(self.checkpoint("model.layers.0.self_attn.k_proj", seeds.copy(), scales.copy(), 1.0))
        result = self.convert(tensors, {
            self.Q: {"quant_algo": "PRQ2", "group_size": 32},
            "model.layers.0.self_attn.k_proj": {"quant_algo": "NVFP4", "group_size": 16},
        })
        self.assertEqual(result["blk.0.attn_q.weight"][0], gguf.GGMLQuantizationType.PRQ2_G32)
        self.assertEqual(result["blk.0.attn_k.weight"][0], gguf.GGMLQuantizationType.NVFP4)
        np.testing.assert_array_equal(gguf.dequantize(result["blk.0.attn_q.weight"][1], gguf.GGMLQuantizationType.PRQ2_G32), self.decode("PRQ2", seeds, scales))

    def test_rejected(self):
        rng = np.random.default_rng(4)
        seeds, scales = self.random_prq(rng, 2, 256, 128, 2)
        prq2 = {"quant_algo": "PRQ2", "group_size": 128}
        for recipe, error in (
            ({"quant_algo": "PRQ1", "group_size": 32}, "unsupported PRQ recipe"),
            ({"quant_algo": "PRQ3", "group_size": 32}, "unsupported PRQ recipe"),
            (prq2 | {"moe_w2_group_size": 32}, "unsupported PRQ recipe"),
            (prq2 | {"scale_kind": "reciprocal"}, "only direct PRQ group scales"),
            ({"quant_algo": "PRQ1", "group_size": 128, "seed_decode_codebook": "single32"}, "dual32"),
            ({"quant_algo": "PRQ1", "group_size": 128}, "incompatible shapes"),
        ):
            with self.subTest(recipe=recipe):
                with self.assertRaisesRegex(ValueError, error):
                    self.convert(self.checkpoint(self.Q, seeds, scales), {self.Q: recipe})

        tensors = self.checkpoint(self.Q, seeds, scales)
        del tensors[self.Q + ".weight_scale"]
        with self.assertRaisesRegex(ValueError, "source block scale is missing"):
            self.convert(tensors, {self.Q: prq2})

        nan_scales = scales.copy()
        nan_scales[1, 0] = 0xFF
        with self.assertRaisesRegex(ValueError, "non-finite scales"):
            self.convert(self.checkpoint(self.Q, seeds, nan_scales), {self.Q: prq2})

        with self.assertRaisesRegex(NotImplementedError, "MIXED_PRECISION"):
            self.convert(self.checkpoint(self.Q, seeds, scales), {}, {"quant_method": "modelopt", **prq2})


if __name__ == "__main__":
    unittest.main()
