"""Test fractional_q4 conversion with small synthetic Muse-Glimmer checkpoints.

Run from the repository root:
    python -m unittest discover -s tests -p test_conversion_fractional_q4.py -v
"""

from __future__ import annotations

import json
import tempfile
import traceback
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from conversion.base import gguf
from conversion.muse_glimmer import MuseGlimmerModel


class SyntheticMuseGlimmerModel(MuseGlimmerModel):
    model_arch = gguf.MODEL_ARCH.MUSE_GLIMMER

    def set_vocab(self):
        pass

    def write_vocab(self):
        pass


def rope_row_perm(rows: int, n_heads: int, head_dim: int) -> np.ndarray:
    assert rows == n_heads * head_dim
    perm = np.empty(rows, dtype=np.int64)
    half = head_dim // 2
    for head in range(n_heads):
        for j in range(half):
            for half_id in (0, 1):
                dst = head * head_dim + 2 * j + half_id
                src = head * head_dim + half_id * half + j
                perm[dst] = src
    return perm


def make_fractional_tensor(rows: int, cols: int, seed: int):
    groups = cols // 256
    packed_cols = cols // 2
    r = np.arange(rows, dtype=np.int64)[:, None]
    c = np.arange(packed_cols, dtype=np.int64)[None, :]
    low = ((r * 3 + c + seed) % 16).astype(np.uint8)
    high = ((r * 5 + c * 7 + seed + 1) % 16).astype(np.uint8)
    packed = (low | (high << 4)).astype(np.uint8)

    group = np.arange(groups, dtype=np.int32)[None, :]
    r32 = r.astype(np.int32)
    scale = (0.0625 * (1 + (r32 + group * 3) % 16)).astype(np.float16)
    offset = (-7.5 + 0.75 * ((r32 * 2 + group * 5) % 20)).astype(np.float16)
    return packed, scale, offset


def pack_expected_q4_f(packed: np.ndarray, scale: np.ndarray, offset: np.ndarray,
                       n_heads: int | None = None, head_dim: int = 128) -> np.ndarray:
    if n_heads is not None:
        perm = rope_row_perm(packed.shape[0], n_heads, head_dim)
        packed, scale, offset = packed[perm], scale[perm], offset[perm]
    rows, packed_cols = packed.shape
    groups = scale.shape[1]
    assert packed_cols == groups * 128
    p = packed.reshape(rows, groups, 128)
    s = scale.view(np.uint8).reshape(rows, groups, 2)
    o = offset.view(np.uint8).reshape(rows, groups, 2)
    return np.concatenate([s, o, p], axis=-1).reshape(rows, groups * 132)


def dequant_fractional(packed: np.ndarray, scale: np.ndarray, offset: np.ndarray,
                       n_heads: int | None = None, head_dim: int = 128) -> np.ndarray:
    if n_heads is not None:
        perm = rope_row_perm(packed.shape[0], n_heads, head_dim)
        packed, scale, offset = packed[perm], scale[perm], offset[perm]
    rows, packed_cols = packed.shape
    cols = packed_cols * 2
    groups = cols // 256
    low = packed & 0x0F
    high = packed >> 4
    q = np.stack([low, high], axis=-1).reshape(rows, groups, 256).astype(np.float32)
    d = scale.astype(np.float32)[:, :, None]
    o = offset.astype(np.float32)[:, :, None]
    return ((q + o) * d).reshape(rows, cols)


class TestFractionalQ4Conversion(unittest.TestCase):
    head_dim = 128
    n_heads = 4
    n_kv_heads = 2
    hidden_size = 512
    qk_scale = 3.87

    def hparams(self, quantized: bool = True) -> dict:
        text = {
            "hidden_size": self.hidden_size,
            "num_hidden_layers": 1,
            "num_attention_heads": self.n_heads,
            "num_key_value_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
            "intermediate_size": self.hidden_size,
            "max_position_embeddings": 1024,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "vocab_size": 128,
            "tie_word_embeddings": False,
            "final_logit_softcapping": 20.0,
            "output_multiplier": 0.19611613513818404,
            "sliding_window": 2048,
            "layer_types": ["sliding_attention"],
            "qk_scale_factor": self.qk_scale,
            "rope_theta": 500000.0,
        }
        hp = {
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "text_config": text,
        }
        if quantized:
            hp["quantization_config"] = {
                "quant_method": "fractional_q4",
                "format": "packed",
                "bits": 4,
                "group_size": 256,
            }
        return hp

    def fractional_fixture(self):
        tensors = {}
        specs = {}
        modules = [
            ("model.language_model.layers.0.self_attn.q_proj", self.n_heads * self.head_dim, "blk.0.attn_q.weight", self.n_heads),
            ("model.language_model.layers.0.self_attn.k_proj", self.n_kv_heads * self.head_dim, "blk.0.attn_k.weight", self.n_kv_heads),
            ("model.language_model.layers.0.self_attn.v_proj", self.n_kv_heads * self.head_dim, "blk.0.attn_v.weight", None),
            ("model.language_model.layers.0.mlp.down_proj", self.hidden_size, "blk.0.ffn_down.weight", None),
        ]
        for seed, (module, rows, mapped, n_heads) in enumerate(modules):
            packed, scale, offset = make_fractional_tensor(rows, self.hidden_size, seed)
            tensors[module + ".weight_packed"] = torch.from_numpy(packed)
            tensors[module + ".weight_scale"] = torch.from_numpy(scale)
            tensors[module + ".weight_offset"] = torch.from_numpy(offset)
            specs[mapped] = (packed, scale, offset, n_heads)

        norm = np.linspace(-0.25, 0.25, self.hidden_size, dtype=np.float32)
        tensors["model.language_model.layers.0.input_layernorm.weight"] = torch.from_numpy(norm)

        vision_packed = np.arange(128 * 64, dtype=np.uint32).reshape(128, 64).astype(np.uint8)
        tensors["model.vision_tower.layers.0.attn.q_proj.weight_packed"] = torch.from_numpy(vision_packed)
        tensors["model.vision_tower.layers.0.attn.q_proj.weight_scale"] = torch.ones((128, 4), dtype=torch.float16)
        tensors["model.vision_tower.layers.0.attn.q_proj.weight_min"] = torch.zeros((128, 4), dtype=torch.float16)
        vision_i8 = (np.arange(128 * 128, dtype=np.int32) % 255 - 127).astype(np.int8).reshape(128, 128)
        tensors["model.vision_tower.layers.0.mlp.fc2.weight"] = torch.from_numpy(vision_i8)
        tensors["model.vision_tower.layers.0.mlp.fc2.weight_scale"] = torch.ones((128, 4), dtype=torch.float16)
        return tensors, specs, norm

    def normal_fixture(self):
        tensors = {}
        rng = np.random.default_rng(144)
        q = (rng.standard_normal((self.hidden_size, self.hidden_size)) * 0.1).astype(np.float32)
        down = (rng.standard_normal((self.hidden_size, self.hidden_size)) * 0.1).astype(np.float32)
        norm = np.linspace(-0.25, 0.25, self.hidden_size, dtype=np.float32)
        tensors["model.language_model.layers.0.self_attn.q_proj.weight"] = torch.from_numpy(q)
        tensors["model.language_model.layers.0.mlp.down_proj.weight"] = torch.from_numpy(down)
        tensors["model.language_model.layers.0.input_layernorm.weight"] = torch.from_numpy(norm)
        specs = {
            "blk.0.attn_q.weight": q,
            "blk.0.ffn_down.weight": down,
        }
        return tensors, specs, norm

    def convert(self, tensors: dict, hparams: dict, ftype: gguf.LlamaFileType, eager: bool = False):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            try:
                (path / "config.json").write_text(json.dumps(hparams))
                save_file({name: tensor.contiguous() for name, tensor in tensors.items()}, str(path / "model.safetensors"))
                model = SyntheticMuseGlimmerModel(path, ftype, path / "out.gguf", hparams=hparams, eager=eager)
                model.write()
                reader = gguf.GGUFReader(path / "out.gguf")
                result = {
                    tensor.name: (tensor.tensor_type, tuple(int(dim) for dim in tensor.shape), np.array(tensor.data, copy=True))
                    for tensor in reader.tensors
                }
                file_type = int(reader.fields["general.file_type"].contents())
                return result, file_type
            except Exception as exc:
                traceback.clear_frames(exc.__traceback__)
                raise

    def check_norms(self, result: dict, expected_norm: np.ndarray):
        names = list(result)
        self.assertEqual(names.count("blk.0.attn_q_norm.weight"), 1)
        self.assertEqual(names.count("blk.0.attn_k_norm.weight"), 1)
        qnorm_type, qnorm_shape, qnorm = result["blk.0.attn_q_norm.weight"]
        knorm_type, knorm_shape, knorm = result["blk.0.attn_k_norm.weight"]
        self.assertEqual(qnorm_type, gguf.GGMLQuantizationType.F32)
        self.assertEqual(knorm_type, gguf.GGMLQuantizationType.F32)
        self.assertEqual(qnorm_shape, (self.head_dim,))
        self.assertEqual(knorm_shape, (self.head_dim,))
        np.testing.assert_array_equal(qnorm, np.full(self.head_dim, self.qk_scale, dtype=np.float32))
        np.testing.assert_array_equal(knorm, np.ones(self.head_dim, dtype=np.float32))

        norm_type, norm_shape, norm = result["blk.0.attn_norm.weight"]
        self.assertEqual(norm_type, gguf.GGMLQuantizationType.F32)
        self.assertEqual(norm_shape, (self.hidden_size,))
        np.testing.assert_array_equal(norm, expected_norm + np.float32(1.0))

    def test_auto_and_q4_f_preserve_raw_payloads(self):
        tensors, specs, norm = self.fractional_fixture()
        for ftype in (gguf.LlamaFileType.GUESSED, gguf.LlamaFileType.MOSTLY_Q4_F):
            for eager in (False, True):
                with self.subTest(ftype=ftype, eager=eager):
                    result, file_type = self.convert(tensors, self.hparams(), ftype, eager=eager)
                    self.assertEqual(file_type, gguf.LlamaFileType.MOSTLY_Q4_F)
                    self.assertNotIn("blk.0.attn_q.weight_packed", result)
                    self.assertNotIn("blk.0.attn_q.weight_scale", result)
                    self.assertNotIn("blk.0.attn_q.weight_offset", result)
                    for name in result:
                        self.assertNotIn("vision", name)
                        self.assertFalse(name.endswith((".weight_packed", ".weight_scale", ".weight_offset", ".weight_min")))
                    for mapped, (packed, scale, offset, n_heads) in specs.items():
                        tensor_type, shape, data = result[mapped]
                        self.assertEqual(tensor_type, gguf.GGMLQuantizationType.Q4_F)
                        self.assertEqual(shape, (self.hidden_size, packed.shape[0]))
                        expected = pack_expected_q4_f(packed, scale, offset, n_heads, self.head_dim)
                        np.testing.assert_array_equal(data, expected)
                    self.check_norms(result, norm)

    def test_explicit_outtypes_dequantize_fractional_q4(self):
        tensors, specs, norm = self.fractional_fixture()
        outtypes = (
            (gguf.LlamaFileType.ALL_F32, gguf.GGMLQuantizationType.F32),
            (gguf.LlamaFileType.MOSTLY_F16, gguf.GGMLQuantizationType.F16),
            (gguf.LlamaFileType.MOSTLY_BF16, gguf.GGMLQuantizationType.BF16),
            (gguf.LlamaFileType.MOSTLY_Q8_0, gguf.GGMLQuantizationType.Q8_0),
            (gguf.LlamaFileType.MOSTLY_TQ1_0, gguf.GGMLQuantizationType.TQ1_0),
            (gguf.LlamaFileType.MOSTLY_TQ2_0, gguf.GGMLQuantizationType.TQ2_0),
        )
        for ftype, qtype in outtypes:
            for eager in (False, True):
                with self.subTest(ftype=ftype, eager=eager):
                    result, file_type = self.convert(tensors, self.hparams(), ftype, eager=eager)
                    self.assertEqual(file_type, ftype)
                    for name, (tensor_type, _, _) in result.items():
                        self.assertNotEqual(tensor_type, gguf.GGMLQuantizationType.Q4_F, name)
                    for mapped, (packed, scale, offset, n_heads) in specs.items():
                        tensor_type, shape, data = result[mapped]
                        self.assertEqual(tensor_type, qtype)
                        self.assertEqual(shape, (self.hidden_size, packed.shape[0]))
                        expected_weight = dequant_fractional(packed, scale, offset, n_heads, self.head_dim)
                        expected_data = gguf.quantize(expected_weight, qtype)
                        np.testing.assert_array_equal(data, expected_data)
                        if qtype not in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
                            np.testing.assert_array_equal(
                                gguf.dequantize(data, qtype),
                                gguf.dequantize(expected_data, qtype),
                            )
                    self.check_norms(result, norm)

    def test_output_q4_f_for_normal_checkpoint(self):
        tensors, specs, norm = self.normal_fixture()
        hp = self.hparams(quantized=False)
        for eager in (False, True):
            with self.subTest(eager=eager):
                result, file_type = self.convert(tensors, hp, gguf.LlamaFileType.GUESSED, eager=eager)
                self.assertEqual(file_type, gguf.LlamaFileType.MOSTLY_F16)
                self.assertEqual(result["blk.0.ffn_down.weight"][0], gguf.GGMLQuantizationType.F16)
                self.assertEqual(result["blk.0.attn_q.weight"][0], gguf.GGMLQuantizationType.F16)

                result, file_type = self.convert(tensors, hp, gguf.LlamaFileType.MOSTLY_Q4_F, eager=eager)
                self.assertEqual(file_type, gguf.LlamaFileType.MOSTLY_Q4_F)
                for mapped, weight in specs.items():
                    tensor_type, shape, data = result[mapped]
                    self.assertEqual(tensor_type, gguf.GGMLQuantizationType.Q4_F)
                    self.assertEqual(shape, (self.hidden_size, self.hidden_size))
                    expected_weight = weight
                    if mapped == "blk.0.attn_q.weight":
                        perm = rope_row_perm(weight.shape[0], self.n_heads, self.head_dim)
                        expected_weight = weight[perm]
                    np.testing.assert_array_equal(data, gguf.quantize(expected_weight, gguf.GGMLQuantizationType.Q4_F))
                self.check_norms(result, norm)

    def test_fractional_repacker_ignores_vision_formats(self):
        tensors, _, _ = self.fractional_fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.json").write_text(json.dumps(self.hparams()))
            save_file({name: tensor.contiguous() for name, tensor in tensors.items()}, str(path / "model.safetensors"))
            model = SyntheticMuseGlimmerModel(path, gguf.LlamaFileType.GUESSED, path / "out.gguf", hparams=self.hparams(), eager=True)

            vision = {
                "model.vision_tower.layers.0.attn.q_proj.weight_packed": torch.zeros((128, 64), dtype=torch.uint8),
                "model.vision_tower.layers.0.attn.q_proj.weight_scale": torch.ones((128, 4), dtype=torch.float16),
                "model.vision_tower.layers.0.attn.q_proj.weight_min": torch.zeros((128, 4), dtype=torch.float16),
                "model.vision_tower.layers.0.mlp.fc2.weight": torch.zeros((128, 128), dtype=torch.int8),
                "model.vision_tower.layers.0.mlp.fc2.weight_scale": torch.ones((128, 4), dtype=torch.float16),
            }
            original = model.model_tensors
            model.model_tensors = {name: (lambda tensor=tensor: tensor) for name, tensor in vision.items()}
            self.assertFalse(model._has_fractional_q4_tensors())
            model.model_tensors = original

            for name, tensor in vision.items():
                model.model_tensors[name] = lambda tensor=tensor: tensor
            model._generate_fractional_q4_tensors()

            for name in vision:
                self.assertIn(name, model.model_tensors)
            written = set(model.gguf_writer.tensors[0])
            self.assertIn("blk.0.attn_q.weight", written)
            self.assertFalse(any("vision" in name for name in written))
            self.assertFalse(any(name.endswith((".weight_min", ".weight_offset", ".weight_scale")) for name in written))


if __name__ == "__main__":
    unittest.main()
