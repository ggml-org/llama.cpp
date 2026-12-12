"""Test LoRA conversion of merged shared-input weights with synthetic tensors; no model downloads required.

Install dependencies and run from the repository root:
    python -m pip install -r requirements/requirements-convert_hf_to_gguf.txt
    python -m unittest discover -s tests -p 'test_conversion_lora.py' -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from conversion.base import gguf
from conversion.qwen4exp import Qwen4ExpTextModel
from convert_lora_to_gguf import LoraTorchTensor


class TestLoraSharedInputMerge(unittest.TestCase):
    """The base GGUF holds attn_qkv_gate as [attn_qkv ; attn_gate], so a LoRA must target that tensor."""

    IN = 8
    ALPHA = 32.0

    def make_model(self, directory, **hparams_override):
        hparams = {
            "model_type": "qwen4exp",
            "architectures": ["Qwen4ExpForCausalLM"],
            "num_hidden_layers": 2,
            "mtp_num_hidden_layers": 1,
            "layer_types": ["linear_attention", "full_attention"],
        }
        hparams.update(hparams_override)
        path = Path(directory)
        (path / "config.json").write_text(json.dumps(hparams))
        save_file({"unused": torch.zeros(1)}, str(path / "model.safetensors"))
        return Qwen4ExpTextModel(path, gguf.LlamaFileType.ALL_F32, path / "out.gguf", hparams=hparams)

    def merge(self, halves, **hparams_override):
        """Feed (name, bid, LoraTorchTensor) halves through the shared-input merge, return {name: tensor}."""
        with tempfile.TemporaryDirectory() as directory:
            model = self.make_model(directory, **hparams_override)
            out = {}
            for name, bid, tensor in halves:
                out.update(dict(model._merge_shared_input(name, tensor, bid)))
            self.assertFalse(model._merge_parts)
            return out

    def lora(self, n_out, rank, seed):
        gen = torch.Generator().manual_seed(seed)
        return LoraTorchTensor(torch.randn(rank, self.IN, generator=gen), torch.randn(n_out, rank, generator=gen))

    def scaled_delta(self, lora):
        # llama.cpp applies alpha / rank to B @ A, with rank read from B
        a, b = lora.get_lora_A_B()
        return self.ALPHA / b.shape[-1] * (b @ a)

    def test_merged_tensor_has_the_effective_update_of_both_halves(self):
        for ranks in ((4, 4), (2, 6)):
            for order in ((0, 1), (1, 0)):
                with self.subTest(ranks=ranks, order=order):
                    qkv, gate = self.lora(12, ranks[0], 0), self.lora(5, ranks[1], 1)
                    halves = [("blk.0.attn_qkv.weight", 0, qkv), ("blk.0.attn_gate.weight", 0, gate)]
                    out = self.merge([halves[i] for i in order])
                    self.assertEqual(list(out), ["blk.0.attn_qkv_gate.weight"])
                    merged = out["blk.0.attn_qkv_gate.weight"]
                    self.assertEqual(tuple(merged.shape), (17, self.IN))
                    expected = torch.cat([self.scaled_delta(qkv), self.scaled_delta(gate)], dim=0)
                    torch.testing.assert_close(self.scaled_delta(merged), expected)

    def test_full_attention_layer_keeps_its_tensors(self):
        # attn_qkv and attn_gate stay separate in the base GGUF on full attention layers
        qkv, gate = self.lora(12, 4, 0), self.lora(5, 4, 1)
        out = self.merge([("blk.1.attn_qkv.weight", 1, qkv), ("blk.1.attn_gate.weight", 1, gate)])
        self.assertEqual(set(out), {"blk.1.attn_qkv.weight", "blk.1.attn_gate.weight"})
        self.assertIs(out["blk.1.attn_qkv.weight"], qkv)

    def test_merge_is_skipped_where_the_base_is_not_merged(self):
        # a pre-quantized base converts without merging, and the LoRA has to match it
        qkv, gate = self.lora(12, 4, 0), self.lora(5, 4, 1)
        out = self.merge([("blk.0.attn_qkv.weight", 0, qkv), ("blk.0.attn_gate.weight", 0, gate)],
                         quantization_config={"quant_method": "fp8"})
        self.assertEqual(set(out), {"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight"})


if __name__ == "__main__":
    unittest.main()
