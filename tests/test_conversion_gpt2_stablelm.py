"""Regression tests for tensor dropping in the GPT-2 and StableLM converters.

Both converters lost tensors when modify_tensors became a generator in #18866.
Synthetic checkpoints only: no downloads or GPU needed.

Install dependencies and run from the repository root:
    python -m pip install -r requirements/requirements-convert_hf_to_gguf.txt
    python -m unittest discover -s tests -p 'test_conversion_gpt2_stablelm.py'
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from conversion.base import gguf
from conversion.gpt2 import GPT2Model
from conversion.stablelm import StableLMModel


class TestGPT2StableLMConversion(unittest.TestCase):
    def convert(self, model_class, hparams: dict, tensors: dict) -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            save_file(tensors, str(path / "model.safetensors"))
            model = model_class(path, gguf.LlamaFileType.MOSTLY_F16, path / "out.gguf", hparams=hparams)
            model.prepare_tensors()
            return {
                name: gguf.LazyNumpyTensor.to_eager(info.tensor).copy()
                for name, info in model.gguf_writer.tensors[0].items()
            }

    def test_gpt2_drops_causal_mask_buffers(self):
        tensors = {
            "h.0.attn.c_attn.weight": torch.ones((12, 4)),
            "h.0.attn.bias": torch.ones((1, 1, 4, 4), dtype=torch.bool),
            "h.0.attn.masked_bias": torch.tensor(-1e4),
        }
        hparams = {"model_type": "gpt2", "architectures": ["GPT2LMHeadModel"], "n_layer": 1, "n_embd": 4, "n_head": 1}
        self.assertEqual(set(self.convert(GPT2Model, hparams, tensors)), {"blk.0.attn_qkv.weight"})

    def test_stablelm_stacks_qk_norms(self):
        tensors = {
            "model.layers.0.self_attn.q_layernorm.norms.0.weight": torch.tensor([1.0, 2.0]),
            "model.layers.0.self_attn.q_layernorm.norms.1.weight": torch.tensor([3.0, 4.0]),
            "model.layers.0.self_attn.k_layernorm.norms.0.weight": torch.tensor([5.0, 6.0]),
        }
        hparams = {"model_type": "stablelm", "architectures": ["StableLmForCausalLM"], "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1}
        result = self.convert(StableLMModel, hparams, tensors)
        self.assertEqual(set(result), {"blk.0.attn_q_norm.weight", "blk.0.attn_k_norm.weight"})
        self.assertEqual(result["blk.0.attn_q_norm.weight"].tolist(), [[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(result["blk.0.attn_k_norm.weight"].tolist(), [[5.0, 6.0]])


if __name__ == "__main__":
    unittest.main()
