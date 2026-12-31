"""Test Pixtral mmproj conversion with a small synthetic checkpoint; no GPU or model downloads required.

Install dependencies and run from the repository root:
    python -m pip install -r requirements/requirements-convert_hf_to_gguf.txt
    python -m unittest discover -s tests -p 'test_conversion_pixtral.py' -v
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from conversion.base import gguf
from conversion.llava import LlavaVisionModel


class TestPixtralConversion(unittest.TestCase):
    def test_img_break_embedding_is_exported(self):
        embd = torch.arange(32, dtype=torch.float32).reshape(8, 4)
        tensors = {
            "language_model.model.embed_tokens.weight": embd,
            "language_model.model.norm.weight": torch.ones(4),
            "multi_modal_projector.linear_1.weight": torch.ones(4, 4),
        }
        configs = {
            "config.json": {
                "architectures": ["Mistral3ForConditionalGeneration"],
                "model_type": "mistral3",
                "text_config": {"model_type": "mistral", "hidden_size": 4, "num_hidden_layers": 1},
                "vision_config": {"model_type": "pixtral", "hidden_size": 4, "image_size": 28, "intermediate_size": 8, "num_attention_heads": 1, "num_hidden_layers": 2, "patch_size": 14},
            },
            "preprocessor_config.json": {"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]},
            "tokenizer_config.json": {"added_tokens_decoder": {"3": {"content": "[IMG_BREAK]"}}},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for name, config in configs.items():
                (path / name).write_text(json.dumps(config), encoding="utf-8")
            save_file(tensors, path / "model.safetensors")
            with torch.inference_mode():
                model = LlavaVisionModel(path, gguf.LlamaFileType.ALL_F32, path / "out.gguf", eager=True)
                model.prepare_tensors()
            exported = {name: info for shard in model.gguf_writer.tensors for name, info in shard.items()}
            self.assertEqual(set(exported), {"mm.1.weight", "v.token_embd.img_break"})
            self.assertEqual(exported["v.token_embd.img_break"].tensor.tolist(), embd[3].tolist())


if __name__ == "__main__":
    unittest.main()
