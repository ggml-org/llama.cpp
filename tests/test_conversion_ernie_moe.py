import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from safetensors.torch import save_file

from conversion.base import gguf
from conversion.ernie import Ernie4_5MoeModel


class TestErnieMoeConversion(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        save_file({"model.embed_tokens.weight": torch.zeros(8, 4)}, str(self.path / "model.safetensors"))

    def make_converter(self, config):
        hparams = {
            "architectures": ["Ernie4_5_MoeForCausalLM"],
            "num_hidden_layers": 1,
            "hidden_size": 4,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "moe_num_experts": 2,
            "moe_k": 1,
            "moe_layer_interval": 1,
            "moe_layer_start_index": 0,
        }
        (self.path / "config.json").write_text(json.dumps(hparams | config), encoding="utf-8")
        return Ernie4_5MoeModel(self.path, gguf.LlamaFileType.ALL_F32, self.path / "model.gguf")

    def test_norm_min_metadata(self):
        cases = [
            ({}, 1e-12),
            ({"moe_norm_min": 1e-12}, 1e-12),
            ({"moe_norm_min": 0.5}, 0.5),
            ({"moe_norm_min": 1.5}, 1.5),
            ({"moe_norm_min": 2}, 2.0),
            ({"moe_norm_min": 1e-20}, 1e-20),
            ({"moe_norm_min": 2.0 ** -90}, 2.0 ** -90),
            ({"moe_norm_min": 2.0 ** 90}, 2.0 ** 90),
        ]
        for config, expected in cases:
            with self.subTest(config=config):
                model = self.make_converter(config)
                model.set_gguf_parameters()
                writer = model.gguf_writer
                writer.write_header_to_file(model.fname_out)
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
                writer.close()
                reader = gguf.GGUFReader(model.fname_out)
                field = reader.fields["ernie4_5-moe.expert_weights_norm_min"]
                self.assertEqual(field.types, [gguf.GGUFValueType.FLOAT32])
                self.assertEqual(field.contents(), float(np.float32(expected)))
                del field, reader

    def test_invalid_norm_min(self):
        below = float(np.nextafter(np.float32(2.0 ** -90), np.float32(0)))
        above = float(np.nextafter(np.float32(2.0 ** 90), np.float32(np.inf)))
        invalid = (
            -1, -0.0, 0, False, 1e-50, 1e-40, float(np.finfo(np.float32).tiny), below,
            above, 2.0 ** 126, float(np.finfo(np.float32).max), 1e40, 10 ** 400,
            float("nan"), float("inf"), float("-inf"), "0.5", True, None, [], {},
        )
        for value in invalid:
            with self.subTest(value=value):
                model = self.make_converter({"moe_norm_min": value})
                with self.assertRaisesRegex(ValueError, "moe_norm_min"):
                    model.set_gguf_parameters()


if __name__ == "__main__":
    unittest.main()
