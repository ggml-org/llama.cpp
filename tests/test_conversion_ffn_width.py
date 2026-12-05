from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import gguf

from conversion.falcon import FalconModel
from conversion.gpt2 import GPT2Model
from conversion.phi import Phi2Model
from conversion.starcoder import StarCoderModel


class TestFFNWidthConversion(unittest.TestCase):
    def test_feed_forward_length(self):
        gpt = {"n_embd": 64, "n_layer": 1, "n_head": 4, "n_positions": 128, "layer_norm_epsilon": 1e-5}
        falcon = {"hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4, "layer_norm_epsilon": 1e-5}
        phi = {
            "hidden_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "max_position_embeddings": 128,
            "partial_rotary_factor": 0.5,
            "layer_norm_eps": 1e-5,
        }

        cases = (
            (GPT2Model, {**gpt, "n_ctx": 128}, "n_inner", "gpt2", "GPT2LMHeadModel"),
            (StarCoderModel, gpt, "n_inner", "starcoder", "GPTBigCodeForCausalLM"),
            (Phi2Model, phi, "intermediate_size", "phi2", "PhiForCausalLM"),
            (FalconModel, falcon, "ffn_hidden_size", "falcon", "FalconForCausalLM"),
        )
        for model_class, config, field, arch, hf_arch in cases:
            for override, expected in (({field: 96}, 96), ({field: None}, 256), ({}, 256)):
                with self.subTest(arch=arch, override=override), tempfile.TemporaryDirectory() as directory:
                    path = Path(directory)
                    output = path / "out.gguf"
                    hparams = {**config, **override, "architectures": [hf_arch]}
                    model = model_class(path, gguf.LlamaFileType.ALL_F32, output, hparams=hparams)
                    model.set_gguf_parameters()
                    model.gguf_writer.write_header_to_file(output)
                    model.gguf_writer.write_kv_data_to_file()
                    model.gguf_writer.close()

                    actual = gguf.GGUFReader(output).fields[f"{arch}.feed_forward_length"].contents()
                    self.assertEqual(actual, expected)
