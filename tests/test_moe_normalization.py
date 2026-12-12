"""Check MoE routing metadata with synthetic checkpoints; no model downloads required."""

import json
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file

import gguf
from conversion.olmo import OlmoeModel
from conversion.qwen import Qwen2MoeModel, Qwen3MoeModel


class TestMoeNormalization(unittest.TestCase):
    def read_normalization(self, model_class, path, hparams):
        (path / "config.json").write_text(json.dumps(hparams))
        save_file({"model.embed_tokens.weight": torch.zeros(32, 32)}, str(path / "model.safetensors"))
        output = path / "model.gguf"
        model = model_class(path, gguf.LlamaFileType.ALL_F32, output, hparams=hparams)
        model.set_gguf_parameters()
        model.gguf_writer.write_header_to_file(path=output)
        model.gguf_writer.write_kv_data_to_file()
        model.gguf_writer.close()
        reader = gguf.GGUFReader(output)
        key = f"{gguf.MODEL_ARCH_NAMES[model_class.model_arch]}.expert_weights_norm"
        field = reader.get_field(key)
        if field is None:
            self.fail(key)
        self.assertEqual(field.types, [gguf.GGUFValueType.BOOL])
        return field.contents()

    def test_norm_topk_prob(self):
        for model_class, architecture, model_type in (
            (Qwen2MoeModel, "Qwen2MoeForCausalLM", "qwen2_moe"),
            (Qwen3MoeModel, "Qwen3MoeForCausalLM", "qwen3_moe"),
            (OlmoeModel, "OlmoeForCausalLM", "olmoe"),
        ):
            for normalize in (False, True, None):
                with self.subTest(architecture=architecture, normalize=normalize), tempfile.TemporaryDirectory() as tmp:
                    hparams = {
                        "architectures": [architecture],
                        "model_type": model_type,
                        "num_hidden_layers": 1,
                        "hidden_size": 32,
                        "intermediate_size": 64,
                        "moe_intermediate_size": 16,
                        "shared_expert_intermediate_size": 16,
                        "num_attention_heads": 4,
                        "num_key_value_heads": 4,
                        "num_experts": 4,
                        "num_experts_per_tok": 2,
                        "max_position_embeddings": 32,
                    }
                    if normalize is not None:
                        hparams["norm_topk_prob"] = normalize
                    self.assertEqual(self.read_normalization(model_class, Path(tmp), hparams), normalize is True)


if __name__ == "__main__":
    unittest.main()
