import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from conversion.base import gguf
from conversion.bert import DistilBertModel


class TestDistilBertConversion(unittest.TestCase):
    def test_classifier_activation(self):
        for arch, override, expected in (
            ("DistilBertForSequenceClassification", None, "relu"),
            ("DistilBertForSequenceClassification", "tanh", "tanh"),
            ("DistilBertModel", None, None),
        ):
            with self.subTest(arch=arch, override=override), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                hparams = {"architectures": [arch], "n_layers": 1, "dim": 4, "n_heads": 1}
                if override is not None:
                    hparams["classifier_activation"] = override
                tensors = {"embeddings.word_embeddings.weight": torch.zeros(8, 4)}
                if arch == "DistilBertForSequenceClassification":
                    tensors["pre_classifier.weight"] = torch.zeros(4, 4)
                save_file(tensors, str(path / "model.safetensors"))

                model = DistilBertModel(path, gguf.LlamaFileType.ALL_F32, path / "out.gguf", hparams=hparams)
                model.set_gguf_parameters()
                activation = model.gguf_writer.kv_data[0].get("bert.classifier.activation")
                self.assertEqual(activation.value if activation else None, expected)
