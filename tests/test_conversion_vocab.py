"""Test vocabulary export with local tokenizers and no model weights."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tokenizers import Tokenizer
from tokenizers.models import BPE

from conversion.base import TextModel, gguf
from conversion.qwen import DFlashModel
from conversion.qwen4exp import Qwen4ExpTextModel


class TestQwen4VocabConversion(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.target = self.path / "target"
        self.target.mkdir()
        (self.target / "config.json").write_text(json.dumps({
            "model_type": "qwen4exp",
            "architectures": ["Qwen4ExpForCausalLM"],
            "num_hidden_layers": 1,
            "mtp_num_hidden_layers": 1,
            "vocab_size": 4,
            "bos_token_id": 1,
            "eos_token_id": 2,
        }), encoding="utf-8")
        compat = self.target / "tokenizer-compat"
        compat.mkdir()
        self.write_tokenizer(compat, "compat")

    def write_tokenizer(self, path, token):
        vocab = {"a": 0, "b": 1, "ab": 2, token: 3}
        Tokenizer(BPE(vocab=vocab, merges=[("a", "b")], ignore_merges=True)).save(str(path / "tokenizer.json"))
        (path / "tokenizer_config.json").write_text('{"tokenizer_class": "TokenizersBackend"}', encoding="utf-8")

    def check_vocab(self, model, token):
        model_dir = model.dir_model
        # A tiny tokenizer cannot reproduce Qwen3.5's full-vocabulary fingerprint.
        with patch.object(TextModel, "get_vocab_base_pre", return_value="qwen35"):
            model.set_vocab()
        kv = model.gguf_writer.kv_data[0]
        self.assertEqual(kv["tokenizer.ggml.pre"].value, "qwen4")
        self.assertEqual(kv["tokenizer.ggml.tokens"].value, ["a", "b", "ab", token])
        self.assertEqual(kv["tokenizer.ggml.bos_token_id"].value, 1)
        self.assertEqual(kv["tokenizer.ggml.eos_token_id"].value, 2)
        self.assertEqual(model.dir_model, model_dir)

    def test_target_prefers_root_tokenizer(self):
        self.write_tokenizer(self.target, "root")
        model = Qwen4ExpTextModel(self.target, gguf.LlamaFileType.MOSTLY_F16, self.path / "target.gguf")
        self.check_vocab(model, "root")

    def test_draft_reads_compat_tokenizer(self):
        draft = self.path / "draft"
        draft.mkdir()
        (draft / "config.json").write_text(json.dumps({
            "model_type": "dflash",
            "architectures": ["DFlash2DraftModel"],
            "num_hidden_layers": 1,
            "vocab_size": 4,
        }), encoding="utf-8")
        model = DFlashModel(draft, gguf.LlamaFileType.MOSTLY_F16, self.path / "draft.gguf", target_model_dir=self.target)
        self.check_vocab(model, "compat")


if __name__ == "__main__":
    unittest.main()
