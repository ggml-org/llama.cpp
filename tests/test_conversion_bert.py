"""Test the tokenizer selection of BERT conversion with small synthetic checkpoints; no model downloads required.

Run from the repository root:
    python -m unittest discover -s tests -p 'test_conversion_bert.py' -v
"""

from __future__ import annotations

from base64 import b64encode
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2
import torch
from safetensors.torch import save_file

from conversion.base import gguf
from conversion.bert import BertModel, NomicBertModel, XLMRobertaModel


class TestBertTokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        proto = io.BytesIO()
        train = spm.SentencePieceTrainer.train  # pyright: ignore[reportAttributeAccessIssue] # ty: ignore[missing-attribute]
        train(sentence_iterator=iter(["hello world", "a small test"] * 10), model_writer=proto,
              vocab_size=30, hard_vocab_limit=False, model_type="unigram", minloglevel=2)
        cls.spm_model = proto.getvalue()
        model = sentencepiece_model_pb2.ModelProto()  # pyright: ignore[reportAttributeAccessIssue] # ty: ignore[missing-attribute]
        model.ParseFromString(cls.spm_model)
        cls.charsmap = b64encode(model.normalizer_spec.precompiled_charsmap).decode()
        # same layout as XLM-RoBERTa
        cls.vocab = [["<s>", 0.0], ["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0]] + [[p.piece, p.score] for p in model.pieces[3:]]

    def setUp(self):
        directory = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)

    def load(self, model_class=BertModel, tokenizer=None, **hparams):
        hparams = {
            "architectures": ["BertModel"], "model_type": "bert", "hidden_act": "gelu",
            "hidden_size": 8, "intermediate_size": 16, "num_attention_heads": 2, "num_hidden_layers": 1,
            "layer_norm_eps": 1e-12, "max_position_embeddings": 16, "pad_token_id": 0, "type_vocab_size": 2, "vocab_size": 64,
            **hparams,
        }
        (self.path / "config.json").write_text(json.dumps(hparams), encoding="utf-8")
        if tokenizer is not None:
            (self.path / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
        self.positions = torch.arange(16 * 8, dtype=torch.float32).reshape(16, 8)
        save_file({"embeddings.position_embeddings.weight": self.positions}, self.path / "model.safetensors")
        return model_class(self.path, gguf.LlamaFileType.ALL_F32, self.path / "model.gguf", hparams=hparams)

    def tokenizer(self, special_tokens=("<s>", "<pad>", "</s>", "<unk>")):
        return {
            "version": "1.0", "truncation": None, "padding": None, "post_processor": None, "decoder": None,
            "added_tokens": [self.added_token(i, token, special=True) for i, token in enumerate(special_tokens)],
            "normalizer": {"type": "Precompiled", "precompiled_charsmap": self.charsmap},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "WhitespaceSplit"},
                {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": True},
            ]},
            "model": {
                "type": "Unigram", "unk_id": special_tokens.index("<unk>"),
                "vocab": [[token, 0.0] for token in special_tokens] + copy.deepcopy(self.vocab[4:]),
            },
        }

    @staticmethod
    def added_token(token_id, content, special=False):
        return {"id": token_id, "content": content, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": special}

    def write_tokenizer_config(self, **kwargs):
        config = {"tokenizer_class": "PreTrainedTokenizerFast", "clean_up_tokenization_spaces": False,
                  "bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "pad_token": "<pad>", **kwargs}
        (self.path / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")

    def check_xlmroberta(self):
        self.write_tokenizer_config()
        self.load(tokenizer=self.tokenizer()).write()

        reader = gguf.GGUFReader(self.path / "model.gguf")
        self.assertEqual(reader.fields["tokenizer.ggml.model"].contents(), "t5")
        tokens = reader.fields["tokenizer.ggml.tokens"].contents()
        self.assertEqual(tokens[:len(self.vocab) - 1], [token for token, _ in self.vocab[:-1]])
        self.assertTrue(reader.fields["tokenizer.ggml.add_space_prefix"].contents())
        self.assertTrue(reader.fields["tokenizer.ggml.remove_extra_whitespaces"].contents())
        self.assertEqual(reader.fields["bert.context_length"].contents(), 16)
        positions = next(t for t in reader.tensors if t.name == "position_embd.weight")
        self.assertEqual(positions.data.tolist(), self.positions.tolist())

    def test_sentencepiece(self):
        (self.path / "sentencepiece.bpe.model").write_bytes(self.spm_model)
        self.check_xlmroberta()

    def test_tokenizer_json_only(self):
        self.check_xlmroberta()

    def test_unsupported_tokenizers(self):
        # these must stop with an error, the exported vocab would give wrong token ids
        def replacement(tokenizer):
            tokenizer["pre_tokenizer"]["pretokenizers"][1]["replacement"] = "_"

        def prepend_scheme(tokenizer):
            tokenizer["pre_tokenizer"]["pretokenizers"][1]["prepend_scheme"] = "never"

        def added_token(tokenizer):
            tokenizer["added_tokens"].append(self.added_token(len(self.vocab), "zzcustomzz"))

        def mask_token(tokenizer):
            tokenizer["added_tokens"].append(self.added_token(len(self.vocab), "<mask>", special=True))

        def other_vocab(tokenizer):
            tokenizer["model"]["vocab"][4:] = tokenizer["model"]["vocab"][:3:-1]

        def camembert(tokenizer):
            tokenizer["model"]["vocab"][:4] = [["<s>NOTUSED", 0.0], ["<pad>", 0.0], ["</s>NOTUSED", 0.0], ["<unk>", 0.0]]

        self.write_tokenizer_config()
        for change, with_spm in ((replacement, False), (prepend_scheme, False), (added_token, False), (added_token, True),
                                 (mask_token, False), (other_vocab, True), (camembert, False)):
            with self.subTest(change=change.__name__, with_spm=with_spm):
                spm_path = self.path / "sentencepiece.bpe.model"
                spm_path.unlink(missing_ok=True)
                if with_spm:
                    spm_path.write_bytes(self.spm_model)
                tokenizer = self.tokenizer()
                change(tokenizer)
                with self.assertRaises(NotImplementedError):
                    self.load(tokenizer=tokenizer).set_vocab()

    def test_embeddings_smaller_than_vocab(self):
        self.write_tokenizer_config()
        with self.assertRaises((AssertionError, NotImplementedError)):
            self.load(tokenizer=self.tokenizer(), vocab_size=len(self.vocab) - 1).set_vocab()

    def test_other_models(self):
        # XLMRobertaModel and NomicBertModel keep their own tokenizer selection
        self.write_tokenizer_config(add_prefix_space=True)
        nomic_hparams = {
            "n_positions": 8192, "activation_function": "swiglu", "causal": False, "qkv_proj_bias": False, "mlp_fc1_bias": False, "mlp_fc2_bias": False,
            "prenorm": False, "rotary_emb_fraction": 1.0, "rotary_emb_interleaved": False, "rotary_emb_scale_base": None,
        }
        for model_class, hparams in ((XLMRobertaModel, {}), (NomicBertModel, nomic_hparams)):
            with self.subTest(model_class=model_class.__name__):
                special_tokens = ("<unk>", "<s>", "</s>", "<pad>")
                tokenizer = self.tokenizer(special_tokens)
                tokenizer["pre_tokenizer"] = tokenizer["pre_tokenizer"]["pretokenizers"][1]
                model = self.load(model_class, tokenizer, **hparams)
                model.set_vocab()
                kv = model.gguf_writer.kv_data[0]
                self.assertEqual(kv["tokenizer.ggml.model"].value, "t5")
                self.assertEqual(kv["tokenizer.ggml.tokens"].value[:4], [token.encode() for token in special_tokens])
                self.assertTrue(kv["tokenizer.ggml.add_space_prefix"].value)
                self.assertFalse(kv["tokenizer.ggml.remove_extra_whitespaces"].value)

    def test_wordpiece_without_tokenizer_json(self):
        (self.path / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\n", encoding="utf-8")
        self.assertFalse(self.load()._is_vocab_xlmroberta())


if __name__ == "__main__":
    unittest.main()
