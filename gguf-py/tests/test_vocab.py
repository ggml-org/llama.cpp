#!/usr/bin/env python3

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

# Necessary to load the local gguf package
if "NO_LOCAL_GGUF" not in os.environ and (Path(__file__).parent.parent.parent / 'gguf-py').exists():
    sys.path.insert(0, str(Path(__file__).parent.parent))

import gguf


class _StubAddedToken:
    def __init__(self, content: str, special: bool = False):
        self.content = content
        self.special = special


class _StubHfTokenizer:
    def __init__(
        self,
        base_vocab: dict[str, int],
        added_tokens_decoder: dict[int, _StubAddedToken],
        special_tokens: list[str],
    ):
        self.is_fast = True
        self.vocab_size = len(base_vocab)
        self.added_tokens_decoder = added_tokens_decoder
        self._full_vocab = dict(base_vocab)
        for tok_id, added in added_tokens_decoder.items():
            self._full_vocab[added.content] = tok_id
        self.vocab = self._full_vocab
        self.all_special_tokens = special_tokens
        self.all_special_ids = [self._full_vocab[t] for t in special_tokens]

    def get_vocab(self) -> dict[str, int]:
        return dict(self._full_vocab)

    def get_added_vocab(self) -> dict[str, int]:
        return {added.content: tok_id for tok_id, added in self.added_tokens_decoder.items()}


class TestLlamaHfVocab(unittest.TestCase):
    def _write_minimal_tokenizer_json(self, tmpdir: Path) -> None:
        tokenizer_json = {
            "model": {
                "type": "BPE",
                "byte_fallback": True,
                "ignore_merges": False,
            },
            "decoder": {
                "type": "Sequence",
            },
        }
        (tmpdir / "tokenizer.json").write_text(json.dumps(tokenizer_json), encoding="utf-8")

    def test_in_vocab_non_special_added_tokens_are_user_defined(self):
        base_vocab = {
            "<pad>": 0,
            "<bos>": 1,
            "<0x0A>": 2,
            "hello": 3,
            "TP53": 4,
            "<unused0>": 5,
        }
        added_tokens_decoder = {
            0: _StubAddedToken("<pad>", special=True),
            1: _StubAddedToken("<bos>", special=True),
            4: _StubAddedToken("TP53", special=False),
            5: _StubAddedToken("<unused0>", special=True),
            6: _StubAddedToken("EXTRA_GENE", special=False),
            7: _StubAddedToken("<eos>", special=True),
        }
        stub = _StubHfTokenizer(
            base_vocab=base_vocab,
            added_tokens_decoder=added_tokens_decoder,
            special_tokens=["<pad>", "<bos>", "<eos>"],
        )

        fake_transformers = types.ModuleType("transformers")
        fake_auto = types.SimpleNamespace(from_pretrained=lambda *args, **kwargs: stub)
        setattr(fake_transformers, "AutoTokenizer", fake_auto)

        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            self._write_minimal_tokenizer_json(tmpdir)
            with patch.dict(sys.modules, {"transformers": fake_transformers}):
                vocab = gguf.LlamaHfVocab(tmpdir)

        tokens = list(vocab.all_tokens())
        self.assertEqual(vocab.vocab_size_base, 6)
        self.assertEqual(vocab.vocab_size, 8)
        self.assertEqual(len(tokens), 8)

        token_types = {text.decode("utf-8"): toktype for text, _score, toktype in tokens}
        self.assertEqual(token_types["<pad>"], gguf.TokenType.CONTROL)
        self.assertEqual(token_types["<bos>"], gguf.TokenType.CONTROL)
        self.assertEqual(token_types["<0x0A>"], gguf.TokenType.BYTE)
        self.assertEqual(token_types["hello"], gguf.TokenType.NORMAL)
        self.assertEqual(token_types["TP53"], gguf.TokenType.USER_DEFINED)
        self.assertEqual(token_types["<unused0>"], gguf.TokenType.NORMAL)
        self.assertEqual(token_types["EXTRA_GENE"], gguf.TokenType.USER_DEFINED)
        self.assertEqual(token_types["<eos>"], gguf.TokenType.CONTROL)


if __name__ == "__main__":
    unittest.main()
