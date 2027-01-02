import json
from pathlib import Path

import pytest

import gguf


def _write_hf_bpe_tokenizer(
    dir_path: Path,
    vocab: dict[str, int],
    added_tokens: list[dict],
) -> None:
    tokenizer_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
        "pre_tokenizer": None,
        "post_processor": None,
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
            ],
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": True,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [],
        },
    }
    tokenizer_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "pad_token": "<pad>",
        "eos_token": "<eos>",
        "bos_token": "<bos>",
        "unk_token": "<unk>",
        "additional_special_tokens": [t["content"] for t in added_tokens if t["special"] and t["content"] not in {"<pad>", "<eos>", "<bos>", "<unk>"}],
    }
    (dir_path / "tokenizer.json").write_text(json.dumps(tokenizer_json), encoding="utf-8")
    (dir_path / "tokenizer_config.json").write_text(json.dumps(tokenizer_config), encoding="utf-8")


def test_llama_hf_vocab_added_tokens_within_base_vocab(tmp_path: Path) -> None:
    pytest.importorskip("transformers")

    vocab = {
        "<pad>": 0,
        "<eos>": 1,
        "<bos>": 2,
        "<unk>": 3,
        "<0x0A>": 4,
        "a": 5,
        "SET": 6,
        "<turn|>": 7,
        "TP53": 8,
    }
    added_tokens = [
        {"id": 0, "content": "<pad>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": 1, "content": "<eos>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": 2, "content": "<bos>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": 3, "content": "<unk>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": 6, "content": "SET", "single_word": False, "lstrip": False, "rstrip": False, "normalized": True, "special": False},
        {"id": 7, "content": "<turn|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": 8, "content": "TP53", "single_word": False, "lstrip": False, "rstrip": False, "normalized": True, "special": False},
        {"id": 9, "content": "EXTRA_GENE", "single_word": False, "lstrip": False, "rstrip": False, "normalized": True, "special": False},
        {"id": 10, "content": "<|extra|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
    ]
    _write_hf_bpe_tokenizer(tmp_path, vocab, added_tokens)

    hf_vocab = gguf.LlamaHfVocab(tmp_path)
    tokens = list(hf_vocab.all_tokens())

    assert len(tokens) == 11
    assert hf_vocab.vocab_size == 11
    assert tokens[0][2] == gguf.TokenType.CONTROL
    assert tokens[4][2] == gguf.TokenType.BYTE
    assert tokens[5][2] == gguf.TokenType.NORMAL
    assert tokens[6] == (b"SET", -1000.0, gguf.TokenType.USER_DEFINED)
    assert tokens[7][2] == gguf.TokenType.CONTROL
    assert tokens[8] == (b"TP53", -1000.0, gguf.TokenType.USER_DEFINED)
    assert tokens[9] == (b"EXTRA_GENE", -1000.0, gguf.TokenType.USER_DEFINED)
    assert tokens[10][2] == gguf.TokenType.CONTROL
