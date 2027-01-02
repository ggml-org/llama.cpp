"""Test Unigram tokenizer.json conversion with synthetic checkpoints; no model downloads required.

Run from the repository root:
    python -m unittest discover -s tests -p 'test_conversion_unigram.py' -v
"""

from __future__ import annotations

from base64 import b64encode
import io
import json
from pathlib import Path
import tempfile
from typing import Any
import unittest

import sentencepiece as spm

from conversion.base import SentencePieceTokenTypes, gguf
from conversion.llama import LlamaModel
from conversion.qwen import Qwen3MoeModel


def _hparams(arch: str, vocab_size: int) -> dict[str, Any]:
    base: dict[str, Any] = {
        "architectures": [arch],
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "vocab_size": vocab_size,
    }
    if arch == "Qwen3MoeForCausalLM":
        base.update(model_type="qwen3_moe", moe_intermediate_size=64, num_experts=4, num_experts_per_tok=2)
    else:
        base.update(model_type="llama")
    return base


def _unigram_json(
    *,
    normalizer: dict[str, Any] | None,
    pre_tokenizer: dict[str, Any] | None,
    include_bytes: bool = True,
    byte_fallback: bool | None = None,
    unk_id: Any = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    vocab: list[list[Any]] = [["<|unk|>", 0.0], ["<|startoftext|>", 0.0], ["<|return|>", 0.0], ["<|endoftext|>", 0.0], ["\u2581custom", 0.0]]
    if include_bytes:
        vocab += [[f"<0x{b:02X}>", 0.0] for b in range(256)]
    vocab += [["\u2581", -3.5], ["\u2581hello", -4.25], ["日本語", -6.0]]
    added: list[dict[str, Any]] = [
        {"id": i, "content": vocab[i][0], "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": i < 4}
        for i in range(5)
    ]
    model_cfg: dict[str, Any] = {"type": "Unigram", "unk_id": unk_id, "vocab": vocab}
    if byte_fallback is not None:
        model_cfg["byte_fallback"] = byte_fallback
    elif include_bytes:
        model_cfg["byte_fallback"] = True
    return {
        "version": "1.0",
        "added_tokens": added,
        "normalizer": normalizer,
        "pre_tokenizer": pre_tokenizer,
        "post_processor": None,
        "decoder": None,
        "model": model_cfg,
    }, added


class TestUnigramTokenizerJsonConversion(unittest.TestCase):
    def _export_kv(self, model_dir: Path, model_cls: Any, hparams: dict[str, Any]) -> dict[str, Any]:
        (model_dir / "config.json").write_text(json.dumps(hparams), encoding="utf-8")
        out = model_dir / "vocab.gguf"
        model_cls(model_dir, gguf.LlamaFileType.MOSTLY_F16, out, is_big_endian=False, hparams=hparams).write_vocab()
        return {k: f.contents() for k, f in gguf.GGUFReader(out).fields.items()}

    def test_llm_jp_unigram_llama_and_qwen3_moe(self):
        normalizer = {
            "type": "Sequence",
            "normalizers": [
                {"type": "Replace", "pattern": {"Regex": r"(?<!\n)^"}, "content": "\u2581"},
                {"type": "Replace", "pattern": {"Regex": " "}, "content": "\u2581"},
            ],
        }
        tok_json, added = _unigram_json(normalizer=normalizer, pre_tokenizer=None)
        vocab_size = len(tok_json["model"]["vocab"]) + 2  # +2 padded UNUSED entries

        for model_cls, arch in ((LlamaModel, "LlamaForCausalLM"), (Qwen3MoeModel, "Qwen3MoeForCausalLM")):
            with self.subTest(model=arch), tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                (d / "tokenizer.json").write_text(json.dumps(tok_json, ensure_ascii=False), encoding="utf-8")
                (d / "tokenizer_config.json").write_text(json.dumps({
                    "add_bos_token": True, "add_eos_token": False,
                    "bos_token": "<|startoftext|>", "eos_token": "<|return|>",
                    "pad_token": "<|endoftext|>", "unk_token": "<|unk|>",
                    "added_tokens_decoder": {str(t["id"]): {k: v for k, v in t.items() if k != "id"} for t in added},
                }), encoding="utf-8")

                kv = self._export_kv(d, model_cls, _hparams(arch, vocab_size))
                self.assertEqual(kv["tokenizer.ggml.model"], "t5")
                self.assertEqual(kv["tokenizer.ggml.pre"], "default")
                self.assertTrue(kv["tokenizer.ggml.add_space_prefix"])
                self.assertFalse(kv["tokenizer.ggml.remove_extra_whitespaces"])
                self.assertNotIn("tokenizer.ggml.precompiled_charsmap", kv)
                self.assertEqual((kv["tokenizer.ggml.unknown_token_id"], kv["tokenizer.ggml.bos_token_id"], kv["tokenizer.ggml.eos_token_id"], kv["tokenizer.ggml.padding_token_id"]), (0, 1, 2, 3))
                self.assertTrue(kv["tokenizer.ggml.add_bos_token"])
                self.assertFalse(kv["tokenizer.ggml.add_eos_token"])

                tokens, scores, types = kv["tokenizer.ggml.tokens"], kv["tokenizer.ggml.scores"], kv["tokenizer.ggml.token_type"]
                self.assertEqual(len(tokens), vocab_size)
                self.assertEqual(types[0], SentencePieceTokenTypes.UNKNOWN)
                self.assertEqual(types[1:4], [SentencePieceTokenTypes.CONTROL] * 3)
                self.assertEqual(types[4], SentencePieceTokenTypes.USER_DEFINED)
                self.assertEqual(tokens[4], " custom")
                self.assertEqual(types[5:261], [SentencePieceTokenTypes.BYTE] * 256)
                self.assertEqual(types[261:264], [SentencePieceTokenTypes.NORMAL] * 3)
                self.assertAlmostEqual(scores[262], -4.25, places=5)
                self.assertEqual(types[264:], [SentencePieceTokenTypes.UNUSED] * 2)

    def test_unigram_normalizer_byte_fallback_and_edge_cases(self):
        charsmap = b"\x04\x00\x00\x00\x00\x00\x00\x00\x00"
        spm_norm = {
            "type": "Sequence",
            "normalizers": [
                {"type": "Precompiled", "precompiled_charsmap": b64encode(charsmap).decode("ascii")},
                {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": "\u2581"},
            ],
        }
        cases = (
            ("metaspace_never", spm_norm, {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "never"}, False, True, list(charsmap)),
            ("metaspace_always", spm_norm, {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"}, True, True, list(charsmap)),
            ("prepend_metaspace_kept", {"type": "Prepend", "prepend": "\u2581"}, {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "never"}, True, False, None),
            ("prepend_ascii_space", {"type": "Prepend", "prepend": " "}, None, True, False, None),
        )
        for name, normalizer, pre_tokenizer, exp_prefix, exp_rm_ws, exp_charsmap in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                tok_json, _ = _unigram_json(normalizer=normalizer, pre_tokenizer=pre_tokenizer, include_bytes=False)
                (d / "tokenizer.json").write_text(json.dumps(tok_json, ensure_ascii=False), encoding="utf-8")
                kv = self._export_kv(d, LlamaModel, _hparams("LlamaForCausalLM", len(tok_json["model"]["vocab"])))
                self.assertEqual(kv["tokenizer.ggml.model"], "t5")
                self.assertEqual(kv["tokenizer.ggml.add_space_prefix"], exp_prefix)
                self.assertEqual(kv["tokenizer.ggml.remove_extra_whitespaces"], exp_rm_ws)
                self.assertEqual(kv["tokenizer.ggml.unknown_token_id"], 0)
                self.assertEqual(kv.get("tokenizer.ggml.precompiled_charsmap"), exp_charsmap)

        with self.subTest(case="byte_fallback_false_keeps_normal_and_invalid_unk_ignored"), tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            tok_json, _ = _unigram_json(normalizer=None, pre_tokenizer=None, include_bytes=True, byte_fallback=False, unk_id=-1)
            (d / "tokenizer.json").write_text(json.dumps(tok_json, ensure_ascii=False), encoding="utf-8")
            kv = self._export_kv(d, LlamaModel, _hparams("LlamaForCausalLM", len(tok_json["model"]["vocab"])))
            self.assertNotIn("tokenizer.ggml.unknown_token_id", kv)
            self.assertEqual(kv["tokenizer.ggml.token_type"][5:261], [SentencePieceTokenTypes.NORMAL] * 256)

        with self.subTest(case="missing_vocab_raises_value_error"), tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "tokenizer.json").write_text(json.dumps({"version": "1.0", "model": {"type": "Unigram"}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                self._export_kv(d, LlamaModel, _hparams("LlamaForCausalLM", 4))

    def test_control_sentencepiece_model_takes_precedence(self):
        buf = io.BytesIO()
        spm.SentencePieceTrainer.train(sentence_iterator=iter(["aa bb"]), model_writer=buf, vocab_size=8, model_type="bpe", minloglevel=2)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "tokenizer.model").write_bytes(buf.getvalue())
            tok_json, _ = _unigram_json(normalizer=None, pre_tokenizer=None, include_bytes=False)
            (d / "tokenizer.json").write_text(json.dumps(tok_json, ensure_ascii=False), encoding="utf-8")
            kv = self._export_kv(d, LlamaModel, _hparams("LlamaForCausalLM", 8))
            self.assertEqual(kv["tokenizer.ggml.model"], "llama")

    def test_control_bpe_tokenizer_json_preserves_sentencepiece_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            hparams = _hparams("LlamaForCausalLM", 4)
            (d / "config.json").write_text(json.dumps(hparams), encoding="utf-8")
            (d / "tokenizer.json").write_text(json.dumps({"version": "1.0", "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}}), encoding="utf-8")
            model = LlamaModel(d, gguf.LlamaFileType.MOSTLY_F16, d / "vocab.gguf", is_big_endian=False, hparams=hparams)
            with self.assertRaises(FileNotFoundError):
                model._set_vocab_sentencepiece()


if __name__ == "__main__":
    unittest.main()
