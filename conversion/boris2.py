from __future__ import annotations

import json
import unicodedata
from typing import Iterable

import torch
from torch import Tensor

import gguf

from .base import LazyTorchTensor, ModelBase, TextModel


@ModelBase.register("Boris2ForCausalLM", "HaidassForCausalLM")
@ModelBase.example("DALabCommunity/Haidass-Chat-2.0-146M")
class Boris2Model(TextModel):
    model_arch = gguf.MODEL_ARCH.BORIS2

    def get_vocab_base(self) -> tuple[list[str], list[int], str]:
        # Haidass ships tokenizer.json without a Transformers tokenizer configuration.
        with (self.dir_model / "tokenizer.json").open(encoding="utf-8") as f:
            tokenizer = json.load(f)

        pre = tokenizer["pre_tokenizer"]
        if tokenizer["model"]["type"] != "BPE" or tokenizer["model"].get("ignore_merges"):
            raise NotImplementedError("Boris-2 requires BPE with merges")

        qwen2 = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        parts = pre.get("pretokenizers", [])
        if pre["type"] == "ByteLevel" and pre.get("use_regex", True) and not pre.get("add_prefix_space"):
            tokpre = "gpt-2"
        elif (pre["type"] == "Sequence" and len(parts) == 2 and parts[0]["type"] == "Split"
              and parts[0]["behavior"] == "Isolated" and not parts[0]["invert"]
              and parts[1]["type"] == "ByteLevel" and not parts[1]["add_prefix_space"]
              and not parts[1]["use_regex"] and parts[0]["pattern"].get("Regex") == qwen2):
            tokpre = "qwen2"
            if self.hparams.get("bos_token_id") is None:
                # chatglm-bpe has no default BOS. It only differs from qwen2 by grouping up to three numbers.
                # A merge across two numbers must join a byte suffix of the first to a prefix of the second.
                enc = gguf.bytes_to_unicode()
                numbers = ["".join(enc[b] for b in chr(i).encode()) for i in range(0x110000) if unicodedata.category(chr(i)).startswith("N")]
                suffixes = {s[i:] for s in numbers for i in range(len(s))}
                prefixes = {s[:i+1] for s in numbers for i in range(len(s))}
                for pair in tokenizer["model"]["merges"]:
                    left, right = pair.split() if isinstance(pair, str) else pair
                    if left in suffixes and right in prefixes:
                        raise NotImplementedError("Cannot group numbers with this Boris-2 merge table")
                tokpre = "chatglm-bpe"
        else:
            raise NotImplementedError(f"Unsupported Boris-2 pre-tokenizer: {pre}")

        vocab = tokenizer["model"]["vocab"]
        added = {t["content"]: t for t in tokenizer["added_tokens"]}
        vocab.update({token: t["id"] for token, t in added.items()})
        tokens = sorted(vocab, key=vocab.__getitem__)
        if len(tokens) != self.hparams["vocab_size"] or any(vocab[t] != i for i, t in enumerate(tokens)):
            raise ValueError("Expected a dense Boris-2 vocabulary")
        types: list[int] = [gguf.TokenType.NORMAL] * len(tokens)
        for t in added.values():
            types[t["id"]] = gguf.TokenType.CONTROL if t["special"] else gguf.TokenType.USER_DEFINED
        return tokens, types, tokpre

    def set_gguf_parameters(self) -> None:
        hp = self.hparams
        if any(hp.get(k) for k in ("dual_tap", "attention_delta", "depth_ema", "xsa", "attention_residual_groups")) or hp.get("repeat_blocks", 1) != 1:
            raise NotImplementedError("Unsupported Haidass block variant")
        if not hp.get("use_ngram", True):
            raise NotImplementedError("Boris-2 requires the n-gram table")

        super().set_gguf_parameters()
        head_dim = hp["hidden_size"] // hp["num_attention_heads"]
        self.gguf_writer.add_rope_dimension_count(int(head_dim * hp.get("partial_rope_frac", 1.0)))
        self.gguf_writer.add_shortconv_l_cache(hp["canon_kernel"] if hp.get("use_canon", True) else 0)
        arch = self.gguf_writer.arch
        keys = gguf.Keys.Boris2
        self.gguf_writer.add_bool(keys.EOS_RESETS_CONTEXT.format(arch=arch), hp["eos_resets_context"])
        self.gguf_writer.add_uint32(keys.NGRAM_INSERT_AFTER.format(arch=arch), hp["ngram_insert_after"])
        self.gguf_writer.add_uint32(keys.NGRAM_OOV_ROW.format(arch=arch), hp["ngram_oov_row"])
        self.gguf_writer.add_uint32(keys.NGRAM_RANK.format(arch=arch), hp["ngram_rank"])
        self.gguf_writer.add_uint32(keys.NGRAM_ROWS.format(arch=arch), hp["ngram_rows"])
        self.gguf_writer.add_uint32(keys.NGRAM_BIGRAM_ENTRIES.format(arch=arch), hp["ngram_bigram_entries"])
        self.gguf_writer.add_uint32(keys.NGRAM_TRIGRAM_ENTRIES.format(arch=arch), hp["ngram_trigram_entries"])

    def prepare_tensors(self) -> None:
        # The normal conversion path casts integer tensors to F32, which loses bits in the lookup keys.
        for order in ("bigram", "trigram"):
            for field in ("keys", "rows"):
                name = f"model.ngram.{order}_{field}"
                data = LazyTorchTensor.to_eager(self.model_tensors.pop(name)())
                if data.dtype != torch.int64 or data.shape != (self.hparams[f"ngram_{order}_entries"],):
                    raise ValueError(f"Invalid lookup tensor {name}")
                if field == "keys" and not torch.all(data[1:] >= data[:-1]):
                    raise ValueError(f"Unsorted lookup keys in {name}")
                self.gguf_writer.add_tensor(self.map_tensor_name(name + ".weight"), data.numpy())
        super().prepare_tensors()

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int) -> gguf.GGMLQuantizationType | bool:
        if name.endswith((".canon", ".w_gate.weight")):
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name == "lm_head.weight" and self.hparams.get("tie_word_embeddings", True):
            return []
        if name.endswith(".canon"):
            # Fold the residual into the current tap. The cache holds the unmodified QKV.
            taps = data_torch.float().t()
            data_torch = torch.cat((taps[:1] + 1, taps[1:])).contiguous()
        if not name.endswith(".weight"):
            name += ".weight"
        return super().modify_tensors(data_torch, name, bid)
