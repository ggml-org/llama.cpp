#!/usr/bin/env python3
"""Check converted SentencePiece BPE normalization against SentencePiece."""
import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "gguf-py"))
import gguf  # noqa: E402


def tokenize(binary: Path, gguf_path: Path, text: str) -> list[int]:
    result = subprocess.run(
        [
            str(binary), "-m", str(gguf_path), "--stdin", "--ids",
            "--no-bos", "--no-parse-special", "--log-disable",
        ],
        input=text.encode("utf-8"),
        capture_output=True,
        check=True,
    )
    return ast.literal_eval(result.stdout.decode("utf-8").strip().splitlines()[-1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path, help="path to llama-tokenize")
    parser.add_argument("--remove-extra-whitespaces", action="store_true")
    args = parser.parse_args()

    with TemporaryDirectory() as directory:
        folder = Path(directory)
        corpus = folder / "corpus.txt"
        corpus.write_text(
            ("ガイドブック ＡＩの研究 東京都　渋谷区 ①②③ ABC ﬁle "
             "cafe\u0301 abc\u200cdef Hello, world\n") * 10,
            encoding="utf-8",
        )
        spm.SentencePieceTrainer.train(
            input=str(corpus),
            model_prefix=str(folder / "tokenizer"),
            model_type="bpe",
            vocab_size=350,
            hard_vocab_limit=False,
            byte_fallback=True,
            normalization_rule_name="nmt_nfkc",
            remove_extra_whitespaces=args.remove_extra_whitespaces,
        )
        model_path = folder / "tokenizer.model"
        model = sentencepiece_model_pb2.ModelProto.FromString(model_path.read_bytes())
        config = {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-5,
            "vocab_size": len(model.pieces),
        }
        (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
        (folder / "tokenizer_config.json").write_text(
            json.dumps({"tokenizer_class": "LlamaTokenizer",
                        "add_bos_token": False, "add_eos_token": False}),
            encoding="utf-8",
        )
        output = folder / "vocab.gguf"
        subprocess.run(
            [sys.executable, str(REPO / "convert_hf_to_gguf.py"), str(folder),
             "--vocab-only", "--outfile", str(output)],
            check=True,
            capture_output=True,
        )
        reader = gguf.GGUFReader(output)
        fields = reader.fields
        charsmap = bytes(fields[gguf.Keys.Tokenizer.PRECOMPILED_CHARSMAP].contents())
        assert charsmap == model.normalizer_spec.precompiled_charsmap
        del fields, reader

        reference = spm.SentencePieceProcessor(model_file=str(model_path))
        inputs = [
            "ｶﾞｲﾄﾞﾌﾞｯｸ", "ＡＩの研究", "東京都　渋谷区", "①②③",
            "ＡＢＣ ﬁle", "cafe\u0301", "abc\u200cdef",
            "Hello, world", "  Hello,  world  ", "  ＡＩ  ", "   ", "🚀", "",
        ]
        for text in inputs:
            actual = tokenize(args.binary, output, text)
            expected = reference.encode(text)
            assert actual == expected, (repr(text), actual, expected)
        print(f"{len(inputs)} SentencePiece normalization cases passed")


if __name__ == "__main__":
    main()
