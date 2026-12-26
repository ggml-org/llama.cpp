#!/usr/bin/env python3
# generate the expected pre-tokenizer splits in tests/pre-tokenizer, using the HF tokenizers as reference
#
#   pip install tokenizers huggingface_hub
#   python scripts/gen-pre-tokenizer-tests.py --test-unicode build/bin/test-unicode
#
# texts are pairs of short "atoms" covering the char classes and boundaries used by the pre-tokenizer regexes
# each pre-type is checked against the HF pre_tokenizer of one model
# with --test-unicode, texts that llama.cpp does not match yet go to known-mismatches.txt, the test skips them

from __future__ import annotations

import argparse
import ast
import json
import logging
import random
import subprocess
import unicodedata
from pathlib import Path

from huggingface_hub import hf_hub_download
from tokenizers import Regex, Tokenizer, models, pre_tokenizers

logger = logging.getLogger("gen-pre-tokenizer-tests")

# pre-type id, pre-type name, reference model with a usable pre-tokenizer
# not listed: SPM-style pre-types that only split on newlines (gemma4, sarvam-moe, domyn-small, mmbert)
REFERENCES = [
    (1,  "LLAMA3",            "meta-llama/Meta-Llama-3-8B"),
    (2,  "DEEPSEEK_LLM",      "deepseek-ai/deepseek-llm-7b-base"),
    (3,  "DEEPSEEK_CODER",    "deepseek-ai/deepseek-coder-6.7b-base"),
    (4,  "FALCON",            "tiiuae/falcon-7b"),
    (5,  "MPT",               "anas-awadalla/mpt-7b"),
    (6,  "STARCODER",         "bigcode/starcoder2-3b"),
    (7,  "GPT2",              "openai-community/gpt2"),
    (8,  "REFACT",            "smallcloudai/Refact-1_6-base"),
    (9,  "COMMAND_R",         "CohereForAI/c4ai-command-r-v01"),
    (10, "STABLELM2",         "stabilityai/stablelm-2-zephyr-1_6b"),
    (11, "QWEN2",             "Qwen/Qwen1.5-7B"),
    (12, "OLMO",              "allenai/OLMo-1.7-7B-hf"),
    (13, "DBRX",              "yujiepan/dbrx-tiny-random"),
    (14, "SMAUG",             "abacusai/Smaug-Llama-3-70B-Instruct"),
    (15, "PORO",              "LumiOpen/Poro-34B-chat"),
    (17, "CHATGLM4",          "THUDM/glm-4-9b-hf"),
    (18, "VIKING",            "LumiOpen/Viking-7B"),
    (19, "JAIS",              "core42/jais-13b"),
    (20, "TEKKEN",            "mistralai/Mistral-Nemo-Base-2407"),
    (21, "SMOLLM",            "HuggingFaceTB/SmolLM-135M"),
    (22, "CODESHELL",         "WisdomShell/CodeShell-7B"),
    (23, "BLOOM",             "bigscience/bloom"),
    (24, "GPT3_FINNISH",      "TurkuNLP/gpt3-finnish-small"),
    (25, "EXAONE",            "LGAI-EXAONE/EXAONE-3.0-7.8B-Instruct"),
    (26, "CHAMELEON",         "facebook/chameleon-7b"),
    (27, "MINERVA",           "sapienzanlp/Minerva-7B-base-v1.0"),
    (28, "DEEPSEEK3_LLM",     "deepseek-ai/DeepSeek-V3"),
    (29, "GPT4O",             "Xenova/gpt-4o"),
    (30, "SUPERBPE",          "UW/OLMo2-8B-SuperBPE-t180k"),
    (31, "TRILLION",          "trillionlabs/Trillion-7B-preview"),
    (32, "BAILINGMOE",        "inclusionAI/Ling-lite"),
    (35, "SEED_CODER",        "ByteDance-Seed/Seed-Coder-8B-Base"),
    (36, "HUNYUAN",           "tencent/Hunyuan-A13B-Instruct"),
    (37, "KIMI_K2",           "moonshotai/Kimi-K2-Base"),
    (38, "HUNYUAN_DENSE",     "tencent/Hunyuan-4B-Instruct"),
    (39, "GROK_2",            "alvarobartt/grok-2-tokenizer"),
    (40, "GRANITE_DOCLING",   "ibm-granite/granite-docling-258M"),
    (41, "MINIMAX_M2",        "MiniMaxAI/MiniMax-M2"),
    (42, "AFMOE",             "arcee-ai/Trinity-Tokenizer"),
    (43, "SOLAR_OPEN",        "upstage/Solar-Open-100B"),
    (44, "YOUTU",             "tencent/Youtu-LLM-2B"),
    (45, "EXAONE_MOE",        "LGAI-EXAONE/K-EXAONE-236B-A23B"),
    (46, "QWEN35",            "Qwen/Qwen3.5-9B"),
    (47, "TINY_AYA",          "CohereLabs/North-Mini-Code-1.0"),
    (48, "JOYAI_LLM",         "jdopensource/JoyAI-LLM-Flash"),
    (49, "JAIS2",             "HeshamSA/jais-2-8b-chat-mxfp4-msa"),
    (52, "MINICPM5",          "openbmb/MiniCPM5-1B"),
    (54, "GRANITE_EMB_MULTI", "ibm-granite/granite-embedding-97m-multilingual-r2"),
    (55, "MELLUM2",           "JetBrains/Mellum2-12B-A2.5B-Base"),
    (56, "LAGUNA",            "poolside/Laguna-XS.2"),
    (57, "HY_V4",             "tencent/Hy4-preview"),
    (58, "SPARK2_5",          "XHToken/Spark-X2.5-1.7B"),
    (59, "UFAKZEKA",          "ufakai/ufakzeka-1"),
    (61, "K2_HORIZON",        "IFM/K2-Horizon-36B"),
    (62, "FLINT",             "RecursiveSI/flint"),
    (64, "NEMOTRON_3_5_EMBD", "nvidia/Nemotron-3.5-Embed-1B-BF16"),
    (66, "TEKKEN_NUM3",       "mistralai/Mistral-Large-4-1T-A52B"),
    (67, "ZONOS3",            "Zyphra/ZONOS3-Mini"),
    (68, "RAON",              "KRAFTON/Raon-1-mini-preview"),
    (69, "BILGE",             "lutfuaslan/LBA-Bilge-9B-Chat"),
]

ATOMS = [
    # letters, case changes
    "a", "Z", "Ab", "aB", "getUserByID",
    # whitespace
    " ", "  ", "\t", "\n", "\r\n", "\u00a0", "\u3000", "\u0085",
    # contractions
    "'s", "'S", "'re", "'LL", "'", "\u2019s", "'\u017f",
    # digits
    "1", "1234", "\u0661\u0662\u0663", "\uff11\uff12", "\u00b2",
    # punctuation and symbols
    ".", "!", "-", "_", "/", "$", "+", "|", "`", "\\",
    # non-ASCII letters: lower, upper, titlecase, modifier, Kelvin sign
    "\u00e9", "\u00c0", "\u1e9e", "\u0130", "\u01c5", "\u02b0", "\u212a",
    # marks and joiners
    "\u0301", "\u0915\u093f", "\u0e01\u0e31", "\u200d",
    # scripts
    "\u0416\u0436", "\u0627\u0644", "\u4e2d\u6587", "\u3072\u3089", "\ud55c\uad6d", "\u3105",
    # CJK punctuation
    "\uff01", "\u3001", "\u2026",
    # others
    "\U0001F600", "\U0001D400", "\x01",
]

N_RANDOM = 500


def make_texts() -> list[str]:
    texts = [a + b for a in ATOMS for b in ATOMS]
    rng = random.Random(42)
    for _ in range(N_RANDOM):
        texts.append("".join(rng.choice(ATOMS) for _ in range(rng.randint(3, 20))))
    multilingual = Path(__file__).resolve().parents[1] / "tests" / "pre-tokenizer-multilingual.txt"
    for text in multilingual.read_text(encoding="utf-8").splitlines():
        texts.append(text)
        nfd = unicodedata.normalize("NFD", text)
        if nfd != text:
            texts.append(nfd)
    return texts


def escape(text: str) -> str:
    out = []
    for c in text:
        o = ord(c)
        if c == "\\":
            out.append("\\\\")
        elif 0x20 <= o < 0x7f:
            out.append(c)
        elif o <= 0xffff:
            out.append(f"\\u{o:04x}")
        else:
            out.append(f"\\U{o:08x}")
    return "".join(out)


def load_tokenizer(pre_name: str, repo: str) -> Tokenizer:
    if pre_name != "KIMI_K2":
        return Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))

    # read pat_str = "|".join([...]) without importing the model code
    path = hf_hub_download(repo, "tokenization_kimi.py")
    for node in ast.walk(ast.parse(Path(path).read_bytes())):
        match node:
            case ast.Assign(
                targets=[ast.Name(id="pat_str")],
                value=ast.Call(func=ast.Attribute(value=ast.Constant(value="|"), attr="join"), args=[ast.List() as parts]),
            ):
                pattern = "|".join(ast.literal_eval(parts))
                tok = Tokenizer(models.BPE())
                tok.pre_tokenizer = pre_tokenizers.Split(Regex(pattern), behavior="isolated")
                return tok
    raise ValueError("unexpected pat_str in tokenization_kimi.py")


def splits(tok: Tokenizer, text: str) -> list[int] | None:
    pieces = tok.pre_tokenizer.pre_tokenize_str(text)
    lens, pos = [], 0
    for _, (start, end) in pieces:
        if start != pos:
            return None  # the pre-tokenizer drops or changes text, not comparable
        lens.append(end - start)
        pos = end
    return lens if pos == len(text) else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="tests/pre-tokenizer")
    parser.add_argument("--test-unicode", help="path to test-unicode, to mark the lines that llama.cpp does not match yet")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.txt"):
        f.unlink()

    texts = make_texts()
    (out / "texts.txt").write_text("".join(escape(t) + "\n" for t in texts))

    # pre-types with the same reference splits share one file
    groups: dict[str, tuple[str, list[int]]] = {}
    for pre_id, pre_name, repo in REFERENCES:
        try:
            tok = load_tokenizer(pre_name, repo)
        except Exception as e:
            logger.info(f"skip {pre_name}: cannot load {repo}: {type(e).__name__}")
            continue
        cfg = json.dumps(json.loads(tok.to_str()).get("pre_tokenizer"))
        if tok.pre_tokenizer is None or '"Metaspace"' in cfg or '"add_prefix_space": true' in cfg:
            logger.info(f"skip {pre_name}: no regex pre-tokenizer in {repo}")
            continue
        body = []
        for t in texts:
            lens = splits(tok, t)
            if lens is None:
                logger.info(f"skip {pre_name}: pre-tokenizer of {repo} drops text")
                break
            body.append(" ".join(map(str, lens)) + "\n")
        else:
            key = "".join(body)
            groups.setdefault(key, (repo, []))[1].append(pre_id)

    for key, (repo, pre_ids) in groups.items():
        name = repo.split("/")[-1].lower()
        header = f"# {repo}\n# pre-types: {' '.join(map(str, pre_ids))}\n"
        (out / f"{name}.txt").write_text(header + key)

    known = out / "known-mismatches.txt"
    known.write_text("")
    if args.test_unicode:
        # the test prints "<pre-type>:<text index>" for each mismatch
        res = subprocess.run([args.test_unicode, str(out), "--list-mismatches"], capture_output=True, text=True, check=True)
        bad: dict[int, list[int]] = {}
        for line in res.stdout.splitlines():
            pre, _, n = line.partition(":")
            bad.setdefault(int(pre), []).append(int(n))
        names = {pre_id: pre_name for pre_id, pre_name, _ in REFERENCES}
        lines = ["# texts (0-based index in texts.txt) where llama.cpp does not match the reference yet, not checked by test-unicode\n"]
        for pre in sorted(bad):
            lines.append(f"{pre} {names[pre]}: {ranges(sorted(bad[pre]))}\n")
            logger.info(f"{names[pre]}: {len(bad[pre])} known mismatches")
        known.write_text("".join(lines))


def ranges(ns: list[int]) -> str:
    out, i = [], 0
    while i < len(ns):
        j = i
        while j + 1 < len(ns) and ns[j + 1] == ns[j] + 1:
            j += 1
        out.append(str(ns[i]) if i == j else f"{ns[i]}-{ns[j]}")
        i = j + 1
    return " ".join(out)


if __name__ == "__main__":
    main()
