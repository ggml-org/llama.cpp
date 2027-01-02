#!/usr/bin/env python3

"""Validate one explicit-language Cohere CTC response with a real model.

This is an opt-in external-model test, not a CI download. Pass local GGUFs and WAV.
The compact tokenizer and timestamp vectors have permanent CI coverage in test-mtmd-impl.cpp.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path
from urllib.request import urlopen

REVISION = "e7a14c47621a0b2f905fe22e42f601ac0e218201"
SAMPLES_URL = f"https://huggingface.co/CohereLabs/cohere-transcribe-2.0/resolve/{REVISION}/tests/samples.json"


def load_json(source):
    if source.startswith(("http://", "https://")):
        with urlopen(source) as response:
            return json.load(response)
    return json.loads(Path(source).read_text(encoding="utf-8"))


def word_timestamp_response(text):
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and isinstance(candidate.get("words"), list):
            return candidate
    raise AssertionError("no word timestamp JSON object found")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", default="build/bin/llama-mtmd-cli")
    parser.add_argument("--decoder", required=True, help="Cohere decoder GGUF")
    parser.add_argument("--mmproj", required=True, help="Cohere audio projector GGUF")
    parser.add_argument("--audio", required=True, help="Input WAV")
    parser.add_argument("--samples", default=SAMPLES_URL, help="Local samples.json path or its pinned URL")
    parser.add_argument("--sample-id", default="en_us-1671__row_000110")
    parser.add_argument("--language", default="en")
    args = parser.parse_args()
    samples = load_json(args.samples)["samples"]
    sample = next((item for item in samples if item["sample_id"] == args.sample_id), None)
    assert sample is not None, f"sample not found: {args.sample_id}"
    assert sample["language"] == args.language
    expected = sample["outputs"]["verbatim"]

    env = os.environ.copy()
    env["MTMD_WORD_TIMESTAMPS"] = "1"
    env["MTMD_TEST_DUMP_TOKENS"] = "1"
    result = subprocess.run([
        args.cli,
        "-m", args.decoder,
        "--mmproj", args.mmproj,
        "--audio", args.audio,
        "-p", "<__media__>",
        "-sys", f"<|verbatim|><|{args.language}|>",
        "--jinja",
        "--temp", "0",
        "-n", "128",
    ], env=env, capture_output=True, text=True)
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    chunk_lines = [line for line in log.splitlines() if line.startswith("PROMPT_TEXT_CHUNK")]
    prompt_ids = [
        int(token)
        for line in chunk_lines
        for token in line.split(":", 1)[1].split()
    ]
    assert prompt_ids == expected["decoder_prompt_ids"], (prompt_ids, expected["decoder_prompt_ids"])

    actual = word_timestamp_response(log)
    assert actual["language"] == args.language
    assert actual["duration"] == round(sample["duration_s"], 2)
    assert actual["text"] == expected["transcript"]
    expected_words = [
        {"word": word, "start": start, "end": end}
        for word, start, end in expected["ctc_words"]
    ]
    assert actual["words"] == expected_words
    print(f"{args.sample_id}: decoder prompt, transcript, language, duration, and all {len(actual['words'])} timestamps match")


if __name__ == "__main__":
    main()
