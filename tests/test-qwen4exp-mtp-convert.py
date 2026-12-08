#!/usr/bin/env python3
# Copyright 2026 bong-water-water-bong
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Qwen4 MTP export: each NextN tensor the converter emits needs its own GGUF name (engine #4011).
# The converter renames the MTP block onto layer `_original_block_count` (40), and the QWEN4EXP name
# map turns that into `blk.40.*`. Three of the `nextn_hc_head` aliases once shared one tuple, so all
# three resolved to blk.40.nextn.hc_head_up.weight and the writer refused the checkpoint with
# "Duplicated tensor name blk.40.nextn.hc_head_up.weight".
#
# This test builds the same map the writer uses, for the converter's post-rename names, and checks
# that every MTP tensor reaches a distinct, complete target. A collapsed tuple fails the distinctness
# check; a dropped alias fails the completeness check.
#
#   python3 tests/test-qwen4exp-mtp-convert.py
#
# Needs only gguf-py (no torch, no checkpoint). Exit 0 pass, 1 fail.

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gguf-py"))

import gguf  # noqa: E402

MTB = "model.layers.40"        # the MTP block, one past the last checkpoint layer
BLK = "blk.40"

# post-rename source name -> the GGUF name it must reach
EXPECTED = {
    f"{MTB}.attn_hyper_connection.hc_norm.weight":                  f"{BLK}.hc_attn_norm.weight",
    f"{MTB}.attn_hyper_connection.input_mix_weight_down.weight":    f"{BLK}.hc_attn_down.weight",
    f"{MTB}.attn_hyper_connection.input_mix_weight_up.weight":      f"{BLK}.hc_attn_up.weight",
    f"{MTB}.attn_hyper_connection.block_inject_weight.weight":      f"{BLK}.hc_attn_inject.weight",
    f"{MTB}.mlp_hyper_connection.hc_norm.weight":                   f"{BLK}.hc_ffn_norm.weight",
    f"{MTB}.mlp_hyper_connection.input_mix_weight_down.weight":     f"{BLK}.hc_ffn_down.weight",
    f"{MTB}.mlp_hyper_connection.input_mix_weight_up.weight":       f"{BLK}.hc_ffn_up.weight",
    f"{MTB}.mlp_hyper_connection.block_inject_weight.weight":       f"{BLK}.hc_ffn_inject.weight",
    f"{MTB}.nextn_hc_head.hc_norm.weight":                          f"{BLK}.nextn.hc_head_norm.weight",
    f"{MTB}.nextn_hc_head.input_mix_weight_down.weight":            f"{BLK}.nextn.hc_head_down.weight",
    f"{MTB}.nextn_hc_head.input_mix_weight_up.weight":              f"{BLK}.nextn.hc_head_up.weight",
}

# the base model's own mixer is a different block-less tensor and must stay HC_HEAD_*, not NextN
BASE_MIXER = {
    "model.hyper_connection_mixer.hc_norm.weight":               "output_hc_norm.weight",
    "model.hyper_connection_mixer.input_mix_weight_down.weight": "output_hc_down.weight",
    "model.hyper_connection_mixer.input_mix_weight_up.weight":   "output_hc_up.weight",
}

failures: list[str] = []


def check(label: str, got, want) -> None:
    if got == want:
        print(f"  ok    {label}")
    else:
        print(f"  FAIL  {label}: got {got!r}, want {want!r}")
        failures.append(label)


SUFFIXES = (".weight", ".bias")   # what the converter's map_tensor_name passes


def resolve(tmap, name: str) -> str | None:
    return tmap.get_name(name, try_suffixes=SUFFIXES)


def main() -> int:
    # 41 blocks: the checkpoint's 40 layers plus the MTP block the converter renames onto layer 40
    tmap = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN4EXP, 41)

    print("MTP tensors reach their own names")
    for src, want in EXPECTED.items():
        check(src.replace(MTB + ".", ""), resolve(tmap, src), want)

    print("no two MTP tensors share a target")
    targets = [resolve(tmap, src) for src in EXPECTED]
    check("targets distinct", len(set(targets)), len(targets))

    print("every target is a tensor the arch knows")
    known = {gguf.TENSOR_NAMES[t].replace("{bid}", "40") + ".weight"
             for t in gguf.MODEL_TENSORS[gguf.MODEL_ARCH.QWEN4EXP] if "{bid}" in gguf.TENSOR_NAMES[t]}
    unknown = sorted(str(t) for t in targets if t not in known)
    check("targets declared for QWEN4EXP", unknown, [])

    print("the base mixer keeps its own names")
    for src, want in BASE_MIXER.items():
        check(src, resolve(tmap, src), want)

    print("control: a collapsed alias would be caught")
    # the shape of the fixed bug: three sources, one target. If the map ever regresses to that, the
    # distinctness check above fails, so assert the check itself still sees three different types.
    types = {tmap.get_type(src, try_suffixes=SUFFIXES) for src in EXPECTED if "nextn_hc_head" in src}
    check("three NextN head types", len(types), 3)

    if failures:
        print(f"\nFAILED: {len(failures)} check(s)")
        return 1
    print("\nPASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
