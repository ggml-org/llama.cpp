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

# The Qwen MTP block count and nextn key against the tensors the checkpoint carries (engine #3792).
# `mtp_num_hidden_layers` in the config extends block_count and emits `nextn_predict_layers`; the
# checkpoint's `mtp.*` tensors are counted in filter_tensors (opt_num_mtp_layers). When the config
# claims a layer the checkpoint does not ship, the file named a block no tensor backs and llama.cpp
# asserted on nextn.eh_proj while building the MTP graph - the server never bound, and the only
# symptom was "serve never reported a port" (microsoft/Sico-GUI, 0.8B-9B).
#
# This drives the real conversion/qwen.py method on a stub base class and a recording writer, so it
# needs no checkpoint, no torch data and no network.
#
#   python3 tests/test-qwen-mtp-kv.py
#
# Exit 0 pass, 1 fail.

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "gguf-py"))
sys.path.insert(0, str(ROOT))

import gguf  # noqa: E402

from conversion.qwen import _QwenMtpMixin  # noqa: E402

failures = 0


def check(what: str, got, want) -> None:
    global failures
    ok = got == want
    print(f"{'ok  ' if ok else 'FAIL'} {what}: {got!r}" + ("" if ok else f" (wanted {want!r})"))
    failures += not ok


class Writer:
    """Records the two calls the mixin makes, in order."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def add_block_count(self, n: int) -> None:
        self.calls.append(("block_count", n))

    def add_nextn_predict_layers(self, n: int) -> None:
        self.calls.append(("nextn", n))

    def get(self, name: str):
        return next((n for k, n in self.calls if k == name), None)


class Base:
    """Stands in for TextModel: writes block_count, which is all the mixin changes."""

    block_count: int
    gguf_writer: Any   # the real class has GGUFWriter; the stand-in records calls

    def set_gguf_parameters(self) -> None:
        self.gguf_writer.add_block_count(self.block_count)


class Model(_QwenMtpMixin, Base):
    model_arch = gguf.MODEL_ARCH.QWEN3


def model(base_layers: int, declared: int, carried: int, *, no_mtp: bool = False, mtp_only: bool = False) -> Model:
    """The state the mixin holds once index_tensors/filter_tensors have run.

    Mirrors __init__: the declared MTP layers are added to block_count only when MTP is on, so a
    --no-nextn run never counts the block in the first place.
    """
    m = object.__new__(Model)          # __init__ needs a checkpoint; the state below is all that matters here
    m.hparams = {"num_hidden_layers": base_layers}
    m.block_count = base_layers + (0 if no_mtp else declared)
    m.opt_num_mtp_layers = carried
    m.no_mtp = no_mtp
    m.mtp_only = mtp_only
    m.gguf_writer = Writer()
    return m


def run(base_layers, declared, carried, **kw) -> tuple:
    m = model(base_layers, declared, carried, **kw)
    m.set_gguf_parameters()
    w: Writer = m.gguf_writer
    return w.get("block_count"), w.get("nextn")


def main() -> int:
    # the defect: 24 layers, config claims 1 MTP layer, the checkpoint ships none (Sico-GUI, engine#3792)
    check("a claimed MTP layer with no tensors writes no nextn key", run(24, 1, 0), (24, None))
    check("  and it does not keep the phantom block", run(24, 1, 0)[0], 24)

    # the good case is unchanged
    check("a claimed MTP layer with its tensors writes both", run(24, 1, 1), (25, 1))
    check("two claimed, two carried", run(24, 2, 2), (26, 2))
    check("two claimed, one carried: the file keeps what it has", run(24, 2, 1), (25, 1))

    # a file with no claim at all, and --no-nextn
    check("no claim, no tensors", run(32, 0, 0), (32, None))
    check("--no-nextn keeps the plain block count", run(24, 1, 0, no_mtp=True), (24, None))
    check("  and writes nothing extra even when tensors exist", run(24, 1, 1, no_mtp=True), (24, None))

    # the mtp-only export is a head, not a model: its shape is left as it was
    check("an mtp-only export keeps its nextn key", run(24, 1, 0, mtp_only=True), (25, 1))

    print("PASS" if not failures else f"FAIL ({failures})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
