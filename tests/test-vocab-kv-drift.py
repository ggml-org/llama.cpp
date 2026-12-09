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

# A GGUF file names its architecture in `general.architecture`, and the reader resolves that
# name twice: to a set of KV keys (`LLM_KV_NAMES` in src/llama-arch.cpp) and to a tensor name
# table (`MODEL_TENSORS` + `TENSOR_NAMES` in gguf-py). Both halves can drift against upstream
# without any build or test noticing, and the failure is silent until a user's file is refused:
#
#   * a renamed KV key makes the loader read a value that is no longer there (a full-attention
#     layer silently becomes a sliding-window one, a head count falls back to its default);
#   * a `MODEL_TENSOR` enum listed in an arch row but missing from `TENSOR_NAMES` makes
#     `gguf.get_tensor_name_map()` raise `KeyError` on the first conversion, so the whole
#     architecture stops converting — kimi-k3 was in exactly this state;
#   * a tensor the reference defines but the row below does not makes our converter write a
#     GGUF the reference reader rejects.
#
# This test compares the vendored tree against a reference checkout of upstream llama.cpp and
# fails on any of the three. It is deliberately not a vendored copy of the reference: the path
# is resolved at run time (see tests/references/README.md) and the test skips clean when no
# reference checkout is present.
#
#   python3 tests/test-vocab-kv-drift.py [--reference /path/to/llama.cpp]
#
# Exit 0 pass (or clean skip), 1 fail.

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# archs the reference does not have at all: they must still carry a complete table of their own
MIN_REFERENCE_ARCHS = 100


def resolve_reference(explicit: str | None) -> Path | None:
    """The reference checkout the readers already ship, never a vendored copy."""
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if env := os.environ.get("LLAMA_CPP_REF"):
        candidates.append(Path(env))
    candidates += [
        ROOT / "references" / "llama.cpp",
        ROOT.parent / "third_party" / "llama.cpp",
        Path.home() / "projects" / "1bit-MONSTER" / "third_party" / "llama.cpp",
    ]
    for c in candidates:
        if (c / "gguf-py" / "gguf" / "constants.py").is_file() and (c / "src" / "llama-arch.cpp").is_file():
            return c
    return None


def reference_stamp(ref: Path) -> str:
    """HEAD sha and commit date of the reference, so a stale checkout is visible in the output."""
    import subprocess

    def git(*a: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(ref), *a], capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except Exception:
            return ""

    sha = git("rev-parse", "--short=10", "HEAD")
    date = git("show", "-s", "--format=%cs", "HEAD")
    return f"{sha} {date}" if sha and date else "not a git checkout"


def load_constants(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent.parent))
    spec.loader.exec_module(mod)
    return mod


def tensor_tables(mod) -> tuple[dict[str, set[str]], dict[str, list[str]]]:
    """arch name -> {normalised tensor names}, arch name -> enums with no name string."""
    tables: dict[str, set[str]] = {}
    nameless: dict[str, list[str]] = {}
    for arch, enums in mod.MODEL_TENSORS.items():
        names = set()
        missing = []
        for e in enums:
            n = mod.TENSOR_NAMES.get(e)
            if n is None:
                missing.append(e.name)
            else:
                names.add(re.sub(r"blk\.\d+\.", "blk.{bid}.", n))
        tables[arch.name] = names
        if missing:
            nameless[arch.name] = missing
    return tables, nameless


def kv_names(path: Path) -> dict[str, str]:
    """{(LLM_KV_X, "key")} from the LLM_KV_NAMES map in src/llama-arch.cpp."""
    src = path.read_text()
    m = re.search(r"LLM_KV_NAMES\s*=\s*\{(.*?)\n\};", src, re.S)
    if not m:
        raise SystemExit(f"FAIL: no LLM_KV_NAMES map in {path}")
    return dict(re.findall(r'\{\s*(LLM_KV_[A-Z0-9_]+)\s*,\s*"([^"]+)"\s*\}', m.group(1)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", help="llama.cpp reference checkout (default: see README)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    ref = resolve_reference(args.reference)
    if ref is None:
        print("SKIP: no llama.cpp reference checkout (tests/references/README.md)")
        return 77

    ref_mod = load_constants(ref / "gguf-py" / "gguf" / "constants.py", "_ref_constants")
    our_mod = load_constants(ROOT / "gguf-py" / "gguf" / "constants.py", "_our_constants")
    ref_tab, ref_nameless = tensor_tables(ref_mod)
    our_tab, our_nameless = tensor_tables(our_mod)

    failures: list[str] = []

    # 1. non-vacuous: a reference that failed to load would make every check below pass
    if len(ref_tab) < MIN_REFERENCE_ARCHS:
        failures.append(f"reference yielded only {len(ref_tab)} archs (< {MIN_REFERENCE_ARCHS}): wrong checkout?")

    # 2. no enum listed in an arch row may lack a name string, here or there
    for arch, enums in sorted(our_nameless.items()):
        failures.append(f"{arch}: {len(enums)} enums have no TENSOR_NAMES string (get_tensor_name_map raises KeyError): {enums}")
    for arch, enums in sorted(ref_nameless.items()):
        if arch in our_tab and enums:
            print(f"note: reference {arch} also lacks names for {enums}")

    # 3. every tensor the reference defines for an arch must still exist in our table
    for arch, names in sorted(ref_tab.items()):
        if arch not in our_tab:
            continue  # we simply do not carry that architecture
        lost = names - our_tab[arch]
        if lost:
            failures.append(f"{arch}: {len(lost)} tensors defined by the reference are missing: {sorted(lost)}")

    # 4. every KV key the reference reads must still be read under the same string
    ref_kv = kv_names(ref / "src" / "llama-arch.cpp")
    our_kv = kv_names(ROOT / "src" / "llama-arch.cpp")
    for key, name in sorted(ref_kv.items()):
        if key not in our_kv:
            failures.append(f"KV {key} ({name!r}) dropped")
        elif our_kv[key] != name:
            failures.append(f"KV {key} renamed: reference {name!r} -> ours {our_kv[key]!r}")

    # 5. report the extension set: archs only we carry still need a table of their own
    extension = sorted(set(our_tab) - set(ref_tab))
    for arch in extension:
        if not our_tab[arch]:
            failures.append(f"{arch}: extension arch with an empty tensor table")
    if not extension:
        failures.append("no extension archs found: this test is comparing the wrong pair of trees")

    if not args.quiet:
        print(f"reference: {ref} ({reference_stamp(ref)})")
        print(f"  archs={len(ref_tab)} kv_keys={len(ref_kv)}")
        print(f"vendored:  archs={len(our_tab)} kv_keys={len(our_kv)}")
        print(f"extension archs ({len(extension)}): {', '.join(extension)}")
        common = set(our_tab) & set(ref_tab)
        print(f"shared archs={len(common)}  with drift={sum(1 for a in common if ref_tab[a] - our_tab[a])}")

    if failures:
        print(f"\nFAIL: {len(failures)} drift(s)")
        for f in failures:
            print("  -", f)
        return 1
    print("\nPASS: KV keys and tensor tables match the reference")
    return 0


if __name__ == "__main__":
    sys.exit(main())
