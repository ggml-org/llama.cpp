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
#
# Converts a Looped-Qwen4 recurrent-depth sidecar (MLX serve format) into a GGUF adapter for qwen4exp.
#
# Attribution: this reads the sidecar format defined by Jason Titus' looped-qwen work (MIT licence):
#   https://github.com/jasontitus/loopedqwen-next (export: scripts/export_mlx_serve_loop.py; math:
#   src/looped_qwen_next/loop_math.py) and the adapter https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B.
# No code from that repository is copied here.
#
# Input : <dir>/loop_adapter_mlx.json + loop_adapter_mlx.safetensors   (e.g. mlx/default_t3)
# Output: a GGUF with general.type = "adapter", adapter.type = "loop", the loop geometry as KV and the 54 tensors.
#
# Only the v4 bundles are accepted (delta_rms_match true, s_hat_mode rms_match, mixer_source core_exit, no
# sushi_compat folding, no LoRA tensors): that is the configuration the reference forward and the published
# numbers use, and the one llama.cpp's qwen4exp loop implements.
#
# Tensors are stored F32 (BF16 -> F32 is exact). The low-rank matrices come transposed in the sidecar
# (`*_a_t` = A^T, `*_b_t` = B^T); they are written back as A and B so ggml_mul_mat(A, x) computes x @ A^T.
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf  # noqa: E402


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    raw = path.read_bytes()
    n = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + n])
    header.pop("__metadata__", None)
    base = 8 + n
    out: dict[str, np.ndarray] = {}
    for name, meta in header.items():
        lo, hi = meta["data_offsets"]
        buf = raw[base + lo: base + hi]
        if meta["dtype"] == "F32":
            arr = np.frombuffer(buf, dtype=np.float32)
        elif meta["dtype"] == "BF16":
            arr = (np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            raise ValueError(f"{name}: unsupported dtype {meta['dtype']}")
        out[name] = arr.reshape(meta["shape"]).copy()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sidecar_dir", type=Path, help="directory with loop_adapter_mlx.{json,safetensors}")
    ap.add_argument("--outfile", type=Path, required=True)
    args = ap.parse_args()

    cfg = json.loads((args.sidecar_dir / "loop_adapter_mlx.json").read_text())
    if cfg.get("format") != "mlx_serve_looped_qwen4_exp_v1":
        raise SystemExit(f"unsupported sidecar format {cfg.get('format')!r}")
    need = {"delta_rms_match": True, "s_hat_mode": "rms_match", "mixer_source": "core_exit", "sushi_compat": False}
    for k, v in need.items():
        if cfg.get(k) != v:
            raise SystemExit(f"only v4 bundles are supported: {k} is {cfg.get(k)!r}, need {v!r}")
    if int(cfg.get("coda_lora_layers", 0)) != 0:
        raise SystemExit("bundles with coda LoRA are not supported (expected strip_zero_loras)")

    t = read_safetensors(args.sidecar_dir / "loop_adapter_mlx.safetensors")
    if any(".a_t" in k or ".b_eff_t" in k for k in t):
        raise SystemExit("bundle carries LoRA tensors; only strip_zero_loras bundles are supported")

    T = int(cfg["num_passes"])
    hc = int(cfg["hc_count"])
    d = int(cfg["hidden_size"])
    mixers = [int(x) for x in cfg["mixer_layers"]]

    w = gguf.GGUFWriter(str(args.outfile), "qwen4exp")
    w.add_type(gguf.GGUFType.ADAPTER)
    w.add_string(gguf.Keys.Adapter.TYPE, "loop")
    w.add_string("general.name", "Looped-Qwen4-35B-A3B recurrent depth adapter")
    w.add_string("general.license", "mit")
    w.add_string("general.source.url", "https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B")
    w.add_string("loop.source_sha256", str(cfg.get("sha256", "")))
    w.add_uint32("loop.num_passes", T)
    w.add_uint32("loop.core_start", int(cfg["core_start"]))
    w.add_uint32("loop.core_end", int(cfg["core_end"]))
    w.add_uint32("loop.hc_count", hc)
    w.add_uint32("loop.hidden_size", d)
    w.add_array("loop.mixer_layers", mixers)
    w.add_float32("loop.cd_omega", float(cfg.get("loop_cd_omega", 0.0)))
    w.add_string("loop.cd_ref", str(cfg.get("loop_cd_ref", "first")))

    def put(name: str, arr: np.ndarray) -> None:
        w.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32))

    def check(name: str, shape: tuple[int, ...]) -> np.ndarray:
        a = t[name]
        if tuple(a.shape) != shape:
            raise SystemExit(f"{name}: shape {a.shape}, expected {shape}")
        return a

    sd = hc * d
    put("loop.entry.a", check("workspace_entry.entry_a_t", (2 * sd, 128)).T)  # -> [128, 2*sd]
    put("loop.entry.b", check("workspace_entry.entry_b_t", (128, sd)).T)      # -> [sd, 128]
    put("loop.entry.norm_s", check("workspace_entry.norm_s.weight", (hc, d)))
    put("loop.entry.norm_a", check("workspace_entry.norm_a.weight", (hc, d)))
    for p in range(1, T):
        put(f"loop.pass.{p}.entry.gs", check(f"pass.{p}.workspace_entry.gs_tanh", (hc, d)))
        put(f"loop.pass.{p}.entry.gm", check(f"pass.{p}.workspace_entry.gm_tanh", (hc, d)))
    for L in mixers:
        put(f"loop.mixer.{L}.a", check(f"mixer.{L}.mix_a_t", (sd, 128)).T)    # -> [128, sd]
        put(f"loop.mixer.{L}.b", check(f"mixer.{L}.mix_b_t", (128, sd)).T)    # -> [sd, 128]
        put(f"loop.mixer.{L}.norm", check(f"mixer.{L}.norm.weight", (hc, d)))
        for p in range(1, T):
            put(f"loop.pass.{p}.mixer.{L}.gamma", check(f"pass.{p}.mixer.{L}.gamma_tanh", (hc, d)))
            put(f"loop.pass.{p}.mixer.{L}.kappa", check(f"pass.{p}.mixer.{L}.one_plus_dkappa_tanh", (hc, d)))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {args.outfile}: T={T} core {cfg['core_start']}..{int(cfg['core_end']) - 1} mixers {mixers}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
