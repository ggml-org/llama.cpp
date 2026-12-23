#!/usr/bin/env python3
"""Create a hybrid GGUF from an existing ternary-FFN GGUF by keeping down_proj in Q4_1."""
import argparse
import importlib.util
import os
import struct
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
ROOT = os.environ.get("MUSE_SOURCE_DIR", os.path.join(PROJECT_DIR, "Muse-Glimmer-1.5-30B-INT4"))
SCRIPT = os.path.join(SCRIPT_DIR, "quantize_ffn_ternary_gguf.py")
spec = importlib.util.spec_from_file_location("qgen", SCRIPT)
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)


def copy_range(src_f, dst_f, src_off, dst_off, nbytes, buf=64 * 1024 * 1024):
    src_f.seek(src_off)
    dst_f.seek(dst_off)
    left = nbytes
    while left > 0:
        n = min(left, buf)
        b = src_f.read(n)
        if len(b) != n:
            raise RuntimeError("short read")
        dst_f.write(b)
        left -= n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--which", choices=["down", "gateup", "all"], default="down")
    ap.add_argument("--layers", default="0-51", help="inclusive layer range to convert")
    ap.add_argument("--source-dir", default=ROOT)
    args = ap.parse_args()
    l0, l1 = [int(x) for x in args.layers.split("-")]

    t0 = time.time()
    with open(args.src, "rb") as f:
        head = f.read(16 * 1024 * 1024)
    hdr = q.parse_gguf_header(head)
    old_start = hdr["data_start"]
    old_size = os.path.getsize(args.src)
    print(f"src {args.src}: tensors={hdr['nt']} data_start={old_start} size={old_size:,}")

    infos = []
    targets = []
    for inf in hdr["infos"]:
        n = dict(inf)
        name = n["name"]
        is_gateup = name.startswith("blk.") and (name.endswith(".ffn_gate.weight") or name.endswith(".ffn_up.weight"))
        is_down = name.startswith("blk.") and name.endswith(".ffn_down.weight")
        layer = int(name.split(".")[1]) if name.startswith("blk.") else -1
        in_range = l0 <= layer <= l1
        use = in_range and ((args.which == "all" and (is_gateup or is_down)) or (args.which == "gateup" and is_gateup) or (args.which == "down" and is_down))
        if use:
            assert n["type"] == q.TQ1_58, (n["name"], n["type"])
            n["type"] = q.Q4_1
            n["nbytes"] = q.nbytes_for(n["dims"], q.Q4_1)
            targets.append(n["name"])
        else:
            n["nbytes"] = q.nbytes_for(n["dims"], n["type"])
        infos.append(n)
    expect = {"down": 1, "gateup": 2, "all": 3}[args.which] * (l1 - l0 + 1)
    assert len(targets) == expect, len(targets)

    kv_raws = [e["raw"] for e in hdr["kvs"]]
    header = q.build_header(kv_raws, [
        {"name": n["name"], "dims": n["dims"], "type": n["type"], "offset": 0} for n in infos
    ])
    data_start = q.align_up(len(header))
    off = 0
    for n in infos:
        off = q.align_up(off)
        n["offset"] = off
        off += n["nbytes"]
    total = data_start + off
    print(f"out data_start={data_start} total={total:,} delta={total - old_size:+,}")

    header = q.build_header(kv_raws, [
        {"name": n["name"], "dims": n["dims"], "type": n["type"], "offset": n["offset"]} for n in infos
    ])
    assert len(header) == data_start - (data_start - len(header))

    shards = q.Shards(args.source_dir)
    with open(args.src, "rb") as sf, open(args.out, "wb") as df:
        df.write(header)
        if len(header) < data_start:
            df.write(b"\x00" * (data_start - len(header)))
        df.truncate(total)
        done = 0
        for old, new in zip(hdr["infos"], infos):
            dst_off = data_start + new["offset"]
            if new["name"] in targets:
                layer = int(new["name"].split(".")[1])
                mod = {"ffn_gate": "gate_proj", "ffn_up": "up_proj", "ffn_down": "down_proj"}[new["name"].split(".")[2]]
                prefix = f"model.language_model.layers.{layer}.mlp.{mod}"
                packed = shards.get(prefix + ".weight_packed", np.uint8)
                scale = shards.get(prefix + ".weight_scale", np.float16)
                offset = shards.get(prefix + ".weight_offset", np.float16)
                nrows = packed.shape[0]
                chunk = 512
                df.seek(dst_off)
                written = 0
                for r0 in range(0, nrows, chunk):
                    r1 = min(nrows, r0 + chunk)
                    out = q.q4_1_frac_chunk(packed[r0:r1], scale[r0:r1], offset[r0:r1])
                    df.write(out.tobytes())
                    written += out.nbytes
                assert written == new["nbytes"], (new["name"], written, new["nbytes"])
                done += 1
                if done % 8 == 0:
                    print(f"  converted {done}/{expect} {args.which} ({time.time()-t0:.1f}s)", flush=True)
            else:
                copy_range(sf, df, old_start + old["offset"], dst_off, new["nbytes"])
    shards.close()
    print(f"done in {time.time()-t0:.1f}s: {args.out}")


if __name__ == "__main__":
    main()
