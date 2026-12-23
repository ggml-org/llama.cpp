#!/usr/bin/env python3
"""Update Muse Glimmer TQ1_58 GGUF metadata without moving tensor data.

All replacement KV values are same-size or shorter, so data_start and every
tensor offset stay unchanged. The header region is rewritten and zero-padded.
"""
import argparse
import hashlib
import importlib.util
import os
import struct
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("qgen", os.path.join(SCRIPT_DIR, "quantize_ffn_ternary_gguf.py"))
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(64 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True)
    ap.add_argument("--variant", choices=["pure", "hybrid"], required=True)
    ap.add_argument("--description", default=None)
    args = ap.parse_args()

    t0 = time.time()
    old_size = os.path.getsize(args.path)
    with open(args.path, "rb") as f:
        head = f.read(16 * 1024 * 1024)
    hdr = q.parse_gguf_header(head)
    old_start = hdr["data_start"]

    if args.variant == "pure":
        ftype = 144
        replacements = {
            "general.file_type": q.kv_uint32("general.file_type", ftype),
            "muse-glimmer.ffn.quantization": q.kv_string("muse-glimmer.ffn.quantization", "ternary_base3_qat"),
        }
        default_desc = (
            "Muse Glimmer 1.5 30B text model. FFN MLP weights quantized to ternary {-1,0,1} "
            "(1.58-bit) packed base-3 with layer-wise scale QAT; other LLM weights are Q4_1."
        )
    else:
        ftype = 145
        replacements = {
            "general.file_type": q.kv_uint32("general.file_type", ftype),
            "muse-glimmer.ffn.quantization": q.kv_string("muse-glimmer.ffn.quantization", "gate_up_ternary_qat"),
            "muse-glimmer.ffn.quantized_modules": q.kv_string(
                "muse-glimmer.ffn.quantized_modules", "layers.*.mlp.{gate_proj,up_proj}"
            ),
            "muse-glimmer.ffn.module_count": q.kv_uint32("muse-glimmer.ffn.module_count", 104),
            "muse-glimmer.ffn.weight_count": q.kv_uint64("muse-glimmer.ffn.weight_count", 13822328832),
        }
        default_desc = (
            "Muse Glimmer 1.5 30B text model. FFN gate/up weights quantized to ternary {-1,0,1} "
            "(1.58-bit) with layer-wise scale QAT; down_proj and other LLM weights are Q4_1."
        )
    if args.description is not None:
        replacements["general.description"] = q.kv_string("general.description", args.description)
    elif "general.description" in {e["key"] for e in hdr["kvs"]}:
        old_len = len(hdr["kvs"][[e["key"] for e in hdr["kvs"]].index("general.description")]["raw"])
        cand = q.kv_string("general.description", default_desc)
        if len(cand) <= old_len:
            replacements["general.description"] = cand

    kvs = []
    for e in hdr["kvs"]:
        if e["key"] == "muse-glimmer.header_padding":
            continue
        kvs.append(replacements.get(e["key"], e["raw"]))
    header = q.build_header(kvs, hdr["infos"])
    new_start = q.align_up(len(header))
    if new_start > old_start:
        raise SystemExit(f"new header needs {new_start} > old data_start {old_start}; cannot patch in place")
    if new_start < old_start:
        # Keep data_start (and therefore all tensor offsets) unchanged by
        # extending the header with a padding string up to old_start.
        pad_key = "muse-glimmer.header_padding"
        overhead = 20 + len(pad_key)
        val_len = old_start - len(header) - overhead
        assert val_len >= 0, (len(header), old_start, overhead)
        kvs.append(q.kv_string(pad_key, "p" * val_len))
        header = q.build_header(kvs, hdr["infos"])
    assert q.align_up(len(header)) == old_start, (len(header), old_start)
    padded = header + b"\x00" * (old_start - len(header))
    with open(args.path, "r+b") as f:
        f.seek(0)
        f.write(padded)
        f.flush()
        os.fsync(f.fileno())
    assert os.path.getsize(args.path) == old_size

    with open(args.path, "rb") as f:
        new_head = f.read(16 * 1024 * 1024)
    nh = q.parse_gguf_header(new_head)
    assert nh["data_start"] == old_start
    assert nh["nt"] == hdr["nt"]
    assert [x["offset"] for x in nh["infos"]] == [x["offset"] for x in hdr["infos"]]
    assert [x["name"] for x in nh["infos"]] == [x["name"] for x in hdr["infos"]]
    sha = sha256_file(args.path)
    print(f"{os.path.basename(args.path)}: variant={args.variant} ftype={ftype} header={len(header)} "
          f"data_start={old_start} size={old_size} sha256={sha} {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
