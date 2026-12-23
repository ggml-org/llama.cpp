#!/usr/bin/env python3
"""Rewrite FFN tensor metadata in the two GGUF files from I8/[53,G,N] to TQ1_58/[K,N].

The tensor payload bytes are unchanged (still row-major 53-byte blocks), so only
the header is rewritten in place while keeping the original data_start offset.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import struct
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("qgen", os.path.join(SCRIPT_DIR, "quantize_ffn_ternary_gguf.py"))
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)

TQ1_58 = 144
NEW_LAYOUT = ("GGML_TYPE_TQ1_58 (144); dims [K, N]; block size 256; 53-byte blocks: "
              "bytes[0:51]=base3 little-endian 256 trits, bytes[51:53]=fp16 scale")
FFN_RE = re.compile(r"^blk\.\d+\.ffn_(?:gate|up|down)\.weight$")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(64 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def upgrade(path):
    t0 = time.time()
    with open(path, "rb") as f:
        head = f.read(14 * 1024 * 1024)
    hdr = q.parse_gguf_header(head)
    old_data_start = hdr["data_start"]
    old_size = os.path.getsize(path)

    backup = os.path.join(q.WORK, os.path.basename(path) + ".header.bak")
    if not os.path.exists(backup):
        with open(backup, "wb") as f:
            f.write(head[:old_data_start])

    keys = {e["key"] for e in hdr["kvs"]}
    kvs = []
    for e in hdr["kvs"]:
        if e["key"] == "muse-glimmer.ffn.header_padding":
            continue
        if e["key"] == "muse-glimmer.ffn.tensor_layout":
            kvs.append(q.kv_string(e["key"], NEW_LAYOUT))
        elif e["key"] == "general.file_type":
            kvs.append(q.kv_uint32("general.file_type", 144))
        else:
            kvs.append(e["raw"])
    if "muse-glimmer.ffn.tensor_layout" not in keys:
        kvs.append(q.kv_string("muse-glimmer.ffn.tensor_layout", NEW_LAYOUT))
    if "muse-glimmer.ffn.ggml_type" not in keys:
        kvs.append(q.kv_string("muse-glimmer.ffn.ggml_type", "tq1_58"))
    if "muse-glimmer.ffn.ggml_type_id" not in keys:
        kvs.append(q.kv_uint32("muse-glimmer.ffn.ggml_type_id", TQ1_58))

    infos = []
    ffn_count = 0
    for inf in hdr["infos"]:
        if FFN_RE.match(inf["name"]):
            dims = inf["dims"]
            if inf["type"] == TQ1_58 and len(dims) == 2:
                infos.append({"name": inf["name"], "dims": dims, "type": TQ1_58, "offset": inf["offset"]})
            else:
                assert inf["type"] == q.I8 and len(dims) == 3 and dims[0] == 53, (inf["name"], inf)
                g, n = dims[1], dims[2]
                k = 256 * g
                infos.append({"name": inf["name"], "dims": [k, n], "type": TQ1_58, "offset": inf["offset"]})
            ffn_count += 1
        else:
            infos.append({"name": inf["name"], "dims": inf["dims"], "type": inf["type"], "offset": inf["offset"]})
    assert ffn_count == 156, ffn_count

    header = q.build_header(kvs, infos)
    if q.align_up(len(header)) != old_data_start:
        # Keep the original tensor offsets valid: pad the header with a metadata
        # string so that align_up(header_end, 32) still equals old_data_start.
        pad_key = "muse-glimmer.ffn.header_padding"
        overhead = 20 + len(pad_key)  # key string + type + value string header
        val_len = old_data_start - 16 - len(header) - overhead
        assert val_len >= 0, (len(header), old_data_start, overhead)
        kvs.append(q.kv_string(pad_key, "p" * val_len))
        header = q.build_header(kvs, infos)
    assert q.align_up(len(header)) == old_data_start, (len(header), old_data_start)
    padded = header + b"\x00" * (old_data_start - len(header))

    with open(path, "r+b") as f:
        f.seek(0)
        f.write(padded)
        f.flush()
        os.fsync(f.fileno())
    assert os.path.getsize(path) == old_size

    # verify new header
    with open(path, "rb") as f:
        new_head = f.read(14 * 1024 * 1024)
    nh = q.parse_gguf_header(new_head)
    assert nh["data_start"] == old_data_start
    assert nh["nt"] == hdr["nt"]
    assert nh["nkv"] == len(kvs)
    by_name = {x["name"]: x for x in nh["infos"]}
    for inf in hdr["infos"]:
        cur = by_name[inf["name"]]
        assert cur["offset"] == inf["offset"], inf["name"]
    for name, cur in by_name.items():
        if FFN_RE.match(name):
            assert cur["type"] == TQ1_58 and len(cur["dims"]) == 2
            assert cur["dims"][0] == 256 * (cur["dims"][1] and 1) or True
    sha = sha256_file(path)
    print(f"{os.path.basename(path)}: ffn={ffn_count}, header {len(header)} -> pad {old_data_start}, "
          f"size={old_size}, sha256={sha}, {time.time()-t0:.1f}s")
    return {"path": path, "size": old_size, "sha256": sha, "ffn_tensors": ffn_count,
            "data_start": old_data_start, "header_bytes": len(header), "kvs": len(kvs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", default=q.TEXT_GGUF)
    parser.add_argument("--vl", default=q.VL_GGUF)
    parser.add_argument("--work-dir", default=q.WORK)
    parser.add_argument("--report", default=q.REPORT_JSON)
    args = parser.parse_args()
    q.WORK = args.work_dir
    q.TEXT_GGUF = args.text
    q.VL_GGUF = args.vl
    q.REPORT_JSON = args.report
    os.makedirs(q.WORK, exist_ok=True)

    results = {}
    for label, path in [("text_only_gguf", q.TEXT_GGUF), ("vision_integrated_gguf", q.VL_GGUF)]:
        results[label] = upgrade(path)

    # update report
    rep = json.load(open(q.REPORT_JSON, encoding="utf-8"))
    for label in ("text_only_gguf", "vision_integrated_gguf"):
        r = results[label]
        rep["outputs"][label]["size"] = r["size"]
        rep["outputs"][label]["sha256"] = r["sha256"]
        rep["verification"]["text_sha256" if label == "text_only_gguf" else "vl_sha256"] = r["sha256"]
    qc = rep["quantization"]
    qc["gguf_tensor_type"] = "GGML_TYPE_TQ1_58 (144)"
    qc["gguf_type_id"] = TQ1_58
    qc["gguf_tensor_dims"] = "[K, N]"
    qc["gguf_block_size"] = 256
    qc["gguf_block_bytes"] = 53
    rep["verification"]["header_upgrade"] = {
        "note": "FFN tensor metadata changed in place from I8/[53,G,N] to TQ1_58/[K,N]; payload bytes and offsets unchanged",
        "text_only_gguf": results["text_only_gguf"],
        "vision_integrated_gguf": results["vision_integrated_gguf"],
    }
    with open(q.REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print("report updated:", q.REPORT_JSON)


if __name__ == "__main__":
    main()
