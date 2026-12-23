#!/usr/bin/env python3
"""Losslessly repack TQ1_58 and TQ1_0 tensors in a GGUF file.

TQ1_58 and TQ1_0 both store 256 ternary weights plus one FP16 scale per block.
TQ1_58 uses a 51-byte little-endian base-3 integer followed by the scale (53
bytes). TQ1_0 uses 48 bytes of 5-trits/byte packing, 4 bytes of 4-trits/byte
packing, and the scale (54 bytes). Converting between them preserves every trit
and every FP16 scale bit exactly.

The default direction converts TQ1_58 tensors to TQ1_0 so that a published
Muse Glimmer 1.58-bit GGUF can run on llama.cpp builds that only know the
standard TQ1_0 type. Use --to tq1_58 for the reverse conversion.
"""

import argparse
import concurrent.futures
import importlib.util
import os
import struct
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("qgen", os.path.join(SCRIPT_DIR, "quantize_ffn_ternary_gguf.py"))
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)

TQ1_0 = 34
TQ1_58 = 144
FTYPE_TQ1_0 = 36
FTYPE_TQ1_58 = 144
FTYPE_TQ1_58_HYBRID = 145

TQ1_0_LAYOUT = ("GGML_TYPE_TQ1_0 (34); dims [K, N]; block size 256; 54-byte blocks: "
                "qs[48] 5 trits/byte + qh[4] 4 trits/byte + fp16 scale")
TQ1_58_LAYOUT = ("GGML_TYPE_TQ1_58 (144); dims [K, N]; block size 256; 53-byte blocks: "
                 "bytes[0:51]=base3 little-endian 256 trits, bytes[51:53]=fp16 scale")

POW3_5 = np.array([1, 3, 9, 27, 81], dtype=np.uint16)
POW3_4 = np.array([1, 3, 9, 27], dtype=np.uint16)

_GGUF_QUANT_SIZES = None


def log(msg):
    print(msg, flush=True)


def nbytes_for(dims, tt):
    global _GGUF_QUANT_SIZES
    numel = 1
    for d in dims:
        numel *= int(d)
    if tt == 0:  # F32
        return numel * 4
    if tt in (1, 30):  # F16, BF16
        return numel * 2
    if tt == 2:  # Q4_0
        assert numel % 32 == 0
        return numel // 32 * 18
    if tt == 3:  # Q4_1
        assert numel % 32 == 0
        return numel // 32 * 20
    if tt == 8:  # Q8_0
        assert numel % 32 == 0
        return numel // 32 * 34
    if tt == 24:  # I8
        return numel
    if tt == TQ1_0:
        assert numel % 256 == 0
        return numel // 256 * 54
    if tt == TQ1_58:
        assert numel % 256 == 0
        return numel // 256 * 53
    if _GGUF_QUANT_SIZES is None:
        try:
            gguf_py = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "..", "gguf-py"))
            if os.path.isdir(gguf_py) and gguf_py not in sys.path:
                sys.path.insert(0, gguf_py)
            from gguf.constants import GGML_QUANT_SIZES
            _GGUF_QUANT_SIZES = {int(k): v for k, v in GGML_QUANT_SIZES.items()}
        except Exception:
            _GGUF_QUANT_SIZES = {}
    sizes = _GGUF_QUANT_SIZES.get(int(tt))
    if sizes is not None:
        block_size, type_size = sizes
        if numel % block_size != 0:
            raise ValueError(f"tensor shape {dims} is not divisible by type {tt} block size {block_size}")
        return numel // block_size * type_size
    raise ValueError(f"unsupported tensor type {tt}")


def decode_tq1_58_blocks(blocks):
    codes = q.decode_base3(np.ascontiguousarray(blocks[:, :51]))
    return codes, np.ascontiguousarray(blocks[:, 51:53])


def encode_tq1_58_blocks(codes, d16):
    packed = q.encode_base3(np.ascontiguousarray(codes))
    out = np.empty((codes.shape[0], 53), dtype=np.uint8)
    out[:, :51] = packed
    out[:, 51:53] = d16
    return out


def decode_tq1_0_blocks(blocks):
    b = blocks.shape[0]
    qs0 = blocks[:, :32].astype(np.uint16)
    qs1 = blocks[:, 32:48].astype(np.uint16)
    qh = blocks[:, 48:52].astype(np.uint16)
    codes = np.empty((b, 256), dtype=np.uint8)
    for n in range(5):
        y0 = (qs0 * POW3_5[n]) & np.uint16(0xFF)
        codes[:, n * 32:(n + 1) * 32] = ((y0 * 3) >> 8).astype(np.uint8)
        y1 = (qs1 * POW3_5[n]) & np.uint16(0xFF)
        codes[:, 160 + n * 16:160 + (n + 1) * 16] = ((y1 * 3) >> 8).astype(np.uint8)
    for n in range(4):
        y2 = (qh * POW3_4[n]) & np.uint16(0xFF)
        codes[:, 240 + n * 4:240 + (n + 1) * 4] = ((y2 * 3) >> 8).astype(np.uint8)
    return codes, np.ascontiguousarray(blocks[:, 52:54])


def encode_tq1_0_blocks(codes, d16):
    b = codes.shape[0]
    c = codes.astype(np.uint16)
    out = np.empty((b, 54), dtype=np.uint8)
    acc = np.zeros((b, 32), dtype=np.uint16)
    for n in range(5):
        acc = acc * 3 + c[:, n * 32:(n + 1) * 32]
    out[:, :32] = ((acc * 256 + 242) // 243).astype(np.uint8)
    acc = np.zeros((b, 16), dtype=np.uint16)
    for n in range(5):
        acc = acc * 3 + c[:, 160 + n * 16:160 + (n + 1) * 16]
    out[:, 32:48] = ((acc * 256 + 242) // 243).astype(np.uint8)
    acc = np.zeros((b, 4), dtype=np.uint16)
    for m in range(4):
        acc = acc * 3 + c[:, 240 + m * 4:240 + (m + 1) * 4]
    acc = acc * 3
    out[:, 48:52] = ((acc * 256 + 242) // 243).astype(np.uint8)
    out[:, 52:54] = d16
    return out


def convert_blocks(blocks, src_type, dst_type, verify=True):
    if src_type == TQ1_58 and dst_type == TQ1_0:
        codes, d16 = decode_tq1_58_blocks(blocks)
        out = encode_tq1_0_blocks(codes, d16)
        if verify:
            back_codes, back_d16 = decode_tq1_0_blocks(out)
            if not np.array_equal(back_codes, codes) or not np.array_equal(back_d16, d16):
                raise RuntimeError("TQ1_58 -> TQ1_0 verification failed")
        return out
    if src_type == TQ1_0 and dst_type == TQ1_58:
        codes, d16 = decode_tq1_0_blocks(blocks)
        out = encode_tq1_58_blocks(codes, d16)
        if verify:
            back_codes, back_d16 = decode_tq1_58_blocks(out)
            if not np.array_equal(back_codes, codes) or not np.array_equal(back_d16, d16):
                raise RuntimeError("TQ1_0 -> TQ1_58 verification failed")
        return out
    raise ValueError(f"unsupported conversion {src_type} -> {dst_type}")


def kv_scalar(kv, fmt):
    off = kv["value_start"] - kv["start"]
    return struct.unpack_from(fmt, kv["raw"], off)[0]


def read_header(path):
    size = os.path.getsize(path)
    for want in (16 << 20, 64 << 20, 256 << 20):
        with open(path, "rb") as f:
            head = f.read(min(want, size))
        hdr = q.parse_gguf_header(head)
        if hdr["header_end"] <= len(head):
            return hdr
    raise RuntimeError("GGUF header is larger than 256 MiB")


_worker_fi = None
_worker_fo = None


def _init_worker(src, dst):
    global _worker_fi, _worker_fo
    _worker_fi = open(src, "rb")
    _worker_fo = open(dst, "r+b")


def _process_tensor(task):
    name, old_off, new_off, dims, tt, new_tt, verify = task
    fi = _worker_fi
    fo = _worker_fo
    n_old = nbytes_for(dims, tt)
    n_new = nbytes_for(dims, new_tt)
    fo.seek(new_off)
    if tt == new_tt:
        fi.seek(old_off)
        left = n_old
        while left > 0:
            buf = fi.read(min(16 << 20, left))
            if not buf:
                raise EOFError(f"unexpected EOF in {name}")
            fo.write(buf)
            left -= len(buf)
        return name, tt, new_tt
    src_bs = 53 if tt == TQ1_58 else 54
    dst_bs = 54 if tt == TQ1_58 else 53
    n_blocks = n_old // src_bs
    assert n_blocks * src_bs == n_old and n_blocks * dst_bs == n_new
    fi.seek(old_off)
    done = 0
    while done < n_blocks:
        nb = min(65536, n_blocks - done)
        raw = fi.read(nb * src_bs)
        if len(raw) != nb * src_bs:
            raise EOFError(f"unexpected EOF in {name}")
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(nb, src_bs)
        out = convert_blocks(blocks, tt, new_tt, verify=verify)
        fo.write(out.tobytes())
        done += nb
    return name, tt, new_tt


def convert(src, dst, to_type, file_type="auto", verify=True, dry_run=False, jobs=1):
    t0 = time.time()
    hdr = read_header(src)
    if hdr["version"] != 3:
        raise ValueError(f"unsupported GGUF version {hdr['version']}")

    alignment = 32
    old_ftype = None
    for kv in hdr["kvs"]:
        if kv["key"] == "general.alignment":
            alignment = kv_scalar(kv, "<I")
        elif kv["key"] == "general.file_type":
            old_ftype = kv_scalar(kv, "<I")
    if alignment <= 0 or alignment & (alignment - 1):
        raise ValueError(f"invalid GGUF alignment {alignment}")

    src_type = TQ1_58 if to_type == "tq1_0" else TQ1_0
    dst_type = TQ1_0 if to_type == "tq1_0" else TQ1_58
    if file_type == "auto":
        new_ftype = FTYPE_TQ1_0 if to_type == "tq1_0" else FTYPE_TQ1_58
    elif file_type == "keep":
        new_ftype = old_ftype
    else:
        new_ftype = {
            "tq1_0": FTYPE_TQ1_0,
            "tq1_58": FTYPE_TQ1_58,
            "tq1_58_hybrid": FTYPE_TQ1_58_HYBRID,
        }[file_type]

    layout = TQ1_0_LAYOUT if to_type == "tq1_0" else TQ1_58_LAYOUT
    type_name = "tq1_0" if to_type == "tq1_0" else "tq1_58"
    kvs = []
    for kv in hdr["kvs"]:
        if kv["key"] == "general.file_type":
            kvs.append(q.kv_uint32("general.file_type", new_ftype))
        elif kv["key"] == "muse-glimmer.ffn.ggml_type":
            kvs.append(q.kv_string(kv["key"], type_name))
        elif kv["key"] == "muse-glimmer.ffn.ggml_type_id":
            kvs.append(q.kv_uint32(kv["key"], dst_type))
        elif kv["key"] == "muse-glimmer.ffn.tensor_layout":
            kvs.append(q.kv_string(kv["key"], layout))
        else:
            kvs.append(kv["raw"])

    infos = []
    cur = 0
    converted = 0
    old_bytes = 0
    new_bytes = 0
    old_data_start = q.align_up(hdr["header_end"], alignment)
    for inf in hdr["infos"]:
        tt = inf["type"]
        new_tt = dst_type if tt == src_type else tt
        dims = list(inf["dims"])
        if new_tt != tt:
            if len(dims) != 2 or dims[0] % 256 != 0:
                raise ValueError(f"tensor {inf['name']} has non-TQ1 logical dims {dims}")
            converted += 1
        old_n = nbytes_for(dims, tt)
        new_n = nbytes_for(dims, new_tt)
        old_bytes += old_n
        new_bytes += new_n
        off = q.align_up(cur, alignment)
        infos.append({"name": inf["name"], "dims": dims, "type": new_tt, "offset": off, "old_offset": inf["offset"], "old_type": tt})
        cur = off + new_n
    if converted == 0:
        raise ValueError(f"no tensors of type {src_type} found in {src}")

    header = q.build_header(kvs, infos)
    data_start = q.align_up(len(header), alignment)
    total_size = data_start + cur
    log(f"{os.path.basename(src)}: {converted} tensors {src_type} -> {dst_type}, "
        f"file_type {old_ftype} -> {new_ftype}, {old_bytes:,} -> {new_bytes:,} bytes (+{new_bytes - old_bytes:,}), "
        f"output {total_size:,} bytes")
    if dry_run:
        return
    if os.path.exists(dst) and os.path.getsize(dst) != 0:
        raise FileExistsError(f"output already exists: {dst}")

    with open(dst, "wb") as fo:
        fo.write(header)
        fo.write(b"\x00" * (data_start - len(header)))
        fo.truncate(total_size)

    tasks = [
        (inf["name"], old_data_start + inf["old_offset"], data_start + inf["offset"],
         inf["dims"], inf["old_type"], inf["type"], verify)
        for inf in infos
    ]
    if jobs > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=jobs, initializer=_init_worker, initargs=(src, dst)) as ex:
            for idx, (name, tt, new_tt) in enumerate(ex.map(_process_tensor, tasks, chunksize=1)):
                if idx % 100 == 0 or idx + 1 == len(tasks):
                    log(f"  [{idx + 1}/{len(tasks)}] {name} ({tt} -> {new_tt})")
    else:
        _init_worker(src, dst)
        try:
            for idx, task in enumerate(tasks):
                name, tt, new_tt = _process_tensor(task)
                if idx % 100 == 0 or idx + 1 == len(tasks):
                    log(f"  [{idx + 1}/{len(tasks)}] {name} ({tt} -> {new_tt})")
        finally:
            _worker_fi.close()
            _worker_fo.close()
    with open(dst, "r+b") as fo:
        fo.flush()
        os.fsync(fo.fileno())

    out_size = os.path.getsize(dst)
    if out_size != total_size:
        raise RuntimeError(f"output size mismatch: {out_size} != {total_size}")
    log(f"done in {time.time() - t0:.1f}s: {dst}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", required=True, help="input GGUF")
    parser.add_argument("--dst", required=True, help="output GGUF")
    parser.add_argument("--to", choices=("tq1_0", "tq1_58"), default="tq1_0",
                        help="target layout (default: tq1_0 for upstream llama.cpp compatibility)")
    parser.add_argument("--file-type", choices=("auto", "keep", "tq1_0", "tq1_58", "tq1_58_hybrid"), default="auto",
                        help="general.file_type metadata in the output (default: auto)")
    parser.add_argument("--no-verify", action="store_true", help="skip per-chunk trit/scale round-trip verification")
    parser.add_argument("--dry-run", action="store_true", help="print the repack plan without writing")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1),
                        help="parallel tensor conversion workers (default: min(8, CPU count))")
    args = parser.parse_args()
    convert(args.src, args.dst, args.to, args.file_type, verify=not args.no_verify, dry_run=args.dry_run,
            jobs=max(1, args.jobs))


if __name__ == "__main__":
    main()
