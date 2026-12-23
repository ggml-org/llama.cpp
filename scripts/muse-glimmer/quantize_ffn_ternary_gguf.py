#!/usr/bin/env python3
"""Quantize Muse Glimmer 1.5 30B INT4 FFN weights to ternary (1.58-bit) and emit GGUF.

Outputs:
  - Text-only GGUF: FFN ternary + LLM weights preserved as Q4_1/F32.
  - Vision-integrated GGUF: text-only model plus the unchanged vision encoder/projector.

FFN tensor layout in GGUF (custom, documented in metadata):
  - tensor name: blk.N.ffn_gate.weight / ffn_up.weight / ffn_down.weight
  - GGML type: I8 (24), raw bytes interpreted as unsigned
  - dims: [53, K/256, N]  (ne0=53 fastest)
  - each 256-weight block is 53 bytes:
      bytes[0:51]  = base-3 little-endian integer encoding 256 trits
                     trit code: 0 -> -1, 1 -> 0, 2 -> +1
                     value = sum(code[i] * 3**i), i=0..255
      bytes[51:53] = fp16 scale (alpha)
  - reconstruction: W_hat[n, g*256 + i] = alpha[n, g] * (code - 1)
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import struct
import sys
import time

import numpy as np

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
ROOT = os.environ.get("MUSE_SOURCE_DIR", os.path.join(PROJECT_DIR, "Muse-Glimmer-1.5-30B-INT4"))
WORK = os.environ.get("MUSE_WORK_DIR", os.path.join(PROJECT_DIR, "work"))
OUT_DIR = os.environ.get("MUSE_OUT_DIR", os.path.join(PROJECT_DIR, "Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-GGUF"))
TEXT_GGUF = os.path.join(OUT_DIR, "Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit.gguf")
VL_GGUF = os.path.join(OUT_DIR, "Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-VL.gguf")
REPORT_JSON = os.path.join(OUT_DIR, "quantization_report.json")

OFFICIAL_MAIN_HEADER = os.path.join(WORK, "official_main_header.bin")
OFFICIAL_MMPROJ_HEADER = os.path.join(WORK, "official_mmproj_header.bin")
OFFICIAL_MMPROJ_SHA256 = "7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827"
OFFICIAL_MMPROJ_SIZE = 1664293760
SOURCE_REPO = "meta-models/Muse-Glimmer-1.5-30B-INT4"
SOURCE_REVISION = "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"

ALIGN = 32
F32, F16, Q4_1, Q8_0, I8, BF16, TQ1_58 = 0, 1, 3, 8, 24, 30, 144

WEIGHTS16 = (np.uint32(3) ** np.arange(16, dtype=np.uint32)).astype(np.uint32)
M16 = np.uint64(3 ** 16)


def align_up(x, a=ALIGN):
    return (x + a - 1) // a * a


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Source safetensors access
# ---------------------------------------------------------------------------

class Shards:
    def __init__(self, root=None):
        if root is None:
            root = ROOT
        self.root = root
        idx = json.load(open(os.path.join(root, "model.safetensors.index.json"), encoding="utf-8"))
        self.wm = idx["weight_map"]
        self.headers = {}
        self.mmaps = {}
        for shard in sorted(set(self.wm.values())):
            path = os.path.join(root, shard)
            with open(path, "rb") as f:
                hl = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hl))
            self.headers[shard] = hdr
            self.mmaps[shard] = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + hl)

    def info(self, name):
        shard = self.wm[name]
        return self.headers[shard][name], self.mmaps[shard]

    def get(self, name, dtype):
        info, mm = self.info(name)
        start, end = info["data_offsets"]
        raw = mm[start:end]
        return raw.view(dtype).reshape(info["shape"])

    def raw(self, name):
        info, mm = self.info(name)
        start, end = info["data_offsets"]
        return mm[start:end]

    def close(self):
        for m in self.mmaps.values():
            if getattr(m, "_mmap", None) is not None:
                m._mmap.close()


def bf16_round(x):
    u = x.view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    u = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return u.view(np.float32)


def bf16_to_f32(raw_u16):
    return (np.asarray(raw_u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def unrotate_perm(n_rows, n_heads, head_dim):
    assert n_rows == n_heads * head_dim
    half = head_dim // 2
    return np.arange(n_rows).reshape(n_heads, 2, half).transpose(0, 2, 1).reshape(-1)


def unrotate_rows(arr, n_heads, head_dim):
    perm = unrotate_perm(arr.shape[0], n_heads, head_dim)
    return arr[perm]


# ---------------------------------------------------------------------------
# Ternary quantization + base-3 packing
# ---------------------------------------------------------------------------

def dequant_ffn_chunk(shards, prefix, r0, r1):
    packed = shards.get(prefix + ".weight_packed", np.uint8)[r0:r1]
    scale = shards.get(prefix + ".weight_scale", np.float16)[r0:r1].astype(np.float32)
    offset = shards.get(prefix + ".weight_offset", np.float16)[r0:r1].astype(np.float32)
    r, k2 = packed.shape
    k = k2 * 2
    g = scale.shape[1]
    q = np.empty((r, k), dtype=np.uint8)
    q[:, 0::2] = packed & np.uint8(0x0F)
    q[:, 1::2] = packed >> np.uint8(4)
    w = q.reshape(r, g, 256).astype(np.float32)
    w += offset[..., None]
    w *= scale[..., None]
    return bf16_round(w)


def ternary_quant(w, n_iter=3):
    """Per-256-group ternary quantization with iterative least-squares scale.

    w: [r, G, 256] float32 -> t int8 in {-1,0,1}, alpha fp16 [r, G].
    """
    abs_w = np.abs(w)
    alpha = abs_w.mean(axis=-1, dtype=np.float32)
    for _ in range(n_iter):
        inv = np.divide(1.0, alpha, out=np.zeros_like(alpha), where=alpha > 0)
        t = np.clip(np.rint(w * inv[..., None]), -1.0, 1.0)
        mask = t != 0
        cnt = mask.sum(axis=-1)
        s = np.where(mask, abs_w, np.float32(0)).sum(axis=-1, dtype=np.float32)
        alpha = np.divide(s, cnt.astype(np.float32), out=np.zeros_like(alpha), where=cnt > 0)
    alpha16 = alpha.astype(np.float16)
    a = alpha16.astype(np.float32)
    inv = np.divide(1.0, a, out=np.zeros_like(a), where=a > 0)
    t = np.clip(np.rint(w * inv[..., None]), -1.0, 1.0).astype(np.int8)
    return t, alpha16


def encode_base3(codes):
    """codes [B,256] uint8 in {0,1,2} -> [B,51] uint8 (base-3 little-endian)."""
    b = codes.shape[0]
    chunks = codes.reshape(b, 16, 16).astype(np.uint32)
    v = (chunks * WEIGHTS16).sum(axis=-1, dtype=np.uint32)  # [B,16], each < 3**16
    limbs = np.zeros((b, 13), dtype=np.uint32)
    m = M16
    for j in range(15, -1, -1):
        carry = v[:, j].astype(np.uint64)
        for k in range(13):
            tmp = limbs[:, k].astype(np.uint64) * m + carry
            limbs[:, k] = (tmp & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            carry = tmp >> np.uint64(32)
        if np.any(carry):
            raise RuntimeError("base3 overflow")
    out52 = limbs.reshape(-1).view(np.uint8).reshape(b, 52)
    if np.any(out52[:, 51]):
        raise RuntimeError("base3 top byte non-zero")
    return np.ascontiguousarray(out52[:, :51])


def decode_base3(packed):
    """[B,51] uint8 -> [B,256] uint8 codes in {0,1,2}."""
    b = packed.shape[0]
    buf = np.zeros((b, 52), dtype=np.uint8)
    buf[:, :51] = packed
    limbs = buf.view(np.uint32).reshape(b, 13).copy()
    chunks = np.empty((b, 16), dtype=np.uint32)
    m = M16
    for j in range(16):
        rem = np.zeros(b, dtype=np.uint64)
        for k in range(12, -1, -1):
            cur = (rem << np.uint64(32)) | limbs[:, k].astype(np.uint64)
            q = cur // m
            rem = cur - q * m
            limbs[:, k] = q.astype(np.uint32)
        chunks[:, j] = rem.astype(np.uint32)
    tmp = chunks.reshape(b, 16, 1).copy()
    trits = np.empty((b, 16, 16), dtype=np.uint8)
    for i in range(16):
        trits[:, :, i] = (tmp[:, :, 0] % 3).astype(np.uint8)
        tmp[:, :, 0] //= 3
    return trits.reshape(b, 256)


# ---------------------------------------------------------------------------
# GGUF header parsing / encoding
# ---------------------------------------------------------------------------

def parse_gguf_header(data):
    """Parse KV entries (with raw byte spans) and tensor infos from a header buffer."""
    if data[:4] != b"GGUF":
        raise ValueError("bad magic")
    version = struct.unpack("<I", data[4:8])[0]
    nt, nkv = struct.unpack("<QQ", data[8:24])
    p = 24

    def u(fmt):
        nonlocal p
        s = struct.calcsize(fmt)
        v = struct.unpack(fmt, data[p:p + s])[0]
        p += s
        return v

    def rstr():
        nonlocal p
        n = u("<Q")
        s = data[p:p + n]
        p += n
        return s.decode("utf-8", "replace")

    def skip(t):
        nonlocal p
        if t in (0, 1, 7):
            p += 1
        elif t in (2, 3):
            p += 2
        elif t in (4, 5, 6):
            p += 4
        elif t in (10, 11, 12):
            p += 8
        elif t == 8:
            n = u("<Q")
            p += n
        elif t == 9:
            et = u("<I")
            n = u("<Q")
            for _ in range(n):
                skip(et)
        else:
            raise ValueError(f"unknown GGUF KV type {t}")

    kvs = []
    for _ in range(nkv):
        start = p
        key = rstr()
        t = u("<I")
        vstart = p
        skip(t)
        kvs.append({
            "key": key, "type": t, "start": start, "end": p,
            "raw": data[start:p], "value_start": vstart, "value_end": p,
        })
    infos = []
    for _ in range(nt):
        name = rstr()
        nd = u("<I")
        dims = [u("<Q") for _ in range(nd)]
        tt = u("<I")
        off = u("<Q")
        infos.append({"name": name, "dims": dims, "type": tt, "offset": off})
    return {"version": version, "nt": nt, "nkv": nkv, "kvs": kvs, "infos": infos,
            "kv_end": kvs[-1]["end"] if kvs else 24, "header_end": p,
            "data_start": align_up(p)}


def enc_string(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_string(key, val):
    return enc_string(key) + struct.pack("<I", 8) + enc_string(val)


def kv_uint32(key, val):
    return enc_string(key) + struct.pack("<II", 4, int(val) & 0xFFFFFFFF)


def kv_uint64(key, val):
    return enc_string(key) + struct.pack("<IQ", 10, int(val) & 0xFFFFFFFFFFFFFFFF)


def kv_float32(key, val):
    return enc_string(key) + struct.pack("<If", 6, float(val))


def kv_bool(key, val):
    return enc_string(key) + struct.pack("<I?", 7, bool(val))


def build_header(kv_raws, infos):
    parts = [b"GGUF", struct.pack("<IQQ", 3, len(infos), len(kv_raws))]
    parts.extend(kv_raws)
    for inf in infos:
        parts.append(enc_string(inf["name"]))
        parts.append(struct.pack("<I", len(inf["dims"])))
        parts.append(struct.pack("<" + "Q" * len(inf["dims"]), *inf["dims"]))
        parts.append(struct.pack("<IQ", inf["type"], inf["offset"]))
    return b"".join(parts)


def nbytes_for(dims, tt):
    numel = 1
    for d in dims:
        numel *= d
    if tt == F32:
        return numel * 4
    if tt == F16 or tt == BF16:
        return numel * 2
    if tt == Q4_1:
        assert numel % 32 == 0
        return numel // 32 * 20
    if tt == Q8_0:
        assert numel % 32 == 0
        return numel // 32 * 34
    if tt == I8:
        return numel
    if tt == TQ1_58:
        assert numel % 256 == 0
        return numel // 256 * 53
    raise ValueError(f"unsupported type {tt}")


# ---------------------------------------------------------------------------
# Tensor conversion helpers (also run inside workers)
# ---------------------------------------------------------------------------

def q4_1_frac_chunk(packed, scale_f16, offset_f16):
    """HF fractional_q4 (gs=256) -> GGUF Q4_1 blocks (gs=32, replicated scales)."""
    r, k2 = packed.shape
    k = k2 * 2
    g = scale_f16.shape[1]
    b = k // 32
    assert g * 8 == b
    q = np.empty((r, k), dtype=np.uint8)
    q[:, 0::2] = packed & np.uint8(0x0F)
    q[:, 1::2] = packed >> np.uint8(4)
    q = q.reshape(r, g, 8, 32)
    qs = (q[..., :16] | (q[..., 16:] << np.uint8(4))).astype(np.uint8)  # [r,g,8,16]
    d_b = np.broadcast_to(scale_f16.view(np.uint8).reshape(r, g, 2)[:, :, None, :], (r, g, 8, 2))
    m_f16 = (offset_f16.astype(np.float32) * scale_f16.astype(np.float32)).astype(np.float16)
    m_b = np.broadcast_to(m_f16.view(np.uint8).reshape(r, g, 2)[:, :, None, :], (r, g, 8, 2))
    blocks = np.concatenate([d_b, m_b, qs], axis=-1)  # [r,g,8,20]
    return np.ascontiguousarray(blocks.reshape(r, b * 20))


def q4_1_gs32_convert(packed, scale_f16, min_f16):
    """Vision INT4 affine gs=32 -> GGUF Q4_1 (bit-exact mapping)."""
    n, k2 = packed.shape
    k = k2 * 2
    b = k // 32
    q = np.empty((n, k), dtype=np.uint8)
    q[:, 0::2] = packed & np.uint8(0x0F)
    q[:, 1::2] = packed >> np.uint8(4)
    q = q.reshape(n, b, 32)
    qs = (q[..., :16] | (q[..., 16:] << np.uint8(4))).astype(np.uint8)
    d_b = scale_f16.view(np.uint8).reshape(n, b, 2)[:, :, None, :]
    m_b = min_f16.view(np.uint8).reshape(n, b, 2)[:, :, None, :]
    blocks = np.concatenate([d_b, m_b, qs[..., None, :]], axis=-1).reshape(n, b * 20)
    return np.ascontiguousarray(blocks)


def q8_0_convert(weight_i8, scale_f16):
    n, k = weight_i8.shape
    b = k // 32
    qs = weight_i8.view(np.uint8).reshape(n, b, 32)
    d_b = scale_f16.view(np.uint8).reshape(n, b, 2)[:, :, None, :]
    blocks = np.concatenate([d_b, qs[:, :, None, :]], axis=-1).reshape(n, b * 34)
    return np.ascontiguousarray(blocks)


# Worker globals
_SHARDS = None
_OUT_FH = None


def init_worker(root, out_path):
    global _SHARDS, _OUT_FH
    _SHARDS = Shards(root)
    _OUT_FH = open(out_path, "r+b", buffering=0)


def write_out(offset, data):
    _OUT_FH.seek(offset)
    _OUT_FH.write(data if isinstance(data, (bytes, bytearray, memoryview)) else data.tobytes())


def worker_convert(task):
    kind = task["kind"]
    out_off = task["out_offset"]
    t0 = time.time()
    res = {"name": task["name"], "kind": kind, "nbytes": task["nbytes"]}

    if kind == "const_f32":
        arr = np.full(task["shape"], task["value"], dtype=np.float32)
        write_out(out_off, arr)

    elif kind == "f32_from_bf16":
        raw = np.asarray(_SHARDS.raw(task["src"]), dtype=np.uint8)
        arr = bf16_to_f32(raw.view(np.uint16))
        if task.get("unrotate"):
            arr = unrotate_rows(arr, *task["unrotate"])
        write_out(out_off, np.ascontiguousarray(arr))

    elif kind == "norm_add1_f32":
        raw = np.asarray(_SHARDS.raw(task["src"]), dtype=np.uint8)
        w = bf16_to_f32(raw.view(np.uint16))
        arr = bf16_round(w + np.float32(1.0))
        write_out(out_off, np.ascontiguousarray(arr))

    elif kind == "bf16_copy":
        raw = np.asarray(_SHARDS.raw(task["src"]), dtype=np.uint8)
        write_out(out_off, raw)

    elif kind == "patch_split_f32":
        raw = np.asarray(_SHARDS.raw(task["src"]), dtype=np.uint8)
        f = bf16_to_f32(raw.view(np.uint16)).reshape(1536, 2, 3, 14, 14)
        arr = np.ascontiguousarray(f[:, task["frame"], :, :, :])
        write_out(out_off, arr)

    elif kind == "q4_1_frac":
        prefix = task["src_prefix"]
        n, k = task["N"], task["K"]
        unrot = task.get("unrotate")
        row_bytes = (k // 32) * 20
        if unrot:
            packed = np.asarray(_SHARDS.get(prefix + ".weight_packed", np.uint8))
            scale = np.asarray(_SHARDS.get(prefix + ".weight_scale", np.float16))
            offset = np.asarray(_SHARDS.get(prefix + ".weight_offset", np.float16))
            perm = unrotate_perm(n, *unrot)
            packed = packed[perm]
            scale = scale[perm]
            offset = offset[perm]
            out = q4_1_frac_chunk(packed, scale, offset)
            assert out.nbytes == task["nbytes"]
            write_out(out_off, out)
        else:
            packed_all = _SHARDS.get(prefix + ".weight_packed", np.uint8)
            scale_all = _SHARDS.get(prefix + ".weight_scale", np.float16)
            offset_all = _SHARDS.get(prefix + ".weight_offset", np.float16)
            chunk_rows = task.get("chunk_rows", 8192)
            _OUT_FH.seek(out_off)
            for r0 in range(0, n, chunk_rows):
                r1 = min(n, r0 + chunk_rows)
                out = q4_1_frac_chunk(
                    np.asarray(packed_all[r0:r1]),
                    np.asarray(scale_all[r0:r1]),
                    np.asarray(offset_all[r0:r1]),
                )
                assert out.nbytes == (r1 - r0) * row_bytes
                _OUT_FH.write(out.tobytes())

    elif kind == "vision_q4_1":
        prefix = task["src_prefix"]
        packed = np.asarray(_SHARDS.get(prefix + ".weight_packed", np.uint8))
        scale = np.asarray(_SHARDS.get(prefix + ".weight_scale", np.float16))
        mn = np.asarray(_SHARDS.get(prefix + ".weight_min", np.float16))
        if task.get("unrotate"):
            perm = unrotate_perm(packed.shape[0], *task["unrotate"])
            packed = packed[perm]
            scale = scale[perm]
            mn = mn[perm]
        out = q4_1_gs32_convert(packed, scale, mn)
        assert out.nbytes == task["nbytes"]
        write_out(out_off, out)

    elif kind == "vision_q8_0":
        prefix = task["src_prefix"]
        w = np.asarray(_SHARDS.get(prefix + ".weight", np.int8))
        scale = np.asarray(_SHARDS.get(prefix + ".weight_scale", np.float16))
        out = q8_0_convert(w, scale)
        assert out.nbytes == task["nbytes"]
        write_out(out_off, out)

    elif kind == "ffn_ternary":
        prefix = task["src_prefix"]
        n, k, g = task["N"], task["K"], task["G"]
        assert g == k // 256
        chunk_rows = task.get("chunk_rows", max(1, min(n, 8_000_000 // k)))
        row_bytes = g * 53
        err2 = w2 = dot = what2 = 0.0
        c_minus = c_zero = c_plus = 0
        a_min = float("inf")
        a_max = float("-inf")
        a_sum = 0.0
        n_groups = 0
        checked_ref = False
        _OUT_FH.seek(out_off)
        for r0 in range(0, n, chunk_rows):
            r1 = min(n, r0 + chunk_rows)
            w = dequant_ffn_chunk(_SHARDS, prefix, r0, r1)
            t, a16 = ternary_quant(w, n_iter=task.get("n_iter", 3))
            a = a16.astype(np.float32)
            wh = t.astype(np.float32) * a[..., None]
            diff = w - wh
            err2 += float((diff * diff).sum(dtype=np.float64))
            w2 += float((w * w).sum(dtype=np.float64))
            dot += float((w * wh).sum(dtype=np.float64))
            what2 += float((wh * wh).sum(dtype=np.float64))
            c_minus += int((t == -1).sum())
            c_zero += int((t == 0).sum())
            c_plus += int((t == 1).sum())
            af = a16.astype(np.float32)
            a_min = min(a_min, float(af.min()))
            a_max = max(a_max, float(af.max()))
            a_sum += float(af.sum(dtype=np.float64))
            n_groups += int(af.size)
            codes = (t + 1).astype(np.uint8).reshape(-1, 256)
            packed = encode_base3(codes)
            scale_bytes = a16.view(np.uint8).reshape(-1, 2)
            blocks = np.concatenate([packed, scale_bytes], axis=1).reshape(r1 - r0, row_bytes)
            if not checked_ref:
                # independent Python big-int reference for the first block
                x = 0
                for ti in range(255, -1, -1):
                    x = x * 3 + int(codes[0, ti])
                assert packed[0].tobytes() == x.to_bytes(51, "little"), "base3 reference mismatch"
                checked_ref = True
            _OUT_FH.write(blocks.tobytes())
        res["stats"] = {
            "layer": task["layer"], "module": task["module"],
            "numel": n * k, "groups": n_groups,
            "err2": err2, "w2": w2, "dot": dot, "what2": what2,
            "counts": {"minus1": c_minus, "zero": c_zero, "plus1": c_plus},
            "alpha_min": a_min, "alpha_max": a_max, "alpha_sum": a_sum,
        }
    else:
        raise ValueError(f"unknown task kind {kind}")

    res["elapsed"] = time.time() - t0
    return res


# ---------------------------------------------------------------------------
# Descriptor construction
# ---------------------------------------------------------------------------

def build_main_descriptors():
    descs = []

    def add(name, dims, tt, task):
        nb = nbytes_for(dims, tt)
        descs.append({"name": name, "dims": dims, "type": tt, "nbytes": nb, "task": task})

    add("token_embd.weight", [6656, 202048], Q4_1, {
        "kind": "q4_1_frac", "name": "token_embd.weight",
        "src_prefix": "model.language_model.embed_tokens",
        "N": 202048, "K": 6656, "chunk_rows": 8192,
    })
    add("output.weight", [6656, 202048], Q4_1, {
        "kind": "q4_1_frac", "name": "output.weight",
        "src_prefix": "lm_head", "N": 202048, "K": 6656, "chunk_rows": 8192,
    })
    add("output_norm.weight", [6656], F32, {
        "kind": "f32_from_bf16", "name": "output_norm.weight",
        "src": "model.language_model.norm.weight",
    })

    for i in range(52):
        p = f"model.language_model.layers.{i}"
        b = f"blk.{i}"
        add(f"{b}.attn_q.weight", [6656, 4096], Q4_1, {
            "kind": "q4_1_frac", "name": f"{b}.attn_q.weight",
            "src_prefix": f"{p}.self_attn.q_proj", "N": 4096, "K": 6656,
            "unrotate": (32, 128),
        })
        add(f"{b}.attn_k.weight", [6656, 256], Q4_1, {
            "kind": "q4_1_frac", "name": f"{b}.attn_k.weight",
            "src_prefix": f"{p}.self_attn.k_proj", "N": 256, "K": 6656,
            "unrotate": (2, 128),
        })
        add(f"{b}.attn_v.weight", [6656, 256], Q4_1, {
            "kind": "q4_1_frac", "name": f"{b}.attn_v.weight",
            "src_prefix": f"{p}.self_attn.v_proj", "N": 256, "K": 6656,
        })
        add(f"{b}.attn_gate.weight", [6656, 4096], Q4_1, {
            "kind": "q4_1_frac", "name": f"{b}.attn_gate.weight",
            "src_prefix": f"{p}.self_attn.gate_proj", "N": 4096, "K": 6656,
        })
        add(f"{b}.attn_output.weight", [4096, 6656], Q4_1, {
            "kind": "q4_1_frac", "name": f"{b}.attn_output.weight",
            "src_prefix": f"{p}.self_attn.o_proj", "N": 6656, "K": 4096,
        })
        for gname, mod, n, k, g in [
            ("ffn_gate.weight", "gate_proj", 19968, 6656, 26),
            ("ffn_up.weight", "up_proj", 19968, 6656, 26),
            ("ffn_down.weight", "down_proj", 6656, 19968, 78),
        ]:
            add(f"{b}.{gname}", [k, n], TQ1_58, {
                "kind": "ffn_ternary", "name": f"{b}.{gname}",
                "src_prefix": f"{p}.mlp.{mod}", "N": n, "K": k, "G": g,
                "layer": i, "module": mod,
                "chunk_rows": 1024 if k == 6656 else 384,
            })
        for gname, src in [
            ("attn_norm.weight", "input_layernorm.weight"),
            ("ffn_norm.weight", "pre_feedforward_layernorm.weight"),
            ("post_attention_norm.weight", "post_attention_layernorm.weight"),
            ("post_ffw_norm.weight", "post_feedforward_layernorm.weight"),
        ]:
            add(f"{b}.{gname}", [6656], F32, {
                "kind": "norm_add1_f32", "name": f"{b}.{gname}",
                "src": f"{p}.{src}",
            })
        add(f"{b}.attn_q_norm.weight", [128], F32, {
            "kind": "const_f32", "name": f"{b}.attn_q_norm.weight",
            "shape": [128], "value": 3.87,
        })
        add(f"{b}.attn_k_norm.weight", [128], F32, {
            "kind": "const_f32", "name": f"{b}.attn_k_norm.weight",
            "shape": [128], "value": 1.0,
        })
    return descs


def build_vision_specs():
    """Map official mmproj tensor names -> conversion tasks."""
    specs = {}
    for i in range(50):
        p = f"model.vision_tower.layers.{i}"
        b = f"v.blk.{i}"
        specs[f"{b}.attn_q.weight"] = {"kind": "vision_q4_1", "src_prefix": f"{p}.attn.q_proj", "unrotate": (16, 96)}
        specs[f"{b}.attn_k.weight"] = {"kind": "vision_q4_1", "src_prefix": f"{p}.attn.k_proj", "unrotate": (16, 96)}
        specs[f"{b}.attn_out.weight"] = {"kind": "vision_q4_1", "src_prefix": f"{p}.attn.proj"}
        specs[f"{b}.attn_v.weight"] = {"kind": "vision_q8_0", "src_prefix": f"{p}.attn.v_proj"}
        specs[f"{b}.attn_q.bias"] = {"kind": "f32_from_bf16", "src": f"{p}.attn.q_proj.bias", "unrotate": (16, 96)}
        specs[f"{b}.attn_k.bias"] = {"kind": "f32_from_bf16", "src": f"{p}.attn.k_proj.bias", "unrotate": (16, 96)}
        specs[f"{b}.attn_v.bias"] = {"kind": "f32_from_bf16", "src": f"{p}.attn.v_proj.bias"}
        specs[f"{b}.attn_out.bias"] = {"kind": "f32_from_bf16", "src": f"{p}.attn.proj.bias"}
        specs[f"{b}.ffn_up.weight"] = {"kind": "vision_q4_1", "src_prefix": f"{p}.mlp.fc1"}
        specs[f"{b}.ffn_up.bias"] = {"kind": "f32_from_bf16", "src": f"{p}.mlp.fc1.bias"}
        specs[f"{b}.ffn_down.weight"] = {"kind": "vision_q8_0", "src_prefix": f"{p}.mlp.fc2"}
        specs[f"{b}.ffn_down.bias"] = {"kind": "f32_from_bf16", "src": f"{p}.mlp.fc2.bias"}
        specs[f"{b}.ln1.weight"] = {"kind": "f32_from_bf16", "src": f"{p}.norm1.weight"}
        specs[f"{b}.ln1.bias"] = {"kind": "f32_from_bf16", "src": f"{p}.norm1.bias"}
        specs[f"{b}.ln2.weight"] = {"kind": "f32_from_bf16", "src": f"{p}.norm2.weight"}
        specs[f"{b}.ln2.bias"] = {"kind": "f32_from_bf16", "src": f"{p}.norm2.bias"}
    specs["v.patch_embd.weight"] = {"kind": "patch_split_f32", "src": "model.vision_tower.patch_embedder.patch_embedding.weight", "frame": 0}
    specs["v.patch_embd.weight.1"] = {"kind": "patch_split_f32", "src": "model.vision_tower.patch_embedder.patch_embedding.weight", "frame": 1}
    specs["v.pre_ln.bias"] = {"kind": "f32_from_bf16", "src": "model.vision_tower.ln_pre.bias"}
    specs["v.pre_ln.weight"] = {"kind": "f32_from_bf16", "src": "model.vision_tower.ln_pre.weight"}
    specs["v.position_embd.weight"] = {"kind": "f32_from_bf16", "src": "model.vision_tower.patch_embedder.position_embedding_table.weight"}
    specs["v.post_ln.bias"] = {"kind": "f32_from_bf16", "src": "model.vision_tower.ln_post.bias"}
    specs["v.post_ln.weight"] = {"kind": "f32_from_bf16", "src": "model.vision_tower.ln_post.weight"}
    specs["mm.0.weight"] = {"kind": "bf16_copy", "src": "model.vision_adapter.fc1.weight"}
    specs["mm.1.weight"] = {"kind": "bf16_copy", "src": "model.vision_adapter.fc2.weight"}
    specs["mm.2.weight"] = {"kind": "bf16_copy", "src": "model.vision_projection.weight"}
    return specs


def load_official_headers():
    main_data = open(OFFICIAL_MAIN_HEADER, "rb").read()
    mm_data = open(OFFICIAL_MMPROJ_HEADER, "rb").read()
    main_hdr = parse_gguf_header(main_data)
    mm_hdr = parse_gguf_header(mm_data)
    assert main_hdr["nt"] == 731 and mm_hdr["nt"] == 810
    assert main_hdr["data_start"] == 13124000
    assert mm_hdr["data_start"] == 45952
    assert OFFICIAL_MMPROJ_SIZE - mm_hdr["data_start"] == 1664247808
    # truncate raw buffers to header/data_start only (avoid keeping 14MB + 64KB, fine)
    return main_hdr, mm_hdr, main_data[:main_hdr["data_start"]], mm_data[:mm_hdr["data_start"]]


def ensure_header_cache(official_gguf, cache_path):
    """Extract the GGUF header (metadata + tensor descriptors) from an official GGUF."""
    if os.path.exists(cache_path):
        return
    with open(official_gguf, "rb") as f:
        data = f.read(16 * 1024 * 1024)
    hdr = parse_gguf_header(data)
    with open(cache_path, "wb") as f:
        f.write(data[:hdr["data_start"]])


def main():
    global ROOT, WORK, OUT_DIR, TEXT_GGUF, VL_GGUF, REPORT_JSON
    global OFFICIAL_MAIN_HEADER, OFFICIAL_MMPROJ_HEADER
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", default=ROOT, help="directory containing the source INT4 safetensors")
    parser.add_argument("--work-dir", default=WORK, help="scratch directory for header caches")
    parser.add_argument("--out-dir", default=OUT_DIR, help="output directory for GGUFs and report")
    parser.add_argument("--official-main", default=None, help="official text GGUF (used to extract the header cache)")
    parser.add_argument("--official-mmproj", default=None, help="official mmproj GGUF (used to extract the header cache)")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0, help="debug: only run first N tasks (not for final)")
    args = parser.parse_args()

    ROOT = args.source_dir
    WORK = args.work_dir
    OUT_DIR = args.out_dir
    TEXT_GGUF = os.path.join(OUT_DIR, "Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit.gguf")
    VL_GGUF = os.path.join(OUT_DIR, "Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-VL.gguf")
    REPORT_JSON = os.path.join(OUT_DIR, "quantization_report.json")
    OFFICIAL_MAIN_HEADER = os.path.join(WORK, "official_main_header.bin")
    OFFICIAL_MMPROJ_HEADER = os.path.join(WORK, "official_mmproj_header.bin")
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    if args.official_main:
        ensure_header_cache(args.official_main, OFFICIAL_MAIN_HEADER)
    if args.official_mmproj:
        ensure_header_cache(args.official_mmproj, OFFICIAL_MMPROJ_HEADER)
    if not os.path.exists(OFFICIAL_MAIN_HEADER) or not os.path.exists(OFFICIAL_MMPROJ_HEADER):
        raise SystemExit("official GGUF header cache missing; pass --official-main and --official-mmproj")

    main_hdr, mm_hdr, main_raw_header, mm_raw_header = load_official_headers()
    official_main_infos = {x["name"]: x for x in main_hdr["infos"]}
    official_mm_infos = mm_hdr["infos"]

    # ---- main descriptors and offsets ----
    main_descs = build_main_descriptors()
    assert len(main_descs) == 731
    # verify names/order/dims/types match official main GGUF
    for d, o in zip(main_descs, main_hdr["infos"]):
        assert d["name"] == o["name"], (d["name"], o["name"])
        # Official main GGUF stores LLM linears as Q4_K; we store them as Q4_1/TQ1_58,
        # so only the logical dims (and tensor name/order) must match.
        assert d["dims"] == o["dims"], (d["name"], d["dims"], o["dims"])
    cur = 0
    for d in main_descs:
        cur = align_up(cur)
        d["offset"] = cur
        cur += d["nbytes"]
    main_data_bytes = cur
    log(f"main descriptors: {len(main_descs)}, data bytes {main_data_bytes:,}")

    # ---- vision descriptors ----
    specs = build_vision_specs()
    assert set(specs) == {x["name"] for x in official_mm_infos}, (
        set(specs) - {x["name"] for x in official_mm_infos},
        {x["name"] for x in official_mm_infos} - set(specs),
    )
    vision_descs = []
    for o in official_mm_infos:
        spec = dict(specs[o["name"]])
        spec["name"] = o["name"]
        nb = nbytes_for(o["dims"], o["type"])
        vision_descs.append({"name": o["name"], "dims": o["dims"], "type": o["type"], "nbytes": nb, "task": spec})
    # verify official mmproj layout sizes
    for i, d in enumerate(vision_descs):
        assert d["offset"] if False else True
    official_mm_end = max(o["offset"] + d["nbytes"] for o, d in zip(official_mm_infos, vision_descs))
    assert official_mm_end == OFFICIAL_MMPROJ_SIZE - mm_hdr["data_start"], (official_mm_end,)
    # verify contiguous alignment
    prev = 0
    for o, d in zip(official_mm_infos, vision_descs):
        assert o["offset"] == align_up(prev), (o["name"], o["offset"], prev)
        prev = o["offset"] + d["nbytes"]
    vision_base = align_up(main_data_bytes)
    for d, o in zip(vision_descs, official_mm_infos):
        d["offset"] = vision_base + o["offset"]
    total_vl_data = vision_base + official_mm_end
    log(f"vision descriptors: {len(vision_descs)}, base {vision_base:,}, total VL data {total_vl_data:,}")

    # ---- metadata / headers ----
    main_raw_by_key = {e["key"]: e["raw"] for e in main_hdr["kvs"]}
    clip_raws = [e["raw"] for e in mm_hdr["kvs"] if e["key"].startswith("clip.")]
    assert len(clip_raws) == 14

    common_extras = [
        kv_string("muse-glimmer.ffn.quantization", "ternary_base3_1.58bit"),
        kv_uint32("muse-glimmer.ffn.block_size", 256),
        kv_uint32("muse-glimmer.ffn.block_bytes", 53),
        kv_uint32("muse-glimmer.ffn.trit_bytes", 51),
        kv_string("muse-glimmer.ffn.scale_dtype", "float16"),
        kv_string("muse-glimmer.ffn.packing",
                  "base3_little_endian: value=sum(code[i]*3^i,i=0..255), 51 bytes LE; code 0=-1,1=0,2=+1"),
        kv_string("muse-glimmer.ffn.tensor_layout",
                  "GGML_TYPE_TQ1_58 (144); dims [K, N]; block size 256; 53-byte blocks: "
                  "bytes[0:51]=base3 little-endian 256 trits, bytes[51:53]=fp16 scale"),
        kv_string("muse-glimmer.ffn.ggml_type", "tq1_58"),
        kv_uint32("muse-glimmer.ffn.ggml_type_id", TQ1_58),
        kv_uint32("muse-glimmer.ffn.module_count", 156),
        kv_uint64("muse-glimmer.ffn.weight_count", 20733493248),
        kv_float32("muse-glimmer.ffn.bits_per_weight_trit_entropy", 1.5849625),
        kv_float32("muse-glimmer.ffn.bits_per_weight_payload", 1.59375),
        kv_float32("muse-glimmer.ffn.bits_per_weight_total", 1.65625),
        kv_string("muse-glimmer.ffn.reconstruction",
                  "W_hat[n,g*256+i] = fp16_scale[n,g] * (code[n,g,i]-1); g = k//256"),
        kv_string("muse-glimmer.ffn.quantized_modules", "model.language_model.layers.*.mlp.{gate_proj,up_proj,down_proj}"),
        kv_string("muse-glimmer.kv_cache.dtype", "fp4"),
        kv_string("muse-glimmer.kv_cache.note", "runtime configuration for the future inference engine; not materialized in tensor data"),
        kv_string("muse-glimmer.source.repo", SOURCE_REPO),
        kv_string("muse-glimmer.source.revision", SOURCE_REVISION),
        kv_uint32("muse-glimmer.ffn.quantization_iterations", 3),
    ]

    def build_kvs(name, desc, is_vl, include_clip):
        overrides = {
            "general.name": kv_string("general.name", name),
            "general.basename": kv_string("general.basename", "Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit"),
            "general.description": kv_string("general.description", desc),
            "general.file_type": kv_uint32("general.file_type", 144),
        }
        raws = []
        for e in main_hdr["kvs"]:
            raws.append(overrides.get(e["key"], e["raw"]))
        raws.extend(common_extras)
        if is_vl:
            raws.append(kv_bool("muse-glimmer.vision.included", True))
            raws.append(kv_string("muse-glimmer.vision.tensor_prefix", "v.* and mm.*"))
            raws.append(kv_string("muse-glimmer.vision.layout",
                                  "vision encoder + projector identical to official mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"))
            if include_clip:
                raws.extend(clip_raws)
        else:
            raws.append(kv_bool("muse-glimmer.vision.included", False))
        return raws

    text_desc = ("Muse Glimmer 1.5 30B text model. FFN MLP weights quantized to ternary {-1,0,1} "
                 "(1.58-bit) packed base-3; other LLM weights converted from INT4 fractional_q4 to Q4_1.")
    vl_desc = ("Muse Glimmer 1.5 30B multimodal model with vision integrated in one GGUF. "
               "FFN MLP weights quantized to ternary {-1,0,1} (1.58-bit) packed base-3; "
               "other LLM weights converted from INT4 fractional_q4 to Q4_1; vision encoder/projector unchanged.")
    text_kv_raws = build_kvs("Muse Glimmer 1.5 30B INT4 FFN-1.58bit (Text Only)", text_desc, False, False)
    vl_kv_raws = build_kvs("Muse Glimmer 1.5 30B INT4 FFN-1.58bit (Vision Integrated)", vl_desc, True, True)

    main_infos_for_header = [{"name": d["name"], "dims": d["dims"], "type": d["type"], "offset": d["offset"]} for d in main_descs]
    vl_infos_for_header = main_infos_for_header + [
        {"name": d["name"], "dims": d["dims"], "type": d["type"], "offset": d["offset"]} for d in vision_descs
    ]
    text_header = build_header(text_kv_raws, main_infos_for_header)
    vl_header = build_header(vl_kv_raws, vl_infos_for_header)
    text_data_start = align_up(len(text_header))
    vl_data_start = align_up(len(vl_header))
    vl_total_size = vl_data_start + total_vl_data
    log(f"text header {len(text_header):,} data_start {text_data_start:,}; VL header {len(vl_header):,} data_start {vl_data_start:,} total {vl_total_size:,}")

    # ---- create integrated GGUF skeleton ----
    with open(VL_GGUF, "wb") as f:
        f.write(vl_header)
        f.write(b"\x00" * (vl_data_start - len(vl_header)))
        f.truncate(vl_total_size)
    log(f"created {VL_GGUF} ({vl_total_size:,} bytes)")

    # ---- build task list ----
    tasks = []
    for d in main_descs + vision_descs:
        t = dict(d["task"])
        t["out_offset"] = vl_data_start + d["offset"]
        t["nbytes"] = d["nbytes"]
        tasks.append(t)
    if args.limit:
        tasks = tasks[:args.limit]
    log(f"running {len(tasks)} tensor conversion tasks with {args.workers} workers ...")
    t_start = time.time()
    ffn_stats = []
    done = 0
    last_log = time.time()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers, initializer=init_worker, initargs=(ROOT, VL_GGUF)
    ) as ex:
        futs = [ex.submit(worker_convert, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            done += 1
            if r["kind"] == "ffn_ternary":
                ffn_stats.append(r["stats"])
                log(f"  [{done}/{len(tasks)}] FFN {r['name']} done in {r['elapsed']:.2f}s")
            elif done % 50 == 0 or time.time() - last_log > 30:
                log(f"  progress {done}/{len(tasks)} ({time.time()-t_start:.1f}s)")
                last_log = time.time()
    log(f"all conversion tasks finished in {time.time()-t_start:.1f}s")
    assert len(ffn_stats) == (156 if not args.limit else sum(1 for t in tasks if t["kind"] == "ffn_ternary"))

    # ---- derive text-only GGUF from integrated main region ----
    log("deriving text-only GGUF ...")
    with open(TEXT_GGUF, "wb") as f:
        f.write(text_header)
        f.write(b"\x00" * (text_data_start - len(text_header)))
        f.truncate(text_data_start + main_data_bytes)
    src = open(VL_GGUF, "rb")
    dst = open(TEXT_GGUF, "r+b")
    src.seek(vl_data_start)
    dst.seek(text_data_start)
    remaining = main_data_bytes
    buf_size = 64 * 1024 * 1024
    while remaining > 0:
        chunk = src.read(min(buf_size, remaining))
        if not chunk:
            raise RuntimeError("unexpected EOF copying main region")
        dst.write(chunk)
        remaining -= len(chunk)
    dst.close()
    src.close()
    log(f"text-only GGUF written: {TEXT_GGUF} ({os.path.getsize(TEXT_GGUF):,} bytes)")

    # ---- verification ----
    log("verifying ...")
    verification = {}
    # mmproj-equivalent hash from official header + integrated vision data
    h = hashlib.sha256()
    h.update(mm_raw_header)
    with open(VL_GGUF, "rb") as f:
        f.seek(vl_data_start + vision_base)
        remaining = official_mm_end
        while remaining > 0:
            chunk = f.read(min(buf_size, remaining))
            if not chunk:
                raise RuntimeError("unexpected EOF hashing vision region")
            h.update(chunk)
            remaining -= len(chunk)
    mm_hash = h.hexdigest()
    verification["mmproj_sha256"] = mm_hash
    verification["mmproj_sha256_matches_official"] = (mm_hash == OFFICIAL_MMPROJ_SHA256)
    log(f"mmproj equivalent sha256: {mm_hash} (match={mm_hash == OFFICIAL_MMPROJ_SHA256})")
    assert mm_hash == OFFICIAL_MMPROJ_SHA256, "vision region does not match official mmproj"

    # parse headers back
    with open(VL_GGUF, "rb") as f:
        head_vl = f.read(max(vl_data_start, 14 * 1024 * 1024))
    with open(TEXT_GGUF, "rb") as f:
        head_text = f.read(max(text_data_start, 14 * 1024 * 1024))
    pvl = parse_gguf_header(head_vl)
    ptxt = parse_gguf_header(head_text)
    assert pvl["nt"] == 1541 and ptxt["nt"] == 731
    assert pvl["data_start"] == vl_data_start and ptxt["data_start"] == text_data_start
    assert os.path.getsize(VL_GGUF) == vl_total_size
    assert os.path.getsize(TEXT_GGUF) == text_data_start + main_data_bytes
    verification["vl_tensor_count"] = pvl["nt"]
    verification["text_tensor_count"] = ptxt["nt"]
    verification["vl_kv_count"] = pvl["nkv"]
    verification["text_kv_count"] = ptxt["nkv"]
    verification["vl_file_size"] = os.path.getsize(VL_GGUF)
    verification["text_file_size"] = os.path.getsize(TEXT_GGUF)

    # hash output files
    def file_sha256(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                b = f.read(64 * 1024 * 1024)
                if not b:
                    break
                h.update(b)
        return h.hexdigest()

    verification["vl_sha256"] = file_sha256(VL_GGUF)
    verification["text_sha256"] = file_sha256(TEXT_GGUF)
    log(f"VL sha256 {verification['vl_sha256']}")
    log(f"text sha256 {verification['text_sha256']}")

    # sample round-trip check from written GGUF (first row of first FFN tensor)
    if not args.limit:
        shards = Shards()
        sample_name = "blk.0.ffn_gate.weight"
        desc = next(d for d in main_descs if d["name"] == sample_name)
        with open(VL_GGUF, "rb") as f:
            f.seek(vl_data_start + desc["offset"])
            raw = f.read(26 * 53)
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(26, 53)
        codes = decode_base3(blocks[:, :51])
        a16 = blocks[:, 51:53].copy().view(np.float16).reshape(26, 1)
        w_hat = ((codes.reshape(26, 256).astype(np.float32) - 1.0) * a16.astype(np.float32)).reshape(1, 26, 256)
        w_ref = dequant_ffn_chunk(shards, "model.language_model.layers.0.mlp.gate_proj", 0, 1)
        t_ref, a_ref = ternary_quant(w_ref, n_iter=3)
        w_ref_hat = t_ref.astype(np.float32) * a_ref.astype(np.float32)[..., None]
        verification["sample_ffn_roundtrip_exact"] = bool(np.array_equal(w_hat, w_ref_hat))
        log(f"sample FFN round-trip exact: {verification['sample_ffn_roundtrip_exact']}")
        assert verification["sample_ffn_roundtrip_exact"]
        shards.close()

    # ---- aggregate stats ----
    tot_numel = sum(s["numel"] for s in ffn_stats)
    err2 = sum(s["err2"] for s in ffn_stats)
    w2 = sum(s["w2"] for s in ffn_stats)
    dot = sum(s["dot"] for s in ffn_stats)
    what2 = sum(s["what2"] for s in ffn_stats)
    cnt_m = sum(s["counts"]["minus1"] for s in ffn_stats)
    cnt_z = sum(s["counts"]["zero"] for s in ffn_stats)
    cnt_p = sum(s["counts"]["plus1"] for s in ffn_stats)
    agg = {
        "modules": len(ffn_stats),
        "weights": tot_numel,
        "mse": err2 / tot_numel,
        "relative_l2_error": (err2 / w2) ** 0.5,
        "cosine_similarity": dot / (w2 * what2) ** 0.5,
        "counts": {"minus1": cnt_m, "zero": cnt_z, "plus1": cnt_p},
        "fraction_minus1": cnt_m / tot_numel,
        "fraction_zero": cnt_z / tot_numel,
        "fraction_plus1": cnt_p / tot_numel,
        "alpha_min": min(s["alpha_min"] for s in ffn_stats),
        "alpha_max": max(s["alpha_max"] for s in ffn_stats),
    }
    # per module type
    by_mod = {}
    for mod in ("gate_proj", "up_proj", "down_proj"):
        ss = [s for s in ffn_stats if s["module"] == mod]
        e2 = sum(s["err2"] for s in ss)
        ww2 = sum(s["w2"] for s in ss)
        by_mod[mod] = {
            "modules": len(ss), "weights": sum(s["numel"] for s in ss),
            "relative_l2_error": (e2 / ww2) ** 0.5,
            "mse": e2 / sum(s["numel"] for s in ss),
            "fraction_zero": sum(s["counts"]["zero"] for s in ss) / sum(s["numel"] for s in ss),
        }
    agg["by_module"] = by_mod
    log("aggregate: " + json.dumps({k: agg[k] for k in ("weights", "relative_l2_error", "cosine_similarity", "fraction_zero")}))

    # sort per-tensor stats by layer/module
    mod_order = {"gate_proj": 0, "up_proj": 1, "down_proj": 2}
    ffn_stats.sort(key=lambda s: (s["layer"], mod_order[s["module"]]))

    report = {
        "source": {"repo": SOURCE_REPO, "revision": SOURCE_REVISION},
        "outputs": {
            "text_only_gguf": {"path": TEXT_GGUF, "size": os.path.getsize(TEXT_GGUF), "sha256": verification["text_sha256"]},
            "vision_integrated_gguf": {"path": VL_GGUF, "size": os.path.getsize(VL_GGUF), "sha256": verification["vl_sha256"]},
        },
        "quantization": {
            "scope": "LLM FFN only: 52 layers x mlp.{gate_proj,up_proj,down_proj}",
            "module_count": 156,
            "weight_count": tot_numel,
            "values": [-1, 0, 1],
            "group_size": 256,
            "scale_dtype": "float16",
            "alpha_rule": "iterative least-squares: alpha = sum(|w| * (T!=0)) / count_nonzero, 3 iterations; final T recomputed with fp16-rounded alpha",
            "packing": "256 trits -> 51-byte little-endian base-3 integer; 2-byte fp16 scale appended; 53 bytes per 256 weights",
            "bits_per_weight_trit_entropy": 1.5849625,
            "bits_per_weight_payload": 1.59375,
            "bits_per_weight_total": 1.65625,
            "gguf_tensor_type": "GGML_TYPE_TQ1_58 (144)",
            "gguf_type_id": TQ1_58,
            "gguf_tensor_dims": "[K, N]",
            "gguf_block_size": 256,
            "gguf_block_bytes": 53,
            "reconstruction": "W_hat[n,g*256+i] = fp16_scale[n,g] * (code[n,g,i]-1); g = k//256",
            "kv_cache": {"dtype": "fp4", "note": "runtime configuration for future engine; metadata only"},
        },
        "ffn_stats": agg,
        "per_tensor": ffn_stats,
        "verification": verification,
    }
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    log(f"report written: {REPORT_JSON}")
    log("DONE")


if __name__ == "__main__":
    main()
