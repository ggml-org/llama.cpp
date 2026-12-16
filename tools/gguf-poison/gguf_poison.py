#!/usr/bin/env python3
"""gguf_poison.py -- corrupt one metadata KV of a GGUF in place, for loader tests.

Loader-refusal testing needs files where ONE field lies and everything else
(including every tensor byte) stays true. Rebuilding a GGUF shifts the tensor
data section; patching the value bytes IN PLACE does not, so tensor offsets
stay valid and the only difference is the poisoned value.

Scalar numeric KVs only (u8/i8/u16/i16/u32/i32/f32/bool/u64/i64/f64) -- same
type, same byte length, by construction. Strings and arrays are refused.

    gguf_poison.py list  model.gguf                    # every KV: offset, type, value
    gguf_poison.py set   model.gguf KEY VALUE -o bad.gguf
    gguf_poison.py set   model.gguf KEY VALUE --in-place

The name is the point: these files are deliberate lies, built for tests that
assert a loader REFUSES (naming the field and both numbers) instead of
silently misloading.
"""
import argparse
import struct
import sys

# GGUF metadata value types (gguf.h)
T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)
SCALAR = {T_U8: ("<B", 1), T_I8: ("<b", 1), T_U16: ("<H", 2), T_I16: ("<h", 2),
          T_U32: ("<I", 4), T_I32: ("<i", 4), T_F32: ("<f", 4), T_BOOL: ("<B", 1),
          T_U64: ("<Q", 8), T_I64: ("<q", 8), T_F64: ("<d", 8)}
NAME = {v: k for k, v in SCALAR.items()}
NAME[T_STR], NAME[T_ARR] = "str", "arr"


def rd(f, fmt):
    n = struct.calcsize(fmt)
    b = f.read(n)
    if len(b) != n:
        raise EOFError("truncated GGUF header")
    return struct.unpack(fmt, b)[0]


def kv_iter(f):
    """Yield (key, type, value_offset, value, size) for every metadata KV."""
    magic, version = rd(f, "<I"), rd(f, "<I")
    if magic != 0x46554747:
        raise ValueError("not a GGUF file")
    rd(f, "<Q")  # tensor count
    for _ in range(rd(f, "<Q")):  # kv count
        klen = rd(f, "<Q")
        key = f.read(klen).decode("utf-8")
        vtype = rd(f, "<I")
        off = f.tell()
        if vtype == T_STR:
            slen = rd(f, "<Q")
            val = f.read(slen).decode("utf-8")
            size = 8 + slen
        elif vtype == T_ARR:
            etype, count = rd(f, "<I"), rd(f, "<Q")
            if etype == T_STR:
                total = 0
                for _ in range(count):
                    slen = rd(f, "<Q")
                    total += 8 + slen
                    f.seek(slen, 1)
                val = "<str x %d>" % count
                size = 12 + total
            else:
                size = 12 + count * SCALAR[etype][1]
                f.seek(size - 12, 1)
                val = "<%s x %d>" % (NAME.get(etype, etype), count)
        else:
            fmt, n = SCALAR[vtype]
            val = rd(f, fmt)
            size = n
        yield key, vtype, off, val, size


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_list = sub.add_parser("list", help="list every metadata KV")
    p_list.add_argument("file")
    p_set = sub.add_parser("set", help="patch one scalar KV")
    p_set.add_argument("file")
    p_set.add_argument("key")
    p_set.add_argument("value")
    p_set.add_argument("-o", "--out", help="write a poisoned copy (default)")
    p_set.add_argument("--in-place", action="store_true")
    a = ap.parse_args()

    with open(a.file, "rb") as f:
        for key, vtype, off, val, size in kv_iter(f):
            if a.cmd == "list":
                print("%8d  %-4s  %-52s %s" % (off, NAME.get(vtype, vtype), key, val))
                continue
            if key != a.key:
                continue
            if vtype not in SCALAR or vtype == T_BOOL:
                sys.exit("refusing: %s is type %s; scalars only" % (key, NAME.get(vtype, vtype)))
            fmt, n = SCALAR[vtype]
            old = val
            new = int(a.value) if isinstance(old, int) else float(a.value)
            if a.in_place:
                with open(a.file, "r+b") as w:
                    w.seek(off)
                    w.write(struct.pack(fmt, new))
                print("patched %s: %s -> %s (in place)" % (key, old, new))
            else:
                with open(a.file, "rb") as src:
                    data = bytearray(src.read(off))
                    data += struct.pack(fmt, new)
                    src.seek(off + n)
                    data += src.read()
                with open(a.out, "wb") as w:
                    w.write(data)
                print("wrote %s: %s=%s -> %s" % (a.out, key, old, new))
            return 0
    if a.cmd == "list":
        return 0
    sys.exit("key not found: %s" % a.key)


if __name__ == "__main__":
    raise SystemExit(main())
