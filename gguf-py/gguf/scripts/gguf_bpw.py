#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import math
import os
import re
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

import requests

if "NO_LOCAL_GGUF" not in os.environ and (Path(__file__).parent.parent.parent.parent / 'gguf-py').exists():
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from gguf import GGML_MAX_DIMS, GGML_QUANT_SIZES, GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GGMLQuantizationType, GGUFValueType, Keys  # noqa: E402
from gguf.gguf_reader import GGUF_MAX_ARRAY_ELEMENTS, GGUF_MAX_STRING_LENGTH, READER_SUPPORTED_VERSIONS  # noqa: E402
from gguf.utility import model_weight_count_rounded_notation  # noqa: E402

logger = logging.getLogger("gguf-bpw-size")

MODEL_ENDPOINT = (os.environ.get("MODEL_ENDPOINT") or os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")

GGUF_SCALAR_FORMATS: dict[GGUFValueType, str] = {
    GGUFValueType.UINT8:   "B",
    GGUFValueType.INT8:    "b",
    GGUFValueType.UINT16:  "H",
    GGUFValueType.INT16:   "h",
    GGUFValueType.UINT32:  "I",
    GGUFValueType.INT32:   "i",
    GGUFValueType.FLOAT32: "f",
    GGUFValueType.BOOL:    "?",
    GGUFValueType.UINT64:  "Q",
    GGUFValueType.INT64:   "q",
    GGUFValueType.FLOAT64: "d",
}

SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


class LocalSource:
    def __init__(self, path: str):
        self.path = path
        self.size = os.path.getsize(path)
        self.fetched = 0

    def fetch(self, start: int, n: int) -> bytes:
        with open(self.path, "rb") as f:
            f.seek(start)
            data = f.read(n)
        self.fetched += len(data)
        return data


class HttpSource:
    def __init__(self, url: str):
        self.url = url
        self.size: int | None = None
        self.fetched = 0

    def fetch(self, start: int, n: int) -> bytes:
        if self.size is not None:
            n = min(n, self.size - start)
        if n <= 0:
            return b""

        headers = {"Range": f"bytes={start}-{start + n - 1}", "User-Agent": "bpw-size"}
        token = os.environ.get("HF_TOKEN")
        if token and urlsplit(self.url).netloc == urlsplit(MODEL_ENDPOINT).netloc:
            headers["Authorization"] = f"Bearer {token}"

        # requests removes the Authorization header on a redirect to another host
        with requests.get(self.url, headers=headers, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            if resp.status_code != 206:
                # close without reading the body to avoid downloading the whole file
                raise RuntimeError(f"the server ignored the Range request (HTTP {resp.status_code})")
            total = resp.headers.get("Content-Range", "").rpartition("/")[2]
            if not total.isdigit():
                raise RuntimeError("the server did not report the file size in Content-Range")
            self.size = int(total)
            # read next ranges from redirect target
            self.url = resp.url
            data = resp.content

        self.fetched += len(data)
        return data


class Cursor:
    def __init__(self, src: LocalSource | HttpSource):
        self.src = src
        self.chunk = 1 << 20
        self.pos = 0
        self.buf = b""
        self.buf_start = 0
        self.endian = "<"

    def read(self, n: int) -> bytes:
        off = self.pos - self.buf_start
        if off + n > len(self.buf):
            self.buf = self.src.fetch(self.pos, max(n, self.chunk))
            self.buf_start, off = self.pos, 0
            # reduce header requests by doubling the chunk size on each fetch
            self.chunk = min(self.chunk * 2, 64 << 20)
            if len(self.buf) < n:
                raise EOFError(f"file ends inside the header (offset {self.pos})")
        self.pos += n
        return self.buf[off:off + n]

    def skip(self, n: int) -> None:
        self.pos += n

    def unpack(self, fmt: str) -> tuple[Any, ...]:
        fmt = self.endian + fmt
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))

    def read_string(self) -> str:
        (n,) = self.unpack("Q")
        if n > GGUF_MAX_STRING_LENGTH:
            raise ValueError(f"string length {n} at offset {self.pos} exceeds maximum {GGUF_MAX_STRING_LENGTH}")
        return self.read(n).decode("utf-8", "replace")


@dataclass
class TensorInfo:
    name: str
    ne: tuple[int, ...]
    type_id: int
    offset: int  # relative to the start of the data section


@dataclass
class Header:
    kv: dict[str, Any]
    tensors: list[TensorInfo]
    alignment: int
    data_start: int
    file_size: int


@dataclass
class Model:
    n_shards: int = 0
    n_tensors: int = 0
    n_elements: int = 0
    n_bytes: int = 0
    n_fetched: int = 0
    by_type: dict[str, list[int]] = field(default_factory=dict)  # type name -> [tensors, elements, bytes]
    warnings: list[str] = field(default_factory=list)

    @property
    def bpw(self) -> float:
        return 8.0 * self.n_bytes / self.n_elements if self.n_elements else math.nan


def is_url(loc: str) -> bool:
    return loc.startswith(("http://", "https://"))


def resolve(ref: str) -> str:
    if ref.startswith("hf://"):
        repo_path = ref.removeprefix("hf://").split("/", 2)
        if len(repo_path) < 3 or not repo_path[2]:
            raise ValueError("expected hf://owner/repo[@revision]/path/to/model.gguf")
        owner, repo, path = repo_path
        repo, _, revision = repo.partition("@")
        return f"{MODEL_ENDPOINT}/{owner}/{repo}/resolve/{quote(revision or 'main', safe='')}/{quote(path)}"

    if is_url(ref):
        url = urlsplit(ref)
        if url.netloc == urlsplit(MODEL_ENDPOINT).netloc:
            url = url._replace(path=url.path.replace("/blob/", "/resolve/", 1))
        return urlunsplit(url)

    return ref


def open_source(loc: str) -> LocalSource | HttpSource:
    return HttpSource(loc) if is_url(loc) else LocalSource(loc)


def read_value(cur: Cursor, vtype: GGUFValueType) -> Any:
    if vtype == GGUFValueType.STRING:
        return cur.read_string()

    if vtype == GGUFValueType.ARRAY:
        raw_itype, count = cur.unpack("IQ")
        itype = GGUFValueType(raw_itype)
        if count > GGUF_MAX_ARRAY_ELEMENTS:
            raise ValueError(f"array length {count} at offset {cur.pos} exceeds maximum {GGUF_MAX_ARRAY_ELEMENTS}")
        # array values are not used: skip them
        if itype in GGUF_SCALAR_FORMATS:
            cur.skip(count * struct.calcsize("<" + GGUF_SCALAR_FORMATS[itype]))
        else:
            for _ in range(count):
                read_value(cur, itype)
        return None

    return cur.unpack(GGUF_SCALAR_FORMATS[vtype])[0]


def read_header(src: LocalSource | HttpSource) -> Header:
    cur = Cursor(src)
    if cur.unpack("I")[0] != GGUF_MAGIC:
        raise ValueError("not a GGUF file")

    (version,) = cur.unpack("I")
    if version & 0xFFFF == 0:
        # big-endian file
        cur.endian = ">"
        version = int.from_bytes(version.to_bytes(4, "little"), "big")
    if version not in READER_SUPPORTED_VERSIONS:
        raise ValueError(f"GGUF version {version} is not supported")

    n_tensors, n_kv = cur.unpack("QQ")

    kv: dict[str, Any] = {}
    for _ in range(n_kv):
        key = cur.read_string()
        kv[key] = read_value(cur, GGUFValueType(cur.unpack("I")[0]))

    tensors: list[TensorInfo] = []
    for _ in range(n_tensors):
        name = cur.read_string()
        (n_dims,) = cur.unpack("I")
        if n_dims > GGML_MAX_DIMS:
            raise ValueError(f"tensor {name} has {n_dims} dimensions, GGML_MAX_DIMS is {GGML_MAX_DIMS}")
        ne = cur.unpack(f"{n_dims}Q")
        type_id, offset = cur.unpack("IQ")
        tensors.append(TensorInfo(name, ne, type_id, offset))

    alignment = kv.get(Keys.General.ALIGNMENT, GGUF_DEFAULT_ALIGNMENT)
    if not isinstance(alignment, int) or alignment <= 0 or alignment & (alignment - 1):
        raise ValueError(f"{Keys.General.ALIGNMENT} is {alignment}, it must be a power of two")

    assert src.size is not None
    return Header(kv, tensors, alignment, -(-cur.pos // alignment) * alignment, src.size)


def tensor_sizes(h: Header) -> tuple[list[int], list[str]]:
    # ggml_nbytes() of each tensor
    order = sorted(range(len(h.tensors)), key=lambda i: h.tensors[i].offset)
    ends = [h.tensors[i].offset for i in order[1:]] + [h.file_size - h.data_start]
    spans = [0] * len(h.tensors)
    for i, end in zip(order, ends):
        spans[i] = end - h.tensors[i].offset

    sizes: list[int] = []
    unknown: dict[int, int] = {}
    misfits: list[str] = []
    for t, span in zip(h.tensors, spans):
        if t.type_id not in GGML_QUANT_SIZES:
            unknown[t.type_id] = unknown.get(t.type_id, 0) + 1
            sizes.append(span)
            continue

        qtype = GGMLQuantizationType(t.type_id)
        block_size, type_size = GGML_QUANT_SIZES[qtype]
        ne0 = t.ne[0] if t.ne else 1
        if ne0 % block_size:
            raise ValueError(f"tensor {t.name}: ne[0] = {ne0} is not a multiple of the {qtype.name} block size {block_size}")
        n_bytes = math.prod(t.ne) // block_size * type_size
        if not n_bytes <= span < n_bytes + h.alignment:
            misfits.append(t.name)
        sizes.append(n_bytes)

    warnings: list[str] = []
    if unknown:
        ids = ", ".join(f"{type_id} ({count} tensors)" for type_id, count in sorted(unknown.items()))
        warnings.append(f"unknown type id {ids}: sized from offsets, each over by < {h.alignment} bytes")
    if misfits:
        warnings.append(f"{len(misfits)} tensors do not fit the file layout (first: {misfits[0]}): the type ids of the file are not the ones of gguf-py, so this BPW is wrong")
    return sizes, warnings


def shard_locations(loc: str, n_split: int) -> list[str]:
    url = urlsplit(loc) if is_url(loc) else None
    path = url.path if url else loc
    m = SHARD_RE.search(path)
    if not m or int(m.group(2)) != n_split:
        raise ValueError(f"{Keys.Split.LLM_KV_SPLIT_COUNT} is {n_split}, but the name does not end in -NNNNN-of-{n_split:05d}.gguf")

    paths = [f"{path[:m.start()]}-{i:05d}-of-{n_split:05d}.gguf" for i in range(1, n_split + 1)]
    return [urlunsplit(url._replace(path=p)) for p in paths] if url else paths


def measure(ref: str, single: bool) -> Model:
    loc = resolve(ref)
    given_src = open_source(loc)
    given_header = read_header(given_src)
    n_split = 1 if single else int(given_header.kv.get(Keys.Split.LLM_KV_SPLIT_COUNT) or 1)
    locations = shard_locations(loc, n_split) if n_split > 1 else [loc]

    model = Model()
    for idx, shard in enumerate(locations):
        if shard == loc:
            src, header = given_src, given_header
        else:
            src = open_source(shard)
            header = read_header(src)

        split_no = header.kv.get(Keys.Split.LLM_KV_SPLIT_NO)
        if n_split > 1 and split_no != idx:
            model.warnings.append(f"{shard}: {Keys.Split.LLM_KV_SPLIT_NO} is {split_no}, expected {idx}")

        sizes, warnings = tensor_sizes(header)
        model.warnings += [f"shard {idx + 1}: {w}" if n_split > 1 else w for w in warnings]
        for t, n_bytes in zip(header.tensors, sizes):
            n_elements = math.prod(t.ne)
            type_name = GGMLQuantizationType(t.type_id).name if t.type_id in GGML_QUANT_SIZES else f"type {t.type_id}"
            stats = model.by_type.setdefault(type_name, [0, 0, 0])
            stats[0] += 1
            stats[1] += n_elements
            stats[2] += n_bytes
            model.n_elements += n_elements
            model.n_bytes += n_bytes

        model.n_shards += 1
        model.n_tensors += len(header.tensors)
        model.n_fetched += src.fetched

    return model


def format_size(n: int) -> str:
    # same units as the llama.cpp model loader
    return f"{n / 1024**2:.2f} MiB" if n < 1024**3 else f"{n / 1024**3:.2f} GiB"


def format_count(n: int) -> str:
    return model_weight_count_rounded_notation(n, min_digits=3) if n >= 1000 else str(n)


def main() -> None:
    parser = argparse.ArgumentParser(description="Print GGUF model's bits per weight (BPW)")
    parser.add_argument("models",          nargs="+", metavar="model", help="GGUF file path, URL or hf://owner/repo[@revision]/path/to/model.gguf")
    parser.add_argument("-s", "--single",  action="store_true",        help="measure only the given file, not the other shards of its split model")
    parser.add_argument("-v", "--verbose", action="store_true",        help="break each model down by tensor type")
    args = parser.parse_args(None if len(sys.argv) > 1 else ["--help"])

    logging.basicConfig(level=logging.INFO)

    print(f"{'BPW':>8}  {'tensor data':>11}  {'weights':>9}  {'tensors':>7}  {'shards':>6}  {'read':>10}  model")  # noqa: NP100
    failed = False
    for ref in args.models:
        try:
            model = measure(ref, args.single)
        except requests.HTTPError as e:
            status = e.response.status_code if e.response is not None else None
            hint = " (missing, gated or private repo: set HF_TOKEN if you have access)" if status in (401, 403) else ""
            logger.error(f"{ref}: {e}{hint}")
            failed = True
            continue
        except (OSError, ValueError, RuntimeError, EOFError) as e:
            logger.error(f"{ref}: {e}")
            failed = True
            continue

        bpw = f"{model.bpw:8.4f}" if model.n_elements else f"{'-':>8}"
        print(f"{bpw}  {format_size(model.n_bytes):>11}  {format_count(model.n_elements):>9}  {model.n_tensors:>7}  {model.n_shards:>6}  {format_size(model.n_fetched):>10}  {ref}")  # noqa: NP100
        if args.verbose and model.n_elements:
            print(f"{'':10}{'type':<8}  {'tensors':>7}  {'weights':>9}  {'share':>6}  {'BPW':>7}  {'bytes':>11}")  # noqa: NP100
            for type_name, (n_tensors, n_elements, n_bytes) in sorted(model.by_type.items(), key=lambda kv: -kv[1][2]):
                type_bpw = 8.0 * n_bytes / n_elements if n_elements else math.nan
                print(f"{'':10}{type_name:<8}  {n_tensors:>7}  {format_count(n_elements):>9}  {n_elements / model.n_elements:6.1%}  {type_bpw:7.4f}  {format_size(n_bytes):>11}")  # noqa: NP100

        for w in model.warnings:
            logger.warning(f"{ref}: {w}")
        if not model.n_elements:
            logger.warning(f"{ref}: no tensors, so no BPW")

    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
