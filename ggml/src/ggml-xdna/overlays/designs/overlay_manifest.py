#!/usr/bin/env -S PYTHONDONTWRITEBYTECODE=1 python3

"""Extract core, lock, shim DMA, and memory-tile band placement from input_with_addresses.mlir into an xdna2-overlay manifest.

Usage: overlay_manifest.py [-o <manifest>] <project_dir> <rows|columns> <m> <k> <n> [<K> <N>]
"""

import re
import sys
from pathlib import Path

COLUMNS = 8      # of the array of this NPU
ROWS = 6
MEMORY_ROWS = 1
KERNELS = ("xdna2_mm_bfp16_s3", "xdna2_mm_bfp16")  # the longer name first: the other one is the start of it


def manifest(project, layout, tile_m, tile_k, tile_n, in_fixed_k, in_fixed_n):
    if layout not in ("rows", "columns"):
        raise RuntimeError("the layout is rows or columns")
    text = (project / "input_with_addresses.mlir").read_text()

    # the parameters of every core say which tile the placer gave to the core of every row and column of the design
    cores = {}
    for match in re.finditer(r"%rtp_(\d+)_(\d+) = aie\.buffer\(%tile_(\d+)_(\d+)\) \{address = (\d+)", text):
        row, column, tile_column, tile_row, address = (int(value) for value in match.groups())
        cores[(row, column)] = [tile_column, tile_row, address]
    # the lock that starts a core is the only one of its tile without a name
    locks = {}
    for match in re.finditer(r"%lock_(\d+)_(\d+) = aie\.lock\(%tile_(\d+)_(\d+), (\d+)\)", text):
        tile_column, tile_row, lock = int(match.group(3)), int(match.group(4)), int(match.group(5))
        if (tile_column, tile_row) in locks:
            raise RuntimeError(f"the tile ({tile_column}, {tile_row}) has more than one lock without a name")
        locks[(tile_column, tile_row)] = lock
    # the streams between the host and the array; split, the halves of B and the tiles of C of the last row of cores
    streams = {}
    split = 1
    pattern = (
        r"aie\.shim_dma_allocation @([ABC])_(L\dL\d)_(\d+)(?:_(\d+))?__shim_alloc\(%shim_noc_tile_(\d+)_0, "
        r"(MM2S|S2MM), (\d+)\)"
    )
    for match in re.finditer(pattern, text):
        name, levels, number, half, column, direction, channel = match.groups()
        if (name == "C") != (direction == "S2MM"):
            raise RuntimeError(f"the stream {name} {number} goes the wrong way")
        number = int(number)
        if half is not None:
            if name != "B" or int(half) > 1:
                raise RuntimeError(f"the stream {match.group(0)} is not understood")
            split = 2
            number = number * 2 + int(half)
        if name == "C" and levels == "L1L3":
            name = "D"
        streams[(name, number)] = (int(column), int(channel))
    if (split == 2) != any(name == "D" for name, _ in streams):
        raise RuntimeError("B comes in halves but no core sends C straight, or the other way round")

    if not cores or not streams:
        raise RuntimeError("no cores or no streams found: is this the project of one of the matrix multiplications?")
    match = re.search(r"%C_L2L3_0__buf0 = aie\.buffer\(.*?: memref<\d+x(bf16|f32|!aiex\.bfp)", text)
    if not match:
        raise RuntimeError("the buffers of C in the memory tiles are not found")
    output = {"bf16": "bf16", "f32": "f32", "!aiex.bfp": "bfp16"}[match.group(1)]
    kernel = next((name for name in KERNELS if re.search(rf"func\.func private @{name}\(", text)), None)
    gdn = 1 if re.search(r"func\.func private @xdna2_gdn_kq\(", text) else 0
    rows_c = 1 if re.search(r"func\.func private @xdna2_mm_bfp16_s3_last_rows\(", text) else 0
    comp_b = 1 if re.search(r"func\.func private @xdna2_mm_comp_step\(", text) else 0
    if kernel is None:
        raise RuntimeError("the kernel of the cores is not one of " + ", ".join(KERNELS))

    lines = [
        "xdna2-overlay 1",
        f"array {COLUMNS} {ROWS} {MEMORY_ROWS}",
        f"kernel {kernel}",
        f"layout {layout}",
        f"tile {tile_m} {tile_k} {tile_n}",
        f"fixed {in_fixed_k} {in_fixed_n}",
        f"output {output}",
        f"split {split}",
    ]
    if gdn:
        lines.append("gdn 1")
    if rows_c:
        lines.append("rows 1")
    if comp_b:
        lines.append("comp 1")
    for (row, column), (tile_column, tile_row, address) in sorted(cores.items()):
        if (tile_column, tile_row) not in locks:
            raise RuntimeError(f"the tile ({tile_column}, {tile_row}) has no lock to start its core")
        lines.append(f"core {row} {column} {tile_column} {tile_row} {address} {locks[(tile_column, tile_row)]}")
    for (name, number), (column, channel) in sorted(streams.items()):
        lines.append(f"stream {name} {number} {column} {channel}")
    if layout == "columns" and in_fixed_k == 0 and in_fixed_n == 0:
        lines.extend(bands(text))
    return "\n".join(lines) + "\n"


def bands(in_text):
    """The lines of the manifest that describe the memory tile that keeps the band of A of every stream."""
    # the buffer of the band: which memory tile, and how many values of 9 bytes for 8 it holds
    buffers = {}
    pattern = r"%A_L3L2_(\d+)__cons__buf0 = aie\.buffer\(%mem_tile_(\d+)_(\d+)\).*?: memref<(\d+)x!aiex\.bfp"
    for match in re.finditer(pattern, in_text):
        stream, column, row, blocks = (int(value) for value in match.groups())
        buffers[stream] = (column, row, blocks * 9 // 4)
    # its two locks
    locks = {}
    for match in re.finditer(r"%A_L3L2_(\d+)__cons__(prod|cons)lock0 = aie\.lock\(%mem_tile_\d+_\d+, (\d+)\)", in_text):
        locks[(int(match.group(1)), match.group(2))] = int(match.group(3))
    ends = {}
    direction = ""
    channel = 0
    for line in in_text.splitlines():
        match = re.search(r"aie\.dma_start\((S2MM|MM2S), (\d+),", line)
        if match:
            direction, channel = match.group(1), int(match.group(2))
            continue
        match = re.search(r"aie\.dma_bd\(%A_L3L2_(\d+)__cons__buf0 .*\{bd_id = (\d+) : i32, next_bd_id = (\d+) : i32\}", line)
        if match:
            stream, descriptor, next_val = (int(value) for value in match.groups())
            if descriptor != next_val:
                raise RuntimeError(f"the band of the stream {stream} of A has more than one buffer descriptor per channel")
            ends[(stream, direction)] = (channel, descriptor)

    lines = []
    capacities = {words for _, _, words in buffers.values()}
    if len(capacities) != 1:
        raise RuntimeError("the bands of A do not all have the same size")
    lines.append(f"capacity {capacities.pop()}")
    for stream in sorted(buffers):
        column, row, _ = buffers[stream]
        channel_in, descriptor_in = ends[(stream, "S2MM")]
        channel_out, descriptor_out = ends[(stream, "MM2S")]
        lines.append(
            f"band {stream} {column} {row} {channel_in} {descriptor_in} {channel_out} {descriptor_out} "
            f"{locks[(stream, 'prod')]} {locks[(stream, 'cons')]}"
        )
    return lines


def main():
    args = sys.argv[1:]
    out_path = None
    if len(args) >= 2 and args[0] == "-o":
        out_path = Path(args[1])
        args = args[2:]
    if len(args) not in (5, 7):
        raise RuntimeError("usage: overlay_manifest.py [-o <manifest>] <project folder> <layout> <m> <k> <n> [<K> <N>]")
    fixed_k, fixed_n = (int(args[5]), int(args[6])) if len(args) == 7 else (0, 0)
    text = manifest(Path(args[0]), args[1], int(args[2]), int(args[3]), int(args[4]), fixed_k, fixed_n)
    if out_path is not None:
        out_path.write_text(text)
        sys.stdout.write(f"written {out_path}\n")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.stderr.write(f"error: {error!r}\n")
        sys.exit(1)
