#!/usr/bin/env -S PYTHONDONTWRITEBYTECODE=1 python3

"""Write the xdna2-moe 1 manifest from an mlir-aie build of moe_experts.py (see xdna_moe_overlay in xdna-moe.h).

Usage: moe_manifest.py <project_dir> <manifest>
"""

import re
import sys
from pathlib import Path

COLUMNS = 8
ROWS = 6
MEMORY_ROWS = 1
KERNEL = "xdna2_moe_gemv"
OBJECT_BYTES = 9216
CORE_BYTES = 4608
ROWS_MAX = 24
CHUNKS_MAX = 1136
SEGMENTS = 2


def manifest_fn(project):
    text = (project / "input_with_addresses.mlir").read_text()
    if not re.search(rf"func\.func private @{KERNEL}\(", text):
        raise RuntimeError(f"the kernel {KERNEL} is not in the build: is this a build of moe_experts.py?")
    if "cascade" not in text:
        raise RuntimeError("the build has no cascade between the cores of a pair")
    streams_map = {}
    pattern = r"aie\.shim_dma_allocation @([WY])_(\d+)__shim_alloc\(%shim_noc_tile_(\d+)_0, (MM2S|S2MM), (\d+)\)"
    for match in re.finditer(pattern, text):
        name, number, column, direction, channel = match.groups()
        if (name == "Y") != (direction == "S2MM"):
            raise RuntimeError(f"the stream {name} {number} goes the wrong way")
        streams_map[(name, int(number))] = (int(column), int(channel))
    streams = len([key for key in streams_map if key[0] == "W"])
    if streams != 16 or any((name, stream) not in streams_map for name in "WY" for stream in range(streams)):
        raise RuntimeError("the streams W and Y do not match")
    match_x = re.search(rf"func\.func private @{KERNEL}\(memref<(\d+)xui8>", text)
    match_chain = re.search(r"func\.func private @xdna2_moe_finish\([^)]*memref<(\d+)xf32>", text)
    if not match_x or not match_chain:
        raise RuntimeError("the buffers of X or of the gate of the cores are not found")
    kept_x = int(match_x.group(1))
    room_x = kept_x - CORE_BYTES
    chain_floats = int(match_chain.group(1))
    lines = [
        "xdna2-moe 1",
        f"array {COLUMNS} {ROWS} {MEMORY_ROWS}",
        f"kernel {KERNEL}",
        f"object {OBJECT_BYTES} {CORE_BYTES}",
        f"x {kept_x} {room_x}",
        f"rows {ROWS_MAX}",
        f"chunks {CHUNKS_MAX}",
        f"segments {SEGMENTS}",
        f"chain {chain_floats}",
        "formats bfp16 q4k q5k q6k q8_0 q5_1",
    ]
    for (name, number), (column, channel) in sorted(streams_map.items()):
        lines.append(f"stream {name} {number} {column} {channel}")
    return "\n".join(lines) + "\n"


def main():
    if len(sys.argv) != 3:
        raise RuntimeError("usage: moe_manifest.py <project folder> <manifest>")
    manifest = manifest_fn(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(manifest)
    sys.stdout.write(f"written {sys.argv[2]}\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.stderr.write(f"error: {error!r}\n")
        sys.exit(1)
