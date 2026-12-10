#!/usr/bin/env -S PYTHONDONTWRITEBYTECODE=1 python3

"""Write the xdna2-gemv 9 manifest from an mlir-aie build of gemv_chain.py (see xdna_chain_overlay in xdna-chain.h).

Usage: gemv_chain_manifest.py <project_dir> <manifest>
"""

import re
import sys
from pathlib import Path

COLUMNS = 8
ROWS = 6
MEMORY_ROWS = 1
KERNEL = "xdna2_chain_gemv"
OBJECT_BYTES = 9216
CORE_BYTES = 4608
SEGMENTS = 2      # as gemv_chain.py runs them
PHASES = 4


def manifest_fn(project):
    text = (project / "input_with_addresses.mlir").read_text()
    if not re.search(rf"func\.func private @{KERNEL}\(", text):
        raise RuntimeError(f"the kernel {KERNEL} is not in the build: is this a build of gemv_chain.py?")
    if "cascade" not in text:
        raise RuntimeError("the build has no cascade between the cores of a pair")
    if not re.search(r"func\.func private @xdna2_chain_conv\(", text):
        raise RuntimeError("the build has no phase of linear attention (version 9): is it a build of an older gemv_chain.py?")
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
    match = re.search(rf"func\.func private @{KERNEL}\(memref<(\d+)xui8>", text)
    if not match:
        raise RuntimeError("the buffer of X of the cores is not found")
    kept_x = int(match.group(1))
    lines = [
        "xdna2-gemv 9",
        f"array {COLUMNS} {ROWS} {MEMORY_ROWS}",
        f"kernel {KERNEL}",
        f"object {OBJECT_BYTES} {CORE_BYTES}",
        f"x {kept_x}",
        f"segments {SEGMENTS}",
        f"phases {PHASES}",
        "formats bfp16 q4k q5k q6k q8_0",
    ]
    for (name, number), (column, channel) in sorted(streams_map.items()):
        lines.append(f"stream {name} {number} {column} {channel}")
    return "\n".join(lines) + "\n"


def main():
    if len(sys.argv) != 3:
        raise RuntimeError("usage: gemv_chain_manifest.py <project folder> <manifest>")
    manifest = manifest_fn(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(manifest)
    sys.stdout.write(f"written {sys.argv[2]}\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.stderr.write(f"error: {error!r}\n")
        sys.exit(1)
