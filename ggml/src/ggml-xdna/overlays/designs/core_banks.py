#!/usr/bin/env -S PYTHONDONTWRITEBYTECODE=1 python3

"""Relocate per-core AIE2P data-memory buffers across the four 16 KB banks to avoid DMA/core bank conflicts.

Usage: core_banks.py <input_with_addresses.mlir> <output.mlir> [<prj_dir>]
"""

import re
import shutil
import sys
from pathlib import Path

STACK = 3840
BANK = 16384  # bytes of a bank of the data memory of a core
# the new address of every buffer of a core, by the start of its name
addresses = {
    "B_L2L1_": (3840, 21248),   # buf0, buf1
    "C_L1L2_": (13056,),
    "rtp_": (30464,),
    "core_data_": (30496,),  # aligned to 256 bits, as aiecc asks
    "A_L2L1_": (30528, 39744),
    "sums_": (49152,),
}
# the runtime parameters: two words, four with --gdn 1, or up to eight with --comp-b 1, which still end before core_data
sizes = {"B_L2L1_": 9216, "C_L1L2_": 8192, "rtp_": 32, "core_data_": 8, "A_L2L1_": 9216, "sums_": 16384}
MEMORY = 65536


def main():
    if len(sys.argv) not in (3, 4):
        raise RuntimeError("usage: core_banks.py <input_with_addresses.mlir> <output.mlir> [<prj_dir>]")
    src_mlir = Path(sys.argv[1])
    text = src_mlir.read_text()
    pattern = re.compile(
        r'(%(\w+) = aie\.buffer\(%tile_(\d+)_(\d+)\) \{address = )(\d+)( : i32.*?mem_bank = )(\d+)( : i32.*?sym_name = "(\w+)")'
    )
    seen = {}
    moved = 0

    def replace(match):
        nonlocal moved
        name = match.group(9)
        tile = (int(match.group(3)), int(match.group(4)))
        if tile[1] < 2:
            return match.group(0)  # a memory tile
        prefix = next((key for key in addresses if name.startswith(key)), None)
        if prefix is None:
            raise RuntimeError(f"a buffer of a core that is not known: {name}")
        index = 0
        buffer = re.search(r"__buf(\d+)$", name)
        if buffer:
            index = int(buffer.group(1))
        address = addresses[prefix][index]
        seen.setdefault(tile, []).append((address, address + sizes[prefix], name))
        moved += 1
        # the bank it starts in, as aiecc records it
        return match.group(1) + str(address) + match.group(6) + str(address // BANK) + match.group(8)

    new = pattern.sub(replace, text)
    # every core: the same buffers, inside the memory, after the stack, none on top of another
    for tile, buffers in sorted(seen.items()):
        buffers.sort()
        if len(buffers) != 8:
            raise RuntimeError(f"the core {tile} has {len(buffers)} buffers, not 8")
        end = STACK
        for start, stop, name in buffers:
            if start < end or stop > MEMORY:
                raise RuntimeError(f"the buffer {name} of the core {tile} overlaps or does not fit")
            end = stop
    Path(sys.argv[2]).write_text(new)
    if len(sys.argv) == 4:
        dst_prj = Path(sys.argv[3])
        dst_prj.mkdir(parents=True, exist_ok=True)
        objs = sorted(src_mlir.parent.glob("xdna2_*.o"))
        if not objs:
            raise RuntimeError(f"no xdna2_*.o objects found in {src_mlir.parent}")
        for obj in objs:
            shutil.copy2(obj, dst_prj / obj.name)
    sys.stdout.write(f"moved {moved} buffers of {len(seen)} cores\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.stderr.write(f"error: {error!r}\n")
        sys.exit(1)
