#!/usr/bin/env python3
# Measures a tuning table entry of the internal CUDA/HIP AllReduce (ggml/src/ggml-cuda/allreduce.cu) for one GPU pair:
#   python3 scripts/allreduce-tune.py -d ROCm0,ROCm1 [--bin build/bin/test-backend-allreduce]
# Run it with GGML_CUDA_P2P=1 for the P2P mailbox entry and without it for the host mailbox entry.
# It sweeps GGML_CUDA_AR_BLOCKS x GGML_CUDA_AR_THREADS for every column size of the table, then compares the
# chunked kernel with the copy engine (GGML_CUDA_AR_COPY_THRESHOLD) and prints the entry to paste into the table.

import argparse
import logging
import os
import re
import subprocess
import sys

logger = logging.getLogger("allreduce-tune")

# GGML_CUDA_AR_TUNING_BYTES in allreduce.cu, wire bytes per chunk
COLUMN_BYTES = [4 << 10, 8 << 10, 16 << 10, 32 << 10, 64 << 10, 128 << 10, 256 << 10, 512 << 10, 1 << 20]
MAX_CHUNK_BYTES = COLUMN_BYTES[-1]
COPY_BYTES = [256 << 10, 512 << 10, 1 << 20, 2 << 20, 4 << 20, 8 << 20, 16 << 20, 32 << 20, 64 << 20]
# F16 is sent as is, so the wire size is 2 bytes per element
WIRE_TYPE_SIZE = 2

RE_PERF = re.compile(r"internal\s+f16\s+ne=\s*(\d+)\s.*?([\d.]+) us/run")
RE_INIT = re.compile(r"initialized AllReduce pipeline: .*\((P2P mailbox in uncached VRAM|pinned host)\).*tuning (\w+)")


def run_perf(args, sizes_bytes, blocks=0, threads=0, copy_threshold=0):
    env = dict(os.environ)
    env["GGML_CUDA_AR_BLOCKS"] = str(blocks)
    env["GGML_CUDA_AR_THREADS"] = str(threads)
    env["GGML_CUDA_AR_COPY_THRESHOLD"] = str(copy_threshold)
    cmd = [args.bin, "perf", "-d", args.devices, "-n", "2", "-m", "internal", "-t", "f16",
           "-s", ",".join(str(b // WIRE_TYPE_SIZE) for b in sizes_bytes), "--perf-time", str(args.perf_time)]
    res = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if res.returncode != 0:
        logger.error(res.stdout)
        raise RuntimeError(f"{' '.join(cmd)} failed with exit code {res.returncode}")

    times = {}
    for m in RE_PERF.finditer(res.stdout):
        times[int(m.group(1)) * WIRE_TYPE_SIZE] = float(m.group(2))
    missing = [b for b in sizes_bytes if b not in times]
    if missing:
        logger.error(res.stdout)
        raise RuntimeError(f"no result for {missing} bytes")
    init = RE_INIT.search(res.stdout)
    return times, (init.group(1), init.group(2)) if init else None


def measure(args, sizes_bytes, **kwargs):
    best = None
    info = None
    for _ in range(args.reps):
        times, info = run_perf(args, sizes_bytes, **kwargs)
        best = times if best is None else {b: min(best[b], times[b]) for b in times}
    return best, info


def fmt_bytes(n):
    if n >= 1 << 20 and n % (1 << 20) == 0:
        return f"{n >> 20} MiB"
    return f"{n >> 10} KiB"


def fmt_cpp_bytes(n):
    if n == 0:
        return "0"
    if n % (1 << 20) == 0:
        return f"{n >> 20}*1024*1024"
    if n % (1 << 10) == 0:
        return f"{n >> 10}*1024"
    return str(n)


def main():
    parser = argparse.ArgumentParser(description="Measure a tuning table entry of the internal CUDA/HIP AllReduce")
    parser.add_argument("-d", "--devices", required=True, help="the two devices, e.g. ROCm0,ROCm1")
    parser.add_argument("--bin", default="build/bin/test-backend-allreduce", help="path of test-backend-allreduce")
    parser.add_argument("--blocks", default="1,2,4,8,16,32,64", help="block counts to try (at most 64)")
    parser.add_argument("--threads", default="64,128,256,512,1024", help="threads per block to try (multiples of 64)")
    parser.add_argument("--perf-time", type=float, default=100, help="target time per measurement in ms")
    parser.add_argument("--reps", type=int, default=2, help="repetitions, the fastest one counts")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if len(args.devices.split(",")) != 2:
        parser.error("-d needs exactly two devices")
    blocks_list = [int(x) for x in args.blocks.split(",")]
    threads_list = [int(x) for x in args.threads.split(",")]
    if any(b < 1 or b > 64 for b in blocks_list) or any(t < 64 or t > 1024 or t % 64 != 0 for t in threads_list):
        parser.error("blocks must be in [1, 64], threads a multiple of 64 in [64, 1024]")

    # chunked kernel only, every grid
    sweep = {}
    info = None
    for blocks in blocks_list:
        for threads in threads_list:
            sweep[(blocks, threads)], info = measure(args, COLUMN_BYTES, blocks=blocks, threads=threads)
            row = " ".join(f"{sweep[(blocks, threads)][b]:8.2f}" for b in COLUMN_BYTES)
            logger.info(f"grid {blocks:2d} x {threads:4d}: {row} us")

    if info is None:
        logger.warning("found no pipeline init line, is the internal AllReduce used?")
        mailbox, tuning = "unknown", "unknown"
    else:
        mailbox, tuning = info

    best_grid = []
    for b in COLUMN_BYTES:
        grid = min(sweep, key=lambda g: sweep[g][b])
        best_grid.append(grid)

    # larger messages run as chunks of MAX_CHUNK_BYTES with the grid of the last column
    blocks_max, threads_max = best_grid[-1]
    large = [b for b in COPY_BYTES if b > MAX_CHUNK_BYTES]
    kernel_large, _ = measure(args, large, blocks=blocks_max, threads=threads_max)
    copy, _ = measure(args, COPY_BYTES, copy_threshold=1)
    kernel = {}
    for b in COPY_BYTES:
        if b in kernel_large:
            kernel[b] = kernel_large[b]
        else:
            kernel[b] = sweep[best_grid[COLUMN_BYTES.index(b)]][b]

    # smallest size from which the copy engine is faster at every larger size, 0 = never
    copy_threshold = 0
    for b in reversed(COPY_BYTES):
        if copy[b] >= kernel[b]:
            break
        copy_threshold = b

    logger.info("")
    logger.info(f"mailbox: {mailbox}, current tuning: {tuning}")
    logger.info("")
    logger.info(f"{'size':>8} {'blocks':>6} {'threads':>7} {'us':>9}")
    for b, (blocks, threads) in zip(COLUMN_BYTES, best_grid):
        logger.info(f"{fmt_bytes(b):>8} {blocks:6d} {threads:7d} {sweep[(blocks, threads)][b]:9.2f}")
    logger.info("")
    logger.info(f"{'size':>8} {'kernel us':>10} {'copy us':>10}")
    for b in COPY_BYTES:
        logger.info(f"{fmt_bytes(b):>8} {kernel[b]:10.2f} {copy[b]:10.2f}")
    logger.info("")

    slot = 1 if mailbox.startswith("P2P") else 0
    blocks_cpp = ", ".join(f"{g[0]:2d}" for g in best_grid)
    threads_cpp = ", ".join(f"{g[1]:4d}" for g in best_grid)
    logger.info(f"ggml_cuda_ar_tunings[GGML_CUDA_AR_TUNING_{tuning}][{slot}]:")
    logger.info(f"        {{ {fmt_cpp_bytes(copy_threshold)}, {{ {blocks_cpp} }}, {{ {threads_cpp} }} }},")
    if tuning == "DEFAULT":
        logger.info("this pair uses the DEFAULT entry, add an id for it in ggml_cuda_ar_select_tuning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
