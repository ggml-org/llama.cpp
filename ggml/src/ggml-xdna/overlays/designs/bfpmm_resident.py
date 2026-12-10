#!/usr/bin/env -S PYTHONDONTWRITEBYTECODE=1 python3

"""Prompt GEMM and chunked Gated Delta Net AIE2P overlay (xdna2-overlay 1) with resident A bands in memory tiles.

Supports bfp16ebs8 A/B (plus compressed Q6_K 4-in-3 and Q8_0 B when --comp-b 1), f32/bf16/bfp16 C (row-major tile strips when --c-rows 1), and 16-token chunked Gated Delta Net recurrence when --gdn 1.

Usage: bfpmm_resident.py --dev npu2 -M <M> -K <K> -N <N> --xclbin-path <file> --insts-path <file>
"""

import argparse
import sys
from pathlib import Path

import aie.iron as iron
import numpy as np
from ml_dtypes import bfloat16
from aie.dialects.aiex import v8bfp16ebs8
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (
    Buffer,
    CompileTime,
    ExternalFunction,
    In,
    ObjectFifo,
    Out,
    Program,
    Runtime,
    TaskGroup,
    Worker,
    WorkerRuntimeBarrier,
)
from aie.iron.controlflow import range_
from aie.iron.dataflow.objectfifo import ObjectFifoLink
from aie.iron.device import AnyMemTile, Tile, from_name
from aie.utils import config
from aie.utils.hostruntime.argparse import add_compile_args
from aie.utils.hostruntime.cli import run_design_cli

COLS = 8      # columns of the array: streams of A
ROWS = 4      # rows of core tiles: streams of B
DEPTH = 2     # objects of the fifos that do not say otherwise
IN_FLIGHT = 4  # row blocks whose transfers are queued at once
BLOCK = 8     # values that share an exponent
PAIR = 16     # rows, columns and values of K the kernel takes at a time
MEMORY_B = (1, 3, 5, 7)  # with --b-split 2, the memory tile that joins the halves of B of every row of cores
KERNELS = Path(__file__).resolve().parents[2] / "kernels"  # ggml/src/ggml-xdna/kernels
kernels_map = {"2x2": ("xdna2-mm-bfp16.cc", "xdna2_mm_bfp16"), "s3": ("xdna2-mm-bfp16-s3.cc", "xdna2_mm_bfp16_s3")}
GDN_SOURCE = "xdna2-gdn-prompt.cc"
CHUNKS_OUT = 8   # with --gdn 1, chunks whose outputs an object of C holds
GDN_BAND = 6     # objects of the band of a round: the states of the 4 rows, and 2 of work
GDN_OUT = 5      # objects of C a core gives a round with 4 groups: 4 of outputs and the states (one per group + 1)


@iron.jit
def bfp_mm_resident(
        a: In,
        b: In,
        c: Out,
        *,
        m: CompileTime[int] = 512,
        k: CompileTime[int] = 512,
        n: CompileTime[int] = 512,
        tile_m: CompileTime[int] = 64,
        tile_k: CompileTime[int] = 128,
        tile_n: CompileTime[int] = 64,
        compute: CompileTime[bool] = True,
        depth_b: CompileTime[int] = 2,
        in_type_c: CompileTime[str] = "f32",
        kernel: CompileTime[str] = "2x2",
        split_b: CompileTime[int] = 1,
        gdn: CompileTime[bool] = False,
        test: CompileTime[str] = "gemm",
        gdn_rounds: CompileTime[int] = 1,
        gdn_groups: CompileTime[int] = 4,
        gdn_skip: CompileTime[str] = "none",
        rows_c: CompileTime[bool] = False,
        comp_b: CompileTime[bool] = False,
):
    source, name = kernels_map[kernel]
    split = split_b == 2   # B in two halves, and the tiles of C of the last row of cores straight to the host
    rows_joined = ROWS - 1 if split else ROWS   # rows of cores whose tiles of C the memory tile joins
    kernel_source = KERNELS / source
    bfp16 = in_type_c == "bfp16"
    bf16 = in_type_c == "bf16" or bfp16   # C rounded: the sums stay in a buffer of every core
    dtype_c = v8bfp16ebs8 if bfp16 else bfloat16 if bf16 else np.float32
    flags_c = ["-DXDNA2_C_BFP16"] if bfp16 else []
    blocks = m // (tile_m * COLS)        # row blocks: every one is a pass of the whole B through the array
    tiles_k = k // tile_k                  # tiles every core adds up into one tile of C
    tiles_out = n // (tile_n * ROWS)      # tiles of C every core produces in one row block
    blocks_a = tile_m * tile_k // BLOCK    # blocks of 8 values of a tile of A
    blocks_b = tile_k * tile_n // BLOCK    # and of a tile of B
    half_b = blocks_b // 2                  # blocks of half a tile of B
    sums_c = tile_m * tile_n                # sums of a tile of C
    items_c = sums_c // BLOCK if in_type_c == "bfp16" else sums_c  # and the items of its type that hold them
    items_all_c = COLS * blocks * tiles_out * ROWS * items_c    # items of the whole C

    matmul = ExternalFunction(
        name,
        source_file=str(kernel_source),
        arg_types=[
            np.ndarray[(blocks_a,), np.dtype[v8bfp16ebs8]],
            np.ndarray[(blocks_b,), np.dtype[v8bfp16ebs8]],
            np.ndarray[(sums_c,), np.dtype[np.float32]],
            np.int32,
        ],
        include_dirs=[config.cxx_header_path()],
        compile_flags=[f"-DXDNA2_DIM_M={tile_m}", f"-DXDNA2_DIM_K={tile_k}", f"-DXDNA2_DIM_N={tile_n}"] + flags_c,
    )
    # with C rounded, the last tile of K: the same source, built with the other function only
    matmul_last = None
    if bf16:
        matmul_last = ExternalFunction(
            name + ("_last_rows" if rows_c else "_last"),
            source_file=str(kernel_source),
            arg_types=[
                np.ndarray[(blocks_a,), np.dtype[v8bfp16ebs8]],
                np.ndarray[(blocks_b,), np.dtype[v8bfp16ebs8]],
                np.ndarray[(sums_c,), np.dtype[np.float32]],
                np.ndarray[(items_c,), np.dtype[dtype_c]],
            ],
            include_dirs=[config.cxx_header_path()],
            compile_flags=[
                f"-DXDNA2_DIM_M={tile_m}", f"-DXDNA2_DIM_K={tile_k}", f"-DXDNA2_DIM_N={tile_n}", "-DXDNA2_LAST_TILE"
            ] + flags_c + (["-DXDNA2_C_ROWS"] if rows_c else []),
        )
    matmul_comp = None
    if comp_b:
        matmul_comp = ExternalFunction(
            "xdna2_mm_comp_step",
            source_file=str(kernel_source),
            arg_types=[
                np.ndarray[(blocks_a,), np.dtype[v8bfp16ebs8]],
                np.ndarray[(blocks_b,), np.dtype[v8bfp16ebs8]],
                np.ndarray[(items_c,), np.dtype[dtype_c]],
                np.ndarray[(sums_c,), np.dtype[np.float32]],
                np.int32,
                np.int32,
                np.int32,
            ],
            include_dirs=[config.cxx_header_path()],
            compile_flags=[
                f"-DXDNA2_DIM_M={tile_m}", f"-DXDNA2_DIM_K={tile_k}", f"-DXDNA2_DIM_N={tile_n}",
                "-DXDNA2_MM_COMP", "-DXDNA2_C_ROWS", "-O2", "-fno-jump-tables"
            ] + flags_c,
        )
    # with --gdn 1, the recurrence: one object per function of the same source
    gdn_state = gdn_kq = gdn_rest = gdn_state_out = None
    if gdn:
        tile = np.ndarray[(blocks_a,), np.dtype[v8bfp16ebs8]]
        sums = np.ndarray[(sums_c,), np.dtype[np.float32]]
        out = np.ndarray[(items_c,), np.dtype[dtype_c]]

        # --gdn-skip: halves of a chunk left out, to measure what the other and the data take
        skip_map = {"none": [], "both": ["KQ", "REST"]}
        skip_list = [f"-DXDNA2_GDN_SKIP_{piece}" for piece in skip_map.get(gdn_skip, gdn_skip.upper().split(","))]

        def gdn_function(in_name, flag, arg_types, size_opt=False):
            return ExternalFunction(
                in_name,
                source_file=str(KERNELS / GDN_SOURCE),
                arg_types=arg_types,
                include_dirs=[config.cxx_header_path()],
                compile_flags=[flag] + (["-Os"] if size_opt else []) + skip_list,
            )

        gdn_state = gdn_function("xdna2_gdn_state", "-DXDNA2_GDN_STATE", [tile, sums, np.int32, np.int32], comp_b)
        gdn_kq = gdn_function("xdna2_gdn_kq", "-DXDNA2_GDN_KQ", [tile, sums, tile, tile], False)
        gdn_rest = gdn_function("xdna2_gdn_rest", "-DXDNA2_GDN_REST", [tile, sums, tile, out, np.int32], comp_b)
        gdn_state_out = gdn_function("xdna2_gdn_state_out", "-DXDNA2_GDN_STATE_OUT", [sums, out], comp_b)

    # the host buffers, with the shape the walks below index
    type_a = np.ndarray[(m // tile_m, tiles_k * blocks_a), np.dtype[v8bfp16ebs8]]
    if split:
        shape_b = (ROWS * 2, tiles_out * tiles_k * half_b)
        type_c = np.ndarray[(items_all_c,), np.dtype[dtype_c]]
    else:
        shape_b = (ROWS, tiles_out * tiles_k * blocks_b)
        type_c = np.ndarray[(COLS * blocks, tiles_out * ROWS * items_c), np.dtype[dtype_c]]
    type_b = np.ndarray[shape_b, np.dtype[v8bfp16ebs8]]

    type_band_a = np.ndarray[(tiles_k * blocks_a,), np.dtype[v8bfp16ebs8]]
    type_tile_a = np.ndarray[(blocks_a,), np.dtype[v8bfp16ebs8]]
    type_tile_b = np.ndarray[(blocks_b,), np.dtype[v8bfp16ebs8]]
    type_half_b = np.ndarray[(half_b,), np.dtype[v8bfp16ebs8]]
    type_tile_c = np.ndarray[(items_c,), np.dtype[dtype_c]]
    type_column_c = np.ndarray[(items_c * rows_joined,), np.dtype[dtype_c]]
    type_sums = np.ndarray[(sums_c,), np.dtype[np.float32]]
    type_rtp = np.ndarray[(8 if comp_b else 4 if gdn else 2,), np.dtype[np.int32]]

    # split, every transfer has its place: the sixteen input and the sixteen output channels of the shims are all in
    # use, and the placer would put several bands of A in one memory tile (with K = 4096 a band fills 295 of its
    # 512 KB). Row r of cores takes B through the shims of columns 2r and 2r + 1.
    def memory(column):
        return Tile(column, 1) if split else AnyMemTile

    def shim(column):
        return Tile(column, 0) if split else None

    # A: host -> memory tile of the column, a whole band at a time. The memory tile holds one band and sends it
    # once for every tile of C; the cores take it one tile at a time.
    fifos_al3_l2 = []
    fifos_al2_l1 = []
    for col in range(COLS):
        fifo_in = ObjectFifo(type_band_a, name=f"A_L3L2_{col}", depth=1)
        fifo_out = ObjectFifo(
            type_band_a, name=f"A_L2L1_{col}", depth=1, repeat_count=tiles_out, consumer_obj_type=type_tile_a
        )
        ObjectFifoLink(fifo_in.cons(), fifo_out.prod(), tile=memory(col))
        fifos_al3_l2.append(fifo_in)
        fifos_al2_l1.append(fifo_out)

    # B: host -> memory tile -> the eight cores of a row, a tile at a time; split, the memory tile joins the two
    # halves of every tile, each from a shim channel of its own
    fifos_bl3_l2 = []
    fifos_bl2_l1 = []
    for row in range(ROWS):
        if split:
            fifo = ObjectFifo(type_tile_b, name=f"B_L2L1_{row}", depth=depth_b)
            fifos_bl3_l2.extend(
                fifo.prod().join(
                    [0, half_b],
                    tile=Tile(MEMORY_B[row], 1),
                    obj_types=[type_half_b] * 2,
                    names=[f"B_L3L2_{row}_{half}" for half in range(2)],
                    depths=[depth_b] * 2,
                )
            )
            fifos_bl2_l1.append(fifo)
        else:
            fifo = ObjectFifo(type_tile_b, name=f"B_L3L2_{row}", depth=depth_b)
            fifos_bl3_l2.append(fifo)
            fifos_bl2_l1.append(fifo.cons().forward(obj_type=type_tile_b, name=f"B_L2L1_{row}", depth=DEPTH))

    # C: cores -> memory tile -> host: the tiles of C of a column travel together; split, the last row of cores
    # sends its own straight to the host
    fifos_cl2_l3 = []
    fifos_cl1_l3 = []
    fifos_cl1_l2 = [[] for _ in range(ROWS)]
    for col in range(COLS):
        fifo_c = ObjectFifo(type_column_c, name=f"C_L2L3_{col}", depth=DEPTH)
        fifos_cl2_l3.append(fifo_c)
        joined = fifo_c.prod().join(
            [items_c * row for row in range(rows_joined)],
            tile=memory(col),
            obj_types=[type_tile_c] * rows_joined,
            names=[f"C_L1L2_{col}_{row}" for row in range(rows_joined)],
            depths=[1] * rows_joined,
        )
        for row in range(rows_joined):
            fifos_cl1_l2[row].append(joined[row])
        if split:
            fifo_direct = ObjectFifo(type_tile_c, name=f"C_L1L3_{col}", depth=1)
            fifos_cl1_l3.append(fifo_direct)
            fifos_cl1_l2[ROWS - 1].append(fifo_direct)

    # the trip counts reach every core as runtime parameters
    rtps = [
        [Buffer(type_rtp, name=f"rtp_{row}_{col}", use_write_rtp=True) for col in range(COLS)]
        for row in range(ROWS)
    ]
    barriers = [[WorkerRuntimeBarrier() for _ in range(COLS)] for _ in range(ROWS)]
    # with C in bfloat16, the sums of every core stay in a buffer of its own
    sums_list = None
    if bf16:
        sums_list = [[Buffer(type_sums, name=f"sums_{row}_{col}") for col in range(COLS)] for row in range(ROWS)]

    def core(in_a, in_b, out_c, matmul_kernel, rtp, barrier):
        barrier.wait_for_value(1)
        trips_k = rtp[0]
        trips_out = rtp[1]
        # the wait leaves the barrier at 1: step it off, so the next command waits for its own values
        barrier.release_with_value(1)
        for _ in range_(trips_out):
            elem_c = out_c.acquire(1)
            # the first tile of K starts the sums
            elem_a = in_a.acquire(1)
            elem_b = in_b.acquire(1)
            if compute:
                matmul_kernel(elem_a, elem_b, elem_c, 1)
            in_a.release(1)
            in_b.release(1)
            for _ in range_(trips_k):
                elem_a = in_a.acquire(1)
                elem_b = in_b.acquire(1)
                if compute:
                    matmul_kernel(elem_a, elem_b, elem_c, 0)
                in_a.release(1)
                in_b.release(1)
            out_c.release(1)

    def core_bf16(in_a, in_b, out_c, in_sums, matmul_kernel, last_kernel, rtp, barrier):
        barrier.wait_for_value(1)
        trips_middle = rtp[0]
        trips_out = rtp[1]
        barrier.release_with_value(1)
        tiles_bf16(in_a, in_b, out_c, in_sums, matmul_kernel, last_kernel, trips_middle, trips_out)

    # with --gdn 1: the same multiplication, then the rounds of the recurrence (0 of them in a multiplication, and no
    # tile of C in a recurrence)
    def core_gdn(in_row, in_col):
        def core(in_a, in_b, out_c, in_sums, matmul_kernel, last_kernel, state, kq, rest, state_out, rtp, barrier):
            barrier.wait_for_value(1)
            trips_middle = rtp[0]
            trips_out = rtp[1]
            rounds = rtp[2]
            groups = rtp[3]
            barrier.release_with_value(1)
            tiles_bf16(in_a, in_b, out_c, in_sums, matmul_kernel, last_kernel, trips_middle, trips_out)
            for _ in range_(rounds):
                # the states of the round, one object per row of the column: this core keeps the one of its row
                for row_at in range(ROWS):
                    elem_a = in_a.acquire(1)
                    state(elem_a, in_sums, row_at, in_row)
                    in_a.release(1)
                # the two objects of work, kept for the round
                work = in_a.acquire(2)
                for _ in range_(groups):
                    elem_c = out_c.acquire(1)
                    # a chunk is two objects of B, one at a time: holding both would take a third buffer
                    for _ in range_(CHUNKS_OUT):
                        in_val = in_b.acquire(1)
                        kq(in_val, in_sums, work[0], work[1])
                        in_b.release(1)
                        in_val = in_b.acquire(1)
                        rest(in_val, in_sums, work[1], elem_c, 8 * (in_row % 2) + in_col)
                        in_b.release(1)
                    out_c.release(1)
                elem_c = out_c.acquire(1)
                state_out(in_sums, elem_c)
                out_c.release(1)
                in_a.release(2)

        def core_comp(
            in_a, in_b, out_c, in_sums, matmul_kernel, last_kernel, comp_kernel, state, kq, rest, state_out, rtp, barrier
        ):
            barrier.wait_for_value(1)
            trips_middle = rtp[0]
            trips_out = rtp[1]
            rounds = rtp[2]
            groups = rtp[3]
            trips_out_q6_k = rtp[4]
            quads_k = rtp[5]
            trips_out_q8 = rtp[6]
            barrier.release_with_value(1)
            tiles_bf16(in_a, in_b, out_c, in_sums, matmul_kernel, last_kernel, trips_middle, trips_out)
            for _ in range_(trips_out_q6_k):
                elem_c = out_c.acquire(1)
                for quad in range_(quads_k):
                    for sub_step in range_(2):
                        elem_a = in_a.acquire(1)
                        elem_b = in_b.acquire(1)
                        if compute:
                            comp_kernel(elem_a, elem_b, elem_c, in_sums, sub_step, quad, quads_k)
                        in_a.release(1)
                        in_b.release(1)
                    elem_a = in_a.acquire(1)
                    elem_b = in_b.acquire(1)
                    if compute:
                        comp_kernel(elem_a, elem_b, elem_c, in_sums, 2, quad, quads_k)
                    in_a.release(1)
                    elem_a = in_a.acquire(1)
                    if compute:
                        comp_kernel(elem_a, elem_b, elem_c, in_sums, 3, quad, quads_k)
                    in_a.release(1)
                    in_b.release(1)
                out_c.release(1)
            for _ in range_(trips_out_q8):
                elem_c = out_c.acquire(1)
                for tile in range_(quads_k):
                    elem_a = in_a.acquire(1)
                    elem_b = in_b.acquire(1)
                    if compute:
                        comp_kernel(elem_a, elem_b, elem_c, in_sums, 4, tile, quads_k)
                    in_a.release(1)
                    in_b.release(1)
                out_c.release(1)
            for _ in range_(rounds):
                for row_at in range(ROWS):
                    elem_a = in_a.acquire(1)
                    state(elem_a, in_sums, row_at, in_row)
                    in_a.release(1)
                work = in_a.acquire(2)
                for _ in range_(groups):
                    elem_c = out_c.acquire(1)
                    for _ in range_(CHUNKS_OUT):
                        in_val = in_b.acquire(1)
                        kq(in_val, in_sums, work[0], work[1])
                        in_b.release(1)
                        in_val = in_b.acquire(1)
                        rest(in_val, in_sums, work[1], elem_c, 8 * (in_row % 2) + in_col)
                        in_b.release(1)
                    out_c.release(1)
                elem_c = out_c.acquire(1)
                state_out(in_sums, elem_c)
                out_c.release(1)
                in_a.release(2)

        return core_comp if comp_b else core

    def tiles_bf16(in_a, in_b, out_c, in_sums, matmul_kernel, last_kernel, in_trips_middle, in_trips_out):
        for _ in range_(in_trips_out):
            # the first tile of K starts the sums
            elem_a = in_a.acquire(1)
            elem_b = in_b.acquire(1)
            if compute:
                matmul_kernel(elem_a, elem_b, in_sums, 1)
            in_a.release(1)
            in_b.release(1)
            for _ in range_(in_trips_middle):
                elem_a = in_a.acquire(1)
                elem_b = in_b.acquire(1)
                if compute:
                    matmul_kernel(elem_a, elem_b, in_sums, 0)
                in_a.release(1)
                in_b.release(1)
            # the last one writes the tile of C, rounded: only now it is needed, while the previous one may still be
            # on its way out
            elem_c = out_c.acquire(1)
            elem_a = in_a.acquire(1)
            elem_b = in_b.acquire(1)
            if compute:
                last_kernel(elem_a, elem_b, in_sums, elem_c)
            in_a.release(1)
            in_b.release(1)
            out_c.release(1)

    def worker_fn(in_row, in_col):
        common = [
            fifos_al2_l1[in_col].cons(depth=DEPTH), fifos_bl2_l1[in_row].cons(depth=DEPTH), fifos_cl1_l2[in_row][in_col].prod()
        ]
        if gdn:
            kernels_list = [matmul, matmul_last] + ([matmul_comp] if comp_b else [])
            args = common + [sums_list[in_row][in_col]] + kernels_list + [
                gdn_state, gdn_kq, gdn_rest, gdn_state_out, rtps[in_row][in_col], barriers[in_row][in_col]
            ]
            return Worker(core_gdn(in_row, in_col), args, stack_size=0xF00)
        if bf16:
            args = common + [sums_list[in_row][in_col], matmul, matmul_last, rtps[in_row][in_col], barriers[in_row][in_col]]
            return Worker(core_bf16, args, stack_size=0xF00)
        args = common + [matmul, rtps[in_row][in_col], barriers[in_row][in_col]]
        return Worker(core, args, stack_size=0xF00)

    workers_list = Worker.grid(ROWS, COLS, worker_fn)
    workers_list = [worker for row_list in workers_list for worker in row_list]

    def sequence(buffer_a, buffer_b, buffer_c, handles_a, handles_b, handles_c, handles_direct):
        for row in range(ROWS):
            for col in range(COLS):
                # tiles of K that go through the loop of the core (with C in bfloat16 the last one does not either), and
                # tiles of C
                rtps[row][col][0] = tiles_k - (2 if bf16 else 1)
                rtps[row][col][1] = blocks * tiles_out
                if gdn:
                    # no round of the recurrence
                    rtps[row][col][2] = 0
                    rtps[row][col][3] = 0
                if comp_b:
                    rtps[row][col][4] = 0
                    rtps[row][col][5] = 0
                    rtps[row][col][6] = 0
                barriers[row][col].set(1)

        # every walk is one run of consecutive bytes of its buffer
        walk_a = TensorAccessPattern.full((m // tile_m, tiles_k * blocks_a))
        walk_b = TensorAccessPattern.full(shape_b)
        run_joined = tiles_out * rows_joined * items_c   # items of C of a column in a row block, through the memory tile
        run_direct = tiles_out * items_c                 # and of the last row of cores, straight to the host

        def walk_c_fn(column, in_block, direct):
            if not split:
                return TensorAccessPattern.full((COLS * blocks, tiles_out * ROWS * items_c))[column * blocks + in_block]
            run = run_direct if direct else run_joined
            start = COLS * blocks * run_joined if direct else 0
            return TensorAccessPattern(
                (items_all_c,), start + (column * blocks + in_block) * run, [1, 1, 1, run], [0, 0, 0, 1]
            )

        for block, group in TaskGroup.pipelined(blocks, depth=IN_FLIGHT):
            for col in range(COLS):
                handles_c[col].drain(buffer_c, tap=walk_c_fn(col, block, False), wait=True, group=group)
                if split:
                    handles_direct[col].drain(buffer_c, tap=walk_c_fn(col, block, True), wait=True, group=group)
                # the band of A of this column of cores, once: its memory tile repeats it
                handles_a[col].fill(buffer_a, tap=walk_a[block * COLS + col], group=group)
            for stream in range(len(handles_b)):
                # the part of B of this row of cores (or its half), whole, for every row block
                handles_b[stream].fill(buffer_b, tap=walk_b[stream], group=group)

    # --test gdn: A [column][round][6 objects], B [key_head][chunk][2 objects], C [column][round][group + 1][row][8 KB]
    chunks_gdn = gdn_groups * CHUNKS_OUT
    head_blocks = chunks_gdn * 2 * blocks_b
    items_round_c = (gdn_groups + 1) * ROWS * items_c
    type_gdn_a = np.ndarray[(COLS, gdn_rounds * GDN_BAND * blocks_a), np.dtype[v8bfp16ebs8]]
    type_gdn_b = np.ndarray[(2 * gdn_rounds * head_blocks,), np.dtype[v8bfp16ebs8]]
    type_gdn_c = np.ndarray[(COLS, gdn_rounds * items_round_c), np.dtype[dtype_c]]

    def sequence_gdn(buffer_a, buffer_b, buffer_c, handles_a, handles_b, handles_c, handles_direct):
        for row in range(ROWS):
            for col in range(COLS):
                rtps[row][col][0] = 0
                rtps[row][col][1] = 0
                rtps[row][col][2] = gdn_rounds
                rtps[row][col][3] = gdn_groups
                if comp_b:
                    rtps[row][col][4] = 0
                    rtps[row][col][5] = 0
                    rtps[row][col][6] = 0
                barriers[row][col].set(1)
        walk_a = TensorAccessPattern.full((COLS, gdn_rounds * GDN_BAND * blocks_a))
        walk_c = TensorAccessPattern.full((COLS, gdn_rounds * items_round_c))
        for col in range(COLS):
            handles_c[col].drain(buffer_c, tap=walk_c[col], wait=True)
        for col in range(COLS):
            # the bands of all the rounds of the column, one after another: the memory tile takes one at a time
            handles_a[col].fill(buffer_a, tap=walk_a[col])
        for row in range(ROWS):
            walk_b = TensorAccessPattern(
                (2 * gdn_rounds * head_blocks,), (row // 2) * head_blocks, [gdn_rounds, 1, 1, head_blocks],
                [2 * head_blocks, 0, 0, 1]
            )
            handles_b[row].fill(buffer_b, tap=walk_b)

    handles = [
        [fifo.prod(tile=shim(col)) for col, fifo in enumerate(fifos_al3_l2)],
        [fifo.prod(tile=shim(stream)) for stream, fifo in enumerate(fifos_bl3_l2)],
        [fifo.cons(tile=shim(col)) for col, fifo in enumerate(fifos_cl2_l3)],
        [fifo.cons(tile=shim(col)) for col, fifo in enumerate(fifos_cl1_l3)],
    ]
    if test == "gdn":
        runtime = Runtime(sequence_gdn, [type_gdn_a, type_gdn_b, type_gdn_c] + handles)
    else:
        runtime = Runtime(sequence, [type_a, type_b, type_c] + handles)
    return Program(iron.get_current_device(), runtime, workers=workers_list).resolve_program()


def make_argparser():
    parser = argparse.ArgumentParser(prog="NPU matrix multiplication in block floating point with resident bands of A")
    add_compile_args(parser, dev_choices=("npu2",), with_emit_mlir=True)
    parser.add_argument("-M", type=int, default=512)
    parser.add_argument("-K", type=int, default=512)
    parser.add_argument("-N", type=int, default=512)
    parser.add_argument("-m", type=int, default=64)
    parser.add_argument("-k", type=int, default=128)
    parser.add_argument("-n", type=int, default=64)
    parser.add_argument("--compute", type=int, choices=[0, 1], default=1)
    parser.add_argument("--b-depth", type=int, default=2)
    parser.add_argument("--c-type", choices=["f32", "bf16", "bfp16"], default="f32")
    parser.add_argument("--kernel", choices=["2x2", "s3"], default="2x2")
    parser.add_argument("--b-split", type=int, choices=[1, 2], default=1)
    parser.add_argument("--gdn", type=int, choices=[0, 1], default=0)
    parser.add_argument("--test", choices=["gemm", "gdn"], default="gemm")
    parser.add_argument("--gdn-rounds", type=int, default=1)
    parser.add_argument("--gdn-groups", type=int, default=4)
    parser.add_argument("--c-rows", type=int, choices=[0, 1], default=0)
    parser.add_argument("--comp-b", type=int, choices=[0, 1], default=0)
    parser.add_argument(
        "--gdn-skip",
        default="none",
        help="none, both, or a comma separated list of kq, rest, split, products, gamma, head, decay, update",
    )
    return parser


def validate(in_opts):
    if min(in_opts.M, in_opts.K, in_opts.N, in_opts.m, in_opts.k, in_opts.n) < 1:
        sys.exit("every size must be positive")
    if in_opts.m % PAIR or in_opts.k % PAIR or in_opts.n % PAIR:
        sys.exit(f"m, k and n must be multiples of {PAIR}")
    if in_opts.M % (in_opts.m * COLS) != 0:
        sys.exit(f"M must be a multiple of m * {COLS}")
    if in_opts.K % in_opts.k != 0:
        sys.exit("K must be a multiple of k")
    if in_opts.N % (in_opts.n * ROWS) != 0:
        sys.exit(f"N must be a multiple of n * {ROWS}")
    if in_opts.c_type != "f32" and in_opts.K // in_opts.k < 2:
        sys.exit("with C rounded, K must be two tiles at least: the first and the last are different calls")
    if in_opts.N // (in_opts.n * ROWS) > 63:
        sys.exit("a memory tile repeats a band 63 times at most (its locks count to 63): N / n / 4 is too large")
    if in_opts.gdn and (in_opts.c_type != "bf16" or in_opts.b_split != 1 or (in_opts.m, in_opts.k, in_opts.n) != (64, 128, 64)):
        sys.exit(
            "the recurrence wants C in bfloat16 (its state goes in the sums), B in one piece and tiles of 64 x 128 x 64"
        )
    if in_opts.c_rows and (in_opts.kernel != "s3" or in_opts.c_type != "bf16" or in_opts.b_split != 1):
        sys.exit("--c-rows 1 wants --kernel s3, C in bfloat16 and B in one piece")
    if in_opts.comp_b and (not in_opts.gdn or not in_opts.c_rows):
        sys.exit("--comp-b 1 wants --gdn 1 and --c-rows 1")
    if in_opts.test == "gdn":
        if not in_opts.gdn:
            sys.exit("--test gdn needs --gdn 1")
        if in_opts.K != GDN_BAND * in_opts.k or in_opts.N != in_opts.n * ROWS:
            sys.exit(f"--test gdn wants -K {GDN_BAND * in_opts.k} -N {in_opts.n * ROWS}: a band of {GDN_BAND} tiles, sent once")
        if in_opts.gdn_rounds < 1 or in_opts.gdn_groups < 1:
            sys.exit("--gdn-rounds and --gdn-groups must be positive")


def compile_kwargs(in_opts):
    return dict(
        m=in_opts.M,
        k=in_opts.K,
        n=in_opts.N,
        tile_m=in_opts.m,
        tile_k=in_opts.k,
        tile_n=in_opts.n,
        compute=bool(in_opts.compute),
        depth_b=in_opts.b_depth,
        in_type_c=in_opts.c_type,
        kernel=in_opts.kernel,
        split_b=in_opts.b_split,
        gdn=bool(in_opts.gdn),
        test=in_opts.test,
        gdn_rounds=in_opts.gdn_rounds,
        gdn_groups=in_opts.gdn_groups,
        gdn_skip=in_opts.gdn_skip,
        rows_c=bool(in_opts.c_rows),
        comp_b=bool(in_opts.comp_b),
    )


def run_and_verify(in_opts):
    sys.exit("design is compile-only")


def main():
    opts = make_argparser().parse_args()
    run_design_cli(
        bfp_mm_resident,
        opts,
        compile_kwargs=compile_kwargs,
        run_and_verify=run_and_verify,
        # the whole array: without n_cols=None the device is the one-column variant
        device=lambda in_opts: from_name(in_opts.dev, n_cols=None),
        validate=validate,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.stderr.write(f"error: {error!r}\n")
        sys.exit(1)
