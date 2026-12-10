#!/usr/bin/env -S PYTHONDONTWRITEBYTECODE=1 python3

"""Chained AIE2P overlay for token generation and linear-attention recurrence (xdna2-gemv 9).

Computes up to 4 chained phases per command across 16 input streams and 32 cores (even/odd core pairs split K and reduce over cascade), supporting bfp16, Q4_K, Q5_K, Q6_K, and Q8_0 weights, RMS norm prologues, residual/SwiGLU epilogues, and Gated Delta Net recurrence (see kernels/xdna2-gemv-chain.cc).

Usage: gemv_chain.py --dev npu2 --xclbin-path <file> --insts-path <file> [--test single|ffn|gdn|la]
"""

import argparse
import sys
from pathlib import Path

import aie.iron as iron
import numpy as np
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (
    Buffer,
    CascadeFlow,
    CompileTime,
    ExternalFunction,
    In,
    ObjectFifo,
    Out,
    Program,
    Runtime,
    TaskGroup,
    Worker,
)
from aie.iron.controlflow import range_
from aie.iron.device import Tile, from_name
from aie.utils import config
from aie.utils.hostruntime.argparse import add_compile_args
from aie.utils.hostruntime.cli import run_design_cli

COLS = 8          # columns of the array
CHANNELS = 2      # input channels of a shim: streams of a column
STREAMS = COLS * CHANNELS
OBJECT_BYTES = 9216  # bytes of an object of a stream
CORE_BYTES = 4608    # and of a core: half of it
OUTPUTS = 32      # outputs of a block
TILE_K = 256       # values of K of a tile
SUMS = 256        # 32-bit floats of the sums of a block: 4 groups of 8 outputs by 8 rows
ROW = 32          # and of an object of Y: one row of them, [4 groups][8 outputs]
SEGMENTS = 2      # segments per phase (table holds up to 4; keep core program <= 16 KB)
PHASES = 4        # phases of a command
PARAMS_COLUMNS = 32
KEPT_X = 7 * 4608  # bytes of X a core keeps (its half of K)
STAGE = 2304 + 64 + 2048 + 2048 + 1792  # tile X, counters, sub-block factors/bases, and carried piece
CHAIN = 1728      # floats of the residual (320), h (320) and the gate (1088) of the epilogues
CHUNK = CORE_BYTES // 4  # floats of X of a core in an object
KERNEL = Path(__file__).resolve().parents[2] / "kernels" / "xdna2-gemv-chain.cc"  # ggml/src/ggml-xdna/kernels
# the recurrence of a layer of linear attention (version 8): one head of 128 values per core, its state of 128 rows of
# 128 floats through W, 9 rows to an object of a core and 15 objects a head (the last one with 2 rows and padding)
GDN_DIM = 128
GDN_ROWS = CORE_BYTES // (GDN_DIM * 4)            # 9
GDN_OBJECTS_HEAD = (GDN_DIM + GDN_ROWS - 1) // GDN_ROWS  # 15
GDN_OBJECTS_ITEM = 24                              # item of a phase: objects of the state of a core (0: no recurrence)
GDN_HEADS = 2 * STREAMS                          # heads of the gdn test: one per core
GDN_PAD = 1024                                    # floats of room after the states: the last object reads 7 rows past
LA_ITEM = 26                                      # item of a phase: 1 in a phase of linear attention (version 9)
LA_OBJECTS = 3                                    # and the objects of its prologue
formats = {"bfp16": (0, 2304), "q4k": (1, 1152), "q5k": (2, 1408), "q6k": (3, 1696), "q8_0": (4, 2176)}  # number, bytes of a piece


# the feed-forward test: K and N of the three phases (the second has two segments of N, the gate and the up)
FFN = ((4096, 2560), (2560, 9216), (9216, 2560))


def ffn_layout():
    # objects of every stream in the three parts of In, and floats of the three Y in Out
    (k1, n1), (k2, n2), (k3, n3) = FFN
    part1 = 1 + 1 + objects_x(k1) + objects_per_segment("q4k", k1, n1 // STREAMS // OUTPUTS)
    part2 = objects_x(k2) + 2 * objects_per_segment("q4k", k2, n2 // STREAMS // OUTPUTS)
    part3 = objects_per_segment("q4k", k3, n3 // STREAMS // OUTPUTS)
    y1 = n1 // OUTPUTS * ROW
    y2 = 2 * n2 // OUTPUTS * ROW
    y3 = n3 // OUTPUTS * ROW
    return part1, part2, part3, y1, y2, y3


def tiles_per_core(k):
    return k // TILE_K // 2


def objects_x(k):
    # objects of X in floats of a core, one row
    return (k // 2 + CHUNK - 1) // CHUNK


def objects_per_segment(format_val, k, in_blocks):
    bytes_val = in_blocks * 4 * tiles_per_core(k) * formats[format_val][1]
    return (bytes_val + CORE_BYTES - 1) // CORE_BYTES


@iron.jit
def gemv_chain(
        in_val: In,
        out: Out,
        *,
        k: CompileTime[int] = 2560,
        n: CompileTime[int] = 2560,
        format_val: CompileTime[str] = "q4k",
        compute: CompileTime[bool] = True,
        gemv_os: CompileTime[bool] = True,
        test: CompileTime[str] = "single",
):
    blocks = n // STREAMS // OUTPUTS  # blocks of every stream in the test command
    objects_stream = 1 + objects_x(k) + objects_per_segment(format_val, k, blocks)
    out_floats = STREAMS * blocks * ROW
    if test == "ffn":
        part1, part2, part3, y1, y2, y3 = ffn_layout()
        objects_stream = part1 + part2 + part3
        out_floats = y1 + y2 + y3 + 2 * CHUNK  # and room past the end for the reads of the last chunks
    if test == "gdn":
        objects_stream = 2                  # the parameters and the inputs of the heads: the states come from their buffer
        out_floats = GDN_HEADS * GDN_DIM    # the outputs of the heads, [head][128]
    if test == "la":
        objects_stream = 1 + LA_OBJECTS     # the parameters and the prologue: the states come from their buffer
        out_floats = GDN_HEADS * GDN_DIM    # the outputs of the heads after their gated norm, [head][128]
    type_state = np.ndarray[(GDN_HEADS * GDN_DIM * GDN_DIM + GDN_PAD,), np.dtype[np.float32]]
    type_object = np.ndarray[(OBJECT_BYTES,), np.dtype[np.uint8]]
    type_core = np.ndarray[(CORE_BYTES,), np.dtype[np.uint8]]
    type_sums = np.ndarray[(SUMS,), np.dtype[np.float32]]
    type_row = np.ndarray[(ROW,), np.dtype[np.float32]]
    type_kept_x = np.ndarray[(KEPT_X,), np.dtype[np.uint8]]
    type_stage = np.ndarray[(STAGE,), np.dtype[np.uint8]]
    type_chain = np.ndarray[(CHAIN,), np.dtype[np.float32]]
    type_params = np.ndarray[(PHASES + 1, PARAMS_COLUMNS), np.dtype[np.int32]]
    type_in = np.ndarray[(STREAMS, objects_stream * OBJECT_BYTES), np.dtype[np.uint8]]
    type_out = np.ndarray[(out_floats,), np.dtype[np.float32]]

    def kernel(name, define, args, flags=()):
        return ExternalFunction(
            name,
            source_file=str(KERNEL),
            arg_types=args,
            include_dirs=[config.cxx_header_path()],
            compile_flags=[f"-DXDNA2_CHAIN_{define}"] + list(flags),
        )

    kernel_params = kernel("xdna2_chain_params", "PARAMS", [type_core, type_params, type_stage])
    kernel_phase = kernel("xdna2_chain_phase", "PHASE", [type_stage, type_params])
    kernel_prologue = kernel(
        "xdna2_chain_prologue",
        "PROLOGUE",
        [type_core, type_kept_x, type_stage, type_chain, type_params, np.int32],
        ["-Os"],
    )
    kernel_gemv = kernel(
        "xdna2_chain_gemv",
        "GEMV",
        [type_kept_x, type_core, type_sums, type_stage, type_params, np.int32, np.int32, np.int32, np.int32],
        ([] if compute else ["-DXDNA2_CHAIN_NO_COMPUTE"]) + (["-Os"] if gemv_os else []),
    )
    kernel_send = kernel("xdna2_chain_send", "SEND", [type_sums, type_stage])
    kernel_finish = kernel("xdna2_chain_finish", "FINISH", [type_sums, type_stage, type_chain, type_params])
    kernel_emit = kernel("xdna2_chain_emit", "EMIT", [type_row, type_sums, type_stage])
    kernel_gdn0 = kernel(
        "xdna2_chain_gdn0",
        "GDN0",
        [type_core, type_kept_x, type_sums, type_stage, type_params],
        [] if compute else ["-DXDNA2_CHAIN_NO_COMPUTE"],
    )
    kernel_gdn1 = kernel(
        "xdna2_chain_gdn1",
        "GDN1",
        [type_core, type_kept_x, type_sums, type_stage, type_params],
        [] if compute else ["-DXDNA2_CHAIN_NO_COMPUTE"],
    )
    kernel_gdn_emit = kernel("xdna2_chain_gdn_emit", "GDN_EMIT", [type_row, type_core, type_sums, type_stage])
    kernel_conv = kernel(
        "xdna2_chain_conv", "CONV", [type_kept_x, type_params], [] if compute else ["-DXDNA2_CHAIN_NO_COMPUTE"]
    )
    kernel_conv_recv = kernel(
        "xdna2_chain_conv_recv",
        "CONV_RECV",
        [type_kept_x, type_params],
        [] if compute else ["-DXDNA2_CHAIN_NO_COMPUTE"],
    )

    # Core 0 and core 1 share the same segment loops; params[4, 1] signals block completion or GDN emitted objects.
    def core0_fn(
        in_w,
        out_y,
        kept_x,
        stage,
        chain,
        params,
        sums,
        params_kernel,
        phase_kernel,
        prologue_kernel,
        gemv_kernel,
        finish_kernel,
        emit_kernel,
        gdn_kernel,
        gdn_emit_kernel,
        conv_recv_kernel,
    ):
        elem_w = in_w.acquire(1)
        params_kernel(elem_w, params, stage)
        in_w.release(1)
        for phase in range_(params[PHASES, 0]):
            phase_kernel(stage, params)
            for _ in range_(params[phase, 1]):
                elem_w = in_w.acquire(1)
                if compute:
                    prologue_kernel(elem_w, kept_x, stage, chain, params, 0)
                in_w.release(1)
            for _ in range_(params[phase, LA_ITEM]):
                conv_recv_kernel(kept_x, params)
            for segment in range(SEGMENTS):
                for _ in range_(params[phase, 9 + 4 * segment]):
                    elem_w = in_w.acquire(1)
                    gemv_kernel(
                        kept_x, elem_w, sums, stage, params, params[phase, 2],
                        params[phase, 10 + 4 * segment], params[phase, 3], params[phase, 8 + 4 * segment],
                    )
                    for _ in range_(params[PHASES, 1]):
                        finish_kernel(sums, stage, chain, params)
                        for _ in range_(params[phase, 2]):
                            elem_y = out_y.acquire(1)
                            emit_kernel(elem_y, sums, stage)
                            out_y.release(1)
                        gemv_kernel(
                            kept_x, elem_w, sums, stage, params, params[phase, 2],
                            params[phase, 10 + 4 * segment], params[phase, 3], params[phase, 8 + 4 * segment],
                        )
                    in_w.release(1)
            for _ in range_(params[phase, GDN_OBJECTS_ITEM]):
                elem_w = in_w.acquire(1)
                for _ in range_(GDN_ROWS):
                    gdn_kernel(elem_w, kept_x, sums, stage, params)
                    for _ in range_(params[PHASES, 1]):
                        elem_y = out_y.acquire(1)
                        gdn_emit_kernel(elem_y, elem_w, sums, stage)
                        out_y.release(1)
                in_w.release(1)

    def core1_fn(
        in_w, kept_x, stage, chain, params, sums, params_kernel, phase_kernel, prologue_kernel, gemv_kernel,
        send_kernel, gdn_kernel, conv_kernel,
    ):
        elem_w = in_w.acquire(1)
        params_kernel(elem_w, params, stage)
        in_w.release(1)
        for phase in range_(params[PHASES, 0]):
            phase_kernel(stage, params)
            for _ in range_(params[phase, 1]):
                elem_w = in_w.acquire(1)
                if compute:
                    prologue_kernel(elem_w, kept_x, stage, chain, params, 1)
                in_w.release(1)
            for _ in range_(params[phase, LA_ITEM]):
                conv_kernel(kept_x, params)
            for segment in range(SEGMENTS):
                for _ in range_(params[phase, 9 + 4 * segment]):
                    elem_w = in_w.acquire(1)
                    gemv_kernel(
                        kept_x, elem_w, sums, stage, params, params[phase, 2],
                        params[phase, 10 + 4 * segment], params[phase, 3], params[phase, 8 + 4 * segment],
                    )
                    for _ in range_(params[PHASES, 1]):
                        send_kernel(sums, stage)
                        gemv_kernel(
                            kept_x, elem_w, sums, stage, params, params[phase, 2],
                            params[phase, 10 + 4 * segment], params[phase, 3], params[phase, 8 + 4 * segment],
                        )
                    in_w.release(1)
            for _ in range_(params[phase, GDN_OBJECTS_ITEM]):
                elem_w = in_w.acquire(1)
                for _ in range_(GDN_ROWS):
                    gdn_kernel(elem_w, kept_x, sums, stage, params)
                in_w.release(1)

    fifos_w = []
    fifos_y = []
    workers = []
    for col in range(COLS):
        for channel in range(CHANNELS):
            stream = col * CHANNELS + channel
            fifo_w = ObjectFifo(type_object, name=f"W_{stream}", depth=2)
            fifo_y = ObjectFifo(type_row, name=f"Y_{stream}", depth=2)
            fifos_w.append(fifo_w)
            fifos_y.append(fifo_y)
            # the memory tile of the column: the first half of every object to core 0, the second half to core 1
            halves = fifo_w.cons().split(
                [0, CORE_BYTES],
                tile=Tile(col, 1),
                obj_types=[type_core, type_core],
                names=[f"W_{stream}_0", f"W_{stream}_1"],
                depths=[2, 2],
            )
            row0 = 2 + 2 * channel
            core0_list = [
                Buffer(type_kept_x, name=f"x_{stream}_0"),
                Buffer(type_stage, name=f"stage_{stream}_0"),
                Buffer(type_chain, name=f"chain_{stream}_0"),
                Buffer(type_params, name=f"params_{stream}_0"),
                Buffer(type_sums, name=f"sums_{stream}_0"),
            ]
            core1_list = [
                Buffer(type_kept_x, name=f"x_{stream}_1"),
                Buffer(type_stage, name=f"stage_{stream}_1"),
                Buffer(type_chain, name=f"chain_{stream}_1"),
                Buffer(type_params, name=f"params_{stream}_1"),
                Buffer(type_sums, name=f"sums_{stream}_1"),
            ]
            worker0 = Worker(
                core0_fn,
                [halves[0].cons(), fifo_y.prod()]
                + core0_list
                + [
                    kernel_params,
                    kernel_phase,
                    kernel_prologue,
                    kernel_gemv,
                    kernel_finish,
                    kernel_emit,
                    kernel_gdn0,
                    kernel_gdn_emit,
                    kernel_conv_recv,
                ],
                tile=Tile(col, row0),
                stack_size=0xF00,
            )
            worker1 = Worker(
                core1_fn,
                [halves[1].cons()]
                + core1_list
                + [kernel_params, kernel_phase, kernel_prologue, kernel_gemv, kernel_send, kernel_gdn1, kernel_conv],
                tile=Tile(col, row0 + 1),
                stack_size=0xF00,
            )
            CascadeFlow(worker1, worker0)
            workers += [worker0, worker1]

    def linear(total, offset, in_count):
        return TensorAccessPattern((total,), offset, [1, 1, 1, in_count], [0, 0, 0, 1])

    def x_from_y(base, k):
        # Gather next-phase X halves from 1-row Y starting at base (1152 floats per half, 8 floats at a time).
        return TensorAccessPattern((out_floats,), base, [objects_x(k), 2, CHUNK // 8, 8], [CHUNK, k // 2, 8, 1])

    def sequence(buffer_in, buffer_out, handles_w, handles_y):
        total_in = STREAMS * objects_stream * OBJECT_BYTES
        if test != "ffn":
            for stream in range(STREAMS):
                handles_y[stream].drain(
                    buffer_out,
                    tap=linear(out_floats, stream * blocks * ROW, blocks * ROW),
                    wait=True,
                )
            for stream in range(STREAMS):
                handles_w[stream].fill(
                    buffer_in,
                    tap=linear(total_in, stream * objects_stream * OBJECT_BYTES, objects_stream * OBJECT_BYTES),
                )
            return
        (k1, n1), (k2, n2), (k3, n3) = FFN
        blocks1 = n1 // STREAMS // OUTPUTS
        blocks2 = n2 // STREAMS // OUTPUTS
        blocks3 = n3 // STREAMS // OUTPUTS
        parts = [(0, part1), (part1, part2), (part1 + part2, part3)]
        for phase in range(3):
            group = TaskGroup()
            for stream in range(STREAMS):
                if phase == 0:
                    tap = linear(out_floats, stream * blocks1 * ROW, blocks1 * ROW)
                elif phase == 1:
                    # [segment][stream][block]: the gate, then the up
                    tap = TensorAccessPattern(
                        (out_floats,), y1 + stream * blocks2 * ROW, [1, 1, 2, blocks2 * ROW],
                        [0, 0, STREAMS * blocks2 * ROW, 1],
                    )
                else:
                    tap = linear(out_floats, y1 + y2 + stream * blocks3 * ROW, blocks3 * ROW)
                handles_y[stream].drain(buffer_out, tap=tap, wait=True, group=group)
            for stream in range(STREAMS):
                if phase == 1:
                    handles_w[stream].fill(buffer_out, tap=x_from_y(0, k2), group=group)
                elif phase == 2:
                    handles_w[stream].fill(buffer_out, tap=x_from_y(y1 + y2 // 2, k3), group=group)
                first, count = parts[phase]
                handles_w[stream].fill(
                    buffer_in,
                    tap=linear(total_in, (stream * objects_stream + first) * OBJECT_BYTES, count * OBJECT_BYTES),
                    group=group,
                )
            group.finish()

    def sequence_gdn(buffer_in, buffer_out, buffer_state, handles_w, handles_y):
        # One phase of the recurrence over 32 heads, head 2s + c on core c of stream s. The input of a stream: the
        # parameters and the inputs of its two heads (an object), then the objects of the states, [rows 9o to 9o + 8 of
        # head 2s | the same rows of head 2s + 1] for o from 0 to 14 (rows from 128 on are the padding of the last object,
        # read from the head after it). Its Y: row j of head 2s and row j of head 2s + 1 for j from 0 to 127, which go back
        # where they came from, and then the outputs of both heads.
        total_in = STREAMS * objects_stream * OBJECT_BYTES
        total_state = GDN_HEADS * GDN_DIM * GDN_DIM + GDN_PAD
        head_floats = GDN_DIM * GDN_DIM
        for stream in range(STREAMS):
            handles_y[stream].drain(
                buffer_state,
                tap=TensorAccessPattern(
                    (total_state,), 2 * stream * head_floats, [1, GDN_DIM, 2, GDN_DIM],
                    [0, GDN_DIM, head_floats, 1],
                ),
                wait=True,
            )
            handles_y[stream].drain(buffer_out, tap=linear(out_floats, 2 * stream * GDN_DIM, 2 * GDN_DIM), wait=True)
        for stream in range(STREAMS):
            handles_w[stream].fill(
                buffer_in,
                tap=linear(total_in, stream * objects_stream * OBJECT_BYTES, objects_stream * OBJECT_BYTES),
            )
            handles_w[stream].fill(
                buffer_state,
                tap=TensorAccessPattern(
                    (total_state,), 2 * stream * head_floats, [GDN_OBJECTS_HEAD, 2, GDN_ROWS, GDN_DIM],
                    [GDN_ROWS * GDN_DIM, head_floats, GDN_DIM, 1],
                ),
            )

    def sequence_la(buffer_in, buffer_out, buffer_state, handles_w, handles_y):
        # One phase of a layer of linear attention over 32 value heads, head s on core 0 and head s + 16 on core 1 of
        # stream s. The input of a stream: the parameters and the 3 objects of the prologue, then the objects of the
        # states, [rows 9o to 9o + 8 of head s | the same rows of head s + 16] for o from 0 to 14. Its Y: row j of head s
        # and row j of head s + 16 for j from 0 to 127, back where they came from, and then the outputs of both heads after
        # their gated norm, to heads s and s + 16 of Out.
        total_in = STREAMS * objects_stream * OBJECT_BYTES
        total_state = GDN_HEADS * GDN_DIM * GDN_DIM + GDN_PAD
        head_floats = GDN_DIM * GDN_DIM
        pair_state = STREAMS * head_floats  # from head s to head s + 16
        for stream in range(STREAMS):
            handles_y[stream].drain(
                buffer_state,
                tap=TensorAccessPattern(
                    (total_state,), stream * head_floats, [1, GDN_DIM, 2, GDN_DIM],
                    [0, GDN_DIM, pair_state, 1],
                ),
                wait=True,
            )
            handles_y[stream].drain(
                buffer_out,
                tap=TensorAccessPattern(
                    (out_floats,), stream * GDN_DIM, [1, 1, 2, GDN_DIM], [0, 0, STREAMS * GDN_DIM, 1]
                ),
                wait=True,
            )
        for stream in range(STREAMS):
            handles_w[stream].fill(
                buffer_in,
                tap=linear(total_in, stream * objects_stream * OBJECT_BYTES, objects_stream * OBJECT_BYTES),
            )
            handles_w[stream].fill(
                buffer_state,
                tap=TensorAccessPattern(
                    (total_state,), stream * head_floats, [GDN_OBJECTS_HEAD, 2, GDN_ROWS, GDN_DIM],
                    [GDN_ROWS * GDN_DIM, pair_state, GDN_DIM, 1],
                ),
            )

    if test in ("gdn", "la"):
        runtime = Runtime(
            sequence_gdn if test == "gdn" else sequence_la,
            [
                type_in,
                type_out,
                type_state,
                [fifo.prod(tile=Tile(stream // CHANNELS, 0)) for stream, fifo in enumerate(fifos_w)],
                [fifo.cons(tile=Tile(stream // CHANNELS, 0)) for stream, fifo in enumerate(fifos_y)],
            ],
        )
    else:
        runtime = Runtime(
            sequence,
            [
                type_in,
                type_out,
                [fifo.prod(tile=Tile(stream // CHANNELS, 0)) for stream, fifo in enumerate(fifos_w)],
                [fifo.cons(tile=Tile(stream // CHANNELS, 0)) for stream, fifo in enumerate(fifos_y)],
            ],
        )
    return Program(iron.get_current_device(), runtime, workers=workers).resolve_program()


def make_argparser():
    parser = argparse.ArgumentParser(prog="Chained overlay for generating tokens")
    add_compile_args(parser, dev_choices=("npu2",), with_emit_mlir=True)
    parser.add_argument("-K", type=int, default=2560)
    parser.add_argument("-N", type=int, default=2560)
    parser.add_argument("--format", choices=sorted(formats), default="q4k")
    parser.add_argument("--compute", type=int, choices=[0, 1], default=1)
    parser.add_argument("--gemv-os", type=int, choices=[0, 1], default=1)
    parser.add_argument("--test", choices=["single", "ffn", "gdn", "la"], default="single")
    return parser


def validate(in_opts):
    if in_opts.K < 2 * TILE_K or in_opts.K % (2 * TILE_K) != 0:
        sys.exit(f"K must be a positive multiple of {2 * TILE_K}")
    if (in_opts.K // 2 // 8) * 12 > KEPT_X:
        sys.exit(f"half of K in bfp16 of one row has to fit in {KEPT_X} bytes")
    if in_opts.N < STREAMS * OUTPUTS or in_opts.N % (STREAMS * OUTPUTS) != 0:
        sys.exit(f"N must be a positive multiple of {STREAMS * OUTPUTS}")


def compile_kwargs(in_opts):
    return dict(
        k=in_opts.K,
        n=in_opts.N,
        format_val=in_opts.format,
        compute=bool(in_opts.compute),
        test=in_opts.test,
        gemv_os=bool(in_opts.gemv_os),
    )


def run_and_verify(in_opts):
    sys.exit("design is compile-only")


def main():
    opts = make_argparser().parse_args()
    run_design_cli(
        gemv_chain,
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
