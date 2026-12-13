#!/usr/bin/env -S PYTHONDONTWRITEBYTECODE=1 python3

"""Mixture-of-experts AIE2P overlay (xdna2-moe 1) for GGML_OP_MUL_MAT_ID and fused SwiGLU across 16 streams and 32 cores.

Usage: moe_experts.py --dev npu2 --xclbin-path <file> --insts-path <file> [--compute 0|1] [--gemv-os 0|1]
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
    Worker,
)
from aie.iron.controlflow import range_
from aie.iron.device import Tile, from_name
from aie.utils import config
from aie.utils.hostruntime.argparse import add_compile_args
from aie.utils.hostruntime.cli import run_design_cli

COLS = 8
CHANNELS = 2
STREAMS = COLS * CHANNELS
OBJECT_BYTES = 9216
CORE_BYTES = 4608
OUTPUTS = 32
TILE_K = 256
MAX_ROW_GROUPS = 3
SUMS = MAX_ROW_GROUPS * 256  # 768 floats: up to 3 groups of 8 rows by 4 groups of 8 outputs
ROW = 32                    # 32 floats per emitted row of a block
SEGMENTS = 2
PARAMS_WORDS = 16
KEPT_X = 7 * CORE_BYTES      # 32256 bytes: 6 objects of X (27648 bytes) + 1 object for the chunk table
STAGE = 64 + 2048 + 2048 + 1792  # 5952 bytes: counters, factors, bases and carry
CHAIN = 1664                # floats of gate kept in core 0 for SwiGLU (up to 52 rows of 32 outputs)
KERNEL = Path(__file__).resolve().parents[2] / "kernels" / "xdna2-moe.cc"
formats = {
    "bfp16": (0, 2304),
    "q4k": (1, 1152),
    "q5k": (2, 1408),
    "q6k": (3, 1696),
    "q8_0": (4, 2176),
    "q5_1": (5, 1536),
}


@iron.jit
def moe_experts(
    in_val: In,
    out: Out,
    *,
    k: CompileTime[int] = 2048,
    n: CompileTime[int] = 512,
    format_val: CompileTime[str] = "q6k",
    compute: CompileTime[bool] = True,
    gemv_os: CompileTime[bool] = True,
):
    tiles_core = k // TILE_K // 2
    blocks = n // STREAMS // OUTPUTS
    objects_w = (blocks * 4 * tiles_core * formats[format_val][1] + CORE_BYTES - 1) // CORE_BYTES
    objects_x = (tiles_core * 2304 + CORE_BYTES - 1) // CORE_BYTES
    objects_stream = 1 + objects_x + objects_w
    out_floats = STREAMS * blocks * ROW

    type_object = np.ndarray[(OBJECT_BYTES,), np.dtype[np.uint8]]
    type_core = np.ndarray[(CORE_BYTES,), np.dtype[np.uint8]]
    type_sums = np.ndarray[(SUMS,), np.dtype[np.float32]]
    type_row = np.ndarray[(ROW,), np.dtype[np.float32]]
    type_kept_x = np.ndarray[(KEPT_X,), np.dtype[np.uint8]]
    type_stage = np.ndarray[(STAGE,), np.dtype[np.uint8]]
    type_chain = np.ndarray[(CHAIN,), np.dtype[np.float32]]
    type_params = np.ndarray[(PARAMS_WORDS,), np.dtype[np.int32]]
    type_in = np.ndarray[(STREAMS, objects_stream * OBJECT_BYTES), np.dtype[np.uint8]]
    type_out = np.ndarray[(out_floats,), np.dtype[np.float32]]

    def kernel(name, define, args, flags=()):
        return ExternalFunction(
            name,
            source_file=str(KERNEL),
            arg_types=args,
            include_dirs=[config.cxx_header_path()],
            compile_flags=[f"-DXDNA2_MOE_{define}"] + list(flags),
        )

    kernel_params = kernel("xdna2_moe_params", "PARAMS", [type_core, type_params, type_kept_x, type_stage])
    kernel_chunk = kernel("xdna2_moe_chunk", "CHUNK", [type_kept_x, type_stage, type_params])
    kernel_x = kernel("xdna2_moe_x", "X", [type_core, type_kept_x, type_stage])
    kernel_gemv = kernel(
        "xdna2_moe_gemv",
        "GEMV",
        [type_kept_x, type_core, type_sums, type_stage, type_params, np.int32, np.int32, np.int32],
        ([] if compute else ["-DXDNA2_MOE_NO_COMPUTE"]) + (["-Os"] if gemv_os else []),
    )
    kernel_send = kernel("xdna2_moe_send", "SEND", [type_sums, type_stage])
    kernel_finish = kernel("xdna2_moe_finish", "FINISH", [type_sums, type_stage, type_chain, type_params])
    kernel_emit = kernel("xdna2_moe_emit", "EMIT", [type_row, type_sums, type_chain, type_stage])

    def core0_fn(
        in_w,
        out_y,
        kept_x,
        stage,
        chain,
        params,
        sums,
        params_kernel,
        chunk_kernel,
        x_kernel,
        gemv_kernel,
        finish_kernel,
        emit_kernel,
    ):
        elem_w = in_w.acquire(1)
        params_kernel(elem_w, params, kept_x, stage)
        in_w.release(1)
        for _ in range_(params[0]):
            chunk_kernel(kept_x, stage, params)
            for _ in range_(params[12]):
                elem_w = in_w.acquire(1)
                x_kernel(elem_w, kept_x, stage)
                in_w.release(1)
            for segment in range(SEGMENTS):
                for _ in range_(params[4 + 3 * segment]):
                    elem_w = in_w.acquire(1)
                    gemv_kernel(
                        kept_x,
                        elem_w,
                        sums,
                        stage,
                        params,
                        params[5 + 3 * segment],
                        params[1],
                        params[3 + 3 * segment],
                    )
                    for _ in range_(params[13]):
                        finish_kernel(sums, stage, chain, params)
                        for _ in range_(params[14]):
                            elem_y = out_y.acquire(1)
                            emit_kernel(elem_y, sums, chain, stage)
                            out_y.release(1)
                        gemv_kernel(
                            kept_x,
                            elem_w,
                            sums,
                            stage,
                            params,
                            params[5 + 3 * segment],
                            params[1],
                            params[3 + 3 * segment],
                        )
                    in_w.release(1)

    def core1_fn(
        in_w,
        kept_x,
        stage,
        params,
        sums,
        params_kernel,
        chunk_kernel,
        x_kernel,
        gemv_kernel,
        send_kernel,
    ):
        elem_w = in_w.acquire(1)
        params_kernel(elem_w, params, kept_x, stage)
        in_w.release(1)
        for _ in range_(params[0]):
            chunk_kernel(kept_x, stage, params)
            for _ in range_(params[12]):
                elem_w = in_w.acquire(1)
                x_kernel(elem_w, kept_x, stage)
                in_w.release(1)
            for segment in range(SEGMENTS):
                for _ in range_(params[4 + 3 * segment]):
                    elem_w = in_w.acquire(1)
                    gemv_kernel(
                        kept_x,
                        elem_w,
                        sums,
                        stage,
                        params,
                        params[5 + 3 * segment],
                        params[1],
                        params[3 + 3 * segment],
                    )
                    for _ in range_(params[13]):
                        send_kernel(sums, stage)
                        gemv_kernel(
                            kept_x,
                            elem_w,
                            sums,
                            stage,
                            params,
                            params[5 + 3 * segment],
                            params[1],
                            params[3 + 3 * segment],
                        )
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
                Buffer(type_params, name=f"params_{stream}_1"),
                Buffer(type_sums, name=f"sums_{stream}_1"),
            ]
            worker0 = Worker(
                core0_fn,
                [halves[0].cons(), fifo_y.prod()]
                + core0_list
                + [kernel_params, kernel_chunk, kernel_x, kernel_gemv, kernel_finish, kernel_emit],
                tile=Tile(col, row0),
                stack_size=0xF00,
            )
            worker1 = Worker(
                core1_fn,
                [halves[1].cons()] + core1_list + [kernel_params, kernel_chunk, kernel_x, kernel_gemv, kernel_send],
                tile=Tile(col, row0 + 1),
                stack_size=0xF00,
            )
            CascadeFlow(worker1, worker0)
            workers += [worker0, worker1]

    def linear(total, offset, count):
        return TensorAccessPattern((total,), offset, [1, 1, 1, count], [0, 0, 0, 1])

    def sequence(buffer_in, buffer_out, handles_w, handles_y):
        total_in = STREAMS * objects_stream * OBJECT_BYTES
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
    parser = argparse.ArgumentParser(prog="Mixture-of-experts overlay for XDNA2")
    add_compile_args(parser, dev_choices=("npu2",), with_emit_mlir=True)
    parser.add_argument("-K", type=int, default=2048)
    parser.add_argument("-N", type=int, default=512)
    parser.add_argument("--format", choices=sorted(formats), default="q6k")
    parser.add_argument("--compute", type=int, choices=[0, 1], default=1)
    parser.add_argument("--gemv-os", type=int, choices=[0, 1], default=1)
    return parser


def validate(in_opts):
    if in_opts.K < 2 * TILE_K or in_opts.K % (2 * TILE_K) != 0:
        sys.exit(f"K must be a positive multiple of {2 * TILE_K}")
    if in_opts.N < STREAMS * OUTPUTS or in_opts.N % (STREAMS * OUTPUTS) != 0:
        sys.exit(f"N must be a positive multiple of {STREAMS * OUTPUTS}")


def compile_kwargs(in_opts):
    return dict(k=in_opts.K, n=in_opts.N, format_val=in_opts.format, compute=bool(in_opts.compute), gemv_os=bool(in_opts.gemv_os))


def run_and_verify(in_opts):
    sys.exit("design is compile-only")


def main():
    opts = make_argparser().parse_args()
    run_design_cli(
        moe_experts,
        opts,
        compile_kwargs=compile_kwargs,
        run_and_verify=run_and_verify,
        device=lambda in_opts: from_name(in_opts.dev, n_cols=None),
        validate=validate,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.stderr.write(f"error: {error!r}\n")
        sys.exit(1)
