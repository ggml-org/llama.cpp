#!/bin/bash

# Build XDNA2 NPU overlays (xdna2-gemm-bfp16, xdna2-gemv-chain, xdna2-moe) from
# IRON designs (designs/) and AIE2P C++ kernels (../kernels/) using mlir-aie and Peano.
# Usage: bash build-overlays.sh <python-venv-with-mlir-aie-and-llvm-aie> <output-dir>

set -euo pipefail

designs_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/designs"

build_overlays() {
    if [ "$#" -ne 2 ]; then
        echo "usage: bash build-overlays.sh <venv-with-mlir-aie-and-llvm-aie> <output-dir>" >&2
        return 1
    fi

    local venv_dir
    venv_dir="$(cd "$1" && pwd)" || return 1
    mkdir -p "$2" || return 1

    local out_dir
    out_dir="$(cd "$2" && pwd)" || return 1

    local site_dir
    site_dir="$(ls -d "$venv_dir"/lib/python3*/site-packages 2>/dev/null | head -n 1)"
    if [ -z "$site_dir" ] || [ ! -d "$site_dir/mlir_aie" ] || [ ! -d "$site_dir/llvm-aie" ]; then
        echo "error: mlir_aie and llvm-aie not found in $venv_dir" >&2
        return 1
    fi

    export MLIR_AIE_INSTALL_DIR="$site_dir/mlir_aie"
    export PEANO_INSTALL_DIR="$site_dir/llvm-aie"
    export NPU2=1
    export PATH="$venv_dir/bin:$MLIR_AIE_INSTALL_DIR/bin:$PATH"
    export PYTHONPATH="$MLIR_AIE_INSTALL_DIR/python"
    export LD_LIBRARY_PATH="$MLIR_AIE_INSTALL_DIR/lib"
    export NPU_CACHE_HOME="$out_dir/work/npu-cache"
    export TMPDIR="$out_dir/work/tmp"
    export PYTHONDONTWRITEBYTECODE=1

    local prompt_dir="$out_dir/work/prompt"
    local banks_dir="$out_dir/work/prompt-banks"
    local chain_dir="$out_dir/work/chain"
    local moe_dir="$out_dir/work/moe"

    rm -rf "$prompt_dir" "$banks_dir" "$chain_dir" "$moe_dir" "$NPU_CACHE_HOME" "$TMPDIR"
    mkdir -p "$prompt_dir" "$banks_dir/prj" "$chain_dir" "$moe_dir" "$NPU_CACHE_HOME" "$TMPDIR" || return 1

    echo "ggml-xdna: building prompt GEMM/GDN overlay"
    if ! (cd "$prompt_dir" && python3 "$designs_dir/bfpmm_resident.py" --dev npu2 -M 4096 -K 4096 -N 4096 \
            --b-depth 8 --c-type bf16 --kernel s3 --gdn 1 --c-rows 1 --comp-b 1 \
            --xclbin-path final.xclbin --insts-path insts.bin > build.log 2>&1); then
        echo "error: prompt overlay design failed (see $prompt_dir/build.log)" >&2
        return 1
    fi

    cp "$prompt_dir"/final.prj/xdna2_*.o "$banks_dir/prj/" || return 1
    if ! python3 "$designs_dir/core_banks.py" "$prompt_dir/final.prj/input_with_addresses.mlir" "$banks_dir/banks.mlir"; then
        echo "error: core_banks.py failed" >&2
        return 1
    fi
    if ! (cd "$banks_dir" && aiecc --unified --peano="$PEANO_INSTALL_DIR" --get-npu-insts --npu-insts-name=insts.bin \
            --get-xclbin --xclbin-name=final.xclbin --fold-ddr-addr-offset=false --tmpdir=prj --output-dir=. banks.mlir \
            > build.log 2>&1); then
        echo "error: aiecc failed (see $banks_dir/build.log)" >&2
        return 1
    fi
    cp "$banks_dir/banks.mlir" "$banks_dir/prj/input_with_addresses.mlir" || return 1
    if ! python3 "$designs_dir/overlay_manifest.py" "$banks_dir/prj" columns 64 128 64 > "$out_dir/xdna2-gemm-bfp16.manifest"; then
        echo "error: overlay_manifest.py failed" >&2
        return 1
    fi
    cp "$banks_dir/prj/main.pdi" "$out_dir/xdna2-gemm-bfp16.pdi" || return 1

    echo "ggml-xdna: building chained GEMV overlay"
    if ! (cd "$chain_dir" && python3 "$designs_dir/gemv_chain.py" --dev npu2 --test la \
            --xclbin-path final.xclbin --insts-path insts.bin > build.log 2>&1); then
        echo "error: gemv_chain.py failed (see $chain_dir/build.log)" >&2
        return 1
    fi
    if ! python3 "$designs_dir/gemv_chain_manifest.py" "$chain_dir/final.prj" "$out_dir/xdna2-gemv-chain.manifest"; then
        echo "error: gemv_chain_manifest.py failed" >&2
        return 1
    fi
    cp "$chain_dir/final.prj/main.pdi" "$out_dir/xdna2-gemv-chain.pdi" || return 1

    echo "ggml-xdna: building MoE overlay"
    if ! (cd "$moe_dir" && python3 "$designs_dir/moe_experts.py" --dev npu2 \
            --xclbin-path final.xclbin --insts-path insts.bin > build.log 2>&1); then
        echo "error: moe_experts.py failed (see $moe_dir/build.log)" >&2
        return 1
    fi
    if ! python3 "$designs_dir/moe_manifest.py" "$moe_dir/final.prj" "$out_dir/xdna2-moe.manifest"; then
        echo "error: moe_manifest.py failed" >&2
        return 1
    fi
    cp "$moe_dir/final.prj/main.pdi" "$out_dir/xdna2-moe.pdi" || return 1

    echo "ggml-xdna: built overlays in $out_dir"
    return 0
}

if ! build_overlays "$@"; then
    exit 1
fi
