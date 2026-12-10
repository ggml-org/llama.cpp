#!/bin/bash
# llama-bench-run - reproduce the published E16C benchmark matrix (quiet machine!).
#
# Usage: llama-bench-run [model-key]   (default 30b; 27b also supported)
# Writes to ~/bench_$(date +%Y%m%d)_<key>.txt and prints the summary table at the end.
#
# Prereq: no other llama processes (this script aborts if llama-server is running),
# because libomp-barrier findings were only reproducible on an idle E16C.
set -u

KEY=${1:-30b}
case "$KEY" in
  35b) M=$HOME/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf ;;
  30b) M=$HOME/models/Qwen3-30B-A3B-Q4_K_S.gguf ;;
  27b) M=$HOME/models/Qwen3.8-27B-Q4_K_M.gguf ;;
  *)   M=$KEY ;;
esac
B=$HOME/llama.cpp-master/build-noomp/bin/llama-bench
[ -x "$B" ] || B=$HOME/bin/llama-bench
[ -f "$M" ] || { echo "ERROR: model not found: $M"; exit 1; }

if ps -eo comm= | grep -q '^llama-server$'; then
    echo "ERROR: llama-server is running - stop it first (llama-stop) for clean numbers"; exit 1
fi

OUT=$HOME/bench_$(date +%Y%m%d)_${KEY}.txt
export LD_LIBRARY_PATH=$(dirname "$B")
{
    echo "=== llama-bench $KEY $(date) ($(nproc) cores, load: $(cut -d' ' -f1 /proc/loadavg)) ==="
    if [ "$KEY" = 27b ]; then
        echo "-- tg64 t8 repack0 (chat config)"; $B -m "$M" -p 0 -n 64  -r 2 -t 8 --repack 0
        echo "-- tg64 t8 repack on";             $B -m "$M" -p 0 -n 64  -r 2 -t 8
        echo "-- pp512 t8 repack on (rag config)"; $B -m "$M" -p 512 -n 0 -r 1 -t 8
    else
        echo "-- tg64 t8";       $B -m "$M" -p 0   -n 64 -r 2 -t 8
        echo "-- pp512 t8";      $B -m "$M" -p 512 -n 0  -r 1 -t 8
        echo "-- pp2048 t8";     $B -m "$M" -p 2048 -n 0 -r 1 -t 8
    fi
    echo "BENCH_DONE"
} 2>&1 | tee "$OUT"
echo; echo "Full log: $OUT"
