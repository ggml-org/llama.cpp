#!/bin/bash
# Proves ouro (Ouro looped LM, ggml-org#29823) loads and decodes: the first block_count layers are
# run num_loops times, sharing one set of weights across the loops while every (loop, layer) slot
# keeps its own KV index, with RMS norms on the sublayer outputs before each residual add. Published
# packs exist (ByteDance/Ouro-1.4B-Thinking), so pass one as an extra argument to smoke real weights:
#
#   tests/test-ouro-load.sh [llama-cli] [test-llama-archs] [extra.gguf ...]
#
# The fixture comes from test-llama-archs -o, with every dimension shrunk so the graph runs anywhere.
#
# Environment:
#   LLAMA_CLI          path to llama-cli (default build/bin/llama-cli)
#   TEST_LLAMA_ARCHS   path to test-llama-archs (default build/bin/test-llama-archs)
#   OURO_MODELS     space-separated extra GGUFs to smoke (BrandeisPatrick/Ouro-1.4B-Thinking-GGUF works)
#
# Skips clean when a binary or every model is absent; never downloads anything.
set -u

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${1:-${LLAMA_CLI:-$ROOT/build/bin/llama-cli}}
[ $# -gt 0 ] && shift
ARCHS=${1:-${TEST_LLAMA_ARCHS:-$ROOT/build/bin/test-llama-archs}}
[ $# -gt 0 ] && shift
FIXTURE_DIR=${OURO_FIXTURE_DIR:-${TMPDIR:-/tmp}/ouro-fixture}
FIXTURE=$FIXTURE_DIR/tiny.gguf

if [ ! -x "$BIN" ]; then
    echo "SKIP: $BIN is not built"
    exit 77
fi

if [ ! -f "$FIXTURE" ]; then
    if [ ! -x "$ARCHS" ]; then
        echo "SKIP: $ARCHS is not built, cannot write the fixture"
        exit 77
    fi
    echo "building the fixture (test-llama-archs -o, no download)"
    mkdir -p "$FIXTURE_DIR" && "$ARCHS" -a ouro -o "$FIXTURE_DIR" > /dev/null 2>&1
    mv -f "$FIXTURE_DIR"/ouro-dense.gguf "$FIXTURE" 2>/dev/null
    if [ ! -f "$FIXTURE" ]; then
        echo "SKIP: could not write the fixture"
        exit 77
    fi
fi

MODELS=("$FIXTURE")
for m in ${OURO_MODELS:-} "$@"; do
    [ -n "$m" ] && MODELS+=("$m")
done

fail=0
ran=0
for model in "${MODELS[@]}"; do
    if [ ! -f "$model" ]; then
        echo "SKIP: $model is absent"
        continue
    fi
    ran=$((ran + 1))
    LOG=$(mktemp)
    "$BIN" -v -m "$model" --no-warmup --ignore-eos -st -p "The capital of France is" -n 8 -s 1 \
           --temp 0 -c 256 -t 2 -ngl 0 < /dev/null > "$LOG" 2>&1
    rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "FAIL: $model: llama-cli exited $rc"
        grep -iE "error|assert|unsupported|unknown|missing" "$LOG" | head -5
        fail=1
    elif ! grep -q "general.architecture.*= *ouro" "$LOG"; then
        echo "FAIL: $model did not load as ouro"
        fail=1
    elif ! grep -qE "Generation: *[1-9][0-9.]* t/s" "$LOG"; then
        echo "FAIL: $model generated no tokens"
        tail -3 "$LOG"
        fail=1
    else
        # n_layer counts the physical layers, n_layer_all the (loop, layer) slots: for ouro the second
        # must be larger, otherwise the pack is not looped and this row tested a plain transformer
        # n_layer and n_layer() both report the expanded slot count, so the loop is only visible through
        # n_layer_shared: it is the physical layer count, and it is printed only when the arch expanded
        n_all=$(sed -n 's/.*: n_layer_all *= *\([0-9][0-9]*\).*/\1/p' "$LOG" | head -1)
        n_shared=$(sed -n 's/.*: n_layer_shared *= *\([0-9][0-9]*\).*/\1/p' "$LOG" | head -1)
        if [ -z "${n_all:-}" ] || [ -z "${n_shared:-}" ]; then
            echo "FAIL: $model printed no n_layer_shared - the looped path never ran (need -v)"
            grep -E "n_layer" "$LOG" | head -3
            fail=1
        elif [ "$n_all" -le "$n_shared" ]; then
            echo "FAIL: $model has n_layer_all=$n_all for n_layer_shared=$n_shared - no loop"
            fail=1
        else
            echo "PASS: $(basename "$model") loaded and generated ($n_shared physical layers over $n_all slots)"
        fi
    fi
    rm -f "$LOG"
done

if [ "$ran" -eq 0 ]; then
    echo "SKIP: no model to load"
    exit 77
fi
exit "$fail"
