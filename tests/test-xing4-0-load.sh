#!/bin/bash
# Proves xing4_0 (Xing4.0-29B-A4B) loads and decodes: the fixture keeps the real tensor names and a
# llama-bpe tokenizer, and keeps the layer pattern the arch exists for (two leading dense layers, then
# MoE with a shared expert, then a nextn block), with every dimension shrunk, so the graph runs on a box
# that cannot hold the 29B-A4B checkpoint.
#
#   tests/test-xing4-load.sh [llama-cli] [extra.gguf ...]
#
# Environment:
#   LLAMA_CLI        path to llama-cli (default build/bin/llama-cli)
#   XING4_0_MODELS space-separated extra GGUFs to smoke (a real shard also works)
#
# Skips clean when the binary or every model is absent; never downloads anything.
set -u

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${1:-${LLAMA_CLI:-$ROOT/build/bin/llama-cli}}
[ $# -gt 0 ] && shift
FIXTURE_DIR=${XING4_0_FIXTURE_DIR:-${TMPDIR:-/tmp}/xing4-fixture}
FIXTURE=$FIXTURE_DIR/tiny.gguf

if [ ! -x "$BIN" ]; then
    echo "SKIP: $BIN is not built"
    exit 77
fi

if [ ! -f "$FIXTURE" ]; then
    echo "building the fixture (gguf-py only, no download)"
    python3 "$ROOT/tests/xing4/make_fixture.py" "$FIXTURE" || {
        echo "SKIP: could not write the fixture"; exit 77; }
fi

MODELS=("$FIXTURE")
for m in ${XING4_0_MODELS:-} "$@"; do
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
    "$BIN" -v -m "$model" --no-warmup --ignore-eos -p "The capital of France is" -n 8 -s 1 \
           --temp 0 -c 256 -t 2 -ngl 0 < /dev/null > "$LOG" 2>&1
    rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "FAIL: $model: llama-cli exited $rc"
        grep -iE "error|assert|unsupported|unknown|missing" "$LOG" | head -5
        fail=1
    elif ! grep -q "general.architecture.*= *xing4_0" "$LOG"; then
        echo "FAIL: $model did not load as xing4_0"
        fail=1
    elif ! grep -qE "Generation: *[1-9][0-9.]* t/s" "$LOG"; then
        echo "FAIL: $model generated no tokens"
        tail -3 "$LOG"
        fail=1
    else
        echo "PASS: $(basename "$model") loaded and generated"
    fi
    rm -f "$LOG"
done

if [ "$ran" -eq 0 ]; then
    echo "SKIP: no model to load"
    exit 77
fi
exit "$fail"
