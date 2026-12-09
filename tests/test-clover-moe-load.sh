#!/bin/bash
# Proves clover_moe (Clover) loads and decodes: the fixture keeps the real tensor names and the
# real 128k llama-bpe tokenizer, and keeps the layer pattern the arch exists for (layer 3 is
# full attention and layers 0-2 are gated delta net), with every dimension shrunk, so the graph runs on a
# box that cannot hold the 35B-A3B checkpoint.
#
#   tests/test-clover-moe-load.sh [llama-cli] [extra.gguf ...]
#
# Environment:
#   LLAMA_CLI        path to llama-cli (default build/bin/llama-cli)
#   CLOVER_MOE_MODELS space-separated extra GGUFs to smoke (a real shard also works)
#
# Skips clean when the binary or every model is absent; never downloads anything.
set -u

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${1:-${LLAMA_CLI:-$ROOT/build/bin/llama-cli}}
[ $# -gt 0 ] && shift
FIXTURE_DIR=${CLOVER_MOE_FIXTURE_DIR:-${TMPDIR:-/tmp}/clover-moe-fixture}
FIXTURE=$FIXTURE_DIR/tiny.gguf

if [ ! -x "$BIN" ]; then
    echo "SKIP: $BIN is not built"
    exit 77
fi

if [ ! -f "$FIXTURE" ]; then
    echo "building the fixture (gguf-py only, no download)"
    python3 "$ROOT/tests/clover-moe/make_fixture.py" "$FIXTURE" || {
        echo "SKIP: could not write the fixture"; exit 77; }
fi

MODELS=("$FIXTURE")
for m in ${CLOVER_MOE_MODELS:-} "$@"; do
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
    elif ! grep -q "general.architecture.*= *clover_moe" "$LOG"; then
        echo "FAIL: $model did not load as clover_moe"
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
