#!/bin/bash
# Proves zaya1 (Zaya1 8B, Zyphra) loads and decodes. Every published ZAYA1-8B GGUF on the Hub
# declares arch "zaya" (the older name), so no downloadable file exercises the zaya1 loader: the
# fixture comes from test-llama-archs -o, which builds the arch's own synthetic GGUF from the
# loader's hparams (CCA blocks with a 2-tap conv and a q+k conv state, per-head key temperature,
# top-1 router MoE behind a router MLP), with every dimension shrunk so the graph runs anywhere.
#
#   tests/test-zaya1-load.sh [llama-cli] [test-llama-archs] [extra.gguf ...]
#
# Environment:
#   LLAMA_CLI          path to llama-cli (default build/bin/llama-cli)
#   TEST_LLAMA_ARCHS   path to test-llama-archs (default build/bin/test-llama-archs)
#   ZAYA1_MODELS    space-separated extra GGUFs to smoke (a real shard also works)
#
# Skips clean when a binary or every model is absent; never downloads anything.
set -u

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${1:-${LLAMA_CLI:-$ROOT/build/bin/llama-cli}}
[ $# -gt 0 ] && shift
ARCHS=${1:-${TEST_LLAMA_ARCHS:-$ROOT/build/bin/test-llama-archs}}
[ $# -gt 0 ] && shift
FIXTURE_DIR=${ZAYA1_FIXTURE_DIR:-${TMPDIR:-/tmp}/zaya1-fixture}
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
    mkdir -p "$FIXTURE_DIR" && "$ARCHS" -a zaya1 -o "$FIXTURE_DIR" > /dev/null 2>&1
    mv -f "$FIXTURE_DIR"/zaya1-moe.gguf "$FIXTURE" 2>/dev/null
    if [ ! -f "$FIXTURE" ]; then
        echo "SKIP: could not write the fixture"
        exit 77
    fi
fi

MODELS=("$FIXTURE")
for m in ${ZAYA1_MODELS:-} "$@"; do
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
    elif ! grep -q "general.architecture.*= *zaya1" "$LOG"; then
        echo "FAIL: $model did not load as zaya1"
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
