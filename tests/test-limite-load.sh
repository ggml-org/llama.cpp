#!/bin/bash
# Proves limite (Limite 1B Violetto, ggml-org#29433) loads and decodes. Unlike the fixture-only
# ports, published packs exist for this arch: mradermacher/limite-1b-violetto-GGUF declares
# general.architecture = "limite", so pass one as an extra argument to smoke real weights.
#
#   tests/test-limite-load.sh [llama-cli] [test-llama-archs] [extra.gguf ...]
#
# The fixture comes from test-llama-archs -o: value embeddings looked up per token, an exclusive
# self-attention alpha, dense-connection (mudd) mixers on the last layers, per-layer residual scale
# and a sigmoid logit cap, all with dimensions shrunk so the graph runs anywhere.
#
# Environment:
#   LLAMA_CLI          path to llama-cli (default build/bin/llama-cli)
#   TEST_LLAMA_ARCHS   path to test-llama-archs (default build/bin/test-llama-archs)
#   LIMITE_MODELS      space-separated extra GGUFs to smoke (a real quant works)
#
# Skips clean when a binary or every model is absent; never downloads anything.
set -u

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${1:-${LLAMA_CLI:-$ROOT/build/bin/llama-cli}}
[ $# -gt 0 ] && shift
ARCHS=${1:-${TEST_LLAMA_ARCHS:-$ROOT/build/bin/test-llama-archs}}
[ $# -gt 0 ] && shift
FIXTURE_DIR=${LIMITE_FIXTURE_DIR:-${TMPDIR:-/tmp}/limite-fixture}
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
    mkdir -p "$FIXTURE_DIR" && "$ARCHS" -a limite -o "$FIXTURE_DIR" > /dev/null 2>&1
    mv -f "$FIXTURE_DIR"/limite-dense.gguf "$FIXTURE" 2>/dev/null || mv -f "$FIXTURE_DIR"/limite-moe.gguf "$FIXTURE" 2>/dev/null
    if [ ! -f "$FIXTURE" ]; then
        echo "SKIP: could not write the fixture"
        exit 77
    fi
fi

MODELS=("$FIXTURE")
for m in ${LIMITE_MODELS:-} "$@"; do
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
    # -st + --chat-template chatml: real Limite packs carry a template that raises unless tools are
    # offered ("supports text-only chat; tools are not supported"), and -v makes the CLI parse it, so
    # pin a template. The row tests load + decode, not the model's own chat rendering.
    "$BIN" -v --chat-template chatml -m "$model" --no-warmup --ignore-eos -st -p "The capital of France is" -n 8 -s 1 \
           --temp 0 -c 256 -t 2 -ngl 0 < /dev/null > "$LOG" 2>&1
    rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "FAIL: $model: llama-cli exited $rc"
        grep -iE "error|assert|unsupported|unknown|missing" "$LOG" | head -5
        fail=1
    elif ! grep -q "general.architecture.*= *limite" "$LOG"; then
        echo "FAIL: $model did not load as limite"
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
