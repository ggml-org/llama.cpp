#!/bin/bash
# Proves kimi_k31 (Kimi-K3.1) loads and decodes. There is no downloadable checkpoint to test
# against: the arch is shipped as a 2.8T-parameter model, so the smallest published quant is
# hundreds of GB. The fixture therefore comes from test-llama-archs -o, which builds the arch's
# own synthetic GGUF from the loader's hparams (KDA layers with conv state, an MLA+DSA indexer on
# the full-attention layers, latent MoE, situ, attention-residual scores), with every dimension
# shrunk so the graph runs anywhere.
#
#   tests/test-kimi-k31-load.sh [llama-cli] [test-llama-archs] [extra.gguf ...]
#
# Environment:
#   LLAMA_CLI          path to llama-cli (default build/bin/llama-cli)
#   TEST_LLAMA_ARCHS   path to test-llama-archs (default build/bin/test-llama-archs)
#   KIMI_K31_MODELS    space-separated extra GGUFs to smoke (a real shard also works)
#
# Skips clean when a binary or every model is absent; never downloads anything.
set -u

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${1:-${LLAMA_CLI:-$ROOT/build/bin/llama-cli}}
[ $# -gt 0 ] && shift
ARCHS=${1:-${TEST_LLAMA_ARCHS:-$ROOT/build/bin/test-llama-archs}}
[ $# -gt 0 ] && shift
FIXTURE_DIR=${KIMI_K31_FIXTURE_DIR:-${TMPDIR:-/tmp}/kimi-k31-fixture}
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
    mkdir -p "$FIXTURE_DIR" && "$ARCHS" -a kimi-k31 -o "$FIXTURE_DIR" > /dev/null 2>&1
    mv -f "$FIXTURE_DIR"/kimi-k31-moe.gguf "$FIXTURE" 2>/dev/null
    if [ ! -f "$FIXTURE" ]; then
        echo "SKIP: could not write the fixture"
        exit 77
    fi
fi

MODELS=("$FIXTURE")
for m in ${KIMI_K31_MODELS:-} "$@"; do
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
    elif ! grep -q "general.architecture.*= *kimi-k31" "$LOG"; then
        echo "FAIL: $model did not load as kimi-k31"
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
