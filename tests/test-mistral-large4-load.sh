#!/bin/bash
# Proves mistral-large4 (Mistral Large 4, 1T-A52B) loads and decodes. The real checkpoint is a
# trillion-parameter MoE, so the smallest published quant is far beyond what this box can hold and
# there is no downloadable file to test against here. The fixture therefore comes from
# test-llama-archs -o, which builds the arch's own synthetic GGUF from the loader's hparams and
# keeps the three things the arch exists for: a shared indexer (layers 0 and 2 own it, 1 and 3 read
# it), KV sharing (layer 3 reads layer 2's cache, both NoPE) and the latent MoE, with every
# dimension shrunk so the graph runs anywhere.
#
#   tests/test-mistral-large4-load.sh [llama-cli] [test-llama-archs] [extra.gguf ...]
#
# Environment:
#   LLAMA_CLI             path to llama-cli (default build/bin/llama-cli)
#   TEST_LLAMA_ARCHS      path to test-llama-archs (default build/bin/test-llama-archs)
#   MISTRAL_LARGE4_MODELS space-separated extra GGUFs to smoke (a real shard also works)
#
# Skips clean when a binary or every model is absent; never downloads anything.
set -u

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${1:-${LLAMA_CLI:-$ROOT/build/bin/llama-cli}}
[ $# -gt 0 ] && shift
ARCHS=${1:-${TEST_LLAMA_ARCHS:-$ROOT/build/bin/test-llama-archs}}
[ $# -gt 0 ] && shift
FIXTURE_DIR=${MISTRAL_LARGE4_FIXTURE_DIR:-${TMPDIR:-/tmp}/mistral-large4-fixture}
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
    mkdir -p "$FIXTURE_DIR" && "$ARCHS" -a mistral-large4 -o "$FIXTURE_DIR" > /dev/null 2>&1
    mv -f "$FIXTURE_DIR"/mistral-large4-moe.gguf "$FIXTURE" 2>/dev/null
    if [ ! -f "$FIXTURE" ]; then
        echo "SKIP: could not write the fixture"
        exit 77
    fi
fi

MODELS=("$FIXTURE")
for m in ${MISTRAL_LARGE4_MODELS:-} "$@"; do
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
    elif ! grep -q "general.architecture.*= *mistral-large4" "$LOG"; then
        echo "FAIL: $model did not load as mistral-large4"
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
