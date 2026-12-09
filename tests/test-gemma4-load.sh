#!/bin/bash
# Proves gemma4 loads and, when the model carries weights, decodes. Same shape as
# tests/test-hy-v4-flash-load.sh: a model list, a build gate, and a clean skip.
#
#   tests/test-gemma4-load.sh [llama-cli] [extra.gguf ...]
#
# Environment:
#   LLAMA_CLI       path to llama-cli (default build/bin/llama-cli)
#   GEMMA4_MODELS   space-separated extra GGUFs (the default list is the vocab-only
#                   ggml-vocab-gemma-4.gguf the repo already ships, which loads but has
#                   no weights to decode, so it is held to the load assertion only)
#
# A full gemma4 GGUF added to the list is held to both assertions. Skips clean when the
# binary is absent or nothing in the list exists; never downloads anything.
set -u

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${1:-${LLAMA_CLI:-$ROOT/build/bin/llama-cli}}
[ $# -gt 0 ] && shift

if [ ! -x "$BIN" ]; then
    echo "SKIP: $BIN is not built"
    exit 77
fi

MODELS=("$ROOT/models/ggml-vocab-gemma-4.gguf")
for m in ${GEMMA4_MODELS:-} "$@"; do
    [ -n "$m" ] && MODELS+=("$m")
done

# a vocab-only file has no tensors to decode from
has_weights() {
    python3 -c "
import sys
sys.path.insert(0, '$ROOT/gguf-py')
import gguf
r = gguf.GGUFReader('$1')
sys.exit(0 if len(r.tensors) > 2 else 1)
"
}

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
    vocab_only=0
    has_weights "$model" || vocab_only=1
    if [ "$rc" -ne 0 ]; then
        # a vocab-only file names its architecture and then has nothing to load into a context
        if [ "$vocab_only" -eq 1 ] && grep -qE "arch *= *gemma4" "$LOG" && grep -q "and 0 tensors" "$LOG"; then
            echo "PASS: $(basename "$model") parsed (vocab only)"
        else
            echo "FAIL: $model: llama-cli exited $rc"
            grep -iE "error|assert|unsupported|unknown|missing" "$LOG" | head -5
            fail=1
        fi
    elif ! grep -q "general.architecture.*= *gemma4" "$LOG"; then
        echo "FAIL: $model did not load as gemma4"
        fail=1
    elif [ "$vocab_only" -eq 0 ] && ! grep -qE "Generation: *[1-9][0-9.]* t/s" "$LOG"; then
        echo "FAIL: $model generated no tokens"
        tail -3 "$LOG"
        fail=1
    else
        if [ "$vocab_only" -eq 0 ]; then
            echo "PASS: $(basename "$model") loaded and generated"
        else
            echo "PASS: $(basename "$model") loaded (vocab only)"
        fi
    fi
    rm -f "$LOG"
done

if [ "$ran" -eq 0 ]; then
    echo "SKIP: no model to load"
    exit 0
fi
exit "$fail"
