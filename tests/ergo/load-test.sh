#!/bin/bash
# Proves the ergo arquitecture loads and runs: the checkpoint below keeps the real
# tensor names and the real 262k sentencepiece, shrunk to 67.6 M params so it fits.
#
#   ./load-test.sh build-ergo/bin/llama-cli /tmp/ergo-fixture/tiny.gguf
set -u
BIN=${1:-build-ergo/bin/llama-cli}
GGUF=${2:-/tmp/ergo-fixture/tiny.gguf}
LOG=$(mktemp)

"$BIN" -v -m "$GGUF" --no-warmup -p "The capital of France is" -n 8 -s 1 \
       --temp 0 -c 256 -t 2 -ngl 0 < /dev/null > "$LOG" 2>&1
rc=$?

grep -E "general\.architecture|n_tensors|expert_used_count|sliding_window_pattern" "$LOG" | head -6 || true
tail -3 "$LOG"

if [ "$rc" -ne 0 ]; then
    echo "FAIL: llama-cli exited $rc"
    grep -iE "error|assert|unsupported" "$LOG" | head -3
    exit 1
fi
if ! grep -q "general.architecture.*= *ergo" "$LOG"; then
    echo "FAIL: the arquitecture did not load as ergo"
    exit 1
fi
if ! grep -q "Generation:" "$LOG"; then
    echo "FAIL: no tokens were generated"
    exit 1
fi
echo "PASS: ergo loaded and generated"
