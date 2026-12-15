#!/bin/sh
set -eu

exec "${LLAMA_UI_EMCC_BIN:-em++}" @tools/agent/wasm.rsp -Ivendor tools/agent/agent-core.cpp -o "${1:-agent-core.wasm}"
