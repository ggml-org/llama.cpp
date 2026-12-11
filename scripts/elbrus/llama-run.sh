#!/bin/bash
# llama-run - start llama-server on Elbrus E16C with measured-optimal settings.
#
# Usage:  llama-run [35b|35bq4|30b|27b] [chat|rag] [port]
#   model default 35b = Qwen4-35B-A3B IQ2_XXS (fastest: tg 3.8, pp 13.9); 35bq4 = Q4_K_M
#   30b = Qwen3-30B-A3B; 27b = dense (removed from box, see ELBRUS.md)
#   mode  default chat (27b: --repack 0 => tg +11%; rag: repack on => pp +14%)
#   port  default 8080 (bound to 127.0.0.1 only; tunnel: ssh -p22014 -L 8080:localhost:8080 ...)
#
# Env overrides: CTX (8192), THREADS (8), REASONING (off for chat / on for rag),
#                SPEC (off|draft-mtp; default off - MTP measured SLOWER on E16C: 1.6 vs 3.5 t/s),
#                SPEC_NMAX (draft depth, default 4), LOAD_TIMEOUT (600 s to wait for model load)
# Runs detached (nohup); log: ~/.llama-server-<port>.log, pid: ~/.llama-server-<port>.pid
set -u

MODEL_KEY=${1:-35b}
MODE=${2:-chat}
PORT=${3:-${PORT:-8080}}
CTX=${CTX:-8192}
THREADS=${THREADS:-8}
LOADMODE=${LOADMODE:-none}   # none = copy weights to anon RAM (THP 2M pages): +3% tg, see BENCH_E2K.md
LOAD_TIMEOUT=${LOAD_TIMEOUT:-600}

BIN=$HOME/bin/llama-server
[ -x "$BIN" ] || { echo "ERROR: $BIN not found"; exit 1; }

SPEC_ARGS=""
MTP=""
case "$MODEL_KEY" in
  35b|qwen4)
    # UD IQ2_XXS beats Q4_K_M on this box in tg AND pp (same 4/5 quality), see BENCH_E2K.md
    MODEL=$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
    REPACK=""
    ;;
  35bq4|qwen4q4)
    # sharded Q4_K_M (arch qwen4exp) + native MTP head file
    MODEL=$HOME/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
    MTP=$HOME/models/mtp-Qwen4-35B-A3B-Q4_0.gguf
    REPACK=""
    ;;
  30b|moe)
    MODEL=$HOME/models/Qwen3-30B-A3B-Q4_K_S.gguf
    REPACK=""                       # repack is neutral for MoE (6.81 vs 6.90)
    ;;
  27b|dense)
    MODEL=$HOME/models/Qwen3.8-27B-Q4_K_M.gguf
    if [ "$MODE" = chat ]; then REPACK="-nr"; else REPACK=""; fi
    ;;
  *)
    if [ -f "$MODEL_KEY" ]; then MODEL=$MODEL_KEY; REPACK=""
    else echo "ERROR: unknown model '$MODEL_KEY' (use 30b, 27b or a path)"; exit 1; fi
    ;;
esac
[ -f "$MODEL" ] || { echo "ERROR: model file not found: $MODEL"; exit 1; }

# Qwen4 is a thinking model - default its reasoning channel on (override with REASONING=off)
if [ -z "${REASONING:-}" ]; then
    case "$MODEL_KEY" in 35b|qwen4) REASONING=auto ;; esac
fi
case "$MODE" in chat) REASONING=${REASONING:-off} ;; rag) REASONING=${REASONING:-on} ;; *) REASONING=${REASONING:-on} ;; esac

# native MTP speculative decoding (Qwen4 ships an MTP head; verification reuses target KV)
SPEC=${SPEC:-auto}
SPEC_NMAX=${SPEC_NMAX:-4}
if [ "$SPEC" = auto ]; then
    SPEC=off  # measured 2026-12-10: MTP draft is SLOWER on E16C (tg 1.6 vs 3.5 t/s); set SPEC=draft-mtp to force
fi
if [ "$SPEC" != off ]; then
    [ -f "$MTP" ] || { echo "ERROR: MTP file not found: $MTP (run with SPEC=off)"; exit 1; }
    SPEC_ARGS="--spec-type $SPEC -md $MTP --spec-draft-n-max $SPEC_NMAX"
fi

PIDFILE=$HOME/.llama-server-$PORT.pid
LOG=$HOME/.llama-server-$PORT.log

if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "ERROR: server already running on port $PORT (pid $(cat "$PIDFILE")). Use llama-stop first."
    exit 1
fi

nohup "$BIN" -m "$MODEL" -t "$THREADS" -c "$CTX" -lm "$LOADMODE" \
    --host 127.0.0.1 --port "$PORT" \
    --reasoning "$REASONING" $REPACK $SPEC_ARGS \
    >"$LOG" 2>&1 &
echo $! > "$PIDFILE"

echo "Starting $(basename "$MODEL") mode=$MODE spec=${SPEC} port=$PORT (pid $(cat "$PIDFILE"), log $LOG)"
echo -n "Loading model"
for i in $(seq 1 "$LOAD_TIMEOUT"); do
    h=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" 2>/dev/null)
    if [ "$h" = "200" ]; then echo " ready (${i}s)"; exit 0; fi
    if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
        echo; echo "ERROR: server died, last log lines:"; tail -5 "$LOG"; exit 1
    fi
    echo -n .; sleep 1
done
echo; echo "ERROR: model not ready in ${LOAD_TIMEOUT}s, check $LOG"; exit 1
