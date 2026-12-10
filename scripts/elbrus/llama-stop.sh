#!/bin/bash
# llama-stop [port] — stop llama-server started by llama-run (graceful, then KILL after 10s)
set -u
PORT=${1:-${PORT:-8080}}
PIDFILE=$HOME/.llama-server-$PORT.pid

if [ ! -f "$PIDFILE" ]; then echo "No pidfile $PIDFILE — nothing to stop"; exit 0; fi
PID=$(cat "$PIDFILE")
if ! kill -0 "$PID" 2>/dev/null; then echo "Stale pidfile (pid $PID not running), removing"; rm -f "$PIDFILE"; exit 0; fi

kill "$PID"
for i in $(seq 1 10); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
if kill -0 "$PID" 2>/dev/null; then echo "Graceful stop failed, sending SIGKILL"; kill -9 "$PID"; fi
rm -f "$PIDFILE"
echo "llama-server on port $PORT stopped"
