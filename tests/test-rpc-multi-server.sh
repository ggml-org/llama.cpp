#!/usr/bin/env bash
set -euo pipefail

server=$1
client=$2
test_dir=$(mktemp -d)

cleanup() {
    kill "${pid_a:-}" "${pid_b:-}" 2>/dev/null || true
    rm -rf "$test_dir"
}
trap cleanup EXIT

port_in_use() {
    (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null
}

# start a server for device $1 with the log $2, sets server_pid and server_port
# a port can be taken, also by a closed connection in TIME_WAIT: use ports below the ephemeral range and retry with another one
start_server() {
    local device=$1
    local log=$2
    for _ in {1..10}; do
        server_port=$((20000 + RANDOM % 10000))
        if port_in_use "$server_port"; then
            continue
        fi
        "$server" --device "$device" --host 127.0.0.1 --port "$server_port" >"$log" 2>&1 &
        server_pid=$!
        for _ in {1..2400}; do
            if ! kill -0 "$server_pid" 2>/dev/null; then
                continue 2
            fi
            if port_in_use "$server_port"; then
                return 0
            fi
            sleep 0.05
        done
        kill "$server_pid" 2>/dev/null || true
        break
    done
    echo "failed to start the RPC server, last log:"
    cat "$log"
    return 1
}

# the TOP_K alloc size check needs a device whose alloc size depends on src0, e.g. Metal
start_server "${TEST_RPC_DEVICE:-CPU}" "$test_dir/server-a.log"
pid_a=$server_pid
endpoint_a="127.0.0.1:${server_port}"
start_server CPU "$test_dir/server-b.log"
pid_b=$server_pid
endpoint_b="127.0.0.1:${server_port}"

"$client" "$endpoint_a" "$endpoint_b"

if grep -q "has a data pointer but no buffer" "$test_dir/server-b.log"; then
    cat "$test_dir/server-b.log"
    exit 1
fi
