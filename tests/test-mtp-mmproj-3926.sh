#!/usr/bin/env bash
# engine#3926 regression arm: a vision request with --mmproj while MTP drafting is on, followed by a text request.
# Before the fix the image decoder handed the MTP draft context an embedding-only batch, graph_mtp asserted
# "QWEN4EXP MTP requires token input" and the server aborted - so every request through such a server died, and
# the vision answer was a 502 instead of the model's text.
# Needs a GGUF that carries its own MTP head plus its mmproj, CPU only (no GPU):
#   ONEBIT_Q4_MODEL=/path/to/Qwen4-...-00001-of-00002.gguf
#   ONEBIT_Q4_MMPROJ=/path/to/mmproj-F16.gguf
# unset or missing -> SKIP (77), which is what CI reports.
# Pass: the vision request answers 200 with content, the following text request answers 200 with content, the server
# is still alive, and the MTP drafter runs again on the text request (its timings report draft_n > 0).
# Distinct exit codes per failure:
#   1 server never became healthy   2 the server DIED (the #3926 abort / SIGABRT)   3 vision request failed (http)
#   4 vision content empty          5 text request failed or empty                   6 MTP did not resume on the text batch
set -u
BIN_DIR=${1:?usage: test-mtp-mmproj-3926.sh <bin dir>}
M=${ONEBIT_Q4_MODEL:-}
P=${ONEBIT_Q4_MMPROJ:-}
if [ -z "$M" ] || [ ! -f "$M" ] || [ -z "$P" ] || [ ! -f "$P" ]; then
    echo "test-mtp-mmproj-3926: ONEBIT_Q4_MODEL / ONEBIT_Q4_MMPROJ unset or missing, SKIP"
    exit 77
fi
LOG=$(mktemp -p "${TMPDIR:-$BIN_DIR}" mtp-mmproj.XXXXXX.log)
IMG=$(mktemp -p "${TMPDIR:-$BIN_DIR}" mtp-mmproj.XXXXXX.png)
SRV=
cleanup() {
    rc=$?
    [ -n "$SRV" ] && { kill "$SRV" 2>/dev/null; wait "$SRV" 2>/dev/null; }
    rm -f "$IMG"
    # keep the server log only when something failed, and say where it is
    if [ "$rc" -eq 0 ] || [ "$rc" -eq 77 ]; then rm -f "$LOG"; else echo "test-mtp-mmproj-3926: server log kept at $LOG"; fi
}
trap cleanup EXIT
free_port() { python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'; }

# a 64x64 image, generated rather than shipped: the point is a real image chunk, not a particular picture
python3 - "$IMG" <<'PY' || { echo "test-mtp-mmproj-3926: could not write the test image, FAIL"; exit 4; }
import struct, sys, zlib
w = h = 64
raw = b''.join(b'\x00' + bytes(v for x in range(w) for v in (x*4 % 256, 64, 192)) for _ in range(h))
def chunk(tag, data):
    return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)
png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) +
       chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))
open(sys.argv[1], 'wb').write(png)
PY
B64=$(base64 -w0 "$IMG")

code=000
for attempt in 1 2 3; do
    PORT=${ONEBIT_MTP_TEST_PORT:-$(free_port)}
    "$BIN_DIR/llama-server" -m "$M" -mm "$P" -ngl 0 -c 4096 -np 1 --host 127.0.0.1 --port "$PORT" \
        --spec-type draft-mtp --spec-draft-n-max 3 --jinja -fa off > "$LOG" 2>&1 &
    SRV=$!
    for _ in $(seq 1 200); do
        code=$(curl -s -m 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" || true)
        [ "$code" = 200 ] && break
        kill -0 "$SRV" 2>/dev/null || break
        sleep 3
    done
    [ "$code" = 200 ] && break
    if grep -qiE "address already in use|couldn't bind|failed to bind" "$LOG" && [ -z "${ONEBIT_MTP_TEST_PORT:-}" ]; then
        echo "test-mtp-mmproj-3926: port $PORT taken, retrying ($attempt)"; cleanup; SRV=; continue
    fi
    break
done
died() { tail -25 "$LOG"; exit 2; }
if [ "$code" != 200 ]; then
    if [ -n "$SRV" ] && ! kill -0 "$SRV" 2>/dev/null; then
        echo "test-mtp-mmproj-3926: server DIED before it was healthy, FAIL"; died
    fi
    echo "test-mtp-mmproj-3926: server never healthy (last $code), FAIL"; tail -20 "$LOG"; exit 1
fi

post() { # $1 json, $2 curl max time  -> prints body, sets http
    out=$(curl -s -m "$2" -w '\n%{http_code}' "http://127.0.0.1:$PORT${3:-/v1/chat/completions}" -H 'Content-Type: application/json' -d "$1")
    http=${out##*$'\n'}; body=${out%$'\n'*}
}
drafts_of() { printf '%s' "$1" | python3 -c 'import json,sys
try:
    t = json.load(sys.stdin).get("timings") or {}
except Exception:
    t = {}
print(t.get("draft_n", 0), t.get("draft_n_accepted", 0))' 2>/dev/null || echo "0 0"; }
# the answer may sit in content or, for a thinking model, in reasoning_content: either is an answer here
content_of() { printf '%s' "$1" | python3 -c 'import json,sys
try:
    d = json.load(sys.stdin)
except Exception:
    print(""); raise SystemExit
ch = d.get("choices") or []
m = (ch[0].get("message") or {}) if ch else {}
print((m.get("content") or m.get("reasoning_content") or "").strip())' 2>/dev/null || true; }

# 1) the vision request: this is the one that aborted before the fix
mark=$(wc -l < "$LOG")
post "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"What colour is most of this image? Answer in one word.\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,$B64\"}}]}],\"max_tokens\":24,\"temperature\":0}" 900
sleep 1
alive=yes; kill -0 "$SRV" 2>/dev/null || alive=no
vcontent=$(content_of "$body")
echo "test-mtp-mmproj-3926: vision http=$http alive=$alive content=$(printf '%q' "${vcontent:0:60}")"
if [ "$alive" != yes ]; then
    echo "test-mtp-mmproj-3926: the server DIED on the vision request, FAIL (log $LOG)"; died
fi
if [ "$http" != 200 ]; then echo "test-mtp-mmproj-3926: vision request failed (http=$http), FAIL (log $LOG)"; tail -20 "$LOG"; exit 3; fi
if [ -z "$vcontent" ]; then echo "test-mtp-mmproj-3926: vision content empty, FAIL (log $LOG)"; exit 4; fi

# 2) a text request afterwards: the drafter has to pick up again on the token batch
post '{"messages":[{"role":"user","content":"The capital of France is"}],"max_tokens":16,"temperature":0}' 600
sleep 1
alive=yes; kill -0 "$SRV" 2>/dev/null || alive=no
tcontent=$(content_of "$body")
read -r tn tn_ok <<EOF2
$(drafts_of "$body")
EOF2
acc=$(tail -n +$((mark+1)) "$LOG" | grep -m1 "draft-mtp" || true)
echo "test-mtp-mmproj-3926: text http=$http alive=$alive content=$(printf '%q' "${tcontent:0:60}")"
echo "  text request drafted $tn tokens, $tn_ok accepted${acc:+ (drafter logged again)}"
if [ "$alive" != yes ]; then
    echo "test-mtp-mmproj-3926: the server DIED on the text request, FAIL (log $LOG)"; died
fi
if [ "$http" != 200 ] || [ -z "$tcontent" ]; then
    echo "test-mtp-mmproj-3926: text request failed (http=$http), FAIL (log $LOG)"; tail -20 "$LOG"; exit 5
fi
case "$tn" in
    ''|0) echo "test-mtp-mmproj-3926: MTP did not resume on the token batch (draft_n=$tn), FAIL (log $LOG)"; exit 6 ;;
esac
echo "test-mtp-mmproj-3926: OK"; rm -f "$LOG"; exit 0
