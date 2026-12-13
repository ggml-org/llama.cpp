#!/usr/bin/env python3
"""llama-chat - talk to a running llama-server via OpenAI-compatible API.

Streams the answer and the model reasoning ("thinking") live, with a
progress line (token count + t/s) updated in place.

Usage:
    llama-chat "your question"                 # one-shot
    llama-chat                                 # interactive REPL (Ctrl-D or /exit to quit)
    llama-chat --port 8080 --sys "You are terse." "question"
    llama-chat --think "question"             # show reasoning (slower)

REPL commands: /exit /clear /reset /think on|off /tokens N /save FILE
Env: PORT (8080), MODEL_NAME (ignored by server, cosmetic).
Requires only python3 stdlib (no jq/curl on the box).
"""
import argparse
import json
import os
import select
import sys
import time
import urllib.request

if hasattr(sys.stdout, "reconfigure"):  # POSIX locale: keep print() from crashing on cyrillic
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


CYR_LO = set("абвгдеёжзийклмнопрстуфхцчшщъыьэюя")


def cyr_score(text):
    # pick the decoding that looks like Russian text, not mojibake
    good = sum(1 for c in text if c.isascii() or c in CYR_LO
               or c in ",.!?;:-()[]{} '\"/%$" or c in "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")
    return good / max(len(text), 1)


FORCE_ENC = None


def dec_bytes(data):
    # locale on the box is POSIX and some terminals send cp1251/koi8-r,
    # so input() may raise UnicodeDecodeError; decode raw bytes ourselves
    if FORCE_ENC:
        return data.decode(FORCE_ENC, errors="replace")
    if data.isascii():
        return data.decode("ascii")
    best = None
    for enc in ("utf-8", "cp1251", "koi8-r"):
        try:
            text = data.decode(enc)
        except UnicodeDecodeError:
            continue
        score = cyr_score(text)
        if best is None or score > best[1]:
            best = (text, score, enc)
    if best is None:
        return data.decode("utf-8", errors="replace")
    return best[0]


def read_line(prompt):
    sys.stdout.write(prompt)
    sys.stdout.flush()
    data = b""
    while True:
        b = os.read(0, 1)
        if not b:
            if not data:
                raise EOFError
            break
        if b == b"\n":
            break
        data += b
    return dec_bytes(data)


def clean(s):
    # argv/decoded text may carry surrogates under the C locale
    return s.encode("utf-8", "replace").decode("utf-8")


ESC = "\x1b"


def fmt_tps(n, dt):
    return f"{n / dt:.1f} t/s" if dt > 0.05 and n else "? t/s"


def ask(port, messages, temperature=0.2, max_tokens=2048, timeout=3600,
        think=True):
    # stream reasoning + answer live; status line shows tokens and t/s
    body = {
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if think is not None:
        body["chat_template_kwargs"] = {"enable_thinking": bool(think)}
    tty = sys.stdout.isatty()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    phase = "prompt"          # prompt -> reason -> text
    n_re = n_tx = 0
    texts, reasons = [], []
    usage, timings = {}, {}
    prompt_line = [True]      # prompt-phase status may be redrawn in place
    last_beat = [0.0]

    def status():
        # prompt phase only: cursor sits on a dedicated empty line
        if not tty or not prompt_line[0]:
            return
        dt = time.monotonic() - t0
        sys.stdout.write("\r\x1b[2K\x1b[2m[prompt ... %.1fs]\x1b[0m" % dt)
        sys.stdout.flush()

    def clr():
        if tty and prompt_line[0]:
            sys.stdout.write("\r\x1b[2K")
            sys.stdout.flush()
        prompt_line[0] = False

    def put(txt):
        # while on the status line (prompt phase) rewrite it; later append
        if not tty:
            return
        if prompt_line[0]:
            clr()
            sys.stdout.write(txt)
            sys.stdout.flush()
            return
        if "\n" in txt:
            # line breaks: commit current line(s) plainly
            lines = txt.split("\n")
            for i, ln in enumerate(lines):
                if i:
                    sys.stdout.write("\n")
                sys.stdout.write(ln)
            sys.stdout.flush()
            return
        sys.stdout.write(txt)
        sys.stdout.flush()

    def beat():
        # progress pulse while streaming: dim dot every ~2s, counter every ~8s
        if not tty or phase == "prompt":
            return
        now = time.monotonic()
        dt = now - t0
        if dt - last_beat[0] < 2.0:
            return
        last_beat[0] = dt
        n = n_re if phase == "reason" else n_tx
        if int(dt) % 8 < 2 and n:
            sys.stdout.write("\x1b[2m [%d tok, %s]\x1b[0m" % (n, fmt_tps(n, dt)))
        else:
            sys.stdout.write("\x1b[2m\u00b7\x1b[0m")
        sys.stdout.flush()

    status()
    r = urllib.request.urlopen(req, timeout=timeout)
    buf = b""
    while True:
        ready = select.select([r], [], [], 0.4)[0]
        if not ready:
            status()
            beat()
            continue
        data = r.read1(65536) if hasattr(r, "read1") else r.read(1)
        if not data:
            break
        buf += data
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            try:
                chunk = json.loads(line[5:].decode())
            except Exception:
                continue
            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("timings"):
                timings = chunk["timings"]
            ch0 = (chunk.get("choices") or [{}])[0]
            delta = ch0.get("delta") or {}
            rc = delta.get("reasoning_content") or ""
            tx = delta.get("content") or ""
            if rc:
                if phase == "prompt":
                    status()
                    phase = "reason"
                    put(ESC + "[2m")
                n_re += 1
                reasons.append(rc)
                put(rc)
                status()
            if tx:
                if phase != "text":
                    if phase == "reason":
                        put(ESC + "[0m")
                        sys.stdout.write("\n")
                    phase = "text"
                n_tx += 1
                texts.append(tx)
                put(tx)
                status()
    clr()
    reason = "".join(reasons).strip()
    text = "".join(texts).strip()
    if not tty and reason:
        print("[thinking]")
        print(reason)
        print("[/thinking]")
    if not tty:
        print(text)
    return text, reason, usage, timings


def summarize(usage, timings, t_total):
    p = usage.get("prompt_tokens", 0)
    g = usage.get("completion_tokens", 0)
    parts = [f"{p} prompt / {g} gen tok"]
    if timings:
        pp = timings.get("prompt_per_second", 0.0)
        gp = timings.get("predicted_per_second", 0.0)
        if pp:
            parts.append(f"pp {pp:.1f} t/s")
        if gp:
            parts.append(f"tg {gp:.2f} t/s")
        c = timings.get("cache_n", 0)
        if c:
            parts.append(f"cache {c}")
    parts.append(f"{t_total:.1f}s")
    print("[" + " | ".join(parts) + "]", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8080)))
    ap.add_argument("--sys", default="You are a helpful, concise assistant.")
    ap.add_argument("--temp", type=float, default=0.2)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--no-think", action="store_true",
                    help="(kept for compatibility; thinking is off by default now)")
    ap.add_argument("--think", action="store_true",
                    help="enable model reasoning: shows thinking, ~9x slower")
    ap.add_argument("--enc", choices=("utf-8", "cp1251", "koi8-r"),
                    help="force terminal input encoding (auto-detected by default)")
    ap.add_argument("prompt", nargs="*")
    args = ap.parse_args()
    args.sys = clean(args.sys)
    if args.enc:
        globals()["FORCE_ENC"] = args.enc

    health = urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=10)
    if json.load(health).get("status") != "ok":
        sys.exit("server not healthy")

    think = args.think  # opt-in: measured 8.8x slower with reasoning on
    max_tokens = args.max_tokens

    def one(messages):
        t0 = time.monotonic()
        text, reason, usage, timings = ask(
            args.port, messages, args.temp, max_tokens, think=think)
        if not text and reason:
            text = reason
        if not sys.stdout.isatty():
            pass  # ask() already printed
        print()
        summarize(usage, timings, time.monotonic() - t0)

    if args.prompt:
        one([{"role": "system", "content": args.sys},
             {"role": "user", "content": clean(" ".join(args.prompt))}])
        return

    history = [{"role": "system", "content": args.sys}]
    print(f"Chat with 127.0.0.1:{args.port} - Ctrl-D or /exit to quit")
    print("commands: /think on|off  /clear  /tokens N  /save FILE  /exit")

    while True:
        try:
            q = read_line("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q in ("/exit", "/quit"):
            break
        if q == "/clear":
            history = [{"role": "system", "content": args.sys}]
            print("[history cleared]")
            continue
        if q.startswith("/think"):
            arg = q.split()[-1] if len(q.split()) > 1 else ("on" if think else "off")
            think = arg == "on"
            print(f"[thinking {arg}]")
            continue
        if q.startswith("/tokens"):
            try:
                max_tokens = int(q.split()[-1])
                print(f"[max tokens {max_tokens}]")
            except (ValueError, IndexError):
                print(f"[max tokens {max_tokens}]")
            continue
        if q.startswith("/save"):
            try:
                path = os.path.expanduser(q.split()[-1])
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(history, f, ensure_ascii=False, indent=1)
                print(f"[saved {path}]")
            except (ValueError, IndexError, OSError) as e:
                print(f"[save failed: {e}]")
            continue
        history.append({"role": "user", "content": q})
        try:
            t0 = time.monotonic()
            text, reason, usage, timings = ask(
                args.port, history, args.temp, max_tokens, think=think)
        except Exception as e:
            print(f"[error] {e}", file=sys.stderr)
            history.pop()
            continue
        if not text and reason:
            text = reason
        print()
        summarize(usage, timings, time.monotonic() - t0)
        history.append({"role": "assistant", "content": text})


if __name__ == "__main__":
    main()
