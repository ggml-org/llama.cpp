"""Download Qwen3-0.6B GGUF quantization levels from ModelScope.

Only stdlib is used (ssl/urllib), because the Windows sandbox forbids
schannel-based clients (PowerShell/curl/git) but allows Python urllib.

Manifest entries:
    name          local file name under models/
    url           ModelScope resolve URL
    size          exact byte size (used to detect truncated downloads)
    sha256        expected hash when known (None = record on first download)
"""

import hashlib
import json
import os
import ssl
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(os.path.dirname(ROOT), "models")

BASE = "https://www.modelscope.cn/models/unsloth/Qwen3-0.6B-GGUF/resolve/master/"

MANIFEST = [
    {
        "name": "Qwen3-0.6B-Q4_K_M.gguf",
        "url": BASE + "Qwen3-0.6B-Q4_K_M.gguf",
        "size": 396705472,
        "sha256": "AC2D97712095A558E31573F62F466A3F9D93990898B0EC79D7C974C1780D524A",
    },
    {"name": "Qwen3-0.6B-Q8_0.gguf",   "url": BASE + "Qwen3-0.6B-Q8_0.gguf",   "size": 639447744, "sha256": None},
    {"name": "Qwen3-0.6B-Q6_K.gguf",   "url": BASE + "Qwen3-0.6B-Q6_K.gguf",   "size": 495107776, "sha256": None},
    {"name": "Qwen3-0.6B-Q5_K_M.gguf", "url": BASE + "Qwen3-0.6B-Q5_K_M.gguf", "size": 444415680, "sha256": None},
    {"name": "Qwen3-0.6B-Q3_K_M.gguf", "url": BASE + "Qwen3-0.6B-Q3_K_M.gguf", "size": 347127488, "sha256": None},
    {"name": "Qwen3-0.6B-Q2_K.gguf",   "url": BASE + "Qwen3-0.6B-Q2_K.gguf",   "size": 296238784, "sha256": None},
]


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest().upper()


def download(url, dest, timeout=600):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    r = urllib.request.urlopen(req, timeout=timeout, context=ctx)
    part = dest + ".part"
    n = 0
    t0 = time.time()
    with open(part, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            n += len(b)
    os.replace(part, dest)
    return n, time.time() - t0


def main():
    want = sys.argv[1:] or [m["name"] for m in MANIFEST]
    os.makedirs(MODELS_DIR, exist_ok=True)
    for m in MANIFEST:
        if m["name"] not in want:
            continue
        dest = os.path.join(MODELS_DIR, m["name"])
        if os.path.exists(dest) and os.path.getsize(dest) == m["size"]:
            got = sha256(dest)
            if m["sha256"] and got != m["sha256"]:
                print(f"[fetch] {m['name']}: size ok but sha256 mismatch -> re-download")
            else:
                print(f"[fetch] {m['name']}: present ({m['size']} bytes, sha256={got})")
                m["sha256"] = m["sha256"] or got
                continue
        for attempt in range(1, 6):
            try:
                n, secs = download(m["url"], dest)
                if n != m["size"]:
                    print(f"[fetch] {m['name']}: truncated {n}/{m['size']} bytes, retry {attempt}")
                    continue
                got = sha256(dest)
                if m["sha256"] and got != m["sha256"]:
                    print(f"[fetch] {m['name']}: sha256 mismatch, retry {attempt}")
                    continue
                print(f"[fetch] {m['name']}: {n} bytes in {secs:.1f}s sha256={got}")
                m["sha256"] = got
                break
            except Exception as e:  # noqa: BLE001 - network errors are retried
                print(f"[fetch] {m['name']}: attempt {attempt} failed: {type(e).__name__}: {e}")
        else:
            raise SystemExit(f"failed to fetch {m['name']}")

    with open(os.path.join(MODELS_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(MANIFEST, f, indent=2)
    print("[fetch] manifest -> models/manifest.json")


if __name__ == "__main__":
    main()
