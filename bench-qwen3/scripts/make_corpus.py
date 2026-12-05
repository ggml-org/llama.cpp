"""Build the fixed perplexity corpus from in-repo English documentation.

Using files that ship with the repository keeps the corpus reproducible
(same content for every run, no network, MIT licensed).
"""

import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(ROOT)
OUT = os.path.join(ROOT, "results", "corpus", "ppl-corpus.txt")
LIMIT = 200_000


def main():
    docs = os.path.join(REPO, "docs")
    names = sorted(n for n in os.listdir(docs) if n.endswith(".md"))
    parts = []
    for n in names:
        with open(os.path.join(docs, n), encoding="utf-8", errors="ignore") as f:
            parts.append(f.read())
    text = "\n\n".join(parts)[:LIMIT]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest().upper()
    print(f"[corpus] files={len(names)} chars={len(text)} sha256={digest}")
    print(f"[corpus] -> {OUT}")


if __name__ == "__main__":
    sys.exit(main())
