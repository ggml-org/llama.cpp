#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path

from report import BEGIN, END


def replace_block(body, fragment):
    if fragment.count(BEGIN) != 1 or fragment.count(END) != 1:
        raise ValueError("fragment must contain exactly one stats block")
    fragment_start = fragment.index(BEGIN)
    fragment_end = fragment.index(END)
    if fragment_start > fragment_end:
        raise ValueError("fragment markers are out of order")
    body_start = body.find(BEGIN)
    body_end = body.find(END)
    if body_start == -1 and body_end == -1:
        return body.rstrip() + "\n\n" + fragment.strip() + "\n"
    if body_start == -1 or body_end == -1 or body_start > body_end:
        raise ValueError("PR body has malformed stats markers")
    if body.find(BEGIN, body_start + len(BEGIN)) != -1 or body.find(END, body_end + len(END)) != -1:
        raise ValueError("PR body has duplicate stats markers")
    return body[:body_start] + fragment.strip() + body[body_end + len(END):]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Replace only the marked code-stats PR body block")
    parser.add_argument("current", type=Path)
    parser.add_argument("fragment", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        updated = replace_block(args.current.read_text(), args.fragment.read_text())
        args.output.write_text(updated)
        return 0
    except (OSError, ValueError) as error:
        print(f"pr_body: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
