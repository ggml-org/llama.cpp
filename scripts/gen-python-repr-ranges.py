#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Regenerate common/jinja/python-repr-ranges.h from Python's Unicode data."""

from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

EXPECTED_PYTHON = (3, 14)
EXPECTED_UNICODE = "16.0.0"


def main() -> None:
    if sys.version_info[:2] != EXPECTED_PYTHON or unicodedata.unidata_version != EXPECTED_UNICODE:
        raise SystemExit(
            f"this table needs Python {EXPECTED_PYTHON[0]}.{EXPECTED_PYTHON[1]} "
            f"with Unicode {EXPECTED_UNICODE}; got Python "
            f"{sys.version_info.major}.{sys.version_info.minor} with Unicode "
            f"{unicodedata.unidata_version}"
        )

    ranges: list[tuple[int, int]] = []
    start: int | None = None
    for cpt in range(0x110000):
        if not chr(cpt).isprintable():
            if start is None:
                start = cpt
        elif start is not None:
            ranges.append((start, cpt - 1))
            start = None
    if start is not None:
        ranges.append((start, 0x10FFFF))

    lines = [
        "// SPDX-License-Identifier: MIT",
        "#pragma once",
        "",
        f"// Generated from Python {sys.version_info.major}.{sys.version_info.minor} "
        f"unicodedata {unicodedata.unidata_version}: inclusive ranges of code",
        "// points for which str.isprintable() is false. Regenerate with the same",
        "// Python/Unicode version when updating the table.",
        "",
        "#include <cstdint>",
        "",
        "struct python_nonprintable_range {",
        "    uint32_t first;",
        "    uint32_t last;",
        "};",
        "",
        "static constexpr python_nonprintable_range python_nonprintable_ranges[] = {",
    ]
    lines.extend(f"    {{0x{first:06X}, 0x{last:06X}}}," for first, last in ranges)
    lines.extend(["};", ""])

    out = Path(__file__).resolve().parents[1] / "common" / "jinja" / "python-repr-ranges.h"
    out.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
