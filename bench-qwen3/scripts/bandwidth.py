"""Measure achievable memory bandwidth with numpy (copy and triad).

Decode of a 0.6B model is bandwidth bound: every generated token reads the
whole weight matrix once. This script gives the machine's practical peak
so measured tokens/s can be compared against a roofline estimate.
"""

import json
import os
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "bandwidth.json")

N = 32 * 1024 * 1024  # float64 elements -> 256 MiB per array
REPEATS = 12


def timed(fn, repeats=REPEATS):
    fn()  # warm up
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def main():
    a = np.ones(N, dtype=np.float64)
    b = np.ones(N, dtype=np.float64)
    c = np.ones(N, dtype=np.float64)
    bytes_per_array = a.nbytes

    t_copy = timed(lambda: np.copyto(a, b))
    t_triad = timed(lambda: np.add(b, c, out=a))

    copy_gbs = 2 * bytes_per_array / t_copy / 1e9        # read + write
    triad_gbs = 3 * bytes_per_array / t_triad / 1e9      # 2 reads + 1 write

    result = {
        "array_mib": round(bytes_per_array / 2**20, 1),
        "copy_gbs": round(copy_gbs, 2),
        "triad_gbs": round(triad_gbs, 2),
        "copy_seconds": round(t_copy, 4),
        "triad_seconds": round(t_triad, 4),
        "numpy": np.__version__,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
