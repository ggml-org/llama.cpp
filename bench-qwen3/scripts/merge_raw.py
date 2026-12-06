"""Merge per-run llama-bench CSVs into one file per day.

Each output row gets a leading `tag` column (the run tag). The merged file is
what goes into git; the per-run files stay local for analysis.
"""

import csv
import glob
import sys


def main(pattern, out):
    files = [f for f in sorted(glob.glob(pattern)) if not f.endswith("-all.csv")]
    header = None
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for path in files:
            tag = path.rsplit("\\", 1)[-1].rsplit("/", 1)[-1][:-4]
            rows = list(csv.reader(open(path, newline="", encoding="utf-8")))
            if not rows:
                continue
            if header is None:
                header = ["tag"] + rows[0]
                w.writerow(header)
            for r in rows[1:]:
                w.writerow([tag] + r)
    print(f"[merge] {len(files)} files -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
