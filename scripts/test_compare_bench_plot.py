import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("Plot tests require Matplotlib") from exc


class TestTokenAxes(unittest.TestCase):
    def plot(self, axis, sizes, *options):
        script = Path(__file__).with_name("compare-llama-bench.py")
        keys = ("cpu_info gpu_info backends n_gpu_layers n_cpu_moe tensor_buft_overrides model_filename model_type "
                "n_batch n_ubatch embeddings cpu_mask cpu_strict poll n_threads type_k type_v load_mode no_kv_offload "
                "split_mode main_gpu tensor_split flash_attn fit_target fit_min_ctx").split()
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "results.jsonl"
            with data.open("w", encoding="utf-8") as f:
                for build, speed in [("aaaaaaaa", 10), ("bbbbbbbb", 20)]:
                    for prompt, gen, depth in sizes:
                        row: dict[str, object] = {key: 1 for key in keys}
                        row.update(build_commit=build, test_time="2026-01-01", avg_ts=speed + prompt + gen + depth,
                                   n_prompt=prompt, n_gen=gen, n_depth=depth)
                        print(json.dumps(row), file=f)
            args = [str(script), "-t", "llama-bench", "-i", str(data), "-b", "aaaaaaaa", "-c", "bbbbbbbb",
                    "--plot", str(Path(directory) / "results.png"), "--plot_x", axis, *options]
            with patch.object(sys, "argv", args), patch.object(plt, "savefig"), patch.object(plt, "close"):
                runpy.run_path(str(script))
                figure = plt.gcf()
            self.addCleanup(plt.close, figure)
            values = []
            for ax in figure.axes:
                if not ax.lines:
                    continue
                baseline, compare = ax.lines
                x = np.asarray(baseline.get_xdata()).tolist()
                self.assertEqual(x, np.asarray(compare.get_xdata()).tolist())
                if "--plot_log_scale" in options:
                    self.assertEqual(ax.get_xscale(), "symlog" if 0 in x else "log")
                    self.assertLessEqual(ax.get_xlim()[0], min(x))
                values.append((np.asarray(baseline.get_ydata()).tolist(), np.asarray(compare.get_ydata()).tolist(), x))
            return sorted(values)

    def test_prompt_sweeps_keep_depth_separate(self):
        sizes = [(128, 0, 0), (32, 0, 0), (128, 0, 64), (32, 0, 64)]
        self.assertEqual(self.plot("n_prompt", sizes), [
            ([42, 138], [52, 148], [32, 128]),
            ([106, 202], [116, 212], [32, 128]),
        ])

    def test_generation_sweeps_keep_prompt_separate(self):
        sizes = [(64, 16, 0), (64, 8, 0), (32, 8, 0)]
        self.assertEqual(self.plot("n_gen", sizes), [([50], [60], [8]), ([82, 90], [92, 100], [8, 16])])

    def test_depth_sweeps_include_zero(self):
        sizes = [(0, 16, 0), (0, 16, 128), (0, 16, 32)]
        self.assertEqual(self.plot("n_depth", sizes), [([26, 58, 154], [36, 68, 164], [0, 32, 128])])

    def test_show_does_not_split_the_x_axis(self):
        sizes = [(32, 8, 0), (64, 8, 0), (32, 16, 0)]
        for axis in ("n_prompt", "n_gen"):
            with self.subTest(axis=axis):
                self.assertEqual(self.plot(axis, sizes, "--show", axis), self.plot(axis, sizes))

    def test_log_scale_keeps_zero_visible(self):
        sizes = [(0, 8, 0), (32, 8, 0), (32, 16, 0), (64, 16, 0)]
        self.assertEqual(self.plot("n_prompt", sizes, "--plot_log_scale"), self.plot("n_prompt", sizes))
