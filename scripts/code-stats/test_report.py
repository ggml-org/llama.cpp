import csv
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import report


class CompactReportTest(unittest.TestCase):
    def git(self, repo, *args):
        return subprocess.run(
            ["git", *args], cwd=repo, check=True, capture_output=True, text=True
        ).stdout.strip()

    def write(self, repo, relative, text):
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def commit(self, repo, message):
        self.git(repo, "add", "-A")
        self.git(
            repo,
            "-c", "user.name=Code Stats",
            "-c", "user.email=code-stats@example.invalid",
            "commit", "-m", message,
        )
        return self.git(repo, "rev-parse", "HEAD")

    def assert_compact_schema(self, data):
        self.assertEqual(data["schema_version"], 3)
        self.assertNotIn("commits", data)
        expected = set(report.CSV_FIELDS)
        for entry in data["entries"]:
            self.assertEqual(set(entry), expected)

    def test_load_targets(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "targets.json"
            path.write_text(json.dumps([
                {"name": "one", "scope_dirs": ["src"]},
                {"name": "two", "include_dirs": [], "scope_files": ["include/a.h"]},
            ]))
            targets = report.load_targets(path)
            self.assertEqual([target["name"] for target in targets], ["one", "two"])
            self.assertIsNone(targets[0]["include_dirs"])
            self.assertEqual(targets[0]["call_source_dirs"], ["src"])
            self.assertEqual(targets[1]["include_dirs"], [])
            path.write_text(json.dumps([{"name": "one"}, {"name": "one"}]))
            with self.assertRaises(ValueError):
                report.load_targets(path)

    def test_merge_base_and_pr_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "repo"
            repo.mkdir()
            self.git(repo, "init", "-b", "master")
            self.write(repo, "include/a.h", "#pragma once\n")
            self.write(repo, "src/a.cpp", '#include "a.h"\nint a() { return 1; }\n')
            self.commit(repo, "add a")
            self.write(repo, "include/b.h", '#pragma once\n#include "a.h"\n')
            self.write(repo, "src/b.cpp", '#include "b.h"\nint b() { return 2; }\n')
            base = self.commit(repo, "add b")
            self.write(repo, "include/b.h", '#pragma once\n#include "a.h"\n#include "c.h"\n')
            self.write(repo, "include/c.h", '#pragma once\n#include "b.h"\n')
            self.write(repo, "src/c.cpp", '#include "b.h"\n#include "c.h"\nint c() { return 3; }\n')
            head = self.commit(repo, "add c and a header cycle")
            output = root / "output"
            result = report.main([
                str(repo),
                "--base", base,
                "--head", head,
                "--output-dir", str(output),
                "--include-dir", "include",
                "--include-dir", "src",
                "--include-tests",
                "--artifact-base-url", "https://example.invalid/artifacts",
                "--run-url", "https://example.invalid/run",
                "--commit-url", "https://example.invalid/commit/{commit}",
                "--target-name", "libllama",
            ])
            self.assertEqual(result, 0)
            data = json.loads((output / "metrics.json").read_text())
            self.assertEqual(data["base"], base)
            self.assertEqual(data["head"], head)
            self.assertEqual(data["merge_base"], base)
            self.assertEqual(len(data["entries"]), 2)
            self.assertEqual(data["entries"][0]["sha"], base)
            self.assertEqual(data["entries"][0]["role"], "merge-base")
            self.assertEqual(data["entries"][-1]["role"], "pr-head")
            self.assert_compact_schema(data)
            metrics = data["entries"][-1]
            self.assertEqual(metrics["file_cyclomatic_complexity"], 3)
            self.assertIsNone(metrics["function_cyclomatic_complexity"])
            with (output / "metrics.csv").open() as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, list(report.CSV_FIELDS))
                self.assertEqual(len(list(reader)), 2)
            report_text = (output / "report.md").read_text()
            self.assertIn("## Code stats", report_text)
            self.assertIn("| Target | C(files) | C(files)/N | C(calls) | C(calls)/N |", report_text)
            self.assertIn("| `libllama` |", report_text)
            self.assertIn(report.BEGIN, report_text)
            self.assertIn(report.END, report_text)
            self.assertNotIn("| Merge-base → PR head |", report_text)
            self.assertNotIn("File cyclomatic[^file-cyclomatic]", report_text)
            self.assertNotIn("Function cyclomatic[^function-cyclomatic]", report_text)
            self.assertIn("https://example.invalid/artifacts/metrics.csv", report_text)
            self.assertIn("https://example.invalid/artifacts/metrics.json", report_text)
            self.assertNotIn("Latest master", report_text)
            self.assertNotIn("| State | Commit |", report_text)
            self.assertNotIn("<details>", report_text)
            self.assertNotIn("plot.png", report_text)
            self.assertNotIn("Mean impact", report_text)
            self.assertNotIn("| LOC |", report_text)
            self.assertFalse((output / "plot.png").exists())

    def test_multi_target_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "repo"
            repo.mkdir()
            self.git(repo, "init", "-b", "master")
            for relative, source in {
                "src/a.cpp": "int a() { return 1; }\n",
                "ggml/src/ggml.c": "int g(void) { return 1; }\n",
                "common/common.cpp": "int c() { return 1; }\n",
                "tools/server/server.cpp": "int s() { return 1; }\n",
            }.items():
                self.write(repo, relative, source)
            base = self.commit(repo, "base")
            self.write(repo, "src/b.cpp", "int b() { return 2; }\n")
            head = self.commit(repo, "head")
            config = root / "targets.json"
            config.write_text(json.dumps([
                {"name": "libggml-base", "include_dirs": [], "scope_dirs": ["ggml/src"]},
                {"name": "libllama", "include_dirs": [], "scope_dirs": ["src"]},
                {"name": "libcommon", "include_dirs": [], "scope_dirs": ["common"]},
                {"name": "tools/server", "include_dirs": [], "scope_dirs": ["tools/server"]},
            ]))
            output = root / "output"
            result = report.main([
                str(repo), "--base", base, "--head", head, "--output-dir", str(output),
                "--targets", str(config),
            ])
            self.assertEqual(result, 0)
            data = json.loads((output / "metrics.json").read_text())
            self.assertEqual(data["schema_version"], report.TARGET_SCHEMA_VERSION)
            self.assertEqual(
                [target["name"] for target in data["targets"]],
                ["libggml-base", "libllama", "libcommon", "tools/server"],
            )
            self.assertEqual(data["targets"][1]["entries"][-1]["file_cyclomatic_complexity"], 2)
            with (output / "metrics.csv").open() as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, list(report.TARGET_CSV_FIELDS))
                self.assertEqual(len(list(reader)), 8)
            report_text = (output / "report.md").read_text()
            self.assertIn("| Target | C(files) | C(files)/N | C(calls) | C(calls)/N |", report_text)
            for name in ("libggml-base", "libllama", "libcommon", "tools/server"):
                self.assertEqual(report_text.count(f"| `{name}` |"), 1)
            self.assertNotIn("## Code stats:", report_text)

    def test_normalized_columns(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = "1" * 40
            head = "2" * 40
            entries = [
                {
                    "role": "merge-base",
                    "sha": base,
                    "committed_at": "2026-01-01T00:00:00Z",
                    "subject": "base",
                    "file_nodes": 2,
                    "call_nodes": 2,
                    "file_cyclomatic_complexity": 1,
                    "function_cyclomatic_complexity": 2,
                },
                {
                    "role": "pr-head",
                    "sha": head,
                    "committed_at": "2026-01-02T00:00:00Z",
                    "subject": "head",
                    "file_nodes": 4,
                    "call_nodes": 4,
                    "file_cyclomatic_complexity": 3,
                    "function_cyclomatic_complexity": 8,
                },
            ]
            output = Path(temporary) / "report.md"
            report.write_report(
                output,
                {"base": base, "head": head, "merge_base": base},
                entries,
                "",
                "",
                "",
                target="demo",
            )
            text = output.read_text()
            self.assertIn("| Target | C(files) | C(files)/N | C(calls) | C(calls)/N |", text)
            self.assertIn("| `demo` | 1 → 3 (+2) | 0.500 → 0.750 (+0.250) | 2 → 8 (+6) | 1.000 → 2.000 (+1.000) |", text)

    @unittest.skipUnless(os.environ.get("ANALYZE_LIBCLANG"), "set ANALYZE_LIBCLANG to run call graph tests")
    def test_function_cyclomatic_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "repo"
            repo.mkdir()
            self.git(repo, "init", "-b", "master")
            self.write(repo, "include/a.h", "#pragma once\nint a();\n")
            self.write(repo, "src/a.cpp", '#include "a.h"\nint a() { return 1; }\n')
            self.write(repo, "src/main.cpp", '#include "a.h"\nint main() { return a(); }\n')
            base = self.commit(repo, "add base calls")
            self.write(repo, "include/b.h", "#pragma once\nint b();\n")
            self.write(repo, "src/b.cpp", '#include "b.h"\n#include "a.h"\nint b() { return a(); }\n')
            self.write(repo, "src/main.cpp", '#include "a.h"\n#include "b.h"\nint main() { return a() + b(); }\n')
            head = self.commit(repo, "add direct calls")
            output = root / "output"
            result = report.main([
                str(repo),
                "--base", base,
                "--head", head,
                "--output-dir", str(output),
                "--include-dir", "include",
                "--include-dir", "src",
                "--calls",
                "--libclang", os.environ["ANALYZE_LIBCLANG"],
                "--jobs", "2",
                "--call-jobs", "2",
            ])
            self.assertEqual(result, 0)
            data = json.loads((output / "metrics.json").read_text())
            self.assert_compact_schema(data)
            self.assertEqual(len(data["entries"]), 2)
            base_metrics = data["entries"][0]
            head_metrics = data["entries"][-1]
            self.assertEqual(base_metrics["file_cyclomatic_complexity"], 1)
            self.assertEqual(base_metrics["function_cyclomatic_complexity"], 1)
            self.assertEqual(head_metrics["file_cyclomatic_complexity"], 2)
            self.assertEqual(head_metrics["function_cyclomatic_complexity"], 2)
            report_text = (output / "report.md").read_text()
            self.assertIn("| Target | C(files) | C(files)/N | C(calls) | C(calls)/N |", report_text)
            self.assertNotIn("Function cyclomatic[^function-cyclomatic]", report_text)
            self.assertIn("1 → 2 (+1)", report_text)
            self.assertNotIn("plot.png", report_text)
            self.assertFalse((output / "plot.png").exists())

    def test_compile_commands_use_c_and_cpp_compilers(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write(root, "include/a.h", "#pragma once\n")
            self.write(root, "src/a.c", '#include "a.h"\nint a(void) { return 1; }\n')
            self.write(root, "src/b.cpp", '#include "a.h"\nint b() { return 2; }\n')
            self.write(root, "src/upper.C", '#include "a.h"\nint upper() { return 3; }\n')
            output = root / "compile_commands.json"
            report.write_compile_commands(
                root,
                output,
                ["include"],
                ["src"],
                root / "objects",
            )
            entries = json.loads(output.read_text())
            commands = {entry["file"]: entry["command"] for entry in entries}
            self.assertTrue(commands["src/a.c"].startswith("cc -std=c17"))
            self.assertTrue(commands["src/b.cpp"].startswith("c++ -std=c++17"))
            self.assertTrue(commands["src/upper.C"].startswith("c++ -std=c++17"))

    def test_identical_call_scope_uses_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "repo"
            repo.mkdir()
            self.git(repo, "init", "-b", "master")
            self.write(repo, "include/a.h", "#pragma once\nint a();\n")
            self.write(repo, "src/main.cpp", '#include "a.h"\nint main() { return a(); }\n')
            self.write(repo, "README.md", "first\n")
            first = self.commit(repo, "first")
            self.write(repo, "README.md", "second\n")
            second = self.commit(repo, "documentation only")
            work = root / "work"
            work.mkdir()
            analysis = report.Analysis(
                repo,
                work,
                ["include", "src"],
                False,
                "fake-libclang",
                ["src"],
                scope_dirs=["src"],
                scope_files=["include/a.h"],
            )
            snapshot = {
                "version": 1,
                "kind": "calls",
                "root": "",
                "scope": {"mode": "test"},
                "graph": {"nodes": [], "edges": []},
            }
            with mock.patch("analyze_calls.create_call_snapshot", return_value=snapshot) as create:
                first_record = analysis.analyze({"sha": first, "role": "merge-base"})
                second_record = analysis.analyze({"sha": second, "role": "pr-head"})
            self.assertEqual(create.call_count, 1)
            self.assertEqual(analysis.call_cache_hits, 1)
            self.assertEqual(first_record["call_snapshot"]["root"], str(first_record["root"]))
            self.assertEqual(second_record["call_snapshot"]["root"], str(second_record["root"]))
            self.assertEqual(second_record["call_metrics"]["cyclomatic_complexity"], 0)

    def test_model_sources_are_batched_into_unity_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write(root, "src/models/a.cpp", "int a() { return 1; }\n")
            self.write(root, "src/models/b.cpp", "int b() { return 2; }\n")
            output = root / "compile_commands.json"
            report.write_compile_commands(
                root,
                output,
                [],
                ["src"],
                root / "objects",
            )
            entries = json.loads(output.read_text())
            self.assertEqual(len(entries), 1)
            unity = entries[0]
            self.assertIn(".code-stats-unity", unity["file"])
            text = (root / unity["file"]).read_text()
            self.assertIn(str((root / "src/models/a.cpp").resolve()), text)
            self.assertIn(str((root / "src/models/b.cpp").resolve()), text)

    def test_unity_batches_separate_duplicate_static_symbols(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write(root, "src/models/a.cpp", "static int same() { return 1; }\n")
            self.write(root, "src/models/b.cpp", "static int same() { return 2; }\n")
            output = root / "compile_commands.json"
            report.write_compile_commands(
                root,
                output,
                [],
                ["src"],
                root / "objects",
            )
            entries = json.loads(output.read_text())
            self.assertEqual(len(entries), 2)
            self.assertNotEqual(entries[0]["file"], entries[1]["file"])

    def test_generates_missing_llama_version_header(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write(
                root,
                "src/llama-version.h.in",
                '#define LLAMA_VERSION "@LLAMA_VERSION@"\n#define LLAMA_COMMIT "@LLAMA_BUILD_COMMIT@"\n',
            )
            output = root / "compile_commands.json"
            report.write_compile_commands(
                root,
                output,
                [],
                ["src"],
                root / "objects",
            )
            text = (root / "src/llama-version.h").read_text()
            self.assertIn('#define LLAMA_VERSION "unknown"', text)
            self.assertIn('#define LLAMA_COMMIT "unknown"', text)

    def test_implicit_include_tree_invalidates_call_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "repo"
            repo.mkdir()
            self.git(repo, "init", "-b", "master")
            self.write(repo, "include/a.h", "#pragma once\nint a();\n")
            self.write(repo, "src/main.cpp", '#include "a.h"\nint main() { return a(); }\n')
            first = self.commit(repo, "first")
            self.write(repo, "include/a.h", "#pragma once\nint a(int);\n")
            second = self.commit(repo, "change header")
            work = root / "work"
            work.mkdir()
            analysis = report.Analysis(
                repo,
                work,
                [],
                False,
                "fake-libclang",
                ["src"],
                scope_dirs=["src"],
            )
            snapshot = {
                "version": 1,
                "kind": "calls",
                "root": "",
                "scope": {"mode": "test"},
                "graph": {"nodes": [], "edges": []},
            }
            with mock.patch("analyze_calls.create_call_snapshot", return_value=snapshot) as create:
                analysis.analyze({"sha": first, "role": "merge-base"})
                analysis.analyze({"sha": second, "role": "pr-head"})
            self.assertEqual(create.call_count, 2)

    def test_head_as_merge_base_uses_one_entry(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "repo"
            repo.mkdir()
            self.git(repo, "init", "-b", "master")
            self.write(repo, "src/a.cpp", "int a() { return 1; }\n")
            head = self.commit(repo, "only commit")
            metadata = report.collect_entries(repo, head, head)
            self.assertEqual(metadata["merge_base"], head)
            self.assertEqual(len(metadata["entries"]), 1)
            self.assertEqual(metadata["entries"][0]["role"], "pr-head")
            output = root / "output"
            result = report.main([
                str(repo), "--base", head, "--head", head, "--output-dir", str(output),
            ])
            self.assertEqual(result, 0)
            data = json.loads((output / "metrics.json").read_text())
            self.assert_compact_schema(data)
            self.assertEqual(len(data["entries"]), 1)
            report_text = (output / "report.md").read_text()
            self.assertIn("1 → 1 (+0)", report_text)
            self.write(repo, "src/b.cpp", "int b() { return 2; }\n")
            descendant = self.commit(repo, "descendant of head")
            ancestor = report.collect_entries(repo, descendant, head)
            self.assertEqual(ancestor["merge_base"], head)
            self.assertEqual(len(ancestor["entries"]), 1)
            self.assertEqual(ancestor["entries"][0]["role"], "pr-head")


if __name__ == "__main__":
    unittest.main()
