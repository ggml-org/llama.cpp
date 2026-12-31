import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import analyze_files
import analyze_calls


class FileGraphTest(unittest.TestCase):
    def test_relative_root(self):
        self.assertEqual(
            analyze_files.relative_path(Path("."), Path("src/a.cpp")),
            "src/a.cpp",
        )

    def test_c_cycle_and_comparison(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = root / "base"
            head = root / "head"
            for project in (base, head):
                (project / "src").mkdir(parents=True)
                (project / "src/a.c").write_text('#include "a.h"\n')
                (project / "src/a.h").write_text('#include "b.h"\n')
            (base / "src/b.h").write_text('#include "a.h"\n')
            (head / "src/b.h").write_text("#pragma once\n")
            base_snapshot = analyze_files.create_file_snapshot(base)
            head_snapshot = analyze_files.create_file_snapshot(head)
            base_metrics = analyze_files.graph_metrics(base_snapshot["graph"])
            head_metrics = analyze_files.graph_metrics(head_snapshot["graph"])
            self.assertEqual(base_metrics["nodes"], 3)
            self.assertEqual(base_metrics["cyclic_nodes"], 2)
            self.assertEqual(base_metrics["cyclomatic_complexity"], 2)
            self.assertEqual(head_metrics["cyclic_nodes"], 0)
            self.assertEqual(head_metrics["cyclomatic_complexity"], 1)
            comparison = analyze_files.compare_snapshots(base_snapshot, head_snapshot)
            self.assertEqual(comparison["graph"]["delta"]["cyclic_nodes"], -2)
            self.assertEqual(comparison["graph"]["delta"]["cyclomatic_complexity"], -1)
            self.assertEqual(comparison["graph"]["removed_edges"]["count"], 1)

    def test_cpp_suffixes_and_shared_header(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "src").mkdir()
            (root / "src/a.cpp").write_text('#include "a.hpp"\n')
            (root / "src/b.cpp").write_text('#include "a.hpp"\n')
            (root / "src/a.hpp").write_text("#pragma once\n")
            snapshot = analyze_files.create_file_snapshot(root)
            metrics = analyze_files.graph_metrics(snapshot["graph"])
            lightweight = analyze_files.graph_metrics(snapshot["graph"], detailed=False)
            self.assertEqual(metrics["nodes"], 3)
            self.assertEqual(metrics["edges"], 2)
            self.assertEqual(metrics["cyclic_nodes"], 0)
            self.assertEqual(metrics["weak_components"], 1)
            self.assertEqual(metrics["cyclomatic_complexity"], 1)
            self.assertEqual(lightweight["cyclomatic_complexity"], metrics["cyclomatic_complexity"])
            self.assertNotIn("mean_impact", lightweight)

    def test_self_loop(self):
        metrics = analyze_files.graph_metrics(
            {"nodes": ["a"], "edges": [["a", "a"]]}
        )
        self.assertEqual(metrics["cyclic_nodes"], 1)
        self.assertEqual(metrics["cyclic_edges"], 1)
        self.assertEqual(metrics["cyclomatic_complexity"], 2)
        self.assertEqual(metrics["mean_impact"], 0)

    def test_target_scope_limits_nodes_and_edges(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "src").mkdir()
            (root / "include").mkdir()
            (root / "common").mkdir()
            (root / "src/a.cpp").write_text('#include "a.h"\n#include "outside.h"\n')
            (root / "src/a.h").write_text("#pragma once\n")
            (root / "include/llama.h").write_text('#include "a.h"\n')
            (root / "common/outside.h").write_text("#pragma once\n")
            snapshot = analyze_files.create_file_snapshot(
                root,
                scope_dirs=["src"],
                scope_files=["include/llama.h"],
            )
            self.assertEqual(
                snapshot["graph"]["nodes"],
                ["include/llama.h", "src/a.cpp", "src/a.h"],
            )
            self.assertEqual(
                snapshot["graph"]["edges"],
                [["include/llama.h", "src/a.h"], ["src/a.cpp", "src/a.h"]],
            )
            self.assertEqual(snapshot["scope"]["scope_dirs"], ["src"])
            self.assertEqual(snapshot["scope"]["scope_files"], ["include/llama.h"])

    def test_scope_mismatch_is_rejected(self):
        base = {"kind": "files", "scope": {"include_tests": False}}
        head = {"kind": "files", "scope": {"include_tests": True}}
        with self.assertRaises(ValueError):
            analyze_files.compare_snapshots(base, head)


class CursorKindTest(unittest.TestCase):
    def test_unknown_kind_name_is_ignored(self):
        class UnknownKind:
            @property
            def name(self):
                raise ValueError("unknown cursor kind")

        class Cursor:
            kind = UnknownKind()

        self.assertEqual(analyze_calls.cursor_kind_name(Cursor()), "")


@unittest.skipUnless(
    os.environ.get("ANALYZE_LIBCLANG"),
    "set ANALYZE_LIBCLANG to run optional libclang tests",
)
class ClangCallTest(unittest.TestCase):
    def test_c_and_cpp_direct_calls(self):
        cases = (
            (
                ".c",
                os.environ.get("ANALYZE_CC", "cc"),
                "-std=c11",
                "int a(void) { return 1; }\n",
                "int a(void);\nint b(void) { return a(); }\n",
            ),
            (
                ".cpp",
                os.environ.get("ANALYZE_CXX", "c++"),
                "-std=c++17",
                "int a() { return 1; }\n",
                "int a();\nint b() { return a(); }\n",
            ),
        )
        for suffix, compiler, standard, a_source, b_source in cases:
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root / "src").mkdir()
                (root / "build").mkdir()
                a = root / "src" / f"a{suffix}"
                b = root / "src" / f"b{suffix}"
                a.write_text(a_source)
                b.write_text(b_source)
                entries = []
                for source in (a, b):
                    entries.append(
                        {
                            "directory": str(root),
                            "file": str(source),
                            "arguments": [
                                compiler,
                                standard,
                                "-c",
                                str(source),
                                "-o",
                                str(root / "build" / f"{source.stem}.o"),
                            ],
                        }
                    )
                database = root / "build/compile_commands.json"
                database.write_text(json.dumps(entries))
                snapshot = analyze_calls.create_call_snapshot(
                    root,
                    database,
                    os.environ["ANALYZE_LIBCLANG"],
                    jobs=2,
                )
                names = {
                    node["id"]: node["name"] for node in snapshot["graph"]["nodes"]
                }
                self.assertEqual(set(names.values()), {"a", "b"})
                edges = [
                    (names[source], names[target])
                    for source, target in snapshot["graph"]["edges"]
                ]
                self.assertEqual(edges, [("b", "a")])


if __name__ == "__main__":
    unittest.main()
