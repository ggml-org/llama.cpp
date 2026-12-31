import json
import shutil
import tempfile
import unittest
from pathlib import Path

import analyze_tree_sitter
from analyze_files import graph_metrics


class TreeSitterTest(unittest.TestCase):
    def test_extracts_functions_and_calls(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "src/b.cpp"
            source.parent.mkdir()
            source.write_text("int b() { return a(); }\n")
            job = (root, source, root, [], ["src"], ["include/a.h"], None)
            preprocessed = (
                '# 1 "src/a.cpp"\nint a() { return 1; }\n'
                '# 1 "src/b.cpp"\nint b() { return a(); }\n'
            )
            functions, calls = analyze_tree_sitter.extract(job, preprocessed)
            self.assertEqual(set(functions), {"a", "b"})
            self.assertEqual(calls, [("b", ["a"], True)])

    def test_source_map_tracks_line_markers(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_map = analyze_tree_sitter.SourceMap(
                '# 1 "src/a.cpp"\nint a();\n# 42 "include/a.h"\nint b();\n',
                root / "default.cpp",
            )
            path, line = source_map.location(1, root)
            self.assertEqual(path, root / "src/a.cpp")
            self.assertEqual(line, 1)
            path, line = source_map.location(3, root)
            self.assertEqual(path, root / "include/a.h")
            self.assertEqual(line, 42)

    def test_resolution_uses_only_unambiguous_fallbacks(self):
        functions = {
            "caller": "caller",
            "ns::a": "ns::a",
            "other::a": "other::a",
            "b": "b",
        }
        raw_calls = [
            ("caller", ["a"], True),
            ("caller", ["b"], True),
            ("caller", ["ns::a"], False),
        ]
        calls = analyze_tree_sitter.resolve_calls(functions, raw_calls)
        self.assertIn(("caller", "b"), calls)
        self.assertIn(("caller", "ns::a"), calls)
        self.assertNotIn(("caller", "other::a"), calls)
        self.assertEqual(len(calls), 2)

    @unittest.skipUnless(shutil.which("clang++"), "clang++ is required")
    def test_preprocesses_compile_commands(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "include").mkdir()
            (root / "src").mkdir()
            (root / "include/a.h").write_text("int a();\n")
            (root / "src/a.cpp").write_text("int a() { return 1; }\n")
            (root / "src/b.cpp").write_text('#include "a.h"\nint b() { return a(); }\n')
            entries = []
            for name in ("a.cpp", "b.cpp"):
                source = root / "src" / name
                entries.append({
                    "directory": str(root),
                    "file": str(source),
                    "command": f"c++ -std=c++17 -I{root / 'include'} -c {source} -o {root / (name + '.o')}",
                })
            database = root / "compile_commands.json"
            database.write_text(json.dumps(entries))
            snapshot = analyze_tree_sitter.create_call_snapshot(
                root, database, scope_dirs=["src"], scope_files=["include/a.h"]
            )
            metrics = graph_metrics(snapshot["graph"], detailed=False)
            self.assertEqual(metrics["nodes"], 2)
            self.assertEqual(metrics["edges"], 1)
            self.assertEqual(metrics["cyclomatic_complexity"], 1)


if __name__ == "__main__":
    unittest.main()
