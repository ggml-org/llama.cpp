import csv
import json
import tempfile
import unittest
from pathlib import Path

import report
import pr_body
import publish_report

FIRST = "1" * 40
SECOND = "2" * 40
THIRD = "3" * 40


def metrics(nodes, edges, impact):
    return {
        "loc": nodes * 100,
        "nodes": nodes,
        "edges": edges,
        "cyclic_nodes": 0,
        "cyclic_edges": 0,
        "weak_components": 1,
        "cyclomatic_complexity": edges - nodes + 2,
        "mean_impact": impact,
        "max_impact": int(impact),
    }


def valid_data():
    return {
        "schema_version": 1,
        "base": FIRST,
        "head": SECOND,
        "merge_base": FIRST,
        "commits": 1,
        "entries": [
            {
                "role": "master+merge-base",
                "sha": FIRST,
                "committed_at": "2026-01-01T00:00:00Z",
                "subject": "base",
                "metrics": metrics(1, 0, 0.0),
                "unresolved_quoted_includes": 0,
            },
            {
                "role": "pr-head",
                "sha": SECOND,
                "committed_at": "2026-01-02T00:00:00Z",
                "subject": "feature",
                "metrics": metrics(2, 1, 0.5),
                "unresolved_quoted_includes": 0,
            },
        ],
    }


def schema_two_data():
    data = valid_data()
    data["schema_version"] = 2
    for entry in data["entries"]:
        old = entry.pop("metrics")
        entry.pop("unresolved_quoted_includes")
        entry["file_cyclomatic_complexity"] = old["cyclomatic_complexity"]
        entry["function_cyclomatic_complexity"] = old["cyclomatic_complexity"] + 1
    return data


class PublishReportTest(unittest.TestCase):
    def assert_compact_schema(self, data):
        self.assertEqual(data["schema_version"], 3)
        self.assertNotIn("commits", data)
        self.assertLessEqual(len(data["entries"]), 2)
        expected = set(report.CSV_FIELDS)
        for entry in data["entries"]:
            self.assertEqual(set(entry), expected)

    def test_validate_and_body(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            output = root / "output"
            source.mkdir()
            source.joinpath("metrics.json").write_text(json.dumps(valid_data()))
            result = publish_report.main([
                "validate", str(source), str(output),
                "--head-sha", SECOND, "--base-sha", FIRST,
            ])
            self.assertEqual(result, 0)
            self.assertEqual({path.name for path in output.iterdir()}, {"metrics.json", "metrics.csv"})
            data = json.loads((output / "metrics.json").read_text())
            self.assert_compact_schema(data)
            self.assertEqual(len(data["entries"]), 2)
            self.assertEqual(data["entries"][0]["role"], "merge-base")
            self.assertIsNone(data["entries"][-1]["function_cyclomatic_complexity"])
            with (output / "metrics.csv").open() as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, list(report.CSV_FIELDS))
                self.assertEqual(len(list(reader)), 2)
            fragment = root / "fragment.md"
            result = publish_report.main([
                "body", str(output / "metrics.json"), str(fragment),
                "--artifact-base-url", "https://raw.example/artifact",
                "--run-url", "https://example.invalid/run",
                "--commit-url", "https://example.invalid/commit/{commit}",
                "--target-name", "libllama",
            ])
            self.assertEqual(result, 0)
            report_text = fragment.read_text()
            self.assertIn("## Code stats", report_text)
            self.assertIn("| Target | C(files) | C(files)/N | C(calls) | C(calls)/N |", report_text)
            self.assertIn("| `libllama` |", report_text)
            self.assertIn(report.BEGIN, report_text)
            self.assertNotIn("| Merge-base → PR head |", report_text)
            self.assertNotIn("File cyclomatic[^file-cyclomatic]", report_text)
            self.assertNotIn("Function cyclomatic[^function-cyclomatic]", report_text)
            self.assertIn("https://raw.example/artifact/metrics.csv", report_text)
            self.assertIn("https://raw.example/artifact/metrics.json", report_text)
            self.assertNotIn("Latest master", report_text)
            self.assertNotIn("| State | Commit |", report_text)
            self.assertNotIn("<details>", report_text)
            self.assertNotIn("plot.png", report_text)
            self.assertNotIn("Mean impact", report_text)
            self.assertNotIn("| LOC |", report_text)

    def test_multi_target_schema_and_body(self):
        compact = publish_report.clean_data(schema_two_data())
        data = {
            "schema_version": report.TARGET_SCHEMA_VERSION,
            "base": FIRST,
            "head": SECOND,
            "merge_base": FIRST,
            "targets": [
                {"name": "libggml-base", "entries": compact["entries"]},
                {"name": "libllama", "entries": compact["entries"]},
            ],
        }
        cleaned = publish_report.clean_data(data)
        self.assertEqual(cleaned["schema_version"], report.TARGET_SCHEMA_VERSION)
        self.assertEqual([target["name"] for target in cleaned["targets"]], ["libggml-base", "libllama"])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            output = root / "output"
            source.mkdir()
            source.joinpath("metrics.json").write_text(json.dumps(data))
            result = publish_report.main([
                "validate", str(source), str(output),
                "--head-sha", SECOND, "--base-sha", FIRST,
            ])
            self.assertEqual(result, 0)
            with (output / "metrics.csv").open() as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, list(report.TARGET_CSV_FIELDS))
                rows = list(reader)
                self.assertEqual(len(rows), 4)
                self.assertEqual([row["target"] for row in rows], ["libggml-base"] * 2 + ["libllama"] * 2)
            fragment = root / "fragment.md"
            result = publish_report.main([
                "body", str(output / "metrics.json"), str(fragment),
                "--artifact-base-url", "https://raw.example/artifact",
                "--run-url", "https://example.invalid/run",
                "--commit-url", "https://example.invalid/commit/{commit}",
            ])
            self.assertEqual(result, 0)
            report_text = fragment.read_text()
            self.assertIn("## Code stats", report_text)
            self.assertIn("| Target | C(files) | C(files)/N | C(calls) | C(calls)/N |", report_text)
            self.assertEqual(report_text.count("| `libggml-base` |"), 1)
            self.assertEqual(report_text.count("| `libllama` |"), 1)
            self.assertNotIn("## Code stats:", report_text)

    def test_compact_schema_and_migration(self):
        data = schema_two_data()
        legacy_entry = {
            "role": "master",
            "sha": THIRD,
            "committed_at": "2025-12-31T00:00:00Z",
            "subject": "legacy entry",
            "file_cyclomatic_complexity": 9,
            "function_cyclomatic_complexity": 10,
        }
        data["entries"].insert(0, legacy_entry)
        data["commits"] = 2
        cleaned = publish_report.clean_data(data)
        self.assert_compact_schema(cleaned)
        self.assertEqual([entry["sha"] for entry in cleaned["entries"]], [FIRST, SECOND])
        for entry in cleaned["entries"]:
            self.assertEqual(
                entry["function_cyclomatic_complexity"],
                entry["file_cyclomatic_complexity"] + 1,
            )
        base_entry = next(entry for entry in data["entries"] if entry["sha"] == FIRST)
        del base_entry["function_cyclomatic_complexity"]
        with self.assertRaises(ValueError):
            publish_report.clean_data(data)
        compact = publish_report.clean_data(schema_two_data())
        self.assertEqual(publish_report.clean_data(compact), compact)
        compact["entries"][0]["function_cyclomatic_complexity"] = None
        self.assertIsNone(publish_report.clean_data(compact)["entries"][0]["function_cyclomatic_complexity"])
        compact["commits"] = 1
        with self.assertRaises(ValueError):
            publish_report.clean_data(compact)
        del compact["commits"]
        compact["entries"].insert(0, legacy_entry)
        with self.assertRaises(ValueError):
            publish_report.clean_data(compact)
        equal = schema_two_data()
        equal["base"] = SECOND
        equal["head"] = SECOND
        equal["merge_base"] = SECOND
        duplicate = dict(equal["entries"][-1])
        duplicate["role"] = "master+merge-base"
        duplicate["subject"] = "duplicate historical head"
        equal["entries"].insert(-1, duplicate)
        equal_cleaned = publish_report.clean_data(equal)
        self.assertEqual(len(equal_cleaned["entries"]), 1)
        self.assertEqual(equal_cleaned["entries"][0]["role"], "pr-head")
        self.assertEqual(equal_cleaned["entries"][0]["sha"], SECOND)

    def test_rejects_stale_malformed_and_extra_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)
            source.joinpath("metrics.json").write_text(json.dumps(valid_data()))
            with self.assertRaises(ValueError):
                publish_report.load_validated(source, THIRD, FIRST)
            with self.assertRaises(ValueError):
                publish_report.load_validated(source, SECOND, THIRD)
            source.joinpath("extra.txt").write_text("not allowed")
            with self.assertRaises(ValueError):
                publish_report.load_validated(source, SECOND, FIRST)
            source.joinpath("extra.txt").unlink()
            data = valid_data()
            data["entries"][0]["metrics"]["cyclomatic_complexity"] = -1
            source.joinpath("metrics.json").write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                publish_report.load_validated(source, SECOND, FIRST)

    def test_pr_body_replacement_preserves_other_text(self):
        fragment = f"{report.BEGIN}\nnew stats\n{report.END}\n"
        appended = pr_body.replace_block("Title\n\nOriginal text", fragment)
        self.assertTrue(appended.startswith("Title\n\nOriginal text"))
        self.assertIn("new stats", appended)
        original = f"Title\n{report.BEGIN}\nold stats\n{report.END}\nFooter"
        replaced = pr_body.replace_block(original, fragment)
        self.assertTrue(replaced.startswith("Title\n"))
        self.assertTrue(replaced.endswith("Footer"))
        self.assertIn("new stats", replaced)
        self.assertNotIn("old stats", replaced)
        with self.assertRaises(ValueError):
            pr_body.replace_block(f"{report.BEGIN}\nunterminated", fragment)
        with self.assertRaises(ValueError):
            pr_body.replace_block(fragment + fragment, fragment)


if __name__ == "__main__":
    unittest.main()
