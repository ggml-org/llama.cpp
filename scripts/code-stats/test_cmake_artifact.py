import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import analyze_calls
import report
import prepare_cmake_artifact


class CMakeArtifactTest(unittest.TestCase):
    def test_prepare_and_materialize_artifact(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            build = source / "build"
            (build / "Unity").mkdir(parents=True)
            (build / "generated").mkdir()
            (build / "Unity/Unity_0.cpp").write_text(
                f'#include "{source}/include/a.h"\n'
            )
            (build / "generated/llama-version.h").write_text("#pragma once\n")
            entries = [{
                "directory": str(build),
                "file": "Unity/Unity_0.cpp",
                "command": f"c++ -I{source}/include -I{build}/generated -c {build}/Unity/Unity_0.cpp",
            }]
            (build / "compile_commands.json").write_text(json.dumps(entries))
            archive = root / "input.tar.gz"
            self.assertEqual(
                prepare_cmake_artifact.main([str(source), str(build), str(archive)]),
                0,
            )
            snapshot = root / "snapshot"
            snapshot.mkdir()
            work = root / "work"
            work.mkdir()
            output, build_root = report.materialize_cmake_archive(
                archive, snapshot, work
            )
            materialized = json.loads(output.read_text())
            self.assertEqual(materialized[0]["directory"], str(build_root))
            self.assertIn(str(snapshot / "include"), materialized[0]["command"])
            self.assertIn(str(build_root / "generated"), materialized[0]["command"])
            self.assertTrue((build_root / "generated/llama-version.h").is_file())
            self.assertIn(
                str(snapshot / "include/a.h"),
                (build_root / "Unity/Unity_0.cpp").read_text(),
            )
            self.assertNotIn("@CODE_STATS_SOURCE@", output.read_text())
            self.assertNotIn("@CODE_STATS_BUILD@", output.read_text())

    def test_rejects_unsafe_archive_member(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "unsafe.tar.gz"
            with tarfile.open(archive, "w:gz") as bundle:
                info = tarfile.TarInfo("../escape")
                info.size = 1
                bundle.addfile(info, io.BytesIO(b"x"))
            snapshot = root / "snapshot"
            snapshot.mkdir()
            work = root / "work"
            work.mkdir()
            with self.assertRaises(ValueError):
                report.materialize_cmake_archive(archive, snapshot, work)

    def test_cmake_unity_scope_and_argument_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            build = Path(temporary) / "build"
            unity = build / "src/CMakeFiles/llama.dir/Unity/Unity_0.cpp"
            self.assertTrue(analyze_calls.is_cmake_unity_source(unity, build))
            self.assertTrue(
                analyze_calls.is_cmake_unity_source(
                    build / "common/CMakeFiles/llama-common.dir/Unity/Unity_0.cpp", build
                )
            )
            self.assertFalse(
                analyze_calls.is_cmake_unity_source(build / "src/other.cpp", build)
            )
            with self.assertRaises(ValueError):
                analyze_calls.validate_cmake_arguments(["-fplugin=example"])

    def test_generate_empty_ui_header(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            build = Path(temporary) / "build"
            template = root / "tools/ui/ui.h.in"
            template.parent.mkdir(parents=True)
            template.write_text(
                "#cmakedefine LLAMA_UI_HAS_ASSETS 1\n"
                "const std::array<int, @N_ASSETS@> & assets();\n"
            )
            report.generate_ui_header(root, build)
            generated = (build / "tools/ui/ui.h").read_text()
            self.assertIn("/* #undef LLAMA_UI_HAS_ASSETS */", generated)
            self.assertIn("std::array<int, 0>", generated)
            self.assertNotIn("@N_ASSETS@", generated)

    def test_generate_empty_ui_header_new_layout(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            build = Path(temporary) / "build"
            template = root / "ui/apps/chat/ui.h.in"
            template.parent.mkdir(parents=True)
            template.write_text(
                "#cmakedefine LLAMA_UI_HAS_ASSETS 1\n"
                "const std::array<int, @N_ASSETS@> & assets();\n"
            )
            report.generate_ui_header(root, build)
            generated = (build / "ui/apps/chat/ui.h").read_text()
            self.assertIn("/* #undef LLAMA_UI_HAS_ASSETS */", generated)
            self.assertIn("std::array<int, 0>", generated)
            self.assertNotIn("@N_ASSETS@", generated)


if __name__ == "__main__":
    unittest.main()
