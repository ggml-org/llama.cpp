"""Test the PowerShell profiling workflow without a compiler or analyzer."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


POWERSHELL_PATHS = [path for path in (shutil.which("powershell.exe"), shutil.which("pwsh.exe")) if path]


@unittest.skipUnless(os.name == "nt" and POWERSHELL_PATHS, "Requires PowerShell on Windows")
class TestBuildProfile(unittest.TestCase):
    def run_profile(self, powershell, failed_stage="", full=False):
        with tempfile.TemporaryDirectory(prefix="llama build profile ") as directory:
            project = Path(directory)
            scripts = project / "scripts"
            scripts.mkdir()
            source = Path(__file__).resolve().parents[1] / "scripts" / "build-profile.ps1"
            script = scripts / source.name
            shutil.copyfile(source, script)
            build_dir = project / ("build-profile-full" if full else "build-profile-baseline")
            build_dir.mkdir()
            report = build_dir / ("profile-report-full.txt" if full else "profile-report.txt")
            binaries = project / "stub-bin"
            binaries.mkdir()
            for name in ("clang++", "ninja", "ccache"):
                (binaries / f"{name}.cmd").write_bytes(b"@echo off\r\necho fixture tool\r\nexit /b 0\r\n")
            (binaries / "cmake.cmd").write_bytes(
                b'@echo off\r\necho cmake %~1 >> "%LLAMA_PROFILE_TEST_LOG%"\r\nexit /b 0\r\n'
            )
            (binaries / "ClangBuildAnalyzer.cmd").write_bytes(
                b'@echo off\r\necho analyzer %~1 >> "%LLAMA_PROFILE_TEST_LOG%"\r\n'
                b'if "%~1"=="%LLAMA_PROFILE_TEST_FAIL_STAGE%" exit /b 7\r\n'
                b'if "%~1"=="--analyze" echo fixture report\r\nexit /b 0\r\n'
            )
            commands_log = project / "commands.log"
            environment = os.environ.copy()
            environment["PATH"] = str(binaries) + os.pathsep + environment.get("PATH", "")
            environment["LLAMA_PROFILE_TEST_LOG"] = str(commands_log)
            environment["LLAMA_PROFILE_TEST_FAIL_STAGE"] = failed_stage
            command = [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), "-Jobs", "1"]
            if full:
                command.append("-Full")
            result = subprocess.run(command, cwd=project, env=environment, capture_output=True, text=True, timeout=30)
            commands = [line.strip() for line in commands_log.read_text().splitlines()]
            report_text = None
            if report.exists():
                data = report.read_bytes()
                encoding = "utf-16" if data.startswith(b"\xff\xfe") else "utf-8-sig"
                report_text = data.decode(encoding).strip()
            return result, commands, report_text

    def test_analyzer_failure_stops_workflow(self):
        stages = (
            ("--start", ["cmake --fresh", "analyzer --start"]),
            ("--stop", ["cmake --fresh", "analyzer --start", "cmake --build", "analyzer --stop"]),
            ("--analyze", ["cmake --fresh", "analyzer --start", "cmake --build", "analyzer --stop", "analyzer --analyze"]),
        )
        for powershell in POWERSHELL_PATHS:
            for stage, expected in stages:
                with self.subTest(powershell=powershell, stage=stage):
                    result, commands, _ = self.run_profile(powershell, failed_stage=stage)
                    self.assertEqual(result.returncode, 7, result.stdout + result.stderr)
                    self.assertEqual(commands, expected)
                    self.assertNotIn("report was generated", result.stdout)

    def test_success_generates_report(self):
        expected = ["cmake --fresh", "analyzer --start", "cmake --build", "analyzer --stop", "analyzer --analyze"]
        for powershell in POWERSHELL_PATHS:
            for full in (False, True):
                with self.subTest(powershell=powershell, full=full):
                    result, commands, report = self.run_profile(powershell, full=full)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertEqual(commands, expected)
                    self.assertIn("report was generated", result.stdout)
                    self.assertEqual(report, "fixture report")


if __name__ == "__main__":
    unittest.main()
