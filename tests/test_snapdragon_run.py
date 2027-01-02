import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.snapdragon import run as snapdragon_run


class TestSnapdragonRun(unittest.TestCase):
    def run_command(self, executable, host_system="Windows", target=None):
        argv = ["run.py", "--install-dir", "test package", "--devices", "CPU"]
        if target:
            argv += ["--target", target]
        argv += ["--", executable, "--version"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(snapdragon_run.platform, "system", return_value=host_system):
            with mock.patch.object(snapdragon_run.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as process:
                with self.assertLogs(snapdragon_run.logger, level="INFO"), self.assertRaises(SystemExit) as result:
                    snapdragon_run.main()
        self.assertEqual(result.exception.code, 0)
        return process.call_args.args[0]

    def test_known_binaries_resolve_from_install_dir(self):
        for host_system in ("Windows", "Linux"):
            for name in ("llama-cli", "llama-server"):
                for executable in (name, f"{name}.exe"):
                    with self.subTest(host_system=host_system, executable=executable):
                        command = self.run_command(executable, host_system)
                        filename = f"{name}.exe" if host_system == "Windows" else name
                        self.assertEqual(command[0], os.path.join("test package", "llama.cpp", "bin", filename))
                        self.assertEqual(command[1], "--version")

    def test_explicit_paths_and_unknown_commands_are_preserved(self):
        for host_system in ("Windows", "Linux"):
            for name in ("llama-cli", "llama-server", "llama-cli.exe", "llama-server.exe"):
                executables = (
                    os.path.join(".", name),
                    os.path.join("custom tools", name),
                    str(Path("custom tools", name).resolve()),
                )
                for executable in executables:
                    with self.subTest(host_system=host_system, executable=executable):
                        self.assertEqual(self.run_command(executable, host_system)[0], executable)
            for executable in ("custom-tool", "custom-tool.exe"):
                with self.subTest(host_system=host_system, executable=executable):
                    self.assertEqual(self.run_command(executable, host_system)[0], executable)

    def test_remote_binaries_resolve_from_target_package(self):
        executables = (
            ("llama-cli", "./bin/llama-cli"),
            ("llama-cli.exe", "./bin/llama-cli"),
            ("llama-server", "./bin/llama-server"),
            ("llama-server.exe", "./bin/llama-server"),
            ("./llama-server", "./llama-server"),
            ("/opt/custom tools/llama-server", "/opt/custom tools/llama-server"),
        )
        for target in ("android:test-serial", "linux:test-host", "linux:adb:test-serial"):
            for executable, expected in executables:
                with self.subTest(target=target, executable=executable):
                    command = self.run_command(executable, target=target)
                    self.assertIn(expected, shlex.split(command[-1]))

    def test_windows_targets_fail_without_running_command(self):
        runner = Path(__file__).resolve().parents[1] / "scripts" / "snapdragon" / "run.py"
        for target in ("windows", "wos"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as tmp:
                marker = Path(tmp) / "executed"
                result = subprocess.run(
                    [
                        sys.executable, str(runner), "--target", target, "--",
                        sys.executable, "-c",
                        "from pathlib import Path; import sys; Path(sys.argv[1]).write_text('executed')",
                        str(marker),
                    ],
                    cwd=tmp,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("not implemented", result.stderr)
                self.assertIn("Omit --target", result.stderr)
                self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
