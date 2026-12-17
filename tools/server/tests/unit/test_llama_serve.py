import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path

import pytest
import requests
from utils import ServerPreset


MODEL = "ggml-org-dev/test-model-stories260K:F32"
LLAMA = os.environ.get("LLAMA_BIN_PATH", "../../../build/bin/Release/llama.exe" if os.name == "nt" else "../../../build/bin/llama")
pytestmark = pytest.mark.skipif(not os.path.isfile(LLAMA), reason="build llama-app or set LLAMA_BIN_PATH")


def _service(*args, check=True):
    return subprocess.run([LLAMA, "service", *args], check=check, capture_output=True, text=True, timeout=75)


@pytest.fixture
def router(monkeypatch):
    server = ServerPreset.router()
    with tempfile.TemporaryDirectory(prefix="llama-", dir=None if os.name == "nt" else "/tmp") as home:
        monkeypatch.setenv("XDG_CONFIG_HOME", home)
        monkeypatch.setenv("APPDATA", home)
        monkeypatch.setenv("LLAMA_HOME", home)
        monkeypatch.setenv("LLAMA_ARG_PORT", str(server.server_port))
        monkeypatch.setenv("LLAMA_CACHE", os.path.abspath(os.environ.get("LLAMA_CACHE", "tmp")))
        monkeypatch.delenv("LLAMA_API_KEY", raising=False)
        monkeypatch.delenv("LLAMA_ARG_API_KEY_FILE", raising=False)
        try:
            yield server
        finally:
            _service("stop")
            if os.name == "nt":
                log = Path(home) / "service.log"
                deadline = time.monotonic() + 10
                while True:
                    try:
                        log.unlink(missing_ok=True)
                        break
                    except PermissionError:
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(0.1)


def test_llama_agent(router):
    def agent(*args):
        return subprocess.run([LLAMA, "agent", *args], check=True, capture_output=True, text=True, timeout=45).stdout

    def pair():
        link = agent().strip().splitlines()[-1]
        url, token = link.split("#agent-pair=")
        assert url.endswith(f":{router.server_port}/agent")
        return url, token

    agent("--help")
    assert _service("status", check=False).returncode == 1
    url, token = pair()
    before = _service("status").stdout.splitlines()[0]
    browser = requests.Session()
    assert requests.post(router.make_url("/service/agent"), timeout=5).status_code == 404
    assert requests.delete(router.make_url("/service/agent"), timeout=5).status_code == 404
    assert browser.post(url + "/auth", data=token, timeout=5).ok
    assert requests.post(url + "/auth", data=token, timeout=5).status_code == 401
    assert browser.get(url + "/status", timeout=5).json()["authenticated"]
    _, pending = pair()
    agent("--reset")
    assert not browser.get(url + "/status", timeout=5).json()["authenticated"]
    assert requests.post(url + "/auth", data=pending, timeout=5).status_code == 401
    _, fresh = pair()
    assert browser.post(url + "/auth", data=fresh, timeout=5).ok
    assert _service("status").stdout.splitlines()[0] == before
    config = Path(os.environ["LLAMA_HOME"])
    if os.name != "nt":
        assert (config / "service.sock").stat().st_mode & 0o777 == 0o600
    log = (config / "service.log").read_text(errors="replace")
    assert all(code not in log for code in (token, pending, fresh))
    assert "#agent-pair=" not in log


def test_llama_agent_disabled(router):
    _service("start", "--no-agent")
    before = _service("status").stdout.splitlines()[0]
    result = subprocess.run([LLAMA, "agent"], capture_output=True, text=True, timeout=45)
    assert result.returncode == 1
    assert "agent unavailable" in result.stderr
    assert _service("status").stdout.splitlines()[0] == before


def test_llama_serve_through_service(router, tmp_path):
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    log = tmp_path / "serve.log"
    service = None
    for abrupt in (False, True):
        with log.open("w") as output:
            proc = subprocess.Popen([LLAMA, "serve", "-hf", MODEL, "-c", "256", "--offline"],
                                    stdout=output, creationflags=flags)
        try:
            deadline = time.monotonic() + 60
            while True:
                out = log.read_text(errors="replace")
                if "press Ctrl+C" in out:
                    break
                assert proc.poll() is None and time.monotonic() < deadline, out
                time.sleep(0.2)
            assert "loading model" in out and "is ready on" in out
            assert "to pair a browser with the agent, run 'llama agent'" in out
            assert "#agent-pair=" not in out
            status = _service("status").stdout
            assert MODEL in status
            if service is None:
                service = status.splitlines()[0]
            else:
                assert status.splitlines()[0] == service

            models = router.make_request("GET", "/models", timeout=10).body["data"]
            model = next(m for m in models if m["id"] == MODEL)
            assert model["source"] == "spawned"
            assert model["status"]["value"] == "loaded"
            res = router.make_request("POST", "/completion", data={
                "model": MODEL, "prompt": "Once upon a time", "n_predict": 4,
            }, timeout=30)
            assert res.status_code == 200
            assert res.body["tokens_predicted"] > 0

            if abrupt:
                proc.kill()
                proc.wait(timeout=10)
            else:
                proc.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
                assert proc.wait(timeout=30) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)

        deadline = time.monotonic() + 60
        while True:
            models = router.make_request("GET", "/models", timeout=10).body["data"]
            model = next(m for m in models if m["id"] == MODEL)
            if model["status"]["value"] == "unloaded":
                break
            assert time.monotonic() < deadline, model
            time.sleep(0.2)
        assert _service("status").stdout.splitlines()[0] == service


def test_llama_service_restart_and_options(router):
    _service("start", "--models-max", "2")
    before = _service("status").stdout.splitlines()[0]
    _service("restart")
    assert _service("status").stdout.splitlines()[0] != before
    assert router.make_request("GET", "/health", timeout=10).status_code == 200
    for args, env, option in [
        (["--port", str(router.server_port + 1)], {}, "--port"),
        (["--models-max", "4"], {}, "--models-max"),
        ([], {"LLAMA_API_KEY": "test-secret"}, "LLAMA_API_KEY"),
    ]:
        conflict = subprocess.run([LLAMA, "serve", "-hf", MODEL, *args], env={**os.environ, **env},
                                  capture_output=True, text=True, timeout=15)
        assert conflict.returncode == 1
        assert option in conflict.stderr
        assert "test-secret" not in conflict.stderr

    _service("stop")
    assert _service("status", check=False).returncode == 1


def test_llama_serve_without_model_runs_the_service(router):
    proc = subprocess.Popen([LLAMA, "serve"])
    try:
        deadline = time.monotonic() + 60
        while _service("status", check=False).returncode != 0:
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.2)
        assert f"pid {proc.pid}" in _service("status").stdout
        _service("stop")
        assert proc.wait(timeout=30) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
