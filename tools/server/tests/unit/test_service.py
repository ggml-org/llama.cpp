import json
import os
import pytest
import shutil
import signal
import subprocess
import tempfile
import time
from utils import *

# the service: a router with a UNIX socket that 'llama serve' spawns models through

# the client side of these tests needs AF_UNIX, which Python does not offer on Windows
pytestmark = pytest.mark.skipif(os.name == "nt", reason="Python has no AF_UNIX socket on Windows")

server: ServerProcess

MODEL = "ggml-org-dev/test-model-stories260K:F32"


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.router()
    port = server.server_port
    server.service_sock = f"tmp/service-{port}.sock"
    server.config_dir = f"tmp/config-{port}"


def _find(model_id: str) -> dict | None:
    res = server.make_request("GET", "/models")
    assert res.status_code == 200
    for item in res.body["data"]:
        if item["id"] == model_id:
            return item
    return None


def _model(model_id: str) -> dict:
    item = _find(model_id)
    assert item is not None, f"model {model_id} is not listed"
    return item


def _wait_for_status(model_id: str, desired: set[str], timeout: int = 60) -> str:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        item = _find(model_id)
        last = item["status"]["value"] if item else "missing"
        if last in desired:
            return last
        time.sleep(0.2)
    raise AssertionError(f"model {model_id} stayed in {last}, wanted {desired}")


def _spawn(args: list[str], **kwargs) -> ServerResponse:
    return server.make_sock_request("POST", "/service/spawn", data={
        "args": args,
        "cwd": os.getcwd(),
        **kwargs,
    })


def _lock_path() -> str:
    return os.path.join(server.config_dir, "llama.cpp", "service.json")


def test_service_status_and_lock():
    global server
    server.start()
    res = server.make_sock_request("GET", "/service/status")
    assert res.status_code == 200
    assert res.body["pid"] == server.process.pid
    assert res.body["port"] == server.server_port
    assert res.body["build"].startswith("b")
    assert res.body["running"] == []

    with open(_lock_path()) as f:
        lock = json.load(f)
    assert lock["pid"] == server.process.pid
    assert lock["port"] == server.server_port
    assert lock["url"].startswith("http://")
    assert lock["url"].endswith(f":{server.server_port}")
    assert lock["sock"] == os.path.abspath(server.service_sock)
    assert "--service-sock" in lock["args"]

    # the service routes are not on the TCP port
    res = server.make_request("GET", "/service/status")
    assert res.status_code == 404


def test_service_second_router_is_refused():
    global server
    server.start()
    # a second router on the same config dir must not take over the socket, even when it
    # finds no service.json, as in the window between the first one's bind and its lock write
    os.remove(_lock_path())
    other = ServerPreset.router()
    other.server_port = server.server_port + 1
    other.service_sock = server.service_sock
    other.config_dir = server.config_dir
    with pytest.raises(RuntimeError):
        other.start()
    other.stop()
    res = server.make_sock_request("GET", "/service/status")
    assert res.status_code == 200
    assert res.body["pid"] == server.process.pid


def test_service_starts_over_stale_lock():
    global server
    # a crashed service left its service.json, and its pid now belongs to another process
    os.makedirs(os.path.dirname(_lock_path()), exist_ok=True)
    with open(_lock_path(), "w") as f:
        json.dump({"pid": os.getpid(), "port": 1, "url": "http://127.0.0.1:1", "sock": server.service_sock, "build": "b0", "args": []}, f)
    server.start()
    res = server.make_sock_request("GET", "/service/status")
    assert res.status_code == 200
    assert res.body["pid"] == server.process.pid


def test_service_socket_serves_router_api():
    global server
    server.start()
    res = server.make_sock_request("GET", "/models")
    assert res.status_code == 200
    assert any(item["id"] == MODEL for item in res.body["data"])


def test_service_spawn_with_args():
    global server
    server.start()
    res = _spawn(["-hf", MODEL, "-c", "256", "--alias", "tiny"])
    assert res.status_code == 200
    assert res.body["model"] == MODEL
    assert _wait_for_status(MODEL, {"loaded"}) == "loaded"

    item = _model(MODEL)
    assert item["source"] == "spawned"
    assert "tiny" in item["aliases"]
    args = item["status"]["args"]
    assert args[args.index("--ctx-size") + 1] == "256"

    # a request without a model is refused, even with one model running
    res = server.make_request("POST", "/v1/chat/completions", data={
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hello"}],
    })
    assert res.status_code == 400

    # the alias routes to it
    res = server.make_request("POST", "/v1/chat/completions", data={
        "model": "tiny",
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hello"}],
    })
    assert res.status_code == 200

    res = server.make_sock_request("GET", "/service/status")
    assert res.body["running"] == [MODEL]


def test_service_spawn_reserved_args_are_stripped():
    global server
    server.start()
    res = _spawn(["-hf", MODEL, "--port", "1234", "--models-max", "99"])
    assert res.status_code == 200
    _wait_for_status(MODEL, {"loaded"})
    args = _model(MODEL)["status"]["args"]
    assert args[args.index("--port") + 1] != "1234"
    assert "--models-max" not in args


def test_service_spawn_router_options(monkeypatch, tmp_path):
    global server
    monkeypatch.setenv("LLAMA_ARG_TIMEOUT", "71")
    server.api_key = "test-router-key"
    server.start()

    res = _spawn(["-hf", MODEL, "--models-max", "2", "--timeout", "3600", "--api-key", "wrong-key"],
                 check_router_options=True)
    assert res.status_code == 400
    message = res.body["error"]["message"]
    for arg in ("--models-max", "--timeout", "--api-key"):
        assert arg in message
    assert "test-router-key" not in message and "wrong-key" not in message

    (tmp_path / "key.txt").write_text("wrong-key\n")
    res = _spawn(["-hf", MODEL], cwd=str(tmp_path), env={"LLAMA_ARG_API_KEY_FILE": "key.txt"}, check_router_options=True)
    assert res.status_code == 400
    assert "LLAMA_ARG_API_KEY_FILE" in res.body["error"]["message"]
    assert "wrong-key" not in res.body["error"]["message"]

    (tmp_path / "key.txt").write_text("test-router-key\n")
    res = _spawn(["-hf", MODEL, "--models-max", "04", "--models-memory-margin", "0", "--models-autoload",
                  "--timeout", "71", "--no-agent"],
                 cwd=str(tmp_path), env={"LLAMA_ARG_API_KEY_FILE": "key.txt"}, check_router_options=True)
    assert res.status_code == 200


def test_service_spawn_bad_args():
    global server
    server.start()
    res = _spawn(["-hf", MODEL, "--no-such-flag"])
    assert res.status_code == 400
    res = _spawn(["-c", "256"])
    assert res.status_code == 400
    assert "no model" in res.body["error"]["message"]
    assert _model(MODEL)["status"]["value"] == "unloaded"


def test_service_spawn_replace():
    global server
    server.start()
    res = _spawn(["-hf", MODEL, "-c", "256"])
    assert res.status_code == 200
    _wait_for_status(MODEL, {"loaded"})

    res = _spawn(["-hf", MODEL, "-c", "512"])
    assert res.status_code == 400
    assert "already running" in res.body["error"]["message"]

    res = _spawn(["-hf", MODEL, "-c", "512"], replace=True)
    assert res.status_code == 200
    _wait_for_status(MODEL, {"loaded"})
    args = _model(MODEL)["status"]["args"]
    assert args[args.index("--ctx-size") + 1] == "512"


def test_service_spawned_model_restores_cache_entry_on_unload():
    global server
    server.start()
    before = _model(MODEL)
    assert before["source"] == "cache"

    res = _spawn(["-hf", MODEL, "-c", "256"])
    assert res.status_code == 200
    _wait_for_status(MODEL, {"loaded"})
    assert _model(MODEL)["source"] == "spawned"

    res = server.make_request("POST", "/models/unload", data={"model": MODEL})
    assert res.status_code == 200
    _wait_for_status(MODEL, {"unloaded"})
    after = _model(MODEL)
    assert after["source"] == "cache"
    args = after["status"]["args"]
    assert args[args.index("--ctx-size") + 1] == "1024"  # the router's own -c, not the spawn's


def test_service_spawn_hf_without_tag():
    global server
    server.start()
    res = _spawn(["-hf", MODEL.split(":")[0], "-c", "256"])
    assert res.status_code == 200
    assert res.body["model"] == MODEL
    _wait_for_status(MODEL, {"loaded"})
    assert _model(MODEL)["source"] == "spawned"
    assert _find(MODEL.split(":")[0]) is None


def test_service_with_model_is_refused():
    global server
    server.model_hf_repo = MODEL
    with pytest.raises(RuntimeError):
        server.start()


def test_service_spawned_model_is_evicted():
    global server
    server.models_max = 1
    server.start()
    res = _spawn(["-hf", MODEL, "-c", "256"])
    assert res.status_code == 200
    _wait_for_status(MODEL, {"loaded"})

    # another model takes the only slot
    other = "ggml-org-dev/tinygemma3-GGUF:Q8_0"
    res = server.make_request("POST", "/v1/chat/completions", data={
        "model": other,
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hello"}],
    })
    assert res.status_code == 200

    # the evicted spawn keeps its entry, also across a reload
    item = _model(MODEL)
    assert item["status"]["value"] == "unloaded"
    assert item["source"] == "spawned"
    res = server.make_request("GET", "/models?reload=1")
    assert res.status_code == 200
    assert _model(MODEL)["source"] == "spawned"

    # and comes back with the args of the spawn
    res = server.make_request("POST", "/v1/chat/completions", data={
        "model": MODEL,
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hello"}],
    })
    assert res.status_code == 200
    item = _model(MODEL)
    assert item["source"] == "spawned"
    args = item["status"]["args"]
    assert args[args.index("--ctx-size") + 1] == "256"
    assert _model(other)["status"]["value"] == "unloaded"


def test_service_spawn_survives_reload():
    global server
    server.start()
    res = _spawn(["-hf", MODEL, "-c", "256"])
    assert res.status_code == 200
    _wait_for_status(MODEL, {"loaded"})

    res = server.make_request("GET", "/models?reload=1")
    assert res.status_code == 200
    item = _model(MODEL)
    assert item["source"] == "spawned"
    assert item["status"]["value"] == "loaded"


def test_service_logs():
    global server
    server.start()
    res = server.make_sock_request("GET", f"/service/logs?model={MODEL}")
    assert res.status_code == 404

    res = _spawn(["-hf", MODEL, "-c", "256"])
    assert res.status_code == 200
    _wait_for_status(MODEL, {"loaded"})

    res = server.make_sock_request("GET", f"/service/logs?model={MODEL}")
    assert res.status_code == 200
    assert "model loaded" in res.body

    res = server.make_sock_request("GET", "/service/logs")
    assert res.status_code == 400


def test_service_stop():
    global server
    server.start()
    res = _spawn(["-hf", MODEL, "-c", "256"])
    assert res.status_code == 200
    _wait_for_status(MODEL, {"loaded"})

    res = server.make_sock_request("POST", "/service/stop", data={})
    assert res.status_code == 200
    server.process.wait(timeout=30)
    assert server.process.returncode == 0
    assert not os.path.exists(_lock_path())
    assert not os.path.exists(server.service_sock)


# the llama binary, set LLAMA_BIN_PATH for another build dir
def _llama_bin() -> str | None:
    path = os.environ.get("LLAMA_BIN_PATH", "../../../build/bin/llama")
    return path if os.path.exists(path) else None


@pytest.mark.skipif(_llama_bin() is None, reason="the llama binary is not found, set LLAMA_BIN_PATH")
def test_llama_serve_through_service():
    global server
    llama = _llama_bin()
    assert llama is not None
    # the default socket is in the config dir, keep its path under the sockaddr_un limit
    config_dir = tempfile.mkdtemp(prefix="llama-", dir="/tmp")
    env = {
        **os.environ,
        "XDG_CONFIG_HOME": config_dir,
        "LLAMA_ARG_PORT": str(server.server_port),
        "LLAMA_CACHE": os.environ.get("LLAMA_CACHE", os.path.abspath("tmp")),
    }
    proc = subprocess.Popen([llama, "serve", "-hf", MODEL, "-c", "256"], env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        # no service was running, so llama serve starts one and spawns the model into it
        assert proc.stdout is not None
        out = ""
        while "press Ctrl+C" not in out:
            line = proc.stdout.readline()
            assert line, f"llama serve ended early: {out}"
            out += line
        assert "loading model" in out
        assert "is ready on" in out

        server.service_sock = os.path.join(config_dir, "llama.cpp", "service.sock")
        assert _wait_for_status(MODEL, {"loaded"}) == "loaded"
        assert _model(MODEL)["source"] == "spawned"

        conflict = subprocess.run([llama, "serve", "-hf", MODEL, "--port", str(server.server_port + 1)],
                                  env=env, capture_output=True, text=True, timeout=15)
        assert conflict.returncode == 1
        assert "--port" in conflict.stderr

        conflict = subprocess.run([llama, "serve", "-hf", MODEL], env={**env, "LLAMA_API_KEY": "test-secret"},
                                  capture_output=True, text=True, timeout=15)
        assert conflict.returncode == 1
        assert "LLAMA_API_KEY" in conflict.stderr
        assert "test-secret" not in conflict.stderr

        # Ctrl+C releases the model, the service keeps running
        proc.send_signal(signal.SIGINT)
        assert proc.wait(timeout=30) == 0
        assert _wait_for_status(MODEL, {"unloaded"}) == "unloaded"
        res = server.make_sock_request("GET", "/service/status")
        assert res.status_code == 200
    finally:
        if proc.poll() is None:
            proc.kill()
        subprocess.run([llama, "service", "stop"], env=env, timeout=60)
        shutil.rmtree(config_dir, ignore_errors=True)
