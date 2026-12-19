import shutil
import threading
from contextlib import closing
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import pytest
from utils import *

server: ServerProcess

@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.router()


def test_router_props():
    global server
    server.models_max = 2
    server.no_models_autoload = True
    server.start()
    res = server.make_request("GET", "/props")
    assert res.status_code == 200
    assert res.body["role"] == "router"
    assert res.body["max_instances"] == 2
    assert res.body["models_autoload"] is False
    assert res.body["build_info"].startswith("b")


@pytest.mark.parametrize(
    "model,success",
    [
        ("ggml-org-dev/tinygemma3-GGUF:Q8_0", True),
        ("non-existent/model", False),
    ]
)
def test_router_chat_completion_stream(model: str, success: bool):
    global server
    server.start()
    content = ""
    ex: ServerError | None = None
    try:
        res = server.make_stream_request("POST", "/chat/completions", data={
            "model": model,
            "max_tokens": 16,
            "messages": [
                {"role": "user", "content": "hello"},
            ],
            "stream": True,
        })
        for data in res:
            if data["choices"]:
                choice = data["choices"][0]
                if choice["finish_reason"] in ["stop", "length"]:
                    assert "content" not in choice["delta"]
                else:
                    assert choice["finish_reason"] is None
                    content += choice["delta"]["content"] or ''
    except ServerError as e:
        ex = e

    if success:
        assert ex is None
        assert len(content) > 0
    else:
        assert ex is not None
        assert content == ""


def test_router_connection_reuse():
    server.start()
    payload = {
        "model": "ggml-org-dev/test-model-stories260K:F32",
        "prompt": "Once upon a time",
        "n_predict": 4,
    }
    with closing(HTTPConnection(server.server_host, server.server_port, timeout=30)) as client:
        client.connect()
        connection = client.sock
        for stream in (False, True, False):
            client.request("POST", "/completion", body=json.dumps({**payload, "stream": stream}),
                           headers={"Content-Type": "application/json"})
            response = client.getresponse()
            assert response.status == 200, response.read()
            if stream:
                assert response.getheader("Content-Type") == "text/event-stream"
                events = [json.loads(line[6:]) for line in response if line.startswith(b"data: ")]
                assert len(events) > 1
                assert events[-1]["stop"] is True
                assert any(event.get("content") for event in events)
            else:
                assert json.loads(response.read())["content"]
            assert response.getheader("Connection") is None
            assert client.sock is connection

        client.request("POST", "/completion", body=json.dumps(payload),
                       headers={"Content-Type": "application/json", "Connection": "close"})
        response = client.getresponse()
        assert response.status == 200
        response.read()
        assert response.getheader("Connection") == "close"
        assert client.sock is None
        client.request("GET", "/props")
        response = client.getresponse()
        assert response.status == 200
        response.read()
        assert client.sock is not None and client.sock is not connection


@pytest.fixture
def proxy_response_target():
    release_stream = threading.Event()

    class ResponseHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            self.send_response(204 if self.path == "/empty" else 200)
            self.send_header("Connection", "close, X-First")
            self.send_header("cOnNeCtIoN", "X-Second,,\t X-ThIrD \t,")
            self.send_header("Keep-Alive", "timeout=99")
            for name in ("X-First", "x-second", "X-Third", "Proxy-Connection", "TE", "Upgrade"):
                self.send_header(name, "private")
            self.send_header("X-First-Suffix", "preserved")
            self.send_header("X-End-To-End", "preserved")
            self.send_header("Content-Type", "text/event-stream" if self.path == "/stream" else "text/plain")
            if self.path == "/plain":
                self.send_header("Content-Length", "8")
            self.end_headers()
            self.close_connection = True
            if self.path == "/stream":
                self.wfile.write(b"data: first\n\n")
                self.wfile.flush()
                if release_stream.wait(timeout=30):
                    self.wfile.write(b"data: second\n\n")
            elif self.path != "/empty":
                self.wfile.write(b"response")

        def log_message(self, format, *args):
            pass

    target = ThreadingHTTPServer(("127.0.0.1", 0), ResponseHandler)
    thread = threading.Thread(target=target.serve_forever, daemon=True)
    thread.start()
    try:
        yield target, release_stream
    finally:
        release_stream.set()
        target.shutdown()
        target.server_close()
        thread.join()


@pytest.mark.parametrize("path", ["/plain", "/stream", "/empty"])
def test_router_proxy_response_headers(proxy_response_target, path):
    target, release_stream = proxy_response_target
    server.ui_mcp_proxy = True
    server.ui_mcp_proxy_allow_private_urls = True
    server.start()
    # The CORS proxy uses the same response forwarding as model children.
    url = f"/cors-proxy?url=http://127.0.0.1:{target.server_port}{path}"
    with closing(HTTPConnection(server.server_host, server.server_port, timeout=30)) as client:
        client.connect()
        connection = client.sock
        client.request("GET", url)
        response = client.getresponse()
        assert response.status == (204 if path == "/empty" else 200)
        assert response.getheader("Content-Type") == ("text/event-stream" if path == "/stream" else "text/plain")
        if path == "/stream":
            assert response.readline() == b"data: first\n"
            assert response.readline() == b"\n"
            release_stream.set()
            assert response.read() == b"data: second\n\n"
        else:
            assert response.read() == (b"" if path == "/empty" else b"response")
        for name in ("Connection", "X-First", "X-Second", "X-Third", "Proxy-Connection", "TE", "Upgrade"):
            assert response.getheader(name) is None, name
        assert response.getheader("Keep-Alive") != "timeout=99"
        assert response.getheader("X-First-Suffix") == "preserved"
        assert response.getheader("X-End-To-End") == "preserved"
        assert client.sock is connection
        client.request("GET", "/props")
        response = client.getresponse()
        assert response.status == 200
        response.read()
        assert client.sock is connection


def _get_model_ids(is_reload: bool, headers: dict | None = None) -> set[str]:
    res = server.make_request(
        "GET", "/models" + ("?reload=1" if is_reload else ""), headers=headers
    )
    assert res.status_code == 200
    return {item["id"] for item in res.body.get("data", [])}


def _get_model_status(model_id: str, headers: dict | None = None) -> str:
    res = server.make_request("GET", "/models", headers=headers)
    assert res.status_code == 200
    for item in res.body.get("data", []):
        if item.get("id") == model_id or item.get("model") == model_id:
            return item["status"]["value"]
    raise AssertionError(f"Model {model_id} not found in /models response")


def _wait_for_model_status(model_id: str, desired: set[str], timeout: int = 60, headers: dict | None = None) -> str:
    deadline = time.time() + timeout
    last_status = None
    while time.time() < deadline:
        last_status = _get_model_status(model_id, headers=headers)
        if last_status in desired:
            return last_status
        time.sleep(0.01)
    raise AssertionError(
        f"Timed out waiting for {model_id} to reach {desired}, last status: {last_status}"
    )


def _load_model_and_wait(
    model_id: str, timeout: int = 60, headers: dict | None = None
) -> None:
    load_res = server.make_request(
        "POST", "/models/load", data={"model": model_id}, headers=headers
    )
    assert load_res.status_code == 200
    assert isinstance(load_res.body, dict)
    assert load_res.body.get("success") is True
    _wait_for_model_status(model_id, {"loaded"}, timeout=timeout, headers=headers)


def test_router_unload_model():
    global server
    server.start()
    model_id = "ggml-org-dev/tinygemma3-GGUF:Q8_0"

    _load_model_and_wait(model_id)

    unload_res = server.make_request("POST", "/models/unload", data={"model": model_id})
    assert unload_res.status_code == 200
    assert unload_res.body.get("success") is True
    _wait_for_model_status(model_id, {"unloaded"})


def test_router_unload_model_wait():
    global server
    server.models_max = 1
    server.start()
    model_a = "ggml-org-dev/tinygemma3-GGUF:Q8_0"
    model_b = "ggml-org-dev/test-model-stories260K:F32"

    _load_model_and_wait(model_a)

    # the process has exited when the answer comes, so its slot is free right away
    unload_res = server.make_request("POST", "/models/unload?wait=1", data={"model": model_a})
    assert unload_res.status_code == 200
    assert _get_model_status(model_a) == "unloaded"
    _load_model_and_wait(model_b)


def _get_model_entry(model_id: str) -> dict:
    res = server.make_request("GET", "/models")
    assert res.status_code == 200
    return next(item for item in res.body["data"] if item["id"] == model_id)


def test_router_models_context_length():
    """context_length is the per-request usable window: with --ctx-size and --parallel on the router CLI it is the per-slot value while unloaded, the slot n_ctx once loaded, and the same value again after unload - never the total ctx size or the trained maximum."""
    global server
    server.n_slots = 2
    server.start()
    model_id = "ggml-org-dev/tinygemma3-GGUF:Q8_0"
    n_ctx_slot = server.n_ctx // server.n_slots

    # not loaded yet: the per-slot value the model will run with, not the total or n_ctx_train
    entry = _get_model_entry(model_id)
    assert entry["status"]["value"] == "unloaded"
    assert entry["context_length"] == n_ctx_slot

    _load_model_and_wait(model_id)

    entry = _get_model_entry(model_id)
    # precondition: this model trains on more context than the router allocates
    assert entry["meta"]["n_ctx_train"] > server.n_ctx
    assert entry["meta"]["n_ctx"] == n_ctx_slot
    assert entry["context_length"] == entry["meta"]["n_ctx"]

    # after unload the value must not flip back to the total ctx size or the trained maximum
    unload_res = server.make_request("POST", "/models/unload", data={"model": model_id})
    assert unload_res.status_code == 200
    assert unload_res.body.get("success") is True
    _wait_for_model_status(model_id, {"unloaded"})
    entry = _get_model_entry(model_id)
    assert entry["context_length"] == n_ctx_slot


def test_router_models_context_length_preset():
    """Per-model preset values resolve context_length: a preset parallel gives the same per-slot value before load, while loaded and after unload, an explicit 0 resolves to the trained maximum, --kv-unified-per-slot caps the slot, and an invalid value leaves the field out instead of wrapping or partially parsing."""
    global server
    # no --ctx-size or --parallel on the router CLI: the router applies its explicit CLI args on top of every model preset, so the per-model preset values only reach the resolver when the router does not set them
    server.n_ctx = 0
    server.n_slots = None

    preset_path = os.path.join(TMP_DIR, "test_ctx_preset.ini")
    with open(preset_path, "w") as f:
        f.write(
            "[model-ctx-preset]\n"
            "hf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n"
            "ctx-size = 512\n"
            "\n"
            "[model-ctx-zero]\n"
            "hf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n"
            "ctx-size = 0\n"
            "\n"
            "[model-ctx-negative]\n"
            "hf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n"
            "ctx-size = -1\n"
            "\n"
            "[model-ctx-junk]\n"
            "hf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n"
            "ctx-size = 512junk\n"
            "\n"
            "[model-ctx-per-slot]\n"
            "hf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n"
            "ctx-size = 1024\n"
            "kv-unified-per-slot = 256\n"
            "\n"
            "[model-ctx-parallel]\n"
            "hf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n"
            "ctx-size = 1024\n"
            "parallel = 2\n"
        )

    server.models_preset = preset_path
    server.start()

    try:
        entry = _get_model_entry("model-ctx-preset")
        assert entry["context_length"] == 512

        entry = _get_model_entry("model-ctx-per-slot")
        assert entry["context_length"] == 256

        # preset parallel = 2 (the router passes no -np here): the per-slot value before load, while loaded and after unload
        entry = _get_model_entry("model-ctx-parallel")
        assert entry["status"]["value"] == "unloaded"
        assert entry["context_length"] == 512

        _load_model_and_wait("model-ctx-parallel")
        entry = _get_model_entry("model-ctx-parallel")
        assert entry["meta"]["n_ctx"] == 512
        assert entry["context_length"] == entry["meta"]["n_ctx"]
        n_ctx_train = entry["meta"]["n_ctx_train"]

        unload_res = server.make_request("POST", "/models/unload", data={"model": "model-ctx-parallel"})
        assert unload_res.status_code == 200
        _wait_for_model_status("model-ctx-parallel", {"unloaded"})
        entry = _get_model_entry("model-ctx-parallel")
        assert entry["context_length"] == 512

        # an explicit 0 allocates the trained maximum, it does not fall back to another value
        entry = _get_model_entry("model-ctx-zero")
        assert entry["context_length"] == n_ctx_train

        # invalid values are not guessed: no wraparound to 4294967295, no silent partial parse
        assert "context_length" not in _get_model_entry("model-ctx-negative")
        assert "context_length" not in _get_model_entry("model-ctx-junk")
    finally:
        os.remove(preset_path)


@pytest.mark.parametrize("source", ["env", "global-section"])
def test_router_models_context_length_preset_precedence(source: str):
    """An explicit preset ctx-size = 0 resolves to the trained maximum even when the router has a non-zero ctx size from an env var or from the global [*] preset section; a model without a preset ctx-size takes that value, which shows the source is in effect."""
    global server
    # no --ctx-size on the router CLI: an explicit router --ctx-size is applied on top of every preset and would hide the preset 0 from the resolver
    server.n_ctx = 0

    preset_path = os.path.join(TMP_DIR, f"test_ctx_precedence_{source}.ini")
    preset = (
        "[model-ctx-control]\n"
        "hf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n"
        "\n"
        "[model-ctx-zero]\n"
        "hf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n"
        "ctx-size = 0\n"
    )
    if source == "global-section":
        preset = "[*]\nctx-size = 2048\n\n" + preset
    with open(preset_path, "w") as f:
        f.write(preset)

    env_key = "LLAMA_ARG_CTX_SIZE"
    env_saved = os.environ.get(env_key)
    try:
        if source == "env":
            # must be set before the router process starts
            os.environ[env_key] = "2048"
        else:
            # keep a ctx size inherited from the outer environment from masking the global section
            os.environ.pop(env_key, None)
        server.models_preset = preset_path
        server.start()

        # control: no preset ctx-size, so it takes the non-zero value from the source under test
        control = _get_model_entry("model-ctx-control")
        assert control["status"]["value"] == "unloaded"
        assert control["context_length"] == 2048

        # the trained maximum must exceed the source value, otherwise the next assertion cannot tell the two outcomes apart
        # (an unloaded preset entry carries no meta, so calibrate it from a loaded instance of the control model)
        _load_model_and_wait("model-ctx-control")
        n_ctx_train = _get_model_entry("model-ctx-control")["meta"]["n_ctx_train"]
        assert n_ctx_train > 2048
        unload_res = server.make_request("POST", "/models/unload", data={"model": "model-ctx-control"})
        assert unload_res.status_code == 200
        _wait_for_model_status("model-ctx-control", {"unloaded"})

        # an explicit 0 resolves to the trained maximum and does not fall back to the non-zero router value
        zero = _get_model_entry("model-ctx-zero")
        assert zero["status"]["value"] == "unloaded"
        assert zero["context_length"] == n_ctx_train
    finally:
        if env_saved is None:
            os.environ.pop(env_key, None)
        else:
            os.environ[env_key] = env_saved
        os.remove(preset_path)


def test_router_models_max_evicts_lru():
    global server
    server.models_max = 2
    server.start()

    candidate_models = [
        "ggml-org-dev/tinygemma3-GGUF:Q8_0",
        "ggml-org-dev/test-model-stories260K:F32",
        "ggml-org-dev/test-model-stories260K-infill:F32",
    ]

    # Load only the first 2 models to fill the cache
    first, second, third = candidate_models[:3]

    _load_model_and_wait(first, timeout=120)
    _load_model_and_wait(second, timeout=120)

    # Verify both models are loaded
    assert _get_model_status(first) == "loaded"
    assert _get_model_status(second) == "loaded"

    # Load the third model - this should trigger LRU eviction of the first model
    _load_model_and_wait(third, timeout=120)

    # Verify eviction: third is loaded, first was evicted
    assert _get_model_status(third) == "loaded"
    assert _get_model_status(first) == "unloaded"


# server_lru_sched tests (relying on LLAMA_SERVER_DEBUG_FAKE_TIMING)

MODEL_A = "ggml-org-dev/tinygemma3-GGUF:Q8_0"
MODEL_B = "ggml-org-dev/test-model-stories260K:F32"
MODEL_C = "ggml-org-dev/test-model-stories260K-infill:F32"


def _tokenize(model_id: str, timeout: float | None = DEFAULT_REQUEST_TIMEOUT) -> ServerResponse:
    return server.make_request(
        "POST", "/tokenize", data={"model": model_id, "content": "hello world"}, timeout=timeout
    )


class _Bg:
    """runs one request in a thread, keeps its result, error and finish time"""

    def __init__(self, fn):
        self.result = None
        self.error: Exception | None = None
        self.done_at: float = 0.0
        self._thread = threading.Thread(target=self._run, args=(fn,), daemon=True)

    def _run(self, fn):
        try:
            self.result = fn()
        except Exception as e:
            self.error = e
        self.done_at = time.time()

    def start(self):
        self._thread.start()
        return self

    def join(self, timeout: int = 180):
        self._thread.join(timeout)
        assert not self._thread.is_alive(), "background request did not finish in time"
        return self

    def assert_ok(self, what: str):
        assert self.error is None, f"{what} raised {self.error!r}"
        assert self.result is not None and self.result.status_code == 200, \
            f"{what} failed: {self.result.status_code if self.result else None} {self.result.body if self.result else None}"


def test_router_queue_does_not_evict_busy_model():
    """a request that finds no free slot waits, and the model serving a request survives it"""
    global server
    server.models_max = 1
    server.start()

    _load_model_and_wait(MODEL_A, timeout=120)

    busy = _Bg(lambda: _tokenize(MODEL_A)).start()
    time.sleep(0.5)  # let the request reach the child and take the only slot

    # no slot free and MODEL_A is busy, so this queues instead of evicting mid-request
    queued = _Bg(lambda: _tokenize(MODEL_B)).start()

    busy.join()
    queued.join()

    # had MODEL_A been evicted while serving, its own request would have died
    busy.assert_ok("request against the busy model")
    queued.assert_ok("queued request")

    _wait_for_model_status(MODEL_B, {"loaded"}, timeout=120)
    assert _get_model_status(MODEL_A) == "unloaded"


def test_router_queue_coalesces_requests_for_same_model():
    """many requests for one missing model share a slot, so only one model is given up"""
    global server
    server.models_max = 2
    server.start()

    _load_model_and_wait(MODEL_A, timeout=120)
    _load_model_and_wait(MODEL_B, timeout=120)

    # keep MODEL_A busy so MODEL_B is the only model that can be given up
    busy = _Bg(lambda: _tokenize(MODEL_A)).start()
    time.sleep(0.5)

    waiters = [_Bg(lambda: _tokenize(MODEL_C)).start() for _ in range(3)]

    busy.join()
    for w in waiters:
        w.join()

    busy.assert_ok("request against the busy model")
    for i, w in enumerate(waiters):
        w.assert_ok(f"queued request {i}")

    _wait_for_model_status(MODEL_C, {"loaded"}, timeout=120)
    # one entry for 3 requests means one eviction: MODEL_B goes, MODEL_A is left alone.
    # without coalescing the leftover entries still ask for a slot,
    # and MODEL_A is taken too as soon as it goes idle
    assert _get_model_status(MODEL_A) == "loaded"
    assert _get_model_status(MODEL_B) == "unloaded"


def test_router_queue_client_disconnect_keeps_model():
    """a client that leaves while queued must not cost a running model its slot"""
    global server
    server.models_max = 1
    server.start()

    _load_model_and_wait(MODEL_A, timeout=120)

    busy = _Bg(lambda: _tokenize(MODEL_A)).start()
    time.sleep(0.5)

    # queues behind MODEL_A, then gives up long before MODEL_A goes idle
    with pytest.raises(requests.exceptions.RequestException):
        _tokenize(MODEL_B, timeout=1)

    busy.join()
    busy.assert_ok("request against the busy model")

    # nobody is waiting anymore, so MODEL_A keeps its slot
    time.sleep(3)
    assert _get_model_status(MODEL_A) == "loaded"
    assert _get_model_status(MODEL_B) == "unloaded"


def test_router_queue_is_fifo():
    """the queue is served in arrival order"""
    global server
    server.models_max = 1
    server.start()

    _load_model_and_wait(MODEL_A, timeout=120)

    busy = _Bg(lambda: _tokenize(MODEL_A)).start()
    time.sleep(0.5)

    first = _Bg(lambda: _tokenize(MODEL_B)).start()
    time.sleep(1)  # keep the arrival order unambiguous
    second = _Bg(lambda: _tokenize(MODEL_C)).start()

    busy.join()
    first.join()
    second.join()

    busy.assert_ok("request against the busy model")
    first.assert_ok("first queued request")
    second.assert_ok("second queued request")

    assert first.done_at < second.done_at, "queue was not served in arrival order"


def test_router_queue_two_waiters_share_one_eviction():
    """two requests that both find the same idle model must both be served in the end"""
    global server
    server.models_max = 1
    server.start()

    _load_model_and_wait(MODEL_A, timeout=120)

    # both arrive while MODEL_A is idle, so both want its slot; only one eviction can happen
    first = _Bg(lambda: _tokenize(MODEL_B)).start()
    second = _Bg(lambda: _tokenize(MODEL_C)).start()

    first.join(90)
    second.join(90)

    first.assert_ok("first queued request")
    second.assert_ok("second queued request")
    assert _get_model_status(MODEL_A) == "unloaded"


# --models-memory-margin tests

def _get_model_memory(model_id: str) -> dict:
    res = server.make_request("GET", "/models")
    assert res.status_code == 200
    for item in res.body.get("data", []):
        if item.get("id") == model_id:
            return item["memory"]
    raise AssertionError(f"Model {model_id} not found in /models response")


def _wait_for_memory_status(model_id: str, desired: set[str], timeout: int = 120) -> dict:
    deadline = time.time() + timeout
    mem = None
    while time.time() < deadline:
        mem = _get_model_memory(model_id)
        if mem["status"] in desired:
            return mem
        time.sleep(0.5)
    raise AssertionError(f"memory status of {model_id} is {mem and mem['status']}, expected one of {desired}")


def test_router_memory_margin_measures_models():
    """every model is measured in the background on startup, a loaded instance reports what it allocated"""
    global server
    server.models_memory_margin = 1
    server.start()

    mem = _wait_for_memory_status(MODEL_B, {"measured", "failed"})
    assert mem["status"] == "measured"
    assert mem["effective"] is None
    assert mem["min"]["n_ctx"] > 0
    assert mem["max"]["n_ctx"] >= mem["min"]["n_ctx"]
    kinds = {d["kind"] for d in mem["min"]["devices"]}
    assert "host" in kinds
    for d in mem["min"]["devices"]:
        assert d["model"] + d["context"] + d["compute"] > 0 or d["kind"] != "host"

    _load_model_and_wait(MODEL_B, timeout=120)
    eff = _get_model_memory(MODEL_B)["effective"]
    assert eff is not None
    assert eff["n_ctx"] == mem["min"]["n_ctx"]  # the test preset pins -c, so min == max == effective

    server.make_request("POST", "/models/unload", data={"model": MODEL_B})
    _wait_for_model_status(MODEL_B, {"unloaded"})
    assert _get_model_memory(MODEL_B)["effective"] is None


def test_router_memory_margin_evicts_lru():
    """with a margin larger than any device, two models never fit together: the idle one is unloaded"""
    global server
    server.models_max = 4
    server.models_memory_margin = 1 << 30  # MiB
    server.start()

    # nothing else is loaded, so the model is loaded although it does not fit the margin
    _load_model_and_wait(MODEL_B, timeout=120)
    eff = _get_model_memory(MODEL_B)["effective"]
    if not any(d["kind"] == "device" for d in eff["devices"]):
        pytest.skip("no GPU device, the memory limit does not apply")  # ty: ignore[too-many-positional-arguments]

    _load_model_and_wait(MODEL_C, timeout=120)
    assert _get_model_status(MODEL_C) == "loaded"
    assert _get_model_status(MODEL_B) == "unloaded"


def test_router_no_models_autoload():
    global server
    server.no_models_autoload = True
    server.start()
    model_id = "ggml-org-dev/tinygemma3-GGUF:Q8_0"

    res = server.make_request(
        "POST",
        "/v1/chat/completions",
        data={
            "model": model_id,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
        },
    )
    assert res.status_code == 400
    assert "error" in res.body

    _load_model_and_wait(model_id)

    success_res = server.make_request(
        "POST",
        "/v1/chat/completions",
        data={
            "model": model_id,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
        },
    )
    assert success_res.status_code == 200
    assert "error" not in success_res.body


def test_router_api_key_required():
    global server
    server.api_key = "sk-router-secret"
    server.start()

    model_id = "ggml-org-dev/tinygemma3-GGUF:Q8_0"
    auth_headers = {"Authorization": f"Bearer {server.api_key}"}

    res = server.make_request(
        "POST",
        "/v1/chat/completions",
        data={
            "model": model_id,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
        },
    )
    assert res.status_code == 401
    assert res.body.get("error", {}).get("type") == "authentication_error"

    _load_model_and_wait(model_id, headers=auth_headers)

    authed = server.make_request(
        "POST",
        "/v1/chat/completions",
        headers=auth_headers,
        data={
            "model": model_id,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
        },
    )
    assert authed.status_code == 200
    assert "error" not in authed.body


def test_router_reload_models():
    """POST /models/reload re-reads the INI preset and updates the model list."""
    global server

    preset_path = os.path.join(TMP_DIR, "test_reload.ini")

    # Initial preset: two models
    with open(preset_path, "w") as f:
        f.write(
            "[model-reload-a]\n"
            "hf-repo = ggml-org-dev/test-model-stories260K\n"
            "\n"
            "[model-reload-b]\n"
            "hf-repo = ggml-org-dev/test-model-stories260K-infill\n"
        )

    server.models_preset = preset_path
    server.start()

    ids = _get_model_ids(is_reload=False)
    assert "model-reload-a" in ids
    assert "model-reload-b" in ids

    # Updated preset: remove a, keep b unchanged, add c
    with open(preset_path, "w") as f:
        f.write(
            "[model-reload-b]\n"
            "hf-repo = ggml-org-dev/test-model-stories260K-infill\n"
            "\n"
            "[model-reload-c]\n"
            "hf-repo = ggml-org-dev/test-model-stories260K\n"
        )

    try:
        ids = _get_model_ids(is_reload=True)
        assert "model-reload-a" not in ids, "removed model should no longer appear"
        assert "model-reload-b" in ids, "unchanged model should still appear"
        assert "model-reload-c" in ids, "newly added model should appear"
    finally:
        os.remove(preset_path)


def test_router_dedup_cache_models():
    """dedup-cache-models hides the cache entry backing a preset from GET /models"""
    global server

    preset_path = os.path.join(TMP_DIR, "test_dedup.ini")
    main_cache_id = "ggml-org-dev/test-model-stories260K:F32"
    draft_cache_id = "ggml-org-dev/test-model-stories260K-infill:F32"

    with open(preset_path, "w") as f:
        f.write(
            "[model-dedup]\n"
            "hf-repo = ggml-org-dev/test-model-stories260K\n"
            "spec-draft-hf = ggml-org-dev/test-model-stories260K-infill\n"
            "dedup-cache-models = 1\n"
        )

    server.models_preset = preset_path
    server.start()

    try:
        ids = _get_model_ids(is_reload=False)
        assert "model-dedup" in ids
        assert main_cache_id not in ids, "main cache model should be hidden by dedup"
        assert draft_cache_id not in ids, "draft cache model should be hidden by dedup"
        # other cache models are unaffected
        assert "ggml-org-dev/tinygemma3-GGUF:Q8_0" in ids

        # the hidden model is only hidden from the listing, it can still be used
        res = server.make_request("POST", "/tokenize", data={"model": main_cache_id, "content": "hello"})
        assert res.status_code == 200

        # disabling the flag brings the cache entry back on reload
        with open(preset_path, "w") as f:
            f.write(
                "[model-dedup]\n"
                "hf-repo = ggml-org-dev/test-model-stories260K\n"
                "spec-draft-hf = ggml-org-dev/test-model-stories260K-infill\n"
            )
        ids = _get_model_ids(is_reload=True)
        assert main_cache_id in ids
        assert draft_cache_id in ids

        # the flag also works from the global section
        with open(preset_path, "w") as f:
            f.write(
                "[*]\n"
                "dedup-cache-models = 1\n"
                "\n"
                "[model-dedup]\n"
                "hf-repo = ggml-org-dev/test-model-stories260K\n"
                "spec-draft-hf = ggml-org-dev/test-model-stories260K-infill\n"
            )
        ids = _get_model_ids(is_reload=True)
        assert "model-dedup" in ids
        assert main_cache_id not in ids, "main cache model should be hidden by global dedup"
        assert draft_cache_id not in ids, "draft cache model should be hidden by global dedup"
    finally:
        os.remove(preset_path)


def test_router_remote_preset():
    global server
    server.model_hf_repo = "ggml-org-dev/test-preset-ci"
    server.model_hf_file = None
    server.offline = False
    server.start()

    # Should see preset models in GET /models
    res = server.make_request("GET", "/models")
    assert res.status_code == 200
    ids = {item["id"] for item in res.body.get("data", [])}
    assert "tinygemma3-preset" in ids
    assert "stories260K-test" in ids

    # Should be able to load a preset model
    model_id = "tinygemma3-preset"
    _load_model_and_wait(model_id)


MODEL_DOWNLOAD_ID = "ggml-org-dev/test-model-router-download:F16"
MODEL_DOWNLOAD_TIMEOUT = 30


def _listen_sse(
    server: ServerProcess, collected: list, stop: threading.Event, ready: threading.Event | None = None
):
    """Collect /models/sse events into `collected` until `stop` is set.

    When `ready` is provided, it is set once the streaming response is open,
    i.e. the server has accepted the connection and registered us as a
    subscriber. Callers that trigger one-shot events (e.g. download_finished)
    must wait on `ready` before acting, otherwise the event can be broadcast
    before this client is subscribed and be lost.
    """
    url = f"http://{server.server_host}:{server.server_port}/models/sse"
    try:
        with requests.get(url, stream=True, timeout=MODEL_DOWNLOAD_TIMEOUT) as resp:
            if ready is not None:
                ready.set()
            for line_bytes in resp.iter_lines():
                if stop.is_set():
                    break
                line = line_bytes.decode("utf-8")
                if line.startswith("data: "):
                    collected.append(json.loads(line[6:]))
    except Exception:
        pass


def _wait_for_sse_event(collected: list, event_type: str, model: str, timeout: int) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if any(e.get("event") == event_type and e.get("model") == model for e in collected):
            return True
        time.sleep(0.01)
    return False


def _own_cache(name: str) -> str:
    """An empty model cache for one test: the workers run in parallel, and a download
    test must not see the files or the record another test writes in the shared cache."""
    path = os.path.join(TMP_DIR, name)
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path)
    return path


def test_router_download_model():
    """Case 1: download a model at the model limit, verify SSE events and GET /models."""
    global server
    server.models_max = 1
    server.start()

    # Ensure the model is not present before we start
    server.make_request("DELETE", f"/models?model={MODEL_DOWNLOAD_ID}")

    # A download worker must not consume or evict a model slot
    _load_model_and_wait(MODEL_B, timeout=120)

    sse_events: list = []
    stop = threading.Event()
    sse_ready = threading.Event()
    sse_thread = threading.Thread(
        target=_listen_sse, args=(server, sse_events, stop, sse_ready), daemon=True
    )
    sse_thread.start()

    # wait for the SSE client to be subscribed before triggering the download,
    # otherwise the one-shot download_finished event can be broadcast before
    # this client is registered and be lost
    assert sse_ready.wait(10), "SSE client failed to connect"

    # Trigger the download
    res = server.make_request("POST", "/models", data={"model": MODEL_DOWNLOAD_ID})
    assert res.status_code == 200
    assert res.body.get("success") is True

    # Wait for download_finished SSE event
    finished = _wait_for_sse_event(
        sse_events, "download_finished", MODEL_DOWNLOAD_ID, MODEL_DOWNLOAD_TIMEOUT
    )
    stop.set()

    assert finished, "Never received download_finished SSE event"
    assert any(
        e.get("event") == "download_progress" and e.get("model") == MODEL_DOWNLOAD_ID
        for e in sse_events
    ), "No download_progress events received"

    # Model should now appear in GET /models
    ids = _get_model_ids(is_reload=False)
    assert MODEL_DOWNLOAD_ID in ids, f"{MODEL_DOWNLOAD_ID} not found in /models after download"
    assert _get_model_status(MODEL_B) == "loaded"


def test_router_delete_model():
    """Case 2: delete the downloaded model, verify it disappears from GET /models."""
    global server
    server.start()

    # Ensure the model exists (download it if needed)
    if MODEL_DOWNLOAD_ID not in _get_model_ids(is_reload=False):
        sse_events: list = []
        stop = threading.Event()
        sse_ready = threading.Event()
        threading.Thread(
            target=_listen_sse, args=(server, sse_events, stop, sse_ready), daemon=True
        ).start()
        # subscribe before triggering the download so the one-shot
        # download_finished event is not lost (see test_router_download_model)
        assert sse_ready.wait(10), "SSE client failed to connect"
        res = server.make_request("POST", "/models", data={"model": MODEL_DOWNLOAD_ID})
        assert res.status_code == 200
        finished = _wait_for_sse_event(
            sse_events, "download_finished", MODEL_DOWNLOAD_ID, MODEL_DOWNLOAD_TIMEOUT
        )
        stop.set()
        assert finished, "Model did not finish downloading before delete test"

    # Delete the model
    del_res = server.make_request("DELETE", f"/models?model={MODEL_DOWNLOAD_ID}")
    assert del_res.status_code == 200
    assert del_res.body.get("success") is True

    # Model should no longer appear in GET /models
    ids = _get_model_ids(is_reload=False)
    assert MODEL_DOWNLOAD_ID not in ids, f"{MODEL_DOWNLOAD_ID} still present after deletion"


def test_router_download_sidecars():
    """Case 3: sidecars are a parameter of the download, never models of their own."""
    global server
    server.llama_cache = _own_cache("cache_download_sidecars")
    server.start()

    server.make_request("DELETE", f"/models?model={MODEL_DOWNLOAD_ID}")

    # an unknown sidecar kind is rejected before anything starts
    res = server.make_request("POST", "/models", data={"model": MODEL_DOWNLOAD_ID, "sidecars": ["lora"]})
    assert res.status_code == 400
    assert MODEL_DOWNLOAD_ID not in _get_model_ids(is_reload=False)

    sse_events: list = []
    stop = threading.Event()
    sse_ready = threading.Event()
    threading.Thread(
        target=_listen_sse, args=(server, sse_events, stop, sse_ready), daemon=True
    ).start()
    assert sse_ready.wait(10), "SSE client failed to connect"

    res = server.make_request("POST", "/models", data={"model": MODEL_DOWNLOAD_ID, "sidecars": []})
    assert res.status_code == 200
    finished = _wait_for_sse_event(
        sse_events, "download_finished", MODEL_DOWNLOAD_ID, MODEL_DOWNLOAD_TIMEOUT
    )
    stop.set()
    assert finished, "Never received download_finished SSE event"

    # the model lists the sidecars it has on disk, and no sidecar is listed as a model
    res = server.make_request("GET", "/models")
    assert res.status_code == 200
    entries = {item["id"]: item for item in res.body.get("data", [])}
    assert entries[MODEL_DOWNLOAD_ID]["sidecars"] == []
    for kind in ("mmproj", "mtp", "dflash", "eagle3", "dspark"):
        assert not any(i.endswith("-" + kind) for i in entries), f"a {kind} sidecar is listed as a model"

    server.make_request("DELETE", f"/models?model={MODEL_DOWNLOAD_ID}")


def test_router_instance_download():
    """An instance that downloads its files while loading relays the progress to the router."""
    global server
    server.llama_cache = _own_cache("cache_instance_download")
    server.offline = False # the instance child must be allowed to fetch the files

    preset_path = os.path.join(TMP_DIR, "test_instance_download.ini")
    with open(preset_path, "w") as f:
        f.write("[instance-dl]\nhf-repo = " + MODEL_DOWNLOAD_ID + "\n")

    server.models_preset = preset_path
    server.start()

    try:
        sse_events: list = []
        stop = threading.Event()
        sse_ready = threading.Event()
        threading.Thread(
            target=_listen_sse, args=(server, sse_events, stop, sse_ready), daemon=True
        ).start()
        assert sse_ready.wait(10), "SSE client failed to connect"

        # the preset files are not in the cache yet, so the instance downloads them while loading
        _load_model_and_wait("instance-dl", timeout=120)
        stop.set()

        assert _wait_for_sse_event(
            sse_events, "download_finished", "instance-dl", MODEL_DOWNLOAD_TIMEOUT
        ), "Never received download_finished SSE event"
        assert any(
            e.get("event") == "download_progress" and e.get("model") == "instance-dl"
            for e in sse_events
        ), "No download_progress events received"
    finally:
        os.remove(preset_path)


def test_router_instance_download_failed():
    """A failed instance download is reported even when no file was downloaded yet."""
    global server
    server.llama_cache = _own_cache("cache_instance_download_failed")
    server.offline = False # offline mode skips the download tasks, so the failure would not go through the download path

    preset_path = os.path.join(TMP_DIR, "test_instance_download_failed.ini")
    with open(preset_path, "w") as f:
        f.write("[instance-dl-fail]\nmodel-url = http://127.0.0.1:1/nonexistent.gguf\n")

    server.models_preset = preset_path
    server.start()

    try:
        sse_events: list = []
        stop = threading.Event()
        sse_ready = threading.Event()
        threading.Thread(
            target=_listen_sse, args=(server, sse_events, stop, sse_ready), daemon=True
        ).start()
        assert sse_ready.wait(10), "SSE client failed to connect"

        res = server.make_request("POST", "/models/load", data={"model": "instance-dl-fail"})
        assert res.status_code == 200

        # the download fails before any progress, the router client must still get the result
        assert _wait_for_sse_event(
            sse_events, "download_failed", "instance-dl-fail", MODEL_DOWNLOAD_TIMEOUT
        ), "Never received download_failed SSE event"
        stop.set()

        _wait_for_model_status("instance-dl-fail", {"unloaded"}, timeout=MODEL_DOWNLOAD_TIMEOUT)
        res = server.make_request("GET", "/models")
        assert res.status_code == 200
        entry = {item["id"]: item for item in res.body.get("data", [])}["instance-dl-fail"]
        assert entry["status"].get("failed") is True
        assert entry["status"].get("exit_code") == 1
    finally:
        os.remove(preset_path)


def test_router_download_conflicts():
    """A download is refused over one on its way, and over a model that is running."""
    global server
    server.models_max = 2
    server.llama_cache = _own_cache("cache_download_conflicts")
    server.start()

    server.make_request("DELETE", f"/models?model={MODEL_DOWNLOAD_ID}")

    # a download on its way is not started again; the entry reports the state before
    # the child fetches anything, so the probe lands inside the download
    res = server.make_request("POST", "/models", data={"model": MODEL_DOWNLOAD_ID})
    assert res.status_code == 200
    _wait_for_model_status(MODEL_DOWNLOAD_ID, {"downloading"}, timeout=30)

    res = server.make_request("POST", "/models", data={"model": MODEL_DOWNLOAD_ID})
    assert res.status_code == 400
    assert "is already downloading" in res.body["error"]["message"]

    # a loaded model holds its files, so it goes only once it is unloaded; the
    # reload that follows the download parks the entry as unloaded
    _wait_for_model_status(MODEL_DOWNLOAD_ID, {"downloaded", "unloaded"}, timeout=MODEL_DOWNLOAD_TIMEOUT)
    _load_model_and_wait(MODEL_DOWNLOAD_ID, timeout=120)

    res = server.make_request("POST", "/models", data={"model": MODEL_DOWNLOAD_ID})
    assert res.status_code == 400
    assert "is running, unload it first" in res.body["error"]["message"]


def test_router_delete_unknown_name():
    """A name that is neither a model nor a recorded download is not found, and the
    cached tags of its repo keep their files."""
    global server
    server.llama_cache = _own_cache("cache_delete_unknown_name")
    server.start()

    res = server.make_request("POST", "/models", data={"model": MODEL_DOWNLOAD_ID, "sidecars": []})
    assert res.status_code == 200
    _wait_for_model_status(MODEL_DOWNLOAD_ID, {"downloaded", "unloaded"}, timeout=MODEL_DOWNLOAD_TIMEOUT)

    repo = MODEL_DOWNLOAD_ID.split(":")[0]
    res = server.make_request("DELETE", f"/models?model={repo}")
    assert res.status_code != 200
    assert "is not found" in res.body["error"]["message"]
    assert MODEL_DOWNLOAD_ID in _get_model_ids(is_reload=True)

    server.make_request("DELETE", f"/models?model={MODEL_DOWNLOAD_ID}")


def test_router_incomplete_sidecars():
    """A cached model lists the sidecars its unfinished download has not written yet, until
    they are dropped."""
    global server
    cache_dir = _own_cache("cache_incomplete_sidecars")
    server.llama_cache = cache_dir
    server.start()

    res = server.make_request("POST", "/models", data={"model": MODEL_DOWNLOAD_ID, "sidecars": []})
    assert res.status_code == 200
    _wait_for_model_status(MODEL_DOWNLOAD_ID, {"downloaded", "unloaded"}, timeout=MODEL_DOWNLOAD_TIMEOUT)
    server.stop()

    # a paused mtp of the cached model, as the record of an earlier run holds it
    partial_path = os.path.abspath(os.path.join(cache_dir, "test-mtp.gguf.downloadInProgress"))
    with open(partial_path, "w") as f:
        f.write("partial")
    with open(os.path.join(cache_dir, "unfinished-downloads.json"), "w") as f:
        json.dump({"downloads": [{
            "model":    MODEL_DOWNLOAD_ID,
            "sidecars": ["mtp"],
            "partials": [{"kind": "mtp", "path": partial_path}],
        }]}, f)

    server.start()

    def entry() -> dict:
        res = server.make_request("GET", "/models")
        assert res.status_code == 200
        return {item["id"]: item for item in res.body.get("data", [])}[MODEL_DOWNLOAD_ID]

    assert entry()["sidecars"] == []
    assert entry()["incomplete_sidecars"] == ["mtp"]

    res = server.make_request("DELETE", f"/models?model={MODEL_DOWNLOAD_ID}&sidecar=mtp")
    assert res.status_code == 200
    assert res.body.get("success") is True
    assert not os.path.exists(partial_path)
    assert "incomplete_sidecars" not in entry()

    server.make_request("DELETE", f"/models?model={MODEL_DOWNLOAD_ID}")


def test_router_preset_model_sidecars():
    """A preset model reports the sidecars its files have on disk, like a cached one."""
    global server

    preset_path = os.path.join(TMP_DIR, "test_preset_sidecars.ini")

    with open(preset_path, "w") as f:
        f.write("[preset-sidecars]\nhf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n")

    server.models_preset = preset_path
    server.start()

    try:
        # the mmproj of that repo lands next to the model, as -hf would pull it
        res = server.make_request("POST", "/models", data={"model": MODEL_A, "sidecars": ["mmproj"]})
        assert res.status_code == 200
        _wait_for_model_status(MODEL_A, {"downloaded", "unloaded"}, timeout=MODEL_DOWNLOAD_TIMEOUT)

        res = server.make_request("GET", "/models")
        assert res.status_code == 200
        entries = {item["id"]: item for item in res.body.get("data", [])}

        assert entries["preset-sidecars"]["source"] == "preset"
        assert entries["preset-sidecars"]["sidecars"] == ["mmproj"]
    finally:
        os.remove(preset_path)


def test_router_local_preset_listing():
    """A preset on a local file resolves from no HF repo: it lists without sidecars."""
    global server

    model_path = os.path.join(TMP_DIR, "test_local_preset.gguf")
    preset_path = os.path.join(TMP_DIR, "test_local_preset.ini")

    with open(model_path, "w") as f:
        f.write("GGUF")
    with open(preset_path, "w") as f:
        f.write(f"[local]\nmodel = {model_path}\n")

    server.models_preset = preset_path
    server.start()

    try:
        res = server.make_request("GET", "/models")
        assert res.status_code == 200
        entries = {item["id"]: item for item in res.body.get("data", [])}

        assert entries["local"]["source"] == "preset"
        assert "sidecars" not in entries["local"]
    finally:
        os.remove(preset_path)
        os.remove(model_path)


def test_router_download_unresolved_tag():
    """A tag that resolves no file of the repo is refused before anything starts."""
    global server
    server.start()

    model = MODEL_DOWNLOAD_ID.split(":")[0] + ":Q9_Z"
    res = server.make_request("POST", "/models", data={"model": model})
    assert res.status_code == 400
    assert "resolves no file to download" in res.body["error"]["message"]
    assert model not in _get_model_ids(is_reload=False)


def test_router_download_drops_stale_partials():
    """Posting a recorded download again deletes the partials its new plan no longer writes."""
    global server

    cache_dir = _own_cache("cache_download_drops_stale_partials")
    stale_path = os.path.abspath(os.path.join(cache_dir, "test-stale.gguf.downloadInProgress"))
    record_path = os.path.join(cache_dir, "unfinished-downloads.json")

    with open(stale_path, "w") as f:
        f.write("stale")
    with open(record_path, "w") as f:
        json.dump({"downloads": [{
            "model":    MODEL_DOWNLOAD_ID,
            "sidecars": ["mtp"],
            "partials": [{"kind": "mtp", "path": stale_path}],
        }]}, f)

    server.llama_cache = cache_dir
    server.start()

    res = server.make_request("POST", "/models", data={"model": MODEL_DOWNLOAD_ID, "sidecars": []})
    assert res.status_code == 200
    assert not os.path.exists(stale_path), "the stale partial survived the new record"

    _wait_for_model_status(MODEL_DOWNLOAD_ID, {"downloaded", "unloaded"}, timeout=MODEL_DOWNLOAD_TIMEOUT)
    server.make_request("DELETE", f"/models?model={MODEL_DOWNLOAD_ID}")


def test_router_restricted_cors_same_origin_reaches_child():
    # same-origin request via LAN address must not be refused by the child
    global server
    server.cors_origins = "localhost"
    server.server_host = "0.0.0.0"
    server.start()
    lan_ip = get_lan_ip(server)
    if lan_ip is None:
        pytest.skip("no LAN address reachable from this host")  # ty: ignore[too-many-positional-arguments]
    body = {
        "model": "ggml-org-dev/tinygemma3-GGUF:Q8_0",
        "max_tokens": 4,
        "messages": [{"role": "user", "content": "hello"}],
    }
    res = server.make_request("POST", "/chat/completions", data=body, host=lan_ip, headers={
        "Origin": f"http://{lan_ip}:{server.server_port}",
        "Sec-Fetch-Site": "same-origin",
    })
    assert res.status_code == 200, res.body

    res = server.make_request("POST", "/chat/completions", data=body, host="127.0.0.1", headers={"Origin": "http://evil.com"})
    assert res.status_code == 403


def test_router_child_refuses_browser_requests(tmp_path):
    import re
    global server
    log_path = tmp_path / "router.log"
    server.log_path = str(log_path)
    server.start()
    model_id = "ggml-org-dev/tinygemma3-GGUF:Q8_0"
    _load_model_and_wait(model_id)

    pattern = rf"spawning server instance with name={re.escape(model_id)} on port (\d+)"
    match = None
    for _ in range(50):
        match = re.search(pattern, log_path.read_text())
        if match:
            break
        time.sleep(0.1)
    assert match, "child port not found in router log"
    child_url = f"http://127.0.0.1:{match.group(1)}"

    # non-browser clients can reach the child directly
    assert requests.get(f"{child_url}/health").status_code == 200

    for headers in [
        {"Origin": "http://evil.com"},
        {"Origin": child_url},
        {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "no-cors"},
        {"Sec-Fetch-Site": "same-origin"},
    ]:
        assert requests.get(f"{child_url}/health", headers=headers).status_code == 403, headers

    # browser requests through the router still reach the child
    res = requests.post(server.make_url("/chat/completions"), json={
        "model": model_id,
        "max_tokens": 4,
        "messages": [{"role": "user", "content": "hello"}],
    }, headers={"Origin": f"http://127.0.0.1:{server.server_port}", "Sec-Fetch-Site": "same-origin"})
    assert res.status_code == 200, res.text
