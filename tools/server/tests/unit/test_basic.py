import pytest
import requests
import signal
import socket
import sys
import time
from utils import *

server = ServerPreset.tinyllama2()


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()


def test_server_start_simple():
    global server
    server.start()
    res = server.make_request("GET", "/health")
    assert res.status_code == 200


def test_server_multiple_addresses(monkeypatch):
    # The CLI value replaces the environment value, including an unavailable address.
    monkeypatch.setenv("LLAMA_ARG_HOST", "192.0.2.1")
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe:
            probe.bind(("::1", 0))
    except OSError:
        pytest.skip("IPv6 loopback is unavailable")  # ty: ignore[too-many-positional-arguments]

    server.server_host = "127.0.0.1,::1"
    server.api_key = "test-multiple-addresses"
    server.start()

    def check_address(host):
        res = server.make_request("GET", "/health", host=host)
        assert res.status_code == 200
        res = server.make_request("POST", "/v1/completions", data={}, host=host)
        assert res.status_code == 401
        events = list(server.make_stream_request("POST", "/v1/completions", data={
            "prompt": "Once upon a time",
            "max_tokens": 8,
            "stream": True,
        }, headers={"Authorization": f"Bearer {server.api_key}"}, host=host))
        assert len(events) > 1
        return True

    # parallel_function_calls swallows exceptions, a failed check leaves None in the results
    results = parallel_function_calls([(check_address, (host,)) for host in ["127.0.0.1", "[::1]"]])
    assert all(results)


def test_server_props():
    global server
    server.start()
    res = server.make_request("GET", "/props")
    assert res.status_code == 200
    assert ".gguf" in res.body["model_path"]
    assert res.body["total_slots"] == server.n_slots
    default_val = res.body["default_generation_settings"]
    assert server.n_ctx is not None and server.n_slots is not None
    assert default_val["n_ctx"] == server.n_ctx / server.n_slots
    assert default_val["params"]["seed"] == server.seed
    assert res.body["n_ctx_pool"] == default_val["n_ctx"]


@pytest.mark.parametrize("requested_ctx, cap, pool", [
    (512, 0, 512),
    (1024, 256, 1024),
    (900, 256, 1024),
])
def test_server_props_unified(monkeypatch, requested_ctx, cap, pool):
    monkeypatch.setenv("LLAMA_ARG_KV_UNIFIED_PER_SLOT", str(cap))
    server.kv_unified = True
    server.n_ctx = requested_ctx
    server.server_slots = True
    server.start()

    props = server.make_request("GET", "/props")
    assert props.status_code == 200
    assert props.body["default_generation_settings"]["n_ctx"] == (cap or pool)
    slots = server.make_request("GET", "/slots")
    assert slots.status_code == 200
    assert len(slots.body) == server.n_slots
    assert all(slot["n_ctx"] == (cap or pool) for slot in slots.body)
    assert props.body["n_ctx_pool"] == pool


def test_server_models():
    global server
    server.start()
    res = server.make_request("GET", "/models")
    assert res.status_code == 200
    assert len(res.body["data"]) == 1
    assert res.body["data"][0]["id"] == server.model_alias


def test_server_slots():
    global server

    # without slots endpoint enabled, this should return error
    server.server_slots = False
    server.start()
    res = server.make_request("GET", "/slots")
    assert res.status_code == 501 # ERROR_TYPE_NOT_SUPPORTED
    assert "error" in res.body
    server.stop()

    # with slots endpoint enabled, this should return slots info
    server.server_slots = True
    server.n_slots = 2
    server.start()
    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    assert len(res.body) == server.n_slots
    assert server.n_ctx is not None and server.n_slots is not None
    assert res.body[0]["n_ctx"] == server.n_ctx / server.n_slots
    assert "params" not in res.body[0]


def test_load_split_model():
    global server
    server.offline = False
    server.model_hf_repo = "ggml-org-dev/stories15M"
    server.model_hf_file = "split/stories15M-q8_0-00001-of-00003.gguf"
    server.model_alias = "tinyllama-split"
    server.start()
    res = server.make_request("POST", "/completion", data={
        "n_predict": 16,
        "prompt": "Hello",
        "temperature": 0.0,
    })
    assert res.status_code == 200
    assert match_regex("(little|girl)+", res.body["content"])


def test_no_ui():
    global server
    # default: UI enabled
    server.start()
    url = f"http://{server.server_host}:{server.server_port}"
    res = requests.get(url)
    assert res.status_code == 200
    assert "<!doctype html>" in res.text
    server.stop()

    # with --no-ui, the UI should be disabled
    server.no_ui = True
    server.start()
    res = requests.get(url)
    assert res.status_code == 404


def test_server_model_aliases_and_tags():
    global server
    server.model_alias = "tinyllama-2,fim,code"
    server.model_tags = "chat,fim,small"
    server.start()
    res = server.make_request("GET", "/models")
    assert res.status_code == 200
    assert len(res.body["data"]) == 1
    model = res.body["data"][0]
    # aliases field must contain all aliases
    assert set(model["aliases"]) == {"tinyllama-2", "fim", "code"}
    # tags field must contain all tags
    assert set(model["tags"]) == {"chat", "fim", "small"}
    # id is derived from first alias (alphabetical order from std::set)
    assert model["id"] == "code"


def test_server_models_sse_single_model():
    global server
    server.start()
    # a client gets the last status replayed, it can still be loading: the server is ready just before it sends loaded
    with requests.get(server.make_url("/models/sse"), stream=True, timeout=10) as res:
        assert res.status_code == 200
        assert res.headers["Content-Type"].startswith("text/event-stream")
        events = (json.loads(x.decode("utf-8").removeprefix("data: ")) for x in res.iter_lines() if x)
        event = next(e for e in events if e["data"]["status"] != "loading")
    model_id = server.make_request("GET", "/models").body["data"][0]["id"]
    assert event["model"] == model_id
    assert event["event"] == "status_change"
    assert event["data"]["status"] == "loaded"
    assert event["data"]["info"]["id"] == model_id


@pytest.mark.skipif(sys.platform != "win32", reason="Windows console control event")
def test_server_ctrl_break():
    global server
    server.share_console = True
    server.start()
    server.process.send_signal(signal.CTRL_BREAK_EVENT)
    # exit code 0 means a clean shutdown, the default handler would end it with STATUS_CONTROL_C_EXIT
    assert server.process.wait(timeout=60) == 0


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal")
def test_server_sigterm_during_request():
    global server
    server.n_slots = 1
    server.n_ctx = 131072
    server.n_predict = -1
    server.start()
    stream = server.make_stream_request("POST", "/completion", data={
        "prompt": "Once upon a time",
        "ignore_eos": True,
        "stream": True,
    })
    next(stream)
    server.process.send_signal(signal.SIGTERM)
    # the client keeps the connection open, so the HTTP thread must not wait for a result forever
    assert server.process.wait(timeout=10) == 0
    stream.close()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal")
def test_server_second_sigterm():
    global server
    server.start()
    # a client that sends only part of a request holds the shutdown until the read timeout
    sock = socket.create_connection((server.server_host, server.server_port))
    sock.sendall(b"POST /completion HTTP/1.1\r\nHost: localhost\r\nContent-Length: 100\r\n\r\n{")
    # connections are accepted in order, so the one above is accepted once this one is served
    assert server.make_request("GET", "/health").status_code == 200
    server.process.send_signal(signal.SIGTERM)
    # signals of the same type are merged if one is still pending, so wait for the listener to stop first
    with pytest.raises(requests.exceptions.RequestException):
        for _ in range(300):
            requests.get(server.make_url("/health"), timeout=1)
            time.sleep(0.1)
    server.process.send_signal(signal.SIGTERM)
    # exit code 1 means the second signal forced the exit
    assert server.process.wait(timeout=10) == 1
    sock.close()
