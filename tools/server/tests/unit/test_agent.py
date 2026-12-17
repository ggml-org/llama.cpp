import hashlib
import json
import sys
from pathlib import Path

import pytest
import requests
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import connect

from utils import ServerPreset


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_AGENT_KEY", "test-agent-key")
    srv = ServerPreset.router()
    srv.llama_home = str(tmp_path)
    srv.no_ui = True
    yield srv
    srv.stop()


def open_agent(server, **kwargs):
    url = server.make_url("/agent/ws").replace("http://", "ws://", 1)
    kwargs.setdefault("additional_headers", {"Authorization": "Bearer test-agent-key"})
    return connect(url, open_timeout=5, close_timeout=2, proxy=None, **kwargs)


def call(ws, method, **params):
    ws.send(json.dumps({"id": 1, "method": "session." + method, "params": params}))
    while True:
        msg = json.loads(ws.recv(timeout=5))
        if "id" in msg:
            assert msg["id"] == 1 and "error" not in msg, msg
            return msg["result"]


def test_agent_default(server):
    server.start()
    props = server.make_request("GET", "/props").body
    assert props["agent_enabled"] and not props["cors_proxy_enabled"]
    assert requests.get(server.make_url("/tools"), timeout=5).status_code == 404
    with open_agent(server) as a, open_agent(server) as b:
        preview = call(a, "tools")
        assert call(a, "list") == []
        sid = call(a, "create", system="hello")["id"]
        update = json.loads(b.recv(timeout=5))
        assert update["method"] == "session.updated" and update["params"]["id"] == sid
        assert preview == call(a, "tools", session=sid)
        assert {t["definition"]["function"]["name"] for t in preview} == {
            "read_file", "file_glob_search", "grep_search", "exec_shell_command",
            "background_task", "write_file", "edit_file", "get_info", "get_datetime", "search_chat", "subagent",
        }
        call(b, "subscribe", session=sid)
        msg = json.loads(b.recv(timeout=5))["params"]
        assert msg["type"] == "message" and msg["data"]["message"]["content"] == "hello"
        assert json.loads(b.recv(timeout=5))["params"]["type"] == "snapshot"
    with open_agent(server) as c:
        assert call(c, "list")[0]["id"] == sid


def test_agent_lock(server, tmp_path):
    server.start()
    assert server.make_request("GET", "/props").body["agent_enabled"]
    other = ServerPreset.router()
    other.server_port = server.server_port + 1
    other.llama_home = server.llama_home
    other.no_ui = True
    other.log_path = str(tmp_path / "second.log")
    other.start()
    assert not other.make_request("GET", "/props").body["agent_enabled"]
    assert requests.get(other.make_url("/agent/status"), timeout=5).status_code == 404
    other.stop()
    assert "disabling agent mode" in Path(other.log_path).read_text()

    other.server_agent = True
    with pytest.raises(RuntimeError, match="Server process died"):
        other.start(timeout_seconds=10)
    other.stop()
    assert "agent.lock" in Path(other.log_path).read_text()

    other.llama_home = str(tmp_path / "independent")
    other.start()
    assert other.make_request("GET", "/props").body["agent_enabled"]
    other.stop()

    other.llama_home = server.llama_home
    other.server_agent = None
    other.start()
    server.process.kill()
    server.process.wait(timeout=5)
    assert not other.make_request("GET", "/props").body["agent_enabled"]
    other.stop()
    other.start()
    assert other.make_request("GET", "/props").body["agent_enabled"]


def test_agent_no_tools(server):
    server.server_tools = "none"
    server.start()
    with open_agent(server) as ws:
        assert call(ws, "tools") == []
        sid = call(ws, "create")["id"]
        assert call(ws, "tools", session=sid) == []


def test_agent_tools(server):
    server.server_agent = True
    server.server_tools = "read_file"
    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "mcp_echo_server.py"
    server.mcp_servers_json = json.dumps({"mcpServers": {"demo": {"command": sys.executable, "args": [str(fixture)]}}})
    server.start()
    with open_agent(server) as ws:
        preview = call(ws, "tools")
        assert call(ws, "list") == []
        sid = call(ws, "create")["id"]
        tools = call(ws, "tools", session=sid)
        assert tools == preview
        names = {t["definition"]["function"]["name"] for t in tools}
        assert names == {"read_file", "demo_echo", "demo_add", "demo_fail_once"}


def test_agent_disabled(server):
    server.server_agent = False
    server.ui_mcp_proxy = True
    server.start()
    props = server.make_request("GET", "/props").body
    assert not props["agent_enabled"] and props["cors_proxy_enabled"]
    with pytest.raises(InvalidStatus) as exc:
        open_agent(server)
    assert exc.value.response.status_code == 404


@pytest.mark.parametrize("tools", [None, "exec_shell_command"])
def test_agent_origin(server, tools):
    server.server_tools = tools
    server.start()
    for origin in ["http://evil.com", "http://localhost:5173"]:
        with pytest.raises(InvalidStatus) as exc:
            open_agent(server, origin=origin)
        assert exc.value.response.status_code == 403
    with open_agent(server, origin=server.make_url("")) as ws:
        assert call(ws, "list") == []


def test_agent_api_key(server):
    server.api_key = "test-key"
    server.start()
    for headers in [{}, {"Authorization": "Bearer test-key"}]:
        with pytest.raises(InvalidStatus) as exc:
            open_agent(server, additional_headers=headers)
        assert exc.value.response.status_code == 401
    with open_agent(server) as ws:
        assert call(ws, "list") == []


def test_agent_pair(server, tmp_path, monkeypatch):
    server.start()
    url = server.make_url("/agent/")
    browser = requests.Session()
    assert browser.post(url + "token", timeout=5).status_code == 401
    assert not browser.get(url + "status", timeout=5).json()["authenticated"]
    token = browser.post(url + "token", headers={"Authorization": "Bearer test-agent-key"}, timeout=5).json()["token"]
    assert browser.post(url + "auth", data=token, timeout=5).status_code == 200
    assert requests.post(url + "auth", data=token, timeout=5).status_code == 401
    assert browser.get(url + "status", timeout=5).json()["authenticated"]
    assert browser.post(url + "token", headers={"Origin": "https://evil.com"}, timeout=5).status_code == 403
    second = browser.post(url + "token", timeout=5).json()["token"]
    assert requests.post(url + "auth", data=second, timeout=5).status_code == 200
    cookie = next(iter(browser.cookies))
    assert cookie.path == "/agent/" and cookie.has_nonstandard_attr("HttpOnly")
    device_id, secret = cookie.value.split(".")
    file = tmp_path / "config" / "llama" / "devices" / f"{device_id}.json"
    record = json.loads(file.read_text())
    assert record["token_hash"] == hashlib.sha256(secret.encode()).hexdigest()
    assert secret not in file.read_text()
    assert record["expires_at"] - record["created_at"] == 366 * 86400
    assert abs(cookie.expires - record["expires_at"]) < 10
    with open_agent(server, additional_headers={"Cookie": f"{cookie.name}={cookie.value}"}) as ws:
        assert call(ws, "list") == []
    with pytest.raises(InvalidStatus) as exc:
        open_agent(server, additional_headers={"Cookie": f"{cookie.name}={cookie.value}0"})
    assert exc.value.response.status_code == 401
    server.stop()
    record["last_seen"] -= 600
    file.write_text(json.dumps(record))
    expired = file.with_name("0" * 32 + ".json")
    expired.write_text(json.dumps({**record, "id": expired.stem, "expires_at": 1}))
    monkeypatch.delenv("LLAMA_ARG_AGENT_KEY")
    server.start()
    assert browser.get(url + "status", timeout=5).json()["authenticated"]
    assert not expired.exists()
    updated = json.loads(file.read_text())
    assert updated["last_seen"] > record["last_seen"]
    assert updated["expires_at"] == record["expires_at"]
    assert not requests.get(url + "status", cookies={cookie.name: f"{expired.stem}.{secret}"}, timeout=5).json()["authenticated"]


def test_agent_devices(server, tmp_path):
    server.start()
    url = server.make_url("/agent/")
    key = {"Authorization": "Bearer test-agent-key"}
    devices = url + "devices"
    assert requests.get(devices, timeout=5).status_code == 401
    assert requests.delete(devices, timeout=5).status_code == 401
    assert requests.get(devices, headers=key, timeout=5).json() == []
    a, b = requests.Session(), requests.Session()
    for browser in (a, b):
        token = requests.post(url + "token", headers=key, timeout=5).json()["token"]
        assert browser.post(url + "auth", data=token, headers={"User-Agent": "Same UA"}, timeout=5).ok
    rows = a.get(devices, timeout=5).json()
    assert len(rows) == 2 and sum(d["current"] for d in rows) == 1
    assert all(d["user_agent"] == "Same UA" and "token_hash" not in d for d in rows)
    target = devices + "/" + next(d["id"] for d in rows if d["current"])
    assert requests.delete(target, timeout=5).status_code == 401
    assert b.delete(target, headers={"Origin": "https://evil.com"}, timeout=5).status_code == 403
    cookie = next(iter(a.cookies))
    with open_agent(server, additional_headers={"Cookie": f"{cookie.name}={cookie.value}"}) as ws:
        assert call(ws, "list") == []
        assert b.delete(target, timeout=5).ok
        with pytest.raises(ConnectionClosed):
            ws.recv(timeout=5)
    assert b.delete(target, timeout=5).status_code == 404
    assert a.get(devices, timeout=5).status_code == 401
    assert not a.get(url + "status", timeout=5).json()["authenticated"]
    assert len(b.get(devices, timeout=5).json()) == 1
    token = b.post(url + "token", timeout=5).json()["token"]
    assert b.delete(devices, timeout=5).ok
    assert not b.cookies
    assert requests.post(url + "auth", data=token, timeout=5).status_code == 401
    assert requests.get(devices, headers=key, timeout=5).json() == []
    assert not list((tmp_path / "config" / "llama" / "devices").glob("*.json"))


def test_agent_network_bind(server, monkeypatch):
    monkeypatch.delenv("LLAMA_ARG_AGENT_KEY")
    server.server_host = "0.0.0.0"
    server.start()
    props = requests.get(server.make_url("/props", host="127.0.0.1"), timeout=5).json()
    assert props["agent_enabled"]
    assert requests.post(server.make_url("/agent/token", host="127.0.0.1"), timeout=5).status_code == 401
