import json
import sys
from pathlib import Path

import pytest
import requests
from websockets.exceptions import InvalidStatus
from websockets.sync.client import connect

from utils import ServerPreset


@pytest.fixture
def server(tmp_path):
    srv = ServerPreset.router()
    srv.config_dir = str(tmp_path)
    srv.no_ui = True
    yield srv
    srv.stop()


def open_agent(server, **kwargs):
    url = server.make_url("/agent/ws").replace("http://", "ws://", 1)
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
        sid = call(a, "create", system="hello")["id"]
        update = json.loads(b.recv(timeout=5))
        assert update["method"] == "session.updated" and update["params"]["id"] == sid
        assert {t["definition"]["function"]["name"] for t in call(a, "tools", session=sid)} == {
            "read_file", "file_glob_search", "grep_search", "exec_shell_command",
            "background_task", "write_file", "edit_file", "get_info", "get_datetime", "search_chat",
        }
        call(b, "subscribe", session=sid)
        msg = json.loads(b.recv(timeout=5))["params"]
        assert msg["type"] == "message" and msg["data"]["message"]["content"] == "hello"
        assert json.loads(b.recv(timeout=5))["params"]["type"] == "snapshot"
    with open_agent(server) as c:
        assert call(c, "list")[0]["id"] == sid


def test_agent_no_tools(server):
    server.server_tools = "none"
    server.start()
    with open_agent(server) as ws:
        sid = call(ws, "create")["id"]
        assert call(ws, "tools", session=sid) == []


def test_agent_tools(server):
    server.server_agent = True
    server.server_tools = "read_file"
    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "mcp_echo_server.py"
    server.mcp_servers_json = json.dumps({"mcpServers": {"demo": {"command": sys.executable, "args": [str(fixture)]}}})
    server.start()
    with open_agent(server) as ws:
        sid = call(ws, "create")["id"]
        tools = call(ws, "tools", session=sid)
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
    with pytest.raises(InvalidStatus) as exc:
        open_agent(server)
    assert exc.value.response.status_code == 401
    with open_agent(server, additional_headers={"Authorization": "Bearer test-key"}) as ws:
        assert call(ws, "list") == []


def test_agent_network_bind(server):
    server.server_host = "0.0.0.0"
    server.start()
    props = requests.get(server.make_url("/props", host="127.0.0.1"), timeout=5).json()
    assert not props["agent_enabled"]
