import base64
import json
import os
import re
import shutil
import subprocess
import sys
import time

import pytest
import requests
from utils import *

pytestmark = pytest.mark.reuse_server

server: ServerProcess

# project root, used as the search directory for grep_search/file_glob_search
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))

# marker for the grep_search test to find in this file
GREP_MARKER = "llama_cpp_test_tools_builtin_marker_grep_search"

# image the container runtime tests run their shell in
CONTAINER_IMAGE = "busybox"

COMMAND_LEAVING_A_PROCESS = "start /b ping -n 30 127.0.0.1 & echo started" if os.name == "nt" else "sleep 30 & echo started"
COMMAND_OUTLIVING_THE_TIMEOUT = "ping -n 30 127.0.0.1 & echo done" if os.name == "nt" else "sleep 30; echo done"
COMMAND_RUNNING_UNTIL_STOPPED = "ping -n 30 127.0.0.1 > nul" if os.name == "nt" else "sleep 30"
COMMAND_ENDING_AFTER_3_SECONDS = "echo hello & ping -n 4 127.0.0.1 > nul & echo bye" if os.name == "nt" else "echo hello; sleep 3; echo bye"

BACKGROUND_CONV_ID = "conv-background"


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.router()
    server.server_tools = "all"


def call_tool(name: str, params: dict, headers: dict | None = None) -> dict:
    res = server.make_request("POST", "/tools", data={"tool": name, "params": params}, headers=headers)
    assert res.status_code == 200, res.body
    assert "error" not in res.body, res.body
    return res.body


def call_tool_expect_error(name: str, params: dict) -> str:
    res = server.make_request("POST", "/tools", data={"tool": name, "params": params})
    assert res.status_code == 200, res.body
    assert "error" in res.body, res.body
    return res.body["error"]


def test_tools_builtin_grep_search():
    global server
    server.start()

    res = call_tool("grep_search", {
        "path": PROJECT_ROOT,
        "pattern": GREP_MARKER,
        "include": "test_tools_builtin.py",  # bare pattern -> matches basename at any depth
    })
    text = res["plain_text_response"]
    assert "test_tools_builtin.py" in text
    assert GREP_MARKER in text
    assert "Total matches: 1" in text


def _grep_matches(text: str) -> list[tuple[str, int, str]]:
    matches = []
    for line in text.splitlines():
        match = re.match(r"^(.*):(\d+):(match-\d+)$", line)
        if match:
            path, line_number, identity = match.groups()
            matches.append((path, int(line_number), identity))
    return matches


def test_tools_builtin_grep_search_pagination(tmp_path):
    global server
    server.start()

    path = tmp_path / "matches.txt"
    expected = [f"match-{i:03d}" for i in range(231)]
    path.write_text("\n".join(expected) + "\n")
    params = {"path": str(path), "pattern": "match-", "return_line_numbers": True}

    pages = []
    next_offset = 0
    for page_index, expected_size in enumerate([100, 100, 31]):
        page_params = params if not pages else {**params, "offset": next_offset}
        text = call_tool("grep_search", page_params)["plain_text_response"]
        matches = _grep_matches(text)
        pages.append(matches)
        assert len(matches) == expected_size
        assert f"\n---\nTotal matches: {expected_size}\n" in text

        continuation = re.search(r"Continue with offset=(\d+) and the same search arguments\.", text)
        if page_index < 2:
            assert continuation is not None
            next_offset = int(continuation.group(1))
            assert next_offset == (page_index + 1) * 100
        else:
            assert continuation is None

    assert [identity for page in pages for _, _, identity in page] == expected


def test_tools_builtin_grep_search_exact_page_has_no_continuation(tmp_path):
    global server
    server.start()

    path = tmp_path / "matches.txt"
    path.write_text("".join(f"match-{i:03d}\n" for i in range(100)) + "unrelated\n")
    res = call_tool("grep_search", {"path": str(path), "pattern": "match-", "return_line_numbers": True})
    text = res["plain_text_response"]

    assert len(_grep_matches(text)) == 100
    assert "Total matches: 100" in text
    assert "Continue with offset=" not in text
    assert "matches limit reached" not in text


def test_tools_builtin_grep_search_page_order_with_context(tmp_path):
    global server
    server.start()

    (tmp_path / "z.txt").write_text("".join(f"match-{i:03d}\n" for i in range(50)))
    (tmp_path / "a.txt").write_text("".join(f"match-{i:03d}\n" for i in range(50, 120)))
    params = {"path": str(tmp_path), "pattern": "match-", "context_lines": 1}

    first = call_tool("grep_search", {**params, "offset": 0})["plain_text_response"]
    second = call_tool("grep_search", {**params, "offset": 100})["plain_text_response"]
    past_end = [call_tool("grep_search", {**params, "offset": offset})["plain_text_response"] for offset in (121, 1 << 32)]

    expected = [("a.txt", line, f"match-{line + 49:03d}") for line in range(1, 71)]
    expected += [("z.txt", line, f"match-{line - 1:03d}") for line in range(1, 51)]
    assert _grep_matches(first) == expected[:100]
    assert _grep_matches(second) == expected[100:]
    assert "Continue with offset=100 and the same search arguments." in first
    assert "Continue with offset=" not in second
    for text in past_end:
        assert _grep_matches(text) == []
        assert "Total matches: 0" in text
        assert "Continue with offset=" not in text


def test_tools_builtin_read_file(tmp_path):
    global server
    server.start()

    # a file of its own keeps the test below the read limit, unlike this file which grows with every test
    path = str(tmp_path / "read.txt")
    with open(path, "w", newline="\n") as f:
        f.write("line1\nline2\nline3\n")
    res = call_tool("read_file", {"path": path})
    assert res["plain_text_response"] == "line1\nline2\nline3\n"


def test_tools_builtin_write_then_edit_file(tmp_path):
    global server
    server.start()

    log_path = str(tmp_path / "test.log")
    try:
        write_res = call_tool("write_file", {"path": log_path, "content": "line1\nline2\nline3\n"})
        assert write_res["result"] == "file written successfully"

        read_before = call_tool("read_file", {"path": log_path})
        assert read_before["plain_text_response"] == "line1\nline2\nline3\n"

        edit_res = call_tool("edit_file", {
            "path": log_path,
            "edits": [
                {"old_text": "line2", "new_text": "line2-edited"},
                {"old_text": "line3\n", "new_text": "line3\nline4\n"},
            ],
        })
        assert edit_res["result"] == "file edited successfully"
        assert edit_res["edits_applied"] == 2

        read_after = call_tool("read_file", {"path": log_path})
        assert read_after["plain_text_response"] == "line1\nline2-edited\nline3\nline4\n"
    finally:
        if os.path.exists(log_path):
            os.remove(log_path)


def test_tools_builtin_edit_file_rejects_non_unique_old_text(tmp_path):
    global server
    server.start()

    log_path = str(tmp_path / "test.log")
    try:
        call_tool("write_file", {"path": log_path, "content": "dup\ndup\n"})
        err = call_tool_expect_error("edit_file", {
            "path": log_path,
            "edits": [{"old_text": "dup", "new_text": "changed"}],
        })
        assert "unique" in err
    finally:
        if os.path.exists(log_path):
            os.remove(log_path)


def test_tools_builtin_exec_shell_command_asks_for_a_description():
    global server
    server.start()

    res = server.make_request("GET", "/tools")
    assert res.status_code == 200, res.body
    tool = next(t for t in res.body if t["tool"] == "exec_shell_command")
    params = tool["definition"]["function"]["parameters"]
    # first, so a client can show it while the command still streams
    assert list(params["properties"])[0] == "description"
    assert "description" in params["required"]

    # the tool runs without it, as before
    res = call_tool("exec_shell_command", {"command": "echo hi"})
    assert "hi" in res["plain_text_response"]


def test_tools_builtin_exec_shell_command_stream():
    global server
    server.start()

    events = list(server.make_stream_request("POST", "/tools", data={
        "tool": "exec_shell_command",
        "params": {"command": "echo hello"},
        "stream": True,
    }))

    assert len(events) >= 2
    assert events[-1]["done"] is True
    assert not events[-1].get("error")
    chunks = "".join(e["chunk"] for e in events[:-1])
    assert "hello" in chunks
    assert "[exit code: 0]" in chunks


def test_tools_builtin_exec_shell_command_double_quotes():
    global server
    server.start()

    res = call_tool("exec_shell_command", {"command": f"\"{sys.executable}\" -c \"print('quoted arg')\""})
    assert "quoted arg" in res["plain_text_response"]
    assert "[exit code: 0]" in res["plain_text_response"]


def test_tools_builtin_exec_shell_command_returns_when_the_shell_exits():
    global server
    server.start()

    start = time.monotonic()
    res = call_tool("exec_shell_command", {"command": COMMAND_LEAVING_A_PROCESS, "timeout": 20})
    assert time.monotonic() - start < 10
    assert "started" in res["plain_text_response"]
    assert "[exit code: 0]" in res["plain_text_response"]


def test_tools_builtin_exec_shell_command_timeout_ends_the_command():
    global server
    server.start()

    start = time.monotonic()
    res = call_tool("exec_shell_command", {"command": COMMAND_OUTLIVING_THE_TIMEOUT, "timeout": 2})
    assert time.monotonic() - start < 10
    assert "[exit due to timed out]" in res["plain_text_response"]
    assert "done" not in res["plain_text_response"]


def call_tool_in_conversation(name: str, params: dict) -> dict:
    return call_tool(name, params, headers={"X-Conversation-Id": f"{BACKGROUND_CONV_ID}::some/model"})


def wait_task_exited(events) -> list:
    seen = []
    for line in events.iter_lines():
        if line.startswith(b"data: "):
            seen.append(json.loads(line[6:])["event"])
            if seen[-1] == "task_exited":
                break
    events.close()
    return seen


def test_tools_builtin_background_task_needs_a_conversation():
    global server
    server.start()

    err = call_tool_expect_error("exec_shell_command", {"command": "echo hello", "background": True})
    assert "X-Conversation-Id" in err


@pytest.mark.fresh_server
def test_tools_builtin_background_task_output_and_events():
    global server
    server.start()

    events = requests.get(server.make_url(f"/tools/tasks/events?conv_ids={BACKGROUND_CONV_ID}"), stream=True, timeout=30)
    res = call_tool_in_conversation("exec_shell_command", {"command": COMMAND_ENDING_AFTER_3_SECONDS, "background": True})
    assert "hello" in res["plain_text_response"]
    assert "moved to the background" in res["plain_text_response"]
    task_id = res["task_id"]

    seen = wait_task_exited(events)
    assert seen[0] == "snapshot"
    assert "task_started" in seen

    assert f"{task_id}: exited" in call_tool_in_conversation("background_task", {"action": "list"})["plain_text_response"]
    other = server.make_request("POST", "/tools", data={"tool": "background_task", "params": {"action": "output", "task_id": task_id}},
                                headers={"X-Conversation-Id": "conv-other"})
    assert "error" in other.body
    output = server.make_request("GET", f"/tools/tasks/output?conv_id={BACKGROUND_CONV_ID}&id={task_id}&from=0")
    assert "hello" in output.body["output"]
    assert "bye" in output.body["output"]


def test_tools_builtin_background_task_ending_early_returns_like_any_command():
    global server
    server.start()

    res = call_tool_in_conversation("exec_shell_command", {"command": "echo quick", "background": True})
    assert "quick" in res["plain_text_response"]
    assert "exit code: 0" in res["plain_text_response"]
    assert "task_id" not in res


@pytest.mark.fresh_server
def test_tools_builtin_background_task_has_no_timeout():
    global server
    server.start()

    events = requests.get(server.make_url(f"/tools/tasks/events?conv_ids={BACKGROUND_CONV_ID}"), stream=True, timeout=30)
    res = call_tool_in_conversation("exec_shell_command", {
        "command": COMMAND_ENDING_AFTER_3_SECONDS, "background": True, "background_after_seconds": 0, "timeout": 1,
    })
    task_id = res["task_id"]
    wait_task_exited(events)

    output = server.make_request("GET", f"/tools/tasks/output?conv_id={BACKGROUND_CONV_ID}&id={task_id}&from=0")
    assert "bye" in output.body["output"]
    assert output.body["exit_code"] == 0
    assert "timed_out" not in output.body


def test_tools_builtin_background_task_stop():
    global server
    server.start()

    res = call_tool_in_conversation("exec_shell_command", {"command": COMMAND_RUNNING_UNTIL_STOPPED, "background": True})
    assert "moved to the background" in res["plain_text_response"]

    start = time.monotonic()
    stopped = server.make_request("DELETE", f"/tools/tasks?conv_id={BACKGROUND_CONV_ID}&id={res['task_id']}")
    assert time.monotonic() - start < 10
    assert stopped.body["status"] == "stopped"


def test_tools_builtin_exec_moved_to_the_background_while_running():
    global server
    server.start()

    events = server.make_stream_request("POST", "/tools", data={
        "tool": "exec_shell_command",
        "params": {"command": COMMAND_RUNNING_UNTIL_STOPPED, "timeout": 20},
        "stream": True,
    }, headers={"X-Conversation-Id": BACKGROUND_CONV_ID})
    exec_id = next(events)["exec_id"]

    res = server.make_request("POST", "/tools/tasks", data={"conv_id": BACKGROUND_CONV_ID, "from_exec_id": exec_id})
    assert res.status_code == 200, res.body
    assert "moved to the background" in "".join(e.get("chunk", "") for e in events)

    stopped = server.make_request("DELETE", f"/tools/tasks?conv_id={BACKGROUND_CONV_ID}&id={exec_id}")
    assert stopped.body["status"] == "stopped"


@pytest.mark.fresh_server
def test_tools_builtin_exec_moved_to_the_background_loses_its_timeout():
    global server
    server.start()

    events = requests.get(server.make_url(f"/tools/tasks/events?conv_ids={BACKGROUND_CONV_ID}"), stream=True, timeout=30)
    call = server.make_stream_request("POST", "/tools", data={
        "tool": "exec_shell_command",
        "params": {"command": COMMAND_ENDING_AFTER_3_SECONDS, "timeout": 2},
        "stream": True,
    }, headers={"X-Conversation-Id": BACKGROUND_CONV_ID})
    exec_id = next(call)["exec_id"]

    res = server.make_request("POST", "/tools/tasks", data={"conv_id": BACKGROUND_CONV_ID, "from_exec_id": exec_id})
    assert res.status_code == 200, res.body
    wait_task_exited(events)

    output = server.make_request("GET", f"/tools/tasks/output?conv_id={BACKGROUND_CONV_ID}&id={exec_id}&from=0")
    assert "bye" in output.body["output"]
    assert "timed_out" not in output.body


def test_tools_builtin_cwd_header(tmp_path):
    global server
    server.start()

    headers = {"x-tool-cwd": str(tmp_path)}

    (tmp_path / "cwd.txt").write_text("cwd-content")
    res = call_tool("read_file", {"path": "cwd.txt"}, headers=headers)
    assert "cwd-content" in res["plain_text_response"]

    # exec_shell_command should also run with that directory as its working directory:
    # writing to a relative filename must land inside it
    marker_name = "llama_cpp_test_tools_builtin_cwd_marker.txt"
    call_tool("exec_shell_command", {"command": f"echo hello > {marker_name}"}, headers=headers)
    assert (tmp_path / marker_name).exists()


def _container_engine_unavailable_reason(engine: str) -> str | None:
    """None if `engine` can run the image these tests use, otherwise the reason it can't."""
    engine_bin = shutil.which(engine)
    if engine_bin is None:
        return f"{engine} is not installed"
    try:
        # a daemon that answers `info` still cannot run a linux image when it serves windows
        # containers, so probe the image itself, which also pulls it before the tests
        subprocess.run([engine_bin, "run", "--rm", CONTAINER_IMAGE, "true"], capture_output=True, timeout=60, check=True)
    except Exception as e:
        return f"{engine} cannot run {CONTAINER_IMAGE}: {e}"
    return None


@pytest.fixture(params=["docker", "podman"])
def container_engine(request):
    engine = request.param
    reason = _container_engine_unavailable_reason(engine)
    if reason is not None:
        pytest.skip(reason)  # ty: ignore[too-many-positional-arguments, invalid-argument-type]
    return engine


@pytest.fixture
def container_id(container_engine: str):
    proc = subprocess.run(
        [container_engine, "run", "-d", "--rm", CONTAINER_IMAGE, "sleep", "300"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        pytest.skip(f"failed to start {container_engine} container: {proc.stderr.strip()}")  # ty: ignore[too-many-positional-arguments, invalid-argument-type]

    cid = proc.stdout.strip()
    try:
        yield cid
    finally:
        subprocess.run([container_engine, "rm", "-f", cid], capture_output=True)


def test_tools_builtin_runtime_header(container_engine: str, container_id: str):
    global server
    server.start()

    headers = {"x-tool-runtime": f"{container_engine}-container:{container_id}", "x-tool-cwd": "/tmp"}

    write_res = call_tool("write_file", {"path": "test.log", "content": "hello container\n"}, headers=headers)
    assert write_res["result"] == "file written successfully"

    read_res = call_tool("read_file", {"path": "test.log"}, headers=headers)
    assert read_res["plain_text_response"] == "hello container\n"

    exec_res = call_tool("exec_shell_command", {"command": "cat test.log"}, headers=headers)
    assert "hello container" in exec_res["plain_text_response"]


@pytest.mark.skipif(os.name != "nt", reason="the console code page conversion only changes bytes on Windows")
def test_tools_builtin_runtime_reads_non_utf8_file(container_engine: str, container_id: str):
    global server
    server.start()

    headers = {"x-tool-runtime": f"{container_engine}-container:{container_id}"}
    payload = b"\x89PNG\r\n\x1a\n\x00\xff\x80abc"

    script = r"printf '\211PNG\r\n\032\n\000\377\200abc' > /tmp/raw.bin"
    subprocess.run([container_engine, "exec", container_id, "sh", "-c", script], check=True)
    proc = subprocess.run([container_engine, "exec", container_id, "cat", "/tmp/raw.bin"],
                          capture_output=True, check=True)
    assert proc.stdout == payload

    res = call_tool("read_file", {"path": "/tmp/raw.bin"}, headers={**headers, "x-resp-type": "base64"})
    assert base64.b64decode(res["base64"]) == payload


@pytest.mark.skipif(os.name != "nt", reason="the console code page conversion only changes bytes on Windows")
def test_tools_builtin_runtime_edits_non_utf8_file(container_engine: str, container_id: str):
    global server
    server.start()

    headers = {"x-tool-runtime": f"{container_engine}-container:{container_id}"}

    script = r"printf 'caf\351 r\351sum\351\nline two\n' > /tmp/cv.txt"
    subprocess.run([container_engine, "exec", container_id, "sh", "-c", script], check=True)

    res = call_tool("edit_file", {
        "path": "/tmp/cv.txt",
        "edits": [{"old_text": "line two", "new_text": "line 2"}],
    }, headers=headers)
    assert res["result"] == "file edited successfully"

    proc = subprocess.run([container_engine, "exec", container_id, "cat", "/tmp/cv.txt"],
                          capture_output=True, check=True)
    assert proc.stdout == b"caf\xe9 r\xe9sum\xe9\nline 2\n"


@pytest.mark.fresh_server
def test_tools_builtin_runtime_header_refused_with_configured_runtime(container_engine: str, container_id: str):
    global server
    server.server_tools_runtime = f"{container_engine}-container:{container_id}"
    server.start()

    res = call_tool("exec_shell_command", {"command": "echo sandboxed"})
    assert "sandboxed" in res["plain_text_response"]

    for runtime in ["ssh:user@internal-host", f"{container_engine}-container:other", server.server_tools_runtime]:
        res = server.make_request("POST", "/tools",
                                  data={"tool": "exec_shell_command", "params": {"command": "echo hi"}},
                                  headers={"x-tool-runtime": runtime})
        assert res.status_code == 403, res.body


def test_tools_builtin_runtime_header_unknown_scheme():
    global server
    server.start()

    # an unknown runtime must fail, never silently fall back to running on the host
    res = server.make_request("POST", "/tools",
                              data={"tool": "exec_shell_command", "params": {"command": "echo hi"}},
                              headers={"x-tool-runtime": "fake:does-not-exist"})
    assert res.status_code == 500, res.body
    assert "unknown tool runtime" in str(res.body)


def test_tools_builtin_runtime_header_rejects_ssh_option_injection():
    global server
    server.start()

    # ssh reads options from its argv, so a target starting with '-' must be rejected
    res = server.make_request("POST", "/tools",
                              data={"tool": "exec_shell_command", "params": {"command": "echo hi"}},
                              headers={"x-tool-runtime": "ssh:-oProxyCommand=touch /tmp/pwned"})
    assert res.status_code == 500, res.body
    assert "invalid ssh target" in str(res.body)


@pytest.mark.parametrize("engine", ["docker", "podman"])
def test_tools_builtin_runtime_header_rejects_container_option_injection(engine: str):
    global server
    server.start()

    # the container id lands on the `<engine> exec` command line, so an id that looks
    # like an option must be rejected
    res = server.make_request("POST", "/tools",
                              data={"tool": "exec_shell_command", "params": {"command": "echo hi"}},
                              headers={"x-tool-runtime": f"{engine}-container:--privileged"})
    assert res.status_code == 500, res.body
    assert "invalid container id" in str(res.body)


@pytest.mark.fresh_server
def test_tools_builtin_docker_runtime_cleans_up_spawned_container():
    # docker-only: this reads the container hostname to get the spawned id, which only docker
    # sets to the short id. podman is covered by the attach path above
    reason = _container_engine_unavailable_reason("docker")
    if reason is not None:
        pytest.skip(reason)  # ty: ignore[too-many-positional-arguments, invalid-argument-type]

    global server
    server.server_tools_runtime = f"docker:{CONTAINER_IMAGE}"
    server.start()

    # exec_shell_command runs inside the container spawned for --tools-runtime; docker sets
    # the container's hostname to its own short id, so this also tells us which one to check
    res = call_tool("exec_shell_command", {"command": "hostname"})
    container_id = res["plain_text_response"].splitlines()[0].strip()
    assert len(container_id) >= 8, res

    running = subprocess.run(
        ["docker", "inspect", "-f", "{{.State.Running}}", container_id],
        capture_output=True, text=True,
    )
    assert running.returncode == 0 and running.stdout.strip() == "true", running.stderr

    server.stop()

    # a clean server shutdown must stop and remove the container it spawned (it runs with --rm),
    # not leave it behind as an abandoned child
    leftover = subprocess.run(["docker", "inspect", container_id], capture_output=True, text=True)
    assert leftover.returncode != 0, f"container {container_id} was not cleaned up after server exit"


def test_tools_builtin_edit_file_rejects_overlapping_edits(tmp_path):
    global server
    server.start()

    log_path = str(tmp_path / "test.log")
    try:
        call_tool("write_file", {"path": log_path, "content": "line1\nline2\n"})
        err = call_tool_expect_error("edit_file", {
            "path": log_path,
            "edits": [
                {"old_text": "line1\nline2", "new_text": "a"},
                {"old_text": "line2", "new_text": "b"},
            ],
        })
        assert "overlap" in err
    finally:
        if os.path.exists(log_path):
            os.remove(log_path)


def test_tools_builtin_file_glob_search_type_dir(tmp_path):
    global server
    server.start()

    (tmp_path / "project-alpha" / "src").mkdir(parents=True)
    (tmp_path / "project-alpha" / "README.md").write_text("alpha")
    (tmp_path / "project-alpha" / "src" / "main.cpp").write_text("int main() {}")
    (tmp_path / "project-beta").mkdir()
    (tmp_path / "project-beta" / "notes.txt").write_text("beta")

    res = call_tool("file_glob_search", {"path": str(tmp_path), "type": "dir"})
    text = res["plain_text_response"]
    assert "project-alpha/" in text
    assert "project-beta/" in text
    assert "project-alpha/src/" in text
    assert "README.md" not in text
    types = {e["path"]: e["type"] for e in res["entries"]}
    assert types["project-alpha"] == "dir"
    assert types["project-alpha/src"] == "dir"

    res_all = call_tool("file_glob_search", {"path": str(tmp_path), "type": "all", "include": "*proj*"})
    paths = [e["path"] for e in res_all["entries"]]
    assert "project-alpha" in paths
    assert "project-beta" in paths


def test_tools_builtin_file_glob_search_max_depth_and_limit(tmp_path):
    global server
    server.start()

    (tmp_path / "a" / "b" / "c").mkdir(parents=True)
    (tmp_path / "top.txt").write_text("top")
    (tmp_path / "a" / "mid.txt").write_text("mid")
    (tmp_path / "a" / "b" / "deep.txt").write_text("deep")

    res = call_tool("file_glob_search", {"path": str(tmp_path), "max_depth": 1})
    assert "top.txt" in res["plain_text_response"]
    assert "mid.txt" not in res["plain_text_response"]

    res = call_tool("file_glob_search", {"path": str(tmp_path), "max_depth": 2})
    assert "mid.txt" in res["plain_text_response"]
    assert "deep.txt" not in res["plain_text_response"]

    res = call_tool("file_glob_search", {"path": str(tmp_path), "limit": 1})
    assert len(res["entries"]) == 1
    assert "Total matches: 3" in res["plain_text_response"]


def test_tools_builtin_file_glob_search_junk_dirs(tmp_path):
    global server
    server.start()

    (tmp_path / "build" / "nested").mkdir(parents=True)
    (tmp_path / "build" / "artifact.txt").write_text("built")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.cpp").write_text("int main() {}")

    # a junk directory stays selectable as a working directory
    res = call_tool("file_glob_search", {"path": str(tmp_path), "type": "dir", "max_depth": 1})
    assert "build" in [e["path"] for e in res["entries"]]

    # but it is never walked, so nothing inside it shows up
    res = call_tool("file_glob_search", {"path": str(tmp_path), "type": "all"})
    paths = [e["path"] for e in res["entries"]]
    assert "src/main.cpp" in paths
    assert "build/artifact.txt" not in paths
    assert "build/nested" not in paths


def test_tools_builtin_file_glob_search_rejects_invalid_type(tmp_path):
    global server
    server.start()

    err = call_tool_expect_error("file_glob_search", {"path": str(tmp_path), "type": "bogus"})
    assert "invalid type" in err


def test_tools_builtin_cwd_header_overrides_model_param(tmp_path):
    global server
    server.start()

    workdir = tmp_path / "workdir"
    workdir.mkdir()
    (workdir / "marker.txt").write_text("marker")

    # a model-provided "cwd" in the params is overridden by the x-tool-cwd header
    res = call_tool("read_file", {"path": "marker.txt", "cwd": "/definitely/not/a/real/path"},
                    headers={"x-tool-cwd": str(workdir)})
    assert "marker" in res["plain_text_response"]


def test_tools_builtin_cwd_relative_paths(tmp_path):
    global server
    server.start()

    workdir = tmp_path / "workdir"
    workdir.mkdir()
    (workdir / "rel.txt").write_text("relative-content")

    headers = {"x-tool-cwd": str(workdir)}

    # relative paths in file tools resolve against the header cwd
    res = call_tool("read_file", {"path": "rel.txt"}, headers=headers)
    assert "relative-content" in res["plain_text_response"]

    res = call_tool("write_file", {"path": "sub/out.txt", "content": "written"}, headers=headers)
    assert (workdir / "sub" / "out.txt").read_text() == "written"

    res = call_tool("file_glob_search", {"path": ".", "include": "*.txt"}, headers=headers)
    assert "rel.txt" in res["plain_text_response"]

    # absolute paths are unaffected by the cwd
    other = tmp_path / "other"
    other.mkdir()
    (other / "abs.txt").write_text("absolute-content")
    res = call_tool("read_file", {"path": str(other / "abs.txt")}, headers=headers)
    assert "absolute-content" in res["plain_text_response"]
