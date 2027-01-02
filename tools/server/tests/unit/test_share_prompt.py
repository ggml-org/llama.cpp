import os
import tempfile
import threading
import time
import pytest
from utils import *

server = ServerPreset.tinyllama2()

TAG_WAIT = "__TEST_TAG_WAIT_DONOR_SLOT__"
TAG_COPY = "__TEST_TAG_SHARE_PROMPT__"

N_SAME = 256  # tokens shared by the prompts
N_OWN  = 40   # tokens of each prompt after the shared part


class LogReader:
    def __init__(self, path):
        self.path = path
        self.pos = 0
    def drain(self):
        with open(self.path, errors="replace") as f:
            f.seek(self.pos)
            content = f.read()
            self.pos = f.tell()
        return content
    def wait_for_tag(self, tag, count=1, timeout=10):
        deadline = time.time() + timeout
        content = ""
        while True:
            content += self.drain()
            if content.count(tag) >= count:
                return content
            if time.time() >= deadline:
                raise AssertionError(f"timed out waiting for {count} x {tag!r} in {self.path}")
            time.sleep(0.01)


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_gpu_layer = 0
    server.no_op_offload = True
    server.n_slots = 3
    server.n_ctx = 2048
    server.n_predict = 8
    server.temperature = 0.0
    server.kv_unified = True
    server.debug = True
    server.share_console = True
    fd, server.log_path = tempfile.mkstemp(suffix='.log')
    os.close(fd)
    yield


# the model has 512 tokens, the first n_same tokens do not depend on the seed
def make_prompt(seed: int, n_same: int = N_SAME, n_own: int = N_OWN, same_seed: int = 7):
    same = [10 + (i * same_seed) % 200 for i in range(n_same)]
    own  = [300 + (i * seed + seed) % 200 for i in range(n_own)]
    return same + own


# the prompts of one request are all given to the slots before the first batch, so the order is fixed
def completions(prompts, **kwargs):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompts,
        "cache_prompt": True,
        **kwargs,
    })
    assert res.status_code == 200
    return res.body


def completion(prompt, **kwargs):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "cache_prompt": True,
        **kwargs,
    })
    assert res.status_code == 200
    return res.body


# the answer without any cache
def reference(prompt):
    return completion(prompt, cache_prompt=False)["content"]


def test_share_prompt():
    global server
    server.start()
    log = LogReader(server.log_path)

    # the first prompt is processed, the 2 others wait for it and copy the shared part
    prompts = [make_prompt(3), make_prompt(5), make_prompt(7)]
    res = completions(prompts)

    content = log.wait_for_tag(TAG_COPY, count=2)
    assert "prompt sharing between slots is enabled" in content
    assert content.count(TAG_WAIT) == 2
    assert content.count(TAG_COPY) == 2

    assert res[0]["timings"]["cache_n"] == 0
    for i in range(1, 3):
        assert res[i]["timings"]["cache_n"] == N_SAME
        assert res[i]["timings"]["prompt_n"] == N_OWN

    # the copied state gives the same answers
    for i in range(3):
        assert res[i]["content"] == reference(prompts[i])

    # a prompt that is the start of another one, and the same prompt 2 times
    # the shared part is new, so that the slots have nothing of it
    prompt = make_prompt(9, same_seed=11)
    prompts = [prompt, prompt[:N_SAME + 10], prompt]
    res = completions(prompts)

    content = log.wait_for_tag(TAG_COPY, count=2)
    assert content.count(TAG_COPY) == 2
    for i in range(3):
        assert res[i]["content"] == reference(prompts[i])


def test_share_checkpoint():
    global server
    log_path = server.log_path
    server = ServerPreset.small_test()
    server.log_path = log_path
    server.debug = True
    server.kv_unified = True
    server.no_mmproj = True
    server.n_ubatch = 128
    server.temperature = 0.0
    server.start()

    prompt = make_prompt(3, n_same=400)
    branch = make_prompt(5, n_same=400)
    stream = server.make_stream_request("POST", "/completion", data={
        "prompt": prompt, "id_slot": 0, "stream": True, "cache_prompt": True,
        "n_predict": 128, "ignore_eos": True,
    })
    try:
        next(stream)
        res = completion(branch, id_slot=1, n_predict=8, return_tokens=True)
    finally:
        stream.close()

    LogReader(server.log_path).wait_for_tag(TAG_COPY)
    assert res["timings"]["cache_n"] == len(prompt) - server.n_ubatch - 4
    ref = completion(branch, id_slot=1, n_predict=8, return_tokens=True, cache_prompt=False)
    assert res["tokens"] == ref["tokens"]


def test_no_share():
    global server
    server.start()
    log = LogReader(server.log_path)

    # the shared part is too short
    prompts = [make_prompt(3, n_same=N_SAME - 1), make_prompt(5, n_same=N_SAME - 1)]
    res = completions(prompts)
    assert res[1]["timings"]["cache_n"] == 0

    # the prompts are not cached
    completions([make_prompt(7), make_prompt(9)], cache_prompt=False)

    server.stop()
    content = log.drain()
    assert TAG_WAIT not in content
    assert TAG_COPY not in content


def test_donor_released_before_copy():
    server.n_batch = 512
    server.n_ubatch = 512
    server.start()
    log = LogReader(server.log_path)
    prompts = [make_prompt(3), make_prompt(5)]
    res = completions(prompts, n_predict=1, return_tokens=True)

    assert res[1]["timings"]["cache_n"] == 0
    ref = completion(prompts[1], n_predict=1, return_tokens=True, cache_prompt=False)
    assert res[1]["tokens"] == ref["tokens"]

    server.stop()
    content = log.drain()
    assert TAG_WAIT in content
    assert TAG_COPY not in content


def test_waiting_slots_do_not_deadlock():
    server.start()

    shared = make_prompt(3, n_same=400, n_own=0)
    prompt_p = shared + make_prompt(5, n_same=0, n_own=80)
    prompt_c = shared + make_prompt(7, n_same=0, n_own=80)

    # Keep slot 1 busy while slots 0 and 2 queue requests with different prefixes.
    stream = server.make_stream_request("POST", "/completion", data={
        "prompt": prompt_p, "id_slot": 1, "stream": True, "cache_prompt": True,
        "n_predict": 128, "ignore_eos": True,
    })
    threads = []
    try:
        next(stream)
        completion(prompt_c, id_slot=0, n_predict=1)

        results = {}
        errors = {}

        def request(name, prompt, slot):
            try:
                results[name] = completion(prompt, id_slot=slot, n_predict=2)
            except Exception as exc:
                errors[name] = exc

        threads = [
            threading.Thread(target=request, args=("first", prompt_p, 0), daemon=True),
            threading.Thread(target=request, args=("second", prompt_c, 2), daemon=True),
        ]
        for thread in threads:
            thread.start()
            time.sleep(0.05)
        for thread in threads:
            thread.join(timeout=10)

        assert not errors
        assert all(not thread.is_alive() for thread in threads)
        assert set(results) == {"first", "second"}
    finally:
        stream.close()
        for thread in threads:
            thread.join(timeout=1)
        server.stop()


def test_cache_reuse_after_copy():
    global server
    server.no_cache_idle_slots = True  # the idle slots keep their cells
    server.server_slots = True
    server.start()
    log = LogReader(server.log_path)

    # slot 0 has the first prompt, slot 1 copies the shared part
    prompts = [make_prompt(3), make_prompt(5)]
    res = completions(prompts)
    log.wait_for_tag(TAG_COPY)

    # the same prompt without its first tokens: the cells could be shifted, but they belong to slot 0 too
    prompt_c = prompts[1][50:]
    res_c = completion(prompt_c, id_slot=1, n_cache_reuse=16)
    log.wait_for_tag("cache reuse is not supported for a prompt shared with another slot")
    assert res_c["content"] == reference(prompt_c)

    # slot 0 still has its prompt intact
    res_a = completion(prompts[0], id_slot=0)
    assert res_a["timings"]["cache_n"] == N_SAME + N_OWN - 1
    assert res_a["content"] == res[0]["content"]


@pytest.mark.parametrize("kv_unified,ctx_shift,env,reason", [
    (False, False, {}, "it needs --kv-unified"),
    (True,  True,  {}, "not compatible with --context-shift"),
    (True,  False, {"LLAMA_KV_ROWS_DISABLE": "1"}, "the model does not use KV rows"),
    (True,  False, {"LLAMA_ARG_FLASH_ATTN": "off"}, "the model does not use KV rows"),
])
def test_disabled(kv_unified: bool, ctx_shift: bool, env: dict, reason: str, monkeypatch):
    global server
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    server.kv_unified = kv_unified
    server.enable_ctx_shift = ctx_shift
    server.start()
    log = LogReader(server.log_path)

    prompts = [make_prompt(3), make_prompt(5)]
    res = completions(prompts)

    assert res[1]["timings"]["cache_n"] == 0
    assert res[1]["content"] == reference(prompts[1])

    server.stop()
    content = log.drain()
    assert f"prompt sharing between slots is disabled: {reason}" in content
    assert TAG_WAIT not in content
    assert TAG_COPY not in content
