import os
import tempfile
import time
import pytest
from utils import *

server = ServerPreset.tinyllama2()

class LogReader:
    def __init__(self, path):
        self.path = path
        self.pos = 0
    def drain(self):
        with open(self.path) as f:
            f.seek(self.pos)
            content = f.read()
            self.pos = f.tell()
        return content
    def wait_for_tag(self, tag, timeout=10):
        deadline = time.time() + timeout
        content = ""
        while True:
            content += self.drain()
            if tag in content:
                return content
            if time.time() >= deadline:
                raise AssertionError(f"timed out waiting for {tag!r} in {self.path}")
            time.sleep(0.01)

@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 2
    server.n_predict = 4
    server.temperature = 0.0
    server.server_slots = True
    server.cache_ram = 100
    server.kv_unified = True
    server.debug = True
    fd, server.log_path = tempfile.mkstemp(suffix='.log')
    os.close(fd)
    yield


LONG_PROMPT = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
    "He met many creatures along the way including dragons and fairies "
    "and wizards who helped him on his noble quest to save the kingdom."
)


# idle slot cleared on launch should restore from cache-ram
def test_clear_and_restore():
    global server
    server.start()
    log = LogReader(server.log_path)

    # verify feature is enabled
    log.wait_for_tag("__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__")

    res = server.make_request("POST", "/completion", data={
        "prompt": LONG_PROMPT,
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    original_prompt_n = res.body["timings"]["prompt_n"]

    # Slot 0 is the only slot with KV — should NOT be cleared
    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    assert res.body[0].get("n_prompt_tokens", 0) > 0
    assert res.body[1].get("n_prompt_tokens", 0) == 0

    # Launching slot 1 clears idle slot 0
    res = server.make_request("POST", "/completion", data={
        "prompt": "The quick brown fox",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    log.wait_for_tag("__TEST_TAG_CACHE_IDLE_SLOT__")
    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    assert res.body[0].get("n_prompt_tokens", 0) == 0
    assert res.body[1].get("n_prompt_tokens", 0) > 0

    # Re-send same prompt — should restore from cache-ram
    res = server.make_request("POST", "/completion", data={
        "prompt": LONG_PROMPT,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] > 0
    assert res.body["timings"]["prompt_n"] < original_prompt_n

    # Follow-up — slot 0 kept its KV, no clearing needed
    res = server.make_request("POST", "/completion", data={
        "prompt": LONG_PROMPT + " The knight finally reached the castle gates.",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    assert res.body[0].get("n_prompt_tokens", 0) > 0
    assert res.body[1].get("n_prompt_tokens", 0) == 0


@pytest.mark.parametrize("n_slots,n_ctx,cache_ram,n_tokens_a,n_tokens_b", [
    (2, 512, 100, 350, 300),
    (3, 512, 100, 350, 300),
    # Both prompts fit in KV, but their states do not fit together in RAM.
    (2, 2048, 1, 1200, 700),
])
def test_restore_under_cache_pressure(n_slots, n_ctx, cache_ram, n_tokens_a, n_tokens_b):
    global server
    server.n_slots = n_slots
    server.n_ctx = n_ctx
    server.cache_ram = cache_ram
    server.override_kv = f"llama.context_length=int:{n_ctx}"
    server.start()

    res = server.make_request("POST", "/tokenize", data={"content": "Hello world"})
    assert res.status_code == 200
    tokens = res.body["tokens"]
    prompt_a = [tokens[0]] * n_tokens_a
    prompt_b = [tokens[-1]] * n_tokens_b

    for prompt, n_cached in [
        (prompt_a, 0),
        (prompt_a + [tokens[0]] * 10, n_tokens_a),
        (prompt_b, 0),
        (prompt_a + [tokens[0]] * 20, n_tokens_a + 10),
        (prompt_b + [tokens[-1]] * 10, n_tokens_b),
        (prompt_a + [tokens[0]] * 30, n_tokens_a + 20),
    ]:
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt,
            "n_predict": 1,
            "cache_prompt": True,
        })
        assert res.status_code == 200
        assert res.body["timings"]["cache_n"] >= n_cached
        assert res.body["timings"]["prompt_n"] <= len(prompt) - n_cached


# two requests arrive together: the first takes the slot of a long prompt, the second continues that prompt in another slot
# the restore must work although the first slot did not start yet
@pytest.mark.parametrize("selected_by", ["LCP similarity", "LRU"])
def test_restore_while_slot_is_taken_over(selected_by: str, monkeypatch):
    global server
    monkeypatch.setenv("LLAMA_KV_ROWS_DISABLE", "1")  # no prompt sharing between slots, as with a sliding window
    server.start()
    log = LogReader(server.log_path)

    res = server.make_request("POST", "/tokenize", data={"content": "Hello world"})
    assert res.status_code == 200
    tokens = res.body["tokens"]
    prompt_long = [tokens[0]] * 350

    def complete(prompts, n_predict):
        # the tasks are queued at once, so all slots are assigned before one of them is processed
        res = server.make_request("POST", "/completion", data={
            "prompt": prompts,
            "n_predict": n_predict,
            "ignore_eos": True,
            "cache_prompt": True,
        })
        assert res.status_code == 200
        return res.body

    if selected_by == "LRU":
        # the slot of prompt_long is released first, so it is the least recently used one
        complete([prompt_long, [tokens[-1]] * 60], 1)
        prompt_short = [tokens[-1]] + [tokens[0]] * 40
    else:
        complete(prompt_long, 1)
        prompt_short = [tokens[0]] * 10 + [tokens[-1]] * 40
    log.drain()

    res = complete([prompt_short, prompt_long + [tokens[0]] * 10], 1)
    content = log.drain()
    assert f"selected slot by {selected_by}" in content
    assert "retrying prompt restore" in content
    assert res[1]["timings"]["cache_n"] >= len(prompt_long)
    assert res[1]["timings"]["prompt_n"] <= 10


def test_disabled_with_flag():
    global server
    server.no_cache_idle_slots = True
    server.start()

    res = server.make_request("POST", "/completion", data={
        "prompt": LONG_PROMPT,
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    # Request on different slot — should NOT trigger clearing
    res = server.make_request("POST", "/completion", data={
        "prompt": "The quick brown fox",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    assert res.body[0].get("n_prompt_tokens", 0) > 0
    assert res.body[1].get("n_prompt_tokens", 0) > 0

    server.stop()
    with open(server.log_path) as f:
        log = f.read()
    assert "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__" not in log
    assert "__TEST_TAG_CACHE_IDLE_SLOT__" not in log
