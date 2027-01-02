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
    server.cache_idle_slots = True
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
    server.cache_idle_slots = True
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


# with a unified KV cache, idle slots are not cached by default or with --no-cache-idle-slots
@pytest.mark.parametrize("cache_idle_slots", [None, False])
def test_disabled_with_flag(cache_idle_slots):
    global server
    server.cache_idle_slots = cache_idle_slots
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


# one-token completion on a slot, returns the number of prompt tokens reused from the cache
def cache_n(prompt, id_slot):
    res = server.make_request("POST", "/completion", data={"prompt": prompt, "id_slot": id_slot, "n_predict": 1})
    assert res.status_code == 200
    return res.body["timings"]["cache_n"]


# an idle slot is saved to the prompt cache, if there is one, before a purge frees its cells
@pytest.mark.parametrize("cache_ram", [100, 0])
def test_purge_saves_idle_slot(cache_ram):
    global server
    server.cache_idle_slots = False  # idle slots keep their cells
    server.cache_ram = cache_ram
    server.start()
    log = LogReader(server.log_path)

    cache_n([100] * 300, 0)

    # 300 more tokens do not fit next to slot 0, so it is purged
    cache_n([200] * 300, 1)
    log.wait_for_tag("purging slot 0")

    # with a prompt cache, the purged prompt is restored instead of recomputed
    n = cache_n([100] * 310, 1)
    assert n >= 300 if cache_ram else n == 0


# with --no-cache-idle-slots, a restore that does not fit frees idle slots, each saved first, and is retried
def test_restore_retry_frees_idle_slots():
    global server
    server.cache_idle_slots = False
    server.start()

    cache_n([100] * 300, 0)  # A on slot 0
    cache_n([300] * 100, 0)  # C takes slot 0, A is saved to the prompt cache
    cache_n([200] * 300, 1)  # B stays idle on slot 1

    # A does not fit next to B, so slot 1 is saved and freed before the restore is retried
    assert cache_n([100] * 310, 0) >= 300
