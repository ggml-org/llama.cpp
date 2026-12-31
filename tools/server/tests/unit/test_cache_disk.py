import glob
import os
import shutil
import tempfile

import pytest
from utils import *

server = ServerPreset.tinyllama2()

cache_dir: str = ""

TAG_DISK_LOAD = "__TEST_TAG_PROMPT_CACHE_DISK_LOAD__"

# the token ids fit the small vocab of the test model
PROMPT_A = [10 + i for i in range(200)]
PROMPT_B = [300 + i for i in range(200)]


def read_log() -> str:
    with open(server.log_path, encoding="utf-8") as f:
        return f.read()


def cache_files() -> list[str]:
    return sorted(glob.glob(os.path.join(cache_dir, "*.cache")))


def process_prompt(prompt, **kwargs):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": 0,
        "cache_prompt": True,
        **kwargs,
    })
    assert res.status_code == 200
    return res.body["timings"]


def get_metric(name: str) -> float:
    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200
    for line in res.body.splitlines():
        if line.startswith(f"llamacpp:prompt_cache_disk_{name} "):
            return float(line.split(" ")[1])
    raise AssertionError(f"metric not found: {name}")


def create_server_preset(preset):
    global server, cache_dir
    cache_dir = tempfile.mkdtemp(prefix="llama_cache_disk_")
    server = preset
    server.n_slots = 1
    server.n_ctx = 512
    server.temperature = 0.0
    server.debug = True
    server.server_metrics = True
    server.cache_disk = cache_dir
    server.cache_disk_min_tokens = 0
    server.share_console = True
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)


@pytest.fixture(autouse=True)
def create_server():
    create_server_preset(ServerPreset.tinyllama2())
    yield
    shutil.rmtree(cache_dir, ignore_errors=True)


def test_cache_disk_restart():
    server.start()
    process_prompt(PROMPT_A)
    assert len(cache_files()) == 0

    # the state of the idle slot is saved on shutdown
    server.stop()
    assert len(cache_files()) == 1

    server.start()
    timings = process_prompt(PROMPT_A + [7, 8, 9])
    assert timings["cache_n"] == len(PROMPT_A)
    assert timings["prompt_n"] == 3

    file_size = os.path.getsize(cache_files()[0])
    assert get_metric("loads_total") == 1
    assert get_metric("load_bytes_total") == file_size
    assert get_metric("saves_total") == 0
    assert get_metric("files") == 1
    assert get_metric("bytes") == file_size

    # the longer prompt replaces its prefix on disk
    server.stop()
    assert TAG_DISK_LOAD in read_log()
    assert len(cache_files()) == 1


def test_cache_disk_partial_match():
    server.start()
    process_prompt(PROMPT_A)
    server.stop()

    server.start()
    timings = process_prompt(PROMPT_A[:150] + PROMPT_B[:50])
    assert timings["cache_n"] == 150
    assert timings["prompt_n"] == 50

    server.stop()
    assert TAG_DISK_LOAD in read_log()
    assert len(cache_files()) == 2


def test_cache_disk_similar_slot():
    prompt_c = PROMPT_A[:120] + PROMPT_B[:80]
    for prompt in [PROMPT_A, prompt_c]:
        server.start()
        process_prompt(prompt)
        server.stop()
    assert len(cache_files()) == 2

    server.start()
    process_prompt(prompt_c)
    # the slot shares 60% of its prompt with PROMPT_A, the disk holds all of it
    timings = process_prompt(PROMPT_A + [7, 8, 9])
    assert timings["cache_n"] == len(PROMPT_A)
    assert get_metric("loads_total") == 2


def test_cache_disk_min_tokens():
    server.cache_disk_min_tokens = len(PROMPT_A) + 1
    server.start()
    process_prompt(PROMPT_A)
    server.stop()
    assert len(cache_files()) == 0


def test_cache_disk_no_match():
    server.start()
    process_prompt(PROMPT_A)
    server.stop()

    server.start()
    timings = process_prompt(PROMPT_B)
    assert timings["cache_n"] == 0

    server.stop()
    assert TAG_DISK_LOAD not in read_log()


def test_cache_disk_ram_first():
    server.start()
    process_prompt(PROMPT_A)

    # PROMPT_A goes to the RAM cache, nothing is written while the server runs
    process_prompt(PROMPT_B)
    assert len(cache_files()) == 0

    timings = process_prompt(PROMPT_A)
    assert timings["cache_n"] > 0

    server.stop()
    assert TAG_DISK_LOAD not in read_log()


def test_cache_disk_ram_eviction():
    # the RAM cache has room for one of the two states
    server.cache_ram = 2
    server.n_ctx = 2048
    server.start()
    process_prompt(PROMPT_A * 9)
    process_prompt(PROMPT_B * 9)
    process_prompt(PROMPT_A)
    assert len(cache_files()) >= 1
    assert get_metric("saves_total") == len(cache_files())

    # large values are not rounded
    size_saved = sum(os.path.getsize(f) for f in cache_files())
    assert size_saved > 1000000
    assert get_metric("save_bytes_total") == size_saved
    assert get_metric("loads_total") == 0


def test_cache_disk_ram_holds_one_state():
    # two prompts take turns: the one to restore makes room for the other one and is read back
    server.cache_ram = 2
    server.n_ctx = 2048
    server.start()
    process_prompt(PROMPT_A * 9)
    process_prompt(PROMPT_B * 9)
    for prompt in [PROMPT_A * 9, PROMPT_B * 9] * 2:
        timings = process_prompt(prompt + [7])
        assert timings["cache_n"] == len(prompt)


def test_cache_disk_ram_keeps_the_state_that_is_not_saved():
    # the disk takes no prompt this short, so the one to restore must stay in RAM
    server.cache_ram = 2
    server.n_ctx = 2048
    server.cache_disk_min_tokens = 2048
    server.start()
    process_prompt(PROMPT_A * 9)
    process_prompt(PROMPT_B * 9)
    timings = process_prompt(PROMPT_A * 9 + [7])
    assert timings["cache_n"] == len(PROMPT_A * 9)
    assert len(cache_files()) == 0


def test_cache_disk_skip_metrics():
    server.cache_ram = 2
    server.n_ctx = 2048
    server.cache_disk_min_tokens = 2048
    server.start()
    process_prompt(PROMPT_A * 9)
    process_prompt(PROMPT_B * 9)
    process_prompt(PROMPT_A)
    assert get_metric('skips_total{reason="min_tokens"}') > 0
    assert get_metric('skips_total{reason="quota"}') == 0
    assert get_metric('skips_total{reason="lora"}') == 0
    assert len(cache_files()) == 0


def test_cache_disk_broken_file():
    server.start()
    process_prompt(PROMPT_A)
    server.stop()

    files = cache_files()
    assert len(files) == 1
    with open(files[0], "r+b") as f:
        f.truncate(os.path.getsize(files[0]) - 16)

    server.start()
    timings = process_prompt(PROMPT_A)
    assert timings["cache_n"] == 0
    assert files[0] not in cache_files()


def test_cache_disk_shared_dir():
    # two servers with different models use the same directory
    other = ServerPreset.stories15m_moe()
    other.server_port = server.server_port + 1
    other.n_slots = 1
    other.n_ctx = 512
    other.cache_disk = cache_dir
    other.cache_disk_min_tokens = 0
    other.share_console = True

    server.start()
    other.start()
    process_prompt(PROMPT_A)
    res = other.make_request("POST", "/completion", data={"prompt": PROMPT_B, "n_predict": 0, "cache_prompt": True})
    assert res.status_code == 200
    other.stop()
    server.stop()
    assert len(cache_files()) == 2

    # each server finds its own prompt
    server.start()
    timings = process_prompt(PROMPT_A)
    assert timings["cache_n"] == len(PROMPT_A) - 1
    assert get_metric("files") == 2

    server.stop()
    assert TAG_DISK_LOAD in read_log()


def test_cache_disk_lora():
    create_server_preset(ServerPreset.stories15m_moe())
    server.lora_files = [download_file("https://huggingface.co/ggml-org-dev/stories15M_MOE/resolve/main/moe_shakespeare15M.gguf")]
    server.start()

    # a state made with another lora config is not saved
    process_prompt(PROMPT_A, lora=[{"id": 0, "scale": 0.5}])
    server.stop()
    assert len(cache_files()) == 0

    server.start()
    process_prompt(PROMPT_A)
    server.stop()
    assert len(cache_files()) == 1
