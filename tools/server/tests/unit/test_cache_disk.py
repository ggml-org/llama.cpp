import glob
import os
import re
import shutil
import tempfile

import pytest
from utils import *

server = ServerPreset.tinyllama2()

cache_dir: str = ""

TAG_DISK_LOAD = "__TEST_TAG_PROMPT_CACHE_DISK_LOAD__"

# longer than a few hash blocks (64 tokens each), the token ids fit the small vocab of the test model
PROMPT_A = [10 + i for i in range(200)]
PROMPT_B = [300 + i for i in range(200)]


def read_log() -> str:
    with open(server.log_path) as f:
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


# label: the labels of the metric in the Prometheus text, for example '{reason="floor"}'
def get_metric(name: str, label: str = "") -> float:
    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200
    for line in res.body.splitlines():
        if line.startswith(f"llamacpp:prompt_cache_disk_{name}{label} "):
            return float(line.split(" ")[1])
    raise AssertionError(f"metric not found: {name}{label}")


def get_limit_mib() -> float | None:
    # None when there is no limit
    mib = re.search(r"\(limit: ([0-9.]+) MiB\)", read_log())
    if mib is not None:
        return float(mib.group(1))
    assert "(limit: no limit)" in read_log()
    return None


def create_lora_server_preset():
    create_server_preset(ServerPreset.stories15m_moe())
    server.lora_files = [download_file("https://huggingface.co/ggml-org-dev/stories15M_MOE/resolve/main/moe_shakespeare15M.gguf")]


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
    # the states of the test prompts are small, the default floor would skip them
    server.cache_disk_min_size = 0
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
    assert TAG_DISK_LOAD in read_log()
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
    assert len(cache_files()) == 1


def test_cache_disk_partial_match():
    server.start()
    process_prompt(PROMPT_A)
    server.stop()

    # the prompts differ in the middle of a hash block
    server.start()
    timings = process_prompt(PROMPT_A[:150] + PROMPT_B[:50])
    assert TAG_DISK_LOAD in read_log()
    assert timings["cache_n"] == 150
    assert timings["prompt_n"] == 50

    server.stop()
    assert len(cache_files()) == 2


def test_cache_disk_no_match():
    server.start()
    process_prompt(PROMPT_A)
    server.stop()

    server.start()
    timings = process_prompt(PROMPT_B)
    assert TAG_DISK_LOAD not in read_log()
    assert timings["cache_n"] == 0


def test_cache_disk_ram_first():
    server.start()
    process_prompt(PROMPT_A)

    # PROMPT_A goes to the RAM cache, nothing is written while the server runs
    process_prompt(PROMPT_B)
    assert len(cache_files()) == 0

    timings = process_prompt(PROMPT_A)
    assert TAG_DISK_LOAD not in read_log()
    assert timings["cache_n"] > 0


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


def test_cache_disk_state_too_large_for_ram():
    # the RAM limit is below the size of the state, so the state cannot go to the RAM cache
    server.cache_ram = 1
    server.n_ctx = 2048
    server.start()
    process_prompt(PROMPT_A * 9)
    assert len(cache_files()) == 0
    server.stop()
    assert len(cache_files()) == 1
    assert "exceeds cache size limit" not in read_log()
    assert "saved to the disk cache without passing through the RAM cache" in read_log()

    # the prompt is restored from the file
    server.start()
    timings = process_prompt(PROMPT_A * 9 + [7, 8, 9])
    assert TAG_DISK_LOAD in read_log()
    assert timings["cache_n"] == len(PROMPT_A) * 9
    assert timings["prompt_n"] == 3


def test_cache_disk_state_too_large_for_ram_two_slots():
    # two slots without a unified KV cache: an idle slot is saved again each time the other slot gets a task
    server.n_slots = 2
    server.server_slots = True
    server.cache_ram = 1
    server.n_ctx = 4096
    server.start()
    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    assert sorted(slot["id"] for slot in res.body) == [0, 1]
    assert "n_slots = 2" in read_log() and "kv_unified = 'false'" in read_log()

    prompts = [PROMPT_A * 9, PROMPT_B * 9]
    for i in range(5):
        process_prompt(prompts[i % 2])

    # each prompt is written once and said once, a prompt that is on disk already is not extracted again
    n_saved = read_log().count("to the disk cache without passing through the RAM cache")
    assert get_metric("saves_total") == 2
    assert n_saved == get_metric("saves_total")
    assert len(cache_files()) == 2
    assert get_metric("skips_total", '{reason="memory"}') == 0


def test_cache_disk_unused_state_not_in_ram_cache():
    pool = (PROMPT_A + PROMPT_B) * 3
    # its state is over the RAM limit, so it is only on disk
    prompt_disk = pool[:520] + ((PROMPT_B + PROMPT_A) * 4)[:1280]
    # its state fits in the RAM cache
    prompt_ram = pool[:448] + ((PROMPT_B + PROMPT_A) * 4)[:452]
    # it shares 520 tokens with prompt_disk and 448 with prompt_ram
    prompt_new = pool[:520] + PROMPT_A[:60]

    server.cache_ram = 1
    server.n_ctx = 2048
    server.start()
    process_prompt(prompt_disk)
    process_prompt(prompt_ram)

    # 512 of the 520 shared tokens are full hash blocks, so the state on disk is loaded, but it keeps less of
    # itself (520 of 1800 tokens) than the state in RAM (448 of 900) and it is not used
    process_prompt(prompt_new)
    process_prompt([500, 501, 502])
    assert get_metric("saves_total") == 1
    assert len(cache_files()) == 1

    # the unused state did not flush the state in RAM to disk: the prompt is restored from RAM, not read again
    timings = process_prompt(prompt_ram)
    assert "loaded prompt with 900 tokens from disk" not in read_log()
    assert timings["cache_n"] == len(prompt_ram) - 1
    assert get_metric("saves_total") == 1


def test_cache_disk_restore_retry_unified_kv():
    # with a unified KV cache the restore can fail because an idle slot still holds the cells it needs,
    # the state is read from the disk again for the retry
    server.n_slots = 2
    server.kv_unified = True
    server.cache_ram = 1
    server.n_ctx = 2048
    server.start()
    process_prompt(PROMPT_A * 9)
    # the idle slot 0 is written to the disk and cleared, slot 1 keeps its cells
    process_prompt(PROMPT_A * 9 + [7, 8, 9], id_slot=1)
    timings = process_prompt(PROMPT_A * 9 + [7, 8, 9, 10, 11], id_slot=0)
    assert "failed to restore state" in read_log()
    assert "retrying prompt restore after clearing idle slots" in read_log()
    assert timings["cache_n"] == len(PROMPT_A) * 9 + 3
    assert get_metric("saves_total") == 2

    # the state that failed is not kept in the RAM cache, where it would not fit
    assert "cache size limit reached" not in read_log()


def test_cache_disk_stop_writes_ram_first():
    # at a stop the states in RAM are written before the large state of an idle slot
    server.n_slots = 2
    server.cache_ram = 1
    server.n_ctx = 4096
    server.start()
    process_prompt(PROMPT_B)
    process_prompt(PROMPT_A * 9)
    assert len(cache_files()) == 0
    server.stop()
    log = read_log()
    assert log.index("saved prompt with 200 tokens to disk") < log.index("saved prompt with 1800 tokens to disk")
    assert len(cache_files()) == 2


def test_cache_disk_stop_logs_each_skip_once():
    # the state of the slot is too short for the disk cache, it is skipped once at the stop
    server.start()
    process_prompt([500, 501, 502])
    server.stop()
    assert read_log().count("is shorter than a hash block or has no state, not saving it to disk") == 1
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


def test_cache_disk_lora_startup():
    create_lora_server_preset()
    server.start()
    process_prompt(PROMPT_A)
    server.stop()
    assert len(cache_files()) == 1

    # the state on the disk was made with the lora config of the startup
    server.start()
    timings = process_prompt(PROMPT_A + [7, 8, 9])
    assert TAG_DISK_LOAD in read_log()
    assert timings["cache_n"] == len(PROMPT_A)
    assert timings["prompt_n"] == 3


def test_cache_disk_lora_other_config():
    create_lora_server_preset()
    server.start()
    process_prompt(PROMPT_A)
    server.stop()
    assert len(cache_files()) == 1

    # the file was made with the lora config of the startup, a request with another config does not read it
    # the RAM cache has room for one of the states
    server.cache_ram = 2
    server.start()
    timings = process_prompt(PROMPT_A + [7, 8, 9], lora=[{"id": 0, "scale": 0.5}])
    assert TAG_DISK_LOAD not in read_log()
    assert timings["cache_n"] == 0

    # the state of the other config is not saved when the RAM cache drops it, the skip is in the metrics
    process_prompt(PROMPT_B)
    process_prompt([500, 501, 502])
    assert len(cache_files()) == 1
    assert get_metric("skips_total", '{reason="lora"}') == 1


def test_cache_disk_lora_other_state():
    create_lora_server_preset()
    server.n_slots = 2
    server.n_ctx = 2048
    server.cache_ram = 2
    server.start()
    process_prompt(PROMPT_A)
    server.stop()
    assert len(cache_files()) == 1

    # the state of another lora config goes to the RAM cache when the other slot gets a task
    server.start()
    process_prompt(PROMPT_A + [7, 8, 9], id_slot=0, lora=[{"id": 0, "scale": 0.5}])
    process_prompt([500, 501, 502], id_slot=1)
    assert "__TEST_TAG_CACHE_IDLE_SLOT__" in read_log()

    # it does not stop the file from being loaded
    timings = process_prompt(PROMPT_A + [7, 8, 9, 5, 6])
    assert TAG_DISK_LOAD in read_log()
    assert timings["cache_n"] == len(PROMPT_A)


def test_cache_disk_min_size():
    # the floor is far above the size of the state
    server.cache_disk_min_size = 1024
    server.start()
    process_prompt(PROMPT_A)
    server.stop()
    assert len(cache_files()) == 0

    server.cache_disk_min_size = 0
    server.start()
    process_prompt(PROMPT_A)
    server.stop()
    assert len(cache_files()) == 1

    # a state dropped from the RAM cache is not saved, it is not a save in the metrics, and the skip is counted
    server.cache_disk_min_size = 1024
    server.cache_ram = 2
    server.n_ctx = 2048
    server.start()
    process_prompt(PROMPT_A * 9)
    process_prompt(PROMPT_B * 9)
    process_prompt(PROMPT_A)
    assert len(cache_files()) == 1
    assert get_metric("saves_total") == 0
    assert get_metric("skips_total", '{reason="floor"}') == 1
    server.stop()
    assert len(cache_files()) == 1


def test_cache_disk_min_size_default():
    # the default floor is far above the size of the state
    server.cache_disk_min_size = None
    server.start()
    process_prompt(PROMPT_A)
    server.stop()
    assert len(cache_files()) == 0


def test_cache_disk_max_size_default():
    server.start()
    assert get_limit_mib() == 32768
    server.stop()

    # the default does not follow --cache-ram
    server.cache_ram = 100
    server.start()
    assert get_limit_mib() == 32768
    server.stop()

    server.cache_disk_max_size = -1
    server.start()
    assert get_limit_mib() is None
    server.stop()


def test_cache_disk_max_size_not_above_min_size():
    # the default floor is 100 MiB, no state can be larger than the floor and fit in the quota
    server.cache_disk_min_size = None
    server.cache_disk_max_size = 100
    server.start()
    assert "no state will be saved to the disk prompt cache" in read_log()
    server.stop()

    # the quota is above the floor, or there is no quota
    for max_size in (101, -1):
        server.cache_disk_max_size = max_size
        server.start()
        assert "no state will be saved to the disk prompt cache" not in read_log()
        server.stop()
