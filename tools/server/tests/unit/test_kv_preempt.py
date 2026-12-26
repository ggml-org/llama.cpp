import threading
import time
import pytest
from utils import *

server = ServerPreset.tinyllama2()

# 4 slots share a 256 cell pool: every request fits on its own, but together they do not
N_CTX = 256
N_SLOTS = 4


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = N_SLOTS
    server.n_ctx = N_CTX
    server.kv_unified = True
    server.server_metrics = True
    server.temperature = 0.0
    yield


def run_completions(n_predict_vals):
    # the prompts of one request start together, separate requests may arrive too late to fill the pool
    def run(n_predict):
        n_prompts = n_predict_vals.count(n_predict)
        res = server.make_request("POST", "/completion", {"prompt": ["A"] * n_prompts, "n_predict": n_predict})
        bodies = res.body if isinstance(res.body, list) else [res.body] * n_prompts
        results = []
        for body in bodies:
            result = ServerResponse()
            result.headers = res.headers
            result.status_code = res.status_code
            result.body = body
            results.append(result)
        return results

    lengths = sorted(set(n_predict_vals))
    results = dict(zip(lengths, parallel_function_calls([(run, (n_predict,)) for n_predict in lengths])))
    return [results[n_predict].pop() for n_predict in n_predict_vals]


def get_preempt_metrics():
    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200
    values = {}
    for line in res.body.splitlines():
        for name in ("kv_preemptions_total", "kv_preempted_tokens_total"):
            if line.startswith(f"llamacpp:{name} "):
                values[name] = float(line.split(" ", 1)[1])
    return values


def stream_completion(n_predict):
    chunks = list(server.make_stream_request("POST", "/completion", data={
        "prompt": "A",
        "n_predict": n_predict,
        "stream": True,
    }))
    return chunks


# negative control: without preemption the pool is aborted as a whole
def test_kv_preempt_off_fails():
    server.no_kv_unified_preempt = True
    server.start()
    results = run_completions([70, 70, 70, 70])
    assert any(res.status_code != 200 for res in results)
    assert get_preempt_metrics() == {"kv_preemptions_total": 0, "kv_preempted_tokens_total": 0}


@pytest.mark.parametrize(
    "n_predict_vals,expect_preempt",
    [
        ([70, 70, 70, 70], True),
        ([90, 90, 40, 90], True),
        ([90, 90, 90, 90], True),
        ([80, 40, 80, 80], False),  # the short request ends in time, the pool is enough
    ],
)
def test_kv_preempt_completes_all(n_predict_vals, expect_preempt):
    server.start()
    results = run_completions(n_predict_vals)
    for res, n_predict in zip(results, n_predict_vals):
        assert res.status_code == 200
        assert res.body["timings"]["predicted_n"] == n_predict
        assert len(res.body["content"]) > 0
    metrics = get_preempt_metrics()
    assert (metrics["kv_preemptions_total"] > 0) == expect_preempt
    assert (metrics["kv_preempted_tokens_total"] > 0) == expect_preempt


def test_kv_preempt_streams_without_errors():
    server.start()
    n_predict_vals = [90, 90, 90, 90]
    results = parallel_function_calls([(stream_completion, (n,)) for n in n_predict_vals])
    for chunks, n_predict in zip(results, n_predict_vals):
        assert chunks is not None
        assert all("error" not in chunk for chunk in chunks)
        assert chunks[-1]["stop"]
        assert chunks[-1]["timings"]["predicted_n"] == n_predict
        assert len("".join(c["content"] for c in chunks)) > 0


def test_kv_preempt_no_pressure_is_unchanged():
    server.start()
    results = run_completions([20, 20, 20, 20])
    for res in results:
        assert res.status_code == 200
        assert res.body["timings"]["predicted_n"] == 20
    assert get_preempt_metrics() == {"kv_preemptions_total": 0, "kv_preempted_tokens_total": 0}


# a group of completions shares its prompt and cannot be paused: a pausable request waits for it instead of failing
def test_kv_preempt_waits_for_group():
    server.start()
    for _ in range(8):
        tasks = [
            (server.make_request, ("POST", "/completion", {"prompt": "A", "n_predict": 125, "n_cmpl": 2})),
            (server.make_request, ("POST", "/completion", {"prompt": "A", "n_predict": 90})),
        ]
        group, single = parallel_function_calls(tasks)
        assert group.status_code == 200
        assert single.status_code == 200
        assert single.body["timings"]["predicted_n"] == 90


MODEL_DRAFT_FILE_URL = "https://huggingface.co/ggml-org-dev/tiny-llamas/resolve/main/stories15M-q4_0.gguf"


@pytest.mark.parametrize("spec_type", ["draft-simple", "ngram-mod"])
@pytest.mark.parametrize("n_predict_vals", [[70, 70, 70, 70], [90, 90, 90, 90]])
def test_kv_preempt_with_speculative_decoding(spec_type, n_predict_vals):
    global server
    server = ServerPreset.stories15m_moe()
    server.n_slots = N_SLOTS
    server.n_ctx = N_CTX
    server.kv_unified = True
    server.fa = "off"
    server.temperature = 0.0
    server.spec_type = spec_type
    server.spec_draft_n_min = 4
    server.spec_draft_n_max = 8
    if spec_type == "draft-simple":
        server.model_draft = download_file(MODEL_DRAFT_FILE_URL)
    server.start()
    results = run_completions(n_predict_vals)
    for res, n_predict in zip(results, n_predict_vals):
        assert res.status_code == 200
        assert res.body["timings"]["predicted_n"] == n_predict


# short requests keep coming, a bigger request that arrives while a request is paused must not wait for them to stop
def test_kv_preempt_does_not_starve_a_request():
    server.start()
    t_end = time.time() + 8
    n_done = [0] * 3  # short requests completed by each client
    n_overtaken = []

    def short(k):
        while time.time() < t_end:
            res = server.make_request("POST", "/completion", {"prompt": f"{k} " + "the cat sat on a mat " * 5, "n_predict": 60})
            assert res.status_code == 200
            n_done[k] += 1

    threads = [threading.Thread(target=short, args=(k,)) for k in range(3)]
    for t in threads:
        t.start()
    time.sleep(0.5)
    while time.time() < t_end - 1:
        n_start = sum(n_done)
        res = server.make_request("POST", "/completion", {"prompt": "big " + "a dog ran to the park and " * 12, "n_predict": 40})
        assert res.status_code == 200
        n_overtaken.append(sum(n_done) - n_start)
    for t in threads:
        t.join()
    assert get_preempt_metrics()["kv_preemptions_total"] > 0
    assert n_overtaken
    # count the requests that end first instead of the seconds, which depend on the load of the machine
    assert max(n_overtaken) <= 2 * N_SLOTS


# the tokens that are recomputed after a pause are not prompt tokens: they must not show in the timings and the metrics
def test_kv_preempt_timings():
    server.start()
    tasks = [
        (server.make_request, ("POST", "/completion", {
            "prompt": f"{i} Once upon a time, there was a", "n_predict": 110, "cache_prompt": False,
        }))
        for i in range(4)
    ]
    results = parallel_function_calls(tasks)
    assert get_preempt_metrics()["kv_preemptions_total"] > 0
    for res in results:
        assert res.status_code == 200
        assert res.body["timings"]["prompt_n"] == res.body["tokens_evaluated"]
        assert res.body["timings"]["predicted_n"] == 110
        assert res.body["timings"]["predicted_per_second"] > 0
    n_prompt = sum(res.body["tokens_evaluated"] for res in results)
    for line in server.make_request("GET", "/metrics").body.splitlines():
        if line.startswith("llamacpp:prompt_tokens_total "):
            assert float(line.split(" ", 1)[1]) == n_prompt


# the prompt of a request with n_cmpl > 1 does not fit in the free cells, so its batch is split and another request is paused
def test_kv_preempt_n_cmpl():
    server.n_batch = 256  # the whole prompt is in one batch
    server.start()
    prompt = [300 + i % 200 for i in range(100)]
    params = {"n_predict": 8, "ignore_eos": True}
    ref = server.make_request("POST", "/completion", {"prompt": prompt, "cache_prompt": False, **params})
    assert ref.status_code == 200

    # leaves less than 100 free cells until it ends
    stream = server.make_stream_request("POST", "/completion", data={
        "prompt": [10 + i % 200 for i in range(160)],
        "n_predict": 80,
        "ignore_eos": True,
        "stream": True,
    })
    next(stream)

    res = server.make_request("POST", "/completion", {"prompt": prompt, "n_cmpl": 2, **params})
    assert res.status_code == 200
    assert [r["content"] for r in res.body] == [ref.body["content"]] * 2

    assert list(stream)[-1]["timings"]["predicted_n"] == 80
    assert get_preempt_metrics()["kv_preemptions_total"] > 0
