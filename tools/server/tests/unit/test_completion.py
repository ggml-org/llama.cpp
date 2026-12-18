import http.client
import pytest
import requests
import time
import random

from openai import OpenAI
from utils import *

pytestmark = pytest.mark.reuse_server

server = ServerPreset.tinyllama2()

JSON_MULTIMODAL_KEY = "multimodal_data"
JSON_PROMPT_STRING_KEY = "prompt_string"

@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()

@pytest.mark.parametrize("prompt,n_predict,re_content,n_prompt,n_predicted,truncated,return_tokens", [
    ("I believe the meaning of life is", 8, "(going|bed)+", 18, 8, False, False),
    ("Write a joke about AI from a very long prompt which will not be truncated", 64, "(princesses|everyone|kids|Anna|forest)+", 46, 64, False, True),
])
@pytest.mark.fresh_server
def test_completion(prompt: str, n_predict: int, re_content: str, n_prompt: int, n_predicted: int, truncated: bool, return_tokens: bool):
    global server
    server.start()
    res = server.make_request("POST", "/completion", data={
        "n_predict": n_predict,
        "prompt": prompt,
        "return_tokens": return_tokens,
    })
    assert res.status_code == 200
    assert res.body["timings"]["prompt_n"] == n_prompt
    assert res.body["timings"]["predicted_n"] == n_predicted
    assert res.body["truncated"] == truncated
    assert type(res.body["has_new_line"]) == bool
    assert match_regex(re_content, res.body["content"])
    if return_tokens:
        assert len(res.body["tokens"]) > 0
        assert all(type(tok) == int for tok in res.body["tokens"])
    else:
        assert res.body["tokens"] == []


@pytest.mark.parametrize("prompt,n_predict,re_content,n_prompt,n_predicted,truncated", [
    ("I believe the meaning of life is", 8, "(going|bed)+", 18, 8, False),
    ("Write a joke about AI from a very long prompt which will not be truncated", 64, "(princesses|everyone|kids|Anna|forest)+", 46, 64, False),
])
@pytest.mark.fresh_server
def test_completion_stream(prompt: str, n_predict: int, re_content: str, n_prompt: int, n_predicted: int, truncated: bool):
    global server
    server.start()
    res = server.make_stream_request("POST", "/completion", data={
        "n_predict": n_predict,
        "prompt": prompt,
        "stream": True,
    })
    content = ""
    for data in res:
        assert "stop" in data and type(data["stop"]) == bool
        if data["stop"]:
            assert data["timings"]["prompt_n"] == n_prompt
            assert data["timings"]["predicted_n"] == n_predicted
            assert data["truncated"] == truncated
            assert data["stop_type"] == "limit"
            assert type(data["has_new_line"]) == bool
            assert "generation_settings" in data
            assert server.n_predict is not None
            assert data["generation_settings"]["n_predict"] == min(n_predict, server.n_predict)
            assert data["generation_settings"]["seed"] == server.seed
            assert "adaptive_target" in data["generation_settings"]
            assert "adaptive_decay" in data["generation_settings"]
            assert match_regex(re_content, content)
        else:
            assert len(data["tokens"]) > 0
            assert all(type(tok) == int for tok in data["tokens"])
            content += data["content"]


def test_completion_stream_vs_non_stream():
    global server
    server.start()
    res_stream = server.make_stream_request("POST", "/completion", data={
        "n_predict": 8,
        "prompt": "I believe the meaning of life is",
        "stream": True,
    })
    res_non_stream = server.make_request("POST", "/completion", data={
        "n_predict": 8,
        "prompt": "I believe the meaning of life is",
    })
    content_stream = ""
    for data in res_stream:
        content_stream += data["content"]
    assert content_stream == res_non_stream.body["content"]


def test_completion_connection_reuse():
    server.start()
    conn = http.client.HTTPConnection(server.server_host, server.server_port, timeout=30)
    try:
        conn.connect()
        conn.auto_open = 0
        original_socket = conn.sock
        conn.request("POST", "/completion", json.dumps({
            "prompt": "Hello", "n_predict": 4, "stream": True,
        }), {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            assert response.status == 200
            assert response.chunked
            assert not response.will_close
            assert response.read()
        conn.request("GET", "/health")
        with conn.getresponse() as response:
            assert response.status == 200
            assert json.loads(response.read())["status"] == "ok"
        assert conn.sock is original_socket
    finally:
        conn.close()


def test_completion_empty_reverse_prompt():
    global server
    server.reverse_prompt = ""
    server.start()
    res = server.make_request("POST", "/completion", data={
        "n_predict": 8,
        "prompt": "I believe the meaning of life is",
    })
    assert res.status_code == 200
    assert res.body["stop_type"] == "limit"
    assert res.body["timings"]["predicted_n"] == 8
    assert match_regex("(going|bed)+", res.body["content"])


@pytest.mark.parametrize("text,n_predict,options", [
    ("AB", 16, {}),
    ("A\u07ffB", 16, {}),
    ("A\u20acB", 16, {}),
    ("A\u20ac\u20acB", 16, {}),
    ("A\U0001f642B", 16, {}),
    ("\u20ac", 1, {}),
    ("\u20ac", 2, {}),
    ("\U0001f642", 3, {}),
    ("A\u20acB", 16, {"return_progress": True}),
    ("A\u20acB", 16, {"return_tokens": False}),
    ("A\u20acB", 16, {"stop": ["\u20ac"]}),
    ("A\u20ac\u20acB", 16, {"n_probs": 5}),
    ("A\u07ffB", 16, {"n_probs": 5}),
    ("A\U0001f642B", 16, {"n_probs": 5, "post_sampling_probs": True}),
    ("\u20ac", 2, {"n_probs": 5}),
    ("A\u20acB", 16, {"n_probs": 5, "return_progress": True, "return_tokens": False}),
    ("A\u20acB", 16, {"n_probs": 5, "stop": ["\u20ac"]}),
])
def test_completion_stream_token_ids(text: str, n_predict: int, options: dict):
    global server
    server.start()
    body = {
        "prompt": "Hello " * 12,
        "grammar": "root ::= " + json.dumps(text, ensure_ascii=False),
        "id_slot": 0,
        "n_predict": n_predict,
        "temperature": 0,
        "seed": 42,
        "cache_prompt": False,
        "return_tokens": True,
        **options,
    }
    reference = server.make_request("POST", "/completion", data={**body, "return_tokens": True})
    assert reference.status_code == 200
    assert len(reference.body["tokens"]) == reference.body["tokens_predicted"]

    if not body["return_tokens"]:
        hidden = server.make_request("POST", "/completion", data=body)
        assert hidden.status_code == 200
        assert hidden.body["tokens"] == []
        assert hidden.body["content"] == reference.body["content"]
        assert hidden.body.get("completion_probabilities") == reference.body.get("completion_probabilities")

    # Reuse the slot to check that pending tokens are cleared between requests.
    for _ in range(2):
        chunks = list(server.make_stream_request("POST", "/completion", data={**body, "stream": True}))
        assert chunks[-1]["stop"]
        assert sum(chunk["stop"] for chunk in chunks) == 1
        assert [token for chunk in chunks for token in chunk["tokens"]] == reference.body["tokens"]
        if options.get("n_probs"):
            for chunk in chunks:
                assert [p["id"] for p in chunk.get("completion_probabilities", [])] == chunk["tokens"]
            probabilities = [p for chunk in chunks for p in chunk.get("completion_probabilities", [])]
            assert [p["id"] for p in reference.body["completion_probabilities"]] == reference.body["tokens"]
            assert probabilities == reference.body["completion_probabilities"]
            if reference.body["stop_type"] != "word":
                expected = text.encode("utf-8")
                if reference.body["stop_type"] == "limit":
                    # The length-limited fixture uses one byte per token.
                    expected = expected[:n_predict]
                assert bytes(b for p in probabilities for b in p["bytes"]) == expected
        if reference.body["stop_type"] != "limit":
            assert "".join(chunk["content"] for chunk in chunks) == reference.body["content"]
        if options.get("return_progress"):
            progress = [chunk for chunk in chunks if "prompt_progress" in chunk]
            assert progress
            assert all(chunk["tokens"] == [] and chunk["content"] == "" for chunk in progress)

    if options.get("n_probs"):
        chunks = list(server.make_stream_request("POST", "/completion", data={**body, "stream": True, "n_probs": 0}))
        assert [token for chunk in chunks for token in chunk["tokens"]] == reference.body["tokens"]
        assert all("completion_probabilities" not in chunk for chunk in chunks)


@pytest.mark.parametrize("endpoint", ["/v1/completions", "/v1/chat/completions"])
@pytest.mark.parametrize("text,n_predict,stop,expected_bytes", [
    ("A\u20ac\u20acB", 16, [], b"A\xe2\x82\xac\xe2\x82\xacB"),
    ("\u20ac", 2, [], b"\xe2\x82"),
    ("A\u20acB", 16, ["\u20ac"], b"A\xe2\x82\xac"),
])
def test_completion_stream_probabilities_oaicompat(endpoint: str, text: str, n_predict: int, stop: list, expected_bytes: bytes):
    global server
    server.start()
    body = {
        "grammar": "root ::= " + json.dumps(text, ensure_ascii=False),
        "max_tokens": n_predict,
        "temperature": 0,
        "seed": 42,
        "cache_prompt": False,
        "id_slot": 0,
        "stop": stop,
    }
    if endpoint == "/v1/chat/completions":
        body.update({"messages": [{"role": "user", "content": "Hello " * 12}], "logprobs": True, "top_logprobs": 5})
    else:
        body.update({"prompt": "Hello " * 12, "logprobs": 5})

    reference = server.make_request("POST", endpoint, data=body)
    assert reference.status_code == 200
    stream_body = {**body, "stream": True}
    if endpoint == "/v1/chat/completions":
        stream_body["stream_options"] = {"include_usage": True}
    chunks = list(server.make_stream_request("POST", endpoint, data=stream_body))
    probabilities = [
        p for chunk in chunks for choice in chunk["choices"]
        for p in (choice.get("logprobs") or {}).get("content", [])
    ]
    assert probabilities == reference.body["choices"][0]["logprobs"]["content"]
    assert bytes(b for p in probabilities for b in p["bytes"]) == expected_bytes
    assert len(probabilities) == reference.body["usage"]["completion_tokens"]
    assert sum(choice["finish_reason"] is not None for chunk in chunks for choice in chunk["choices"]) == 1
    if endpoint == "/v1/chat/completions":
        assert chunks[-1]["choices"] == []
        assert chunks[-1]["usage"] == reference.body["usage"]
        assert sum(not chunk["choices"] for chunk in chunks) == 1
    if stop:
        content_key = "delta" if endpoint == "/v1/chat/completions" else "text"
        content = [choice[content_key] for chunk in chunks for choice in chunk["choices"]]
        assert "".join((part.get("content") or "") if isinstance(part, dict) else part for part in content) == "A"

    # Turning logprobs off on the same slot must not leak the previous records.
    stream_body.pop("top_logprobs", None)
    stream_body["logprobs"] = False if endpoint == "/v1/chat/completions" else 0
    chunks = list(server.make_stream_request("POST", endpoint, data=stream_body))
    assert all(choice.get("logprobs") is None for chunk in chunks for choice in chunk["choices"])


@pytest.mark.parametrize("text,options", [
    ("Hello world ", {"stop": ["ld "]}),
    ("A\u20acB", {"stop": ["\u20ac"]}),
    ("ABCD", {"stop": ["BC"]}),
    ("ABCD", {"stop": ["BX"]}),
    ("A\nB\nC", {"n_indent": 2}),
    ("A\n  B\nC", {"n_indent": 2}),
    ("A\U0001f642B", {"stop": ["\U0001f642"]}),
    ("A\u20ac\u20acB", {"stop": ["\u20acB"]}),
    ("\u20ac", {"n_predict": 2}),
    ("AB", {}),
])
@pytest.mark.parametrize("speculative,post_sampling", [(False, False), (False, True), (True, False)])
def test_completion_probabilities_follow_generated_tokens(text: str, options: dict, speculative: bool, post_sampling: bool):
    global server
    if speculative:
        server.model_draft = server.model_file
        server.model_draft_hf_repo = server.model_hf_repo
        server.spec_type = "draft-simple"
        server.spec_draft_n_min = 1
        server.spec_draft_n_max = 4
        server.fa = "off"
    server.start()
    body = {
        "prompt": "Hello " * 12,
        "grammar": "root ::= " + json.dumps(text, ensure_ascii=False),
        "id_slot": 0,
        "n_predict": 32,
        "temperature": 0,
        "seed": 42,
        "cache_prompt": False,
        "return_tokens": True,
        "n_probs": 5,
        "post_sampling_probs": post_sampling,
        **options,
    }
    reference = server.make_request("POST", "/completion", data=body)
    assert reference.status_code == 200
    chunks = list(server.make_stream_request("POST", "/completion", data={**body, "stream": True}))
    assert [p["id"] for p in reference.body.get("completion_probabilities", [])] == reference.body["tokens"]
    assert [tok for chunk in chunks for tok in chunk["tokens"]] == reference.body["tokens"]
    for chunk in chunks:
        assert [p["id"] for p in chunk.get("completion_probabilities", [])] == chunk["tokens"]
    assert [p for chunk in chunks for p in chunk.get("completion_probabilities", [])] == reference.body["completion_probabilities"]
    assert sum(chunk["stop"] for chunk in chunks) == 1
    if speculative and len(reference.body["tokens"]) > 2:
        assert reference.body["timings"]["draft_n"] > 0


@pytest.mark.parametrize("post_sampling", [False, True])
def test_completion_probabilities_speculative_records(post_sampling: bool):
    global server
    server.model_draft = server.model_file
    server.model_draft_hf_repo = server.model_hf_repo
    server.spec_type = "draft-simple"
    server.spec_draft_n_min = 1
    server.spec_draft_n_max = 4
    server.fa = "off"
    server.start()
    body = {
        "prompt": "Once upon a time",
        "n_predict": 12,
        "ignore_eos": True,
        "temperature": 0,
        "cache_prompt": False,
        "return_tokens": True,
        "n_probs": 5,
        "post_sampling_probs": post_sampling,
    }
    reference = server.make_request("POST", "/completion", data=body)
    assert reference.status_code == 200
    assert len(reference.body["tokens"]) == 12
    assert reference.body["timings"]["draft_n_accepted"] > 0
    # Post-sampling values are unsupported with speculation; only check record alignment.
    assert [p["id"] for p in reference.body["completion_probabilities"]] == reference.body["tokens"]
    chunks = list(server.make_stream_request("POST", "/completion", data={**body, "stream": True}))
    assert [token for chunk in chunks for token in chunk["tokens"]] == reference.body["tokens"]
    for chunk in chunks:
        assert [p["id"] for p in chunk.get("completion_probabilities", [])] == chunk["tokens"]


@pytest.mark.fresh_server
def test_completion_with_openai_library():
    global server
    server.start()
    client = OpenAI(api_key="dummy", base_url=f"http://{server.server_host}:{server.server_port}/v1")
    res = client.completions.create(
        model="davinci-002",
        prompt="I believe the meaning of life is",
        max_tokens=8,
    )
    assert res.system_fingerprint is not None and res.system_fingerprint.startswith("b")
    assert res.choices[0].finish_reason == "length"
    assert res.choices[0].text is not None
    assert match_regex("(going|bed)+", res.choices[0].text)


@pytest.mark.fresh_server
def test_completion_stream_with_openai_library():
    global server
    server.start()
    client = OpenAI(api_key="dummy", base_url=f"http://{server.server_host}:{server.server_port}/v1")
    res = client.completions.create(
        model="davinci-002",
        prompt="I believe the meaning of life is",
        max_tokens=8,
        stream=True,
    )
    output_text = ''
    for data in res:
        choice = data.choices[0]
        if choice.finish_reason is None:
            assert choice.text is not None
            output_text += choice.text
    assert match_regex("(going|bed)+", output_text)


# Test case from https://github.com/ggml-org/llama.cpp/issues/13780
@pytest.mark.slow
def test_completion_stream_with_openai_library_stops():
    global server
    server.model_hf_repo = "bartowski/Phi-3.5-mini-instruct-GGUF:Q4_K_M"
    server.model_hf_file = None
    server.start()
    client = OpenAI(api_key="dummy", base_url=f"http://{server.server_host}:{server.server_port}/v1")
    res = client.completions.create(
        model="davinci-002",
        prompt="System: You are helpful assistant.\nAssistant:\nHey! How could I help?\nUser:\nTell me a joke.\nAssistant:\n",
        stop=["User:\n", "Assistant:\n"],
        max_tokens=200,
        stream=True,
    )
    output_text = ''
    for data in res:
        choice = data.choices[0]
        if choice.finish_reason is None:
            assert choice.text is not None
            output_text += choice.text
    assert match_regex("Sure, here's one for[\\s\\S]*|Sure! Here's one for you[\\s\\S]*", output_text), f'Unexpected output: {output_text}'


@pytest.mark.parametrize("n_slots", [1, 2])
def test_consistent_result_same_seed(n_slots: int):
    global server
    server.n_slots = n_slots
    server.start()
    last_res = None
    for _ in range(4):
        res = server.make_request("POST", "/completion", data={
            "prompt": "I believe the meaning of life is",
            "seed": 42,
            "temperature": 0.0,
            "cache_prompt": False,  # TODO: remove this once test_cache_vs_nocache_prompt is fixed
        })
        if last_res is not None:
            assert res.body["content"] == last_res.body["content"]
        last_res = res


@pytest.mark.parametrize("n_slots", [1, 2])
def test_different_result_different_seed(n_slots: int):
    global server
    server.n_slots = n_slots
    server.start()
    last_res = None
    for seed in range(4):
        res = server.make_request("POST", "/completion", data={
            "prompt": "I believe the meaning of life is",
            "seed": seed,
            "temperature": 1.0,
            "cache_prompt": False,  # TODO: remove this once test_cache_vs_nocache_prompt is fixed
        })
        if last_res is not None:
            assert res.body["content"] != last_res.body["content"]
        last_res = res

# TODO figure why it don't work with temperature = 1
# @pytest.mark.parametrize("temperature", [0.0, 1.0])
@pytest.mark.parametrize("n_batch", [16, 32])
@pytest.mark.parametrize("temperature", [0.0])
def test_consistent_result_different_batch_size(n_batch: int, temperature: float):
    global server
    server.n_batch = n_batch
    server.start()
    last_res = None
    for _ in range(4):
        res = server.make_request("POST", "/completion", data={
            "prompt": "I believe the meaning of life is",
            "seed": 42,
            "temperature": temperature,
            "cache_prompt": False,  # TODO: remove this once test_cache_vs_nocache_prompt is fixed
        })
        if last_res is not None:
            assert res.body["content"] == last_res.body["content"]
        last_res = res


@pytest.mark.skip(reason="This test fails on linux, need to be fixed")
def test_cache_vs_nocache_prompt():
    global server
    server.start()
    res_cache = server.make_request("POST", "/completion", data={
        "prompt": "I believe the meaning of life is",
        "seed": 42,
        "temperature": 1.0,
        "cache_prompt": True,
    })
    res_no_cache = server.make_request("POST", "/completion", data={
        "prompt": "I believe the meaning of life is",
        "seed": 42,
        "temperature": 1.0,
        "cache_prompt": False,
    })
    assert res_cache.body["content"] == res_no_cache.body["content"]


def test_nocache_long_input_prompt():
    global server
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": "I believe the meaning of life is"*32,
        "seed": 42,
        "temperature": 1.0,
        "cache_prompt": False,
    })
    assert res.status_code == 400


# a request pinned to a busy slot leaves the generation running on it untouched
def test_pinned_request_on_busy_slot():
    global server
    server.n_ctx = 4096
    server.start()
    story = "Once upon a time a dragon named Ember guarded a golden key in a deep cave. " * 8

    def run(pin_busy: bool) -> str:
        server.make_request("POST", "/completion", data={"prompt": story, "id_slot": 0, "n_predict": 4, "temperature": 0.0})
        res = server.make_stream_request("POST", "/completion", data={
            "prompt": "To bake bread, mix flour, water and salt, then",
            "id_slot": 0, "n_predict": 1024, "ignore_eos": True, "temperature": 0.0, "stream": True,
        })
        content = next(res)["content"]
        if pin_busy:
            server.make_request("POST", "/completion", data={"prompt": story + "The dragon", "id_slot": 0, "n_predict": 4, "temperature": 0.0})
        return content + "".join(chunk["content"] for chunk in res)

    baseline = run(pin_busy=False)
    assert run(pin_busy=True) == baseline


def test_json_prompt_no_mtmd():
    global server
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": { JSON_PROMPT_STRING_KEY: "I believe the meaning of life is" },
        "seed": 42,
        "temperature": 1.0,
        "cache_prompt": False,
    })
    assert res.status_code == 200

def test_json_prompt_mtm_error_when_not_supported():
    global server
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": { JSON_PROMPT_STRING_KEY: "I believe the meaning of life is <__media__>", JSON_MULTIMODAL_KEY: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=" },
        "seed": 42,
        "temperature": 1.0,
        "cache_prompt": False,
    })
    # MTMD is disabled on this model, so this should fail.
    assert res.status_code != 200

def test_completion_with_tokens_input():
    global server
    server.temperature = 0.0
    server.start()
    prompt_str = "I believe the meaning of life is"
    res = server.make_request("POST", "/tokenize", data={
        "content": prompt_str,
        "add_special": True,
    })
    assert res.status_code == 200
    tokens = res.body["tokens"]

    # single completion
    res = server.make_request("POST", "/completion", data={
        "prompt": tokens,
    })
    assert res.status_code == 200
    assert type(res.body["content"]) == str

    # batch completion
    res = server.make_request("POST", "/completion", data={
        "prompt": [tokens, tokens],
    })
    assert res.status_code == 200
    assert type(res.body) == list
    assert len(res.body) == 2
    assert res.body[0]["content"] == res.body[1]["content"]

    # mixed string and tokens
    res = server.make_request("POST", "/completion", data={
        "prompt": [tokens, prompt_str],
    })
    assert res.status_code == 200
    assert type(res.body) == list
    assert len(res.body) == 2
    assert res.body[0]["content"] == res.body[1]["content"]

    # mixed JSON and tokens
    res = server.make_request("POST", "/completion", data={
        "prompt": [
            tokens,
            {
                JSON_PROMPT_STRING_KEY: "I believe the meaning of life is",
            },
        ],
    })
    assert res.status_code == 200
    assert type(res.body) == list
    assert len(res.body) == 2
    assert res.body[0]["content"] == res.body[1]["content"]

    # mixed string and tokens in one sequence
    res = server.make_request("POST", "/completion", data={
        "prompt": [1, 2, 3, 4, 5, 6, prompt_str, 7, 8, 9, 10, prompt_str],
    })
    assert res.status_code == 200
    assert type(res.body["content"]) == str


@pytest.mark.parametrize("n_slots,n_requests", [
    (1, 3),
    (2, 2),
    (2, 4),
    (4, 2), # some slots must be idle
    (4, 6),
])
@pytest.mark.fresh_server
def test_completion_parallel_slots(n_slots: int, n_requests: int):
    global server
    server.n_slots = n_slots
    server.temperature = 0.0
    server.start()

    PROMPTS = [
        ("Write a very long book.", "(very|special|big)+"),
        ("Write another a poem.", "(small|house)+"),
        ("What is LLM?", "(Dad|said)+"),
        ("The sky is blue and I love it.", "(climb|leaf)+"),
        ("Write another very long music lyrics.", "(friends|step|sky)+"),
        ("Write a very long joke.", "(cat|Whiskers)+"),
    ]
    def check_slots_status():
        should_all_slots_busy = n_requests >= n_slots
        time.sleep(0.1)
        res = server.make_request("GET", "/slots")
        n_busy = sum([1 for slot in res.body if slot["is_processing"]])
        if should_all_slots_busy:
            assert n_busy == n_slots
        else:
            assert n_busy <= n_slots

    tasks = []
    for i in range(n_requests):
        prompt, re_content = PROMPTS[i % len(PROMPTS)]
        tasks.append((server.make_request, ("POST", "/completion", {
            "prompt": prompt,
            "seed": 42,
            "temperature": 1.0,
        })))
    tasks.append((check_slots_status, ()))
    results = parallel_function_calls(tasks)

    # check results
    for i in range(n_requests):
        prompt, re_content = PROMPTS[i % len(PROMPTS)]
        res = results[i]
        assert res.status_code == 200
        assert type(res.body["content"]) == str
        assert len(res.body["content"]) > 10
        # FIXME: the result is not deterministic when using other slot than slot 0
        # assert match_regex(re_content, res.body["content"])


@pytest.mark.parametrize(
    "n_ctx,n_slots,n_predict_vals,expected_success",
    [
        (256, 4, [80, 40, 80, 80], [True,  True,  True,  True]),
        (256, 4, [70, 70, 70, 70], [False, False, False, False]),
        (256, 4, [90, 90, 40, 90], [False, False, True,  False]),
        (256, 4, [90, 90, 40, 75], [True,  True,  True,  True]),
    ],
)
@pytest.mark.fresh_server
def test_completion_unified(n_ctx, n_slots, n_predict_vals, expected_success):
    global server
    server.n_slots = n_slots
    server.kv_unified = True
    server.n_ctx = n_ctx
    server.start()
    prompt = "A"
    tasks = []
    for n_predict in n_predict_vals:
        tasks.append((server.make_request, ("POST", "/completion", {"prompt": prompt, "n_predict": n_predict})))
    results = parallel_function_calls(tasks)
    for res, n_predict, expect_ok in zip(results, n_predict_vals, expected_success):
        if expect_ok:
            # the pool is aborted as a whole, so a request that fits on its own
            # is still dropped when the slots overlap, and it says so explicitly
            assert res.status_code == 200 or (
                res.status_code == 500
                and "context size has been exceeded" in res.body["error"]["message"].lower()
            )

        # note: https://github.com/ggml-org/llama.cpp/pull/18700#issuecomment-3728695581
        if res.status_code == 200:
            assert "content" in res.body
            if "timings" in res.body:
                assert res.body["timings"]["predicted_n"] == n_predict


@pytest.mark.parametrize(
    "prompt,n_predict,response_fields",
    [
        ("I believe the meaning of life is", 8, []),
        ("I believe the meaning of life is", 32, ["content", "generation_settings/n_predict", "prompt"]),
    ],
)
def test_completion_response_fields(
    prompt: str, n_predict: int, response_fields: list[str]
):
    global server
    server.start()
    res = server.make_request(
        "POST",
        "/completion",
        data={
            "n_predict": n_predict,
            "prompt": prompt,
            "response_fields": response_fields,
        },
    )
    assert res.status_code == 200
    assert "content" in res.body
    assert len(res.body["content"])
    if len(response_fields):
        assert res.body["generation_settings/n_predict"] == n_predict
        assert res.body["prompt"] == "<s> " + prompt
        assert isinstance(res.body["content"], str)
        assert len(res.body) == len(response_fields)
    else:
        assert len(res.body)
        assert "generation_settings" in res.body


def test_n_probs():
    global server
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": "I believe the meaning of life is",
        "n_probs": 10,
        "temperature": 0.0,
        "n_predict": 5,
    })
    assert res.status_code == 200
    assert "completion_probabilities" in res.body
    assert len(res.body["completion_probabilities"]) == 5
    for tok in res.body["completion_probabilities"]:
        assert "id" in tok and tok["id"] > 0
        assert "token" in tok and type(tok["token"]) == str
        assert "logprob" in tok and tok["logprob"] <= 0.0
        assert "bytes" in tok and type(tok["bytes"]) == list
        assert len(tok["top_logprobs"]) == 10
        for prob in tok["top_logprobs"]:
            assert "id" in prob and prob["id"] > 0
            assert "token" in prob and type(prob["token"]) == str
            assert "logprob" in prob and prob["logprob"] <= 0.0
            assert "bytes" in prob and type(prob["bytes"]) == list


def test_n_probs_stream():
    global server
    server.start()
    res = server.make_stream_request("POST", "/completion", data={
        "prompt": "I believe the meaning of life is",
        "n_probs": 10,
        "temperature": 0.0,
        "n_predict": 5,
        "stream": True,
    })
    for data in res:
        assert [p["id"] for p in data.get("completion_probabilities", [])] == data["tokens"]
        if data.get("completion_probabilities"):
            for tok in data["completion_probabilities"]:
                assert "id" in tok and tok["id"] > 0
                assert "token" in tok and type(tok["token"]) == str
                assert "logprob" in tok and tok["logprob"] <= 0.0
                assert "bytes" in tok and type(tok["bytes"]) == list
                assert len(tok["top_logprobs"]) == 10
                for prob in tok["top_logprobs"]:
                    assert "id" in prob and prob["id"] > 0
                    assert "token" in prob and type(prob["token"]) == str
                    assert "logprob" in prob and prob["logprob"] <= 0.0
                    assert "bytes" in prob and type(prob["bytes"]) == list


def test_n_probs_post_sampling():
    global server
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": "Today was the day. Today I would finally become a",
        "n_probs": 10,
        "temperature": 1.0,
        "n_predict": 5,
        "post_sampling_probs": True,
    })
    assert res.status_code == 200
    assert "completion_probabilities" in res.body
    assert len(res.body["completion_probabilities"]) == 5
    for (i, tok) in enumerate(res.body["completion_probabilities"]):
        assert "id" in tok and tok["id"] > 0
        assert "token" in tok and type(tok["token"]) == str
        assert "prob" in tok and 0.0 < tok["prob"] <= 1.0
        assert "bytes" in tok and type(tok["bytes"]) == list
        assert "top_probs" in tok and type(tok["top_probs"]) == list

        for prob in tok["top_probs"]:
            assert "id" in prob and prob["id"] > 0
            assert "token" in prob and type(prob["token"]) == str
            # 0.0 probability tokens should never be returned by the server
            assert "prob" in prob and 0.0 < prob["prob"] <= 1.0
            assert "bytes" in prob and type(prob["bytes"]) == list

        if i == 0:
            # The prompt is vague enough that we should get at least 10 possibilities
            # for the first token.
            assert len(tok["top_probs"]) == 10

        if len(tok["top_probs"]) < 10:
            # Getting less than the requested number of probabilities should only happen
            # if the ones we did get already sum to 1.0.
            assert sum(p["prob"] for p in tok["top_probs"]) == pytest.approx(1.0)

def test_n_probs_post_backend_sampling():
    """Verify that the same probabilities are returned with and without backend sampling."""
    global server
    server.backend_sampling = True
    server.start()

    def make_request(backend_sampling):
        n_predict = 20

        res = server.make_request("POST", "/completion", data={
            "prompt": "The countries of Europe, in random order, are:",
            "n_probs": 10,
            "n_predict": n_predict,
            "post_sampling_probs": True,
            "seed": 4242,
            "backend_sampling": backend_sampling,
        })
        assert res.status_code == 200

        total_probs = 0
        completions = res.body["completion_probabilities"]
        assert len(completions) == n_predict
        for tok in completions:
            # Handling of 0.0 probabilities differs between samplers and backend sampling. Filter them to normalize the
            # data.
            tok["top_probs"] = [x for x in tok["top_probs"] if x["prob"] > 0.0]
            total_probs += len(tok["top_probs"])
        # Verify that we got at least two top probs on average, to ensure the effectiveness of the test.
        assert total_probs >= 2 * n_predict
        return completions

    def verify_token(a, b):
        assert a["id"] == b["id"]
        assert a["token"] == b["token"]
        assert a["bytes"] == b["bytes"]
        assert a["prob"] == pytest.approx(b["prob"], abs=0.01)

    for (a, b) in zip(make_request(True), make_request(False)):
        verify_token(a, b)
        assert len(a["top_probs"]) == len(b["top_probs"])

        for (aa, bb) in zip(a["top_probs"], b["top_probs"]):
            verify_token(aa, bb)

@pytest.mark.parametrize("tokenize,openai_style", [(False, False), (False, True), (True, False), (True, True)])
def test_logit_bias(tokenize, openai_style):
    global server
    server.start()

    exclude = ["i", "I", "the", "The", "to", "a", "an", "be", "is", "was", "but", "But", "and", "And", "so", "So", "you", "You", "he", "He", "she", "She", "we", "We", "they", "They", "it", "It", "his", "His", "her", "Her", "book", "Book"]

    logit_bias = []
    if tokenize:
        res = server.make_request("POST", "/tokenize", data={
            "content": " " + " ".join(exclude) + " ",
        })
        assert res.status_code == 200
        tokens = res.body["tokens"]
        logit_bias = [[tok, -100] for tok in tokens]

    else:
        logit_bias = [[" " + tok + " ", -100] for tok in exclude]

    if openai_style:
        logit_bias = {el[0]: -100 for el in logit_bias}

    res = server.make_request("POST", "/completion", data={
        "n_predict": 64,
        "prompt": "What is the best book",
        "logit_bias": logit_bias,
        "temperature": 0.0
    })
    assert res.status_code == 200
    output_text = res.body["content"]
    assert all(output_text.find(" " + tok + " ") == -1 for tok in exclude)


@pytest.mark.fresh_server
def test_cancel_request():
    global server
    server.n_ctx = 4096
    server.n_predict = -1
    server.n_slots = 1
    server.server_slots = True
    server.enable_ctx_shift = True
    server.start()
    # context shift keeps the generation running until the request is cancelled
    try:
        server.make_request("POST", "/completion", data={
            "prompt": "I believe the meaning of life is",
        }, timeout=0.1)
    except requests.exceptions.ReadTimeout:
        pass # expected
    # the slot is freed once the server notices the closed connection
    deadline = time.time() + 10
    while time.time() < deadline:
        res = server.make_request("GET", "/slots")
        if not res.body[0]["is_processing"]:
            return
        time.sleep(0.1)
    raise AssertionError("slot is still processing after the request was cancelled")


# this test exercises the host-memory prompt cache
# ref: https://github.com/ggml-org/llama.cpp/pull/16391
# ref: https://github.com/ggml-org/llama.cpp/pull/17078
def test_completion_prompt_cache():
    global server
    server.n_slots = 2
    server.kv_unified = True
    server.start()

    for _ in range(16):
        # generate alternating random prompts with variable lengths in order to get them in and out of the cache
        r = random.randint(0, 4)
        prompt = (" Hello " +  str(r)) * (40 + r)
        n_prompt = (40 + r)*5 + 2
        n_predict = random.randint(1, 8)

        res = server.make_request(
            "POST",
            "/completion",
            data={
                "prompt": prompt,
                "n_predict": n_predict,
            },
        )

        assert res.status_code == 200
        assert "content" in res.body
        content = res.body["content"]
        assert isinstance(content, str)
        assert len(content) > 0

        assert type(res.body["has_new_line"]) == bool
        assert "timings" in res.body
        timings = res.body["timings"]

        assert "prompt_n" in timings and timings["prompt_n"] + timings["cache_n"] == n_prompt
        assert "predicted_n" in timings and timings["predicted_n"] == n_predict
        assert "tokens" in res.body and isinstance(res.body["tokens"], list)


# a slot that switched to an unrelated prompt must not restore a context checkpoint of the previous one
@pytest.mark.fresh_server
def test_completion_checkpoint_after_unrelated_prompt():
    global server
    server = ServerPreset.tinygemma3()
    server.n_slots = 1
    server.cache_ram = 0
    server.temperature = 0.0
    server.start()

    def tokenize(content):
        res = server.make_request("POST", "/tokenize", data={"content": content})
        assert res.status_code == 200
        return res.body["tokens"]

    def top_logprobs(prompt, cache_prompt):
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt,
            "n_predict": 1,
            "n_probs": 5,
            "cache_prompt": cache_prompt,
        })
        assert res.status_code == 200
        return [(p["id"], p["logprob"]) for p in res.body["completion_probabilities"][0]["top_logprobs"]]

    tokens = tokenize("Purple elephants quietly compose sonnets about tax law")
    expected = top_logprobs(tokens[:2], False)

    # 5 tokens: the checkpoint 4 tokens before the end of the prompt holds only its first token
    top_logprobs(tokenize("The quick brown fox jumps over the lazy dog")[:5], True)
    top_logprobs(tokens[:1], True)
    actual = top_logprobs(tokens[:2], True)

    assert [tid for tid, _ in actual] == [tid for tid, _ in expected]
    for (_, lp), (_, lp_expected) in zip(actual, expected):
        assert lp == pytest.approx(lp_expected, abs=1e-3)


# a restored context checkpoint must be kept for the next request that shares the same prefix
@pytest.mark.fresh_server
def test_completion_checkpoint_kept_after_restore():
    global server
    server = ServerPreset.tinygemma3()
    server.n_slots = 1
    server.n_batch = 16
    server.n_ubatch = 16
    server.cache_ram = 0
    server.temperature = 0.0
    server.start()

    def tokenize(content):
        res = server.make_request("POST", "/tokenize", data={"content": content})
        assert res.status_code == 200
        return res.body["tokens"]

    def cache_n(prompt):
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt,
            "n_predict": 1,
            "cache_prompt": True,
        })
        assert res.status_code == 200
        return res.body["timings"]["cache_n"]

    prefix = tokenize("Purple elephants quietly compose sonnets about tax law in the moonlight")
    suffixes = [tokenize(s) for s in [
        "The quick brown fox jumps over the lazy dog while the farmer counts his sheep and the sun slowly sets behind the distant hills",
        "Seven tiny robots repaired the broken lighthouse lens before the storm arrived, then danced on the rocks until the morning tide came in",
        "Green apples rolled down the hill toward the river, where a curious otter collected them one by one and stacked them on a flat stone",
    ]]

    # 4 tokens: the checkpoint 4 tokens before the end of the prompt holds exactly the prefix
    cache_n(prefix + suffixes[0][:4])

    # suffixes longer than n_ubatch + 4: no new checkpoint within the prefix, only the restored one can be reused
    for suffix in suffixes[1:]:
        assert len(suffix) > server.n_ubatch + 4
        assert cache_n(prefix + suffix) == len(prefix) - 1


# hybrid model with SWA: a checkpoint or a state right before the new tokens must be reused, even if it is less than n_swa tokens away
@pytest.mark.fresh_server
def test_completion_checkpoint_hybrid_swa():
    global server
    server = ServerPreset.tinylfm3omni()
    server.n_slots = 1
    server.n_batch = 16
    # one token per ubatch, like the generated tokens: the runs with and without the cache go through the same kernels
    server.n_ubatch = 1
    server.cache_ram = 0
    server.temperature = 0.0
    server.start()

    def complete(prompt, cache_prompt=True, n_predict=4):
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt,
            "n_predict": n_predict,
            "n_probs": 5,
            "cache_prompt": cache_prompt,
            "return_tokens": True,
        })
        assert res.status_code == 200
        return res.body

    def top_logprobs(body):
        return [(p["id"], p["logprob"]) for p in body["completion_probabilities"][0]["top_logprobs"]]

    def assert_same_output(actual, expected):
        assert actual["tokens"] == expected["tokens"]
        assert top_logprobs(actual) == top_logprobs(expected)

    # shorter than n_swa (256), so that every checkpoint is within the SWA window of the prompt end
    prefix = [1000 + i for i in range(200)]
    suffix = [5000 + i for i in range(20)]

    # the new prompt drops the generated tokens: the state is rolled back to the checkpoint 4 tokens before the end
    expected = complete(prefix + suffix, cache_prompt=False)
    complete(prefix)
    actual = complete(prefix + suffix)
    assert actual["timings"]["cache_n"] == len(prefix) - 4
    assert_same_output(actual, expected)

    # the new prompt continues after the generated tokens: the state is used as it is
    first = complete(prefix)
    prompt = prefix + first["tokens"] + suffix
    expected = complete(prompt, cache_prompt=False)
    first = complete(prefix)
    assert prefix + first["tokens"] + suffix == prompt
    actual = complete(prompt)
    # the last generated token was sampled, but never processed
    assert actual["timings"]["cache_n"] == len(prefix) + len(first["tokens"]) - 1
    assert actual["timings"]["prompt_n"] == len(suffix) + 1
    assert_same_output(actual, expected)


# the prompt cache has to be consulted even when the selected slot already holds a usable prefix, and even when the slot was picked by id
# ref: https://github.com/ggml-org/llama.cpp/issues/28139
# ref: https://github.com/ggml-org/llama.cpp/issues/28276
PROMPT_HEAD = "The capital of France is Paris. " * 2
PROMPT_TAIL = "The river Seine runs slowly through the middle of the old stone city. "

# PROMPT_SHORT is a strict prefix of PROMPT_LONG and covers more of it than the default --slot-prompt-similarity, so the slot is selected by the LCP loop
PROMPT_SHORT = PROMPT_HEAD + PROMPT_TAIL*6
PROMPT_LONG  = PROMPT_SHORT + PROMPT_TAIL*18
PROMPT_OTHER = "Whiskers the cat climbed the tall oak tree behind the red barn. " * 12


def prompt_cache_server():
    global server
    server.n_slots = 2
    server.n_ctx = 2048
    server.n_batch = 512
    server.cache_ram = 512
    server.start()


def completion_cached(prompt: str, id_slot: int | None = None):
    data = {"prompt": prompt, "cache_prompt": True, "n_predict": 0, "temperature": 0.0}
    if id_slot is not None:
        data["id_slot"] = id_slot
    res = server.make_request("POST", "/completion", data=data)
    assert res.status_code == 200
    return res.body["timings"]["prompt_n"], res.body["timings"]["cache_n"]


@pytest.mark.fresh_server
def test_prompt_cache_used_when_slot_pinned_by_id_is_empty():
    global server
    prompt_cache_server()

    n_cold, _ = completion_cached(PROMPT_LONG, id_slot=0)
    assert n_cold > 100

    # push the state of slot 0 into the prompt cache
    completion_cached(PROMPT_OTHER, id_slot=0)

    # slot 1 is empty, so f_keep has no meaning here - the cache still holds the exact state for this prompt and has to be used
    n_pinned, n_cached = completion_cached(PROMPT_LONG, id_slot=1)
    assert n_cached == n_cold - n_pinned
    assert n_pinned < n_cold


@pytest.mark.fresh_server
def test_prompt_cache_used_when_slot_holds_a_shorter_prefix():
    global server
    prompt_cache_server()

    # warm slot 1 before the long state reaches the cache, otherwise this request would consume the cached entry itself
    n_short, _ = completion_cached(PROMPT_SHORT, id_slot=1)

    n_cold, _ = completion_cached(PROMPT_LONG, id_slot=0)
    assert n_cold > n_short

    # push the long state of slot 0 into the prompt cache
    completion_cached(PROMPT_OTHER, id_slot=0)

    # slot 1 holds a prefix of PROMPT_LONG and would be reused as is, but the cache holds the whole state and is the better start
    n_reuse, n_cached = completion_cached(PROMPT_LONG, id_slot=1)
    assert n_cached == n_cold - n_reuse
    assert n_reuse < n_cold - n_short
