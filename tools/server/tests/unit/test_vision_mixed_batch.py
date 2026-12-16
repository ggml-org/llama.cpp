# --mtmd-mixed-batch decodes the text and the images of a prompt in one batch instead of one forward pass per image.
# The answer must not change. The per-image path logs "decoding image batch", so the mixed batch is the one without it.
# tinylfm3omni has causal attention on images, but it is a hybrid model that needs prompt checkpoints, which the mixed batch
# cannot take: the tests turn them off, test_mixed_batch_checkpoints keeps them on.
# tinylfm3omni has causal attention on images. tinygemma3 does not, so it must fall back to the per-image path.
import pytest
from utils import *

IMG_URLS = [
    "https://huggingface.co/ggml-org/tinygemma3-GGUF/resolve/main/test/11_truck.png",
    "https://huggingface.co/ggml-org/tinygemma3-GGUF/resolve/main/test/91_cat.png",
    "https://huggingface.co/ggml-org/tinygemma3-GGUF/resolve/main/test/0_cat.png",
]
PER_IMAGE_LOG = "decoding image batch"


def make_server(tmp_path, preset=ServerPreset.tinylfm3omni, **kwargs) -> ServerProcess:
    server = preset()
    server.n_ctx = 4096
    server.n_batch = 2048
    server.n_ubatch = 2048
    server.n_slots = 1
    server.n_ctx_checkpoints = 0
    server.n_predict = 16
    server.temperature = 0.0
    server.debug = True
    server.log_path = str(tmp_path / "server.log")
    for k, v in kwargs.items():
        setattr(server, k, v)
    return server


def messages(n_images):
    content = [{"type": "text", "text": "Frames:"}]
    for i in range(n_images):
        content.append({"type": "image_url", "image_url": {"url": IMG_URLS[i % len(IMG_URLS)]}})
        content.append({"type": "text", "text": f"frame {i}."})
    content.append({"type": "text", "text": "what is this?"})
    return [{"role": "user", "content": content}]


def chat(server, n_images):
    res = server.make_request("POST", "/chat/completions", data={
        "messages": messages(n_images), "max_tokens": 16, "temperature": 0.0, "top_k": 1, "cache_prompt": True,
        "logprobs": True, "top_logprobs": 4,
    })
    assert res.status_code == 200
    choice = res.body["choices"][0]
    # the logprobs depend on every image and its position, the text of a tiny model may not
    logprobs = [t["logprob"] for tok in choice["logprobs"]["content"] for t in tok["top_logprobs"]]
    return (choice["message"]["content"], logprobs), res.body["usage"]["prompt_tokens"]


def same(a, b):
    assert a[0] == b[0]
    assert len(a[1]) == len(b[1])
    assert all(abs(x - y) < 0.05 for x, y in zip(a[1], b[1]))


def run(tmp_path, mixed, n_images, **kwargs):
    server = make_server(tmp_path, mtmd_mixed_batch=mixed, **kwargs)
    server.start()
    try:
        content, n_prompt = chat(server, n_images)
    finally:
        server.stop()
    with open(server.log_path, errors="replace") as f:
        return content, n_prompt, f.read()


@pytest.mark.parametrize("n_images", [1, 3])
def test_mixed_batch_same_answer(tmp_path, n_images):
    ref, n_ref, log_ref = run(tmp_path, False, n_images)
    got, n_got, log_got = run(tmp_path, True, n_images)
    assert PER_IMAGE_LOG in log_ref
    assert PER_IMAGE_LOG not in log_got
    assert n_got == n_ref
    same(got, ref)


def test_mixed_batch_prompt_cache(tmp_path):
    # the same prompt again, then the same start with another image, must answer as without the flag
    answers = {}
    for mixed in (False, True):
        server = make_server(tmp_path, mtmd_mixed_batch=mixed, cache_ram=64)
        server.start()
        try:
            answers[mixed] = [chat(server, n)[0] for n in (2, 2, 3)]
        finally:
            server.stop()
    for got, ref in zip(answers[True], answers[False]):
        same(got, ref)


def test_mixed_batch_prompt_over_batch_size(tmp_path):
    # a prompt that does not fit in one batch goes one image at a time
    ref, _, _ = run(tmp_path, False, 3, n_batch=32, n_ubatch=32)
    got, _, log = run(tmp_path, True, 3, n_batch=32, n_ubatch=32)
    assert PER_IMAGE_LOG in log
    same(got, ref)


def test_mixed_batch_non_causal_images(tmp_path):
    # gemma3 attends to the whole image at once, the flag must change nothing
    ref, _, _ = run(tmp_path, False, 2, preset=ServerPreset.tinygemma3)
    got, _, log = run(tmp_path, True, 2, preset=ServerPreset.tinygemma3)
    assert PER_IMAGE_LOG in log
    same(got, ref)


def test_mixed_batch_checkpoints(tmp_path):
    # a model that needs checkpoints keeps the per-image path, or later turns could not reuse the cache
    ref, _, _ = run(tmp_path, False, 2, n_ctx_checkpoints=8)
    got, _, log = run(tmp_path, True, 2, n_ctx_checkpoints=8)
    assert PER_IMAGE_LOG in log
    same(got, ref)


def test_mixed_batch_speculative(tmp_path):
    # with speculative decoding the flag must change nothing (and not crash on the embeddings)
    ref, _, _ = run(tmp_path, False, 2, spec_type="ngram-simple")
    got, _, log = run(tmp_path, True, 2, spec_type="ngram-simple")
    assert PER_IMAGE_LOG in log
    same(got, ref)
