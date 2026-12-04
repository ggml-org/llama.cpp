import os

import pytest
from utils import ServerProcess


@pytest.mark.heavy
@pytest.mark.slow
def test_hy4_dfly2_greedy():
    target = os.environ.get("HY4_TARGET_GGUF")
    draft = os.environ.get("HY4_DFLY2_GGUF")
    if not target or not draft:
        pytest.skip("set HY4_TARGET_GGUF and HY4_DFLY2_GGUF to the local model files")  # ty: ignore[too-many-positional-arguments]

    # The last prompt crosses the target indexer's 2048-token budget.
    prompts = [
        'def fibonacci(n):\n    """Return the nth Fibonacci number."""\n',
        "The capital of France is",
        "The word is blue. " * 420 + "The word is",
    ]
    baseline = []
    for speculative in (False, True):
        server = ServerProcess()
        server.model_hf_file = server.model_hf_repo = None
        server.model_file = target
        server.n_gpu_layer = int(os.environ.get("N_GPU_LAYERS", 0))
        server.n_slots = 1
        server.n_ctx = 3072
        server.n_batch = server.n_ubatch = 64
        if speculative:
            server.model_draft = draft
            server.spec_type = "draft-dfly2"
            server.spec_draft_n_max = 5
            server.spec_draft_n_gpu_layer = server.n_gpu_layer

        try:
            server.start(timeout_seconds=600)
            for i, prompt in enumerate(prompts):
                res = server.make_request("POST", "/completion", timeout=900, data={
                    "prompt": prompt,
                    "n_predict": 24,
                    "temperature": 0.0,
                    "seed": 42,
                    "ignore_eos": True,
                    "return_tokens": True,
                    "cache_prompt": False,
                })
                assert res.status_code == 200
                tokens = res.body["tokens"]
                assert len(tokens) == 24
                timings = res.body["timings"]
                if i == len(prompts) - 1:
                    assert timings["prompt_n"] > 2048
                if speculative:
                    assert tokens == baseline[i]
                    assert 0 < timings["draft_n_accepted"] <= timings["draft_n"]
                else:
                    baseline.append(tokens)
        finally:
            server.stop()
