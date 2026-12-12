import struct
from pathlib import Path

from utils import *


def write_synthetic_cvec_gguf(path: Path, n_embd: int, layers: list[int], amplitude: float = 1.0) -> str:
    # minimal valid GGUF v3 file with F32 1D tensors named direction.<layer>
    gguf_magic = b"GGUF"
    gguf_version = 3
    gguf_type_f32 = 0
    alignment = 32

    header = bytearray()
    header += gguf_magic
    header += struct.pack("<IQQ", gguf_version, len(layers), 0)

    tensor_payloads: list[bytes] = []
    offset = 0
    for idx, layer in enumerate(layers):
        name = f"direction.{layer}".encode("ascii")
        header += struct.pack("<Q", len(name)) + name
        header += struct.pack("<I", 1)  # n_dims = 1
        header += struct.pack("<Q", n_embd)
        header += struct.pack("<I", gguf_type_f32)
        header += struct.pack("<Q", offset)

        # deterministic non-zero direction across coordinates
        vals = [amplitude * (1.0 if (i + idx) % 2 == 0 else -1.0) for i in range(n_embd)]
        raw = struct.pack(f"<{n_embd}f", *vals)
        pad = (-len(raw)) % alignment
        tensor_payloads.append(raw + b"\x00" * pad)
        offset += len(raw) + pad

    header_pad = (-len(header)) % alignment
    header += b"\x00" * header_pad
    path.write_bytes(bytes(header) + b"".join(tensor_payloads))
    return str(path)


def test_cvec_scale_clears_slot_cache(tmp_path: Path):
    # stories260K has n_embd = 64, n_layer = 5
    cvec_path = write_synthetic_cvec_gguf(tmp_path / "test_cvec.gguf", n_embd=64, layers=[1, 2, 3], amplitude=2.0)

    server = ServerPreset.tinyllama2()
    server.n_slots = 1
    server.cache_ram = 0
    server.temperature = 0.0
    server.seed = 42
    server.control_vectors = [cvec_path]
    server.start()

    prompt = "Once upon a time there was a little girl who lived in a small house near the green forest and loved to read books every morning."

    def complete(scale: float | None = None, cache_prompt: bool = True) -> dict:
        body: dict = {
            "prompt": prompt,
            "cache_prompt": cache_prompt,
            "temperature": 0.0,
            "seed": 42,
            "n_predict": 16,
        }
        if scale is not None:
            body["control_vector_scale"] = scale
        res = server.make_request("POST", "/completion", data=body)
        assert res.status_code == 200
        return res.body

    expected_zero    = complete(scale=0.0, cache_prompt=False)["content"]
    expected_one     = complete(scale=1.0, cache_prompt=False)["content"]
    expected_default = complete(scale=None, cache_prompt=False)["content"]
    assert expected_default == expected_one
    assert expected_zero != expected_one

    # alternating scales on the same slot must invalidate KV cache and avoid steering bleed
    res = complete(scale=1.0, cache_prompt=True)
    assert res["content"] == expected_one

    res = complete(scale=0.0, cache_prompt=True)
    assert res["timings"]["cache_n"] == 0
    assert res["content"] == expected_zero

    # unchanged scale reuses the slot cache
    res = complete(scale=0.0, cache_prompt=True)
    assert res["timings"]["cache_n"] > 0
    assert res["content"] == expected_zero

    # switching back to default (omitted -> 1.0) invalidates again
    res = complete(scale=None, cache_prompt=True)
    assert res["timings"]["cache_n"] == 0
    assert res["content"] == expected_one


def test_cvec_scale_prompt_cache(tmp_path: Path):
    cvec_path = write_synthetic_cvec_gguf(tmp_path / "test_cvec_pc.gguf", n_embd=64, layers=[1, 2, 3], amplitude=2.0)

    server = ServerPreset.tinyllama2()
    server.n_slots = 1
    server.temperature = 0.0
    server.seed = 42
    server.control_vectors = [cvec_path]
    server.start()

    prompt_ref = "Once upon a time there was a little girl who lived in a small house near the green forest and loved to read books every morning."
    prompt_pc  = "In a quiet valley beyond the tall mountains a young boy built a wooden kite and ran across the sunny meadow."
    other      = "The blue boat sailed across the wide lake under a bright summer sky while birds sang near the shore."

    def complete(text: str, scale: float, cache_prompt: bool = True) -> dict:
        res = server.make_request("POST", "/completion", data={
            "prompt": text,
            "control_vector_scale": scale,
            "cache_prompt": cache_prompt,
            "temperature": 0.0,
            "seed": 42,
            "n_predict": 16,
        })
        assert res.status_code == 200
        return res.body

    expected_zero = complete(prompt_pc, 0.0, cache_prompt=False)["content"]
    expected_one  = complete(prompt_pc, 1.0, cache_prompt=False)["content"]
    assert expected_zero != expected_one

    # run on a fresh prompt so the prompt cache has no prior scale 0.0 entry for it
    res_one = complete(prompt_ref, 1.0)
    complete(other, 0.0)  # evicts prompt_ref (scale 1.0) into prompt cache

    # cached state was made with scale 1.0, must not be reused for scale 0.0
    res_zero = complete(prompt_ref, 0.0)
    assert res_zero["timings"]["cache_n"] <= 1
    assert res_zero["content"] != res_one["content"]

    # prompt cache hit works when scale matches the cached state
    complete(other, 1.0)  # evicts prompt_ref (scale 0.0) into prompt cache
    res_hit = complete(prompt_ref, 1.0)
    assert res_hit["timings"]["cache_n"] > 1
    assert res_hit["content"] == res_one["content"]
    assert res_zero["content"] == complete(prompt_ref, 0.0, cache_prompt=False)["content"]


def test_cvec_scale_parallel_slots(tmp_path: Path):
    cvec_path = write_synthetic_cvec_gguf(tmp_path / "test_cvec_par.gguf", n_embd=64, layers=[1, 2, 3], amplitude=2.0)

    server = ServerPreset.tinyllama2()
    server.n_slots = 4
    server.temperature = 0.0
    server.seed = 42
    server.control_vectors = [cvec_path]
    server.start()

    prompt = "Once upon a time there was a little girl"

    base = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "control_vector_scale": 0.0,
        "temperature": 0.0,
        "seed": 42,
        "n_predict": 16,
        "cache_prompt": False,
    })
    steered = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "control_vector_scale": 1.0,
        "temperature": 0.0,
        "seed": 42,
        "n_predict": 16,
        "cache_prompt": False,
    })
    assert base.status_code == 200 and steered.status_code == 200
    assert base.body["content"] != steered.body["content"]

    scales = [0.0, 1.0, 0.0, 1.0]
    tasks = [(
        server.make_request,
        ("POST", "/completion", {
            "prompt": prompt,
            "control_vector_scale": s,
            "temperature": 0.0,
            "seed": 42,
            "n_predict": 16,
            "cache_prompt": False,
        })
    ) for s in scales]
    results = parallel_function_calls(tasks)

    assert all(r.status_code == 200 for r in results)
    for res, s in zip(results, scales):
        expected = base.body["content"] if s == 0.0 else steered.body["content"]
        assert res.body["content"] == expected
