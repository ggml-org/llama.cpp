import base64
import struct
import pytest
from openai import OpenAI
from utils import *

pytestmark = pytest.mark.reuse_server

server = ServerPreset.bert_bge_small()

EPSILON = 1e-3

@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.bert_bge_small()


def test_embedding_single():
    global server
    server.pooling = 'last'
    server.start()
    res = server.make_request("POST", "/v1/embeddings", data={
        "input": "I believe the meaning of life is",
    })
    assert res.status_code == 200
    assert len(res.body['data']) == 1
    assert 'embedding' in res.body['data'][0]
    assert len(res.body['data'][0]['embedding']) > 1

    # make sure embedding vector is normalized
    assert abs(sum([x ** 2 for x in res.body['data'][0]['embedding']]) - 1) < EPSILON


def test_embedding_multiple():
    global server
    server.pooling = 'last'
    server.start()
    res = server.make_request("POST", "/v1/embeddings", data={
        "input": [
            "I believe the meaning of life is",
            "Write a joke about AI from a very long prompt which will not be truncated",
            "This is a test",
            "This is another test",
        ],
    })
    assert res.status_code == 200
    assert len(res.body['data']) == 4
    for d in res.body['data']:
        assert 'embedding' in d
        assert len(d['embedding']) > 1


def test_embedding_multiple_with_fa():
    server = ServerPreset.bert_bge_small_with_fa()
    server.pooling = 'last'
    server.start()
    # one of these should trigger the FA branch (i.e. context size % 256 == 0)
    res = server.make_request("POST", "/v1/embeddings", data={
        "input": [
            "a "*253,
            "b "*254,
            "c "*255,
            "d "*256,
        ],
    })
    assert res.status_code == 200
    assert len(res.body['data']) == 4
    for d in res.body['data']:
        assert 'embedding' in d
        assert len(d['embedding']) > 1


@pytest.mark.parametrize(
    "input,is_multi_prompt",
    [
        # do not crash on empty input
        ("", False),
        # single prompt
        ("string", False),
        ([12, 34, 56], False),
        ([12, 34, "string", 56, 78], False),
        # multiple prompts
        (["string1", "string2"], True),
        (["string1", [12, 34, 56]], True),
        ([[12, 34, 56], [12, 34, 56]], True),
        ([[12, 34, 56], [12, "string", 34, 56]], True),
        # object entries
        ({"prompt_string": "string"}, False),
        ({"content": [{"type": "text", "text": "string"}]}, False),
        (["string1", {"prompt_string": "string2"}, {"content": [{"type": "text", "text": "string3"}]}], True),
    ]
)
def test_embedding_mixed_input(input, is_multi_prompt: bool):
    global server
    server.start()
    res = server.make_request("POST", "/v1/embeddings", data={"input": input})
    assert res.status_code == 200
    data = res.body['data']
    if is_multi_prompt:
        assert len(data) == len(input)
        for d in data:
            assert 'embedding' in d
            assert len(d['embedding']) > 1
    else:
        assert 'embedding' in data[0]
        assert len(data[0]['embedding']) > 1


def test_embedding_content_text_same_as_string():
    global server
    server.pooling = 'last'
    server.start()
    res = server.make_request("POST", "/v1/embeddings", data={
        "input": [
            "hello world",
            {"content": [{"type": "text", "text": "hello "}, {"type": "text", "text": "world"}]},
        ],
    })
    assert res.status_code == 200
    data = res.body['data']
    assert data[0]['embedding'] == data[1]['embedding']


@pytest.mark.parametrize(
    "input",
    [
        [],
        {"content": "string"},
        {"content": [{"type": "unknown"}]},
        # model is not multimodal
        {"content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]},
        {"content": [{"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}]},
        {"content": [{"type": "input_video", "input_video": {"url": "data:video/mp4;base64,AAAA"}}]},
    ]
)
def test_embedding_invalid_input(input):
    global server
    server.start()
    res = server.make_request("POST", "/v1/embeddings", data={"input": input})
    assert res.status_code != 200


def test_embedding_pooling_mean():
    global server
    server.pooling = 'mean'
    server.start()
    res = server.make_request("POST", "/v1/embeddings", data={
        "input": "I believe the meaning of life is",
    })
    assert res.status_code == 200
    assert len(res.body['data']) == 1
    assert 'embedding' in res.body['data'][0]
    assert len(res.body['data'][0]['embedding']) > 1

    # make sure embedding vector is normalized
    assert abs(sum([x ** 2 for x in res.body['data'][0]['embedding']]) - 1) < EPSILON


def test_embedding_pooling_mean_multiple():
    global server
    server.pooling = 'mean'
    server.start()
    res = server.make_request("POST", "/v1/embeddings", data={
        "input": [
            "I believe the meaning of life is",
            "Write a joke about AI",
            "This is a test",
        ],
    })
    assert res.status_code == 200
    assert len(res.body['data']) == 3
    for d in res.body['data']:
        assert 'embedding' in d
        assert len(d['embedding']) > 1


def test_embedding_pooling_none():
    global server
    server.pooling = 'none'
    server.start()
    res = server.make_request("POST", "/embeddings", data={
        "input": "hello hello hello",
    })
    assert res.status_code == 200
    assert 'embedding' in res.body[0]
    assert len(res.body[0]['embedding']) == 5 # 3 text tokens + 2 special

    # make sure embedding vector is not normalized
    for x in res.body[0]['embedding']:
        assert abs(sum([x ** 2 for x in x]) - 1) > EPSILON


def test_embedding_pooling_none_oai():
    global server
    server.pooling = 'none'
    server.start()
    res = server.make_request("POST", "/v1/embeddings", data={
        "input": "hello hello hello",
    })

    # /v1/embeddings does not support pooling type 'none'
    assert res.status_code == 400
    assert "error" in res.body


def test_embedding_openai_library_single():
    global server
    server.pooling = 'last'
    server.start()
    client = OpenAI(api_key="dummy", base_url=f"http://{server.server_host}:{server.server_port}/v1")
    res = client.embeddings.create(model="text-embedding-3-small", input="I believe the meaning of life is")
    assert len(res.data) == 1
    assert len(res.data[0].embedding) > 1


def test_embedding_openai_library_multiple():
    global server
    server.pooling = 'last'
    server.start()
    client = OpenAI(api_key="dummy", base_url=f"http://{server.server_host}:{server.server_port}/v1")
    res = client.embeddings.create(model="text-embedding-3-small", input=[
        "I believe the meaning of life is",
        "Write a joke about AI from a very long prompt which will not be truncated",
        "This is a test",
        "This is another test",
    ])
    assert len(res.data) == 4
    for d in res.data:
        assert len(d.embedding) > 1


def test_embedding_error_prompt_too_long():
    global server
    server.pooling = 'last'
    server.start()
    res = server.make_request("POST", "/v1/embeddings", data={
        "input": "This is a test " * 512,
    })
    assert res.status_code == 400
    assert "too large" in res.body["error"]["message"]


def test_same_prompt_give_same_result():
    server.pooling = 'last'
    server.start()
    res = server.make_request("POST", "/v1/embeddings", data={
        "input": [
            "I believe the meaning of life is",
            "I believe the meaning of life is",
            "I believe the meaning of life is",
            "I believe the meaning of life is",
            "I believe the meaning of life is",
        ],
    })
    assert res.status_code == 200
    assert len(res.body['data']) == 5
    for i in range(1, len(res.body['data'])):
        v0 = res.body['data'][0]['embedding']
        vi = res.body['data'][i]['embedding']
        for x, y in zip(v0, vi):
            assert abs(x - y) < EPSILON


@pytest.mark.parametrize(
    "content,n_tokens",
    [
        ("I believe the meaning of life is", 9),
        ("This is a test", 6),
    ]
)
def test_embedding_usage_single(content, n_tokens):
    global server
    server.start()
    res = server.make_request("POST", "/v1/embeddings", data={"input": content})
    assert res.status_code == 200
    assert res.body['usage']['prompt_tokens'] == res.body['usage']['total_tokens']
    assert res.body['usage']['prompt_tokens'] == n_tokens


def test_embedding_usage_multiple():
    global server
    server.start()
    res = server.make_request("POST", "/v1/embeddings", data={
        "input": [
            "I believe the meaning of life is",
            "I believe the meaning of life is",
        ],
    })
    assert res.status_code == 200
    assert res.body['usage']['prompt_tokens'] == res.body['usage']['total_tokens']
    assert res.body['usage']['prompt_tokens'] == 2 * 9


def test_embedding_openai_library_base64():
    server.start()
    test_input = "Test base64 embedding output"

    # get embedding in default format
    res = server.make_request("POST", "/v1/embeddings", data={
        "input": test_input
    })
    assert res.status_code == 200
    vec0 = res.body["data"][0]["embedding"]

    # get embedding in base64 format
    res = server.make_request("POST", "/v1/embeddings", data={
        "input": test_input,
        "encoding_format": "base64"
    })

    assert res.status_code == 200
    assert "data" in res.body
    assert len(res.body["data"]) == 1

    embedding_data = res.body["data"][0]
    assert "embedding" in embedding_data
    assert isinstance(embedding_data["embedding"], str)

    # Verify embedding is valid base64
    decoded = base64.b64decode(embedding_data["embedding"])
    # Verify decoded data can be converted back to float array
    float_count = len(decoded) // 4  # 4 bytes per float
    floats = struct.unpack(f'{float_count}f', decoded)
    assert len(floats) > 0
    assert all(isinstance(x, float) for x in floats)
    assert len(floats) == len(vec0)

    # make sure the decoded data is the same as the original
    for x, y in zip(floats, vec0):
        assert abs(x - y) < EPSILON


@pytest.mark.parametrize(
    "data",
    [
        {"input": []},
        {"input": True},
        {"input": "hello", "encoding_format": 1},
    ]
)
def test_embedding_invalid_request(data):
    global server
    server.pooling = 'last'
    server.start()
    res = server.make_request("POST", "/v1/embeddings", data=data)
    assert res.status_code == 400
    assert "error" in res.body
    assert res.body["error"]["type"] == "invalid_request_error"


POOL_TEXT = "Paris is the capital of France, and Berlin is the capital of Germany."


def get_token_rows(text: str) -> list[list[float]]:
    global server
    server.pooling = 'none'
    server.start()
    res = server.make_request("POST", "/embedding", data={"content": text})
    assert res.status_code == 200
    server.stop()
    return res.body[0]['embedding']


def pool_rows(rows: list[list[float]], tokens: list[int], pooling: str) -> list[float]:
    if pooling == 'cls':
        return rows[tokens[0]]
    if pooling == 'last':
        return rows[tokens[-1]]
    return [sum(rows[t][k] for t in tokens) / len(tokens) for k in range(len(rows[0]))]


def max_rel_diff(a: list[float], b: list[float]) -> float:
    return max(abs(x - y) for x, y in zip(a, b)) / max(abs(y) for y in b)


@pytest.mark.parametrize("pooling", ["mean", "cls", "last"])
def test_embedding_pool_groups(pooling: str):
    global server
    rows = get_token_rows(POOL_TEXT)
    n = len(rows)
    # one range, disjoint ranges, overlap with the other groups, the whole prompt
    groups = [[[1, 3]], [[2, 5], [7, 9]], [[1, 2], [4, 8]], [[0, n]]]
    server.pooling = pooling
    server.start()
    res = server.make_request("POST", "/embedding", data={"content": POOL_TEXT, "pool_groups": groups, "embd_normalize": -1})
    assert res.status_code == 200
    embd = res.body[0]['embedding']
    assert len(embd) == len(groups)
    for group, out in zip(groups, embd):
        tokens = sorted({t for start, end in group for t in range(start, end)})
        assert max_rel_diff(out, pool_rows(rows, tokens, pooling)) < 1e-3


def test_embedding_pool_groups_whole_prompt():
    global server
    server.pooling = 'mean'
    server.start()
    res = server.make_request("POST", "/embedding", data={"content": POOL_TEXT})
    assert res.status_code == 200
    ref = res.body[0]['embedding'][0]
    res = server.make_request("POST", "/tokenize", data={"content": POOL_TEXT, "add_special": True})
    n_tokens = len(res.body['tokens'])
    res = server.make_request("POST", "/embedding", data={"content": POOL_TEXT, "pool_groups": [[[0, n_tokens]]]})
    assert res.status_code == 200
    assert max_rel_diff(res.body[0]['embedding'][0], ref) < 1e-3


def test_embedding_pool_groups_byte():
    global server
    server.pooling = 'mean'
    server.start()
    n_tokens = len(server.make_request("POST", "/tokenize", data={"content": POOL_TEXT, "add_special": True}).body['tokens'])
    # [CLS] paris is the capital of france , and berlin ... [SEP]
    data = {"content": POOL_TEXT, "embd_normalize": -1}
    res_tok  = server.make_request("POST", "/embedding", data={**data, "pool_groups": [[[1, 2]], [[2, 3]], [[1, 3]], [[1, n_tokens - 1]]]})
    # "Paris", "is", "ris is" (rounded to the token start), the whole text
    res_byte = server.make_request("POST", "/embedding", data={**data, "pool_unit": "byte", "pool_groups": [[[0, 5]], [[6, 8]], [[2, 8]], [[0, len(POOL_TEXT)]]]})
    assert res_tok.status_code == 200
    assert res_byte.status_code == 200
    for a, b in zip(res_byte.body[0]['embedding'], res_tok.body[0]['embedding']):
        assert max_rel_diff(a, b) < 1e-5


@pytest.mark.parametrize(
    "pooling,endpoint,data",
    [
        ("none", "/embedding",    {"content": POOL_TEXT, "pool_groups": [[[0, 2]]]}),
        ("mean", "/v1/embeddings", {"input": POOL_TEXT, "pool_groups": [[[0, 2]]]}),
        ("mean", "/embedding",    {"content": [POOL_TEXT, POOL_TEXT], "pool_groups": [[[0, 2]]]}),
        ("mean", "/embedding",    {"content": POOL_TEXT, "pool_groups": []}),
        ("mean", "/embedding",    {"content": POOL_TEXT, "pool_groups": [[]]}),
        ("mean", "/embedding",    {"content": POOL_TEXT, "pool_groups": [[[2, 2]]]}),
        ("mean", "/embedding",    {"content": POOL_TEXT, "pool_groups": [[[0, 1000]]]}),
        ("mean", "/embedding",    {"content": POOL_TEXT, "pool_groups": [[[-1, 2]]]}),
        ("mean", "/embedding",    {"content": POOL_TEXT, "pool_groups": [[[0, 2, 3]]]}),
        ("mean", "/embedding",    {"content": POOL_TEXT, "pool_groups": [[[0, 2]]], "pool_unit": "word"}),
        ("mean", "/embedding",    {"content": [1, 2, 3], "pool_groups": [[[0, 2]]], "pool_unit": "byte"}),
        # 65 one-token spans
        ("mean", "/embedding",    {"content": "a " * 70, "pool_groups": [[[i, i + 1]] for i in range(65)]}),
    ]
)
def test_embedding_pool_groups_invalid(pooling: str, endpoint: str, data: dict):
    global server
    server.pooling = pooling
    server.start()
    res = server.make_request("POST", endpoint, data=data)
    assert res.status_code == 400
    assert res.body["error"]["type"] == "invalid_request_error"


def test_embedding_pool_groups_max_spans():
    global server
    server.pooling = 'mean'
    server.start()
    res = server.make_request("POST", "/embedding", data={"content": "a " * 70, "pool_groups": [[[i, i + 1]] for i in range(64)]})
    assert res.status_code == 200
    assert len(res.body[0]['embedding']) == 64
