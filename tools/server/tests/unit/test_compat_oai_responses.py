import pytest
from openai import OpenAI
from utils import *

server: ServerProcess

@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()

def test_responses_with_openai_library():
    global server
    server.start()
    client = OpenAI(api_key="dummy", base_url=f"http://{server.server_host}:{server.server_port}/v1")
    res = client.responses.create(
        model="gpt-4.1",
        input=[
            {"role": "system", "content": "You are a terse chatbot"},
            {"role": "user", "content": 'Respond with the word "okay" and nothing else.'},
        ],
        max_output_tokens=8,
        temperature=0.8,
        # Use the same deterministic short output as the streaming happy path.
        extra_body={"extra_params": {"grammar": 'root ::= "okay"'}},
    )
    assert res.id.startswith("resp_")
    assert res.output[0].id is not None
    assert res.output[0].id.startswith("msg_")
    # A short response must finish normally, not merely return some text at the cap.
    assert res.status == "completed"
    assert res.completed_at is not None
    assert res.incomplete_details is None
    assert 0 < res.usage.output_tokens < 8
    assert res.output_text == "okay"

def test_responses_stream_with_openai_library():
    global server
    server.start()
    client = OpenAI(api_key="dummy", base_url=f"http://{server.server_host}:{server.server_port}/v1")
    stream = client.responses.create(
        model="gpt-4.1",
        input=[
            {"role": "system", "content": "You are a terse chatbot"},
            {"role": "user", "content": 'Respond with the word "okay" and nothing else.'},
        ],
        max_output_tokens=8,
        temperature=0.8,
        stream=True,
        # Guarantee EOS before the cap; the tiny stories model does not follow instructions reliably.
        extra_body={"extra_params": {"grammar": 'root ::= "okay"'}},
    )

    gathered_text = ''
    resp_id = ''
    msg_id = ''
    terminal = []
    for r in stream:
        if r.type == "response.created":
            assert r.response.id.startswith("resp_")
            resp_id = r.response.id
        if r.type == "response.in_progress":
            assert r.response.id == resp_id
        if r.type == "response.output_item.added":
            assert r.item.id is not None
            assert r.item.id.startswith("msg_")
            msg_id = r.item.id
        if (r.type == "response.content_part.added" or
            r.type == "response.output_text.delta" or
            r.type == "response.output_text.done" or
            r.type == "response.content_part.done"):
            assert r.item_id == msg_id
        if r.type == "response.output_item.done":
            assert r.item.id == msg_id

        if r.type == "response.output_text.delta":
            gathered_text += r.delta
        if r.type in {"response.completed", "response.incomplete", "response.failed"}:
            terminal.append(r.type)
        if r.type == "response.completed":
            assert resp_id and r.response.id == resp_id
            assert msg_id and r.response.output[0].id == msg_id
            assert gathered_text == r.response.output_text
            assert r.response.output_text == "okay"
            # Verify EOS won over the same eight-token cap used by the cutoff test.
            assert 0 < r.response.usage.output_tokens < 8
            assert r.response.status == "completed"
            assert r.response.completed_at is not None
            assert r.response.incomplete_details is None

    assert terminal == ["response.completed"]
    assert r.type == terminal[0]


@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
def test_responses_max_output_tokens(stream):
    global server
    server.start()

    data = {
        "input": "Book",
        "max_output_tokens": 8,
        # Require more text than the token budget allows.
        "extra_params": {"grammar": 'root ::= "Suddenly"{64}'},
    }
    if stream:
        response = get_incomplete_response_from_stream(data)
    else:
        res = server.make_request("POST", "/v1/responses", data=data)
        assert res.status_code == 200
        response = res.body
    assert response["status"] == "incomplete"
    assert response["output"][0]["status"] == "incomplete"
    # The terminal response has a null timestamp, not a missing key.
    assert response["completed_at"] is None
    assert response["usage"]["output_tokens"] == 8
    assert response["incomplete_details"] == {"reason": "max_output_tokens"}


# These additional incomplete reasons are llama.cpp Responses extensions.
def test_responses_llama_context_limit():
    global server
    server.n_ctx = 256
    server.n_slots = 1
    server.enable_ctx_shift = False
    server.start()

    assert_llama_incomplete({
        "input": "Book",
        "max_output_tokens": 1024,
        # The context fills before the grammar can end or the output budget runs out.
        "extra_params": {"grammar": 'root ::= "Suddenly"{512}'},
    }, "context_limit")


@pytest.mark.parametrize("stop", [[], ["u"]], ids=["indentation-only", "stop-word-on-trimmed-line"])
def test_responses_llama_indentation_limit(stop):
    global server
    server.start()

    assert_llama_incomplete({
        "input": "Book",
        "max_output_tokens": 64,
        "temperature": 0,
        # The second line starts without the required two spaces.
        # A stop word on that discarded line must not turn this into a normal completion.
        "extra_params": {"grammar": r'root ::= "Hello\nSuddenly\nSure"', "n_indent": 2, "stop": stop},
    }, "indentation_limit")


def test_responses_token_limit_wins_over_indentation():
    global server
    server.start()

    data = {
        "input": "Book",
        "max_output_tokens": 64,
        "temperature": 0,
        # The first unindented token after the newline triggers the indentation limit.
        "extra_params": {"grammar": r'root ::= "Hello\nSuddenly\nSure"', "n_indent": 2},
    }
    indentation = get_incomplete_response_from_stream(data)
    assert indentation["incomplete_details"] == {"reason": "indentation_limit"}

    # End generation at the same token without assuming a tokenizer-specific count.
    cap = indentation["usage"]["output_tokens"]
    assert 0 < cap < data["max_output_tokens"]
    capped = {**data, "max_output_tokens": cap}
    res = server.make_request("POST", "/v1/responses", data=capped)
    assert res.status_code == 200
    # The token cap wins, but indentation must still remove the offending line.
    assert res.body["output"][0]["content"][0]["text"] == "Hello\n"
    for response in (res.body, get_incomplete_response_from_stream(capped)):
        assert response["usage"]["output_tokens"] == cap
        assert response["incomplete_details"] == {"reason": "max_output_tokens"}


def assert_llama_incomplete(data, reason):
    res = server.make_request("POST", "/v1/responses", data=data)
    # A cutoff returns partial output, not an HTTP error.
    assert res.status_code == 200
    for response in (res.body, get_incomplete_response_from_stream(data)):
        # Rule out an exhausted output budget or a rejection before sampling.
        assert 0 < response["usage"]["output_tokens"] < data["max_output_tokens"]
        # Both transports must distinguish this cutoff from normal completion.
        assert response["status"] == "incomplete"
        # Both transports must report the exact llama.cpp reason.
        assert response["incomplete_details"] == {"reason": reason}


def assert_output_items_in_sequence(events):
    open_items = []
    for event in events:
        if event["type"] == "response.output_item.added":
            # an output item must be done before the next one is added
            assert open_items == [], f"{event['item']['type']} added while {open_items} still open"
            open_items.append(event["output_index"])
        elif event["type"] == "response.output_item.done":
            assert open_items == [event["output_index"]]
            open_items.pop()
    assert open_items == []
    done_items = [event["item"] for event in events if event["type"] == "response.output_item.done"]
    assert done_items == events[-1]["response"]["output"]


def test_responses_stream_finishes_reasoning_before_message():
    global server
    server.jinja = True
    server.chat_template_file = "../../../models/templates/Qwen-Qwen3-0.6B.jinja"
    server.reasoning_format = "deepseek"
    server.start()
    events = list(server.make_stream_request("POST", "/v1/responses", data={
        "input": "Say hi.",
        "max_output_tokens": 32,
        "stream": True,
        "extra_params": {"grammar": 'root ::= "<think>" [a-z ]{3,8} "</think>" "okay"'},
    }))
    assert events[-1]["type"] == "response.completed"
    assert [item["type"] for item in events[-1]["response"]["output"]] == ["reasoning", "message"]
    assert_output_items_in_sequence(events)


def test_responses_stream_finishes_each_function_call_before_the_next():
    global server
    server = ServerPreset.small_test()
    server.start()
    events = list(server.make_stream_request("POST", "/v1/responses", data={
        "input": "What is the weather in Paris and in Rome?",
        "max_output_tokens": 400,
        "temperature": 0.0,
        "stream": True,
        "tool_choice": "required",
        "parallel_tool_calls": True,
        "tools": [{
            "type": "function",
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
            },
        }],
    }))
    assert events[-1]["type"] == "response.completed"
    assert [item["type"] for item in events[-1]["response"]["output"]] == ["function_call", "function_call"]
    assert_output_items_in_sequence(events)


def get_incomplete_response_from_stream(data):
    events = list(server.make_stream_request("POST", "/v1/responses", data={**data, "stream": True}))
    terminal = [event["type"] for event in events if event["type"] in {
        "response.completed", "response.incomplete", "response.failed",
    }]
    # Require exactly one terminal event, at the end of the stream.
    assert terminal == ["response.incomplete"]
    assert events[-1]["type"] == "response.incomplete"
    response = events[-1]["response"]
    # The terminal event and its embedded response must agree.
    assert response["status"] == "incomplete"
    return response


def test_responses_stream_with_llama_telemetry():
    global server
    server.n_ctx = 256
    server.n_batch = 32
    server.n_slots = 1
    server.start()

    saw_progress = False
    saw_delta_timings = False
    incomplete = None

    res = server.make_stream_request("POST", "/responses", data={
        "input": "This is a test" * 10,
        "max_output_tokens": 8,
        "temperature": 0.8,
        "stream": True,
        "timings_per_token": True,
        "return_progress": True,
    })

    for data in res:
        if "prompt_progress" in data:
            assert data["type"] == "response.in_progress"
            assert data["prompt_progress"]["total"] > 0
            assert data["prompt_progress"]["processed"] >= data["prompt_progress"]["cache"]
            saw_progress = True
        if "timings" in data:
            assert "prompt_per_second" in data["timings"]
            assert "predicted_per_second" in data["timings"]
            if data["type"] == "response.output_text.delta":
                saw_delta_timings = True
        if data["type"] == "response.incomplete":
            incomplete = data

    assert saw_progress
    assert saw_delta_timings
    assert incomplete is not None
    assert "usage" in incomplete["response"]
    assert "timings" in incomplete
