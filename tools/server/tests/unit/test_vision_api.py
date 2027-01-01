import pytest
from utils import *
import base64
import io
import requests
import wave

pytestmark = pytest.mark.reuse_server

server: ServerProcess

def get_img_url(id: str) -> str:
    IMG_URL_0 = "https://huggingface.co/ggml-org-dev/tinygemma3-GGUF/resolve/main/test/11_truck.png"
    IMG_URL_1 = "https://huggingface.co/ggml-org-dev/tinygemma3-GGUF/resolve/main/test/91_cat.png"
    if id == "IMG_URL_0":
        return IMG_URL_0
    elif id == "IMG_URL_1":
        return IMG_URL_1
    elif id == "IMG_BASE64_URI_0":
        response = requests.get(IMG_URL_0)
        response.raise_for_status() # Raise an exception for bad status codes
        return "data:image/png;base64," + base64.b64encode(response.content).decode("utf-8")
    elif id == "IMG_BASE64_0":
        response = requests.get(IMG_URL_0)
        response.raise_for_status() # Raise an exception for bad status codes
        return base64.b64encode(response.content).decode("utf-8")
    elif id == "IMG_BASE64_URI_1":
        response = requests.get(IMG_URL_1)
        response.raise_for_status() # Raise an exception for bad status codes
        return "data:image/png;base64," + base64.b64encode(response.content).decode("utf-8")
    elif id == "IMG_BASE64_1":
        response = requests.get(IMG_URL_1)
        response.raise_for_status() # Raise an exception for bad status codes
        return base64.b64encode(response.content).decode("utf-8")
    else:
        return id

JSON_MULTIMODAL_KEY = "multimodal_data"
JSON_PROMPT_STRING_KEY = "prompt_string"

@pytest.fixture(autouse=True)
def create_server():
    global server
    os.environ['LLAMA_MEDIA_MARKER'] = '<__media__>'
    server = ServerPreset.tinygemma3()
    # the test images are on huggingface.co, which resolves to a private address on runners inside the HF network
    # test_vision_image_url_private_address covers the private address check
    server.media_allow_private_urls = True

def test_models_supports_multimodal_capability():
    global server
    server.start()
    res = server.make_request("GET", "/models", data={})
    assert res.status_code == 200
    model_info = res.body["models"][0]
    print(model_info)
    assert "completion" in model_info["capabilities"]
    assert "multimodal" in model_info["capabilities"]

def test_v1_models_supports_multimodal_capability():
    global server
    server.start()
    res = server.make_request("GET", "/v1/models", data={})
    assert res.status_code == 200
    model_info = res.body["models"][0]
    print(model_info)
    assert "completion" in model_info["capabilities"]
    assert "multimodal" in model_info["capabilities"]

@pytest.mark.parametrize(
    "prompt, image_url, success, re_content",
    [
        # test model is trained on CIFAR-10, but it's quite dumb due to small size
        ("What is this:\n", "IMG_URL_0",              True, "(cat)+"),
        ("What is this:\n", "IMG_BASE64_URI_0",       True, "(cat)+"),
        ("What is this:\n", "IMG_URL_1",              True, "(frog)+"),
        ("Test test\n",     "IMG_URL_1",              True, "(frog)+"), # test invalidate cache
        ("What is this:\n", "malformed",              False, None),
        ("What is this:\n", "https://google.com/404", False, None), # non-existent image
        ("What is this:\n", "https://ggml.ai",        False, None), # non-image data
        ("What is this:\n", "data:text/html;base64,aGVsbG8=", False, None), # unsupported data uri mime
        # TODO @ngxson : test with multiple images, no images and with audio
    ]
)
def test_vision_chat_completion(prompt, image_url, success, re_content):
    global server
    server.start()
    res = server.make_request("POST", "/chat/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {
                    "url": get_img_url(image_url),
                }},
            ]},
        ],
    })
    if success:
        assert res.status_code == 200
        choice = res.body["choices"][0]
        assert "assistant" == choice["message"]["role"]
        assert match_regex(re_content, choice["message"]["content"])
    else:
        assert res.status_code != 200


def make_wav_base64() -> str:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\0\0" * 1600)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


@pytest.mark.parametrize(
    "image_url, reason",
    [
        ("data:image/png;base64," + base64.b64encode(b"not an image").decode("utf-8"), "unsupported or invalid"),
        ("data:image/png;base64," + make_wav_base64(), "does not support audio input"),
    ]
)
def test_vision_chat_completion_decode_error(image_url, reason):
    global server
    server.start()
    res = server.make_request("POST", "/chat/completions", data={
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "What is this:\n"},
                {"type": "image_url", "image_url": {"url": image_url}},
            ]},
        ],
    })
    assert res.status_code == 400
    assert "Failed to load image or audio file" in res.body["error"]["message"]
    assert reason in res.body["error"]["message"]


@pytest.mark.parametrize("chat_input_special", [True, False])
def test_vision_chat_completion_input_special(chat_input_special):
    global server
    server.jinja = True
    server.chat_input_special = chat_input_special
    server.start()
    res = server.make_request("POST", "/chat/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "What is this:\n"},
                {"type": "image_url", "image_url": {
                    "url": get_img_url("IMG_URL_0"),
                }},
            ]},
        ],
    })
    assert res.status_code == 200
    choice = res.body["choices"][0]
    assert match_regex("(cat)+", choice["message"]["content"])
    # the prompt has no special tokens in user input, both paths must give the same tokens
    assert res.body["usage"]["prompt_tokens"] == 272


def test_vision_chat_completion_token_count():
    global server
    server.start()
    res = server.make_request("POST", "/chat/completions/input_tokens", data={
        "temperature": 0.0,
        "top_k": 1,
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "What is this:"},
                {"type": "image_url", "image_url": {
                    "url": get_img_url("IMG_URL_0"),
                }},
            ]},
        ],
    })
    assert res.status_code == 200
    assert res.body["input_tokens"] > 10


def test_vision_apply_template_completion():
    global server
    server.start()
    image = get_img_url("IMG_BASE64_0")
    res = server.make_request("POST", "/apply-template", data={
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "What is this:\n"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
        ]}],
    })
    assert res.status_code == 200, res.body
    prompt = res.body["prompt"]
    assert prompt.count(server.make_request("GET", "/props").body["media_marker"]) == 1
    res = server.make_request("POST", "/completion", data={
        "prompt": {"prompt_string": prompt, "multimodal_data": [image]},
        "n_predict": 1,
    })
    assert res.status_code == 200, res.body
    assert res.body["tokens_evaluated"] > 256


@pytest.mark.parametrize("n_images", [0, 1, 2])
def test_vision_chat_completion_media_marker_in_text(n_images: int):
    # the media marker from /props, typed in the user text, must be normal text, not a media slot
    global server
    server.n_slots = 1
    server.start()
    res = server.make_request("GET", "/props")
    assert res.status_code == 200
    marker = res.body["media_marker"]
    image = {"type": "image_url", "image_url": {"url": get_img_url("IMG_BASE64_URI_0")}}
    content = [{"type": "text", "text": f"props: {{\"media_marker\": \"{marker}\"}} {marker}"}] + [image] * n_images
    for path in ["/chat/completions", "/chat/completions/input_tokens"]:
        res = server.make_request("POST", path, data={
            "max_tokens": 4,
            "messages": [{"role": "user", "content": content}],
        })
        assert res.status_code == 200, res.body


@pytest.mark.parametrize("content_expr", [
    "m.content.replace('/think', '')",
    "m.content.replace('hello', 'hi')",
    "[m.content, 'x'] | join('\\n\\n')",
    "m.content.split('zzz') | join('zzz')",
])
def test_vision_chat_completion_template_string_ops(content_expr: str, tmp_path):
    # string ops in the template may drop the media mark, the media must still be found
    global server
    template = tmp_path / "template.jinja"
    template.write_text(
        "{%- for m in messages -%}<start_of_turn>{{ m.role }}\n{{ " + content_expr + " }}<end_of_turn>\n{%- endfor -%}"
        "{%- if add_generation_prompt -%}<start_of_turn>model\n{%- endif -%}"
    )
    server.jinja = True
    server.chat_template_file = str(template)
    server.start()
    image = {"type": "image_url", "image_url": {"url": get_img_url("IMG_BASE64_URI_0")}}
    for path in ["/chat/completions", "/chat/completions/input_tokens"]:
        res = server.make_request("POST", path, data={
            "max_tokens": 4,
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}, image]}],
        })
        assert res.status_code == 200, res.body


@pytest.mark.parametrize(
    "prompt, image_data, success, re_content",
    [
        # test model is trained on CIFAR-10, but it's quite dumb due to small size
        ("What is this: <__media__>\n", "IMG_BASE64_0",         True, "(cat)+|(automobile)+"),
        ("What is this: <__media__>\n", "IMG_BASE64_1",         True, "(frog)+"),
        ("What is this: <__media__>\n", "malformed",            False, None), # non-image data
        ("What is this:\n",             "",                     False, None), # empty string
    ]
)
def test_vision_completion(prompt, image_data, success, re_content):
    global server
    server.start()
    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "prompt": {
            JSON_PROMPT_STRING_KEY: prompt,
            JSON_MULTIMODAL_KEY: [ get_img_url(image_data) ],
        },
    })
    if success:
        assert res.status_code == 200
        content = res.body["content"]
        assert match_regex(re_content, content)
    else:
        assert res.status_code != 200


@pytest.mark.parametrize(
    "prompt, image_data, success",
    [
        # test model is trained on CIFAR-10, but it's quite dumb due to small size
        ("What is this: <__media__>\n", "IMG_BASE64_0",         True),
        ("What is this: <__media__>\n", "IMG_BASE64_1",         True),
        ("What is this: <__media__>\n", "malformed",            False), # non-image data
        ("What is this:\n",             "base64",               False), # non-image data
    ]
)
def test_vision_embeddings(prompt, image_data, success):
    global server
    server.server_embeddings = True
    server.n_batch = 512
    server.start()
    image_data = get_img_url(image_data)
    res = server.make_request("POST", "/embeddings", data={
        "content": [
            { JSON_PROMPT_STRING_KEY: prompt, JSON_MULTIMODAL_KEY: [ image_data ] },
            { JSON_PROMPT_STRING_KEY: prompt, JSON_MULTIMODAL_KEY: [ image_data ] },
            { JSON_PROMPT_STRING_KEY: prompt, },
        ],
    })
    if success:
        assert res.status_code == 200
        content = res.body
        # Ensure embeddings are stable when multimodal.
        assert content[0]['embedding'] == content[1]['embedding']
        # Ensure embeddings without multimodal but same prompt do not match multimodal embeddings.
        assert content[0]['embedding'] != content[2]['embedding']
    else:
        assert res.status_code != 200


def test_vision_embeddings_oai_content():
    global server
    server.server_embeddings = True
    server.pooling = 'mean'
    server.n_batch = 512
    server.start()
    res = server.make_request("POST", "/v1/embeddings", data={
        "input": [
            {"content": [
                {"type": "text", "text": "What is this: "},
                {"type": "image_url", "image_url": {"url": get_img_url("IMG_BASE64_URI_0")}},
                {"type": "text", "text": "\n"},
            ]},
            {JSON_PROMPT_STRING_KEY: "What is this: <__media__>\n", JSON_MULTIMODAL_KEY: [get_img_url("IMG_BASE64_0")]},
            "What is this: \n",
        ],
    })
    assert res.status_code == 200
    data = res.body["data"]
    assert len(data) == 3
    # same prompt and image in both formats
    assert data[0]["embedding"] == data[1]["embedding"]
    assert data[0]["embedding"] != data[2]["embedding"]


@pytest.mark.parametrize("allow_private", [False, True])
def test_vision_image_url_private_address(allow_private: bool):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    img = requests.get(get_img_url("IMG_URL_0")).content

    class ImageHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.end_headers()
            self.wfile.write(img)

        def log_message(self, format, *args):
            pass

    target = ThreadingHTTPServer(("127.0.0.1", 0), ImageHandler)
    threading.Thread(target=target.serve_forever, daemon=True).start()
    try:
        global server
        server.media_allow_private_urls = allow_private
        server.start()
        res = server.make_request("POST", "/chat/completions", data={
            "temperature": 0.0,
            "top_k": 1,
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "What is this:\n"},
                    {"type": "image_url", "image_url": {"url": f"http://127.0.0.1:{target.server_port}/img.png"}},
                ]},
            ],
        })
        assert res.status_code == (200 if allow_private else 400)
    finally:
        target.shutdown()
        target.server_close()


def get_ocr_image_part(name: str) -> dict:
    response = requests.get(f"https://huggingface.co/ggml-org-dev/small-test/resolve/main/test/{name}.png")
    response.raise_for_status()
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(response.content).decode("utf-8")}}


@pytest.mark.parametrize("name,text", [("hello_world", "HELLO WORLD"), ("invoice_2026", "Invoice 2026")])
def test_vision_ocr(name: str, text: str):
    # small-test reads black text on white in a common truetype font, the kind of image it is trained on
    global server
    server = ServerPreset.small_test()
    server.start()
    body = server.make_any_request("POST", "/v1/chat/completions", data={
        "max_tokens": 32,
        "messages": [{"role": "user", "content": [
            get_ocr_image_part(name),
            {"type": "text", "text": "What is written in this image?"},
        ]}],
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
    })
    content = body["choices"][0]["message"]["content"]
    assert text.lower() in content.lower(), f"expected {text!r} in {content!r}"


def test_vision_ocr_two_images():
    # both images in one message: small-test is trained on one image per message, so it only reads the year of the second one
    # "2026" is only in the second image, which proves that both images reach the model
    global server
    server = ServerPreset.small_test()
    server.start()
    body = server.make_any_request("POST", "/v1/chat/completions", data={
        "max_tokens": 64,
        "messages": [{"role": "user", "content": [
            get_ocr_image_part("hello_world"),
            get_ocr_image_part("invoice_2026"),
            {"type": "text", "text": "What is written in these two images?"},
        ]}],
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
    })
    content = body["choices"][0]["message"]["content"].lower()
    assert "hello world" in content and "2026" in content, f"expected the text of both images in {content!r}"
