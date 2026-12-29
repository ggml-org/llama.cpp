#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# type: ignore[reportUnusedImport]

import signal
import subprocess
import os
import http.client
import socket
import io
import math
import struct
import wave

TMP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tmp")
import re
import json
from json import JSONDecodeError
import sys
import requests
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import (
    Any,
    Callable,
    ContextManager,
    Iterable,
    Iterator,
    List,
    Literal,
    Tuple,
    Set,
)
from re import RegexFlag
import wget


DEFAULT_HTTP_TIMEOUT = 600

# per-request timeout, a hung server fails the test instead of stalling the CI for hours
DEFAULT_REQUEST_TIMEOUT = 600

# timeout of the reachability probe of the LAN address
LAN_PROBE_TIMEOUT = 5


class ServerResponse:
    headers: dict
    status_code: int
    body: dict | Any


class ServerError(Exception):
    def __init__(self, code, body):
        self.code = code
        self.body = body


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, sock_path: str, timeout: float | None = None):
        super().__init__("localhost", timeout=timeout)
        self.sock_path = sock_path

    def connect(self):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self.sock_path)
        self.sock = sock


class ServerProcess:
    # default options
    debug: bool = False
    server_port: int = 8080
    server_host: str = "127.0.0.1"
    model_hf_repo: str | None = "ggml-org-dev/stories260K"
    model_hf_file: str | None = "stories260K.gguf"
    model_alias: str = "tinyllama-2"
    temperature: float = 0.8
    seed: int = 42
    offline: bool = False

    # custom options
    model_alias: str | None = None
    model_tags: str | None = None
    model_url: str | None = None
    model_file: str | None = None
    model_draft: str | None = None
    model_draft_hf_repo: str | None = None
    n_threads: int | None = None
    n_gpu_layer: int | None = None
    no_op_offload: bool = False
    n_batch: int | None = None
    n_ubatch: int | None = None
    n_ctx: int | None = None
    n_ga: int | None = None
    n_ga_w: int | None = None
    n_predict: int | None = None
    reverse_prompt: str | None = None
    n_prompts: int | None = 0
    slot_save_path: str | None = None
    id_slot: int | None = None
    cache_prompt: bool | None = None
    n_slots: int | None = None
    ctk: str | None = None
    ctv: str | None = None
    ctkd: str | None = None
    fa: str | None = None
    server_continuous_batching: bool | None = False
    server_embeddings: bool | None = False
    server_reranking: bool | None = False
    server_metrics: bool | None = False
    kv_unified: bool | None = False
    swa_full: bool | None = False
    server_slots: bool | None = False
    pooling: str | None = None
    api_key: str | None = None
    models_dir: str | None = None
    models_max: int | None = None
    models_memory_margin: int | None = None
    models_preset: str | None = None
    no_models_autoload: bool | None = None
    lora_files: List[str] | None = None
    enable_ctx_shift: int | None = False
    spec_type: str | None = None
    spec_draft_n_min: int | None = None
    spec_draft_n_max: int | None = None
    spec_draft_n_ubatch: int | None = None
    spec_draft_n_gpu_layer: int | None = None
    spec_synth_len: float | None = None
    spec_synth_rates: List[float] | None = None
    no_ui: bool | None = None
    jinja: bool | None = None
    reasoning_format: Literal['deepseek', 'none', 'nothink'] | None = None
    reasoning: Literal['on', 'off', 'auto'] | None = None
    chat_template: str | None = None
    chat_template_file: str | None = None
    prompt_hints: Literal['on', 'off'] | None = None
    chat_input_special: bool | None = None
    json_schema: str | None = None
    server_path: str | None = None
    mmproj_url: str | None = None
    no_mmproj: bool | None = None
    media_path: str | None = None
    sleep_idle_seconds: int | None = None
    cache_ram: int | None = None
    checkpoint_min_step: int | None = None
    cache_disk: str | None = None
    cache_disk_max_size: int | None = None
    cache_disk_min_tokens: int | None = None
    override_kv: str | None = None
    no_cache_idle_slots: bool = False
    no_kv_unified_preempt: bool = False
    log_path: str | None = None
    ui_mcp_proxy: bool = False
    ui_mcp_proxy_allow_private_urls: bool = False
    media_allow_private_urls: bool = False
    allow_unauthenticated_tools: bool = False
    backend_sampling: bool = False
    gcp_compat: bool = False
    server_tools: str | None = None
    server_tools_runtime: str | None = None
    mcp_servers_config: str | None = None
    mcp_servers_json: str | None = None
    cors_origins: str | None = None
    cors_credentials: bool | None = None
    llama_cache: str | None = None
    llama_home: str | None = None  # where the service keeps its files
    service_sock: str | None = None
    share_console: bool = False  # Windows: console control events only reach a server on the console of the tests
    # keep the process running after the test, a later start() with the same config uses it again
    # set per test by conftest.py from the reuse_server / fresh_server markers
    reuse: bool = False

    # session variables
    process: subprocess.Popen | None = None

    def __init__(self):
        if "N_GPU_LAYERS" in os.environ:
            self.n_gpu_layer = int(os.environ["N_GPU_LAYERS"])
        if "DEBUG" in os.environ:
            self.debug = True
        if "PORT" in os.environ:
            self.server_port = int(os.environ["PORT"])
        self.external_server = "DEBUG_EXTERNAL" in os.environ

    def start(self, timeout_seconds: int = DEFAULT_HTTP_TIMEOUT) -> None:
        global shared_server
        env = {
            **os.environ,
            "LLAMA_SERVER_DEBUG_FAKE_TIMING": "1",
        }
        if self.llama_cache is not None:
            env["LLAMA_CACHE"] = self.llama_cache
        elif "LLAMA_CACHE" not in os.environ:
            env["LLAMA_CACHE"] = "tmp"
        if self.llama_home is not None:
            os.makedirs(self.llama_home, exist_ok=True)
            env["LLAMA_HOME"] = os.path.abspath(self.llama_home)
        if self.external_server:
            print(f"[external_server]: Assuming external server running on {self.server_host}:{self.server_port}")
            return
        if self.server_path is not None:
            server_path = self.server_path
        elif "LLAMA_SERVER_BIN_PATH" in os.environ:
            server_path = os.environ["LLAMA_SERVER_BIN_PATH"]
        elif os.name == "nt":
            server_path = "../../../build/bin/Release/llama-server.exe"
        else:
            server_path = "../../../build/bin/llama-server"
        server_args = [
            "--port",
            self.server_port,
            "--temp",
            self.temperature,
            "--seed",
            self.seed,
        ]
        server_args.extend(["--host", self.server_host])
        if self.offline:
            server_args.append("--offline")
        if self.model_file:
            server_args.extend(["--model", self.model_file])
        if self.model_url:
            server_args.extend(["--model-url", self.model_url])
        if self.model_draft:
            server_args.extend(["--model-draft", self.model_draft])
        if self.model_draft_hf_repo:
            server_args.extend(["--hf-repo-draft", self.model_draft_hf_repo])
        if self.model_hf_repo:
            server_args.extend(["--hf-repo", self.model_hf_repo])
        if self.model_hf_file:
            server_args.extend(["--hf-file", self.model_hf_file])
        if self.models_dir:
            server_args.extend(["--models-dir", self.models_dir])
        if self.models_max is not None:
            server_args.extend(["--models-max", self.models_max])
        if self.models_memory_margin is not None:
            server_args.extend(["--models-memory-margin", self.models_memory_margin])
        if self.models_preset:
            server_args.extend(["--models-preset", self.models_preset])
        if self.service_sock:
            server_args.extend(["--service-sock", self.service_sock])
        if self.cors_origins:
            server_args.extend(["--cors-origins", self.cors_origins])
        if self.cors_credentials is not None:
            server_args.append("--cors-credentials" if self.cors_credentials else "--no-cors-credentials")
        if self.n_batch:
            server_args.extend(["--batch-size", self.n_batch])
        if self.n_ubatch:
            server_args.extend(["--ubatch-size", self.n_ubatch])
        if self.n_threads:
            server_args.extend(["--threads", self.n_threads])
        if self.n_gpu_layer is not None:
            server_args.extend(["--n-gpu-layers", self.n_gpu_layer])
        if self.no_op_offload:
            server_args.append("--no-op-offload")
        if self.server_continuous_batching:
            server_args.append("--cont-batching")
        if self.server_embeddings:
            server_args.append("--embedding")
        if self.server_reranking:
            server_args.append("--reranking")
        if self.server_metrics:
            server_args.append("--metrics")
        if self.kv_unified:
            server_args.append("--kv-unified")
        if self.swa_full:
            server_args.append("--swa-full")
        if self.server_slots:
            server_args.append("--slots")
        else:
            server_args.append("--no-slots")
        if self.pooling:
            server_args.extend(["--pooling", self.pooling])
        if self.model_alias:
            server_args.extend(["--alias", self.model_alias])
        if self.model_tags:
            server_args.extend(["--tags", self.model_tags])
        if self.n_ctx:
            server_args.extend(["--ctx-size", self.n_ctx])
        if self.n_slots:
            server_args.extend(["--parallel", self.n_slots])
        if self.ctk:
            server_args.extend(["-ctk", self.ctk])
        if self.ctv:
            server_args.extend(["-ctv", self.ctv])
        if self.ctkd:
            server_args.extend(["-ctkd", self.ctkd])
        if self.fa is not None:
            server_args.extend(["-fa", self.fa])
        if self.n_predict:
            server_args.extend(["--n-predict", self.n_predict])
        if self.reverse_prompt is not None:
            server_args.extend(["--reverse-prompt", self.reverse_prompt])
        if self.slot_save_path:
            server_args.extend(["--slot-save-path", self.slot_save_path])
        if self.n_ga:
            server_args.extend(["--grp-attn-n", self.n_ga])
        if self.n_ga_w:
            server_args.extend(["--grp-attn-w", self.n_ga_w])
        if self.debug:
            server_args.append("--verbose")
        if self.lora_files:
            for lora_file in self.lora_files:
                server_args.extend(["--lora", lora_file])
        if self.enable_ctx_shift:
            server_args.append("--context-shift")
        if self.spec_type:
            server_args.extend(["--spec-type", self.spec_type])
        if self.api_key:
            server_args.extend(["--api-key", self.api_key])
        if self.spec_draft_n_max:
            server_args.extend(["--spec-draft-n-max", self.spec_draft_n_max])
        if self.spec_draft_n_min:
            server_args.extend(["--spec-draft-n-min", self.spec_draft_n_min])
        if self.spec_draft_n_ubatch:
            server_args.extend(["--spec-draft-n-ubatch", self.spec_draft_n_ubatch])
        if self.spec_draft_n_gpu_layer:
            server_args.extend(["--spec-draft-ngl", self.spec_draft_n_gpu_layer])
        if self.spec_synth_len is not None:
            server_args.extend(["--spec-synth-len", self.spec_synth_len])
        if self.spec_synth_rates is not None:
            rates = ",".join(str(rate) for rate in self.spec_synth_rates)
            server_args.extend(["--spec-synth-rates", rates])
        if self.no_ui:
            server_args.append("--no-ui")
        if self.no_models_autoload:
            server_args.append("--no-models-autoload")
        if self.jinja:
            server_args.append("--jinja")
        else:
            server_args.append("--no-jinja")
        if self.reasoning_format is not None:
            server_args.extend(("--reasoning-format", self.reasoning_format))
        if self.reasoning is not None:
            server_args.extend(("--reasoning", self.reasoning))
        if self.chat_template:
            server_args.extend(["--chat-template", self.chat_template])
        if self.chat_template_file:
            server_args.extend(["--chat-template-file", self.chat_template_file])
        if self.prompt_hints:
            server_args.extend(["--prompt-hints", self.prompt_hints])
        if self.chat_input_special is not None:
            server_args.append("--chat-input-special" if self.chat_input_special else "--no-chat-input-special")
        if self.json_schema:
            server_args.extend(["--json-schema", self.json_schema])
        if self.mmproj_url:
            server_args.extend(["--mmproj-url", self.mmproj_url])
        if self.no_mmproj:
            server_args.append("--no-mmproj")
        if self.media_path:
            server_args.extend(["--media-path", self.media_path])
        if self.sleep_idle_seconds is not None:
            server_args.extend(["--sleep-idle-seconds", self.sleep_idle_seconds])
        if self.cache_ram is not None:
            server_args.extend(["--cache-ram", self.cache_ram])
        if self.checkpoint_min_step is not None:
            server_args.extend(["--checkpoint-min-step", self.checkpoint_min_step])
        if self.cache_disk is not None:
            server_args.extend(["--cache-disk", self.cache_disk])
        if self.cache_disk_max_size is not None:
            server_args.extend(["--cache-disk-max-size", self.cache_disk_max_size])
        if self.cache_disk_min_tokens is not None:
            server_args.extend(["--cache-disk-min-tokens", self.cache_disk_min_tokens])
        if self.override_kv:
            server_args.extend(["--override-kv", self.override_kv])
        if self.no_cache_idle_slots:
            server_args.append("--no-cache-idle-slots")
        if self.no_kv_unified_preempt:
            server_args.append("--no-kv-unified-preempt")
        if self.ui_mcp_proxy:
            server_args.append("--ui-mcp-proxy")
        if self.ui_mcp_proxy_allow_private_urls:
            server_args.append("--ui-mcp-proxy-allow-private-urls")
        if self.media_allow_private_urls:
            server_args.append("--media-allow-private-urls")
        if self.allow_unauthenticated_tools:
            server_args.append("--allow-unauthenticated-tools")
        if self.server_tools:
            server_args.extend(["--tools", self.server_tools])
        if self.server_tools_runtime:
            server_args.extend(["--tools-runtime", self.server_tools_runtime])
        if self.mcp_servers_config:
            server_args.extend(["--mcp-servers-config", self.mcp_servers_config])
        if self.mcp_servers_json:
            server_args.extend(["--mcp-servers-json", self.mcp_servers_json])
        if self.backend_sampling:
            server_args.append("--backend_sampling")
        if self.gcp_compat:
            env["AIP_MODE"] = "PREDICTION"
            env["AIP_HTTP_PORT"] = str(self.server_port)

        args = [str(arg) for arg in [server_path, *server_args]]

        # the log file belongs to one test, do not share it
        reuse = self.reuse and not self.log_path
        reuse_key = (tuple(args), tuple(sorted((k, v) for k, v in env.items() if k != "PYTEST_CURRENT_TEST")))
        if reuse and self._adopt_shared_server(reuse_key):
            print(f"tests: reusing server pid={self.process.pid}")
            return
        # all servers of a worker use the same port
        stop_shared_server()

        print(f"tests: starting server with: {' '.join(args)}")

        flags = 0
        if "nt" == os.name:
            flags |= subprocess.CREATE_NEW_PROCESS_GROUP
            if not self.share_console:
                flags |= subprocess.DETACHED_PROCESS
                flags |= subprocess.CREATE_NO_WINDOW

        if self.log_path:
            self._log = open(self.log_path, "w")
        else:
            self._log = sys.stdout

        self.process = subprocess.Popen(
            [str(arg) for arg in [server_path, *server_args]],
            creationflags=flags,
            stdout=self._log,
            stderr=self._log if self._log != sys.stdout else sys.stdout,
            env=env,
        )
        server_instances.add(self)

        print(f"server pid={self.process.pid}, pytest pid={os.getpid()}")

        # wait for server to start
        start_time = time.time()
        last_print_time = start_time
        while time.time() - start_time < timeout_seconds:
            try:
                response = self.make_request("GET", "/health", headers={
                    "Authorization": f"Bearer {self.api_key}" if self.api_key else None
                })
                if response.status_code == 200:
                    self.ready = True
                    if reuse:
                        shared_server = SharedServer(reuse_key, self.process)
                        server_instances.discard(self)
                    return  # server is ready
            except Exception as e:
                pass
            # Check if process died
            if self.process.poll() is not None:
                raise RuntimeError(f"Server process died with return code {self.process.returncode}")

            if time.time() - last_print_time >= 1.0:
                print(f"Waiting for server to start...")
                last_print_time = time.time()
            time.sleep(0.01)
        raise TimeoutError(f"Server did not start within {timeout_seconds} seconds")

    def stop(self) -> None:
        if self.external_server:
            print("[external_server]: Not stopping external server")
            return
        if self in server_instances:
            server_instances.remove(self)
        if shared_server is not None and self.process is shared_server.process:
            # keep it running for the next test
            self.process = None
            return
        if self.process:
            terminate_process(self.process, ctrl_break=self.share_console)
            self.process = None
        if hasattr(self, '_log') and self._log != sys.stdout:
            self._log.close()

    def _adopt_shared_server(self, reuse_key: tuple) -> bool:
        if shared_server is None or shared_server.key != reuse_key or shared_server.process.poll() is not None:
            return False
        self.process = shared_server.process
        try:
            response = self.make_request("GET", "/health", headers={
                "Authorization": f"Bearer {self.api_key}" if self.api_key else None
            }, timeout=5)
            if response.status_code == 200:
                self.ready = True
                return True
        except Exception:
            pass
        self.process = None
        return False

    def make_url(self, path: str, host: str | None = None) -> str:
        if host is None:
            host = self.server_host.split(",")[0].strip()
            # a wildcard bind cannot be connected to on Windows
            host = {"0.0.0.0": "127.0.0.1", "::": "[::1]"}.get(host, host)
        return f"http://{host}:{self.server_port}{path}"

    def make_request(
        self,
        method: str,
        path: str,
        data: dict | Any | None = None,
        headers: dict | None = None,
        timeout: float | None = DEFAULT_REQUEST_TIMEOUT,
        host: str | None = None,
    ) -> ServerResponse:
        url = self.make_url(path, host)
        parse_body = False
        if method == "GET":
            response = requests.get(url, headers=headers, timeout=timeout)
            parse_body = True
        elif method == "POST":
            response = requests.post(url, headers=headers, json=data, timeout=timeout)
            parse_body = True
        elif method == "DELETE":
            response = requests.delete(url, headers=headers, timeout=timeout)
            parse_body = True
        elif method == "OPTIONS":
            response = requests.options(url, headers=headers, timeout=timeout)
        else:
            raise ValueError(f"Unimplemented method: {method}")
        result = ServerResponse()
        result.headers = dict(response.headers)
        result.status_code = response.status_code
        if parse_body:
            try:
                result.body = response.json()
            except (JSONDecodeError, requests.exceptions.JSONDecodeError):
                result.body = response.text
        else:
            result.body = None
        print("Response from server", json.dumps(result.body, indent=2))
        return result

    def make_sock_request(
        self,
        method: str,
        path: str,
        data: dict | None = None,
        timeout: float | None = DEFAULT_REQUEST_TIMEOUT,
    ) -> ServerResponse:
        """ a request over the service UNIX socket (--service-sock) """
        assert self.service_sock is not None
        conn = _UnixHTTPConnection(self.service_sock, timeout=timeout)
        body = json.dumps(data).encode() if data is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        conn.request(method, path, body=body, headers=headers)
        response = conn.getresponse()
        result = ServerResponse()
        result.headers = dict(response.getheaders())
        result.status_code = response.status
        text = response.read().decode("utf-8")
        conn.close()
        try:
            result.body = json.loads(text)
        except JSONDecodeError:
            result.body = text
        print("Response from service socket", json.dumps(result.body, indent=2))
        return result

    def make_stream_request(
        self,
        method: str,
        path: str,
        data: dict | None = None,
        headers: dict | None = None,
        host: str | None = None,
    ) -> Iterator[dict]:
        url = self.make_url(path, host)
        if method == "POST":
            response = requests.post(url, headers=headers, json=data, stream=True)
        else:
            raise ValueError(f"Unimplemented method: {method}")
        if response.status_code != 200:
            raise ServerError(response.status_code, response.json())
        for line_bytes in response.iter_lines():
            line = line_bytes.decode("utf-8")
            if '[DONE]' in line:
                break
            elif line.startswith('data: '):
                data = json.loads(line[6:])
                print("Partial response from server", json.dumps(data, indent=2))
                yield data

    def make_any_request(
        self,
        method: str,
        path: str,
        data: dict | None = None,
        headers: dict | None = None,
        timeout: float | None = DEFAULT_REQUEST_TIMEOUT,
    ) -> dict:
        stream = data.get('stream', False)
        if stream:
            content: list[str] = []
            reasoning_content: list[str] = []
            tool_calls: list[dict] = []
            finish_reason: Optional[str] = None

            content_parts = 0
            reasoning_content_parts = 0
            tool_call_parts = 0
            arguments_parts = 0

            for chunk in self.make_stream_request(method, path, data, headers):
                if chunk['choices']:
                    assert len(chunk['choices']) == 1, f'Expected 1 choice, got {len(chunk["choices"])}'
                    choice = chunk['choices'][0]
                    if choice['delta'].get('content') is not None:
                        assert len(choice['delta']['content']) > 0, f'Expected non empty content delta!'
                        content.append(choice['delta']['content'])
                        content_parts += 1
                    if choice['delta'].get('reasoning_content') is not None:
                        assert len(choice['delta']['reasoning_content']) > 0, f'Expected non empty reasoning_content delta!'
                        reasoning_content.append(choice['delta']['reasoning_content'])
                        reasoning_content_parts += 1
                    if choice['delta'].get('finish_reason') is not None:
                        finish_reason = choice['delta']['finish_reason']
                    for tc in choice['delta'].get('tool_calls', []):
                        if 'function' not in tc:
                            raise ValueError(f"Expected function type, got {tc['type']}")
                        if tc['index'] >= len(tool_calls):
                            assert 'id' in tc
                            assert tc.get('type') == 'function'
                            assert 'function' in tc and 'name' in tc['function'] and len(tc['function']['name']) > 0, \
                                f"Expected function call with name, got {tc.get('function')}"
                            tool_calls.append(dict(
                                id="",
                                type="function",
                                function=dict(
                                    name="",
                                    arguments="",
                                )
                            ))
                        tool_call = tool_calls[tc['index']]
                        if tc.get('id') is not None:
                            tool_call['id'] = tc['id']
                        fct = tc['function']
                        assert 'id' not in fct, f"Function call should not have id: {fct}"
                        if fct.get('name') is not None:
                            tool_call['function']['name'] = tool_call['function'].get('name', '') + fct['name']
                        if fct.get('arguments') is not None:
                            tool_call['function']['arguments'] += fct['arguments']
                            arguments_parts += 1
                        tool_call_parts += 1
                else:
                    # When `include_usage` is True (the default), we expect the last chunk of the stream
                    # immediately preceding the `data: [DONE]` message to contain a `choices` field with an empty array
                    # and a `usage` field containing the usage statistics (n.b., llama-server also returns `timings` in
                    # the last chunk)
                    assert 'usage' in chunk, f"Expected finish_reason in chunk: {chunk}"
                    assert 'timings' in chunk, f"Expected finish_reason in chunk: {chunk}"
            print(f'Streamed response had {content_parts} content parts, {reasoning_content_parts} reasoning_content parts, {tool_call_parts} tool call parts incl. {arguments_parts} arguments parts')
            result = dict(
                choices=[
                    dict(
                        index=0,
                        finish_reason=finish_reason,
                        message=dict(
                            role='assistant',
                            content=''.join(content) if content else None,
                            reasoning_content=''.join(reasoning_content) if reasoning_content else None,
                            tool_calls=tool_calls if tool_calls else None,
                        ),
                    )
                ],
            )
            print("Final response from server", json.dumps(result, indent=2))
            return result
        else:
            response = self.make_request(method, path, data, headers, timeout=timeout)
            assert response.status_code == 200, f"Server returned error: {response.status_code}"
            return response.body



server_instances: Set[ServerProcess] = set()


class SharedServer:
    def __init__(self, key: tuple, process: subprocess.Popen):
        self.key = key
        self.process = process


shared_server: SharedServer | None = None


def terminate_process(process: subprocess.Popen, ctrl_break: bool = False) -> None:
    print(f"Stopping server with pid={process.pid}")
    # terminate() kills the process on Windows, the console event lets the server shut down cleanly
    if sys.platform == "win32" and ctrl_break:
        process.send_signal(signal.CTRL_BREAK_EVENT)
    else:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        print(f"Server pid={process.pid} did not terminate in time, killing")
        process.kill()
        process.wait(timeout=5)
    except Exception as e:
        print(f"Error waiting for server: {e}")


def stop_shared_server() -> None:
    global shared_server
    if shared_server is None:
        return
    server, shared_server = shared_server, None
    terminate_process(server.process)

# tiny decision models for the /v1/systemone tests, by decision type, see ServerPreset.tinydecision()
TINY_DECISION_MODELS = {
    "lfm3-d1":                 "ggml-org-dev/tiny-d1-2B-for-testing-GGUF:Q4_0",
    "lfm3-d1-omni":            "ggml-org-dev/tiny-d1-Omni-2B-for-testing-GGUF:Q4_0",
    "lfm2-d1":                 "ggml-org-dev/tiny-d1-3B-for-testing-GGUF:Q4_0",
    "lfm2-d1-omni":            "ggml-org-dev/tiny-d1-omni-600M-for-testing-GGUF:Q4_0",
    "lev":                     "ggml-org-dev/tiny-lev-for-testing-GGUF:Q4_0",
    "kev":                     "ggml-org-dev/tiny-kev-4b-for-testing-GGUF:Q4_0",
    "nimble":                  "ggml-org-dev/tiny-Bespoke-Nimble-9B-v3-for-testing-GGUF:Q4_0",
    "pplx-decider":            "ggml-org-dev/tiny-pplx-decider-v1-27b-for-testing-GGUF:Q4_0",
    "vllm-d3":                 "ggml-org-dev/tiny-d3-nano-for-testing-GGUF:Q4_0",
    "h2o-lightning":           "ggml-org-dev/tiny-h2o-lightning-4b-for-testing-GGUF:Q4_0",
    "vllm-decision2":          "ggml-org-dev/tiny-Decision-2.0-Kai-0.6B-for-testing-GGUF:Q4_0",
    "granite-switch":          "ggml-org-dev/tiny-granite-switch-4.1-8b-for-testing-GGUF:Q4_0",
    "clef":                    "ggml-org-dev/tiny-clef-for-testing-GGUF:Q4_0",
    "clef-omni":               "ggml-org-dev/tiny-clef-omni-for-testing-GGUF:Q4_0",
    "nemotron-decision":       "ggml-org-dev/tiny-nemotron-decision-for-testing-GGUF:Q4_0",
    "openbmb-minicpm-ocr-jev": "ggml-org-dev/tiny-MiniCPM-OCR-Jev-for-testing-GGUF:Q4_0",
}


class ServerPreset:
    @staticmethod
    def load_all() -> None:
        """ Load all server presets to ensure model files are cached. """
        servers: List[ServerProcess] = [
            method()
            for name, method in ServerPreset.__dict__.items()
            if callable(method) and name not in ("load_all", "tinydecision")
        ]
        servers += [ServerPreset.tinydecision(decision_type) for decision_type in TINY_DECISION_MODELS]
        for server in servers:
            server.offline = False
            server.start()
            server.stop()

    @staticmethod
    def tinyllama2() -> ServerProcess:
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        server.model_hf_repo = "ggml-org-dev/test-model-stories260K"
        server.model_hf_file = None
        server.model_alias = "tinyllama-2"
        server.n_ctx = 512
        server.n_batch = 32
        server.n_slots = 2
        server.n_predict = 64
        server.seed = 42
        return server

    @staticmethod
    def bert_bge_small() -> ServerProcess:
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        server.model_hf_repo = "ggml-org-dev/bert-bge-small-GGUF"
        server.model_hf_file = "ggml-model-f16.gguf"
        server.model_alias = "bert-bge-small"
        server.n_ctx = 512
        server.n_batch = 128
        server.n_ubatch = 128
        server.n_slots = 2
        server.seed = 42
        server.server_embeddings = True
        return server

    @staticmethod
    def bert_bge_small_with_fa() -> ServerProcess:
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        server.model_hf_repo = "ggml-org-dev/bert-bge-small-GGUF"
        server.model_hf_file = "ggml-model-f16.gguf"
        server.model_alias = "bert-bge-small"
        server.n_ctx = 1024
        server.n_batch = 300
        server.n_ubatch = 300
        server.n_slots = 2
        server.fa = "on"
        server.seed = 42
        server.server_embeddings = True
        return server

    @staticmethod
    def tinyllama_infill() -> ServerProcess:
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        server.model_hf_repo = "ggml-org-dev/test-model-stories260K-infill"
        server.model_hf_file = None
        server.model_alias = "tinyllama-infill"
        server.n_ctx = 2048
        server.n_batch = 1024
        server.n_slots = 1
        server.n_predict = 64
        server.temperature = 0.0
        server.seed = 42
        return server

    @staticmethod
    def stories15m_moe() -> ServerProcess:
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        server.model_hf_repo = "ggml-org-dev/stories15M_MOE"
        server.model_hf_file = "stories15M_MOE-F16.gguf"
        server.model_alias = "stories15m-moe"
        server.n_ctx = 2048
        server.n_batch = 1024
        server.n_slots = 1
        server.n_predict = 64
        server.temperature = 0.0
        server.seed = 42
        return server

    @staticmethod
    def jina_reranker_tiny() -> ServerProcess:
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        server.model_hf_repo = "ggml-org-dev/jina-reranker-v1-tiny-en-GGUF"
        server.model_hf_file = "ggml-model-f16.gguf"
        server.model_alias = "jina-reranker"
        server.n_ctx = 512
        server.n_batch = 512
        server.n_slots = 1
        server.seed = 42
        server.server_reranking = True
        return server

    @staticmethod
    def tinylaya() -> ServerProcess:
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        local_model = os.environ.get("TINYLAYA_LOCAL_MODEL")
        server.model_hf_file = None
        if local_model:
            server.model_file = local_model
            server.model_hf_repo = None
        else:
            server.model_hf_repo = "ggml-org-dev/tinylaya-for-testing-gguf"
        server.n_ctx = 1024
        server.n_batch = 512
        server.n_ubatch = 512
        server.n_slots = 2
        server.seed = 42
        return server

    @staticmethod
    def tinyopenjev() -> ServerProcess:
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        # mmproj is already provided by HF registry API
        server.model_hf_file = None
        server.model_hf_repo = "ggml-org-dev/tinyopenjev-for-testing-gguf:Q8_0"
        server.n_ctx = 4096
        server.n_batch = 512
        server.n_slots = 4
        server.seed = 42
        return server

    @staticmethod
    def tinydecision(decision_type: str) -> ServerProcess:
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        # mmproj is already provided by HF registry API
        server.model_hf_file = None
        server.model_hf_repo = TINY_DECISION_MODELS[decision_type]
        server.n_ctx = 4096
        # non-causal models: the whole prompt must fit in one ubatch
        server.n_batch = 1024
        server.n_ubatch = 1024
        server.n_slots = 2
        server.seed = 42
        return server

    @staticmethod
    def tinygemma3() -> ServerProcess:
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        # mmproj is already provided by HF registry API
        server.model_hf_file = None
        server.model_hf_repo = "ggml-org-dev/tinygemma3-GGUF:Q8_0"
        server.model_alias = "tinygemma3"
        server.n_ctx = 1024
        server.n_batch = 512
        server.n_slots = 2
        server.n_predict = 4
        server.seed = 42
        return server

    @staticmethod
    def tinylfm2() -> ServerProcess:
        # hybrid (recurrent + attention) memory: context checkpoints, and the KV cache can be shifted
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        server.model_hf_file = None
        server.model_hf_repo = "ggml-org-dev/LFM2-test-ci-80M"
        server.model_alias = "tinylfm2"
        server.n_ctx = 4096
        server.n_batch = 512
        server.n_slots = 1
        server.n_predict = 16
        server.seed = 42
        return server

    @staticmethod
    def tinylfm3omni() -> ServerProcess:
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        # mmproj is already provided by HF registry API
        server.model_hf_file = None
        server.model_hf_repo = "ggml-org-dev/tinyLFM3-Omni-for-testing-gguf:Q2_K"
        server.model_alias = "tinylfm3omni"
        server.n_ctx = 1024
        server.n_batch = 512
        server.n_slots = 1
        server.seed = 42
        return server

    @staticmethod
    def tinypockettts() -> ServerProcess:
        # tts only, with voice cloning
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        # mmproj is already provided by HF registry API
        server.model_hf_file = None
        server.model_hf_repo = "ggml-org-dev/tinyPocketTTS-for-testing-gguf:Q8_0"
        server.model_alias = "tinypockettts"
        server.n_ctx = 1024
        server.n_batch = 512
        server.n_slots = 1
        server.seed = 42
        return server

    @staticmethod
    def tinyvoxtralrt() -> ServerProcess:
        # live transcription only, no chat
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        # mmproj is already provided by HF registry API
        server.model_hf_file = None
        server.model_hf_repo = "ggml-org-dev/tinyVoxtral-Realtime-for-testing-gguf:Q8_0"
        server.model_alias = "tinyvoxtralrt"
        server.n_ctx = 1024
        server.n_batch = 512
        server.n_slots = 1
        server.seed = 42
        return server

    @staticmethod
    def small_test() -> ServerProcess:
        # ~95M Qwen3.5 based VLM with MTP head: chat, tool calling, OCR and draft-mtp in one fixture
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        # mmproj is already provided by HF registry API
        server.model_hf_file = None
        server.model_hf_repo = "ggml-org-dev/small-test:F16"
        server.model_alias = "small-test"
        server.jinja = True
        server.n_ctx = 8192
        server.n_batch = 2048
        server.n_slots = 2
        server.n_predict = 512
        server.seed = 42
        return server

    @staticmethod
    def router() -> ServerProcess:
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        # router server has no models
        server.model_file = None
        server.model_alias = None
        server.model_hf_repo = None
        server.model_hf_file = None
        server.n_ctx = 1024
        server.n_batch = 16
        server.n_slots = 1
        server.n_predict = 16
        server.seed = 42
        return server


def parallel_function_calls(function_list: List[Tuple[Callable[..., Any], Tuple[Any, ...]]]) -> List[Any]:
    """
    Run multiple functions in parallel and return results in the same order as calls. Equivalent to Promise.all in JS.

    Example usage:

    results = parallel_function_calls([
        (func1, (arg1, arg2)),
        (func2, (arg3, arg4)),
    ])
    """
    results = [None] * len(function_list)
    exceptions = []

    def worker(index, func, args):
        try:
            result = func(*args)
            results[index] = result
        except Exception as e:
            exceptions.append((index, str(e)))

    with ThreadPoolExecutor() as executor:
        futures = []
        for i, (func, args) in enumerate(function_list):
            future = executor.submit(worker, i, func, args)
            futures.append(future)

        # Wait for all futures to complete
        for future in as_completed(futures):
            pass

    # Check if there were any exceptions
    if exceptions:
        print("Exceptions occurred:")
        for index, error in exceptions:
            print(f"Function at index {index}: {error}")

    return results


def match_regex(regex: str, text: str) -> bool:
    return (
        re.compile(
            regex, flags=RegexFlag.IGNORECASE | RegexFlag.MULTILINE | RegexFlag.DOTALL
        ).search(text)
        is not None
    )


def download_file(url: str, output_file_path: str | None = None) -> str:
    """
    Download a file from a URL to a local path. If the file already exists, it will not be downloaded again.

    output_file_path is the local path to save the downloaded file. If not provided, the file will be saved in the root directory.

    Returns the local path of the downloaded file.
    """
    file_name = url.split('/').pop()
    output_file = f'./tmp/{file_name}' if output_file_path is None else output_file_path
    if not os.path.exists(output_file):
        print(f"Downloading {url} to {output_file}")
        wget.download(url, out=output_file)
        print(f"Done downloading to {output_file}")
    else:
        print(f"File already exists at {output_file}")
    return output_file


def get_lan_ip(server: ServerProcess) -> str | None:
    # address of the interface that routes outside, no packet is sent
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))
            ip = s.getsockname()[0]
    except OSError:
        return None
    if ip.startswith("127."):
        return None
    # a host can fail to reach its own LAN address (firewall, VPN, system proxy)
    try:
        requests.get(server.make_url("/health", host=ip), timeout=LAN_PROBE_TIMEOUT)
    except requests.exceptions.RequestException:
        return None
    return ip


def is_slow_test_allowed():
    return os.environ.get("SLOW_TESTS") == "1" or os.environ.get("SLOW_TESTS") == "ON"


def make_pcm16(seconds: float = 1.0, rate: int = 16000, freq: float = 440.0) -> bytes:
    """ sine tone as raw PCM16 mono samples """
    n = int(seconds * rate)
    return struct.pack(f"<{n}h", *(int(0.3 * 32767 * math.sin(2 * math.pi * freq * i / rate)) for i in range(n)))


def make_wav(seconds: float = 1.0, rate: int = 16000, freq: float = 440.0) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(make_pcm16(seconds, rate, freq))
    return buf.getvalue()
