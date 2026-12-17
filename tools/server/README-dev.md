# llama-server Development Documentation

This document provides an in-depth technical overview of `llama-server`, intended for maintainers and contributors.

If you are an end user consuming `llama-server` as a product, please refer to the main [README](./README.md) instead.

## Scope of features

In-scope types of feature:

- Backend:
    - Basic inference features: text completion, embeddings output
    - Chat-oriented features: chat completion, tool calling
    - Third-party API compatibility, e.g. OAI-compat, Anthropic-compat
    - Multimodal input/output
    - Memory management: save/load state, context checkpoints
    - Model management
    - Features that are required by Llama Chat
- Frontend:
    - Chat-oriented features, example: basic chat, image upload, edit messages
    - Agentic features, example: MCP
    - Model management

Note: For security reasons, features that require reading or writing external files must be **disabled by default**. This covers features like: MCP, model save/load

Out-of-scope features:

- Backend:
    - Features that expose the internal state of the model to the API, example: getting the intermediate activation from API. This is because llama.cpp doesn't support a stable API for doing this, and relying on `eval_callback` can make it complicated to maintain as this API is not intended to be used in multi-sequence setup.
    - Model-specific features. All API calls and features must remain model-agnostic.
- Frontend:
    - Third-party plugins, it is costly to maintain a public plugin API for such features. Instead, users can make their own MCP server for their needs.
    - Customizable themes, it is also costly to maintain. While we do focus on the aesthetic, we try to achieve this by perfecting a small set of themes.
    - Browser-specific features, example: [Chrome's built-in AI API](https://developer.chrome.com/docs/ai/built-in-apis).

## Backend

### Overview

The server supports two primary operating modes:

- **Inference mode**: The default mode for performing inference with a single loaded GGUF model.
- **Router mode**: Enables management of multiple inference server instances behind a single API endpoint. Requests are automatically routed to the appropriate backend instance based on the requested model.

The core architecture consists of the following components:

- `server_context`: Holds the primary inference state, including the main `llama_context` and all active slots.
- `server_slot`: An abstraction over a single “sequence” in llama.cpp, responsible for managing individual parallel inference requests.
- `server_routes`: Middleware layer between `server_context` and the HTTP interface; handles JSON parsing/formatting and request routing logic.
- `server_http_context`: Implements the HTTP server using `cpp-httplib`.
- `server_queue`: Thread-safe queue used by HTTP workers to submit new tasks to `server_context`.
- `server_response`: Thread-safe queue used by `server_context` to return results to HTTP workers.
- `server_response_reader`: Higher-level wrapper around the two queues above for cleaner code.
- `server_task`: Unit of work pushed into `server_queue`.
- `server_task_result`: Unit of result pushed into `server_response`.
- `server_tokens`: Unified representation of token sequences (supports both text and multimodal tokens); used by `server_task` and `server_slot`.
- `server_prompt_checkpoint`: For recurrent (e.g., RWKV) and SWA models, stores snapshots of KV cache state. Enables reuse when subsequent requests share the same prompt prefix, saving redundant computation.
- `server_models`: Standalone component for managing multiple backend instances (used in router mode). It is completely independent of `server_context`.
- `stream_session_manager`: process wide owner of resumable SSE stream sessions, keyed by conversation id. A file-static singleton inside `server-stream.cpp`, driven through `server_stream_session_manager_start/stop`. Backs the replay buffer that lets a client reattach to a generation after an HTTP disconnect. See the "Resumable streaming" section below.

```mermaid
graph TD
    API_User <--> server_http_context
    server_http_context <-- router mode --> server_models
    server_http_context <-- inference mode --> server_routes
    server_routes -- server_task --> server_queue
    subgraph server_context
        server_queue --> server_slot
        server_slot -- server_task_result --> server_response
        server_slot[multiple server_slot]
    end
    server_response --> server_routes
```

### Batching

The server context maintains a single batch shared across all slots. When `update_slots()` is invoked, the system iterates through all active slots to populate this batch. For each slot, either a generated token from the previous decoding step or available prompt tokens are added to the batch.

Batching constraints apply: slots can only be batched together if they share compatible configurations. For instance, slots using a specific LoRA adapter can be batched with each other, but not with slots using a different LoRA adapter or no adapter at all.

Once the batch reaches capacity or all slots have been processed, `llama_decode` is called to execute the inference. This operation represents the primary computational bottleneck in `update_slots()`.

Following decoding, the system either retrieves embeddings or samples the next token using `common_sampler_sample`. If a slot has remaining prompt tokens to process, it yields until the next `update_slots()` iteration.

### Thread Management

`server_context` runs on a dedicated single thread. Because it is single-threaded, heavy post-processing (especially after token generation) should be avoided, as it directly impacts multi-sequence throughput.

Each incoming HTTP request is handled by its own thread managed by the HTTP library. The following operations are performed in HTTP worker threads:

- JSON request parsing
- Chat template application
- Tokenization
- Conversion of `server_task_result` into final JSON response
- Error formatting into JSON
- Tracking of partial/incremental responses (e.g., streaming tool calls or reasoning steps)

**Best practices to follow:**

- All JSON formatting and chat template logic must stay in the HTTP layer.
- Avoid passing raw JSON between the HTTP layer and `server_slot`. Instead, parse everything into native C++ types as early as possible.

### Example trace of a request

Here is an example trace of an API request for text completion:

- A request arrives at the HTTP layer.
- The request is routed to the corresponding handler inside `server_routes`. In this case, `handle_completions_impl` is invoked.
- The handler parses the input request, constructs a new `server_task`, and passes it to `server_res_generator`.
- `server_res_generator` creates a new `task_result_state` for each task:
    - `task_result_state` stays in the HTTP layer, responsible for keeping track of the current state of the response (e.g., parsing tool calls or thinking messages).
    - `server_task` is moved into `server_queue` inside `server_context`.
- `server_context` launches the task by moving it into an available slot (see `launch_slot_with_task()`).
- `update_slot()` processes the task as described in the "Batching" section above.
- Results may be sent using `send_partial_response` or `send_final_response`, which creates a new `server_task_result` and pushes it to the response queue.
- At the same time, `server_res_generator` listens to the response queue and retrieves this response.
- As the response is stateless, `server_res_generator` calls `response->update()` to update the response with the current state.
- `server_res_generator` then calls `response->to_json()` and passes the response to the HTTP layer.

### Resumable streaming (SSE replay buffer)

By default a streaming generation is bound to its HTTP socket: when the socket drops (refresh, tab close, mobile background, transient network) the generation aborts and the live stream is lost. This feature keeps the generation running server side and lets a client reattach.

It is opt in via the `X-Conversation-Id` header on `POST /v1/chat/completions`. Without the header the OAI strict path is unchanged. The conversation id is the only identity end to end (server map key, client localStorage key, route path), with an optional `::model` suffix for direct routing in router mode.

The feature lives entirely in `server-stream.{h,cpp}` and rests on three types:

- `stream_session`: a bounded ring buffer (4 MiB cap, oldest bytes drop first) plus a condvar. `append` pushes raw SSE bytes, `read_from` drains from any offset and blocks for live bytes or finalize, `finalize` wakes readers, `cancel` sets the flag the producer polls. One conv maps to at most one live session.
- `stream_session_manager`: a file-static singleton (`g_stream_sessions`) inside `server-stream.cpp`, owns all sessions keyed by conv id, enforces the one conv one session invariant via `create_or_replace`, and runs a GC thread that drops completed sessions past their TTL. Exposed to main only through `server_stream_session_manager_start/stop`.
- `stream_pipe_producer` / `stream_pipe_consumer`: the write and read ends. The producer owns the session lifetime and finalizes it on destruction; the consumer is read only and never finalizes, so a reader detaching cannot kill a running generation.

The implementation is hidden in `server-stream.cpp` (pimpl). The header exposes only the route handler factories, the `server_res_spipe` response base, `server_stream_conv_id_from_headers` and the GC lifecycle; the session, manager, consumer and the `server_stream_create_spipe` factory stay in the `.cpp`.

Producer side: `server_res_generator` extends `server_res_spipe`, which keeps all spipe logic out of the generic `server_http_res`. `set_req` attaches a producer when the header is present, and the wrapped `next` tees each chunk into the ring before the socket, so a chunk lost to a dead wire is already buffered. While attached, `should_stop` ignores peer disconnect: only a `DELETE` stops generation. On an early peer drop, `on_complete` drains the tail into the ring on the http worker.

Lifetime safety: the session holds no back reference to the response, so `spipe` is a plain `unique_ptr` touched only by the http worker. `cancel` raises an atomic the producer polls; the producer finalizes the session from its destructor, which also runs `~server_response_reader::stop()` to cancel the generation at the queue level. A `DELETE` stops work by raising the flag and letting the worker unwind.

Consumer side: `GET /v1/stream?conv_id=<id>&from=N` opens a `text/event-stream` that replays buffered bytes from offset `N` and blocks for live bytes, so the browser reattaches like a fresh EventSource. An offset below the dropped prefix returns 400.

Routes:

- `GET /v1/stream?conv_id=<id>&from=N`: replay or live reattach. The id travels in the query string because it can embed a model name containing slashes.
- `POST /v1/streams/lookup` with `{"conversation_ids": [...]}`: returns session status only for ids the caller already owns. There is no listing route, so live sessions cannot be enumerated (an earlier `GET /v1/streams` was removed for exactly this reason).
- `DELETE /v1/stream?conv_id=<id>`: explicit Stop, idempotent (`evict_and_cancel`).

Router mode binds the same paths to proxy handlers. A `conv_id -> child` map (`conv_models`), populated when a POST is routed, resolves the owning child in one lookup with no polling. The lookup groups ids per child; GET and DELETE proxy straight to the owner. This loopback REST hop is expected to move to a websocket IPC later, swapping only the transport.

Lifecycle: `server_stream_session_manager_start()` runs in main after common init, `server_stream_session_manager_stop()` runs first in `clean_up()` and finalizes every live session so no reader hangs. Reader blocking and the post drop drain both run on httplib worker threads, which block on a condvar rather than spin.

| Constant | Value | Role |
| --- | --- | --- |
| `STREAM_SESSION_TTL_SECONDS` | 300 | retention of a completed session before GC |
| `STREAM_SESSION_MAX_BYTES` | 4 MiB | ring cap per session |
| `STREAM_SESSION_GC_INTERVAL_SECONDS` | 60 | GC tick |
| `STREAM_READ_WAKE_INTERVAL_MS` | 200 | read_from wake to recheck should_stop |
| `STREAM_LOOKUP_TIMEOUT_MS` | 250 | router to child loopback budget |

```mermaid
graph TD
    Client -- "POST + X-Conversation-Id" --> RG[server_res_generator]
    RG -- attach --> Prod[stream_pipe_producer]
    Prod -- "write, drain on peer drop" --> Sess
    subgraph g_stream_sessions
        Sess[stream_session: ring buffer, 4 MiB]
        GC[GC thread] -- drop after TTL --> Sess
    end
    Sess -- read_from offset --> Cons[stream_pipe_consumer]
    Cons -- "GET /v1/stream?conv_id=id&from=N" --> Client
    DEL[DELETE /v1/stream?conv_id=id] -- evict_and_cancel --> Sess
```

The diagram shows the buffer touch points. The live wire (chunks streamed to the original client during a normal generation) is the producer's default output, described under "Producer side" above.

### Testing

`llama-server` includes an automated test suite based on `pytest`.

The framework automatically starts a `llama-server` instance, sends requests, and validates responses.

For detailed instructions, see the [test documentation](./tests/README.md).

### Agent sessions

See [tools/agent](../agent/README.md) for the architecture, why we share the loop between native code and WASM, and [how pairing works](../agent/README.md#authentication).

[server-agent.cpp](server-agent.cpp) maps each `/agent/ws` connection to a client of [agent_native_sessions](../agent/agent-native-sessions.h). In router mode, only the router registers the agent routes. Loading or unloading a model doesn't affect the lifetime of a conversation. A standalone single-model server owns its sessions directly. Both use their own chat completions endpoint for inference.

#### Authentication

`/agent/ws`, `POST /agent/token` and all `/agent/devices` routes require `Authorization: Bearer <agent-key>` or a paired browser cookie. The inference API key doesn't grant agent access.

| Request | What it does |
|---|---|
| `GET /agent/status` | Returns `authenticated` for the browser cookie, `paired` for the server and a `startup` ID that changes on restart. |
| `POST /agent/token` | Returns `{"token":"..."}` for pairing another browser. The token works once and expires in 5 minutes. |
| `POST /agent/auth` | Exchanges the raw token in the request body for a 366-day `HttpOnly`, `SameSite=Strict` cookie scoped to `/agent/`. |
| `GET /agent/devices` | Returns an array of `{id, user_agent, created_at, last_seen, expires_at, current}`. Times are Unix seconds. `current` identifies the requesting browser and is false for bearer authentication. |
| `DELETE /agent/devices/:id` | Revokes one browser and closes its WebSockets. Returns `{"revoked":true}` or 404 for an unknown ID. |
| `DELETE /agent/devices` | Revokes all browsers including the caller and invalidates outstanding pairing codes. Returns `{"revoked":true}`. |

Put the token in the UI URL fragment `#agent-pair=<token>`. The UI removes the fragment before it exchanges the token. Don't put the agent key in the URL.

#### WebSocket protocol

Send one JSON object per text frame. Responses contain the same `id` and either `result` or `error.message`. Notifications have no `id`. For example, use the `result.id` from the first request as `session` in the next two:

```jsonl
{"id":1,"method":"session.create","params":{"model":"my-model"}}
{"id":2,"method":"session.subscribe","params":{"session":"...","since":0}}
{"id":3,"method":"session.send","params":{"session":"...","content":"Hello"}}
```

All methods except `session.list` and `session.create` take a `session` ID in `params`. The ID is optional for `session.tools`.

| Method | Parameters and behavior |
|---|---|
| `session.list` | Returns conversation metadata, including the current `head` and latest `seq`. |
| `session.create` | Optional `title`, `model`, `system`, `auto_compact` and `compaction_prompt`. Returns the new conversation's metadata. |
| `session.update` | Change `title`, `archived` or `auto_compact`. Changing the `model`, branch `head` or `compaction_prompt` requires an idle session. |
| `session.delete` | Delete an idle conversation and its files. |
| `session.subscribe` | Replay messages after `since` (default `0`), then send a snapshot and live events. |
| `session.unsubscribe` | Stop receiving events for this session on this connection. The run continues. |
| `session.tools` | List the session's tool definitions. Omit `session` to discover the configured tools, including stdio MCP tools, without creating a conversation. |
| `session.send` | Send `content` (a string or an array of message parts). Returns `item`, the inbox ID. Optional `delivery`, `sampling` and `tools` are described below. |
| `session.inbox.update` | Change a pending `item`'s `delivery` to `steer` or `queue`. |
| `session.inbox.cancel` | Remove a pending `item` before delivery. |
| `session.cancel` | Stop the current run. Closing the socket only disconnects the client. |
| `session.permission` | Answer a pending permission request with its `id` and an `option`. |
| `session.permissions.reset` | Clear all remembered tool decisions for this conversation. |
| `session.compact` | Summarize an idle conversation. |

#### Events and reconnects

All clients receive `session.updated` and `session.deleted`. Subscribers also receive `session.event` with `params.session`, `params.type` and `params.data`.

On reconnect, pass the `seq` of the last `message` you stored as `since`. Don't use the latest `seq` from `session.list`: it may include messages you haven't received yet. After replay, the `snapshot` contains `metadata`, pending `inbox` items, `partial` output and the outstanding `permission` request, if any. Replace the old partial output with the snapshot before applying live deltas.

#### Sending messages

```json
{"id":4,"method":"session.send","params":{"session":"...","content":"Check CMakeLists.txt","delivery":"queue","sampling":{"temperature":0.2,"top_k":20},"tools":["read_file"]}}
```

`steer` (default) adds a message to the current run before the next inference, after any tool results. It inherits the current run's settings. `queue` starts a separate run with its own settings. The sampling parameters and tool selection apply to every inference in that run. Omit `tools` for all configured tools, or send `[]` for none. Unknown or duplicate tool names are rejected.

For a `permission` event, copy `params.data.id` into `params.id` of the reply. The outer `id` still identifies the WebSocket request:

```json
{"id":5,"method":"session.permission","params":{"session":"...","id":"...","option":"allow_once"}}
```

Use `allow_once` or `reject_once` for one call. `allow_always` and `reject_always` persist per conversation and tool across server restarts.

Automatic compaction is on by default. An empty `compaction_prompt` selects the core's default prompt. The summary is a synthetic message with `compaction_kept`, the number of recent steps retained after it. The original messages stay in history.

### Router mode: how child <--> router communicates

Upon spawning a new child process using `subprocess`, both child and router listen to the stdout/stderr (combined)

For the direction from child to router:
- Generic messages are logs, it will be forwarded to router's stdout
- Special state update messages are prefixed by `cmd_child_to_router:state:`, followed by a JSON. See `server_models::handle_child_state` for more

For the direction from router to child:
- When server sends `cmd_router_to_child:exit`, the child should exit gracefully --> if after `DEFAULT_STOP_TIMEOUT` and the child is still running, force-kill it

### Model management API (router mode)

Model management API was added via PR [#23976](https://github.com/ggml-org/llama.cpp/pull/23976)

The main goal of this API is to allow downloading models and/or removing models from Llama Chat. It relies on the model cache infrastructure under the hood to manage the list of models dynamically.

Instead of building everything from the ground up (like what most AI agents will do when you ask them to implement a similar feature), we built on top of existing, already well-engineered components inside the codebase:
- Model cache infrastructure as mentioned above (`common/download.h`)
- Server response queue (`server-queue.h`). We use this feature to broadcast events to SSE clients.
- Server router thread management (`server-models.h`). We re-use the same thread model that is used for managing subprocess life cycle, except that we don't create a new subprocess, but launch the download right inside the thread.

The flow for downloading a new model:
- POST request comes in --> `post_router_models` --> validation
- A new `llama-server` subprocess will be spawned with the `SERVER_ROLE_DOWNLOAD` role (see `server_role_type` in `server-common.h`)
- Child process runs the download and report status back to router via stdin/out
- If a stop request comes in, the router asks the child process to stop (same mechanism as running a model in child process)
- Otherwise, upon completion, we call `load_models()` to refresh the list of models

### Service socket (`llama service`)

The service is the router with a second `server_http_context` bound to a UNIX socket (`--service-sock`, see `server-service.{h,cpp}`). The socket serves the router routes without the API key or API prefix, plus `/service/*`. Only the socket serves `/service/*`. The socket file lives in the data directory (`~/.llama` or `$LLAMA_HOME`, created with `0700` permissions on POSIX), and on Unix the server sets the socket mode to `0600` before accepting requests.

With the agent enabled, `llama agent` calls `POST /service/agent` for the browser URL and a single-use token. `llama agent --reset` calls `DELETE /service/agent` to revoke all browser devices and pending tokens. Both handlers share the HTTP agent's authentication state. The CLI never needs the agent key for these requests.

`POST /service/spawn` goes to `server_models::spawn()`:
- the args are parsed with `common_preset_context::load_from_args()`, the router-reserved options are dropped (`ROUTER_RESERVED_ARGS`), and the result is merged over the router's own args, so the request wins
- the model is registered with `SERVER_MODEL_SOURCE_SPAWNED` and is evicted like any other model. A reload keeps it while it runs, and after an eviction too: `mark_evicted()` sets `meta.evicted`, so `on_child_exit()` keeps the spawned entry (args, cwd, env) instead of restoring the shadow
- if an entry of that name exists (for ex. the cached model), it is kept in `instance_t::shadow` and restored by `on_child_exit()`
- the cwd and the whitelisted env of the request are stored in the meta (`spawn_cwd`, `spawn_env`) and applied by `load()`, so a later autoload of the same entry runs it the same way

Each child's stderr lines go through `server_models::on_child_log()` into a `server_log_ring` (one per instance, 2000 lines), which `GET /service/logs` drains.

`llama serve` (`llama_serve()` in `app/service.cpp`) runs the service in the foreground, like `llama service run`, when it has no model or when `-hf` names a preset repo. An option that prints something and exits (`--help`, ...) takes the same path and exits before the service starts. A router started by the `llama` binary starts its children with the hidden `llama serve-child`, which always runs `llama_server()`, so a child never goes through the service. With a model, `llama serve` starts the service if needed, posts the args, the cwd and `server_models_spawn_env()` to `/service/spawn`, and follows `/service/logs` until the model exits.

That stream is opened with `lease=1` and counted per model in `server_service_leases`. Ctrl+C only exits the process: the service sees the stream end, whatever the reason (Ctrl+C, closed terminal, crash), and unloads the model when no other stream holds it.

`llama serve` passes router options to the service it starts. It sets `check_router_options` on `/service/spawn` so the router compares the requested options with its effective settings, including defaults and environment variables. `/service/status` reports support for this check without exposing the settings.

`llama service start` spawns `llama service run --detached` with `common_subproc` and waits until `/service/status` answers with the pid of the lock file. The detached process calls `setsid()` (POSIX) and redirects its stdio to `service.log` before running `llama_server()`; on Windows `subprocess_option_no_window` keeps it off the console. `service.lock` is held with `common_file_lock` for the life of the process: it decides which process is the service before anything binds, and the OS releases it when the process dies, so a crash or a reused pid never blocks the next start. `server_service_running()` probes it by taking it for an instant, hence the retries before telling that it is held. The lock file `service.json` (pid, port, url, sock, build, args) only describes the running service: it is written once the listeners are up and removed by `clean_up()`; `llama service stop` posts `/service/stop`, waits for `service.lock` to be released and kills the pid after 30 s.

### Sleep mode

Sleep mode was initially introduced in PR [#18228](https://github.com/ggml-org/llama.cpp/pull/18228). The main idea is to have:
- `server_queue` keeping track of the idle timeout
- When the timeout is detected, `server_queue` signals to `server_context_impl` that it should go into sleep
- `server_context_impl` frees all `llama_context` and `mtmd_context`

Compared to simply exiting the whole process, this approach allows accessing some read-only endpoints during sleep, while also handling wakeup-on-request. Any inference request will wake the server up.

Call stack on entering sleeping:
- `server_queue::start_loop` (main thread) sees no task for `idle_sleep_ms` --> `sleeping = true`
- `cb0(true)` --> `server_routes::update_cached_responses`
    - snapshots `/props`, `/models` and metrics; the model is still alive here
- `cb1(true)` --> `server_context_impl::handle_sleeping_state`
    - `callback_state(SERVER_STATE_SLEEPING)` --> reported to router in child mode
    - `destroy()` --> frees `llama_context` and `mtmd_context`
- `condition_tasks.wait` until `req_stop_sleeping`

Call stack on waking up:
- `server_res_generator` constructor (HTTP thread) --> `server_queue::wait_until_no_sleep`
    - sets `req_stop_sleeping = true`, then waits until `sleeping == false`
- `server_queue::start_loop` (main thread) wakes up
- `cb1(false)` --> `server_context_impl::handle_sleeping_state`
    - `load_model()`, which then emits `callback_state(SERVER_STATE_READY)`
- `cb0(false)` --> `server_routes::update_cached_responses`
    - nothing to do, the cache is only read during sleep
- `sleeping = false` --> `notify_all` unblocks the HTTP thread, the request is handled as usual

Endpoints created with `create_response(true)` (`/health`, `/props`, `/models`, `/metrics`) skip `wait_until_no_sleep`, so they answer from the cached responses instead of waking the server.

IMPORTANT: any handler that touches the model or contexts (`ctx_server.mctx`, `ctx_server.vocab`, etc.) must call `create_response()` before that access, and keep the returned object alive until it is done with them. While sleeping, these pointers are freed, so using them before waking up leads to a crash. The returned object also holds an inflight count (released in its destructor) that prevents the server from going back to sleep. This applies to every route type, not only HTTP routes: for example, the `/v1/realtime` websocket handler calls `create_response()` first and holds it for the whole session.

### Notable Related PRs

- Initial server implementation: https://github.com/ggml-org/llama.cpp/pull/1443
- Parallel decoding support: https://github.com/ggml-org/llama.cpp/pull/3228
- Refactor introducing `server_queue` and `server_response`: https://github.com/ggml-org/llama.cpp/pull/5065
- Reranking endpoint: https://github.com/ggml-org/llama.cpp/pull/9510
- Multimodal model support (`libmtmd`): https://github.com/ggml-org/llama.cpp/pull/12898
- Unified KV cache handling: https://github.com/ggml-org/llama.cpp/pull/16736
- Separation of HTTP logic into dedicated files: https://github.com/ggml-org/llama.cpp/pull/17216
- Large-scale code base split into smaller files: https://github.com/ggml-org/llama.cpp/pull/17362
- Introduction of router mode: https://github.com/ggml-org/llama.cpp/pull/17470
- Speculative decoding: https://github.com/ggml-org/llama.cpp/pull/17808 and rework in https://github.com/ggml-org/llama.cpp/pull/17808
- INI presets: https://github.com/ggml-org/llama.cpp/pull/17859 (+ refactoring: https://github.com/ggml-org/llama.cpp/pull/18169)
- Sleeping mode: https://github.com/ggml-org/llama.cpp/pull/18228
- Resumable streaming (SSE replay buffer): https://github.com/ggml-org/llama.cpp/pull/23226




## Llama Chat

The project includes Llama Chat, a web-based chat app for interacting with `llama-server`. It supports both single-model (`MODEL` mode) and multi-model (`ROUTER` mode) operation.

The SvelteKit-based app is introduced in this PR: https://github.com/ggml-org/llama.cpp/pull/14839

### Features

-   **Chat interface** with streaming responses
-   **Multi-model support** (ROUTER mode) - switch between models, auto-load on selection
-   **Modality validation** - ensures selected model supports conversation's attachments (images, audio)
-   **Conversation management** - branching, regeneration, editing with history preservation
-   **Attachment support** - images, audio, PDFs (with vision/text fallback)
-   **Configurable parameters** - temperature, top_p, etc. synced with server defaults
-   **Dark/light theme**

### Tech Stack

-   **SvelteKit** - frontend framework with Svelte 5 runes for reactive state
-   **TailwindCSS** + **shadcn-svelte** - styling and UI components
-   **Vite** - build tooling
-   **IndexedDB** (Dexie) - local storage for conversations
-   **LocalStorage** - user settings persistence

### Architecture

The UI follows a layered architecture:

```
Routes → Components → Hooks → Stores → Services → Storage/API
```

-   **Stores** - reactive state management (`chatStore`, `conversationsStore`, `modelsStore`, `serverStore`, `settingsStore`)
-   **Services** - stateless API/database communication (`ChatService`, `ModelsService`, `PropsService`, `DatabaseService`)
-   **Hooks** - reusable logic (`useModelChangeValidation`, `useProcessingState`)

For detailed architecture diagrams, see [`ui/apps/chat/docs/`](../../ui/apps/chat/docs/):

-   `high-level-architecture.mmd` - full architecture with all modules
-   `high-level-architecture-simplified.mmd` - simplified overview
-   `data-flow-simplified-model-mode.mmd` - data flow for single-model mode
-   `data-flow-simplified-router-mode.mmd` - data flow for multi-model mode
-   `flows/*.mmd` - detailed per-domain flows (chat, conversations, models, etc.)

### Development

```sh
# make sure you have Node.js installed
cd ui/apps/chat
npm i

# run dev server (with hot reload)
npm run dev

# run tests
npm run test

# build production bundle
npm run build
```

After `public/index.html` has been generated, rebuild `llama-server` as described in the [build](#build) section to include the updated UI.

**Note:** The Vite dev server automatically proxies API requests to `http://localhost:9931`. Make sure `llama-server` is running on that port during development.
