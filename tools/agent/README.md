# Client-side and server-side agents

In Llama Chat, we use the same C++17 code for the agent loop (`agent-core`) in the browser and in `llama-server`. The main difference is where the tools run and where we store the conversation history.

| | Browser | Server |
|---|---|---|
| Agent loop | WebAssembly in the tab | Native code in `llama-server` |
| Conversation history | IndexedDB in the browser | Disk on the server, shared by connected clients |
| Tools | Browser tools, JavaScript and browser MCP extensions | Native tools and stdio MCP |
| Closing the tab | Stops the loop | Disconnects the client. The run continues. |

If `/props` returns `agent_enabled: true`, Llama Chat defaults to server mode. You can switch between the two modes in the sidebar. Each has its own list of conversations. We don't copy conversations from one to the other.

`llama-cli` defaults to server-side agent sessions, even when the CLI starts its own `llama-server`. Use `--no-agent` for plain chat.

## Overall architecture

```mermaid
flowchart TB
    ui["UI"] <-->|Messages and events| host["Host (wrapper)<br/>Conversation history and I/O"]
    host -->|agent_push| core["agent-core<br/>Agent loop"]
    core -->|agent_tick| host
    host <--> inference["Inference"]
    host <--> tools["Tools"]
```

The design is inspired by message passing and cooperative multitasking in real-time operating systems (RTOS).

`agent-core` is a small state machine. It decides when to ask the model, call a tool or wait for the user. The host does all the I/O.

Say we ask the model, "Which version of CMake does this project require?" The model wants to call `read_file` on `CMakeLists.txt`. The core checks permissions and asks the host to run the tool. The core doesn't need to know whether the host reads the file from a local checkout or asks an MCP server for it.

### Design choices

**How do we wait for a tool call?** We don't block inside `agent-core`. The core returns a request to the host. While `read_file` is running, the host can still push a new user message or cancel the run.

There are two main calls in [the C API](agent-core.h):

- `agent_push()` adds an input to the inbox. Any thread can call it. To reply to a request, set `re` to the request's `id`.
- `agent_tick()` runs the core until it has an output. Call it from one thread until it returns `NULL`, then wait for more input.

This also lets us compile the same core to WASM. We keep platform APIs and built-in tools out of the core and avoid `std::regex`.

**Why not keep the history in the core?** Say we resume a conversation with 100 MB of messages. The browser already has those messages. We don't want to pass all 100 MB across the JS/WASM boundary on every turn.

In the `read_file` example, the two inference requests (`INF_REQ`) can be identical. What changed is the history on the host side: it now includes the tool call and the contents of `CMakeLists.txt`. The host attaches the relevant messages before sending the request to the model.

The same applies to compaction. The core decides when to compact, how many recent steps to keep and which prompt to use by default. The host sends the summary and the recent steps to the model. We keep the original messages in history.

**What if the user sends another message while a tool is running?** The core runs tool calls one at a time. A steering message goes into the current run, after the tool results and before the next inference. A queued message starts a new run once the current one finishes.

### Subagents

The model can call `subagent` to delegate a task. For example:

```json
{"type": "explore", "description": "Check the build requirements", "prompt": "Read CMakeLists.txt and report the minimum CMake version."}
```

The host starts another session with the same model and system instructions, but only the delegated prompt as input. The parent waits for the child's final answer. Child tool calls show up as progress, not as messages in the parent's history.

- `explore` can use enabled read-only built-ins. In the browser these are `get_datetime` and `search_chat`. Native agents can also read files, search paths and file contents, and inspect the runtime.
- `general` can use the tools enabled for the parent request, with the same permission checks. Both modes exclude `subagent` itself.

The child gets at most 12 turns. Cancelling the parent stops the child. The host discards the child history when the task ends.

## Browser mode

```mermaid
flowchart LR
    a["Browser A<br/>WASM + history A"] -->|HTTP| server["llama-server<br/>Chat completions"]
    b["Browser B<br/>WASM + history B"] -->|HTTP| server
    a <--> tools["Browser A's tools and MCP servers"]
```

Here, both browsers use the same `llama-server` for inference. Each runs its own copy of [agent-core in WASM](../../ui/apps/chat/src/lib/services/agent-core.ts) and keeps its own history.

The [TypeScript host](../../ui/apps/chat/src/lib/services/browser-agent.ts) provides `get_datetime`, `search_chat` and `run_javascript` by default. In the example above, we'd need to provide `read_file` separately, e.g. via an MCP server. The browser has no direct access to files on the machine running `llama-server`. The optional MCP proxy is independent of the agent API.

## Server mode

```mermaid
flowchart TB
    browser["Llama Chat"] <-->|WebSocket| api
    cli["llama-cli --agent"] <-->|WebSocket| api
    subgraph server["llama-server (router mode)"]
        api["/agent/ws"] <--> sessions["agent-native-sessions<br/>History and subscriptions"]
        sessions <--> native["agent-native + agent-core"]
        native <--> tools["Native tools and stdio MCP"]
        native -->|Chat completions| router["Model router"]
    end
    router --> a["Model instance A"]
    router --> b["Model instance B"]
```

In router mode, **only the router runs the agent**. We can load and unload model instances without losing the agent session. The instances themselves can't enable agent mode or accept agent connections.

With a single model, `llama-server` can run the agent directly. In both cases, the native host uses the server's own chat completions endpoint for inference.

- [server-agent.cpp](../server/server-agent.cpp) handles pairing and `/agent/ws` on the same port as the UI. One WebSocket per tab is enough for all sessions.
- [agent-native-sessions](agent-native-sessions.h) manages conversations without knowing anything about WebSockets. Each conversation has an append-only `history.jsonl`, `metadata.json` and optional attachments. We use parent IDs for branching and sequence numbers to replay missed messages.
- [agent-native](agent-native.h) runs inference and tools on worker threads. Tools can run locally, in Docker or Podman, or over SSH.

**Why don't we support client-side tools in server mode?** If I start a build from my laptop and close the tab, the agent should still be able to read the build log and fix the errors. We can't rely on JavaScript tools or MCP connections in a browser that may no longer be running.

When the build finishes, the native host puts the result in the conversation's inbox. This can wake an idle agent. If I reconnect from another device, the server replays the messages I missed, sends a snapshot of the current run and then streams live events.

A run can survive closing the tab, but not a restart of `llama-server`. On restart, we keep the saved history and mark unfinished runs as interrupted.

### Authentication

**Why not reuse `--api-key`?** Say I use the same `llama-server` for inference with both llama.cpp's agent and another harness. If we used the same key for inference and `/agent/ws`, the other harness would also have access to my chats in Llama Chat. That's why we require a separate agent key, even on localhost.

All authenticated agent clients share the same conversations and tools. We don't isolate sessions by user.

By default, `llama-server` generates a random 256-bit agent key at startup. Browser credentials are independent of this key and survive restarts.

**How does the browser get access?** It doesn't need the agent key.

1. Open the pairing link printed in the `llama-server` terminal. The part after `#` contains a single-use code, so the browser doesn't send it in the initial HTTP request.
2. Llama Chat immediately removes the code from the address bar and exchanges it via `POST /agent/auth` for an `HttpOnly` cookie scoped to `/agent/`.
3. The browser sends the cookie when opening `/agent/ws`. The cookie expires 366 days after pairing.

Each pairing creates `devices/<id>.json` in the config directory. It stores a SHA-256 hash of the random browser secret, the user agent and timestamps. The server updates `last_seen` at most once every five minutes. Revoking a device through the [devices API](../server/README-dev.md#authentication) removes its file and closes its WebSockets. Conversation history stays in `sessions/`.

The link is valid for 5 minutes. While waiting for the first browser to pair, the server prints a new link every 4 minutes. This gives you a minute to finish using the previous link.

Once paired, the server stops printing links, even if all clients disconnect. To pair another device, open **Settings > General > Pair another device** in a paired browser. You can share a link, copy the code or scan the QR code. If you lose access to all paired browsers, restart `llama-server` for a fresh terminal link.

**What about `llama-cli --agent`?** The embedded server and CLI share the key in memory. With `--server-base`, set the same agent key on both sides. The CLI sends it as a bearer token. Use HTTPS for remote access.

See [server setup and pairing](../server/README.md#server-side-agent), the [session protocol](../server/README-dev.md#agent-sessions) and [CLI usage](../cli/README.md).

## Things to improve

- Route browser steering through the core inbox instead of interrupting the run.
- Allow changing the working directory of an idle conversation without resetting remembered permissions.
- Support editing, regenerating and continuing server messages from Llama Chat.
- Add full-text search, groups and import/export for server conversations.
- Let clients inspect and cancel background jobs without asking the model to do it.
- Add `llama pair` over a private local socket so a user who loses access to all paired browsers can pair again without restarting the server.
