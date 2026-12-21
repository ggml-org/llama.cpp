# Llama Chat

Llama Chat is the chat app for llama.cpp: a web interface for llama-server, built with SvelteKit on [Llama UI](../../lib/ui/README.md) (`@ggml-org/llama-ui`), the design system in `ui/lib/ui`. llama-server embeds it, and `npx llama-chat` runs it anywhere.

It works with a llama-server in either mode: **MODEL** (one model) or **ROUTER** (many models, loaded and unloaded on demand).

## Contents

- [Run it with npx](#run-it-with-npx)
- [Self-hosting](#self-hosting)
- [Features](#features)
- [Browser and server modes](#browser-and-server-modes)
- [Development](#development)
- [Architecture](#architecture)
- [Build and embedding](#build-and-embedding)
- [Publishing to npm](#publishing-to-npm)

## Run it with npx

Llama Chat is published to npm as [`@ggml-org/llama-chat`](https://www.npmjs.com/package/@ggml-org/llama-chat), with [`llama-chat`](https://www.npmjs.com/package/llama-chat) as its short name. It serves the prebuilt app as static files on localhost, or writes them to a folder for any static file server (see [Self-hosting](#self-hosting)); it brings no server and no models of its own. It needs Node.js 20 or later.

```bash
npx @ggml-org/llama-chat                                 # serve it on http://127.0.0.1:3000 for llama-server on :9931
npx @ggml-org/llama-chat --server http://localhost:8080  # for a llama-server elsewhere
npx llama-chat --host 0.0.0.0 --no-open                  # by its short name, reachable from other devices
npx llama-chat build                                     # write the static app to ./llama-chat instead
```

| Flag                              | Default     | What it does                                                                                |
| --------------------------------- | ----------- | ------------------------------------------------------------------------------------------- |
| `--server <url>`                  | `:9931`     | The llama-server the app talks to, e.g. `http://localhost:8080`; also for `build`           |
| `--port <n>`                      | `3000`      | Fixed, so the origin, and the chats the browser stores under it, stay the same between runs |
| `--host <addr>`                   | `127.0.0.1` | `0.0.0.0` to open it to the LAN                                                             |
| `--open` / `--no-open`            | open        | Opens the default browser once it listens                                                   |
| `-v`, `--version`, `-h`, `--help` |             | As usual                                                                                    |

The bare command is the documented form; `start` is accepted as an alias for it. `build` takes `--out <dir>` (default `./llama-chat`) and `--force`, which lets it write into a folder that is not empty.

The CLI serves the files in `dist` with llama-server's UI headers and forwards nothing. The browser talks directly to the llama-server named with `--server`. For server-side agent sessions, explicitly allow the UI's origin, e.g. `--cors-origins http://127.0.0.1:3000`. Use the same hostname and scheme for the UI and server so the browser sends the pairing cookie. See [CORS](../../../tools/server/README.md#cors).

## Self-hosting

The app is static and uses relative paths and a hash router, so any static host can serve it at any path. `npx @ggml-org/llama-chat build --out <dir>` writes the files (as does `npm run build` here, to `dist`); serve them with any static file server, for example `npx http-server llama-chat -p 3000`. Send the headers listed above with `index.html` and the PWA files, so the app behaves as it does under llama-server (see [Cross-origin isolation](#cross-origin-isolation)).

The app reaches the llama-server on its own origin by default (llama-server serves it with `--path`, or your reverse proxy puts the API next to the files). To host it apart from llama-server, name the server in `config.json`, the file next to `index.html`:

```json
{ "server": "http://localhost:8080" }
```

`npx llama-chat build --server <url>` writes that file, and `npx llama-chat` answers it without one, with `--server <url>` or else llama-server's default port on the host the page is opened from. The app reads it on every start, past its caches, so a host can change it without a new build. That llama-server needs `--cors-origins` for the app's address when it restricts origins.

## Features

- **Chat** - streaming replies, reasoning blocks and tabs. Browser conversations also support branching by edit or regenerate, search, import and export.
- **Attachments** - images, PDFs (as text or as pages for vision models), audio and text files, by drag and drop or paste
- **Rendering** - Markdown (GFM), code highlighting, KaTeX math and Mermaid diagrams
- **Models** - in ROUTER mode, a selector and a models manager: load and unload, downloads, Discover from the Hugging Face Hub, favorites and hidden models
- **Tools** - browser tools or native server tools, depending on the selected mode
- **Everywhere** - light and dark themes, phone layouts, installable as a PWA, keyboard shortcuts (`Ctrl/Cmd+K` search, `Shift+Ctrl/Cmd+O` new chat, `Ctrl/Cmd+B` sidebar, `Esc` stop the reply)

## Browser and server modes

The switch in the sidebar selects where the agent runs and which conversations you see. If `/props` reports `agent_enabled: true`, Llama Chat defaults to **Server** and remembers your choice for that server URL. Otherwise it hides the switch and uses **Browser**. Switching modes doesn't copy or migrate conversations.

|                  | Browser                                         | Server                                            |
| ---------------- | ----------------------------------------------- | ------------------------------------------------- |
| History          | IndexedDB in this browser                       | Shared by clients of the same llama-server        |
| Default tools    | `get_datetime`, `search_chat`, `run_javascript` | All native tools unless restricted with `--tools` |
| Additional tools | Custom tools and browser MCP extensions         | Stdio MCP servers configured on llama-server      |
| Closing the tab  | Stops the run                                   | The run continues on the server                   |

To pair the first browser, open the link printed by `llama-server` or paste the code into Llama Chat. For another device, open **Settings > General > Pair another device** in a paired browser. You can also continue in browser mode without pairing. See [agent authentication](../../../tools/agent/README.md#authentication).

## Development

Use Node.js 24.20 or later to build Llama Chat and a llama-server to talk to.

`npm run dev` and `npm run build` compile `agent-core.wasm` with WASI SDK. On the first build, Node.js downloads the SDK for your platform and checks its SHA-256 digest. If there is no native SDK for your platform, Node.js runs the Linux ARM64 compiler in unkernel with libraries unpacked by TryNix.

The SDK and compiled modules are cached in `node_modules/.cache/agent/trynix`. Chat-only builds skip this step.

Browser tools need WebAssembly exception references (`exnref`). If the browser cannot load the module, you can still chat without tools or use server mode.

```bash
cd ui/apps/chat
npm ci
npm run dev     # the app on http://localhost:5173, Storybook on http://localhost:6006
```

The dev server forwards the API (`/v1`, `/props`, `/models`, `/agent/` including `/agent/ws`, `/slots`, `/cors-proxy`) to llama-server on `http://localhost:9931`, or to `VITE_PUBLIC_SERVER_ORIGIN` when it is set.

| Command               | What it does                                                    |
| --------------------- | --------------------------------------------------------------- |
| `npm run build`       | The production build, in `dist/`                                |
| `npm run build:agent` | Build only `static/agent-core.wasm`                             |
| `npm run check`       | Type checking with svelte-check                                 |
| `npm run lint`        | Prettier and ESLint; `npm run format` fixes what they can       |
| `npm run test:unit`   | Unit tests (Vitest, `tests/unit`)                               |
| `npm run test:client` | Component tests in the browser (Vitest, `tests/client`)         |
| `npm run test:ui`     | Storybook stories run as tests (`tests/stories`)                |
| `npm run test:e2e`    | End-to-end tests (Playwright, `tests/e2e`), with a llama-server |
| `npm run storybook`   | Storybook on its own                                            |

Locally the browser tests run in your installed Google Chrome; CI uses Playwright's bundled Chromium.

## Architecture

Llama Chat is the first app on Llama UI, and the reference for the line between library and app: **Llama UI draws and handles interaction, the app decides what happens.**

- **In Llama UI:** components, design tokens, fonts and surfaces, and the logic inside them (keyboard navigation, validation as you type, formatting a file size). Components take data in and report what the user did out.
- **In Llama Chat:** selecting the agent mode, talking to llama-server, storing browser conversations, prompting for tool permissions, managing browser MCP connections, models and settings.

The app imports the library as `@ggml-org/llama-ui/ui/<name>` and compiles its sources in its own build, with no install of the library (see `scripts/vite-plugin-llama-ui.ts`). Data flows one way, through these layers:

| Layer           | Lives in                  | What it holds                                                                                             |
| --------------- | ------------------------- | --------------------------------------------------------------------------------------------------------- |
| Routes          | `src/routes`              | `/`, `/chat/[id]`, `/models`, `/mcp-servers`, `/settings`, `/search`                                      |
| App components  | `src/lib/components/app`  | Chat, navigation, models, settings and dialogs, grouped by area                                           |
| UI components   | `ui/lib/ui`               | shadcn-svelte on bits-ui, from Llama UI                                                                   |
| Voice           | `ui/lib/voice`            | Microphone capture, transcription and dictation, from Llama Voice (`@ggml-org/llama-voice`)               |
| Hugging Face    | `ui/lib/huggingface`      | A Hugging Face account: sign-in and sharing conversations as agent traces (`@ggml-org/llama-huggingface`) |
| MCP client      | `ui/lib/mcp`              | The MCP client: transports, tools, prompts, resources and OAuth sign-in (`@ggml-org/llama-mcp`)           |
| Hooks           | `src/lib/hooks`           | View logic between components and stores: scroll, drag and drop, pickers, keyboard                        |
| Stores          | `src/lib/stores`          | Application state as Svelte 5 runes: chat, conversations, the agentic loop, tools, models, settings       |
| Agent loop      | `tools/agent`             | The same C++ state machine compiled to WASM in the browser or native code in llama-server                 |
| Harness helpers | `ui/lib/harness`          | Trace formatting, tool activity summaries, streaming helpers and shared types                             |
| Services        | `src/lib/services`        | Browser and server agent clients, the llama-server API, IndexedDB, the Hugging Face Hub, the tool sandbox |
| Extensions      | `src/lib/extensions`      | Features the app is composed with, its own tools and MCP: what they add to the app's extension points     |
| Storage + API   | the browser, llama-server | IndexedDB and localStorage; llama-server's `/v1`, `/props`, `/models`, `/agent/ws`, `/slots`              |

```mermaid
flowchart LR
    Routes --> Components["App components"]
    Components --> Hooks
    Components --> Stores
    Hooks --> Stores
    Stores --> Services
    Services --> DB[("Browser chats in IndexedDB, local preferences")]
    Services -->|HTTP| API["llama-server"]
    Services <-->|/agent/ws| Sessions["Server conversations"]
    Components -. "imports" .-> UI["Llama UI"]
    Ext["Extensions, such as MCP"] -. "extension points" .-> Stores
    Stores -. "reactive state" .-> Components
```

### Sending a message

In **Browser** mode, [browser-agent.ts](src/lib/services/browser-agent.ts) drives [agent-core.wasm](src/lib/services/agent-core.ts). The browser attaches the conversation history to `/v1/chat/completions`, reads the SSE stream and runs tools through their providers. The app saves the messages in IndexedDB.

In **Server** mode, [server-agent.ts](src/lib/services/server-agent.ts) sends `session.send` over one WebSocket per tab. The server handles inference, tools and persistence. [server-sessions.svelte.ts](src/lib/stores/server-sessions.svelte.ts) applies conversation updates and events for the active session. On reconnect, the client asks for messages after its last `seq` and receives a snapshot of the current run.

See [the agent architecture](../../../tools/agent/README.md) and [the WebSocket protocol](../../../tools/server/README-dev.md#agent-sessions).

### Patterns worth knowing

- **Stores** hold state as Svelte 5 runes (`$state`, `$derived`); larger ones live in folders and compose focused sub-stores. **Services** handle I/O.
- **Per-conversation state**: streaming, loading and abort controllers are kept per conversation, so several chats can stream at once.
- **Messages form a tree**: each message knows its parent and children, and a conversation points at the branch tip it shows, so editing or regenerating branches without losing history.
- **Server role**: one codebase serves MODEL and ROUTER mode; `serverStore` reads the role from `/props`, and ROUTER-only UI shows only there.
- **Modalities**: attachments a model cannot read (images for a text-only model, say) are refused before sending, from the model's `/props`.
- **Storage**: server conversations bypass IndexedDB. Settings and model preferences stay in localStorage in both modes.

### Extensions (`src/lib/extensions/`)

An extension is a feature the app is composed with. The registry (`registry.svelte.ts`) activates the built-in extensions (`builtin.ts`) at startup, all of them on by default, and holds what they add to each extension point (`points/`): tools, flow hooks, settings actions, slash commands, pickers, pending attachments, and message and attachment renderers. Contributions come in the order `builtin.ts` lists the extensions.

The core never imports an extension's own code; an extension may import the core. ESLint enforces this: a file outside `src/lib/extensions/<id>/` cannot import from that folder.

In browser mode, `built-in-tools/` registers providers for browser tools and Custom JSON tools. The MCP extension registers its own provider. The tools store collects the enabled providers' definitions and routes each call to the provider that listed it. Server mode doesn't advertise or execute any of these tools.

MCP is the built-in extension that adds to every point. Its protocol client is the package `ui/lib/mcp`; everything else is in `src/lib/extensions/mcp/`:

| Part                     | Responsibility                                                                                       |
| ------------------------ | ---------------------------------------------------------------------------------------------------- |
| `index.ts` and glue      | The extension: what MCP adds to each extension point (`tools.ts`, `composer.ts`, `settings.ts`, ...) |
| `stores/` (`mcpStore`)   | MCP host role: multi-server lifecycle, tool routing, server icons; composes `health`, `resources`    |
| `client.ts`              | The MCP client (`@ggml-org/llama-mcp`) set up for llama-server: CORS proxy, API key, base path       |
| `oauth/flow.svelte.ts`   | Signing in from a server card: the popup, the callback, sign-out, and its state as runes             |
| `components/`            | Server cards and forms, resource browser, dialogs, the prompt picker and the chat renderers          |
| `types.ts`, `enums.ts`   | The extension's own types and enums: health checks, resources as the UI holds them, prompts          |
| `constants/`, `utils.ts` | Transport labels, recommended servers, resource display, server labels and log levels                |

A server that answers 401 and publishes an OAuth authorization server shows **Sign in** on its card: the browser registers the app with it (dynamic client registration, or the client ID of an app the user registered there by hand), opens the authorization page in a popup, and keeps the tokens per server in localStorage, apart from the settings, so a settings export never carries them. An Authorization header set on the server wins over a sign-in. With **Use llama-server proxy** on, the discovery, registration and token requests go through the proxy too.

The core keeps only what it uses itself: the server settings shape and `parseMcpServerSettings`, the client defaults and CORS proxy constants, settings keys and the stored message formats. Tool types the core runs every tool through (`OpenAIToolDefinition`, `ToolExecutionResult`) are in `types/tools.d.ts`. The protocol's own types, enums and helpers (transport from a URL, icon choice, resource content, token revocation, reconnect backoff) come from `@ggml-org/llama-mcp`, never through the app.

In browser mode, turn on **Enable MCP** and add a URL under **Manage MCP servers**. The browser connects via Streamable HTTP, SSE or WebSocket. The optional `--ui-mcp-proxy` helps when a remote MCP server doesn't send CORS headers. It is independent of `--agent`.

In server mode, configure [stdio MCP servers](../../../tools/server/README.md#mcp-servers) with `--mcp-servers-config` or `--mcp-servers-json`. The native host starts the processes and lists their tools alongside the built-ins via `session.tools`. The browser's MCP settings don't apply.

### Cross-origin isolation

llama-server serves the UI with `Cross-Origin-Embedder-Policy: credentialless` and `Cross-Origin-Opener-Policy: same-origin`. Under `credentialless`, a cross-origin image loads without the other origin's consent, as long as it is requested without credentials, so MCP server icons and search-result favicons load straight from their host, and an icon that fails falls back to a bundled one. Hugging Face Hub avatars and metadata are requested in CORS mode, which the Hub allows.

## Build and embedding

`npm run build` generates the PWA icons, bundles the app with Vite and writes it to `dist/` (or to `LLAMA_UI_OUT_DIR`) as static files: `index.html`, one JS and one CSS bundle under `_app/`, the service worker, the web manifest and `build.json` with the version (`LLAMA_BUILD_NUMBER`, `b0000` locally). Paths are relative and routing uses the URL hash, so `dist` works from any path.

llama-server embeds it: when llama-server is built, `scripts/ui-assets.cmake` takes `ui/apps/chat/dist` if it exists, runs `npm run build` if `LLAMA_BUILD_UI` is on, or downloads the release's prebuilt `dist.tar.gz` from Hugging Face, and compiles every file into the binary. The same `dist` is what `npx @ggml-org/llama-chat` serves.

**Chat-only build.** `VITE_PUBLIC_AGENTIC=false npm run build` builds plain chat without the WASM module or the mode switch. `npm run dev:chat-only` runs the dev server the same way. This differs from `llama-server --no-agent`, which still lets the standard UI run the agent in the browser.

**Sharing to Hugging Face.** The UI can share a conversation to a Hugging Face dataset, but only when a user chooses to: nothing is uploaded on its own, and a share needs the user to sign in to their Hugging Face account and pick the conversation, the dataset and whether it is private. This optional button, and the sign-in it needs, is in every build by default: the builds we release (the prebuilt UI llama-server downloads, the llama-server Docker images and the npm package) and a build of your own. To leave it out, `VITE_PUBLIC_HUGGING_FACE=false npm run build` bundles an app without `@ggml-org/llama-huggingface`, whose sign-in, upload and dialogs are then not in it, and the app offers no sharing. To embed a UI without it that llama-server builds from source (`-DLLAMA_BUILD_UI=ON`), configure with `-DLLAMA_UI_HUGGING_FACE=OFF`; it builds again when the option changes, and the default prebuilt UI has the sharing whatever the option. A Docker image takes `--build-arg VITE_PUBLIC_HUGGING_FACE=false`. A `dist/` you put in `ui/apps/chat` is embedded as it is.

```text
ui/apps/chat/
├── src/
│   ├── lib/              # components, hooks, stores, services, types, utils, constants, enums
│   ├── routes/           # SvelteKit routes
│   └── service-worker/   # the PWA's service worker
├── bin/, cli/            # the npx llama-chat command and its server
├── alias/                # the llama-chat npm package, the short name
├── scripts/              # Vite plugins and build scripts
├── static/               # static assets
└── tests/                # unit, client and end-to-end tests, and the Storybook stories
```

## Publishing to npm

Two packages go out with the same version: `@ggml-org/llama-chat`, which carries the app and the CLI, and `llama-chat` (in `alias/`), which depends on it and only forwards to its CLI so that `npx llama-chat` works. A unit test (`tests/unit/cli.test.ts`) fails when their versions drift apart.

The version is set by hand and CI publishes it, as for `@ggml-org/llama-ui` (see [Releases](../../README.md#releases)). To release, bump the version in the PR that should ship it:

```bash
cd ui/apps/chat
npm version <version> --no-git-tag-version
# then set the same version, and the same @ggml-org/llama-chat dependency, in alias/package.json
```

Once that reaches `master`, [`ui-chat-publish.yml`](../../../.github/workflows/ui-chat-publish.yml) builds `dist`, checks that the package holds `dist/index.html` and no source maps, and publishes both packages with npm trusted publishing. A version npm already has publishes nothing, and a PR that changes the packages gets a dry run.

To try a package before it is published:

```bash
npm run build
npm pack
npx ./ggml-org-llama-chat-<version>.tgz
```

Build right before packing: the package carries whatever is in `dist`, and this folder's `.npmrc` sets `ignore-scripts`, so npm runs no lifecycle script such as `prepack` that could build it for you.

## Related documentation

- [llama.cpp server](../../../tools/server/README.md)
- [Multimodal input](../../../docs/multimodal.md)
- [Function calling](../../../docs/function-calling.md)
- [`DESIGN.md`](DESIGN.md), the design rules, and [`AGENTS.md`](AGENTS.md), the conventions for agents
