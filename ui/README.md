# ui

The UI of llama.cpp: the packages in `lib` and the apps built on them.

```text
ui/
├── lib/
│   ├── ui/           @ggml-org/llama-ui: design tokens, fonts, surfaces and components
│   ├── voice/        @ggml-org/llama-voice: microphone capture, transcription and dictation
│   ├── harness/      @ggml-org/llama-harness: the agentic loop, headless
│   ├── demo/         @ggml-org/llama-demo: scripted demo videos for PRs and docs
│   └── huggingface/  @ggml-org/llama-huggingface: a Hugging Face account, and sharing to it
└── apps/
    ├── chat/       Llama Chat at /agent
    └── simple/     Hello World at /
```

- [`lib/ui`](lib/ui/README.md) draws the parts and handles interaction, with no business logic. It is built with
  `@sveltejs/package` and published to npm as `@ggml-org/llama-ui`. Apps in this repo skip the package: they compile
  its sources as part of their own build, so they hold no copy of a component, a token or a font.
- [`lib/voice`](lib/voice/README.md) records the microphone and turns speech into text through llama-server, with no
  UI: Llama UI draws the voice parts. It is plain TypeScript built with `tsc`, plus a Svelte entry
  (`@ggml-org/llama-voice/svelte`). Apps in this repo compile its sources too. It is not published to npm yet.
- [`lib/harness`](lib/harness/README.md) is the agentic loop: plain TypeScript with no UI and no dependencies. An app
  gives it an inference client and tools, and reads its events.
- [`lib/demo`](lib/demo/README.md) records scripted demo videos of the apps for PRs and docs, and renders them on the
  Llama brand. It is Node TypeScript that an app adds as a local `file:` dependency and imports by name, with the app's own
  Playwright; it is private, not published to npm.
- [`lib/huggingface`](lib/huggingface/README.md) gives an app a Hugging Face account: signing in from the browser,
  and sharing a conversation to a dataset as an agent trace, with the components for both. It knows no app; apps in
  this repo compile its sources too. It is not published yet.
- [`lib/mcp`](lib/mcp/README.md) is the MCP client: transports, the stateless protocol with its fallback, tools, prompts,
  resources and OAuth sign-in, in plain TypeScript with no UI. Apps in this repo compile its sources and give it the
  MCP SDK they install. It is not published yet.
- [`apps/chat`](apps/chat/README.md) talks to llama-server, stores conversations and runs the agentic loop through the
  harness. CMake builds it into llama-server (see `scripts/ui-assets.cmake`), and it is published to npm as
  `@ggml-org/llama-chat` (with `llama-chat` as its short name), so `npx llama-chat` runs it against any llama-server.

Each folder is its own npm package with its own `package-lock.json`: run `npm ci` in the one you work on. Building,
checking and testing `apps/chat` needs no install in `lib/ui`, `lib/voice`, `lib/harness`, `lib/mcp` or `lib/demo`.

Run `npm ci` and `npm run build` in `ui/apps/chat` to build both apps. The first Vite build writes Chat to
`dist/index.html` and its assets. The second installs Simple's dependencies when needed and adds a self-contained
`dist/simple.html`. CI uploads this one directory. `LLAMA_UI_OUT_DIR` redirects both builds.

At embedding time, `scripts/ui-assets.cmake` puts `simple.html` in `simple.h` for `server-http.cpp` and the
remaining assets in `ui.cpp` for `tools/agent`. Older bundles without `simple.html` still serve Chat at `/`.

The split between library and app is not finished. Llama Chat takes its tokens, fonts, surfaces and base components
from `lib/ui`, but still has its own versions of what the library holds above those (ActionIcon, SearchInput, Logo,
SyntaxHighlightedCode and the Model UI), and `DESIGN.md`, `BRAND.md` and the full Storybook still sit beside the app.

## Releases

The npm packages are versioned by hand, with semver, and published by CI:

| Package | Version in | Published by |
| --- | --- | --- |
| `@ggml-org/llama-ui` | `lib/ui/package.json` | [`ui-lib-publish.yml`](../.github/workflows/ui-lib-publish.yml) |
| `@ggml-org/llama-chat` and `llama-chat` | `apps/chat/package.json` and `apps/chat/alias/package.json`, always the same | [`ui-chat-publish.yml`](../.github/workflows/ui-chat-publish.yml) |

To release, bump the version in the PR that should ship the change: a patch for fixes, a minor for new or changed
features or API while the version is 0.x. When that PR reaches `master` with a version npm does not have yet, the
workflow builds the package and publishes it; any other commit publishes nothing. A version lower than the one on npm
fails the run.

Llama Chat as bundled in llama-server is not versioned this way: it ships in every llama.cpp release, as `b<build>`.
