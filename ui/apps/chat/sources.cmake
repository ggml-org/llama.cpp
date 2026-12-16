# Inputs used to decide whether the npm build output is up-to-date.

set(UI_SOURCE_GLOBS
    ../main/routes/*
    src/*
    static/*
    # Llama UI and the harness, which the app compiles from source
    ../../lib/ui/src/lib/*
    # Llama Voice, also compiled from source
    ../../lib/voice/src/*
    ../../lib/harness/src/*
    # and Llama Hugging Face
    ../../lib/huggingface/src/*
    # and Llama MCP
    ../../lib/mcp/src/*
)

set(UI_SOURCE_FILES
    ../main/package.json
    ../main/package-lock.json
    ../main/simple.ts
    ../main/routes.mjs
    ../main/hooks.ts
    ../main/hooks.client.ts
    ../simple/package.json
    ../simple/App.svelte
    package.json
    package-lock.json
    src/.gitignore
    vite.config.ts
    tsconfig.json
    scripts/llama-ui.js
    scripts/vite-plugin-llama-ui.ts
    ../../lib/ui/package.json
    scripts/vite-plugin-llama-cpp-build.ts
)
