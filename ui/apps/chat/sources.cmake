# Inputs used to decide whether the npm build output is up-to-date.

set(UI_SOURCE_GLOBS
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
    ../simple/App.svelte
    ../simple/app.css
    ../simple/main.js
    ../simple/simple.html
    ../simple/package.json
    ../simple/package-lock.json
    ../simple/tsconfig.json
    ../simple/vite.config.js
    scripts/build-simple.mjs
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
