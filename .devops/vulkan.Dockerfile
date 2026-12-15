ARG UBUNTU_VERSION=26.04
ARG BUILD_DATE=N/A
ARG APP_VERSION=N/A
ARG APP_REVISION=N/A

ARG NODE_VERSION=24

FROM --platform=$BUILDPLATFORM docker.io/emscripten/emsdk:4.0.20 AS agent
WORKDIR /src
COPY tools/agent/agent-core.* tools/agent/wasm.rsp tools/agent/
COPY vendor/nlohmann/json.hpp vendor/nlohmann/
RUN em++ @tools/agent/wasm.rsp -Ivendor tools/agent/agent-core.cpp -o agent-core.wasm

FROM docker.io/node:$NODE_VERSION AS web

ARG APP_VERSION
# The UI has an optional "Share to Hugging Face" button: nothing is uploaded unless a user
# signs in and shares a conversation themselves. false leaves the button out of the UI
ARG VITE_PUBLIC_HUGGING_FACE=true

WORKDIR /app/ui/apps/chat

COPY ui/apps/chat/package.json ui/apps/chat/package-lock.json ./
RUN npm ci

COPY ui/apps/chat/ ./
# the app compiles Llama UI, Llama Voice, the harness and Llama Hugging Face from their sources next to it
COPY ui/lib/ui/package.json /app/ui/lib/ui/package.json
COPY ui/lib/ui/src/lib/ /app/ui/lib/ui/src/lib/
COPY ui/lib/voice/src/ /app/ui/lib/voice/src/
COPY ui/lib/harness/src/ /app/ui/lib/harness/src/
COPY ui/lib/huggingface/src/ /app/ui/lib/huggingface/src/
COPY ui/lib/mcp/src/ /app/ui/lib/mcp/src/
COPY --from=agent /src/agent-core.wasm static/
RUN LLAMA_BUILD_NUMBER="$APP_VERSION" npm run build:app

FROM docker.io/ubuntu:$UBUNTU_VERSION AS build

# Install build dependencies
RUN apt update && apt install -y build-essential ca-certificates cmake git libssl-dev libvulkan-dev python3

# Build it
WORKDIR /app

COPY . .

COPY --from=web /app/ui/apps/chat/dist ui/apps/chat/dist

RUN cmake -B build -DGGML_NATIVE=OFF -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON && \
    cmake --build build --config Release -j$(nproc)

RUN mkdir -p /app/lib && \
    find build -name "*.so*" -exec cp -P {} /app/lib \;

RUN mkdir -p /app/full \
    && cp build/bin/* /app/full \
    && cp *.py /app/full \
    && cp -r conversion /app/full \
    && cp -r gguf-py /app/full \
    && cp -r requirements /app/full \
    && cp requirements.txt /app/full \
    && cp .devops/tools.sh /app/full/tools.sh

## Base image
FROM docker.io/ubuntu:$UBUNTU_VERSION AS base

ARG BUILD_DATE=N/A
ARG APP_VERSION=N/A
ARG APP_REVISION=N/A
ARG IMAGE_URL=https://github.com/ggml-org/llama.cpp
ARG IMAGE_SOURCE=https://github.com/ggml-org/llama.cpp
LABEL org.opencontainers.image.created=$BUILD_DATE \
      org.opencontainers.image.version=$APP_VERSION \
      org.opencontainers.image.revision=$APP_REVISION \
      org.opencontainers.image.title="llama.cpp" \
      org.opencontainers.image.description="LLM inference in C/C++" \
      org.opencontainers.image.url=$IMAGE_URL \
      org.opencontainers.image.source=$IMAGE_SOURCE

RUN apt-get update \
    && apt-get install -y libgomp1 curl ffmpeg libvulkan1 mesa-vulkan-drivers \
    libglvnd0 libgl1 libglx0 libegl1 libgles2 \
    && apt autoremove -y \
    && apt clean -y \
    && rm -rf /tmp/* /var/tmp/* \
    && find /var/cache/apt/archives /var/lib/apt/lists -not -name lock -type f -delete \
    && find /var/cache -type f -delete

COPY --from=build /app/lib/ /app

### Full
FROM base AS full

COPY --from=build /app/full /app

WORKDIR /app

RUN apt-get update \
    && apt-get install -y \
    git \
    python3 \
    python3-pip \
    python3-wheel \
    && pip install --break-system-packages --upgrade setuptools \
    && pip install --break-system-packages -r requirements.txt \
    && apt autoremove -y \
    && apt clean -y \
    && rm -rf /tmp/* /var/tmp/* \
    && find /var/cache/apt/archives /var/lib/apt/lists -not -name lock -type f -delete \
    && find /var/cache -type f -delete

ENTRYPOINT ["/app/tools.sh"]

### Light, CLI only
FROM base AS light

COPY --from=build /app/full/llama /app/full/llama-cli /app/full/llama-completion /app/

WORKDIR /app

ENTRYPOINT [ "/app/llama-cli" ]

### Server, Server only
FROM base AS server

ENV LLAMA_ARG_HOST=0.0.0.0
ENV LLAMA_ARG_PORT=8080

COPY --from=build /app/full/llama /app/full/llama-server /app/

WORKDIR /app

HEALTHCHECK CMD [ "curl", "-f", "http://localhost:8080/health" ]

ENTRYPOINT [ "/app/llama-server" ]
