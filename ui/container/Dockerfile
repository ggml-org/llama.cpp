# Stage 1: Build the static SvelteKit WebUI
FROM node:22-alpine AS builder

WORKDIR /app

# Sparse-checkout only the webui folder to keep the build fast and tiny
RUN apk add --no-cache git && \
    git clone --depth 1 --filter=blob:none --sparse https://github.com/ggml-org/llama.cpp.git . && \
    git sparse-checkout set ui

WORKDIR /app/ui/apps/chat

# Inject base subpath into svelte.config.js before building
RUN npm install && \
    npm run build

# Stage 2: Serve static files with Nginx
FROM nginx:alpine

ENV SERVER_URL=http://localhost:8080
ENV SERVER_PATH=/
ENV NGINX_ENVSUBST_FILTER="^(SERVER_URL|SERVER_PATH)$"

# SvelteKit static adapter outputs to ../public or build/ depending on commit; copy output
COPY --from=builder /app/ui/apps/chat/dist/ /usr/share/nginx/html/
COPY nginx.conf.template /etc/nginx/templates/default.conf.template

EXPOSE 80
