import { cpSync, rmSync } from 'node:fs';

const chat = new URL(import.meta.resolve('@ggml-org/llama-chat/package.json'));
const routes = '../chat/.svelte-kit/main/routes';
rmSync(routes, { recursive: true, force: true });
cpSync(new URL('src/routes', chat), routes, { recursive: true });
cpSync('routes', routes, { recursive: true });
