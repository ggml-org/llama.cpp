import { svelte } from '@sveltejs/vite-plugin-svelte';
import tailwindcss from '@tailwindcss/vite';
import { resolve } from 'node:path';
import { viteSingleFile } from 'vite-plugin-singlefile';
import { LLAMA_UI_ALIASES, LLAMA_UI_DEPENDENCIES } from '../chat/scripts/llama-ui.js';

export default {
	tsconfig: resolve('tsconfig.json'),
	build: { emptyOutDir: false, rolldownOptions: { input: resolve('simple.html') } },
	resolve: { alias: LLAMA_UI_ALIASES, dedupe: LLAMA_UI_DEPENDENCIES },
	plugins: [svelte(), tailwindcss(), viteSingleFile()]
};
