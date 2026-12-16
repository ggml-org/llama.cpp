import { execFileSync } from 'node:child_process';
import { existsSync, statSync } from 'node:fs';
import { resolve } from 'node:path';

const cwd = resolve('../simple');
const marker = resolve(cwd, 'node_modules/.package-lock.json');
const npm = (...args) =>
	execFileSync(process.execPath, [process.env.npm_execpath, ...args], { cwd, stdio: 'inherit' });

if (
	!existsSync(marker) ||
	statSync(resolve(cwd, 'package-lock.json')).mtimeMs > statSync(marker).mtimeMs
) {
	npm('ci', '--ignore-scripts');
}

npm('run', 'build', '--', '--outDir', resolve(process.env.LLAMA_UI_OUT_DIR || 'dist'));
