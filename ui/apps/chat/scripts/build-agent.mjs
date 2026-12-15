import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { copyFileSync, existsSync, mkdirSync, readFileSync, renameSync, rmSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadEnv } from 'vite';

const app = fileURLToPath(new URL('../', import.meta.url));
const root = resolve(process.env.LLAMA_UI_SOURCE_ROOT || resolve(app, '../../..'));
const compiler = process.env.LLAMA_UI_EMCC_BIN;
const image = 'emscripten/emsdk:4.0.20';
const cache = resolve(app, 'node_modules/.cache/agent');
const output = resolve(app, 'static/agent-core.wasm');
const inputs = [
	'tools/agent/agent-core.cpp',
	'tools/agent/agent-core.h',
	'tools/agent/wasm.rsp',
	'vendor/nlohmann/json.hpp'
];

function build() {
	const hash = createHash('sha256')
		.update(compiler || image)
		.update(readFileSync(new URL(import.meta.url)));

	for (const file of inputs) hash.update(readFileSync(resolve(root, file)));
	const cached = resolve(cache, `${hash.digest('hex')}.wasm`);

	if (existsSync(cached)) return cached;

	mkdirSync(cache, { recursive: true });
	const tmp = `agent-${process.pid}.wasm`;
	const args = ['@tools/agent/wasm.rsp', '-Ivendor', inputs[0], '-o'];
	const options = { cwd: root, stdio: 'inherit', timeout: 300000 };

	let result;

	if (compiler) {
		result = spawnSync(compiler, [...args, resolve(cache, tmp)], options);
	} else {
		const docker = spawnSync('docker', ['info', '--format', '{{.ServerVersion}}'], {
			killSignal: 'SIGKILL',
			timeout: 10000
		});

		if (docker.status !== 0) {
			throw new Error(`Cannot connect to Docker to compile agent-core.wasm.

Either:
  - Install and start Docker
  - Install Emscripten and set LLAMA_UI_EMCC_BIN=/path/to/bin/em++`);
		}

		const user = process.getuid ? ['--user', `${process.getuid()}:${process.getgid()}`] : [];

		result = spawnSync(
			'docker',
			[
				'run',
				'--rm',
				...user,
				'-v',
				`${root}:/src:ro`,
				'-v',
				`${cache}:/out`,
				'-w',
				'/src',
				image,
				'em++',
				...args,
				`/out/${tmp}`
			],
			options
		);
	}

	if (result.error) throw result.error;

	if (result.status !== 0) throw new Error('Failed to compile agent-core.wasm');

	renameSync(resolve(cache, tmp), cached);

	return cached;
}

try {
	const mode = process.argv[2] || 'production';

	if (loadEnv(mode, app, 'VITE_PUBLIC_').VITE_PUBLIC_AGENTIC === 'false') {
		rmSync(output, { force: true });
	} else {
		const wasm = build();

		if (!existsSync(output) || !readFileSync(output).equals(readFileSync(wasm))) {
			copyFileSync(wasm, output);
		}
	}
} catch (error) {
	console.error(error.message);
	process.exitCode = 1;
}
