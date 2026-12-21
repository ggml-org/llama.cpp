import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { zstdDecompressSync } from 'node:zlib';
import { extract } from 'tar';
import { loadEnv } from 'vite';

const app = resolve(import.meta.dirname, '..');
const output = resolve(app, 'static/agent-core.wasm');
const mode = process.argv[2] || 'production';

if (loadEnv(mode, app, 'VITE_PUBLIC_').VITE_PUBLIC_AGENTIC === 'false') {
	rmSync(output, { force: true });
	process.exit(0);
}

if (!('Suspending' in WebAssembly) && !process.execArgv.includes('--experimental-wasm-jspi')) {
	execFileSync(
		process.execPath,
		['--experimental-wasm-jspi', '--experimental-wasm-exnref', ...process.argv.slice(1)],
		{
			stdio: 'inherit',
			timeout: 600000
		}
	);
	process.exit(0);
}

const root = resolve(process.env.LLAMA_UI_SOURCE_ROOT || resolve(app, '../../..'));
const cache = resolve(app, 'node_modules/.cache/agent/trynix');
const revision = '670604710d4e2d3f4079dd11782e31437542da50';
const sdkHashes: Record<string, string> = {
	'arm64-linux': '9f80f1cf1a9fcbcd205a9ac1f0a73b3e979b1f21a91838969429a4fd6401c76d',
	'arm64-macos': '257b6c4cf1fa06006418c59e7c53a5ccf7d7020a8f18698ddef5550c17db3109',
	'arm64-windows': '954213d3a1dd008ae82d0b028a1721f51dc1dd4c41b1ec12595b8c7ebff4e7c5',
	'riscv64-linux': 'd05bf40ae35a65ff1261b5b294145477ea5bcbd8f3dcce648e901eb0d03e7e31',
	'x86_64-linux': '92848e3c1e3ba924d88489232ab916af7e7ff143ae9dd5f0e437ee0ba4e88d72',
	'x86_64-macos': '6499bc021cfe4d9130505ea54e3fa2334c994db8839051fb400eefbbe55f3b52',
	'x86_64-windows': '1b7b1a913800d15a033e70ec0d2ea5809023e683e08d0d57fd88c752545935ab'
};
const arch = process.arch === 'x64' ? 'x86_64' : process.arch;
const os =
	process.platform === 'darwin'
		? 'macos'
		: process.platform === 'win32'
			? 'windows'
			: process.platform;
const host = `${arch}-${os}`;
const flags = [
	'--driver-mode=g++',
	'-std=c++17',
	'-Oz',
	'-DNDEBUG',
	'-Ivendor',
	'-mexec-model=reactor',
	'-fwasm-exceptions',
	'-mllvm',
	'-wasm-use-legacy-eh=false',
	'-lunwind',
	'-Wl,--strip-all,--initial-memory=67108864,--threads=1',
	'-Wl,--export=malloc,--export=free,--export=agent_init,--export=agent_tick,--export=agent_push,--export=agent_free',
	'tools/agent/agent-core.cpp',
	'-o'
];
const libraries = [
	{
		name: '89n0gcl1yjp37ycca45rn50h7lms5p6f-glibc-2.40-66',
		sha256: '8254079c181222c7fa778c64d439eb8b53bdfc01c15b13744cae71b7e7ffd846',
		url: 'nar/0inqzzkvfwdf9is16ny107ybslwbxcwx8r4cfzxcf8hj32f0fm42.nar.xz'
	},
	{
		name: '4wdz42ns29ys6fm1xak68bnp51nxhd2s-zlib-1.3.1',
		sha256: '1d488ddc2761573f6e95fc6e2d9d69f9b0519be3f461182e1c91b71738458491',
		url: 'nar/14c48lw1gdwi3hp1hqglwfdm3c7rd6fjsvpwjmp3ymv14zf8sj0x.nar.xz'
	},
	{
		name: 'qipd93x9gjyiygqk673rd2ssnf8y7jj0-gcc-14.3.0-lib',
		sha256: 'a02f3ab6979c91ae371681aae6eaf33903a67ae665a2a67b49e177dab7269f94',
		url: 'nar/154z4svxlxz195xsd8k5wrxac0rrygmfdal12qvsx4cwjyv3lbx0.nar.xz'
	},
	{
		name: 'mk63jqhphcmx73sb4bd17aqf9kmk7hh5-ncurses-6.5',
		sha256: '1585df9fae1ea4f18027f0959a180ceec7325e0593203b52a5dbc0855aa2b2ba',
		url: 'nar/1fmjl9d8bh6vlm93n84k0mg35izf1hc9m5gh4y0g390ymsgxz18m.nar.xz'
	},
	{
		name: '7yd21750d8mfw2ycsp2fiifa4l4wsscp-xgcc-14.3.0-libgcc',
		sha256: '48cacc283478b8a18e2e8fa33d28b680271340d29f229da6796a632abe455c1f',
		url: 'nar/08gdnwlldww3x2b8g7ikz81kl4zbvhy2z5qn7ynxjf78yn7bm59b.nar.zst'
	},
	{
		name: 'gs54dhln35mxlj7h2wybxl5dv8pisk7w-zstd-1.5.7',
		sha256: '42771d9297a2304b68722e8a00b3085e78939820124174d20365d7d2893d04e8',
		url: 'nar/1s047n4x5mv50g978h8j42c96y2y12rh12iff9l4nc52jy91sxs2.nar.xz'
	}
];
const inputs = [
	'tools/agent/agent-core.cpp',
	'tools/agent/agent-core.h',
	'vendor/nlohmann/json.hpp'
];

function save(path: string, data: Uint8Array | string) {
	const tmp = `${path}.${process.pid}`;

	writeFileSync(tmp, data);
	renameSync(tmp, path);
}

async function download(url: string) {
	console.log('Fetching', url);
	const response = await fetch(url, { signal: AbortSignal.timeout(120000) });

	if (!response.ok) throw new Error(`${url}: ${response.status}`);

	return Buffer.from(await response.arrayBuffer());
}

async function unpack(name: string, url: string, checksum: string, algorithm = 'sha512') {
	const dir = resolve(cache, name);

	if (existsSync(dir)) return;

	const bytes = await download(url);

	if (
		createHash(algorithm)
			.update(bytes)
			.digest(algorithm === 'sha512' ? 'base64' : 'hex') !== checksum
	)
		throw new Error(`Invalid ${name} archive`);

	const tmp = `${dir}.${process.pid}`;

	mkdirSync(tmp);
	try {
		await extract({ cwd: tmp, input: bytes, strip: 1 });
		renameSync(tmp, dir);
	} finally {
		rmSync(tmp, { force: true, recursive: true });
	}
}

async function getSdk(platform: string) {
	const sdk = `wasi-sdk-35.0-${platform}`;

	await unpack(
		sdk,
		`https://github.com/WebAssembly/wasi-sdk/releases/download/wasi-sdk-35/${sdk}.tar.gz`,
		sdkHashes[platform],
		'sha256'
	);

	return resolve(cache, sdk);
}

async function build() {
	if (!sdkHashes[host]) return buildEmulated();

	const sdk = await getSdk(host);
	const clang = resolve(sdk, 'bin', os === 'windows' ? 'clang.exe' : 'clang');
	const tmp = resolve(cache, `agent-core-${process.pid}.wasm`);

	try {
		console.log(`Compiling with ${clang}`);
		execFileSync(clang, [...flags, tmp], { cwd: root, stdio: 'inherit', timeout: 120000 });

		return readFileSync(tmp);
	} catch (error) {
		if (!['ENOENT', 'ENOEXEC'].includes((error as NodeJS.ErrnoException).code ?? '')) throw error;

		return buildEmulated();
	} finally {
		rmSync(tmp, { force: true });
	}
}

async function buildEmulated() {
	const kernel = 'unkernel-0.3.0-261211-8c60aa6';
	const xz = 'xz-decompress-0.2.3';

	console.log('Compiling with unkernel');
	const [sdk] = await Promise.all([
		getSdk('arm64-linux'),
		unpack(
			revision,
			`https://codeload.github.com/fzakaria/trynix/tar.gz/${revision}`,
			'RV/H6gLVamsaUNsi4H1oEwoQeG5LuJhZBHSl2WF6Ltv5SGg0SZUiHHhsadj+6QSzmm9NVbD2+J2OapeIMWh2jA=='
		),
		unpack(
			kernel,
			`https://registry.npmjs.org/unkernel/-/${kernel}.tgz`,
			'jT9F0JIsmmdXmi2217tgIWDaE5HtquEUkrlj8mhFLBdKhTqlXebkZUqVgoavG6YUThvKMOQB9dnZreEOrpn+8g=='
		),
		unpack(
			xz,
			`https://registry.npmjs.org/xz-decompress/-/${xz}.tgz`,
			'O8v6HG8T0PrKBcpyWA13GkSYWFvncwzuzcLx5A7++l3HsE3atmoetXjIxrZ/JV/nbvSZ7WS4+3XvREZuVn+rEA=='
		)
	]);
	const load = (path: string) => import(pathToFileURL(resolve(cache, path)).href);
	const trynix = (name: string) => load(`${revision}/site/js/${name}.js`);
	const { createKernel, MemoryFs, nodeFs } = await load(`${kernel}/dist/node.mjs`);
	const {
		default: { XzReadableStream }
	} = await load(`${xz}/dist/package/xz-decompress.js`);
	const { parseNar } = await trynix('nar');
	const { memoryFsCalls } = await trynix('share');
	const { writeEntries } = await trynix('store');
	const files = new MemoryFs();
	const fs = memoryFsCalls(files);

	await Promise.all(
		libraries.map(async ({ name, sha256, url }) => {
			const path = resolve(cache, `${name}.nar`);
			const bytes = existsSync(path)
				? readFileSync(path)
				: await download(`https://cache.nixos.org/${url}`);

			if (createHash('sha256').update(bytes).digest('hex') !== sha256)
				throw new Error(`Invalid NAR: ${name}`);

			if (!existsSync(path)) save(path, bytes);

			const nar = url.endsWith('.zst')
				? zstdDecompressSync(bytes)
				: new Uint8Array(
						await new Response(new XzReadableStream(new Response(bytes).body)).arrayBuffer()
					);

			writeEntries(fs, `/share/nix/store/${name}`, parseNar(nar));
		})
	);
	const vm = await createKernel({ memoryMiB: 2048 });

	try {
		await vm.mount('/share', files, { readOnly: true });
		await vm.mount('/sdk', nodeFs(sdk), { readOnly: true });
		const work = new MemoryFs();

		for (const file of inputs) work.writeFile(file, readFileSync(resolve(root, file)));
		await vm.mount('/src', work);
		const libs = libraries.map(({ name }) => `/nix/store/${name}/lib`);
		const command = `
			ln -s /share/nix /nix
			mkdir -p /lib
			ln -s ${libs[0]}/ld-linux-aarch64.so.1 /lib/ld-linux-aarch64.so.1
			export LD_LIBRARY_PATH=${libs.join(':')}
			cd /src
			/sdk/bin/clang ${flags.join(' ')} agent-core.wasm
		`;
		const job = await vm.spawn('/bin/sh', ['-ec', command], { pty: false });

		async function pipe(stream: AsyncIterable<Uint8Array>, out: NodeJS.WriteStream) {
			for await (const chunk of stream) out.write(chunk);
		}

		await Promise.all([
			job.ended,
			pipe(job.stdout, process.stdout),
			pipe(job.stderr, process.stderr)
		]);

		if (job.exitCode !== 0) throw new Error(`Build failed: ${job.exitCode}`);

		return work.readFile('agent-core.wasm');
	} finally {
		vm.stop();
	}
}

mkdirSync(cache, { recursive: true });
const hash = createHash('sha256').update(readFileSync(import.meta.filename));

for (const file of inputs) hash.update(readFileSync(resolve(root, file)));
const artifact = resolve(cache, `${hash.digest('hex')}.wasm`);
const wasm = existsSync(artifact) ? readFileSync(artifact) : await build();
const module = new WebAssembly.Module(wasm);
const exports = new Set(WebAssembly.Module.exports(module).map(({ name }) => name));

for (const name of [
	'memory',
	'_initialize',
	'malloc',
	'free',
	'agent_init',
	'agent_free',
	'agent_push',
	'agent_tick'
]) {
	if (!exports.has(name)) throw new Error(`Missing agent-core.wasm export: ${name}`);
}

if (!existsSync(artifact)) save(artifact, wasm);

if (!existsSync(output) || !readFileSync(output).equals(wasm)) save(output, wasm);

console.log(`Built agent-core.wasm (${wasm.length} bytes)`);
