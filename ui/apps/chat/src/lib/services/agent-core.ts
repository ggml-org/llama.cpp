import type { AgentInput, AgentOutput } from '#lib/enums/agent-core.enums.ts';
import { withBase } from '#lib/utils/base-path.ts';

interface AgentExports extends WebAssembly.Exports {
	memory: WebAssembly.Memory;
	_initialize(): void;
	malloc(size: number): number;
	free(ptr: number): void;
	agent_init(): number;
	agent_free(ctx: number): void;
	agent_push(ctx: number, event: number): number;
	agent_tick(ctx: number): number;
}

const encoder = new TextEncoder();
const decoder = new TextDecoder('utf-8', { ignoreBOM: true });
const eventBytes = 6 * Uint32Array.BYTES_PER_ELEMENT;

let loading: Promise<AgentExports> | undefined;

function supportsExceptionReferences() {
	// (module (type (func (param exnref))))
	return WebAssembly.validate(Uint8Array.of(0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 1, 105, 0));
}

function wasi(memory: () => WebAssembly.Memory) {
	const badFileDescriptor = () => 8;

	return {
		environ_get: () => 0,
		environ_sizes_get(count: number, size: number) {
			const view = new DataView(memory().buffer);

			view.setUint32(count, 0, true);
			view.setUint32(size, 0, true);

			return 0;
		},
		fd_close: badFileDescriptor,
		fd_seek: badFileDescriptor,
		fd_write: badFileDescriptor,
		poll_oneoff: () => 52,
		proc_exit(code: number) {
			throw new Error(`agent-core.wasm exited with code ${code}`);
		}
	};
}

async function load() {
	const supportsExnref = supportsExceptionReferences();
	const response = await fetch(withBase('/agent-core.wasm'));

	if (!response.ok) throw new Error(`Loading agent-core.wasm failed: ${response.status}`);

	const bytes = await response.arrayBuffer();

	// older emscripten builds can still run without exnref
	if (!supportsExnref && !WebAssembly.validate(bytes)) {
		throw new Error(
			'Browser agent requires WebAssembly exception references (exnref). Update your browser or use server mode.'
		);
	}

	const { instance } = await WebAssembly.instantiate(bytes, {
		env: { emscripten_notify_memory_growth() {} },
		wasi_snapshot_preview1: wasi(() => wasm.memory)
	});
	const wasm = instance.exports as AgentExports;

	wasm._initialize();

	return wasm;
}

export type AgentCore = Awaited<ReturnType<typeof createAgentCore>>;

export async function createAgentCore() {
	loading ??= load().catch((error) => {
		loading = undefined;

		throw error;
	});
	const wasm = await loading;

	let ctx = wasm.agent_init();

	if (!ctx) throw new Error('Cannot initialize agent-core');

	return {
		free() {
			if (ctx) wasm.agent_free(ctx);

			ctx = 0;
		},
		push(
			type: AgentInput,
			{
				json,
				raw,
				re = 0,
				sess = 0
			}: { sess?: number; re?: number; json?: unknown; raw?: string } = {}
		) {
			if (!ctx) throw new Error('Agent context closed');

			const body = json === undefined ? undefined : encoder.encode(JSON.stringify(json));
			const bytes = raw === undefined ? undefined : encoder.encode(raw);
			const ptr = wasm.malloc(eventBytes + (body?.length ?? 0) + 1 + (bytes?.length ?? 0) + 1);

			if (!ptr) throw new Error('Cannot allocate agent input');

			try {
				const memory = new Uint8Array(wasm.memory.buffer);
				const data = ptr + eventBytes;
				const text = data + (body?.length ?? 0) + 1;

				new Uint32Array(memory.buffer, ptr, 6).set([
					type,
					sess,
					re,
					body ? data : 0,
					bytes ? text : 0,
					bytes?.length ?? 0
				]);

				if (body) {
					memory.set(body, data);
					memory[text - 1] = 0;
				}

				if (bytes) memory.set(bytes, text);

				const result = wasm.agent_push(ctx, ptr);

				if (result < 0) throw new Error(`Invalid agent input: ${type}`);

				return result;
			} finally {
				wasm.free(ptr);
			}
		},
		tick() {
			if (!ctx) throw new Error('Agent context closed');

			const ptr = wasm.agent_tick(ctx);

			if (!ptr) return null;

			const memory = new Uint8Array(wasm.memory.buffer);
			const [type, sess, id, data, text, length] = new Uint32Array(memory.buffer, ptr, 6);

			return {
				id,
				json: data
					? JSON.parse(decoder.decode(memory.subarray(data, memory.indexOf(0, data))))
					: {},
				raw: text ? decoder.decode(memory.subarray(text, text + length)) : '',
				sess,
				type: type as AgentOutput
			};
		}
	};
}
