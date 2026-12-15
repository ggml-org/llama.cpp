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

async function load() {
	const response = await fetch(withBase('/agent-core.wasm'));

	if (!response.ok) throw new Error(`Loading agent-core.wasm failed: ${response.status}`);

	const { instance } = await WebAssembly.instantiate(await response.arrayBuffer(), {
		env: { emscripten_notify_memory_growth() {} }
	});
	const wasm = instance.exports as AgentExports;

	wasm._initialize();

	return wasm;
}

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
