/**
 * A canned llama-server for demos and e2e checks that should not need a real one, or a model:
 * routes its endpoints in the browser, so nothing reaches a server and no model loads.
 */

import type { BrowserContext, Page } from '@playwright/test';

export interface MockToolCall {
	/** The tool the assistant calls */
	name: string;
	/** Its arguments, streamed as a single JSON chunk */
	arguments?: Record<string, unknown>;
}

export interface MockServerOptions {
	/** Model ids the router lists, all loaded. */
	models?: string[];
	/** The assistant's reply to every message, streamed a word per chunk. */
	reply?: string;
	/**
	 * Tool calls the assistant makes before replying, one per completion request, in order;
	 * later requests get `reply`. A scripted call runs in the app's agentic loop, so the mock
	 * advertises the browser's tools the way --ui-agent does.
	 */
	toolCalls?: MockToolCall[];
}

const streamChunk = (delta: object, finish: null | string = null) =>
	`data: ${JSON.stringify({ choices: [{ delta, finish_reason: finish, index: 0 }], object: 'chat.completion.chunk' })}\n\n`;

function completionStream(reply: string): string {
	const words = reply.match(/\S+\s*/g) ?? [];

	return [
		streamChunk({ role: 'assistant' }),
		...words.map((word) => streamChunk({ content: word })),
		streamChunk({}, 'stop'),
		'data: [DONE]\n\n'
	].join('');
}

function toolCallStream(call: MockToolCall): string {
	return [
		streamChunk({
			role: 'assistant',
			tool_calls: [
				{
					function: { arguments: JSON.stringify(call.arguments ?? {}), name: call.name },
					id: `call_${call.name}`,
					index: 0,
					type: 'function'
				}
			]
		}),
		streamChunk({}, 'tool_calls'),
		'data: [DONE]\n\n'
	].join('');
}

/** Call before the page opens; a demo sets `test.use({ mockServer: {...} })` instead. */
export async function mockLlamaServer(
	target: BrowserContext | Page,
	{
		models = ['ggml-org/gemma-3-4b-it-GGUF:Q4_K_M'],
		reply = 'Hello! How can I help?',
		toolCalls = []
	}: MockServerOptions = {}
): Promise<void> {
	const data = models.map((id) => ({
		id,
		object: 'model',
		owned_by: 'llamacpp',
		status: { value: 'loaded' }
	}));

	// the scripted tool calls, one per completion request; later requests get the reply
	let completions = 0;

	await target.route(/\/props(\?|$)/, (route) =>
		route.fulfill({
			json: {
				build_info: 'mock',
				model_path: 'none',
				role: 'router',
				// a scripted tool call runs in the app's agentic loop, which needs the
				// server to ask for it, as --ui-agent does
				ui_agent: toolCalls.length > 0,
				ui_settings: {}
			}
		})
	);
	await target.route(/\/(v1\/)?models(\?|$)/, (route) =>
		route.fulfill({ json: { data, object: 'list' } })
	);
	await target.route(/\/models\/(load|unload)$/, (route) =>
		route.fulfill({ json: { success: true } })
	);
	await target.route(/\/models\/sse$/, (route) => route.abort());
	await target.route(/\/tools(\?|$)/, (route) => route.fulfill({ json: [] }));
	await target.route(/\/v1\/streams\/lookup$/, (route) => route.fulfill({ status: 404 }));
	await target.route(/\/v1\/chat\/completions$/, (route) => {
		const call = toolCalls[completions++];

		route.fulfill({
			body: call ? toolCallStream(call) : completionStream(reply),
			headers: { 'content-type': 'text/event-stream' }
		});
	});
}
