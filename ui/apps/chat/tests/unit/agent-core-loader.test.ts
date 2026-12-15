import { activateBuiltInTools } from '../helpers/built-in-tools';
import * as agentCore from '#lib/services/agent-core.ts';
import { ChatService } from '#lib/services/chat.service.ts';
import { agentMode } from '#lib/stores/agent-mode.svelte.ts';
import { chatStore } from '#lib/stores/chat/index.svelte.ts';
import { toolsStore } from '#lib/stores/tools.svelte.ts';
import type { DatabaseMessage } from '#lib/types/database.js';
import { readFileSync } from 'node:fs';
import { toast } from 'svelte-sonner';
import { afterEach, expect, it, vi } from 'vitest';

afterEach(() => {
	vi.restoreAllMocks();
	vi.unstubAllGlobals();
});

it('reports missing exception support before instantiation and allows a retry', async () => {
	const validate = vi.spyOn(WebAssembly, 'validate').mockReturnValue(false);
	const instantiate = vi.spyOn(WebAssembly, 'instantiate');
	const fetch = vi.fn(async () => new Response(readFileSync('static/agent-core.wasm')));

	vi.stubGlobal('fetch', fetch);
	await expect(agentCore.createAgentCore()).rejects.toThrow('exnref');
	expect(validate).toHaveBeenCalledBefore(fetch);
	expect(instantiate).not.toHaveBeenCalled();

	validate.mockRestore();
	const core = await agentCore.createAgentCore();

	try {
		expect(core.tick()).toBeNull();
	} finally {
		core.free();
	}
});

it('sends the original message without tools and disables the browser agent after a load failure', async () => {
	await activateBuiltInTools();
	const load = vi
		.spyOn(agentCore, 'createAgentCore')
		.mockRejectedValue(new Error('WASM unavailable'));
	const notify = vi.spyOn(toast, 'error').mockReturnValue(1);
	const send = vi.spyOn(ChatService, 'sendMessage').mockResolvedValue(undefined);

	vi.spyOn(console, 'error').mockImplementation(() => {});
	vi.spyOn(toolsStore, 'getEnabledToolsForLLM').mockReturnValue([
		{ function: { name: 'get_datetime', parameters: {} }, type: 'function' }
	]);

	for (const content of ['first', 'second']) {
		const messages = [{ content, role: 'user' }] as DatabaseMessage[];

		await chatStore.streamChatCompletion(messages, {
			convId: 'conv',
			id: content
		} as DatabaseMessage);
		expect(send.mock.calls.at(-1)?.[0]).toEqual(messages);
		expect(send.mock.calls.at(-1)?.[1]).not.toHaveProperty('tools');
	}

	expect(send).toHaveBeenCalledTimes(2);
	expect(load).toHaveBeenCalledTimes(1);
	expect(notify).toHaveBeenCalledTimes(1);
	expect(agentMode.enabled).toBe(false);
	expect(toolsStore.providers).toEqual([]);
	expect(chatStore.autoCompactEnabled).toBe(false);
});
