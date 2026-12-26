// Auto-compaction needs the model context size to compute its threshold. The
// model props cache expires, so the compaction checks must refresh it instead of
// silently skipping compaction while the conversation fills the window.

import { ContextOverflowError } from '@ggml-org/llama-harness';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('#lib/services/database.service.ts', () => ({
	DatabaseService: {
		createMessageBranch: vi.fn(),
		deleteMessage: vi.fn(),
		getConversation: vi.fn(),
		getConversationMessages: vi.fn(),
		updateConversation: vi.fn(),
		updateCurrentNode: vi.fn(),
		updateMessage: vi.fn()
	}
}));

vi.mock('#lib/services/props.service.ts', () => ({
	PropsService: {
		fetch: vi.fn(),
		fetchForModel: vi.fn()
	}
}));

import { SETTINGS_KEYS } from '#lib/constants/index.ts';
import { MessageRole, MessageType, ServerRole } from '#lib/enums/index.ts';
import { PropsService } from '#lib/services/props.service.ts';
import { agentMode } from '#lib/stores/agent-mode.svelte.ts';
import { chatStore } from '#lib/stores/chat/index.svelte.ts';
import { conversationsStore } from '#lib/stores/conversations/index.svelte.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import { modelsStore } from '#lib/stores/models/index.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import type { ApiLlamaCppServerProps } from '#lib/types/api.js';
import type { DatabaseConversation, DatabaseMessage } from '#lib/types/database.js';

const MODEL = 'test-model';
const N_CTX = 100_000;
const TIMINGS = { cache_n: 0, predicted_n: 0, prompt_n: 90_000 };

type PropsInternals = {
	cache: { delete(key: string): boolean };
	cacheVersion: number;
};

function makeMessage(id: string, role: MessageRole, content = 'x'): DatabaseMessage {
	return {
		children: [],
		content,
		convId: 'conv',
		id,
		parent: null,
		role,
		timestamp: 0,
		toolCalls: '',
		type: MessageType.TEXT
	} as DatabaseMessage;
}

function makeConversation(id: string): DatabaseConversation {
	return { currNode: 'a1', id, lastModified: 0, name: id };
}

function makeProps(nCtx?: number): ApiLlamaCppServerProps {
	return {
		default_generation_settings: nCtx === undefined ? {} : { n_ctx: nCtx }
	} as unknown as ApiLlamaCppServerProps;
}

function steps(count: number): DatabaseMessage[] {
	const messages: DatabaseMessage[] = [];
	const assistant = makeMessage('a1', MessageRole.ASSISTANT);

	assistant.timings = TIMINGS;

	for (let i = 0; i < count; i++) {
		messages.push(makeMessage(`u${i + 1}`, MessageRole.USER));
		messages.push(i === 0 ? assistant : makeMessage(`a${i + 1}`, MessageRole.ASSISTANT));
	}

	return messages;
}

const restore: Array<() => void> = [];

function set<T extends object, K extends keyof T>(target: T, key: K, value: T[K]): void {
	const previous = target[key];

	target[key] = value;
	restore.push(() => (target[key] = previous));
}

function clearPropsCache(): void {
	const props = modelsStore.props as unknown as PropsInternals;

	props.cache.delete(MODEL);
	props.cacheVersion++;
}

beforeEach(() => {
	vi.restoreAllMocks();
	clearPropsCache();
	set(serverStore, 'role', ServerRole.MODEL);
	set(modelsStore, 'models', [{ id: MODEL, model: MODEL, name: MODEL } as ModelOption]);
	set(settingsStore, 'config', {
		...settingsStore.config,
		[SETTINGS_KEYS.AGENTIC_AUTO_COMPACT]: true,
		[SETTINGS_KEYS.AGENTIC_AUTO_COMPACT_BUDGET_PERCENT]: '80',
		[SETTINGS_KEYS.COMPACTION_PRESERVED_STEPS]: '1',
		[SETTINGS_KEYS.MAX_TOKENS]: '0'
	});
	vi.mocked(PropsService.fetchForModel).mockResolvedValue(makeProps(N_CTX));
	vi.spyOn(console, 'warn').mockImplementation(() => {});
});

afterEach(() => {
	chatStore.clearPendingMessage('conv-auto-after');
	chatStore.clearPendingMessage('conv-auto-send');
	chatStore.clearPendingMessage('conv-auto-step');
	clearPropsCache();

	for (const fn of restore.splice(0).reverse()) fn();
});

describe('automatic compaction without cached model props', () => {
	it('refreshes the model props and compacts after an agentic run', async () => {
		const id = 'conv-auto-after';

		set(conversationsStore, 'activeConversation', makeConversation(id));
		set(
			conversationsStore,
			'activeMessages',
			steps(2).map((m) => ({ ...m, convId: id }))
		);
		const compact = vi.spyOn(chatStore, 'compactConversation').mockResolvedValue(true);
		const internals = chatStore as unknown as {
			autoCompactAfterRun(convId: string, model?: string | null): Promise<void>;
		};

		await internals.autoCompactAfterRun(id, MODEL);

		expect(PropsService.fetchForModel).toHaveBeenCalledWith(MODEL);
		expect(compact).toHaveBeenCalledTimes(1);
	});

	it('refreshes the model props and compacts between agentic steps', async () => {
		const id = 'conv-auto-step';

		set(conversationsStore, 'activeConversation', makeConversation(id));
		set(
			conversationsStore,
			'activeMessages',
			steps(2).map((m) => ({ ...m, convId: id }))
		);
		const node = makeMessage('compact', MessageRole.USER);
		const internals = chatStore as unknown as {
			compactBranch(convId: string, duringRun?: boolean): Promise<DatabaseMessage | null>;
			compactBeforeStep(
				convId: string,
				lastTimings: typeof TIMINGS,
				model?: string | null
			): Promise<DatabaseMessage | null>;
		};
		const compactBranch = vi.spyOn(internals, 'compactBranch').mockResolvedValue(node);

		await expect(internals.compactBeforeStep(id, TIMINGS, MODEL)).resolves.toBe(node);
		expect(PropsService.fetchForModel).toHaveBeenCalledWith(MODEL);
		expect(compactBranch).toHaveBeenCalledTimes(1);
	});

	it('refreshes the model props and compacts before sending a message', async () => {
		const id = 'conv-auto-send';

		vi.spyOn(agentMode, 'enabled', 'get').mockReturnValue(true);
		set(conversationsStore, 'activeConversation', makeConversation(id));
		set(
			conversationsStore,
			'activeMessages',
			steps(2).map((m) => ({ ...m, convId: id }))
		);
		const compact = vi.spyOn(chatStore, 'compactConversation').mockResolvedValue(true);
		const internals = chatStore as unknown as {
			compactBeforeSend(convId: string, content: string): Promise<boolean>;
		};

		await expect(internals.compactBeforeSend(id, 'next')).resolves.toBe(true);
		expect(PropsService.fetchForModel).toHaveBeenCalledWith(MODEL);
		expect(compact).toHaveBeenCalledTimes(1);
	});

	it('refreshes the model props before recovering from a context overflow', async () => {
		const id = 'conv-auto-overflow';
		const error = new ContextOverflowError('context size exceeded', {
			n_ctx: N_CTX,
			n_prompt_tokens: 110_000
		});
		const internals = chatStore as unknown as {
			canRecoverFromOverflow(convId: string, error: unknown): Promise<boolean>;
		};

		set(conversationsStore, 'activeConversation', makeConversation(id));
		vi.spyOn(agentMode, 'enabled', 'get').mockReturnValue(true);

		await expect(internals.canRecoverFromOverflow(id, error)).resolves.toBe(true);
		expect(PropsService.fetchForModel).toHaveBeenCalledWith(MODEL);
	});

	it('warns when automatic compaction has no threshold', async () => {
		vi.mocked(PropsService.fetchForModel).mockResolvedValue(makeProps());
		const internals = chatStore as unknown as {
			autoCompactThreshold(model?: string | null): Promise<number | null>;
		};

		await expect(internals.autoCompactThreshold(MODEL)).resolves.toBeNull();
		expect(console.warn).toHaveBeenCalled();
	});
});
