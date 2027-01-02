// Auto-compaction and context-size lookup across MODEL and ROUTER modes,
// including TTL expiration of cached /props entries during long agentic runs.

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

import { ContextOverflowError } from '@ggml-org/llama-harness';
import { MODEL_PROPS_CACHE, SETTING_CONFIG_DEFAULT, SETTINGS_KEYS } from '#lib/constants/index.ts';
import { MessageRole, MessageType, ServerModelStatus, ServerRole } from '#lib/enums/index.ts';
import { DatabaseService } from '#lib/services/database.service.ts';
import { PropsService } from '#lib/services/props.service.ts';
import { chatStore } from '#lib/stores/chat/index.svelte.ts';
import { conversationsStore } from '#lib/stores/conversations/index.svelte.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import { modelsStore } from '#lib/stores/models/index.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import type {
	ApiLlamaCppServerProps,
	ApiModelDataEntry,
	ChatMessageTimings,
	DatabaseMessage,
	DatabaseMessageExtra,
	ModelOption
} from '#lib/types/index.ts';

const CONV_ID = 'conv-compact';
const MODEL_ID = 'org/model:Q4_K_M';
const N_CTX = 65536;
const OVER_THRESHOLD_TOKENS = 55000;

type ChatStoreInternal = {
	autoCompactAfterRun(convId: string, model?: string | null): Promise<void>;
	canRecoverFromOverflow(convId: string, error: unknown): boolean;
	compactBeforeSend(
		convId: string,
		content: string,
		extras?: DatabaseMessageExtra[]
	): Promise<boolean>;
	compactBeforeStep(
		convId: string,
		lastTimings: ChatMessageTimings | undefined,
		model?: string | null,
		signal?: AbortSignal
	): Promise<DatabaseMessage | null>;
	compactBranch(convId: string, duringRun?: boolean): Promise<DatabaseMessage | null>;
	recoverFromOverflow(
		convId: string,
		failedMessageId: string,
		error: ContextOverflowError,
		model?: string | null
	): Promise<void>;
};

const internalChat = chatStore as unknown as ChatStoreInternal;

function makeProps(nCtx: number): ApiLlamaCppServerProps {
	return {
		default_generation_settings: { n_ctx: nCtx },
		modalities: { audio: false, video: false, vision: false },
		model_path: `/models/${MODEL_ID}`
	} as unknown as ApiLlamaCppServerProps;
}

function makeRouterEntry(id: string, status: ServerModelStatus): ApiModelDataEntry {
	return {
		created: 0,
		id,
		in_cache: true,
		object: 'model',
		owned_by: 'llamacpp',
		path: `/models/${id}`,
		status: { value: status }
	};
}

function makeModelOption(model: string): ModelOption {
	return { capabilities: [], id: model, model, name: model };
}

function makeMessage(
	id: string,
	role: MessageRole,
	content: string,
	overrides: Partial<DatabaseMessage> = {}
): DatabaseMessage {
	return {
		children: [],
		content,
		convId: CONV_ID,
		id,
		parent: null,
		role,
		timestamp: 1000,
		type: MessageType.TEXT,
		...overrides
	} as DatabaseMessage;
}

async function openConversationWithMessages(messages: DatabaseMessage[]) {
	vi.mocked(DatabaseService.getConversation).mockResolvedValue({
		currNode: messages.at(-1)?.id ?? null,
		id: CONV_ID,
		lastModified: 1000,
		name: CONV_ID
	});
	vi.mocked(DatabaseService.getConversationMessages).mockResolvedValue(messages);

	expect(await conversationsStore.loadConversation(CONV_ID)).toBe(true);
}

function makeBranch(promptTokens: number): DatabaseMessage[] {
	return [
		makeMessage('u1', MessageRole.USER, 'first question'),
		makeMessage('a1', MessageRole.ASSISTANT, 'first answer', {
			model: MODEL_ID,
			parent: 'u1',
			timings: { prompt_n: 1000 }
		}),
		makeMessage('u2', MessageRole.USER, 'second question', { parent: 'a1' }),
		makeMessage('a2', MessageRole.ASSISTANT, 'second answer', {
			model: MODEL_ID,
			parent: 'u2',
			timings: { prompt_n: promptTokens }
		}),
		makeMessage('u3', MessageRole.USER, 'third question', { parent: 'a2' }),
		makeMessage('a3', MessageRole.ASSISTANT, 'third answer', {
			model: MODEL_ID,
			parent: 'u3',
			timings: { prompt_n: promptTokens }
		})
	];
}

function setupRouterModel(status = ServerModelStatus.LOADED) {
	serverStore.role = ServerRole.ROUTER;
	serverStore.props = null;
	modelsStore.models = [makeModelOption(MODEL_ID)];
	modelsStore.routerModels = [makeRouterEntry(MODEL_ID, status)];
	modelsStore.selectedModelId = MODEL_ID;
	modelsStore.selectedModelName = MODEL_ID;
}

let prevRole: typeof serverStore.role;
let prevServerProps: typeof serverStore.props;
let prevModels: typeof modelsStore.models;
let prevRouterModels: typeof modelsStore.routerModels;
let prevSelectedId: typeof modelsStore.selectedModelId;
let prevSelectedName: typeof modelsStore.selectedModelName;
let prevConfig: typeof settingsStore.config;

beforeEach(() => {
	vi.useFakeTimers();
	vi.setSystemTime(new Date('2026-01-01T00:00:00Z'));

	prevRole = serverStore.role;
	prevServerProps = serverStore.props;
	prevModels = modelsStore.models;
	prevRouterModels = modelsStore.routerModels;
	prevSelectedId = modelsStore.selectedModelId;
	prevSelectedName = modelsStore.selectedModelName;
	prevConfig = { ...settingsStore.config };

	settingsStore.config = {
		...SETTING_CONFIG_DEFAULT,
		max_tokens: 0,
		[SETTINGS_KEYS.AGENTIC_AUTO_COMPACT]: true,
		[SETTINGS_KEYS.AGENTIC_AUTO_COMPACT_BUDGET_PERCENT]: 80,
		[SETTINGS_KEYS.COMPACTION_PRESERVED_STEPS]: 1
	};

	modelsStore.props.invalidateModelProps(MODEL_ID);
	chatStore.clearPendingMessage(CONV_ID);
});

afterEach(() => {
	vi.useRealTimers();
	vi.restoreAllMocks();
	modelsStore.props.invalidateModelProps(MODEL_ID);

	serverStore.role = prevRole;
	serverStore.props = prevServerProps;
	modelsStore.models = prevModels;
	modelsStore.routerModels = prevRouterModels;
	modelsStore.selectedModelId = prevSelectedId;
	modelsStore.selectedModelName = prevSelectedName;
	settingsStore.config = prevConfig;
});

describe('model context size resolution across TTL expiration', () => {
	it('falls back to serverStore.contextSize in MODEL mode without per-model props cache', () => {
		const fetchForModel = vi.spyOn(PropsService, 'fetchForModel');

		serverStore.role = ServerRole.MODEL;
		serverStore.props = makeProps(N_CTX);
		modelsStore.models = [makeModelOption(MODEL_ID)];
		modelsStore.routerModels = [];

		expect(modelsStore.contextSizeOf(MODEL_ID)).toBe(N_CTX);
		expect(modelsStore.activeContextSize).toBe(N_CTX);
		expect(fetchForModel).not.toHaveBeenCalled();
	});

	it('keeps last-known context size in ROUTER mode after the props cache TTL expires', async () => {
		setupRouterModel();
		vi.spyOn(PropsService, 'fetchForModel').mockResolvedValue(makeProps(N_CTX));

		await modelsStore.props.fetchModelProps(MODEL_ID);
		expect(modelsStore.contextSizeOf(MODEL_ID)).toBe(N_CTX);
		expect(modelsStore.props.isModelPropsFresh(MODEL_ID)).toBe(true);

		vi.advanceTimersByTime(MODEL_PROPS_CACHE.TTL_MS + 1);

		expect(modelsStore.props.isModelPropsFresh(MODEL_ID)).toBe(false);
		expect(modelsStore.contextSizeOf(MODEL_ID)).toBe(N_CTX);
	});

	it('clears fetching state and keeps last-known props when a refresh fails', async () => {
		setupRouterModel();

		const fetchForModel = vi
			.spyOn(PropsService, 'fetchForModel')
			.mockResolvedValueOnce(makeProps(N_CTX))
			.mockRejectedValueOnce(new Error('network error'));

		vi.spyOn(console, 'warn').mockImplementation(() => {});

		await modelsStore.props.fetchModelProps(MODEL_ID);
		vi.advanceTimersByTime(MODEL_PROPS_CACHE.TTL_MS + 1);

		const refreshed = await modelsStore.props.fetchModelProps(MODEL_ID);

		expect(refreshed).toBeNull();
		expect(fetchForModel).toHaveBeenCalledTimes(2);
		expect(modelsStore.props.isModelPropsFetching(MODEL_ID)).toBe(false);
		expect(modelsStore.props.isModelPropsFresh(MODEL_ID)).toBe(false);
		expect(modelsStore.contextSizeOf(MODEL_ID)).toBe(N_CTX);
	});

	it('drops cached context size when an expired model is unloaded during ensureContextSizeOf', async () => {
		setupRouterModel();

		const fetchForModel = vi
			.spyOn(PropsService, 'fetchForModel')
			.mockResolvedValue(makeProps(N_CTX));

		await modelsStore.props.fetchModelProps(MODEL_ID);
		expect(modelsStore.contextSizeOf(MODEL_ID)).toBe(N_CTX);

		modelsStore.routerModels = [makeRouterEntry(MODEL_ID, ServerModelStatus.UNLOADED)];
		vi.advanceTimersByTime(MODEL_PROPS_CACHE.TTL_MS + 1);

		expect(await modelsStore.ensureContextSizeOf(MODEL_ID)).toBeNull();
		expect(modelsStore.contextSizeOf(MODEL_ID)).toBeNull();
		expect(fetchForModel).toHaveBeenCalledTimes(1);
	});

	it('drops cached context size when a model is invalidated or unloaded', async () => {
		setupRouterModel();

		const fetchForModel = vi
			.spyOn(PropsService, 'fetchForModel')
			.mockResolvedValue(makeProps(N_CTX));

		await modelsStore.props.fetchModelProps(MODEL_ID);
		expect(modelsStore.contextSizeOf(MODEL_ID)).toBe(N_CTX);

		modelsStore.props.invalidateModelProps(MODEL_ID);
		modelsStore.routerModels = [makeRouterEntry(MODEL_ID, ServerModelStatus.UNLOADED)];

		expect(modelsStore.contextSizeOf(MODEL_ID)).toBeNull();
		expect(await modelsStore.ensureContextSizeOf(MODEL_ID)).toBeNull();
		expect(fetchForModel).toHaveBeenCalledTimes(1);
	});
});

describe('auto-compaction when model props cache expires or is cold', () => {
	it('refreshes expired props and compacts in compactBeforeStep', async () => {
		setupRouterModel();

		const fetchForModel = vi
			.spyOn(PropsService, 'fetchForModel')
			.mockResolvedValueOnce(makeProps(N_CTX))
			.mockResolvedValueOnce(makeProps(32768));

		await modelsStore.props.fetchModelProps(MODEL_ID);
		await openConversationWithMessages(makeBranch(28000));

		const compactNode = makeMessage('c1', MessageRole.USER, 'summary', {
			type: MessageType.COMPACTION
		});
		const compactBranch = vi.spyOn(internalChat, 'compactBranch').mockResolvedValue(compactNode);

		vi.advanceTimersByTime(MODEL_PROPS_CACHE.TTL_MS + 1);

		// 28000 is below 80% of the old 65536 window (52428) but above 80% of the refreshed 32768 window (26214)
		const result = await internalChat.compactBeforeStep(CONV_ID, { prompt_n: 28000 }, MODEL_ID);

		expect(fetchForModel).toHaveBeenCalledTimes(2);
		expect(compactBranch).toHaveBeenCalledWith(CONV_ID, true);
		expect(result).toBe(compactNode);
	});

	it('retains last-known context size when refreshing expired props fails transiently', async () => {
		setupRouterModel();

		const fetchForModel = vi
			.spyOn(PropsService, 'fetchForModel')
			.mockResolvedValueOnce(makeProps(N_CTX))
			.mockRejectedValueOnce(new Error('temporary network error'));
		const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});

		await modelsStore.props.fetchModelProps(MODEL_ID);
		await openConversationWithMessages(makeBranch(OVER_THRESHOLD_TOKENS));

		const compactNode = makeMessage('c1', MessageRole.USER, 'summary', {
			type: MessageType.COMPACTION
		});
		const compactBranch = vi.spyOn(internalChat, 'compactBranch').mockResolvedValue(compactNode);

		vi.advanceTimersByTime(MODEL_PROPS_CACHE.TTL_MS + 1);

		const result = await internalChat.compactBeforeStep(
			CONV_ID,
			{ prompt_n: OVER_THRESHOLD_TOKENS },
			MODEL_ID
		);

		expect(fetchForModel).toHaveBeenCalledTimes(2);
		expect(compactBranch).toHaveBeenCalledWith(CONV_ID, true);
		expect(result).toBe(compactNode);
		expect(warn).toHaveBeenCalled();
	});

	it('skips compaction without fetching when aborted during props refresh', async () => {
		setupRouterModel();

		const controller = new AbortController();

		vi.spyOn(PropsService, 'fetchForModel').mockImplementation(async () => {
			controller.abort();

			return makeProps(N_CTX);
		});

		await openConversationWithMessages(makeBranch(OVER_THRESHOLD_TOKENS));

		const compactBranch = vi.spyOn(internalChat, 'compactBranch');
		const result = await internalChat.compactBeforeStep(
			CONV_ID,
			{ prompt_n: OVER_THRESHOLD_TOKENS },
			MODEL_ID,
			controller.signal
		);

		expect(result).toBeNull();
		expect(compactBranch).not.toHaveBeenCalled();
	});

	it('refreshes missing or expired props and compacts in compactBeforeSend', async () => {
		setupRouterModel();

		const fetchForModel = vi
			.spyOn(PropsService, 'fetchForModel')
			.mockResolvedValue(makeProps(N_CTX));

		await openConversationWithMessages(makeBranch(OVER_THRESHOLD_TOKENS));

		const compactConversation = vi.spyOn(chatStore, 'compactConversation').mockResolvedValue(true);
		const compacted = await internalChat.compactBeforeSend(CONV_ID, 'follow-up');

		expect(fetchForModel).toHaveBeenCalledTimes(1);
		expect(compacted).toBe(true);
		expect(compactConversation).toHaveBeenCalledTimes(1);
	});

	it('refreshes expired props and compacts in autoCompactAfterRun', async () => {
		setupRouterModel();

		const fetchForModel = vi
			.spyOn(PropsService, 'fetchForModel')
			.mockResolvedValue(makeProps(N_CTX));

		await modelsStore.props.fetchModelProps(MODEL_ID);
		await openConversationWithMessages(makeBranch(OVER_THRESHOLD_TOKENS));

		const compactConversation = vi.spyOn(chatStore, 'compactConversation').mockResolvedValue(true);

		vi.advanceTimersByTime(MODEL_PROPS_CACHE.TTL_MS + 1);

		await internalChat.autoCompactAfterRun(CONV_ID, MODEL_ID);

		expect(fetchForModel).toHaveBeenCalledTimes(2);
		expect(compactConversation).toHaveBeenCalledTimes(1);
	});

	it('allows overflow recovery even when model props are not cached and refreshes props before compacting', async () => {
		setupRouterModel();
		await openConversationWithMessages(makeBranch(OVER_THRESHOLD_TOKENS));

		const overflow = new ContextOverflowError('request exceeds context size', {
			n_ctx: N_CTX,
			n_prompt_tokens: N_CTX + 480
		});

		expect(internalChat.canRecoverFromOverflow(CONV_ID, overflow)).toBe(true);

		const fetchForModel = vi
			.spyOn(PropsService, 'fetchForModel')
			.mockResolvedValue(makeProps(N_CTX));
		const compactConversation = vi.spyOn(chatStore, 'compactConversation').mockResolvedValue(false);

		await internalChat.recoverFromOverflow(CONV_ID, 'a3', overflow, MODEL_ID);

		expect(fetchForModel).toHaveBeenCalledTimes(1);
		expect(modelsStore.contextSizeOf(MODEL_ID)).toBe(N_CTX);
		expect(compactConversation).toHaveBeenCalledTimes(1);

		settingsStore.config = {
			...settingsStore.config,
			[SETTINGS_KEYS.AGENTIC_AUTO_COMPACT]: false
		};

		expect(internalChat.canRecoverFromOverflow(CONV_ID, overflow)).toBe(false);
	});

	it('warns when auto-compaction is enabled but context size stays unavailable after refresh', async () => {
		setupRouterModel(ServerModelStatus.UNLOADED);

		const fetchForModel = vi.spyOn(PropsService, 'fetchForModel');
		const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});

		await openConversationWithMessages(makeBranch(OVER_THRESHOLD_TOKENS));

		const result = await internalChat.compactBeforeStep(
			CONV_ID,
			{ prompt_n: OVER_THRESHOLD_TOKENS },
			MODEL_ID
		);

		expect(result).toBeNull();
		expect(fetchForModel).not.toHaveBeenCalled();
		expect(warn).toHaveBeenCalledWith(expect.stringContaining('Auto-compaction skipped'), MODEL_ID);
	});

	it('does not fetch props or warn when auto-compaction is disabled', async () => {
		setupRouterModel();
		settingsStore.config = {
			...settingsStore.config,
			[SETTINGS_KEYS.AGENTIC_AUTO_COMPACT]: false
		};

		const fetchForModel = vi.spyOn(PropsService, 'fetchForModel');
		const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});

		await openConversationWithMessages(makeBranch(OVER_THRESHOLD_TOKENS));

		const result = await internalChat.compactBeforeStep(
			CONV_ID,
			{ prompt_n: OVER_THRESHOLD_TOKENS },
			MODEL_ID
		);

		expect(result).toBeNull();
		expect(fetchForModel).not.toHaveBeenCalled();
		expect(warn).not.toHaveBeenCalled();
	});
});
