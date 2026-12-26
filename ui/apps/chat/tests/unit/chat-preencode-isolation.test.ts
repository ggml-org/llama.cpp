import { ChatService } from '#lib/services/chat.service.ts';
import { chatStore } from '#lib/stores/chat/index.svelte.ts';
import type { ChatMessageTimings } from '#lib/types/chat.js';
import { afterEach, describe, expect, it, vi } from 'vitest';

type ChatStoreInternals = {
	preEncodeControllers: Map<string, AbortController>;
	preEncodeGenerationByConversation: Map<string, number>;
	preEncodeBranch: (
		conversationId: string,
		leafId: string,
		model: string | null | undefined,
		signal: AbortSignal
	) => Promise<ChatMessageTimings | null>;
	triggerPreEncode: (
		conversationId: string,
		leafId: string,
		model?: string | null
	) => Promise<void>;
};

const internals = chatStore as unknown as ChatStoreInternals;

function deferred<T>() {
	let resolve!: (value: T) => void;

	const promise = new Promise<T>((resolvePromise) => {
		resolve = resolvePromise;
	});

	return { promise, resolve };
}

afterEach(() => {
	chatStore.cancelPreEncode();
	internals.preEncodeControllers.clear();
	internals.preEncodeGenerationByConversation.clear();
	vi.restoreAllMocks();
});

describe('conversation pre-encode isolation', () => {
	it('keeps independent conversations alive when both pre-encode concurrently', async () => {
		vi.spyOn(ChatService, 'areAllSlotsIdle').mockResolvedValue(true);
		const a = deferred<ChatMessageTimings | null>();
		const b = deferred<ChatMessageTimings | null>();

		vi.spyOn(internals, 'preEncodeBranch').mockImplementation(async (conversationId) =>
			conversationId === 'conv-a' ? a.promise : b.promise
		);

		const first = internals.triggerPreEncode('conv-a', 'leaf-a');
		const second = internals.triggerPreEncode('conv-b', 'leaf-b');

		await Promise.resolve();

		expect(internals.preEncodeControllers.has('conv-a')).toBe(true);
		expect(internals.preEncodeControllers.has('conv-b')).toBe(true);
		expect(internals.preEncodeControllers.get('conv-a')?.signal.aborted).toBe(false);
		expect(internals.preEncodeControllers.get('conv-b')?.signal.aborted).toBe(false);

		a.resolve(null);
		b.resolve(null);
		await Promise.all([first, second]);
	});

	it('cancels only the superseded generation for one conversation', async () => {
		vi.spyOn(ChatService, 'areAllSlotsIdle').mockResolvedValue(true);
		const first = deferred<ChatMessageTimings | null>();
		const second = deferred<ChatMessageTimings | null>();
		const signals: AbortSignal[] = [];

		vi.spyOn(internals, 'preEncodeBranch').mockImplementation(async (_, __, ___, signal) => {
			signals.push(signal);

			return signals.length === 1 ? first.promise : second.promise;
		});

		const stale = internals.triggerPreEncode('conv-a', 'leaf-a');

		await Promise.resolve();
		const current = internals.triggerPreEncode('conv-a', 'leaf-b');

		await Promise.resolve();

		expect(signals[0]?.aborted).toBe(true);
		expect(signals[1]?.aborted).toBe(false);

		first.resolve(null);
		second.resolve(null);
		await Promise.all([stale, current]);
	});
});
