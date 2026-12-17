// A message queued (steering or pending) while a conversation is busy belongs
// to that conversation: when its turn ends while another chat is open, it must
// stay queued there instead of being sent into the chat the user is viewing.
// When the run is stopped instead, the message goes back to its input box as a
// draft rather than being sent or dropped.

import { beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('#lib/services/database.service.ts', () => ({
	DatabaseService: {
		getConversation: vi.fn(),
		getConversationMessages: vi.fn(),
		updateConversation: vi.fn(),
		updateCurrentNode: vi.fn()
	}
}));

import { ChatService } from '#lib/services/chat.service.ts';
import { DatabaseService } from '#lib/services/database.service.ts';
import { agenticStore } from '#lib/stores/agentic/index.svelte.ts';
import { draftMessagesStore } from '#lib/stores/chat/drafts.svelte.ts';
import { chatStore } from '#lib/stores/chat/index.svelte.ts';
import { conversationsStore } from '#lib/stores/conversations/index.svelte.ts';

type QueuedMessage = { content: string };
type QueueAccess = { sendQueuedMessage(convId: string, msg: QueuedMessage): Promise<void> };

const sendQueuedMessage = (convId: string, msg: QueuedMessage) =>
	(chatStore as unknown as QueueAccess).sendQueuedMessage(convId, msg);

async function openConversation(id: string) {
	vi.mocked(DatabaseService.getConversation).mockResolvedValue({
		currNode: null,
		id,
		lastModified: 1000,
		name: id
	});
	vi.mocked(DatabaseService.getConversationMessages).mockResolvedValue([]);

	expect(await conversationsStore.loadConversation(id)).toBe(true);
}

beforeEach(() => {
	vi.restoreAllMocks();
	chatStore.clearPendingMessage('conv-a');
	chatStore.clearPendingMessage('conv-b');
	agenticStore.clearSteeringMessage('conv-a');
	draftMessagesStore.clearDraftMessage('conv-a');
	draftMessagesStore.takeReturnedMessage('conv-a');
	vi.spyOn(ChatService, 'cancelServerStream').mockResolvedValue();
});

describe('queued message isolation', () => {
	it('keeps the message on its own conversation when another one is active', async () => {
		const send = vi.spyOn(chatStore, 'sendMessage').mockResolvedValue();

		await openConversation('conv-b');
		await sendQueuedMessage('conv-a', { content: 'steer a' });

		expect(send).not.toHaveBeenCalled();
		expect(chatStore.getPendingMessageContent('conv-a')).toBe('steer a');
		expect(chatStore.getPendingMessageContent('conv-b')).toBeNull();
	});

	it('sends right away when its conversation is still active', async () => {
		const send = vi.spyOn(chatStore, 'sendMessage').mockResolvedValue();

		await openConversation('conv-a');
		await sendQueuedMessage('conv-a', { content: 'steer a' });

		expect(send).toHaveBeenCalledWith('steer a', undefined);
		expect(chatStore.hasPendingMessage('conv-a')).toBe(false);
	});

	it('flushes the left-behind message only once its conversation is active again', async () => {
		const send = vi.spyOn(chatStore, 'sendMessage').mockResolvedValue();

		chatStore.injectPendingMessage('conv-a', 'steer a');
		await openConversation('conv-b');
		await chatStore.flushPendingMessage('conv-a');

		expect(send).not.toHaveBeenCalled();

		await openConversation('conv-a');
		await chatStore.flushPendingMessage('conv-a');

		expect(send).toHaveBeenCalledWith('steer a', undefined);
		expect(chatStore.hasPendingMessage('conv-a')).toBe(false);
	});

	it('hands the queued message back to the input box on screen when the run is stopped', async () => {
		const send = vi.spyOn(chatStore, 'sendMessage').mockResolvedValue();

		await openConversation('conv-a');
		agenticStore.injectSteeringMessage('conv-a', 'steer a');
		await chatStore.stopGenerationForChat('conv-a');

		expect(send).not.toHaveBeenCalled();
		expect(agenticStore.hasPendingSteeringMessage('conv-a')).toBe(false);
		expect(draftMessagesStore.takeReturnedMessage('conv-a')).toEqual({
			extras: [],
			message: 'steer a'
		});
	});

	it('puts the queued message of a stopped background run into its saved draft', async () => {
		await openConversation('conv-b');
		draftMessagesStore.saveDraftMessage('conv-a', 'half typed', []);
		chatStore.injectPendingMessage('conv-a', 'steer a');
		await chatStore.stopGenerationForChat('conv-a');

		expect(chatStore.hasPendingMessage('conv-a')).toBe(false);
		expect(draftMessagesStore.hasReturnedMessage('conv-a')).toBe(false);
		expect(draftMessagesStore.getDraftMessage('conv-a').message).toBe('steer a\n\nhalf typed');
	});
});
