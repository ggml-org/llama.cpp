import { MessageRole, MessageType } from '#lib/enums/index.ts';
import { DatabaseService } from '#lib/services/database.service.ts';
import { agenticStore } from '#lib/stores/agentic/index.svelte.ts';
import { chatStore } from '#lib/stores/chat/index.svelte.ts';
import { conversationsStore } from '#lib/stores/conversations/index.svelte.ts';
import { expect, it, vi } from 'vitest';

it('reloads both tool results from the same assistant turn', async ({ onTestFinished }) => {
	const conversation = await DatabaseService.createConversation('Tool history');

	onTestFinished(async () => {
		conversationsStore.clearActiveConversation();
		await DatabaseService.deleteConversation(conversation.id);
	});

	const assistant = await DatabaseService.createMessageBranch(
		{
			children: [],
			content: '',
			convId: conversation.id,
			parent: null,
			role: MessageRole.ASSISTANT,
			timestamp: Date.now(),
			type: MessageType.TEXT
		},
		null
	);

	await conversationsStore.loadConversation(conversation.id);
	vi.spyOn(agenticStore, 'runAgenticFlow').mockImplementationOnce(async ({ callbacks }) => {
		await callbacks.createToolResultMessage?.('call_a', 'first result');
		await callbacks.createToolResultMessage?.('call_b', 'second result');
		await callbacks.createAssistantMessage?.();

		return { handled: true };
	});
	await chatStore.streamChatCompletion([assistant], assistant);

	conversationsStore.clearActiveConversation();
	expect(await conversationsStore.loadConversation(conversation.id)).toBe(true);

	const results = conversationsStore.activeMessages.filter(
		(message) => message.role === MessageRole.TOOL
	);

	expect(results.map(({ content, toolCallId }) => [toolCallId, content])).toEqual([
		['call_a', 'first result'],
		['call_b', 'second result']
	]);
});
