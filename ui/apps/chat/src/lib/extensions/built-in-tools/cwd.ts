import { conversationsStore } from '#lib/stores/index.ts';
import type { DatabaseConversation } from '#lib/types/index.ts';

/** The working folder of the conversation a call belongs to, which need not be the one open. */
export function conversationCwd(conversationId: string): DatabaseConversation['cwd'] {
	const active = conversationsStore.activeConversation;

	if (active?.id === conversationId) return active.cwd;

	return conversationsStore.conversations.find(({ id }) => id === conversationId)?.cwd;
}
