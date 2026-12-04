/**
 * EditSystemPromptService - executor for the edit_system_prompt browser tool
 *
 * Reads the current chat's system prompt straight from IndexedDB, and writes
 * through chatStore, which owns the message-tree surgery (creating the system
 * message and re-parenting the first message under it, or updating the existing
 * one) plus the pending prompt of a chat that hasn't started yet.
 *
 * @see parseEditSystemPromptParams in utils/edit-system-prompt.ts - parameter parsing
 * @see buildEditSystemPromptToolDefinition in constants/edit-system-prompt.ts - tool schema sent to the LLM
 */

import { DatabaseService } from './database.service';
import { EditSystemPromptAction, MessageRole } from '#lib/enums/index.ts';
import type { ToolExecutionResult } from '#lib/types/index.ts';
import {
	EditSystemPromptError,
	formatAppendResult,
	formatRemoveResult,
	formatSetResult,
	formatShowResult,
	joinSystemPrompt,
	parseEditSystemPromptParams
} from '#lib/utils/edit-system-prompt.ts';

export class EditSystemPromptService {
	static async executeTool(
		args: Record<string, unknown>,
		conversationId: string
	): Promise<ToolExecutionResult> {
		try {
			const params = parseEditSystemPromptParams(args);
			// `show` reads the stored prompt; the writes below go through chatStore
			const current = await readSystemPrompt(conversationId);

			switch (params.action) {
				case EditSystemPromptAction.SHOW:
					return { content: formatShowResult(current), isError: false };

				case EditSystemPromptAction.SET:
					await requireActiveConversation(conversationId);
					await writeSystemPrompt(params.content as string);

					return { content: formatSetResult(params.content as string), isError: false };

				case EditSystemPromptAction.APPEND:
					await requireActiveConversation(conversationId);
					await writeSystemPrompt(joinSystemPrompt(current, params.content as string));

					return { content: formatAppendResult(params.content as string), isError: false };

				case EditSystemPromptAction.REMOVE: {
					if (!current?.trim()) return { content: formatRemoveResult(false), isError: false };

					await requireActiveConversation(conversationId);
					await removeSystemPrompt();

					return { content: formatRemoveResult(true), isError: false };
				}
			}
		} catch (error) {
			if (error instanceof EditSystemPromptError) {
				return { content: `Error: ${error.message}`, isError: true };
			}

			throw error;
		}
	}
}

/** The content of a conversation's system message, or null when it has none */
async function readSystemPrompt(conversationId: string): Promise<string | null> {
	return DatabaseService.readOnly(async ({ messages }) => {
		const rows = await messages.where('convId').equals(conversationId).toArray();
		// root rows also carry the SYSTEM role, the prompt hangs under the root
		const system = rows.find((message) => message.role === MessageRole.SYSTEM && message.parent);

		return system?.content ?? null;
	});
}

/**
 * chatStore writes act on the active conversation, so a flow running on a chat
 * the user has left must not write into whatever chat is open now.
 */
async function requireActiveConversation(conversationId: string): Promise<void> {
	const { conversationsStore } = await import('#lib/stores/conversations/index.svelte.ts');

	if (conversationsStore.activeConversation?.id !== conversationId) {
		throw new EditSystemPromptError(
			'this chat is not the open one, its system prompt cannot be edited'
		);
	}
}

/**
 * The writes go through chatStore because it owns the tree surgery around the
 * system message, and setSystemPrompt because the tool's prompt shows as the
 * chip in the chat form, not as a row opened for editing. chatStore is imported
 * lazily: the chat store, in turn, imports the agentic store that dispatches
 * this tool, and a static import would close the cycle.
 */
async function writeSystemPrompt(content: string): Promise<void> {
	const { chatStore } = await import('#lib/stores/chat/index.svelte.ts');

	await chatStore.setSystemPrompt(content);
}

async function removeSystemPrompt(): Promise<void> {
	const { chatStore } = await import('#lib/stores/chat/index.svelte.ts');

	await chatStore.removeSystemPrompt();
}
