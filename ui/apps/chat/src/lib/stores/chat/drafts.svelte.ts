/**
 * DraftMessagesStore - Per-conversation input drafts
 *
 * Keeps in-memory drafts (message text + files) keyed by conversation id,
 * plus a dedicated key for the new-chat screen, so the input box restores
 * its content when switching conversations.
 *
 * A message queued while a conversation was busy comes back here when its
 * turn never comes (the run was stopped or failed), so it can be edited and
 * sent again instead of being lost.
 */

import { NEW_CHAT_DRAFT_KEY } from '#lib/constants/index.ts';
import type { DatabaseMessageExtra } from '#lib/types/index.ts';
import { SvelteMap } from 'svelte/reactivity';

interface DraftMessage {
	message: string;
	files: ChatUploadedFile[];
	/** Attachments already processed for sending, e.g. those of a returned queued message. */
	extras?: DatabaseMessageExtra[];
}

interface ReturnedMessage {
	message: string;
	extras: DatabaseMessageExtra[];
}

/** Puts a returned message in front of what the input box already holds. */
export function mergeReturnedMessage(returned: ReturnedMessage, message: string): string {
	return [returned.message, message].filter((part) => part.trim()).join('\n\n');
}

class DraftMessagesStore {
	private drafts = new Map<string, DraftMessage>();
	/** Reactive: queued messages handed back to the input box of the conversation on screen. */
	private returned = new SvelteMap<string, ReturnedMessage>();

	clearDraftMessage(chatId: string | undefined): void {
		const key = chatId ?? NEW_CHAT_DRAFT_KEY;

		this.drafts.delete(key);
	}

	getDraftMessage(chatId: string | undefined): DraftMessage {
		const key = chatId ?? NEW_CHAT_DRAFT_KEY;

		return this.drafts.get(key) ?? { files: [], message: '' };
	}

	hasReturnedMessage(chatId: string | undefined): boolean {
		return !!chatId && this.returned.has(chatId);
	}

	/**
	 * Hands a queued message back to its conversation's input box. The input
	 * box on screen picks it up live (`displayed`); any other conversation gets
	 * it in its saved draft, restored when the conversation is opened.
	 */
	returnQueuedMessage(
		chatId: string,
		message: string,
		extras: DatabaseMessageExtra[] = [],
		displayed: boolean
	): void {
		if (displayed) {
			const prev = this.returned.get(chatId);

			this.returned.set(chatId, {
				extras: [...(prev?.extras ?? []), ...extras],
				message: prev ? mergeReturnedMessage(prev, message) : message
			});

			return;
		}

		const draft = this.getDraftMessage(chatId);

		this.drafts.set(chatId, {
			extras: [...extras, ...(draft.extras ?? [])],
			files: draft.files,
			message: mergeReturnedMessage({ extras, message }, draft.message)
		});
	}

	saveDraftMessage(
		chatId: string | undefined,
		message: string,
		files: ChatUploadedFile[],
		extras: DatabaseMessageExtra[] = []
	): void {
		const key = chatId ?? NEW_CHAT_DRAFT_KEY;

		if (message || files.length > 0 || extras.length > 0) {
			this.drafts.set(key, { extras: [...extras], files: [...files], message });
		} else {
			this.drafts.delete(key);
		}
	}

	/** Takes the queued message returned to `chatId`'s input box, if any. */
	takeReturnedMessage(chatId: string | undefined): ReturnedMessage | null {
		if (!chatId) return null;

		const returned = this.returned.get(chatId);

		if (!returned) return null;

		this.returned.delete(chatId);

		return returned;
	}
}

export const draftMessagesStore = new DraftMessagesStore();
