import { draftMessagesStore, mergeReturnedMessage } from '#lib/stores/chat/drafts.svelte.ts';
import type { DatabaseMessageExtra } from '#lib/types/index.ts';
import { afterNavigate, beforeNavigate } from '$app/navigation';
import { onMount, untrack } from 'svelte';

interface UseDraftMessagesOptions {
	getChatId: () => string | undefined;
	getMessage: () => string;
	getFiles: () => ChatUploadedFile[];
	getAttachments: () => DatabaseMessageExtra[];
	setMessage: (message: string) => void;
	setFiles: (files: ChatUploadedFile[]) => void;
	setAttachments: (attachments: DatabaseMessageExtra[]) => void;
}

export function useDraftMessages(options: UseDraftMessagesOptions) {
	function restoreDraft() {
		const draft = draftMessagesStore.getDraftMessage(options.getChatId());

		options.setMessage(draft.message);
		options.setFiles(draft.files);
		options.setAttachments(draft.extras ?? []);
	}

	onMount(() => {
		const draft = draftMessagesStore.getDraftMessage(options.getChatId());

		if (draft.message || draft.files.length > 0 || (draft.extras?.length ?? 0) > 0) {
			restoreDraft();
		}
	});

	beforeNavigate(() => {
		const chatId = options.getChatId();

		draftMessagesStore.saveDraftMessage(
			chatId,
			options.getMessage(),
			options.getFiles(),
			options.getAttachments()
		);
	});

	afterNavigate((navigation) => {
		if (navigation?.from != null) restoreDraft();
	});

	// a queued message handed back to the conversation on screen (its run was
	// stopped or failed) goes in front of whatever is being typed
	$effect(() => {
		const chatId = options.getChatId();

		if (!draftMessagesStore.hasReturnedMessage(chatId)) return;

		untrack(() => {
			const returned = draftMessagesStore.takeReturnedMessage(chatId);

			if (!returned) return;

			options.setMessage(mergeReturnedMessage(returned, options.getMessage()));
			options.setAttachments([...returned.extras, ...options.getAttachments()]);
		});
	});

	function clearDraft() {
		const chatId = options.getChatId();

		draftMessagesStore.clearDraftMessage(chatId);
	}

	return { clearDraft };
}
