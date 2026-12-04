/**
 * edit_system_prompt core: parameter parsing and result phrasing. The chat's
 * system prompt itself is read and written by services/edit-system-prompt.service,
 * so this stays free of IndexedDB and store access, like utils/search-chats.
 */

import {
	EDIT_SYSTEM_PROMPT_APPEND_SEPARATOR,
	EDIT_SYSTEM_PROMPT_CONTENT_MAX_CHARS
} from '#lib/constants/index.ts';
import { EditSystemPromptAction } from '#lib/enums/index.ts';

export class EditSystemPromptError extends Error {
	constructor(message: string) {
		super(message);
		this.name = 'EditSystemPromptError';
	}
}

export interface EditSystemPromptParams {
	action: EditSystemPromptAction;
	/** The prompt text for `set` and `append`, absent for the other actions */
	content?: string;
}

const ACTIONS: readonly string[] = Object.values(EditSystemPromptAction);

export function parseEditSystemPromptParams(args: Record<string, unknown>): EditSystemPromptParams {
	const action = args.action;

	if (typeof action !== 'string' || !ACTIONS.includes(action)) {
		throw new EditSystemPromptError(`action must be one of: ${ACTIONS.join(', ')}`);
	}

	const parsedAction = action as EditSystemPromptAction;

	// show and remove carry no content; anything a call adds there is ignored
	if (
		parsedAction === EditSystemPromptAction.SHOW ||
		parsedAction === EditSystemPromptAction.REMOVE
	) {
		return { action: parsedAction };
	}

	const content = args.content;

	if (typeof content !== 'string' || !content.trim()) {
		throw new EditSystemPromptError(`action "${parsedAction}" needs a non-empty "content" string`);
	}

	if (content.length > EDIT_SYSTEM_PROMPT_CONTENT_MAX_CHARS) {
		throw new EditSystemPromptError(
			`content is longer than the ${EDIT_SYSTEM_PROMPT_CONTENT_MAX_CHARS} character limit`
		);
	}

	return { action: parsedAction, content };
}

/** What `append` writes when the chat has no prompt yet: the new text alone */
export function joinSystemPrompt(current: string | null, content: string): string {
	return current?.trim() ? `${current}${EDIT_SYSTEM_PROMPT_APPEND_SEPARATOR}${content}` : content;
}

export const EDIT_SYSTEM_PROMPT_NONE = 'This chat has no system prompt.';

export function formatShowResult(current: string | null): string {
	return current?.trim() ? current : EDIT_SYSTEM_PROMPT_NONE;
}

export function formatSetResult(content: string): string {
	return `System prompt set to ${content.length} characters. The new prompt applies to the requests that follow.`;
}

export function formatAppendResult(content: string): string {
	return `Appended ${content.length} characters to the system prompt. It applies to the requests that follow.`;
}

export function formatRemoveResult(hadPrompt: boolean): string {
	return hadPrompt ? 'System prompt removed.' : `${EDIT_SYSTEM_PROMPT_NONE} Nothing to remove.`;
}
