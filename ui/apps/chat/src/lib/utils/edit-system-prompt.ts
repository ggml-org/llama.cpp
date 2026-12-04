/**
 * edit_system_prompt core: parameter parsing and result phrasing. The chat's
 * system prompt itself is read and written by services/edit-system-prompt.service,
 * so this stays free of IndexedDB and store access, like utils/search-chats.
 */

import {
	EDIT_SYSTEM_PROMPT_APPEND_SEPARATOR,
	EDIT_SYSTEM_PROMPT_CONTENT_MAX_CHARS
} from '#lib/constants/index.ts';
import { EditSystemPromptAction, EditSystemPromptScope } from '#lib/enums/index.ts';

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
	/** Which prompt to edit, the current chat's unless the call says otherwise */
	scope: EditSystemPromptScope;
}

const ACTIONS: readonly string[] = Object.values(EditSystemPromptAction);
const SCOPES: readonly string[] = Object.values(EditSystemPromptScope);

export function parseEditSystemPromptParams(args: Record<string, unknown>): EditSystemPromptParams {
	const action = args.action;

	if (typeof action !== 'string' || !ACTIONS.includes(action)) {
		throw new EditSystemPromptError(`action must be one of: ${ACTIONS.join(', ')}`);
	}

	const parsedAction = action as EditSystemPromptAction;
	const scope = parseScope(args.scope);

	// show and remove carry no content; anything a call adds there is ignored
	if (
		parsedAction === EditSystemPromptAction.SHOW ||
		parsedAction === EditSystemPromptAction.REMOVE
	) {
		return { action: parsedAction, scope };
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

	return { action: parsedAction, content, scope };
}

/** The scope the call asks for, the chat's prompt when it names none */
function parseScope(raw: unknown): EditSystemPromptScope {
	if (raw === undefined) return EditSystemPromptScope.CONVERSATION;

	if (typeof raw !== 'string' || !SCOPES.includes(raw)) {
		throw new EditSystemPromptError(`scope must be one of: ${SCOPES.join(', ')}`);
	}

	return raw as EditSystemPromptScope;
}

/** What `append` writes when the chat has no prompt yet: the new text alone */
export function joinSystemPrompt(current: string | null, content: string): string {
	const joined = current?.trim()
		? `${current}${EDIT_SYSTEM_PROMPT_APPEND_SEPARATOR}${content}`
		: content;

	if (joined.length > EDIT_SYSTEM_PROMPT_CONTENT_MAX_CHARS) {
		throw new EditSystemPromptError(
			`the prompt would be longer than the ${EDIT_SYSTEM_PROMPT_CONTENT_MAX_CHARS} character limit`
		);
	}

	return joined;
}

export const EDIT_SYSTEM_PROMPT_NONE = 'This chat has no system prompt.';
export const EDIT_SYSTEM_PROMPT_NONE_GLOBAL = 'The global system prompt is not set.';

/** What the result of a write says about when it takes effect, per scope */
const SCOPE_EFFECT: Record<EditSystemPromptScope, string> = {
	[EditSystemPromptScope.CONVERSATION]: 'It applies to the requests that follow in this chat.',
	[EditSystemPromptScope.GLOBAL]: 'New conversations start with it from now on.'
};
/** The noun a result opens with, per scope */
const SCOPE_NOUN: Record<EditSystemPromptScope, string> = {
	[EditSystemPromptScope.CONVERSATION]: 'The system prompt',
	[EditSystemPromptScope.GLOBAL]: 'The global system prompt'
};

function formatNoneResult(scope: EditSystemPromptScope): string {
	return scope === EditSystemPromptScope.GLOBAL
		? EDIT_SYSTEM_PROMPT_NONE_GLOBAL
		: EDIT_SYSTEM_PROMPT_NONE;
}

export function formatShowResult(
	current: string | null,
	scope: EditSystemPromptScope = EditSystemPromptScope.CONVERSATION
): string {
	return current?.trim() ? current : formatNoneResult(scope);
}

export function formatSetResult(
	content: string,
	scope: EditSystemPromptScope = EditSystemPromptScope.CONVERSATION
): string {
	return `${SCOPE_NOUN[scope]} set to ${content.length} characters. ${SCOPE_EFFECT[scope]}`;
}

export function formatAppendResult(
	content: string,
	scope: EditSystemPromptScope = EditSystemPromptScope.CONVERSATION
): string {
	return `Appended ${content.length} characters to ${SCOPE_NOUN[scope].toLowerCase()}. ${SCOPE_EFFECT[scope]}`;
}

export function formatRemoveResult(
	hadPrompt: boolean,
	scope: EditSystemPromptScope = EditSystemPromptScope.CONVERSATION
): string {
	return hadPrompt
		? `${SCOPE_NOUN[scope]} removed.`
		: `${formatNoneResult(scope)} Nothing to remove.`;
}
