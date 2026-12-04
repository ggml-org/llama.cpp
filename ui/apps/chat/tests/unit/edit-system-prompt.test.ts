// Parameter parsing and result phrasing of the edit_system_prompt browser tool.
// The IndexedDB/store side of the executor is covered by the service tests.

import { EDIT_SYSTEM_PROMPT_CONTENT_MAX_CHARS } from '#lib/constants/index.ts';
import { EditSystemPromptAction, EditSystemPromptScope } from '#lib/enums/index.ts';
import {
	EDIT_SYSTEM_PROMPT_NONE,
	EDIT_SYSTEM_PROMPT_NONE_GLOBAL,
	EditSystemPromptError,
	formatAppendResult,
	formatRemoveResult,
	formatSetResult,
	formatShowResult,
	joinSystemPrompt,
	parseEditSystemPromptParams
} from '#lib/utils/edit-system-prompt.ts';
import { describe, expect, it } from 'vitest';

describe('edit_system_prompt: parsing', () => {
	it('parses every action', () => {
		for (const action of Object.values(EditSystemPromptAction)) {
			const needsContent =
				action === EditSystemPromptAction.SET || action === EditSystemPromptAction.APPEND;
			const params = parseEditSystemPromptParams({
				action,
				...(needsContent ? { content: 'x' } : {})
			});

			expect(params.action).toBe(action);
		}
	});

	it('defaults nothing: a missing or unknown action is an error', () => {
		expect(() => parseEditSystemPromptParams({})).toThrow(EditSystemPromptError);
		expect(() => parseEditSystemPromptParams({ action: 'reset' })).toThrow(EditSystemPromptError);
		expect(() => parseEditSystemPromptParams({ action: 42 })).toThrow(EditSystemPromptError);
	});

	it('requires content for set and append', () => {
		for (const action of [EditSystemPromptAction.SET, EditSystemPromptAction.APPEND]) {
			expect(() => parseEditSystemPromptParams({ action })).toThrow(EditSystemPromptError);
			expect(() => parseEditSystemPromptParams({ action, content: '' })).toThrow(
				EditSystemPromptError
			);
			expect(() => parseEditSystemPromptParams({ action, content: '   ' })).toThrow(
				EditSystemPromptError
			);
			expect(() => parseEditSystemPromptParams({ action, content: 7 })).toThrow(
				EditSystemPromptError
			);
		}
	});

	it('keeps the content of set and append as given', () => {
		const content = 'You are helpful.\n\nAnswer briefly.';

		expect(parseEditSystemPromptParams({ action: 'set', content })).toEqual({
			action: EditSystemPromptAction.SET,
			content,
			scope: EditSystemPromptScope.CONVERSATION
		});
	});

	it('ignores content for show and remove', () => {
		expect(parseEditSystemPromptParams({ action: 'show', content: 'x' })).toEqual({
			action: EditSystemPromptAction.SHOW,
			scope: EditSystemPromptScope.CONVERSATION
		});
		expect(parseEditSystemPromptParams({ action: 'remove', content: 'x' })).toEqual({
			action: EditSystemPromptAction.REMOVE,
			scope: EditSystemPromptScope.CONVERSATION
		});
	});

	it('defaults the scope to the chat, and takes the global one when asked', () => {
		expect(parseEditSystemPromptParams({ action: 'show' }).scope).toBe(
			EditSystemPromptScope.CONVERSATION
		);
		expect(parseEditSystemPromptParams({ action: 'set', content: 'x' }).scope).toBe(
			EditSystemPromptScope.CONVERSATION
		);
		expect(
			parseEditSystemPromptParams({ action: 'append', content: 'x', scope: 'global' }).scope
		).toBe(EditSystemPromptScope.GLOBAL);
		expect(parseEditSystemPromptParams({ action: 'remove', scope: 'conversation' }).scope).toBe(
			EditSystemPromptScope.CONVERSATION
		);
	});

	it('rejects an unknown scope', () => {
		expect(() => parseEditSystemPromptParams({ action: 'show', scope: 'user' })).toThrow(
			EditSystemPromptError
		);
		expect(() => parseEditSystemPromptParams({ action: 'show', scope: 7 })).toThrow(
			EditSystemPromptError
		);
	});

	it('rejects content over the limit', () => {
		const content = 'a'.repeat(EDIT_SYSTEM_PROMPT_CONTENT_MAX_CHARS + 1);

		expect(() => parseEditSystemPromptParams({ action: 'set', content })).toThrow(
			EditSystemPromptError
		);
	});
});

describe('edit_system_prompt: results', () => {
	it('shows the current prompt, or says there is none', () => {
		expect(formatShowResult('Be kind.')).toBe('Be kind.');
		expect(formatShowResult('  ')).toBe(EDIT_SYSTEM_PROMPT_NONE);
		expect(formatShowResult(null)).toBe(EDIT_SYSTEM_PROMPT_NONE);
		expect(formatShowResult(null, EditSystemPromptScope.GLOBAL)).toBe(
			EDIT_SYSTEM_PROMPT_NONE_GLOBAL
		);
	});

	it('appends after a separator, or starts a fresh prompt', () => {
		expect(joinSystemPrompt('Be kind.', 'Answer briefly.')).toBe('Be kind.\n\nAnswer briefly.');
		expect(joinSystemPrompt(null, 'Answer briefly.')).toBe('Answer briefly.');
		expect(joinSystemPrompt('   ', 'Answer briefly.')).toBe('Answer briefly.');
	});

	it('rejects an append that would take the prompt over the limit', () => {
		const current = 'a'.repeat(EDIT_SYSTEM_PROMPT_CONTENT_MAX_CHARS);

		expect(() => joinSystemPrompt(current, 'b')).toThrow(EditSystemPromptError);
	});

	it('phrases the saved and removed results', () => {
		expect(formatSetResult('abc')).toContain('3 characters');
		expect(formatAppendResult('abc')).toContain('Appended 3 characters');
		expect(formatRemoveResult(true)).toBe('The system prompt removed.');
		expect(formatRemoveResult(false)).toContain(EDIT_SYSTEM_PROMPT_NONE);
	});

	it('phrases the global results as new-conversation defaults', () => {
		const scope = EditSystemPromptScope.GLOBAL;

		expect(formatSetResult('abc', scope)).toBe(
			'The global system prompt set to 3 characters. New conversations start with it from now on.'
		);
		expect(formatAppendResult('abc', scope)).toContain(
			'Appended 3 characters to the global system prompt'
		);
		expect(formatRemoveResult(true, scope)).toBe('The global system prompt removed.');
		expect(formatRemoveResult(false, scope)).toContain(EDIT_SYSTEM_PROMPT_NONE_GLOBAL);
	});
});
