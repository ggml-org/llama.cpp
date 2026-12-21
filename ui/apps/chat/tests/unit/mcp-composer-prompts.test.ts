// An MCP prompt picked in the chat form shows as a chip: named after the prompt,
// then filled with its text. The chat form test covers the picker and the error.

import type { GetPromptResult } from '@ggml-org/llama-mcp';
import { FileExtensionText, MimeTypeText } from '#lib/enums/index.ts';
import type { ComposerHandle } from '#lib/extensions/index.ts';
import { addLoadingPrompt, fillLoadedPrompt } from '#lib/extensions/mcp/composer-prompts.ts';
import type { MCPPromptInfo } from '#lib/extensions/mcp/types.ts';
import type { ChatUploadedFile } from '#lib/types/index.ts';
import { describe, expect, it } from 'vitest';

const PROMPT: MCPPromptInfo = { name: 'code_review', serverName: 'github', title: 'Code review' };

/** A composer handle over a plain list of files. */
function makeComposer(initial: ChatUploadedFile[] = []) {
	let files = initial;

	const composer: ComposerHandle = {
		addUploadedFile(file) {
			files = [...files, file];
		},
		closePicker: () => {},
		focusInput: () => {},
		openPicker: () => {},
		updateUploadedFile(id, update) {
			files = files.map((f) => (f.id === id ? update(f) : f));
		}
	};

	return { composer, files: () => files };
}

describe('MCP prompt attachment', () => {
	it('names the chip after the prompt when it has no title', () => {
		const { composer, files } = makeComposer();

		addLoadingPrompt(composer, 'p1', { name: 'release_notes', serverName: 'docs' });

		expect(files()[0].name).toBe('release_notes');
		expect(files()[0].mcpPrompt?.arguments).toBeUndefined();
	});

	it('fills the chip with the text of the loaded messages', async () => {
		const { composer, files } = makeComposer();
		const result = {
			messages: [
				{ content: { text: 'Review this pull request.', type: 'text' }, role: 'user' },
				{ content: { data: '', mimeType: 'image/png', type: 'image' }, role: 'user' },
				{ content: { text: 'List the main issues.', type: 'text' }, role: 'user' }
			]
		} as GetPromptResult;

		addLoadingPrompt(composer, 'p1', PROMPT);
		fillLoadedPrompt(composer, 'p1', result);

		const [file] = files();
		const text = 'Review this pull request.\n\nList the main issues.';

		expect(file).toMatchObject({
			id: 'p1',
			isLoading: false,
			name: 'Code review',
			size: text.length,
			textContent: text
		});
		expect(file.file.name).toBe(`Code review${FileExtensionText.TXT}`);
		expect(file.file.type).toBe(MimeTypeText.PLAIN);
		expect(await file.file.text()).toBe(text);
		// the prompt stays on the chip: the message is sent with it
		expect(file.mcpPrompt?.promptName).toBe('code_review');
	});

	it('leaves the other files alone', () => {
		const other: ChatUploadedFile = {
			file: new File(['notes'], 'notes.txt'),
			id: 'other',
			name: 'notes.txt',
			size: 5,
			type: MimeTypeText.PLAIN
		};
		const { composer, files } = makeComposer([other]);

		addLoadingPrompt(composer, 'p1', PROMPT);
		fillLoadedPrompt(composer, 'p1', {
			messages: [{ content: { text: 'Hello', type: 'text' }, role: 'user' }]
		} as GetPromptResult);

		expect(files()[0]).toBe(other);
		expect(files()[1].textContent).toBe('Hello');
	});
});
