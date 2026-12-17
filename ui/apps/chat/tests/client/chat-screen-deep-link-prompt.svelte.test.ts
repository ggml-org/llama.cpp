// Guards a `?q=` link opening on its conversation: until the conversation shows the prompt, the chat screen draws it as sent instead of the new-chat screen, so the page doesn't flash it.

import ChatScreenTestWrapper from './components/ChatScreenTestWrapper.svelte';
import { serverStore, uiStore } from '#lib/stores/index.ts';
import { tick } from 'svelte';
import { afterEach, describe, expect, it } from 'vitest';
import { render } from 'vitest-browser-svelte';

describe('chat screen deep link prompt', () => {
	const serverLoading = serverStore.loading;

	afterEach(() => {
		uiStore.deepLinkPrompt = null;
		serverStore.loading = serverLoading;
	});

	it('shows the pending prompt as sent instead of the new-chat screen', async () => {
		uiStore.deepLinkPrompt = 'What is a llama?';

		const { container } = render(ChatScreenTestWrapper, { showCenteredEmpty: true });

		// past the splash shown while the (absent) server is reached
		serverStore.loading = false;
		await tick();

		await expect.poll(() => container.textContent).toContain('What is a llama?');
		expect(container.textContent).toContain('Processing...');
		// the sent message's action icons are there from the start, so they don't pop in later
		expect(container.querySelector('button[aria-label="Copy"]')).not.toBeNull();
		expect(container.querySelector('[data-chat-form-lifted]')).toBeNull();
	});

	it('shows the new-chat screen once the prompt is dropped', async () => {
		uiStore.deepLinkPrompt = 'What is a llama?';

		const { container } = render(ChatScreenTestWrapper, { showCenteredEmpty: true });

		// past the splash shown while the (absent) server is reached
		serverStore.loading = false;
		await tick();
		uiStore.deepLinkPrompt = null;
		await tick();

		expect(container.textContent).not.toContain('What is a llama?');
		expect(container.querySelector('[data-chat-form-lifted]')).not.toBeNull();
	});
});
