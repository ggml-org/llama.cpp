// Guards the chat screen's form starting on a single row on desktop: there is no setting to turn
// it off, and a longer message breaks it onto two rows (see chat-form-single-row).

import ChatScreenFormTestWrapper from './components/ChatScreenFormTestWrapper.svelte';
import { tick } from 'svelte';
import { describe, expect, it } from 'vitest';
import { page } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

describe('chat screen form', () => {
	it('starts on a single row on desktop', async () => {
		await page.viewport(1280, 900);

		const { container } = render(ChatScreenFormTestWrapper);

		await tick();

		expect(
			container.querySelector('[data-slot="input-area"]')!.hasAttribute('data-single-row')
		).toBe(true);
	});
});
