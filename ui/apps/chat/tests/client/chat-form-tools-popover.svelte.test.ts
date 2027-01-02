// Guards that the Tools panel gives way to the text box: a click there closes the panel and the
// typing goes into the message, not to the tool list. The panel floats by the chat form's card, and
// a popover ignores clicks inside the element it is anchored to.

import { activateBuiltInTools } from '../helpers/built-in-tools';
import ChatFormTestWrapper from './components/ChatFormTestWrapper.svelte';
import { ATTACHMENT_MENU_TEXT, SETTINGS_KEYS } from '#lib/constants/index.ts';
import { settingsStore } from '#lib/stores/index.ts';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { page, userEvent } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

const DESKTOP = { height: 900, width: 1280 };
const ADD_MENU_TRIGGER_SELECTOR = '.file-upload-button';

describe('ChatForm Tools panel', () => {
	beforeAll(async () => {
		await activateBuiltInTools();
		// offers the browser's tools without a llama-server that has its own
		settingsStore.updateConfig(SETTINGS_KEYS.ENABLE_MCP, true);
	});

	afterAll(() => {
		settingsStore.updateConfig(SETTINGS_KEYS.ENABLE_MCP, false);
	});

	it('closes on a click in the text box, which takes the typing', async () => {
		await page.viewport(DESKTOP.width, DESKTOP.height);

		const { container } = render(ChatFormTestWrapper);
		const panel = page.getByLabelText(ATTACHMENT_MENU_TEXT.TOOLS, { exact: true });

		await userEvent.click(container.querySelector<HTMLElement>(ADD_MENU_TRIGGER_SELECTOR)!);
		await page.getByRole('menuitem', { name: ATTACHMENT_MENU_TEXT.TOOLS }).click();
		await expect.element(panel).toBeVisible();

		const editor = container.querySelector<HTMLElement>('.cm-content')!;

		await userEvent.click(editor);
		await expect.element(panel).not.toBeInTheDocument();

		await userEvent.keyboard('hello');
		expect(editor.textContent).toBe('hello');
	});
});
