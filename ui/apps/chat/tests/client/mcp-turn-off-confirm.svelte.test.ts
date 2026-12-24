// Turning Enable MCP off takes every tool away from chats, so the settings ask first: the switch
// keeps showing on until the answer, and only a yes saves it off. Turning it on asks nothing.

import SettingsChat from '#lib/components/app/settings/SettingsChat/SettingsChat.svelte';
import { MCP_TURN_OFF_TEXT, SETTINGS_KEYS, SETTINGS_SECTION_SLUGS } from '#lib/constants/index.ts';
import { settingsStore } from '#lib/stores/index.ts';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { page, userEvent } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

const SWITCH_LABEL = /Enable MCP/;

describe('turning MCP off', () => {
	beforeEach(() => {
		settingsStore.updateConfig(SETTINGS_KEYS.SHOW_ADVANCED_SETTINGS, true);
		settingsStore.updateConfig(SETTINGS_KEYS.ENABLE_MCP, true);
	});

	afterEach(() => {
		settingsStore.updateConfig(SETTINGS_KEYS.SHOW_ADVANCED_SETTINGS, false);
		settingsStore.updateConfig(SETTINGS_KEYS.ENABLE_MCP, false);
	});

	function renderSection() {
		const screen = render(SettingsChat, { initialSection: SETTINGS_SECTION_SLUGS.EXTENSIONS });

		return screen.getByRole('switch', { name: SWITCH_LABEL });
	}

	it('asks first, and keeps MCP on when the answer is no', async () => {
		const toggle = renderSection();

		await userEvent.click(toggle);

		await expect.element(page.getByRole('alertdialog')).toBeVisible();
		await expect.element(toggle).toHaveAttribute('aria-checked', 'true');

		await userEvent.click(page.getByRole('button', { name: MCP_TURN_OFF_TEXT.CANCEL }));

		await expect.element(page.getByRole('alertdialog')).not.toBeInTheDocument();
		await expect.element(toggle).toHaveAttribute('aria-checked', 'true');
		expect(settingsStore.config[SETTINGS_KEYS.ENABLE_MCP]).toBe(true);
	});

	it('keeps MCP on when Enter presses the focused Cancel', async () => {
		const toggle = renderSection();

		await userEvent.click(toggle);

		const cancel = page.getByRole('button', { name: MCP_TURN_OFF_TEXT.CANCEL });

		(cancel.element() as HTMLButtonElement).focus();
		await userEvent.keyboard('{Enter}');

		await expect.element(page.getByRole('alertdialog')).not.toBeInTheDocument();
		expect(settingsStore.config[SETTINGS_KEYS.ENABLE_MCP]).toBe(true);
	});

	it('turns MCP off on a yes', async () => {
		const toggle = renderSection();

		await userEvent.click(toggle);
		await userEvent.click(page.getByRole('button', { name: MCP_TURN_OFF_TEXT.CONFIRM }));

		await expect.poll(() => settingsStore.config[SETTINGS_KEYS.ENABLE_MCP]).toBe(false);
		await expect.element(toggle).toHaveAttribute('aria-checked', 'false');
	});

	it('asks nothing to turn MCP on', async () => {
		settingsStore.updateConfig(SETTINGS_KEYS.ENABLE_MCP, false);

		const toggle = renderSection();

		await userEvent.click(toggle);

		expect(settingsStore.config[SETTINGS_KEYS.ENABLE_MCP]).toBe(true);
		await expect.element(page.getByRole('alertdialog')).not.toBeInTheDocument();
	});
});
