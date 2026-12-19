// The sidebar's actions are one list at its top: a new chat, a search, the models behind their
// setting, the MCP servers behind theirs, and the settings - in that order, a chat first and the
// app around it last.
import { activateMcp } from '../helpers/mcp';
import SidebarNavigationActions from '#lib/components/app/navigation/SidebarNavigation/SidebarNavigationActions.svelte';
import { MODELS_MANAGER_ENABLED, SETTINGS_KEYS } from '#lib/constants/index.ts';
import { settingsStore } from '#lib/stores/index.ts';
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import { page } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

// the models manager is off for now, so its setting shows no Models row
const MODELS = MODELS_MANAGER_ENABLED ? ['Models'] : [];

function labels(container: HTMLElement): string[] {
	return [...container.querySelectorAll<HTMLElement>('[data-slot="button"]')].map(
		(row) => row.querySelector('span.truncate')?.textContent?.trim() ?? ''
	);
}

describe('sidebar actions', () => {
	// the MCP row shows while MCP's tools are offered
	beforeAll(activateMcp);

	beforeEach(async () => {
		await page.viewport(1280, 900);
		// MCP is off by default
		settingsStore.updateConfig(SETTINGS_KEYS.ENABLE_MCP, true);
	});

	afterEach(() => {
		settingsStore.updateConfig(SETTINGS_KEYS.ENABLE_MCP, true);
	});

	it('list a chat, a search, the models and the settings, in that order', async () => {
		settingsStore.updateConfig(SETTINGS_KEYS.SHOW_MODELS_MANAGER, true);

		const screen = render(SidebarNavigationActions, { class: '' });

		await vi.waitFor(() =>
			expect(labels(screen.container)).toEqual(['New', 'Search', ...MODELS, 'MCP', 'Settings'])
		);
	});

	it('drop the models with their setting', async () => {
		settingsStore.updateConfig(SETTINGS_KEYS.SHOW_MODELS_MANAGER, false);

		const screen = render(SidebarNavigationActions, { class: '' });

		await vi.waitFor(() =>
			expect(labels(screen.container)).toEqual(['New', 'Search', 'MCP', 'Settings'])
		);
	});

	it('hide the MCP servers with their setting', async () => {
		settingsStore.updateConfig(SETTINGS_KEYS.SHOW_MODELS_MANAGER, true);
		settingsStore.updateConfig(SETTINGS_KEYS.ENABLE_MCP, false);

		const screen = render(SidebarNavigationActions, { class: '' });

		await vi.waitFor(() =>
			expect(labels(screen.container)).toEqual(['New', 'Search', ...MODELS, 'Settings'])
		);
	});
});
