// The sidebar's actions are one list at its top: a new chat, a search, the models behind their
// setting, and the settings - in that order, a chat first and the app around it last.
import SidebarNavigationActions from '#lib/components/app/navigation/SidebarNavigation/SidebarNavigationActions.svelte';
import { SETTINGS_KEYS } from '#lib/constants/index.ts';
import { settingsStore } from '#lib/stores/index.ts';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { page } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

function labels(container: HTMLElement): string[] {
	return [...container.querySelectorAll<HTMLElement>('[data-slot="button"]')].map(
		(row) => row.querySelector('span.truncate')?.textContent?.trim() ?? ''
	);
}

describe('sidebar actions', () => {
	beforeEach(async () => {
		await page.viewport(1280, 900);
	});

	it('list a chat, a search, the models and the settings, in that order', async () => {
		settingsStore.updateConfig(SETTINGS_KEYS.SHOW_MODELS_MANAGER, true);

		const screen = render(SidebarNavigationActions, { class: '' });

		await vi.waitFor(() =>
			expect(labels(screen.container)).toEqual(['New', 'Search', 'Models', 'Settings'])
		);
	});

	it('drop the models with their setting', async () => {
		settingsStore.updateConfig(SETTINGS_KEYS.SHOW_MODELS_MANAGER, false);

		const screen = render(SidebarNavigationActions, { class: '' });

		await vi.waitFor(() => expect(labels(screen.container)).toEqual(['New', 'Search', 'Settings']));
	});
});
