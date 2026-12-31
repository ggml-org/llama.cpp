// Guards that the display settings which became the app's own behaviour leave the persisted
// config, so their stale values do not stay orphaned in localStorage.

import { CONFIG_LOCALSTORAGE_KEY } from '#lib/constants/index.ts';
import { MigrationService } from '#lib/services/migration.service.ts';
import { beforeEach, describe, expect, it } from 'vitest';

const MIGRATION_ID = 'retired-display-settings-v1';
const RETIRED_KEYS = [
	'alwaysShowMessageStats',
	'fullHeightBlocks',
	'renderContentAsRawText',
	'renderThinkingAsMarkdown',
	'renderUserContentAsMarkdown'
];

async function migrate(stored: Record<string, unknown>): Promise<Record<string, unknown>> {
	localStorage.setItem(CONFIG_LOCALSTORAGE_KEY, JSON.stringify(stored));
	await MigrationService.getMigrations()
		.find((migration) => migration.id === MIGRATION_ID)
		?.run();

	return JSON.parse(localStorage.getItem(CONFIG_LOCALSTORAGE_KEY) ?? '{}');
}

describe('retired display settings', () => {
	beforeEach(() => {
		localStorage.removeItem(CONFIG_LOCALSTORAGE_KEY);
		MigrationService.resetState();
	});

	it('drops the retired keys and keeps the rest', async () => {
		const config = await migrate({
			alwaysShowMessageStats: true,
			fullHeightBlocks: true,
			renderContentAsRawText: true,
			renderThinkingAsMarkdown: false,
			renderUserContentAsMarkdown: false,
			showMessageStats: true
		});

		for (const key of RETIRED_KEYS) expect(config).not.toHaveProperty(key);
		expect(config.showMessageStats).toBe(true);
	});
});
