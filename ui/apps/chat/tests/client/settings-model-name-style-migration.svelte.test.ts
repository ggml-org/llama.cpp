// Guards the fold of the five model name switches into the one Model names choice.

import { CONFIG_LOCALSTORAGE_KEY, SETTINGS_KEYS } from '#lib/constants/index.ts';
import { ModelNameStyle } from '#lib/enums/index.ts';
import { MigrationService } from '#lib/services/migration.service.ts';
import { beforeEach, describe, expect, it } from 'vitest';

const MODEL_NAME_STYLE_MIGRATION_ID = 'model-name-style-v1';

async function migrate(stored: Record<string, unknown>): Promise<Record<string, unknown>> {
	localStorage.setItem(CONFIG_LOCALSTORAGE_KEY, JSON.stringify(stored));

	await MigrationService.getMigrations()
		.find((m) => m.id === MODEL_NAME_STYLE_MIGRATION_ID)
		?.run();

	return JSON.parse(localStorage.getItem(CONFIG_LOCALSTORAGE_KEY) ?? '{}');
}

describe('model name switches to the Model names choice', () => {
	beforeEach(() => {
		localStorage.removeItem(CONFIG_LOCALSTORAGE_KEY);
	});

	it('keeps raw names raw', async () => {
		const config = await migrate({ showModelOrgName: true, showRawModelNames: true });

		expect(config[SETTINGS_KEYS.MODEL_NAME_STYLE]).toBe(ModelNameStyle.RAW);
	});

	it('makes names detailed when any other switch was on', async () => {
		const config = await migrate({ showAllModelBadgesInSelector: true, showRawModelNames: false });

		expect(config[SETTINGS_KEYS.MODEL_NAME_STYLE]).toBe(ModelNameStyle.DETAILED);
	});

	it('keeps names short when every switch was off', async () => {
		const config = await migrate({ showModelBadgesInSelector: false, showModelOrgName: false });

		expect(config[SETTINGS_KEYS.MODEL_NAME_STYLE]).toBe(ModelNameStyle.SHORT);
	});

	it('drops the old switches', async () => {
		const config = await migrate({ showModelOrgName: true, showModelOrgNameOnMobile: true });

		expect(config.showModelOrgName).toBeUndefined();
		expect(config.showModelOrgNameOnMobile).toBeUndefined();
	});

	it('keeps a choice already made', async () => {
		const config = await migrate({
			[SETTINGS_KEYS.MODEL_NAME_STYLE]: ModelNameStyle.SHORT,
			showRawModelNames: true
		});

		expect(config[SETTINGS_KEYS.MODEL_NAME_STYLE]).toBe(ModelNameStyle.SHORT);
	});
});
