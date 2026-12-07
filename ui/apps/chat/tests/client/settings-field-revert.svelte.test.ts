// Guards the field's Revert: it appears the moment a commit happens, without the field being
// drawn again, and puts back the value the key stood at before the window's first commit.

import SettingsChatFields from '#lib/components/app/settings/SettingsChat/SettingsChatFields.svelte';
import { SETTINGS_KEYS } from '#lib/constants/index.ts';
import { SettingsFieldType } from '#lib/enums/settings.enums.ts';
import { settingsStore } from '#lib/stores/index.ts';
import { settingsReverts } from '#lib/stores/settings-reverts.svelte.ts';
import type { SettingsFieldConfig } from '#lib/types/index.ts';
import { afterEach, describe, expect, it } from 'vitest';
import { userEvent } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

const KEY = SETTINGS_KEYS.SHOW_WORK_IN_PROGRESS;
const field: SettingsFieldConfig = {
	help: 'Test switch.',
	key: KEY,
	label: 'Show work in progress',
	type: SettingsFieldType.CHECKBOX
};

// the commit the settings form makes: the value is written and the field keeps a Revert
function change(key: string, value: string | boolean): void {
	const previous = settingsStore.config[key];

	settingsStore.updateConfig(key, value);
	settingsReverts.record(key, previous);
}

describe("a field's Revert", () => {
	afterEach(() => {
		settingsReverts.clear(KEY);
		settingsStore.updateConfig(KEY, false);
	});

	it('appears the moment the switch is flipped, and puts the value back', async () => {
		const rendered = render(SettingsChatFields, {
			fields: [field],
			localConfig: settingsStore.config,
			onConfigChange: change
		});

		expect(settingsStore.config[KEY]).toBe(false);

		await userEvent.click(rendered.getByRole('switch'));

		expect(settingsStore.config[KEY]).toBe(true);

		const revert = rendered.getByRole('button', { name: /Revert/ });

		await expect.element(revert).toBeVisible();

		await userEvent.click(revert);

		expect(settingsStore.config[KEY]).toBe(false);
	});

	it("goes back before the window's first commit, not to the middle of it", async () => {
		const rendered = render(SettingsChatFields, {
			fields: [field],
			localConfig: settingsStore.config,
			onConfigChange: change
		});

		// on, then off again: the window's value is the false it started at
		await userEvent.click(rendered.getByRole('switch'));
		await userEvent.click(rendered.getByRole('switch'));

		expect(settingsStore.config[KEY]).toBe(false);

		const revert = rendered.getByRole('button', { name: /Revert/ });

		await expect.element(revert).toBeVisible();

		await userEvent.click(revert);

		expect(settingsStore.config[KEY]).toBe(false);
	});
});
