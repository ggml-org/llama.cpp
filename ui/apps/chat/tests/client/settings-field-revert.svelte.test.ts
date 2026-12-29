// Guards the field's commit and Revert: typed text reaches the config when the field is left -
// and when the dialog closes under it - the Revert appears the moment a commit happens, without
// the field being drawn again, and puts back the value the key stood at before the window's
// first commit. A switch has no Revert.

import SettingsChatFields from '#lib/components/app/settings/SettingsChat/SettingsChatFields.svelte';
import { SETTINGS_KEYS } from '#lib/constants/index.ts';
import { SettingsFieldType } from '#lib/enums/settings.enums.ts';
import { settingsStore } from '#lib/stores/index.ts';
import { settingsReverts } from '#lib/stores/settings-reverts.svelte.ts';
import type { SettingsFieldConfig } from '#lib/types/index.ts';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

const KEY = SETTINGS_KEYS.SHOW_WORK_IN_PROGRESS;
const field: SettingsFieldConfig = {
	help: 'Test switch.',
	key: KEY,
	label: 'Show work in progress',
	type: SettingsFieldType.CHECKBOX
};
const TEXT_KEY = 'testTextCommit';
const textField: SettingsFieldConfig = {
	help: 'Test input.',
	key: TEXT_KEY,
	label: 'Test input',
	type: SettingsFieldType.INPUT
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
		settingsReverts.clear(TEXT_KEY);
		settingsStore.updateConfig(KEY, false);
		delete settingsStore.config[TEXT_KEY];
	});

	function renderText() {
		settingsStore.updateConfig(TEXT_KEY, 'before');

		const rendered = render(SettingsChatFields, {
			fields: [textField],
			localConfig: settingsStore.config,
			onConfigChange: change
		});
		const input = rendered.container.querySelector('input');

		if (!(input instanceof HTMLInputElement)) throw new Error('input not found');

		return { input, rendered };
	}

	async function commit(input: HTMLInputElement, text: string) {
		await userEvent.fill(input, text);
		await userEvent.tab();
	}

	it('appears the moment a text field commits, and puts the value back', async () => {
		const { input, rendered } = renderText();

		await commit(input, 'after');

		expect(settingsStore.config[TEXT_KEY]).toBe('after');

		const revert = rendered.getByRole('button', { name: /Revert/ });

		await expect.element(revert).toBeVisible();

		await userEvent.click(revert);

		expect(settingsStore.config[TEXT_KEY]).toBe('before');
	});

	it("goes back before the window's first commit, not to the middle of it", async () => {
		const { input, rendered } = renderText();

		await commit(input, 'one');
		await commit(input, 'two');

		const revert = rendered.getByRole('button', { name: /Revert/ });

		await expect.element(revert).toBeVisible();

		await userEvent.click(revert);

		expect(settingsStore.config[TEXT_KEY]).toBe('before');
	});

	it('is not on a switch: flipping it back is enough', async () => {
		const rendered = render(SettingsChatFields, {
			fields: [field],
			localConfig: settingsStore.config,
			onConfigChange: change
		});

		await userEvent.click(rendered.getByRole('switch'));

		expect(settingsStore.config[KEY]).toBe(true);
		expect(rendered.container.textContent).not.toMatch(/Revert/);
	});
});

describe("a text field's commit", () => {
	afterEach(() => {
		delete settingsStore.config[TEXT_KEY];
	});

	it('reaches the config when the field is removed while focused, as closing the dialog does', async () => {
		const rendered = render(SettingsChatFields, {
			fields: [textField],
			localConfig: settingsStore.config,
			onConfigChange: change
		});
		const input = rendered.container.querySelector('input');

		if (!(input instanceof HTMLInputElement)) throw new Error('input not found');

		input.focus();
		input.value = 'typed text';

		rendered.unmount();

		// removal fires blur, not change; the commit travels with the blur
		await vi.waitFor(() => {
			expect(settingsStore.config[TEXT_KEY]).toBe('typed text');
		});
	});
});
