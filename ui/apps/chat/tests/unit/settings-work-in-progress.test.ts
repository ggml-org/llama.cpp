// Guards the Settings > Messages wiring of "Show work in progress": the flat config
// default and its presence as a checkbox in the Display registry section come from
// the settings registry, so the key/label/type/section pairing is the contract the
// dialog renders.

import {
	SETTING_CONFIG_DEFAULT,
	SETTINGS_CHAT_SECTIONS,
	SETTINGS_KEYS,
	SETTINGS_SECTION_SLUGS
} from '#lib/constants/index.ts';
import { SettingsFieldType } from '#lib/enums/index.ts';
import { describe, expect, it } from 'vitest';

function displayField(key: string) {
	const section = SETTINGS_CHAT_SECTIONS.find((s) => s.slug === SETTINGS_SECTION_SLUGS.DISPLAY);

	return section?.fields?.find((field) => field?.key === key);
}

describe('showWorkInProgress setting', () => {
	it('is a checkbox in the Display section', () => {
		const field = displayField(SETTINGS_KEYS.SHOW_WORK_IN_PROGRESS);

		expect(field).toBeDefined();
		expect(field?.type).toBe(SettingsFieldType.CHECKBOX);
		expect(field?.label).toBe('Show work in progress');
	});

	it('ships disabled, so the trace stays collapsed', () => {
		expect(SETTING_CONFIG_DEFAULT[SETTINGS_KEYS.SHOW_WORK_IN_PROGRESS]).toBe(false);
	});
});
