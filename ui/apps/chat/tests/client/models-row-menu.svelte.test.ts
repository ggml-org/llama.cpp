// Guards the model picker's row menu: a right-click offers the row's actions in words — the load
// or unload its own control does, the favourite its heart does, the dictation its microphone
// does — and, last and behind a divider, the way into the model's details, which no icon carries.

import ModelsSelectorListWrapper from './components/ModelsSelectorListWrapper.svelte';
import { SETTINGS_KEYS, VOICE_DICTATION_MODEL_LABEL } from '#lib/constants/index.ts';
import { ServerModelStatus, ServerRole } from '#lib/enums/index.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import { modelsStore } from '#lib/stores/models/index.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import type { ApiModelDataEntry, ModelOption } from '#lib/types/index.ts';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { page } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

function option(model: string, audio: boolean): ModelOption {
	return {
		capabilities: [],
		id: model,
		modalities: { audio, video: false, vision: false },
		model,
		name: model
	};
}

const LOADED = option('org/chat-loaded:Q4_K_M', false);
const OFF_DISK = option('org/hearing-free:Q8_0', true);

function loadedEntry(id: string): ApiModelDataEntry {
	return {
		created: 0,
		id,
		in_cache: true,
		object: 'model',
		owned_by: 'llamacpp',
		path: `/models/${id}`,
		status: { value: ServerModelStatus.LOADED }
	};
}

let previousRole: typeof serverStore.role;
let previousConfig: typeof settingsStore.config;

beforeEach(async () => {
	// a phone leaves the right-click menu to the browser's own long press, so the row is desktop
	await page.viewport(1280, 800);
	previousRole = serverStore.role;
	previousConfig = settingsStore.config;
	modelsStore.models = [LOADED, OFF_DISK];
	modelsStore.routerModels = [loadedEntry(LOADED.model)];
	serverStore.role = ServerRole.ROUTER;
});

afterEach(() => {
	serverStore.role = previousRole;
	settingsStore.config = previousConfig;
});

function renderList() {
	return render(ModelsSelectorListWrapper, {
		currentModel: LOADED.model,
		groups: {
			available: [{ items: [{ option: LOADED }, { option: OFF_DISK }], orgName: null }]
		},
		loaded: [{ option: LOADED }]
	});
}

/** The row that names a model, which is what a right-click opens a menu on. */
function rowFor(container: HTMLElement, model: string): HTMLElement {
	// the row's own tooltip names the model in full, raw
	const row = [...container.querySelectorAll<HTMLElement>('[role="option"]')].find(
		(row) => row.getAttribute('title') === model
	);

	if (!row) throw new Error(`no row for ${model}`);

	return row;
}

function rightClick(row: HTMLElement) {
	row.dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true }));
}

/** The labels the open menu offers, in the order it lists them. The menu is portaled to the page. */
function menuLabels(): string[] {
	return [...document.querySelectorAll('[role="menuitem"]')].map((item) =>
		(item.textContent ?? '').trim()
	);
}

describe('the model row menu', () => {
	it('offers the loaded model its unload, a favourite and the details', async () => {
		const screen = renderList();

		rightClick(rowFor(screen.container, LOADED.model));

		await expect.poll(() => menuLabels().includes('Manage model')).toBe(true);

		const labels = menuLabels();

		expect(labels).toContain('Unload');
		expect(labels).toContain('Add to favorites');
		// the details close the menu, and a model that cannot hear is offered no dictation
		expect(labels.at(-1)).toBe('Manage model');
		expect(labels).not.toContain(VOICE_DICTATION_MODEL_LABEL.use);
	});

	it('offers a model that is not loaded the load, and the dictation it could take', async () => {
		const screen = renderList();

		rightClick(rowFor(screen.container, OFF_DISK.model));

		await expect.poll(() => menuLabels().includes('Manage model')).toBe(true);

		const labels = menuLabels();

		expect(labels).toContain('Load');
		expect(labels).toContain(VOICE_DICTATION_MODEL_LABEL.use);
		expect(labels.at(-1)).toBe('Manage model');
	});

	it('offers the chosen model the brief unlink, as the row\u2019s microphone does', async () => {
		settingsStore.config = {
			...settingsStore.config,
			[SETTINGS_KEYS.VOICE_TRANSCRIPTION_MODEL]: OFF_DISK.model
		};

		const screen = renderList();

		rightClick(rowFor(screen.container, OFF_DISK.model));

		await expect.poll(() => menuLabels().includes(VOICE_DICTATION_MODEL_LABEL.unlink)).toBe(true);

		// a menu item is too short for the microphone's tooltip sentence, and does not carry it
		expect(menuLabels()).not.toContain(VOICE_DICTATION_MODEL_LABEL.chosen);
	});
});
