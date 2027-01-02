// Guards the phone model picker: the selector serves a phone a bottom sheet with the
// desktop menu's search and sections, opening on the models in reach when there are any.

import ModelsSelectorWrapper from './components/ModelsSelectorWrapper.svelte';
import ModelsSelector from '#lib/components/app/models/ModelsSelector/ModelsSelector.svelte';
import { MODELS_SHEET_TEXT, SETTING_CONFIG_DEFAULT, SETTINGS_KEYS } from '#lib/constants/index.ts';
import { ModelNameStyle, ServerRole } from '#lib/enums/index.ts';
import { ModelsService } from '#lib/services/models.service.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import { modelsStore } from '#lib/stores/models/index.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import type { ModelOption } from '#lib/types/models.js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

const PHONE = { height: 844, width: 390 };
const DESKTOP = { height: 900, width: 1280 };
const option: ModelOption = {
	capabilities: [],
	id: 'org/Qwen3-8B-Instruct:Q4_K_M',
	model: 'org/Qwen3-8B-Instruct:Q4_K_M',
	name: 'Qwen3-8B-Instruct'
};
const other: ModelOption = {
	capabilities: [],
	id: 'org/Qwen3-8B-Instruct:Q8_0',
	model: 'org/Qwen3-8B-Instruct:Q8_0',
	name: 'Qwen3-8B-Instruct-Q8_0'
};

describe('model picker', () => {
	beforeEach(async () => {
		serverStore.role = ServerRole.ROUTER;
		// the two models differ only by their quantization, so its badge tells them apart
		settingsStore.updateConfig(SETTINGS_KEYS.MODEL_NAME_STYLE, ModelNameStyle.DETAILED);
		// the picker mounts a fetch of its own: serve it the same two models, so
		// the list it rebuilds does not clear the seeded one mid-test
		vi.spyOn(ModelsService, 'list').mockResolvedValue({
			data: [{ id: option.model }, { id: other.model }]
		} as never);
		modelsStore.models = [option, other];
		await modelsStore.selectModelById(option.id);
		await page.viewport(PHONE.width, PHONE.height);
	});

	afterEach(async () => {
		modelsStore.models = [];
		modelsStore.recentModelIds = [];
		settingsStore.updateConfig(
			SETTINGS_KEYS.MODEL_NAME_STYLE,
			SETTING_CONFIG_DEFAULT[SETTINGS_KEYS.MODEL_NAME_STYLE]
		);
		vi.restoreAllMocks();
		await page.viewport(DESKTOP.width, DESKTOP.height);
	});

	it.each([ServerRole.ROUTER, ServerRole.MODEL])(
		'updates the desktop variant badge when the name style changes in %s mode',
		async (role) => {
			serverStore.role = role;
			await page.viewport(DESKTOP.width, DESKTOP.height);
			const screen = render(ModelsSelectorWrapper);
			const trigger = screen.getByRole('button');

			await expect.element(trigger).toHaveTextContent('Instruct');

			settingsStore.updateConfig(SETTINGS_KEYS.MODEL_NAME_STYLE, ModelNameStyle.SHORT);
			await expect.element(trigger).not.toHaveTextContent('Instruct');
			await expect.element(trigger).toHaveTextContent(/Qwen3[- ]8B/);
		}
	);

	it("opens on the short view with the chat's model, even with no other in reach", async () => {
		const screen = render(ModelsSelector);

		// the button wears the chat model's quant, as the setting keeps it
		await expect.element(screen.getByRole('button', { name: /Q4_K_M/ })).toBeVisible();
		await expect.element(screen.getByRole('button')).not.toHaveTextContent('Instruct');

		await screen.getByRole('button').click();

		await expect.element(screen.getByRole('button', { name: 'All models' })).toBeVisible();

		// and the sheet lists the chat's model with its quant, alone in reach
		const sheet = screen.getByRole('dialog');

		await expect.element(sheet.getByText('Q4_K_M')).toBeVisible();
		await expect.element(sheet.getByText('Instruct')).toBeVisible();
		await expect.element(sheet.getByText('Q8_0')).not.toBeInTheDocument();
		await expect.element(screen.getByPlaceholder('Search models')).toBeVisible();
	});

	it("lists the chat's model and a recent one, and all of them on their page", async () => {
		modelsStore.recentModelIds = [other.id];

		const screen = render(ModelsSelector);

		await screen.getByRole('button').click();

		const sheet = screen.getByRole('dialog');

		await expect.element(sheet.getByText('Q4_K_M')).toBeVisible();
		await expect.element(sheet.getByText('Q8_0')).toBeVisible();
		await expect.element(screen.getByPlaceholder('Search models')).toBeVisible();

		await screen.getByRole('button', { name: 'All models' }).click();

		await expect.element(screen.getByRole('heading', { name: 'All models' })).toBeVisible();
		await expect.element(sheet.getByText('Q4_K_M')).toBeVisible();
	});

	it('keeps reasoning beside the model button and closes it when the model picker opens', async () => {
		const screen = render(ModelsSelector, { showReasoning: true });

		await expect.element(screen.getByRole('button', { name: /Q4_K_M/ })).toBeVisible();
		await expect.element(screen.getByRole('button', { name: 'Reasoning effort' })).toBeVisible();

		await screen.getByRole('button', { name: 'Reasoning effort' }).click();

		await expect.element(screen.getByRole('dialog')).toBeVisible();

		// The modal drawer blocks clicks on the model button. Open the picker as the chat form does.
		screen.component.open();

		await expect
			.element(screen.getByRole('heading', { name: MODELS_SHEET_TEXT.SELECT_MODEL }))
			.toBeVisible();
		await expect
			.poll(() => screen.getByRole('heading', { name: 'Reasoning effort' }).query())
			.toBeNull();
	});
});
