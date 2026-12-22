// Guards the model selector's one list: no section headings, the models in the order of what
// matters now (the conversation's model, the loaded ones, the favorites, then the rest), and rows
// that wear the parameters and the quant, with the tags only on request.

import ModelsSelectorListWrapper from './components/ModelsSelectorListWrapper.svelte';
import { SETTINGS_KEYS } from '#lib/constants/index.ts';
import { ModelNameStyle, ServerRole } from '#lib/enums/index.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import { modelsStore } from '#lib/stores/models/index.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import type { ModelOption } from '#lib/types/index.ts';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { render } from 'vitest-browser-svelte';

const option = (name: string): ModelOption => ({
	capabilities: [],
	id: `org/${name}:Q4_K_M`,
	model: `org/${name}:Q4_K_M`,
	name,
	tags: ['chat']
});
const FAVORITE = option('Alpha-8B');
const REST = option('Beta-8B');
const LOADED = option('Gamma-8B');
const CURRENT = option('Delta-8B');
const ORDER = [CURRENT, LOADED, FAVORITE, REST];

let previousConfig: typeof settingsStore.config;

beforeEach(() => {
	previousConfig = settingsStore.config;
	serverStore.role = ServerRole.ROUTER;
	modelsStore.models = [FAVORITE, REST, LOADED, CURRENT];
});

afterEach(() => {
	settingsStore.config = previousConfig;
});

// the selector hands the list its loaded models and favorites apart from the rest, as its hook does
function renderList(currentModel: string | null = null) {
	return render(ModelsSelectorListWrapper, {
		currentModel,
		favorites: [{ option: FAVORITE }],
		groups: { available: [{ items: [{ option: REST }, { option: CURRENT }], orgName: null }] },
		loaded: [{ option: LOADED }]
	});
}

describe('model selector order', () => {
	it('lists the models without section headings', async () => {
		const screen = renderList();

		await expect.element(screen.getByRole('option').first()).toBeVisible();

		for (const heading of ['Loaded models', 'Favorites', 'Other models', 'Local models']) {
			await expect.element(screen.getByText(heading)).not.toBeInTheDocument();
		}
	});

	it('puts the conversation’s model first, then the loaded ones, the favorites and the rest', async () => {
		const screen = renderList(CURRENT.model);

		await expect.element(screen.getByRole('option').first()).toBeVisible();

		// a row shows the name apart from its size badge, so it is told by the name's first word
		const names = screen
			.getByRole('option')
			.elements()
			.map(
				(row) => ORDER.find((entry) => row.textContent?.includes(entry.name.split('-')[0]))?.name
			);

		expect(names).toEqual(ORDER.map((entry) => entry.name));
	});

	it('wears the parameters and the quant, and the tags only when all badges are asked for', async () => {
		const screen = renderList();
		const row = screen.getByRole('option').first();

		await expect.element(row).toHaveTextContent('8B');
		await expect.element(row).toHaveTextContent('Q4_K_M');
		await expect.element(row).not.toHaveTextContent('chat');

		settingsStore.config = {
			...settingsStore.config,
			[SETTINGS_KEYS.MODEL_NAME_STYLE]: ModelNameStyle.DETAILED
		};

		await expect.element(row).toHaveTextContent('chat');
	});
});
