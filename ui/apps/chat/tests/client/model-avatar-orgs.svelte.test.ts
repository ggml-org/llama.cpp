// Guards which org a model avatar shows: a row that names neither flag follows the
// family grouping (grouped lists leave the base org to the family heading), while a
// caller that names one flag keeps control of what the avatar shows.

import { activateMcp } from '../helpers/mcp';
import ModelsSelectorListWrapper from './components/ModelsSelectorListWrapper.svelte';
import ModelAvatar from '#lib/components/app/models/ModelAvatar.svelte';
import { SETTINGS_KEYS } from '#lib/constants/index.ts';
import { HuggingFaceService } from '#lib/services/index.ts';
import { modelsStore } from '#lib/stores/models/index.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import type { ModelOption } from '#lib/types/models.js';
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';

// the base-model tag resolves the base org without a Hub lookup
const option: ModelOption = {
	capabilities: [],
	id: 'org/Qwen3-8B-GGUF:Q4_K_M',
	model: 'org/Qwen3-8B-GGUF:Q4_K_M',
	name: 'Qwen3-8B',
	tags: ['base_model:Qwen/Qwen3-8B']
};
/** The main avatar plus the quantizer badge, when the badge differs from it. */
const avatars = (container: HTMLElement) => container.querySelectorAll('img').length;

function setGrouping(grouped: boolean) {
	settingsStore.updateConfig(SETTINGS_KEYS.GROUP_MODELS_BY_FAMILY, grouped);
	// the Hub's MCP server turns the Hub on, for the avatars
	settingsStore.updateConfig(
		SETTINGS_KEYS.MCP_SERVERS,
		JSON.stringify([{ enabled: true, id: 'hf', url: 'https://huggingface.co/mcp' }])
	);
}

// the Hub's MCP server counts while MCP is on and its tools are offered
beforeAll(async () => {
	settingsStore.updateConfig(SETTINGS_KEYS.ENABLE_MCP, true);
	await activateMcp();
});

beforeEach(() => {
	setGrouping(false);
});

describe('model avatar orgs', () => {
	it('shows the base org with the quantizer badge when the lists are flat', async () => {
		const screen = render(ModelAvatar, { option });

		expect(avatars(screen.container)).toBe(2);
	});

	it('leaves the base org to the family heading when the lists are grouped', async () => {
		setGrouping(true);

		const screen = render(ModelAvatar, { option });

		expect(avatars(screen.container)).toBe(1);
	});

	it('keeps the base org of a caller that names it, grouped lists or not', async () => {
		setGrouping(true);

		const screen = render(ModelAvatar, { option, showBaseModelAvatar: true });

		expect(avatars(screen.container)).toBe(2);
	});

	it('keeps the repo org of a caller that names it, flat lists or not', async () => {
		const screen = render(ModelAvatar, { option, showRepoOrgAvatar: true });

		expect(avatars(screen.container)).toBe(1);
	});
});

afterEach(() => {
	vi.restoreAllMocks();
});

it('keeps the quantizer badge mounted when a model option is refreshed', async () => {
	vi.spyOn(HuggingFaceService, 'getBaseModel').mockResolvedValue({ name: 'Qwen3-8B', org: 'Qwen' });
	const model = { ...option, tags: [] };
	const screen = render(ModelAvatar, { option: model });
	const badge = () => screen.container.querySelector('[title="org"]');

	await expect.poll(badge).toBeTruthy();
	const original = badge();

	await screen.rerender({ option: { ...model } });
	expect(badge()).toBe(original);

	await screen.rerender({ option: { ...model, model: 'other/Qwen3-8B-GGUF:Q8_0' } });
	await expect.poll(() => screen.container.querySelector('[title="other"]')).toBeTruthy();
});

it('keeps the quantizer badge mounted as the download advances', async () => {
	vi.spyOn(HuggingFaceService, 'getBaseModel').mockResolvedValue({ name: 'Qwen3-8B', org: 'Qwen' });
	let downloadedBytes = $state(10);

	vi.spyOn(modelsStore.status, 'getDownloadEntries').mockImplementation(() => [
		{
			isPaused: false,
			progress: { downloadedBytes, files: {}, totalBytes: 100 },
			repoWithTag: option.model
		}
	]);
	const screen = render(ModelsSelectorListWrapper, {
		currentModel: null,
		groups: { available: [] }
	});
	const badge = () => screen.container.querySelector('[title="org"]');

	await expect.poll(badge).toBeTruthy();
	const original = badge();

	downloadedBytes = 20;
	await expect.element(screen.getByText('20%')).toBeVisible();
	expect(badge()).toBe(original);
});
