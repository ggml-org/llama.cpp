// Guards which org a model avatar shows: a row that names neither flag follows the
// family grouping (grouped lists leave the base org to the family heading), while a
// caller that names one flag keeps control of what the avatar shows.

import { activateMcp } from '../helpers/mcp';
import ModelAvatar from '#lib/components/app/models/ModelAvatar.svelte';
import { SETTINGS_KEYS } from '#lib/constants/index.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import type { ModelOption } from '#lib/types/models.js';
import { beforeAll, beforeEach, describe, expect, it } from 'vitest';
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
