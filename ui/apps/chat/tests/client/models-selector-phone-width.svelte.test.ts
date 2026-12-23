// Guards the phone model selector's width cap: the trigger's inline max-width must be valid
// CSS, so a long model name truncates instead of pushing the send button off screen (#35647).

import ModelsSelector from '#lib/components/app/models/ModelsSelector/ModelsSelector.svelte';
import { ServerRole } from '#lib/enums/index.ts';
import { ModelsService } from '#lib/services/models.service.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import { modelsStore } from '#lib/stores/models/index.svelte.ts';
import type { ModelOption } from '#lib/types/models.js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

const PHONE = { height: 667, width: 375 };
const option: ModelOption = {
	capabilities: [],
	id: 'org/A-Very-Long-Model-Name-That-Would-Overflow-A-Narrow-Phone-Screen-30B:Q4_K_M',
	model: 'org/A-Very-Long-Model-Name-That-Would-Overflow-A-Narrow-Phone-Screen-30B:Q4_K_M',
	name: 'A-Very-Long-Model-Name-That-Would-Overflow-A-Narrow-Phone-Screen-30B'
};
const other: ModelOption = {
	capabilities: [],
	id: 'org/Qwen3-8B:Q8_0',
	model: 'org/Qwen3-8B:Q8_0',
	name: 'Qwen3-8B-Q8_0'
};

describe('model selector width on a phone', () => {
	beforeEach(async () => {
		serverStore.role = ServerRole.ROUTER;
		vi.spyOn(ModelsService, 'list').mockResolvedValue({
			data: [{ id: option.model }, { id: other.model }]
		} as never);
		modelsStore.models = [option, other];
		await modelsStore.selectModelById(option.id);
		await page.viewport(PHONE.width, PHONE.height);
	});

	afterEach(async () => {
		modelsStore.models = [];
		vi.restoreAllMocks();
		await page.viewport(1280, 900);
	});

	it('caps the trigger at the viewport width, so it cannot push the send button off screen', async () => {
		const screen = render(ModelsSelector);
		const trigger = screen.getByRole('button').first();

		await expect.element(trigger).toBeVisible();

		const el = trigger.element() as HTMLElement;
		const maxWidth = getComputedStyle(el).maxWidth;

		// an invalid calc() drops the declaration, leaving max-width as "none"
		expect(maxWidth).not.toBe('none');
		expect(parseFloat(maxWidth)).toBeLessThanOrEqual(PHONE.width - 4 * 16);
		expect(el.getBoundingClientRect().width).toBeLessThanOrEqual(PHONE.width - 4 * 16);
	});
});
