import type { ModelPropsHost } from '#lib/stores/models/props.svelte.ts';
import { ModelPropsManager } from '#lib/stores/models/props.svelte.ts';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const mockServerStore = vi.hoisted(() => ({
	isRouterMode: false,
	props: null as { default_generation_settings?: { n_ctx?: number } } | null
}));

vi.mock('#lib/stores/llama-server.svelte.ts', () => ({
	serverStore: mockServerStore
}));

function makeHost(): ModelPropsHost {
	return {
		isModelLoaded: () => true,
		loadedModelIds: [],
		models: [],
		selectedModelName: null
	};
}

describe('ModelPropsManager.getModelContextSize', () => {
	beforeEach(() => {
		mockServerStore.isRouterMode = false;
		mockServerStore.props = null;
	});

	it('falls back to serverStore.props in single-model mode when the per-model cache is empty', () => {
		mockServerStore.isRouterMode = false;
		mockServerStore.props = { default_generation_settings: { n_ctx: 131072 } };
		const manager = new ModelPropsManager(makeHost());

		expect(manager.getModelContextSize('qwen-local')).toBe(131072);
	});

	it('returns null in router mode when per-model props are not cached', () => {
		mockServerStore.isRouterMode = true;
		mockServerStore.props = { default_generation_settings: { n_ctx: 131072 } };
		const manager = new ModelPropsManager(makeHost());

		expect(manager.getModelContextSize('qwen-local')).toBeNull();
	});
});
