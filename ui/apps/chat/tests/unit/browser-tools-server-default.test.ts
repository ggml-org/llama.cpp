// `--ui-config '{"browserTools": false}'` starts the browser's tools off, until the user switches them.

import { describe, expect, it, vi } from 'vitest';

async function load(uiSettings?: Record<string, boolean>) {
	vi.resetModules();

	const { ToolSource } = await import('#lib/enums/index.ts');
	const { serverStore } = await import('#lib/stores/llama-server.svelte.ts');
	const { toolsStore } = await import('#lib/stores/tools.svelte.ts');

	serverStore.props = { ui_settings: uiSettings } as typeof serverStore.props;

	return { ToolSource, toolsStore };
}

describe('browser tools server default', { timeout: 30_000 }, () => {
	it('keeps the browser tools on without the key', async () => {
		const { ToolSource, toolsStore } = await load();

		toolsStore.applyServerDefaults();

		expect(toolsStore.isCategoryEnabled(ToolSource.BROWSER)).toBe(true);
	});

	it('starts the browser tools off when the server says so', async () => {
		const { ToolSource, toolsStore } = await load({ browserTools: false });

		toolsStore.applyServerDefaults();

		expect(toolsStore.isCategoryEnabled(ToolSource.BROWSER)).toBe(false);
	});

	it('keeps the choice of a user who switched them', async () => {
		const { ToolSource, toolsStore } = await load({ browserTools: false });

		toolsStore.setCategoryEnabled(ToolSource.BROWSER, true);
		toolsStore.applyServerDefaults();

		expect(toolsStore.isCategoryEnabled(ToolSource.BROWSER)).toBe(true);
	});
});
