import { API_STORAGE_SETTINGS, CONFIG_LOCALSTORAGE_KEY } from '#lib/constants/index.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

type Settings = Record<string, unknown>;

/** A llama-server with a ui.json: `null` until it exists. Without `open` it answers 401. */
function serveFile(file: { open: boolean; settings: Settings | null }) {
	vi.stubGlobal('fetch', async (url: RequestInfo | URL, init?: RequestInit) => {
		if (!String(url).includes(API_STORAGE_SETTINGS)) return new Response('{}');

		if (!file.open) return new Response('{}', { status: 401 });

		if (init?.method === 'POST') file.settings = JSON.parse(init.body as string);

		return Response.json({ path: '/ui.json', settings: file.settings, writable: true });
	});

	return file;
}

describe('settings in ui.json', () => {
	beforeEach(() => {
		localStorage.removeItem(CONFIG_LOCALSTORAGE_KEY);
		settingsStore.filePath = null;
		settingsStore.initialize();
	});

	afterEach(() => {
		settingsStore.filePath = null;
		vi.unstubAllGlobals();
	});

	it('reads the file once the API key is accepted, and keeps what it holds', async () => {
		const file = serveFile({ open: false, settings: { theme: 'dark' } });

		await settingsStore.syncWithFile();
		expect(settingsStore.filePath).toBeNull();

		settingsStore.updateConfig('apiKey', 'sk-good');
		file.open = true;
		await settingsStore.syncWithFile();

		expect(settingsStore.config.theme).toBe('dark');
		expect(settingsStore.config.apiKey).toBe('sk-good');
		expect(file.settings).toEqual({ theme: 'dark' });
	});

	it('leaves the settings with a default per browser out of the file', async () => {
		const file = serveFile({ open: true, settings: null });

		settingsStore.config.sendOnEnter = false;
		settingsStore.config.enableMcp = true;
		settingsStore.config.theme = 'dark';
		await settingsStore.syncWithFile();

		expect(file.settings).toEqual({ theme: 'dark' });
	});

	it('does not take them from the file either', async () => {
		serveFile({ open: true, settings: { enableMcp: false, sendOnEnter: false, theme: 'dark' } });

		settingsStore.config.sendOnEnter = true;
		settingsStore.config.enableMcp = true;
		await settingsStore.syncWithFile();

		expect(settingsStore.config).toMatchObject({
			enableMcp: true,
			sendOnEnter: true,
			theme: 'dark'
		});
	});

	it("keeps the file's settings when the admin defaults of /props come after it", async () => {
		serveFile({ open: true, settings: { theme: 'light' } });
		Object.defineProperty(serverStore, 'props', {
			configurable: true,
			get: () => ({
				default_generation_settings: { params: {} },
				ui_settings: { showMessageStats: false, theme: 'dark' }
			})
		});

		await settingsStore.syncWithFile();
		const stats = settingsStore.config.showMessageStats;

		settingsStore.syncWithServerDefaults();

		expect(settingsStore.config.theme).toBe('light');
		expect(settingsStore.config.showMessageStats).toBe(stats);
	});
});
