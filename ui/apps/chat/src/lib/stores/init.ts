// direct imports, not via the barrel, to avoid circular deps
import { agentMode } from './agent-mode.svelte';
import { agentPairing } from './agent-pairing.svelte';
import { conversationsStore } from './conversations/index.svelte';
import { groupsStore } from './groups.svelte';
import { serverStore } from './llama-server.svelte';
import { permissionsStore } from './permissions.svelte';
import { settingsStore } from './settings/index.svelte';
import { tabsStore } from './tabs.svelte';
import { toolsStore } from './tools.svelte';
import { versionStore } from './version.svelte';
import { BUILT_IN_EXTENSIONS } from '#lib/extensions/builtin.ts';
import { extensions } from '#lib/extensions/index.ts';
import { MigrationService } from '#lib/services/migration.service.ts';
import { validateApiKey } from '#lib/utils/api-key-validation.ts';
import { browser } from '$app/env';

let startup: Promise<void> | null = null;

/** Ask the browser not to evict conversations and settings under storage pressure, best effort. */
async function requestPersistentStorage(): Promise<void> {
	try {
		if (!navigator.storage?.persist || (await navigator.storage.persisted())) return;

		await navigator.storage.persist();
	} catch {
		// unsupported or denied, storage stays best-effort
	}
}

export function initStores(): Promise<void> {
	if (!browser) return Promise.resolve();

	startup ??= (async () => {
		await MigrationService.runAllMigrations({ settingsOnly: true });

		void requestPersistentStorage();

		settingsStore.initialize();
		// where llama-server keeps the settings in ui.json, they come from there
		void settingsStore.syncWithFile();

		if (agentMode.enabled) {
			if (agentPairing.hasCode) {
				localStorage.setItem(agentMode.key, 'server');
				await agentPairing.exchange();
			}

			await serverStore.fetch();
			agentMode.initialize();
		}

		if (!agentMode.server) await MigrationService.runAllMigrations();

		permissionsStore.initialize();
		toolsStore.initialize();

		// extensions start once the settings they read are in place, without holding
		// the app back: what they contribute shows up as it lands, and a flow waits for it
		for (const manifest of BUILT_IN_EXTENSIONS) extensions.register(manifest);

		void extensions.activateAll();

		void versionStore.initialize();

		if (!agentMode.server) void groupsStore.initialize();

		// the full conversation list loads in the background; once it is back,
		// prune persisted tabs against the conversations that still exist
		const ready = conversationsStore.initialize().then(() => {
			tabsStore.init(conversationsStore.conversations.map((c) => c.id));
		});

		if (agentMode.server) await ready;
	})();

	return startup;
}

/** Load shared by the app's pages: start the stores, then check the API key. */
export async function loadAppRoute(fetch: typeof globalThis.fetch): Promise<void> {
	// loads run before the root layout script, so the stored API key reaches
	// the probe only once the settings store has read localStorage
	await initStores();
	await validateApiKey(fetch);
}
