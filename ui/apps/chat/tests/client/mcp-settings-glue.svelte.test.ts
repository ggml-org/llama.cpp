// What the MCP extension gives Settings and startup: the MCP servers page in
// the MCP section, and the background health checks, which stop while Enable
// MCP is off.

import { SETTINGS_KEYS } from '#lib/constants/index.ts';
import type { ExtensionContext, SettingsAction } from '#lib/extensions/index.ts';
import { contributeSettings } from '#lib/extensions/mcp/settings.ts';
import { startHealthChecks } from '#lib/extensions/mcp/startup.svelte.ts';
import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import { flushSync } from 'svelte';
import { describe, expect, it, vi } from 'vitest';

function makeContext() {
	const contributions: { point: string; value: unknown }[] = [];
	const ctx: ExtensionContext = {
		contribute: (point, value) => void contributions.push({ point, value })
	};

	return { contributions, ctx };
}

function setServers(servers: { enabled: boolean; id: string; url: string }[]) {
	settingsStore.updateConfig(SETTINGS_KEYS.MCP_SERVERS, JSON.stringify(servers));
	flushSync();
}

describe('MCP settings glue', () => {
	it('contributes the MCP servers page to MCP', () => {
		const { contributions, ctx } = makeContext();

		contributeSettings(ctx);

		expect(contributions).toHaveLength(1);
		expect(contributions[0].point).toBe('settingsActions');

		const action = contributions[0].value as SettingsAction;

		expect(action).toMatchObject({ id: 'mcp-servers', title: 'MCP servers' });
		expect(action.icon).toBeDefined();
		expect(action.page).toBeDefined();
	});

	it('health-checks every server with a URL, again when the list changes, until stopped', () => {
		const original = settingsStore.config[SETTINGS_KEYS.MCP_SERVERS];
		const wasEnabled = settingsStore.config[SETTINGS_KEYS.ENABLE_MCP];
		const runHealthChecks = vi
			.spyOn(mcpStore, 'runHealthChecksForServers')
			.mockResolvedValue(undefined);

		let stop: (() => void) | undefined;

		try {
			settingsStore.updateConfig(SETTINGS_KEYS.ENABLE_MCP, true);
			setServers([
				{ enabled: true, id: 'on', url: 'http://localhost:9001/mcp' },
				{ enabled: false, id: 'off', url: 'http://localhost:9002/mcp' },
				{ enabled: true, id: 'blank', url: '  ' }
			]);
			runHealthChecks.mockClear();

			stop = startHealthChecks();
			flushSync();

			// disabled servers too, so their cards show health; none without a URL
			expect(runHealthChecks).toHaveBeenCalledTimes(1);
			expect(runHealthChecks.mock.calls[0][0].map((server) => server.id)).toEqual(['on', 'off']);
			expect(runHealthChecks.mock.calls[0][1]).toBe(true);

			setServers([{ enabled: true, id: 'new', url: 'http://localhost:9003/mcp' }]);

			expect(runHealthChecks).toHaveBeenCalledTimes(2);
			expect(runHealthChecks.mock.calls[1][0].map((server) => server.id)).toEqual(['new']);

			// nothing to check, nothing run
			setServers([]);

			expect(runHealthChecks).toHaveBeenCalledTimes(2);

			stop();
			stop = undefined;
			setServers([{ enabled: true, id: 'late', url: 'http://localhost:9004/mcp' }]);

			expect(runHealthChecks).toHaveBeenCalledTimes(2);
		} finally {
			stop?.();
			runHealthChecks.mockRestore();
			settingsStore.updateConfig(SETTINGS_KEYS.MCP_SERVERS, original);
			settingsStore.updateConfig(SETTINGS_KEYS.ENABLE_MCP, wasEnabled);
		}
	});

	it('checks no server and closes the connections while Enable MCP is off', () => {
		const original = settingsStore.config[SETTINGS_KEYS.MCP_SERVERS];
		const wasEnabled = settingsStore.config[SETTINGS_KEYS.ENABLE_MCP];
		const runHealthChecks = vi
			.spyOn(mcpStore, 'runHealthChecksForServers')
			.mockResolvedValue(undefined);
		const shutdown = vi.spyOn(mcpStore, 'shutdown').mockResolvedValue(undefined);

		let stop: (() => void) | undefined;

		try {
			settingsStore.updateConfig(SETTINGS_KEYS.ENABLE_MCP, false);
			setServers([{ enabled: true, id: 'on', url: 'http://localhost:9001/mcp' }]);
			runHealthChecks.mockClear();
			shutdown.mockClear();

			stop = startHealthChecks();
			flushSync();

			expect(runHealthChecks).not.toHaveBeenCalled();
			expect(shutdown).toHaveBeenCalled();

			settingsStore.updateConfig(SETTINGS_KEYS.ENABLE_MCP, true);
			flushSync();

			expect(runHealthChecks).toHaveBeenCalledTimes(1);
		} finally {
			stop?.();
			runHealthChecks.mockRestore();
			shutdown.mockRestore();
			settingsStore.updateConfig(SETTINGS_KEYS.MCP_SERVERS, original);
			settingsStore.updateConfig(SETTINGS_KEYS.ENABLE_MCP, wasEnabled);
		}
	});
});
