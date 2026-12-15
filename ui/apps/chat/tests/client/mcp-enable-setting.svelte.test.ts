// Enable MCP is a real switch: while it is off, an added and enabled server is not usable.

import { SETTINGS_KEYS } from '#lib/constants/index.ts';
import { ToolSource } from '#lib/enums/index.ts';
import { BUILT_IN_EXTENSIONS } from '#lib/extensions/builtin.ts';
import { HealthCheckStatus } from '#lib/extensions/mcp/enums.ts';
import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
import { policyEnabledServerIds } from '#lib/extensions/mcp/tools.ts';
import type { HealthCheckState } from '#lib/extensions/mcp/types.ts';
import { extensions } from '#lib/extensions/registry.svelte.ts';
import { agentMode } from '#lib/stores/agent-mode.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import { toolsStore } from '#lib/stores/tools.svelte.ts';
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';

const HEALTH_CHECKED_TOOL = 'lookup';
const MCP_EXTENSION_ID = 'mcp';
const mcpToolNames = () =>
	toolsStore.allTools
		.filter((entry) => entry.source === ToolSource.MCP)
		.map((entry) => entry.definition.function.name);

describe('Enable MCP setting', () => {
	// the MCP tools come from the MCP extension's tool provider
	beforeAll(async () => {
		for (const manifest of BUILT_IN_EXTENSIONS) extensions.register(manifest);

		await extensions.activate(MCP_EXTENSION_ID);
	});

	afterEach(() => {
		settingsStore.updateConfig(SETTINGS_KEYS.ENABLE_MCP, false);
		settingsStore.updateConfig(SETTINGS_KEYS.MCP_SERVERS, '[]');
	});

	beforeEach(() => {
		settingsStore.updateConfig(SETTINGS_KEYS.MCP_SERVERS, '[]');
		settingsStore.updateConfig(SETTINGS_KEYS.ENABLE_MCP, false);
		mcpStore.addServer({ enabled: true, url: 'https://mcp.example.com/a' });
	});

	afterEach(() => {
		vi.restoreAllMocks();
	});

	it('keeps an enabled server out of use while it is off', () => {
		expect(mcpStore.isFeatureEnabled).toBe(false);
		expect(mcpStore.hasEnabledServers()).toBe(false);
		expect(mcpStore.hasAvailableServers()).toBe(false);
		expect(policyEnabledServerIds()).toEqual([]);
	});

	it('makes the server usable once it is on', () => {
		settingsStore.updateConfig(SETTINGS_KEYS.ENABLE_MCP, true);

		expect(mcpStore.hasEnabledServers()).toBe(true);
		expect(mcpStore.hasAvailableServers()).toBe(true);
		expect(policyEnabledServerIds()).toHaveLength(1);
	});

	it('needs no --agent: the switch alone turns MCP on, on a plain llama-server too', () => {
		agentMode.serverHasTools = false;
		settingsStore.updateConfig(SETTINGS_KEYS.ENABLE_MCP, true);

		expect(agentMode.fromServer).toBe(false);
		expect(mcpStore.isFeatureEnabled).toBe(true);
		expect(toolsStore.isSourceEnabled(ToolSource.MCP)).toBe(true);
	});

	it('keeps the server in the list either way, to manage it', () => {
		expect(mcpStore.getServers()).toHaveLength(1);
	});

	it("offers no server's tools while it is off, not even those a health check listed", () => {
		vi.spyOn(mcpStore, 'getHealthCheckState').mockReturnValue({
			status: HealthCheckStatus.SUCCESS,
			tools: [{ name: HEALTH_CHECKED_TOOL }]
		} as HealthCheckState);

		expect(mcpToolNames()).toEqual([]);

		settingsStore.updateConfig(SETTINGS_KEYS.ENABLE_MCP, true);

		expect(mcpToolNames()).toEqual([HEALTH_CHECKED_TOOL]);
	});
});
