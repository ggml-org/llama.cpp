// A chat-only build (VITE_PUBLIC_AGENTIC=false) offers no tools, no MCP and no
// agentic settings. A full build gives every chat the browser's tools, and the
// MCP servers' while Enable MCP is on; llama-server's own tools and the agent
// settings come only from a server that offers them. The flag is read when the
// constants load, so each case loads them fresh.

// loaded once up front, so the first case's fresh load is not the cold one
import '#lib/constants/index.ts';
import { afterEach, describe, expect, it, vi } from 'vitest';

async function loadConstants(agentic?: string) {
	vi.resetModules();

	if (agentic !== undefined) vi.stubEnv('VITE_PUBLIC_AGENTIC', agentic);

	return import('#lib/constants/index.ts');
}

afterEach(() => {
	vi.unstubAllEnvs();
	vi.resetModules();
});

describe('chat-only build', () => {
	it('is off unless the build sets the flag to false', async () => {
		expect((await loadConstants()).AGENTIC_ENABLED).toBe(true);
		expect((await loadConstants('true')).AGENTIC_ENABLED).toBe(true);
		expect((await loadConstants('false')).AGENTIC_ENABLED).toBe(false);
	});

	it('gives the tools store no tools', async () => {
		vi.resetModules();
		vi.stubEnv('VITE_PUBLIC_AGENTIC', 'false');

		const { agenticMode } = await import('#lib/stores/agentic-mode.svelte.ts');
		const { toolsStore } = await import('#lib/stores/tools.svelte.ts');

		// even for a server that offers its tools
		agenticMode.serverHasTools = true;

		expect(agenticMode.enabled).toBe(false);
		expect(toolsStore.isAvailable).toBe(false);
		expect(toolsStore.allTools).toEqual([]);
		expect(toolsStore.getEnabledToolsForLLM()).toEqual([]);
	});
});

describe('agentic mode', () => {
	it('is on only for a server that offers its tools or its proxy', async () => {
		vi.resetModules();

		const { agenticMode } = await import('#lib/stores/agentic-mode.svelte.ts');
		const { ToolSource } = await import('#lib/enums/index.ts');
		const { serverStore } = await import('#lib/stores/llama-server.svelte.ts');
		const { toolsStore } = await import('#lib/stores/tools.svelte.ts');

		expect(agenticMode.enabled).toBe(false);
		expect(toolsStore.allTools.every((tool) => tool.source === ToolSource.BROWSER)).toBe(true);

		agenticMode.serverHasTools = true;

		expect(agenticMode.enabled).toBe(true);
		expect(toolsStore.allTools.length).toBeGreaterThan(0);

		agenticMode.serverHasTools = false;
		serverStore.props = { cors_proxy_enabled: true } as typeof serverStore.props;

		expect(agenticMode.enabled).toBe(true);
	});

	it("gives a plain chat the browser's tools, with Enable MCP on or off", async () => {
		vi.resetModules();

		const { agenticMode } = await import('#lib/stores/agentic-mode.svelte.ts');
		const { SETTINGS_KEYS } = await import('#lib/constants/index.ts');
		const { ToolSource } = await import('#lib/enums/index.ts');
		const { settingsStore } = await import('#lib/stores/settings/index.svelte.ts');
		const { toolsStore } = await import('#lib/stores/tools.svelte.ts');

		for (const enableMcp of [true, false]) {
			settingsStore.config[SETTINGS_KEYS.ENABLE_MCP] = enableMcp;

			expect(agenticMode.enabled).toBe(false);
			expect(toolsStore.isAvailable).toBe(true);
			// no MCP server is saved: only the browser's tools
			expect(toolsStore.allTools.length).toBeGreaterThan(0);
			expect(toolsStore.allTools.every((tool) => tool.source === ToolSource.BROWSER)).toBe(true);
		}
	});

	it('is on with the browser tools alone for a server started with --ui-agent', async () => {
		vi.resetModules();

		const { agenticMode } = await import('#lib/stores/agentic-mode.svelte.ts');
		const { ToolSource } = await import('#lib/enums/index.ts');
		const { serverStore } = await import('#lib/stores/llama-server.svelte.ts');
		const { toolsStore } = await import('#lib/stores/tools.svelte.ts');

		serverStore.props = { ui_agent: true } as typeof serverStore.props;

		expect(agenticMode.enabled).toBe(true);
		expect(toolsStore.allTools.length).toBeGreaterThan(0);
		expect(toolsStore.allTools.every((tool) => tool.source === ToolSource.BROWSER)).toBe(true);
	});

	it('keeps the Agent settings for a server that runs agents, and Tools and Enable MCP for every chat', async () => {
		const c = await loadConstants();
		const slugs = (agent: boolean, tools: boolean) =>
			c.settingsAdvancedSections(agent, tools).map((section) => section.slug);
		const keys = (agent: boolean, tools: boolean) =>
			c
				.settingsAdvancedSections(agent, tools)
				.flatMap((section) => (section.fields ?? []).map((field) => field.key));
		const { AGENTIC, TOOLS } = c.SETTINGS_SECTION_SLUGS;

		expect(slugs(true, true)).toEqual(expect.arrayContaining([TOOLS, AGENTIC]));
		// a plain chat: the browser's tools, and no agent to set up
		expect(slugs(false, true)).toContain(TOOLS);
		expect(slugs(false, true)).not.toContain(AGENTIC);
		expect(keys(false, true)).not.toContain(c.SETTINGS_KEYS.AGENTIC_MAX_TURNS);
		expect(keys(false, true)).not.toContain(c.SETTINGS_KEYS.MENTION_SEARCH_MAX_DEPTH);
		expect(slugs(false, false)).not.toContain(TOOLS);

		expect(c.SETTINGS_FEATURE_FIELDS.map((field) => field.key)).toContain(
			c.SETTINGS_KEYS.ENABLE_MCP
		);

		expect(c.attachmentTooltipText(false)).not.toMatch(/tools|MCP/i);
		expect(c.attachmentTooltipText(true, false)).not.toMatch(/MCP/i);
	});

	it('leaves the Tools and Agent settings out of a chat-only build', async () => {
		const c = await loadConstants('false');
		const slugs = c.settingsAdvancedSections(true, true).map((section) => section.slug);

		expect(slugs).not.toContain(c.SETTINGS_SECTION_SLUGS.TOOLS);
		expect(slugs).not.toContain(c.SETTINGS_SECTION_SLUGS.AGENTIC);
	});
});
