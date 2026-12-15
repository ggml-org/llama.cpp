// A chat-only build (VITE_PUBLIC_AGENTIC=false) offers no tools, no MCP and no
// agentic settings. A full build gives the model the tools that run in the
// browser with Enable MCP on or for a server that offers its own tools, and
// shows tools and their settings only for such a server. The flag is read when the constants load, so each case loads
// them fresh.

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

// each case loads the modules again, which takes a while
describe('chat-only build', { timeout: 30_000 }, () => {
	it('is off unless the build sets the flag to false', async () => {
		const flag = async (agentic?: string) => {
			vi.resetModules();

			if (agentic !== undefined) vi.stubEnv('VITE_PUBLIC_AGENTIC', agentic);

			return (await import('#lib/constants/app.constants.ts')).AGENT_ENABLED;
		};

		expect(await flag()).toBe(true);
		expect(await flag('true')).toBe(true);
		expect(await flag('false')).toBe(false);
	});

	it('is composed without the MCP extension', async () => {
		vi.resetModules();

		const full = await import('#lib/extensions/builtin.ts');

		expect(full.BUILT_IN_EXTENSIONS.map((extension) => extension.id)).toContain('mcp');

		vi.resetModules();
		vi.stubEnv('VITE_PUBLIC_AGENTIC', 'false');

		const chatOnly = await import('#lib/extensions/builtin.ts');

		expect(chatOnly.BUILT_IN_EXTENSIONS).toEqual([]);
	});

	it('has MCP in a full build whatever the server offers', async () => {
		vi.resetModules();

		const { BUILT_IN_EXTENSIONS } = await import('#lib/extensions/builtin.ts');

		expect(BUILT_IN_EXTENSIONS.find((extension) => extension.id === 'mcp')).toBeDefined();
	});

	it('gives the tools store no tools', async () => {
		vi.resetModules();
		vi.stubEnv('VITE_PUBLIC_AGENTIC', 'false');

		const { agentMode } = await import('#lib/stores/agent-mode.svelte.ts');
		const { toolsStore } = await import('#lib/stores/tools.svelte.ts');
		// even for a server that offers its tools
		const { serverStore } = await import('#lib/stores/llama-server.svelte.ts');

		serverStore.props = { agent_enabled: true } as typeof serverStore.props;
		expect(agentMode.available).toBe(false);

		expect(agentMode.enabled).toBe(false);
		expect(toolsStore.allTools).toEqual([]);
		expect(toolsStore.getEnabledToolsForLLM()).toEqual([]);
	});
});

describe('agent mode', { timeout: 30_000 }, () => {
	it('gives the browser tools only with Enable MCP on or a server that offers its tools', async () => {
		vi.resetModules();

		const { agentMode } = await import('#lib/stores/agent-mode.svelte.ts');
		const { SETTINGS_KEYS } = await import('#lib/constants/index.ts');
		const { ToolSource } = await import('#lib/enums/index.ts');
		const { settingsStore } = await import('#lib/stores/settings/index.svelte.ts');
		const { toolsStore } = await import('#lib/stores/tools.svelte.ts');
		const { activateBuiltInTools } = await import('../helpers/built-in-tools');
		const hasBrowserTools = () =>
			toolsStore.allTools.some((tool) => tool.source === ToolSource.BROWSER);

		await activateBuiltInTools();

		expect(agentMode.enabled).toBe(true);
		expect(agentMode.fromServer).toBe(false);
		expect(settingsStore.config[SETTINGS_KEYS.ENABLE_MCP]).toBe(false);
		expect(hasBrowserTools()).toBe(false);

		settingsStore.config[SETTINGS_KEYS.ENABLE_MCP] = true;

		expect(hasBrowserTools()).toBe(true);

		settingsStore.config[SETTINGS_KEYS.ENABLE_MCP] = false;
		const { serverStore } = await import('#lib/stores/llama-server.svelte.ts');

		serverStore.props = { agent_enabled: true } as typeof serverStore.props;

		expect(hasBrowserTools()).toBe(true);
	});

	it('shows the tools only for a server that offers its tools or its proxy', async () => {
		vi.resetModules();

		const { agentMode } = await import('#lib/stores/agent-mode.svelte.ts');
		const { serverStore } = await import('#lib/stores/llama-server.svelte.ts');

		expect(agentMode.fromServer).toBe(false);

		serverStore.props = { agent_enabled: true } as typeof serverStore.props;

		expect(agentMode.fromServer).toBe(true);

		serverStore.props = { cors_proxy_enabled: true } as typeof serverStore.props;

		expect(agentMode.fromServer).toBe(true);
	});

	it('keeps the Agent settings for a server that runs agents, and leaves the tools to the panel', async () => {
		const c = await loadConstants();
		const slugs = (agent: boolean) =>
			c.settingsAdvancedSections(agent).map((section) => section.slug);
		const keys = (agent: boolean) =>
			c
				.settingsAdvancedSections(agent)
				.flatMap((section) => (section.fields ?? []).map((field) => field.key));
		const { AGENTIC, TOOLS } = c.SETTINGS_SECTION_SLUGS;

		// the tools have no settings section of their own: the tools panel beside the chat
		// form covers them in every chat, agent or not
		expect(slugs(true)).not.toContain(TOOLS);
		expect(slugs(false)).not.toContain(TOOLS);
		expect(slugs(true)).toContain(AGENTIC);
		// a plain chat has no agent to set up
		expect(slugs(false)).not.toContain(AGENTIC);
		expect(keys(false)).not.toContain(c.SETTINGS_KEYS.AGENTIC_MAX_TURNS);
		expect(keys(false)).not.toContain(c.SETTINGS_KEYS.MENTION_SEARCH_MAX_DEPTH);

		// MCP works in a plain chat too: its section, with its switch, is there for any server
		expect(slugs(false)).toContain(c.SETTINGS_SECTION_SLUGS.EXTENSIONS);
		expect(keys(false)).toContain(c.SETTINGS_KEYS.ENABLE_MCP);

		expect(c.attachmentTooltipText(false)).not.toMatch(/tools|MCP/i);
		expect(c.attachmentTooltipText(true, false)).not.toMatch(/MCP/i);
	});

	it('leaves the Agent and MCP settings out of a chat-only build', async () => {
		const c = await loadConstants('false');
		const sections = c.settingsAdvancedSections(true);
		const slugs = sections.map((section) => section.slug);
		const keys = sections.flatMap((section) => (section.fields ?? []).map((field) => field.key));

		expect(slugs).not.toContain(c.SETTINGS_SECTION_SLUGS.AGENTIC);
		expect(slugs).not.toContain(c.SETTINGS_SECTION_SLUGS.EXTENSIONS);
		expect(keys).not.toContain(c.SETTINGS_KEYS.ENABLE_MCP);
	});
});
