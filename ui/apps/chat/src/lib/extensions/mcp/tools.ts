/**
 * MCP's side of the `tools` and `flow` extension points: the tools of the MCP
 * servers the browser connects to, listed and run through mcpStore, the tools
 * of the MCP servers llama-server runs (see `llama-server.ts`), and the hold
 * an agentic flow takes on the connections.
 */

import { JsonSchemaType, ServerToolType, ToolCallType, ToolSource } from '#lib/enums/index.ts';
import McpToolGroupIdentity from '#lib/extensions/mcp/components/contributions/McpToolGroupIdentity.svelte';
import { HealthCheckStatus } from '#lib/extensions/mcp/enums.ts';
import {
	executeLlamaServerMcpTool,
	isLlamaServerMcpTool,
	llamaServerMcpServers
} from '#lib/extensions/mcp/llama-server.ts';
import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
import type { FlowHook, ToolProvider, ToolProviderEntry } from '#lib/extensions/points/tools.ts';
import type { ExtensionContext } from '#lib/extensions/types.ts';
// direct imports of the stores, not via the barrel, to avoid circular deps
import { conversationsStore } from '#lib/stores/conversations/index.svelte.ts';
import { toolsStore } from '#lib/stores/tools.svelte.ts';

function inferTypeFromDefault(value: unknown): string | undefined {
	if (typeof value === 'string') return 'string';

	if (typeof value === 'boolean') return 'boolean';

	if (typeof value === 'number') return Number.isInteger(value) ? 'integer' : 'number';

	if (Array.isArray(value)) return 'array';

	if (value !== null && typeof value === 'object') return 'object';

	return undefined;
}

/**
 * Recursively normalize a JSON Schema object: infers `type` from `default`
 * for properties / items that omit it, and descends into nested `properties`
 * and `items`. Returns a new object -- does not mutate the input.
 */
function normalizeJsonSchema(schema: Record<string, unknown>): Record<string, unknown> {
	if (!schema || typeof schema !== 'object') return schema;

	const normalized: Record<string, unknown> = { ...schema };

	if (normalized.properties && typeof normalized.properties === 'object') {
		const props = normalized.properties as Record<string, Record<string, unknown>>;
		const normalizedProps: Record<string, Record<string, unknown>> = {};

		for (const [key, prop] of Object.entries(props)) {
			if (!prop || typeof prop !== 'object') {
				normalizedProps[key] = prop;

				continue;
			}

			const normalizedProp: Record<string, unknown> = { ...prop };

			if (!normalizedProp.type && normalizedProp.default !== undefined) {
				const inferred = inferTypeFromDefault(normalizedProp.default);

				if (inferred) normalizedProp.type = inferred;
			}

			if (normalizedProp.properties) {
				Object.assign(normalizedProp, normalizeJsonSchema(normalizedProp));
			}

			if (normalizedProp.items && typeof normalizedProp.items === 'object') {
				normalizedProp.items = normalizeJsonSchema(normalizedProp.items as Record<string, unknown>);
			}

			normalizedProps[key] = normalizedProp;
		}
		normalized.properties = normalizedProps;
	}

	return normalized;
}

/** Get MCP tools from health check data, used for servers not connected yet */
function getToolsFromHealthChecks(): {
	serverId: string;
	serverName: string;
	tools: { name: string; description?: string }[];
}[] {
	const result: ReturnType<typeof getToolsFromHealthChecks> = [];

	for (const server of mcpStore.getServers()) {
		if (!server.enabled) continue;

		const health = mcpStore.getHealthCheckState(server.id);

		if (health.status === HealthCheckStatus.SUCCESS && health.tools.length > 0) {
			result.push({
				serverId: server.id,
				serverName: mcpStore.getServerLabel(server),
				tools: health.tools
			});
		}
	}

	return result;
}

/**
 * The tools of the servers the browser connects to, normalized: from their
 * connections, or from the health checks while none is connected yet, then
 * the tools of the MCP servers llama-server runs.
 */
function listTools(): ToolProviderEntry[] {
	// with Enable MCP off, no server's tools count, not even those a health check listed
	if (!mcpStore.isFeatureEnabled) return [];

	const out: ToolProviderEntry[] = [];
	const connections = mcpStore.getConnections();
	// a connection can outlive its MCP server for a moment (removed or switched off, closing):
	// only the saved MCP servers that are on list tools, so every view follows at once
	const enabledIds = new Set(
		mcpStore
			.getServers()
			.filter((server) => server.enabled)
			.map((server) => server.id)
	);

	for (const [serverId, connection] of connections) {
		if (!enabledIds.has(serverId)) continue;

		const groupLabel = mcpStore.getServerDisplayName(serverId);

		for (const tool of connection.tools) {
			const rawSchema = (tool.inputSchema as Record<string, unknown>) ?? {
				properties: {},
				required: [],
				type: JsonSchemaType.OBJECT
			};

			out.push({
				definition: {
					function: {
						description: tool.description,
						name: tool.name,
						parameters: normalizeJsonSchema(rawSchema)
					},
					type: ToolCallType.FUNCTION
				},
				groupId: serverId,
				groupLabel
			});
		}
	}

	// only while no server is connected: beside connected ones, a server that did not connect
	// would offer the model tools without their schemas, which it could not run
	for (const { serverId, serverName, tools } of connections.size === 0
		? getToolsFromHealthChecks()
		: []) {
		for (const tool of tools) {
			out.push({
				definition: {
					function: {
						description: tool.description,
						name: tool.name,
						parameters: { properties: {}, required: [], type: JsonSchemaType.OBJECT }
					},
					type: ToolCallType.FUNCTION
				},
				groupId: serverId,
				groupLabel: serverName
			});
		}
	}

	for (const server of llamaServerMcpServers()) {
		for (const tool of server.tools) {
			out.push({ definition: tool.definition, groupId: server.groupId, groupLabel: server.name });
		}
	}

	return out;
}

/**
 * MCP servers usable under the effective policy: globally enabled, url set,
 * MCP category on and the server-scoped key not disabled.
 */
export function policyEnabledServerIds(): string[] {
	const preferences = conversationsStore.preferences;

	if (!mcpStore.isFeatureEnabled || !preferences.isCategoryEnabled(ToolSource.MCP)) return [];

	return mcpStore
		.getServers()
		.filter(
			(server) => server.enabled && server.url.trim() && preferences.isServerToolsEnabled(server.id)
		)
		.map((server) => server.id);
}

/** Enable all tools belonging to a specific MCP server */
export function enableAllToolsForServer(serverId: string): void {
	const connection = mcpStore.getConnections().get(serverId);

	if (!connection) return;

	// the server-scoped group key disables every tool regardless of per-tool keys
	toolsStore.enableTools([
		toolsStore.getGroupKey(ToolSource.MCP, serverId),
		...connection.tools.map((tool) => toolsStore.getToolKey(ToolSource.MCP, tool.name, serverId))
	]);
}

/** What the MCP servers' tools are called. */
const MCP_TOOLS_LABEL = 'MCP Tools';
const toolProvider: ToolProvider = {
	// none added, none switched on, or the ones on still without tools (connecting, failed, or
	// offering none)
	emptyHint: () => ({
		action:
			mcpStore.getServers().length === 0
				? 'Add an MCP server to access'
				: mcpStore.hasEnabledServers()
					? 'Your MCP servers are on but have no'
					: 'Enable an MCP server to access',
		sentence: 'To see MCP tools, add or enable an MCP server.',
		toolsLabel: MCP_TOOLS_LABEL
	}),
	enabled: () => mcpStore.isFeatureEnabled,
	async enableGroup(serverId) {
		const server = mcpStore.getServerById(serverId);

		if (!server) return;

		mcpStore.updateServer(serverId, { enabled: true });
		// connect now, so the tools are on offer right away
		await mcpStore.runHealthCheck({ ...server, enabled: true }, true);
		enableAllToolsForServer(serverId);
	},
	entries: listTools,
	async execute(call, { signal }) {
		// a name both offer is the browser server's, its tool is the one listed first, unless
		// that server is switched off: then the tool the model was given is llama-server's
		const browserServerId = mcpStore.getToolServer(call.name);
		const runsInBrowser =
			browserServerId !== undefined && policyEnabledServerIds().includes(browserServerId);

		if (!runsInBrowser && isLlamaServerMcpTool(call.name)) {
			return executeLlamaServerMcpTool(call.name, call.arguments, signal);
		}

		const result = await mcpStore.executeTool(
			{ function: { arguments: call.arguments, name: call.name }, id: call.id },
			signal
		);

		// a result the server marks as an error still goes to the model as a normal result
		return { content: result.content, isError: false };
	},
	groupIcon: (serverId) => mcpStore.getServerFavicon(serverId),
	groupIdentity: McpToolGroupIdentity,
	isConfigured: () => mcpStore.hasEnabledServers() || llamaServerMcpServers().length > 0,
	label: MCP_TOOLS_LABEL,
	offGroups: () =>
		mcpStore.isFeatureEnabled
			? mcpStore
					.getServers()
					.filter((server) => !server.enabled && server.url.trim())
					.map((server) => ({ groupId: server.id, label: mcpStore.getServerLabel(server) }))
			: [],
	/**
	 * Initialize every settings-enabled server. The tools store filters by the
	 * policy afterwards, so switching policies never re-initializes connections.
	 */
	async prepare() {
		if (policyEnabledServerIds().length === 0) return;

		const initialized = await mcpStore.ensureInitialized();

		if (!initialized) console.log('[MCP] Not initialized');
	},
	refresh: () => mcpStore.runHealthChecksForServers(mcpStore.getServers().filter((s) => s.enabled)),
	serverToolType: ServerToolType.MCP,
	source: ToolSource.MCP,
	toolIcon: (toolName) => mcpStore.getServerFaviconForTool(toolName)
};
/** Hold the connections for as long as a flow that can use them runs. */
const flowHook: FlowHook = () => {
	if (policyEnabledServerIds().length === 0) return;

	mcpStore.acquireConnection();

	return () => mcpStore.releaseConnection();
};

export function contributeTools(ctx: ExtensionContext): void {
	ctx.contribute('tools', toolProvider);
	ctx.contribute('flow', flowHook);
}
