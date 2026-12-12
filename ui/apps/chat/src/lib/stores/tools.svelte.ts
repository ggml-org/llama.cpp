/**
 * toolsStore - Tool registry and enablement
 *
 * Owns llama-server's tool listing (with working-directory resolution) and
 * per-tool enablement, and gathers the tools every provider of the `tools`
 * extension point offers into one tool set for the LLM and the tools UI.
 * Llama Chat's own tools come through that point too, so the store knows no
 * provider by name. Consumed by the agentic loop and the chat flows.
 */

import { AGENT_ENABLED } from '#lib/constants/app.constants.ts';
import {
	DISABLED_TOOL_CATEGORIES_LOCALSTORAGE_KEY,
	DISABLED_TOOL_KEYS_LOCALSTORAGE_KEY,
	HOME_TILDE,
	HTTP_STATUS,
	TOOL_GROUP_LABELS,
	UI_SETTINGS_BROWSER_TOOLS_KEY
} from '#lib/constants/index.ts';
import { BuiltInTool, GlobSearchType, ServerToolType, ToolSource } from '#lib/enums/index.ts';
import {
	extensions,
	type ToolGroupIdentityProps,
	type ToolProvider
} from '#lib/extensions/index.ts';
import { ToolsService } from '#lib/services/tools.service.ts';
import { agentMode } from '#lib/stores/agent-mode.svelte.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import type {
	OpenAIToolDefinition,
	ServerToolInfo,
	ToolEntry,
	ToolGroup
} from '#lib/types/index.ts';
import { ApiError } from '#lib/utils/index.ts';
import { browser } from '$app/env';
import type { Component } from 'svelte';
import { SvelteMap, SvelteSet } from 'svelte/reactivity';

/** Stable selection identity for a tool, shared by the disabled set and the permission store */

class ToolsStore {
	// default disabled tool categories, seeded into newly created conversations;
	// the per-conversation policy lives on the conversation row
	private _disabledToolCategories = $state(new SvelteSet<ToolSource>());
	// the user has switched a tool category, so the server's default no longer applies
	private categoriesChosen = false;
	private _disabledTools = $state(new SvelteSet<string>());
	private _error = $state<string | null>(null);
	private _loading = $state(false);
	private _serverHome = $state<string | null | undefined>(undefined);
	private _serverHomeRequest: Promise<string | null> | null = null;
	// every tool of the `/tools` listing, the ones an extension lists in place of the core included
	private _serverToolInfos = $state<ServerToolInfo[]>([]);
	private _serverTools = $state<OpenAIToolDefinition[]>([]);
	private _toolsEndpointUnreachable = $state(false);
	// server tools that resolve their paths against the working directory,
	// as declared by the server in its `/tools` listing
	private cwdAwareTools = $state(new SvelteSet<string>());

	get allToolDefinitions(): OpenAIToolDefinition[] {
		return this.allTools.map((t) => t.definition);
	}

	/** Canonical flat list of tool entries with source metadata and stable keys, deduped by key */
	get allTools(): ToolEntry[] {
		if (!agentMode.enabled) return [];

		const entries: ToolEntry[] = [];
		const seen = new SvelteSet<string>();
		const push = (entry: ToolEntry) => {
			if (seen.has(entry.key)) return;

			seen.add(entry.key);
			entries.push(entry);
		};

		for (const provider of this.enabledProviders) {
			for (const { definition, groupId, groupLabel } of provider.entries()) {
				const name = definition.function.name;

				push({
					definition,
					key: this.getToolKey(provider.source, name, groupId),
					serverId: groupId,
					serverName: groupLabel,
					source: provider.source
				});
			}
		}

		return entries;
	}

	get disabledToolCategories(): ReadonlySet<ToolSource> {
		return this._disabledToolCategories;
	}

	get disabledTools(): SvelteSet<string> {
		return this._disabledTools;
	}

	/** The providers switched on: the ones whose tools are offered. */
	get enabledProviders(): ToolProvider[] {
		return this.providers.filter((provider) => provider.enabled?.() ?? true);
	}

	get error(): string | null {
		return this._error;
	}

	/** Whether llama-server lists any tool, also one an extension lists in place of the core */
	get hasServerTools(): boolean {
		return this._serverTools.length > 0;
	}

	get isToolsEndpointUnreachable(): boolean {
		return this._toolsEndpointUnreachable;
	}

	get loading(): boolean {
		return this._loading;
	}

	/** The tool providers of the active extensions, Llama Chat's own first. */
	get providers(): ToolProvider[] {
		return extensions.contributions('tools');
	}

	get serverHome(): string | null {
		return this._serverHome ?? null;
	}

	/**
	 * The server tools the core lists and runs itself: every tool of the
	 * `/tools` listing but those of a type an active provider takes over.
	 */
	get serverTools(): OpenAIToolDefinition[] {
		const claimed = this.claimedServerToolNames();

		if (claimed.size === 0) return this._serverTools;

		return this._serverTools.filter((def) => !claimed.has(def.function.name));
	}

	/** Tools grouped by category for tree display, derived from the canonical entries */
	get toolGroups(): ToolGroup[] {
		const groups: ToolGroup[] = [];
		const byKey = new SvelteMap<string, ToolGroup>();

		for (const entry of this.allTools) {
			const groupKey = entry.serverId
				? this.getGroupKey(entry.source, entry.serverId)
				: entry.source;

			let group = byKey.get(groupKey);

			if (!group) {
				group = {
					key: groupKey,
					label: this.groupLabel(entry),
					serverId: entry.serverId,
					source: entry.source,
					tools: []
				};
				byKey.set(groupKey, group);
				groups.push(group);
			}

			group.tools.push(entry);
		}

		return groups;
	}

	/** Enable several tools or tool groups by key, in one write */
	enableTools(keys: string[]): void {
		for (const key of keys) this._disabledTools.delete(key);

		this.persistDisabledTools();
	}

	async fetchServerTools(): Promise<void> {
		if (!AGENT_ENABLED || this._loading) return;

		this._loading = true;
		this._error = null;
		this._toolsEndpointUnreachable = false;

		try {
			const toolInfos = await ToolsService.list();

			this._serverToolInfos = toolInfos;
			this._serverTools = toolInfos.map((info) => info.definition);
			agentMode.serverHasTools = toolInfos.length > 0;
			this.cwdAwareTools = new SvelteSet(
				toolInfos.filter((info) => info.uses_cwd).map((info) => info.tool)
			);
		} catch (err) {
			this._error = err instanceof Error ? err.message : String(err);

			// 403 from /tools means the server was started without --tools
			if (err instanceof ApiError && err.status === HTTP_STATUS.FORBIDDEN) {
				this._toolsEndpointUnreachable = true;
				console.info('[ToolsStore] Server tools are disabled on the server');
			} else {
				console.error('[ToolsStore] Failed to fetch server tools:', err);
			}
		} finally {
			this._loading = false;
			agentMode.serverToolsKnown = true;
		}
	}

	/**
	 * Enabled tool definitions for sending to the LLM. Callers pass an
	 * explicit policy (the active conversation's, resolved with global
	 * defaults when absent); without arguments the store defaults apply.
	 * The order is the providers'. The API identifies tools by name, so a
	 * name is sent at most once.
	 */
	getEnabledToolsForLLM(
		disabledTools: ReadonlySet<string> = this._disabledTools,
		disabledCategories: ReadonlySet<ToolSource> = this._disabledToolCategories
	): OpenAIToolDefinition[] {
		const enabledNames = new SvelteSet<string>();

		for (const entry of this.allTools) {
			if (this.isEntryEnabled(entry, disabledTools, disabledCategories)) {
				enabledNames.add(entry.definition.function.name);
			}
		}

		const result: OpenAIToolDefinition[] = [];
		const seen = new SvelteSet<string>();
		const take = (def: OpenAIToolDefinition) => {
			const name = def.function.name;

			if (!enabledNames.has(name) || seen.has(name)) return;

			seen.add(name);
			result.push(def);
		};

		for (const provider of this.enabledProviders) {
			for (const entry of provider.entries()) take(entry.definition);
		}

		return result;
	}

	/** Icon URL of a tool group, when its provider has one */
	getGroupIcon(group: ToolGroup): string | null {
		if (!group.serverId) return null;

		return this.providerFor(group.source)?.groupIcon?.(group.serverId) ?? null;
	}

	/** The component a provider draws a group's name with, null for the plain label */
	getGroupIdentity(group: ToolGroup): Component<ToolGroupIdentityProps> | null {
		if (!group.serverId) return null;

		return this.providerFor(group.source)?.groupIdentity ?? null;
	}

	/**
	 * Group-scoped tool key: disabling it disables all of that group's tools.
	 * The keys are persisted, so the format must not change.
	 */
	getGroupKey(source: ToolSource, groupId: string): string {
		return `${source}:${groupId}`;
	}

	/** Permission key for a tool name, identical to the selection key */
	getPermissionKey(toolName: string): string | null {
		return this.findEntryByName(toolName)?.key ?? null;
	}

	/** Icon URL for a call of a tool, from the first provider that has one for it */
	getToolIcon(toolName: string | undefined): string | null {
		if (!toolName) return null;

		for (const provider of this.providers) {
			const icon = provider.toolIcon?.(toolName);

			if (icon) return icon;
		}

		return null;
	}

	/**
	 * Stable selection identity of a tool: `<source>:<name>`, or
	 * `<source>-<groupId>:<name>` for a tool listed under a group. The keys
	 * are persisted, so the format must not change.
	 */
	getToolKey(source: ToolSource, name: string, groupId?: string): string {
		return groupId ? `${source}-${groupId}:${name}` : `${source}:${name}`;
	}

	/** Get the display label for the server that owns a given tool */
	getToolServerLabel(toolName: string): string {
		const entry = this.findEntryByName(toolName);

		if (!entry) return '';

		return entry.serverName || this.providerFor(entry.source)?.label || '';
	}

	/** Determine the source of a tool by its name */
	getToolSource(toolName: string): ToolSource | null {
		return this.findEntryByName(toolName)?.source ?? null;
	}

	/**
	 * Check if a working directory is worth setting: at least one server tool
	 * that reads it is both served and left enabled by the given policy
	 * (defaults to the global defaults).
	 */
	hasEnabledCwdTools(
		disabledTools: ReadonlySet<string> = this._disabledTools,
		disabledCategories: ReadonlySet<ToolSource> = this._disabledToolCategories
	): boolean {
		if (disabledCategories.has(ToolSource.SERVER)) return false;

		return this.serverTools.some((def) => {
			const name = def.function.name;

			return (
				this.cwdAwareTools.has(name) && !disabledTools.has(this.getToolKey(ToolSource.SERVER, name))
			);
		});
	}

	hasServerTool(name: BuiltInTool): boolean {
		return this.serverTools.some((def) => def.function.name === name);
	}

	/** Whether llama-server lists tools of one `/tools` type, e.g. those of MCP servers it runs */
	hasServerToolsOfType(type: ServerToolType): boolean {
		return this._serverToolInfos.some((info) => info.type === type);
	}

	/**
	 * Load persisted disabled tools and fetch the builtin tool list.
	 * Called by initStores() after migrations have run.
	 */
	initialize(): void {
		// browser-only init: skip on SSR to avoid localStorage/fetch side effects
		if (!browser) return;

		try {
			const stored = localStorage.getItem(DISABLED_TOOL_KEYS_LOCALSTORAGE_KEY);

			if (stored) {
				const parsed = JSON.parse(stored);

				if (Array.isArray(parsed)) {
					for (const key of parsed) {
						if (typeof key === 'string') this._disabledTools.add(key);
					}
				}
			}
		} catch (err) {
			console.error('[ToolsStore] Failed to load disabled tools from localStorage:', err);
		}

		try {
			const stored = localStorage.getItem(DISABLED_TOOL_CATEGORIES_LOCALSTORAGE_KEY);

			// nothing chosen yet: every place starts on. The computer's tools are there only when
			// llama-server runs with --agent, which is the one switch for them
			if (stored) {
				this.categoriesChosen = true;

				const parsed = JSON.parse(stored);

				if (Array.isArray(parsed)) {
					for (const key of parsed) {
						if (Object.values(ToolSource).includes(key)) {
							this._disabledToolCategories.add(key as ToolSource);
						}
					}
				}
			}
		} catch (err) {
			console.error('[ToolsStore] Failed to load disabled tool categories from localStorage:', err);
		}

		this.fetchServerTools();
	}

	/** Start the browser's tools off when the server's `--ui-config` says so and the user has not switched them. */
	applyServerDefaults(): void {
		if (this.categoriesChosen) return;

		// kept in memory only, so a later change of the server's default reaches the user
		if (serverStore.uiSettings?.[UI_SETTINGS_BROWSER_TOOLS_KEY] === false) {
			this._disabledToolCategories.add(ToolSource.BROWSER);
		}
	}

	isCategoryEnabled(source: ToolSource): boolean {
		return !this._disabledToolCategories.has(source);
	}

	isEntryEnabled(
		entry: ToolEntry,
		disabledTools: ReadonlySet<string>,
		disabledCategories: ReadonlySet<ToolSource>
	): boolean {
		if (disabledCategories.has(entry.source)) return false;

		if (disabledTools.has(entry.key)) return false;

		if (entry.serverId) {
			return !disabledTools.has(this.getGroupKey(entry.source, entry.serverId));
		}

		return true;
	}

	/** Whether a source's provider is there and switched on, e.g. MCP under Enable MCP. */
	isSourceEnabled(source: ToolSource): boolean {
		return this.enabledProviders.some((provider) => provider.source === source);
	}

	isToolEnabled(key: string): boolean {
		return !this._disabledTools.has(key);
	}

	/** The provider of a source, the one that lists and runs its tools */
	providerFor(source: ToolSource): ToolProvider | undefined {
		return this.providers.find((provider) => provider.source === source);
	}

	/**
	 * Absolute home directory on the server, resolved once per session via
	 * file_glob_search's `base` field (the server expands `~`). Anchors the
	 * directory picker's search scope and the `~` abbreviation of cwd
	 * displays. Returns null when tools are unavailable.
	 */
	resolveServerHome(): Promise<string | null> {
		if (this._serverHome !== undefined) return Promise.resolve(this._serverHome);

		// without the server's tools there is none to ask
		if (!agentMode.fromServer) return Promise.resolve(null);

		// callers at the same time (a send, the pickers) share one request
		this._serverHomeRequest ??= this.requestServerHome().finally(() => {
			this._serverHomeRequest = null;
		});

		return this._serverHomeRequest;
	}

	/** llama-server's tools of one `/tools` type, for the provider that takes them over */
	serverToolsOfType(type: ServerToolType): ServerToolInfo[] {
		return this._serverToolInfos.filter((info) => info.type === type);
	}

	setCategoryEnabled(source: ToolSource, enabled: boolean): void {
		if (enabled) {
			this._disabledToolCategories.delete(source);
		} else {
			this._disabledToolCategories.add(source);
		}

		this.categoriesChosen = true;
		this.persistDisabledToolCategories();
	}

	setToolEnabled(key: string, enabled: boolean): void {
		if (enabled) {
			this._disabledTools.delete(key);
		} else {
			this._disabledTools.add(key);
		}

		this.persistDisabledTools();
	}

	toggleCategory(source: ToolSource): void {
		this.setCategoryEnabled(source, !this.isCategoryEnabled(source));
	}

	toggleTool(key: string): void {
		this.setToolEnabled(key, !this.isToolEnabled(key));
	}

	/** Names of the server tools an active provider lists and runs in place of the core */
	private claimedServerToolNames(): ReadonlySet<string> {
		const types = new SvelteSet<ServerToolType>();

		for (const provider of this.providers) {
			if (provider.serverToolType) types.add(provider.serverToolType);
		}

		const names = new SvelteSet<string>();

		if (types.size === 0) return names;

		for (const info of this._serverToolInfos) {
			if (types.has(info.type)) names.add(info.tool);
		}

		return names;
	}

	/** First canonical entry matching a tool name, runtime tool calls resolve by name */
	private findEntryByName(toolName: string): ToolEntry | null {
		for (const entry of this.allTools) {
			if (entry.definition.function.name === toolName) return entry;
		}

		return null;
	}

	private groupLabel(entry: ToolEntry): string {
		if (entry.serverId) return entry.serverName ?? '';

		switch (entry.source) {
			case ToolSource.CUSTOM:
				return TOOL_GROUP_LABELS[ToolSource.CUSTOM];
			case ToolSource.BROWSER:
				return TOOL_GROUP_LABELS[ToolSource.BROWSER];
			default:
				return TOOL_GROUP_LABELS[ToolSource.SERVER];
		}
	}

	private persistDisabledToolCategories(): void {
		try {
			localStorage.setItem(
				DISABLED_TOOL_CATEGORIES_LOCALSTORAGE_KEY,
				JSON.stringify([...this._disabledToolCategories])
			);
		} catch {
			// ignore storage errors
		}
	}

	private persistDisabledTools(): void {
		try {
			localStorage.setItem(
				DISABLED_TOOL_KEYS_LOCALSTORAGE_KEY,
				JSON.stringify([...this._disabledTools])
			);
		} catch {
			// ignore storage errors
		}
	}

	private async requestServerHome(): Promise<string | null> {
		try {
			const res = await ToolsService.executeToolRaw(BuiltInTool.SERVER_FILE_GLOB_SEARCH, {
				limit: 1,
				max_depth: 1,
				path: HOME_TILDE,
				type: GlobSearchType.DIR
			});

			this._serverHome = typeof res.base === 'string' ? res.base : null;
		} catch {
			// searches still work via a literal `~`, only `~` abbreviation degrades. Left
			// unresolved, so the next caller asks again instead of keeping the failure
			return null;
		}

		return this._serverHome;
	}
}

export const toolsStore = new ToolsStore();
