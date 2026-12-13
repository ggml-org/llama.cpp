import { ATTACHMENT_MENU_TEXT, CLI_FLAGS, TOOL_SOURCE_ENVIRONMENT } from '#lib/constants/index.ts';
import { ToolEnvironment, ToolSource } from '#lib/enums/index.ts';
import type { ToolProviderEmptyHint } from '#lib/extensions/index.ts';
import { conversationsStore, toolsStore } from '#lib/stores/index.ts';
import type { ToolEntry, ToolGroup } from '#lib/types/index.ts';
import { SvelteSet } from 'svelte/reactivity';
import { toast } from 'svelte-sonner';

export interface ToolsPanelOffGroup {
	enable: () => Promise<void>;
	icon: string | null;
	key: string;
	label: string;
}

export interface UseToolsPanelReturn {
	readonly expandedGroups: SvelteSet<string>;
	readonly categoryGroups: ToolGroup[];
	readonly providerGroups: ToolGroup[];
	/** What each tool provider says while there is no tool to list. */
	readonly providerHints: ToolProviderEmptyHint[];
	readonly totalToolCount: number;
	/**
	 * Every tool a chat can have, the built-in ones and the MCP servers' included, and how many
	 * of them are on: what the Tools panel lists, counted for the row that opens it.
	 */
	readonly allToolCounts: { enabled: number; total: number };
	readonly noToolsInfoMessage: string | null;
	/** The tools of the machine llama-server runs on: the Computer group. */
	readonly computerGroup: ToolGroup | undefined;
	/** The MCP servers' groups: custom tools are listed only under Tools. */
	readonly otherGroups: ToolGroup[];
	/** MCP servers set up but switched off: listed with their switch off, turned on by `enable`. */
	readonly offGroups: ToolsPanelOffGroup[];
	isGroupChecked(group: ToolGroup): boolean;
	getEnabledToolCount(group: ToolGroup): number;
	getGroupCheckState(group: ToolGroup): { checked: boolean; indeterminate: boolean };
	getFavicon(group: ToolGroup): string | null;
	isGroupDisabled(group: ToolGroup): boolean;
	isToolEnabled(entry: ToolEntry): boolean;
	isToolParentDisabled(entry: ToolEntry): boolean;
	toggleTool(entry: ToolEntry): void;
	toggleGroupExpanded(key: string): void;
	/** Toggle all tools in a group by its stable key (avoids stale group object references). */
	toggleGroupByKey(key: string): void;
	handleOpen(): void;
}

/**
 * Shared reactive state and helpers for the tools panel UI.
 *
 * Used by both the desktop dropdown (`ChatFormActionAddMcpServersSubmenu`, `ChatFormActionAddToolsRow`)
 * and the mobile drawer (`ChatFormActionAddDrawer`) to avoid
 * duplicating group filtering, checked-state derivation, and favicon logic.
 *
 * All toggle state routes through `conversationsStore.preferences`: with an
 * active conversation it edits that conversation's tool policy, on the
 * new-chat screen it edits the global defaults seeded into new conversations.
 */
/** The groups a tools list shows: the tools that run in the browser are always on and not listed. */
function listedGroups(): ToolGroup[] {
	return toolsStore.toolGroups.filter((g) => g.source !== ToolSource.BROWSER || !!g.serverId);
}

/** Whether a group is the computer's own tools, which the Environment card lists, not the MCP servers. */
function isComputerGroup(group: ToolGroup): boolean {
	return !group.serverId && TOOL_SOURCE_ENVIRONMENT[group.source] === ToolEnvironment.COMPUTER;
}

/**
 * Whether the MCP servers card has a row: a server or tool group, on, or set up and switched
 * off. The same list `otherGroups` and `offGroups` make.
 */
export function hasToolsPanelServers(): boolean {
	return (
		listedGroups().some((group) => !!group.serverId) ||
		toolsStore.providers.some(
			(provider) => !!provider.enableGroup && (provider.offGroups?.() ?? []).length > 0
		)
	);
}

export function useToolsPanel(): UseToolsPanelReturn {
	const expandedGroups = new SvelteSet<string>();
	const groups = $derived(listedGroups());
	// groups without an id are 1:1 with tool categories; a provider's tools group by id
	const categoryGroups = $derived(groups.filter((g) => !g.serverId));
	const providerGroups = $derived(groups.filter((g) => !!g.serverId));
	const computerGroup = $derived(categoryGroups.find(isComputerGroup));
	// a provider switched off has nothing to point at: what sets it up is hidden
	const providerHints = $derived(
		toolsStore.enabledProviders.flatMap((provider) => provider.emptyHint?.() ?? [])
	);
	// groups a provider has set up but switched off, each with what turns it on
	const offGroups = $derived(
		toolsStore.providers.flatMap((provider) =>
			provider.enableGroup
				? (provider.offGroups?.() ?? []).map((group) => ({
						// a server that cannot be reached says so, as the MCP servers dialog does
						enable: () =>
							provider.enableGroup!(group.groupId).catch((error: unknown) => {
								toast.error(ATTACHMENT_MENU_TEXT.ENABLE_SERVER_FAILED(group.label, error));
							}),
						icon: provider.groupIcon?.(group.groupId) ?? null,
						key: `${provider.source}:${group.groupId}`,
						label: group.label
					}))
				: []
		)
	);
	const totalToolCount = $derived(groups.reduce((n, g) => n + g.tools.length, 0));
	const allToolCounts = $derived.by(() => {
		const all = toolsStore.toolGroups;

		return {
			enabled: all.reduce((n, group) => n + getEnabledToolCount(group), 0),
			total: all.reduce((n, group) => n + group.tools.length, 0)
		};
	});
	const noToolsInfoMessage = $derived.by(() => {
		if (toolsStore.loading) return null;

		if (groups.length > 0) return null;

		const message = [
			`To enable Server Tools you need to run llama-server with ${CLI_FLAGS.TOOLS} all or ${CLI_FLAGS.TOOLS} <name> flag.`,
			...providerHints.map((hint) => hint.sentence)
		].join(' ');

		// Tools endpoint unreachable (403) — server started without tools
		if (toolsStore.isToolsEndpointUnreachable) return message;

		// Other errors — return null so UI shows "Failed to load tools"
		if (toolsStore.error) return null;

		return message;
	});

	function isGroupChecked(group: ToolGroup): boolean {
		return conversationsStore.preferences.isGroupChecked(group);
	}

	function getEnabledToolCount(group: ToolGroup): number {
		return group.tools.filter((tool) => conversationsStore.preferences.isToolActive(tool)).length;
	}

	/**
	 * Group checkbox state: checked is the parent flag (category on, or the
	 * group key on for a group with an id); indeterminate marks the mixed case where
	 * the parent is on but nothing or only part of the group is enabled.
	 * isToolActive folds the parent gates into the count, so a disabled parent
	 * always yields plain unchecked.
	 */
	function getGroupCheckState(group: ToolGroup): { checked: boolean; indeterminate: boolean } {
		const checked = isGroupChecked(group);
		const enabledCount = getEnabledToolCount(group);
		const indeterminate =
			group.tools.length > 0 && (enabledCount === 0 ? checked : enabledCount < group.tools.length);

		return { checked, indeterminate };
	}

	function getFavicon(group: ToolGroup): string | null {
		return toolsStore.getGroupIcon(group);
	}

	function isGroupDisabled(group: ToolGroup): boolean {
		// a group with an id grays out while its whole category is off
		return !!group.serverId && !conversationsStore.preferences.isCategoryEnabled(group.source);
	}

	function isToolEnabled(entry: ToolEntry): boolean {
		return conversationsStore.preferences.isToolEnabled(entry.key);
	}

	function isToolParentDisabled(entry: ToolEntry): boolean {
		return conversationsStore.preferences.isToolParentDisabled(entry);
	}

	function toggleTool(entry: ToolEntry): void {
		void conversationsStore.preferences.toggleTool(entry.key);
	}

	function toggleGroupExpanded(key: string): void {
		if (expandedGroups.has(key)) {
			expandedGroups.delete(key);
		} else {
			expandedGroups.add(key);
		}
	}

	function toggleGroupByKey(key: string): void {
		// Find current group by key to get up-to-date tool references
		const group = groups.find((g) => g.key === key);

		if (!group) return;

		void conversationsStore.preferences.toggleGroup(group);
	}

	function handleOpen(): void {
		if (!toolsStore.hasServerTools && !toolsStore.loading) {
			toolsStore.fetchServerTools();
		}

		for (const provider of toolsStore.providers) void provider.refresh?.();
	}

	return {
		get allToolCounts() {
			return allToolCounts;
		},
		get categoryGroups() {
			return categoryGroups;
		},
		get computerGroup() {
			return computerGroup;
		},
		expandedGroups,
		getEnabledToolCount,
		getFavicon,
		getGroupCheckState,
		handleOpen,
		isGroupChecked,
		isGroupDisabled,
		isToolEnabled,
		isToolParentDisabled,
		get noToolsInfoMessage() {
			return noToolsInfoMessage;
		},
		get offGroups() {
			return offGroups;
		},
		get otherGroups() {
			return providerGroups;
		},
		get providerGroups() {
			return providerGroups;
		},
		get providerHints() {
			return providerHints;
		},
		toggleGroupByKey,
		toggleGroupExpanded,
		toggleTool,
		get totalToolCount() {
			return totalToolCount;
		}
	};
}
