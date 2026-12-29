import {
	BUILT_IN_TOOLS_GROUP_KEY,
	BUILT_IN_TOOLS_LABEL,
	SETTINGS_KEYS,
	TOOL_CALL_SHOWN_ARG_NONE,
	TOOL_ENVIRONMENT_UI,
	TOOL_GROUP_LABELS,
	TOOL_SETTINGS_TEXT,
	TOOL_SHOWN_ARG_PICK,
	TOOL_SOURCE_ENVIRONMENT
} from '#lib/constants/index.ts';
import type { ToolEnvironment } from '#lib/enums/index.ts';
import { conversationsStore, settingsStore, toolsStore } from '#lib/stores/index.ts';
import type { ToolEntry, ToolGroup } from '#lib/types/index.ts';
import { parseToolCallShownArgOverrides } from '#lib/utils/index.ts';

/** A group as the Tools settings list it: one or more groups of the tool policy shown as one. */
export interface ToolSettingsGroup {
	key: string;
	label: string;
	/** The policy groups it stands for: switching it switches each of them. */
	members: ToolGroup[];
	tools: ToolEntry[];
}

const ENVIRONMENT_ORDER = Object.keys(TOOL_ENVIRONMENT_UI) as ToolEnvironment[];

/** Where a built-in tool runs; undefined for an MCP server's tool or a custom one. */
export function toolEnvironment(entry: ToolEntry): ToolEnvironment | undefined {
	return entry.serverId ? undefined : TOOL_SOURCE_ENVIRONMENT[entry.source];
}

/**
 * State of the Tools settings, for the desktop's table and the phone sheet's pages: which argument
 * each tool's calls show, and what the tool switches apply to.
 */
export function useToolSettings() {
	const shownArgOverrides = $derived(
		parseToolCallShownArgOverrides(
			settingsStore.config[SETTINGS_KEYS.TOOL_CALL_SHOWN_ARG_OVERRIDES]
		)
	);
	const globalShownArg = $derived(
		String(settingsStore.config[SETTINGS_KEYS.TOOL_CALL_SHOWN_ARG] ?? '').trim()
	);
	const scopeNote = $derived(
		conversationsStore.activeConversation
			? TOOL_SETTINGS_TEXT.SCOPE_CONVERSATION
			: TOOL_SETTINGS_TEXT.SCOPE_NEW
	);
	// the tools Llama Chat comes with are one group, in the order of where they run; the policy
	// keeps a group per place, so that the + menu can switch the computer's tools alone
	const groups = $derived.by((): ToolSettingsGroup[] => {
		// one read: the store builds the groups anew each time
		const all = toolsStore.toolGroups;
		const builtIn = all
			.filter((group) => !group.serverId && TOOL_SOURCE_ENVIRONMENT[group.source])
			.sort(
				(a, b) =>
					ENVIRONMENT_ORDER.indexOf(TOOL_SOURCE_ENVIRONMENT[a.source]!) -
					ENVIRONMENT_ORDER.indexOf(TOOL_SOURCE_ENVIRONMENT[b.source]!)
			);
		const others = all.filter((group) => !builtIn.includes(group));

		return [
			...(builtIn.length > 0
				? [
						{
							key: BUILT_IN_TOOLS_GROUP_KEY,
							label: BUILT_IN_TOOLS_LABEL,
							members: builtIn,
							tools: builtIn.flatMap((group) => group.tools)
						}
					]
				: []),
			...others.map((group) => ({
				key: group.key,
				label: group.label,
				members: [group],
				tools: group.tools
			}))
		];
	});

	// on only while every group it stands for is: the Built-in tools read off while the Computer
	// is, so their switch turns it back on rather than off
	function isGroupChecked(group: ToolSettingsGroup): boolean {
		return group.members.every((member) => conversationsStore.preferences.isGroupChecked(member));
	}

	/**
	 * What holds a tool off, when a switch above its own does: its category (the Computer, the
	 * browser) or its MCP server. Undefined while nothing does.
	 */
	function blockedBy(entry: ToolEntry): string | undefined {
		const preferences = conversationsStore.preferences;

		if (!preferences.isToolParentDisabled(entry)) return undefined;

		const category = (TOOL_GROUP_LABELS as Partial<Record<string, string>>)[entry.source];

		if (!preferences.isCategoryEnabled(entry.source) && category) return category;

		return entry.serverName ?? category;
	}

	return {
		blockedBy,
		get groups() {
			return groups;
		},
		isGroupChecked,
		get scopeNote() {
			return scopeNote;
		},
		setShownArg(toolName: string, pick: string) {
			const next = { ...shownArgOverrides };

			if (pick === TOOL_SHOWN_ARG_PICK.DEFAULT) delete next[toolName];
			else next[toolName] = pick === TOOL_SHOWN_ARG_PICK.NONE ? TOOL_CALL_SHOWN_ARG_NONE : pick;

			settingsStore.updateConfig(SETTINGS_KEYS.TOOL_CALL_SHOWN_ARG_OVERRIDES, JSON.stringify(next));
		},
		shownArgLabel(pick: string): string {
			if (pick === TOOL_SHOWN_ARG_PICK.NONE) return TOOL_SETTINGS_TEXT.SHOWN_ARG_NONE;

			if (pick === TOOL_SHOWN_ARG_PICK.DEFAULT) {
				return globalShownArg
					? TOOL_SETTINGS_TEXT.SHOWN_ARG_DEFAULT_OF(globalShownArg)
					: TOOL_SETTINGS_TEXT.SHOWN_ARG_DEFAULT;
			}

			return pick;
		},
		/** A tool follows the global setting until it gets a pick of its own. */
		shownArgPick(toolName: string): string {
			const own = shownArgOverrides[toolName];

			if (own === undefined) return TOOL_SHOWN_ARG_PICK.DEFAULT;

			return own === TOOL_CALL_SHOWN_ARG_NONE ? TOOL_SHOWN_ARG_PICK.NONE : own;
		},
		/** Switch every policy group it stands for off, or all of them on when none is. */
		toggleGroup(group: ToolSettingsGroup) {
			const turnOn = !isGroupChecked(group);

			for (const member of group.members) {
				if (conversationsStore.preferences.isGroupChecked(member) !== turnOn) {
					void conversationsStore.preferences.toggleGroup(member);
				}
			}
		}
	};
}
