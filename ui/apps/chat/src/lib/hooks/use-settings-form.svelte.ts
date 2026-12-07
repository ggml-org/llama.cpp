import { settingsSearchSections, type SettingsFieldGroup } from '#lib/constants/index.ts';
import { deviceStore, serverStore, toolsStore } from '#lib/stores/index.ts';
import { agenticMode } from '#lib/stores/agentic-mode.svelte.ts';
import { isSettingShownOn, searchSettingsSections } from '#lib/utils/index.ts';

/**
 * What the settings dialog and the phone's settings sheet share: the search over the sections, the
 * API key's visibility and the filter for fields of another kind of device. Saving differs (the
 * dialog buffers until Save, the sheet applies each change), so each keeps its own.
 *
 * @param mcpServersShown Whether the MCP servers section is on offer, read live.
 */
export function useSettingsForm(mcpServersShown: () => boolean) {
	let searchQuery = $state('');

	// the API key's field shows but for a server known to answer without one
	const apiKeyRequired = $derived(serverStore.asksForApiKey !== false);

	const searchResults = $derived(
		searchSettingsSections(
			settingsSearchSections({
				apiKeyRequired,
				chatsGetTools: toolsStore.isAvailable,
				mcpServersShown: mcpServersShown(),
				serverRunsAgents: agenticMode.enabled
			}),
			searchQuery,
			deviceStore.isMobile
		)
	);

	/** The group's fields that this kind of device shows. */
	function shownOnThisDevice(group: SettingsFieldGroup): SettingsFieldGroup {
		return {
			...group,
			fields: group.fields.filter((field) => isSettingShownOn(field, deviceStore.isMobile))
		};
	}

	return {
		get apiKeyRequired() {
			return apiKeyRequired;
		},
		get isSearching() {
			return searchQuery.trim() !== '';
		},
		get searchQuery() {
			return searchQuery;
		},
		set searchQuery(value: string) {
			searchQuery = value;
		},
		get searchResults() {
			return searchResults;
		},
		shownOnThisDevice
	};
}
