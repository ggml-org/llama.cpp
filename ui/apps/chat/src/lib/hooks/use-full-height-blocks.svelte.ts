import { SETTINGS_KEYS } from '#lib/constants/index.ts';
import { settingsStore } from '#lib/stores/index.ts';

/** Whether tool call, reasoning and code blocks wear their full height. */
export function useFullHeightBlocks() {
	const fullHeightBlocks = $derived(
		Boolean(settingsStore.config[SETTINGS_KEYS.FULL_HEIGHT_BLOCKS])
	);

	return {
		get fullHeightBlocks() {
			return fullHeightBlocks;
		}
	};
}
