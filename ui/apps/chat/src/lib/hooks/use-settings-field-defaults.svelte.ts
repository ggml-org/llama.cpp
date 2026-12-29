import {
	ENABLE_MCP_SERVER_RUNS_NOTE,
	SETTING_CONFIG_INFO,
	SETTINGS_KEYS
} from '#lib/constants/index.ts';
import { ServerToolType } from '#lib/enums/index.ts';
import { SettingsFieldType } from '#lib/enums/settings.enums.ts';
import { modelsStore, serverStore, toolsStore } from '#lib/stores/index.ts';
import { normalizeFloatingPoint } from '#lib/utils/precision.ts';

/**
 * What the settings fields share on a desktop and a phone: the server's defaults for the loaded
 * model, whether a value differs from them, and which fields another setting locks.
 */
export function useSettingsFieldDefaults(getConfig: () => SettingsConfigType) {
	const serverDefaults = $derived.by(() => {
		void modelsStore.props.cacheVersion;

		if (serverStore.isRouterMode) {
			const modelName = modelsStore.selectedModelName;

			if (modelName) {
				const modelProps = modelsStore.props.getModelProps(modelName);

				return (modelProps?.default_generation_settings?.params ?? {}) as Record<string, unknown>;
			}
		}

		return (serverStore.defaultParams ?? {}) as Record<string, unknown>;
	});

	/** On whatever is stored: Enable MCP while llama-server runs MCP servers of its own. */
	function isForcedOn(field: Pick<SettingsFieldConfig, 'key'>): boolean {
		return (
			field.key === SETTINGS_KEYS.ENABLE_MCP && toolsStore.hasServerToolsOfType(ServerToolType.MCP)
		);
	}

	return {
		/** The line under a field's label: why it is on, when it is held on. */
		helpOf(field: Pick<SettingsFieldConfig, 'key' | 'help'>): string | undefined {
			if (isForcedOn(field)) return ENABLE_MCP_SERVER_RUNS_NOTE;

			return field.help || SETTING_CONFIG_INFO[field.key] || undefined;
		},
		/** A value set apart from the server's default for the loaded model. */
		isCustom(field: Pick<SettingsFieldConfig, 'key' | 'type'>): boolean {
			const serverDefault = serverDefaults[field.key];
			const value = getConfig()[field.key];

			if (serverDefault == null || value === '' || value === undefined) return false;

			if (field.type === SettingsFieldType.SELECT) return value !== serverDefault;

			const numeric = parseFloat(String(value));

			return (
				(isNaN(numeric) ? String(value) : normalizeFloatingPoint(numeric)) !==
				normalizeFloatingPoint(serverDefault)
			);
		},
		isForcedOn,
		/** Read-only while the setting that overrides it is on, e.g. tags under raw model names. */
		isLocked(field: Pick<SettingsFieldConfig, 'key' | 'lockedBy'>): boolean {
			return isForcedOn(field) || Boolean(field.lockedBy && getConfig()[field.lockedBy]);
		},
		get serverDefaults() {
			return serverDefaults;
		}
	};
}
