import { SETTING_CONFIG_INFO } from '#lib/constants/index.ts';
import { SettingsFieldType } from '#lib/enums/settings.enums.ts';
import { modelsStore, serverStore } from '#lib/stores/index.ts';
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

	return {
		/** The line under a field's label. */
		helpOf(field: Pick<SettingsFieldConfig, 'key' | 'help'>): string | undefined {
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
		/** Read-only while the setting that overrides it is on, e.g. tags under raw model names. */
		isLocked(field: Pick<SettingsFieldConfig, 'key' | 'lockedBy'>): boolean {
			return Boolean(field.lockedBy && getConfig()[field.lockedBy]);
		},
		get serverDefaults() {
			return serverDefaults;
		}
	};
}
