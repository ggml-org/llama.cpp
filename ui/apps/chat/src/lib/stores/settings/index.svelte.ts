/**
 * settingsStore - Application configuration and theme management
 *
 * Owns generation parameters, UI preferences and theme, persisted to
 * localStorage with Svelte 5 runes. Applies the admin's server ui_settings
 * as defaults on first visit; sampling parameters sync with the server via
 * ParameterSyncService.
 *
 * Where llama-server keeps them, the settings also live in ~/.config/llama/ui.json, so every
 * browser that opens it starts with the same ones: the file is read when the app starts and
 * whenever its window gets focus, and written shortly after a setting changes. It holds the
 * settings that differ from their defaults, never the API key, the MCP servers or a setting
 * whose default depends on the browser.
 */

import {
	API_STORAGE_SETTINGS,
	SETTING_CONFIG_DEFAULT,
	SETTINGS_FILE_DEBOUNCE_MS,
	SETTINGS_KEYS
} from '#lib/constants/index.ts';
import { ColorMode } from '#lib/enums/index.ts';
import { ParameterSyncService } from '#lib/services/parameter-sync.service.ts';
import { SettingsService } from '#lib/services/settings.service.ts';
import { deviceStore } from '#lib/stores/device.svelte.ts';
// direct imports between stores, not via the barrel, to avoid circular deps
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import type { SettingsExportType } from '#lib/types/index.ts';
import {
	apiFetch,
	getConfigValue,
	normalizeFloatingPoint,
	parseMcpServerSettings,
	setConfigValue
} from '#lib/utils/index.ts';
import { browser } from '$app/env';
import { setMode } from 'mode-watcher';

/** What llama-server answers about ui.json: `settings` is null until the file exists */
interface SettingsFile {
	path?: string;
	settings?: Record<string, unknown> | null;
	writable: boolean;
}

/**
 * The settings that stay in each browser: the API key and the MCP servers' headers are secrets,
 * and loadConfig() picks the default of the other two for the browser it runs in
 */
const BROWSER_KEYS: readonly string[] = [
	SETTINGS_KEYS.API_KEY,
	SETTINGS_KEYS.ENABLE_MCP,
	SETTINGS_KEYS.MCP_SERVERS,
	SETTINGS_KEYS.SEND_ON_ENTER
];
/** The settings ui.json holds */
const FILE_KEYS = Object.keys(SETTING_CONFIG_DEFAULT).filter((key) => !BROWSER_KEYS.includes(key));

class SettingsStore {
	config = $state<SettingsConfigType>({ ...SETTING_CONFIG_DEFAULT });
	/** Where llama-server keeps the settings, null where they live in this browser only */
	filePath = $state<string | null>(null);
	isInitialized = $state(false);
	userOverrides = $state<Set<string>>(new Set());

	/** ui.json as last read or written: the settings this build doesn't know stay in it */
	private fileSettings: Record<string, unknown> = {};
	private fileTimer: ReturnType<typeof setTimeout> | undefined;
	private fileWrites = 0;
	/** The settings ui.json holds came from it, so the server's ui_settings defaults leave them alone */
	private isFileApplied = false;

	// True until a config exists in localStorage; gates the one-time
	// application of server ui_settings defaults for new users.
	private isFirstVisit = false;

	/**
	 * Whether the saved config differs from what "Reset to Default" would apply
	 */
	get hasCustomSettings(): boolean {
		const propsDefaults = this.getServerDefaults();

		for (const [key, value] of Object.entries(this.getResetValues())) {
			const current = getConfigValue(this.config, key);

			// sampling params reset to '' (server decides); an explicit value equal to the server default is not custom
			if (value === '' && propsDefaults[key] !== undefined) {
				if (
					current !== '' &&
					current !== undefined &&
					normalizeFloatingPoint(current) !== normalizeFloatingPoint(propsDefaults[key])
				) {
					return true;
				}

				continue;
			}

			if (current !== value) {
				return true;
			}
		}

		return false;
	}

	/** A change made here is still on its way to ui.json */
	private get isWritingFile(): boolean {
		return this.fileTimer !== undefined || this.fileWrites > 0;
	}

	canSyncParameter(key: string): boolean {
		return ParameterSyncService.canSyncParameter(key);
	}

	/**
	 * Export all settings as a versioned JSON-compatible object.
	 * The export captures the full config (excluding sensitive values like API key)
	 * and user overrides. Sensitive fields are filtered out for security by default.
	 * @param includeSensitiveData - If true, include sensitive fields (apiKey, MCP server headers) in export
	 */
	exportSettings(includeSensitiveData: boolean = false): SettingsExportType {
		// Build config excluding sensitive data unless user opts in
		const configToExport: Record<string, string | number | boolean | undefined> =
			includeSensitiveData
				? { ...this.config }
				: Object.fromEntries(Object.entries(this.config).filter(([key]) => key !== 'apiKey'));

		// Handle MCP servers: exclude custom headers unless user opts in
		if ('mcpServers' in configToExport && !includeSensitiveData) {
			try {
				const mcpServers = JSON.parse(configToExport.mcpServers as string) as Array<
					Record<string, unknown>
				>;
				const safeServers = mcpServers.map((server) => {
					delete server.headers;

					return server;
				});

				configToExport.mcpServers = JSON.stringify(safeServers);
			} catch {
				// If parsing fails, just exclude the entire mcpServers field
				delete (configToExport as Record<string, unknown>).mcpServers;
			}
		}

		return {
			config: configToExport,
			timestamp: Date.now(),
			userOverrides: Array.from(this.userOverrides),
			version: 1
		};
	}

	/**
	 * Reset all parameters to their default values (from props)
	 * This is used by the "Reset to Default" functionality
	 * Prioritizes Server defaults from /props, falls back to UI defaults
	 */
	forceSyncWithServerDefaults(): void {
		for (const [key, value] of Object.entries(this.getResetValues())) {
			setConfigValue(this.config, key, value);

			if (key === SETTINGS_KEYS.THEME) {
				setMode(value as ColorMode);
			}

			this.userOverrides.delete(key);
		}

		for (const key of ParameterSyncService.getSyncableParameterKeys()) {
			this.userOverrides.delete(key);
		}

		this.saveConfig();
	}

	/**
	 * Get a specific configuration value
	 * @param key - The configuration key to get
	 * @returns The configuration value
	 */
	getConfig<K extends keyof SettingsConfigType>(key: K): SettingsConfigType[K] {
		return this.config[key];
	}

	/**
	 * Get parameter information including source for a specific parameter
	 */
	getParameterInfo(key: string) {
		const propsDefaults = this.getServerDefaults();
		const currentValue = getConfigValue(this.config, key);

		return ParameterSyncService.getParameterInfo(
			key,
			currentValue ?? '',
			propsDefaults,
			this.userOverrides
		);
	}

	/**
	 * Import settings from a previously exported object.
	 * Restores config (including theme) and user overrides.
	 * @param data - The exported settings object
	 */
	importSettings(data: SettingsExportType): void {
		if (!browser) return;

		if (!data || !data.config) {
			throw new Error('Invalid settings data: missing config');
		}

		// Restore config (theme is included in config)
		this.config = {
			...SETTING_CONFIG_DEFAULT,
			...data.config
		};

		// Restore user overrides (derived state — may be stale if server defaults differ)
		this.userOverrides = new Set(data.userOverrides ?? []);

		// Persist to localStorage
		this.saveConfig();

		// Apply theme for immediate visual feedback
		setMode(this.config[SETTINGS_KEYS.THEME] as ColorMode);

		console.log('Settings imported successfully');
	}

	/**
	 * Initialize the settings store by loading from localStorage.
	 * Called by hydrateStores() after migrations have run.
	 */
	initialize() {
		if (!browser) return;

		try {
			this.loadConfig();
			this.migrateLegacyTheme();
			// Apply the persisted theme from config on initial load
			setMode(this.config[SETTINGS_KEYS.THEME] as ColorMode);
			this.isInitialized = true;
		} catch (error) {
			console.error('Failed to initialize settings store:', error);
		}
	}

	/**
	 * Reset configuration to defaults
	 */
	resetConfig() {
		this.config = { ...SETTING_CONFIG_DEFAULT };

		this.saveConfig();
	}

	/**
	 * Reset a parameter to Server default (or UI default if no Server default)
	 */
	resetParameterToServerDefault(key: string): void {
		const serverDefaults = this.getServerDefaults();
		const uiSettings = serverStore.uiSettings;

		if (uiSettings && key in uiSettings) {
			// UI setting from admin config: write actual value
			setConfigValue(this.config, key, uiSettings[key]);
		} else if (serverDefaults[key] !== undefined) {
			// sampling param known by server: clear it, let server decide
			setConfigValue(this.config, key, '');
		} else if (key in SETTING_CONFIG_DEFAULT) {
			setConfigValue(this.config, key, getConfigValue(SETTING_CONFIG_DEFAULT, key));
		}

		this.userOverrides.delete(key);
		this.saveConfig();
	}

	/**
	 * Reset theme to default value.
	 * Theme is now stored inside the config object.
	 */
	resetTheme() {
		this.updateConfig(SETTINGS_KEYS.THEME, SETTING_CONFIG_DEFAULT[SETTINGS_KEYS.THEME]);

		setMode(SETTING_CONFIG_DEFAULT[SETTINGS_KEYS.THEME] as ColorMode);
	}

	/**
	 * Read llama-server's ui.json, where it keeps one, and keep the settings in step with it from
	 * then on. The first time, the file starts with this browser's settings. Call it again once an
	 * API key is accepted: without one, llama-server doesn't answer.
	 */
	async syncWithFile(): Promise<void> {
		if (!browser || this.filePath !== null) return;

		const file = await this.fetchFile();

		if (!file?.writable || !file.path || this.filePath !== null) return;

		this.filePath = file.path;
		window.addEventListener('focus', () => void this.pullFile());

		if (file.settings) {
			this.applyFileSettings(file.settings);
		} else {
			await this.writeFile();
		}
	}

	/**
	 * Initialize settings with props defaults when server properties are first loaded
	 * This sets up the default values from /props endpoint
	 */
	syncWithServerDefaults(): void {
		const propsDefaults = this.getServerDefaults();
		const uiSettings = serverStore.uiSettings;

		// a router main instance reports no sampling defaults, but its
		// ui_settings still need the first visit pass below
		if (Object.keys(propsDefaults).length === 0 && !(uiSettings && this.isFirstVisit)) return;

		const uiSettingsKeys = new Set(uiSettings ? Object.keys(uiSettings) : []);

		for (const [key, propsValue] of Object.entries(propsDefaults)) {
			const currentValue = getConfigValue(this.config, key);
			const normalizedCurrent = normalizeFloatingPoint(currentValue);
			const normalizedDefault = normalizeFloatingPoint(propsValue);

			// if user value matches server, it's not a real override
			if (normalizedCurrent === normalizedDefault) {
				this.userOverrides.delete(key);

				if (!uiSettingsKeys.has(key) && getConfigValue(SETTING_CONFIG_DEFAULT, key) === undefined) {
					setConfigValue(this.config, key, undefined);
				}
			}
		}

		// UI settings are the admin's defaults for new users: applied once on
		// the first visit, never on later loads, so the user's config can
		// diverge. "Reset to Default" is the explicit way back to the baseline.
		// A first visit config carries factory values only, so a key that
		// already diverges here was set by the user before the baseline could
		// be reached, through the API key splash, and stays theirs.
		if (uiSettings && this.isFirstVisit) {
			this.isFirstVisit = false;

			for (const [key, value] of Object.entries(uiSettings)) {
				if (value === undefined || this.userOverrides.has(key)) continue;

				if (this.isFileApplied && FILE_KEYS.includes(key)) continue;

				if (getConfigValue(this.config, key) !== getConfigValue(SETTING_CONFIG_DEFAULT, key)) {
					continue;
				}

				setConfigValue(this.config, key, value);

				// theme lives in mode-watcher, not just in config -> propagate
				if (key === SETTINGS_KEYS.THEME) {
					setMode(value as ColorMode);
				}
			}
		}

		this.saveConfig();
		console.log('User overrides after sync:', Array.from(this.userOverrides));
	}

	/**
	 * Update a specific configuration setting
	 * @param key - The configuration key to update
	 * @param value - The new value for the configuration key
	 */
	updateConfig<K extends keyof SettingsConfigType>(key: K, value: SettingsConfigType[K]): void {
		this.config[key] = value;

		if (ParameterSyncService.canSyncParameter(key as string)) {
			const propsDefaults = this.getServerDefaults();
			const propsDefault = propsDefaults[key as string];

			if (propsDefault !== undefined) {
				const normalizedValue = normalizeFloatingPoint(value);
				const normalizedDefault = normalizeFloatingPoint(propsDefault);

				if (normalizedValue === normalizedDefault) {
					this.userOverrides.delete(key as string);
				} else {
					this.userOverrides.add(key as string);
				}
			}
		}

		this.saveConfig();
	}

	/**
	 *
	 *
	 * Import / Export
	 *
	 *
	 */

	/**
	 * Update multiple configuration settings at once
	 * @param updates - Object containing the configuration updates
	 */
	updateMultipleConfig(updates: Partial<SettingsConfigType>) {
		Object.assign(this.config, updates);

		const propsDefaults = this.getServerDefaults();

		for (const [key, value] of Object.entries(updates)) {
			if (ParameterSyncService.canSyncParameter(key)) {
				const propsDefault = propsDefaults[key];

				if (propsDefault !== undefined) {
					const normalizedValue = normalizeFloatingPoint(value);
					const normalizedDefault = normalizeFloatingPoint(propsDefault);

					if (normalizedValue === normalizedDefault) {
						this.userOverrides.delete(key);
					} else {
						this.userOverrides.add(key);
					}
				}
			}
		}

		this.saveConfig();
	}

	/**
	 * Update the theme setting.
	 * @param newTheme - The new theme value
	 */
	updateTheme(newTheme: string) {
		this.updateConfig(SETTINGS_KEYS.THEME, newTheme);

		setMode(newTheme as ColorMode);
	}

	/**
	 *
	 *
	 * Utilities (private helpers)
	 *
	 *
	 */

	/** The file's settings in place of this browser's: a key the file doesn't hold is at its default */
	private applyFileSettings(settings: Record<string, unknown>) {
		this.fileSettings = settings;
		this.isFileApplied = true;

		for (const key of FILE_KEYS) {
			const inFile = key in settings;

			setConfigValue(
				this.config,
				key,
				inFile ? settings[key] : getConfigValue(SETTING_CONFIG_DEFAULT, key)
			);

			if (ParameterSyncService.canSyncParameter(key)) {
				if (inFile) this.userOverrides.add(key);
				else this.userOverrides.delete(key);
			}
		}

		setMode(this.config[SETTINGS_KEYS.THEME] as ColorMode);
		SettingsService.saveConfig(this.config, Array.from(this.userOverrides));
	}

	private async fetchFile(): Promise<SettingsFile | null> {
		try {
			return await apiFetch<SettingsFile>(API_STORAGE_SETTINGS);
		} catch {
			return null;
		}
	}

	/**
	 * Values applied by "Reset to Default": admin ui_settings first, then server
	 * defaults from /props for sampling params, then the factory defaults
	 */
	private getResetValues(): Record<string, unknown> {
		const propsDefaults = this.getServerDefaults();
		const uiSettings = serverStore.uiSettings;
		const values: Record<string, unknown> = {};

		for (const key of ParameterSyncService.getSyncableParameterKeys()) {
			if (uiSettings && key in uiSettings) {
				// UI setting from admin config: write actual value
				values[key] = uiSettings[key];
			} else if (propsDefaults[key] !== undefined) {
				// sampling param: clear it, let server decide
				values[key] = '';
			} else if (key in SETTING_CONFIG_DEFAULT) {
				values[key] = getConfigValue(SETTING_CONFIG_DEFAULT, key);
			}
		}

		// Non-syncable keys: reset is a full return to the instance state, the
		// admin baseline value when defined, the factory default otherwise.
		for (const key of Object.keys(SETTING_CONFIG_DEFAULT)) {
			if (ParameterSyncService.canSyncParameter(key)) {
				continue;
			}

			values[key] =
				uiSettings && key in uiSettings && uiSettings[key] !== undefined
					? uiSettings[key]
					: getConfigValue(SETTING_CONFIG_DEFAULT, key);
		}

		return values;
	}

	/**
	 * Helper method to get server defaults with null safety
	 * Centralizes the pattern of getting and extracting server defaults
	 */
	private getServerDefaults(): Record<string, string | number | boolean> {
		return ParameterSyncService.extractServerDefaults(serverStore.defaultParams);
	}

	/**
	 * Load configuration from localStorage via the persistence service.
	 * Returns default values for missing keys to prevent breaking changes.
	 */
	private loadConfig() {
		if (!browser) return;

		const {
			config: savedVal,
			isFirstVisit,
			userOverrides: savedOverrides
		} = SettingsService.loadConfig();

		// First visit: no stored config yet. Server ui_settings apply once in
		// this state, then the user's config diverges freely.
		this.isFirstVisit = isFirstVisit;

		// Merge with defaults to prevent breaking changes
		this.config = {
			...SETTING_CONFIG_DEFAULT,
			...savedVal
		};

		// Default sendOnEnter to false on mobile when the user has no saved preference
		if (!(SETTINGS_KEYS.SEND_ON_ENTER in savedVal)) {
			if (deviceStore.isMobile) {
				this.config[SETTINGS_KEYS.SEND_ON_ENTER] = false;
			}
		}

		// MCP is on by default for someone who already added a server, from before it had
		// its setting, so their servers keep working
		if (
			!(SETTINGS_KEYS.ENABLE_MCP in savedVal) &&
			parseMcpServerSettings(savedVal[SETTINGS_KEYS.MCP_SERVERS]).length > 0
		) {
			this.config[SETTINGS_KEYS.ENABLE_MCP] = true;
		}

		// Load user overrides
		this.userOverrides = new Set(savedOverrides);
	}

	/**
	 * Migrate the legacy un-namespaced "theme" localStorage key into config.
	 * Previously theme was stored separately in localStorage("theme") — now it lives
	 * inside the config object alongside all other settings.
	 * After migration the legacy key is removed.
	 */
	private migrateLegacyTheme() {
		if (!browser) return;

		const legacyTheme = SettingsService.migrateLegacyTheme();

		if (legacyTheme) {
			this.config[SETTINGS_KEYS.THEME] = legacyTheme;
			this.saveConfig();
			setMode(legacyTheme as ColorMode);
		}
	}

	/** What another browser saved, unless a change made here is still on its way up */
	private async pullFile() {
		if (this.isWritingFile) return;

		const file = await this.fetchFile();

		if (
			file?.settings &&
			!this.isWritingFile &&
			JSON.stringify(file.settings) !== JSON.stringify(this.fileSettings)
		) {
			this.applyFileSettings(file.settings);
		}
	}

	/**
	 * Save the current configuration to localStorage via the persistence service,
	 * and to llama-server's ui.json shortly after, where it keeps one.
	 */
	private saveConfig() {
		if (!browser) return;

		SettingsService.saveConfig(this.config, Array.from(this.userOverrides));

		if (this.filePath === null) return;

		clearTimeout(this.fileTimer);
		this.fileTimer = setTimeout(() => {
			this.fileTimer = undefined;
			void this.writeFile();
		}, SETTINGS_FILE_DEBOUNCE_MS);
	}

	private async writeFile() {
		const settings = { ...this.fileSettings };

		for (const key of FILE_KEYS) {
			const value = getConfigValue(this.config, key);

			if (value === undefined || value === getConfigValue(SETTING_CONFIG_DEFAULT, key)) {
				delete settings[key];
			} else {
				settings[key] = value;
			}
		}

		this.fileWrites++;

		try {
			const file = await apiFetch<SettingsFile>(API_STORAGE_SETTINGS, {
				body: JSON.stringify(settings),
				method: 'POST'
			});

			this.fileSettings = file.settings ?? settings;
		} catch (error) {
			// llama-server is away: the next change writes the file again
			console.warn('[settings] ui.json was not written:', error);
		} finally {
			this.fileWrites--;
		}
	}
}

export const settingsStore = new SettingsStore();
