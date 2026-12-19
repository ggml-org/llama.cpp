import type { ChatMessagePromptProgress, ChatMessageTimings } from './chat';
import type { DatabaseMessageExtra } from './database';
import type { OpenAIToolDefinition } from './tools';
import type { Icon } from '@lucide/svelte';
import type { SETTING_CONFIG_DEFAULT, SETTINGS_SECTION_TITLES } from '#lib/constants/index.ts';
import type {
	ParameterSource,
	ReasoningEffort,
	SettingsFieldType,
	SettingsPlatform,
	StreamConnectionState,
	SyncableParameterType,
	ToolChoice
} from '#lib/enums/index.ts';
import type { Component } from 'svelte';

export type SettingsConfigValue = string | number | boolean | undefined;

/** Section title type derived from registry section titles. */
export type SettingsSectionTitle =
	(typeof SETTINGS_SECTION_TITLES)[keyof typeof SETTINGS_SECTION_TITLES];

/** Per-setting metadata — one entry per setting. */
export interface SettingsEntry {
	key: string;
	label: string;
	help: string;
	/** The longer explanation, in a tooltip beside the title, so `help` can stay one short line. */
	details?: string;
	defaultValue: SettingsConfigValue;
	/** Where the setting applies, and so where it is listed; every device when not set. */
	platform?: SettingsPlatform;
	type: SettingsFieldType;
	options?: Array<{ value: string; label: string; icon: Component }>;
	/** Options rendered for RADIO fields. Each entry maps a `value` (the radio's selected value) to the underlying config `key` whose boolean state mirrors it. */
	radioOptions?: Array<{ value: string; label: string; key: string; isExperimental?: boolean }>;
	isExperimental?: boolean;
	isPositiveInteger?: boolean;
	/** When true, the field is rendered as a password input (e.g. API key). */
	isPrivate?: boolean;
	/** When false, the setting is stored/synced but has no standalone field; it is rendered by a sibling control or a dedicated page. */
	standaloneField?: boolean;
	/** Shown without Advanced settings: one of the few a person changes. */
	isEssential?: boolean;
	placeholder?: string;
	min?: number;
	max?: number;
	dependsOn?: string;
	/** Another checkbox setting that, while on, makes this one read-only: it has no effect then. */
	lockedBy?: string;
	sync?: {
		serverKey: string;
		paramType: SyncableParameterType;
	};
}

/** A settings section with its icon, slug, title, and ordered settings. */
export interface SettingsSectionEntry {
	title: SettingsSectionTitle;
	slug: string;
	icon: Component;
	settings: SettingsEntry[];
}

export interface SettingsFieldConfig {
	key: string;
	label: string;
	type: SettingsFieldType;
	isExperimental?: boolean;
	isEssential?: boolean;
	isPositiveInteger?: boolean;
	isPrivate?: boolean;
	placeholder?: string;
	min?: number;
	max?: number;
	dependsOn?: string;
	/** Read-only while this other checkbox setting is on. */
	lockedBy?: string;
	platform?: SettingsPlatform;
	help?: string;
	/** The longer explanation, in a tooltip beside the title. */
	details?: string;
	options?: Array<{ value: string; label: string; icon?: typeof Icon }>;
	/** Options rendered for RADIO fields. Each entry maps a `value` (the radio's selected value) to the underlying config `key` whose boolean state mirrors it. */
	radioOptions?: Array<{ value: string; label: string; key: string; isExperimental?: boolean }>;
}

/** Where to open the settings: a section, and the setting in it to bring into view. */
export interface SettingsTarget {
	key?: string;
	slug: string;
}

/** Re-exported for backward compatibility. */
export interface SettingsSection {
	fields?: SettingsFieldConfig[];
	icon: Component;
	slug: string;
	title: SettingsSectionTitle;
}

export interface SettingsChatServiceOptions {
	stream?: boolean;
	// Model (required in ROUTER mode, optional in MODEL mode)
	model?: string;
	// System message to inject
	systemMessage?: string;
	// Disable reasoning parsing (use 'none' instead of 'auto')
	disableReasoningParsing?: boolean;
	// Strip reasoning content from context before sending
	excludeReasoningFromContext?: boolean;
	// Enable model thinking/reasoning via chat_template_kwargs
	enableThinking?: boolean;
	// Reasoning effort level the chat template honors, sent as reasoning_effort
	reasoningEffort?: ReasoningEffort;
	// Token budget for thinking, sent as thinking_budget_tokens
	thinkingBudgetTokens?: number;
	toolChoice?: ToolChoice;
	tools?: OpenAIToolDefinition[];
	// Generation parameters
	temperature?: number;
	max_tokens?: number;
	// Sampling parameters
	dynatemp_range?: number;
	dynatemp_exponent?: number;
	top_k?: number;
	top_p?: number;
	min_p?: number;
	xtc_probability?: number;
	xtc_threshold?: number;
	typ_p?: number;
	// Penalty parameters
	repeat_last_n?: number;
	repeat_penalty?: number;
	presence_penalty?: number;
	frequency_penalty?: number;
	dry_multiplier?: number;
	dry_base?: number;
	dry_allowed_length?: number;
	dry_penalty_last_n?: number;
	// Sampler configuration
	samplers?: string | string[];
	backend_sampling?: boolean;
	// Custom JSON parameters
	customJson?: string;
	timings_per_token?: boolean;
	// Continuation control (vLLM compat), opt in to the explicit continue final message flag
	continueFinalMessage?: boolean;
	// Callbacks
	onChunk?: (chunk: string) => void;
	onReasoningChunk?: (chunk: string) => void;
	onToolCallChunk?: (chunk: string) => void;
	onAttachments?: (extras: DatabaseMessageExtra[]) => void;
	onModel?: (model: string) => void;
	onCompletionId?: (id: string) => void;
	onTimings?: (timings?: ChatMessageTimings, promptProgress?: ChatMessagePromptProgress) => void;
	onComplete?: (
		response: string,
		reasoningContent?: string,
		timings?: ChatMessageTimings,
		toolCalls?: string,
		finishReason?: string
	) => void;
	onError?: (error: Error) => void;
	onConnectionState?: (state: StreamConnectionState) => void;
}

export type SettingsConfigType = typeof SETTING_CONFIG_DEFAULT & {
	[key: string]: SettingsConfigValue;
};

/**
 * Parameter synchronization types for server defaults and user overrides
 * Note: ParameterSource and SyncableParameterType enums are imported from '#lib/enums/index.ts'
 */
export type ParameterValue = string | number | boolean;
export type ParameterRecord = Record<string, ParameterValue>;

export interface ParameterInfo {
	value: string | number | boolean;
	source: ParameterSource;
	serverDefault?: string | number | boolean;
	userOverride?: string | number | boolean;
}

export interface SyncableParameter {
	key: string;
	serverKey: string;
	type: SyncableParameterType;
	canSync: boolean;
}

/**
 * Shape of the settings JSON export file.
 * Versioned to allow future schema evolution.
 */
export interface SettingsExportType {
	/** Export format version — bumped on breaking changes */
	version: number;
	/** Unix timestamp of export */
	timestamp: number;
	/** Full settings config (includes theme as a config key) */
	config: SettingsConfigType;
	/** Keys that differ from server defaults (derived, but persisted for fidelity) */
	userOverrides: string[];
}
