/**
 * How the advanced settings are laid out: sections by topic, each with titled groups. The settings
 * themselves are the registry's (settings.constants.ts); this only says where each one goes.
 * The settings of the first level (the essential ones) are left out here.
 */
import { AGENT_ENABLED } from './app.constants';
import {
	SETTINGS_ADVANCED_SWITCH_FIELDS,
	SETTINGS_CHAT_SECTIONS,
	SETTINGS_ESSENTIAL_FIELDS,
	SETTINGS_FEATURE_FIELDS,
	SETTINGS_SECTION_SLUGS,
	SETTINGS_SECTION_TITLES
} from './settings.constants';
import { SETTINGS_KEYS } from './settings-keys.constants';
import { SYSTEM_MESSAGE_PLACEHOLDER } from './ui.constants';
import Bot from '@lucide/svelte/icons/bot';
import Box from '@lucide/svelte/icons/box';
import Code from '@lucide/svelte/icons/code';
import Database from '@lucide/svelte/icons/database';
import MessageSquare from '@lucide/svelte/icons/message-square';
import Mic from '@lucide/svelte/icons/mic';
import SquarePen from '@lucide/svelte/icons/square-pen';
import { SettingsFieldType } from '#lib/enums/settings.enums.ts';
import type {
	SettingsFieldConfig,
	SettingsSection,
	SettingsSectionTitle
} from '#lib/types/index.ts';
import type { Component } from 'svelte';

interface SettingsLayoutGroup {
	title: string;
	/** Rarely changed: where the sections show at once, it waits folded under Advanced. */
	isAdvanced?: boolean;
	keys?: string[];
	/** Settings listed after them, only on a server that runs agents. */
	agentKeys?: string[];
}

interface SettingsLayoutSection {
	icon: Component;
	slug: string;
	title: SettingsSectionTitle;
	/** Only on a server that runs agents. */
	requiresAgent?: boolean;
	/** Every setting of this registry section, drawn by that section's own tab. */
	registrySlug?: string;
	/** Drawn by its own tab, with no groups of fields. */
	hasOwnPage?: boolean;
	groups: SettingsLayoutGroup[];
}

export interface SettingsFieldGroup {
	title: string;
	isAdvanced?: boolean;
	fields: SettingsFieldConfig[];
}

/** A section of the advanced settings, with its fields resolved from the registry. */
export interface SettingsAdvancedSection extends SettingsSection {
	groups: SettingsFieldGroup[];
	/** Drawn by its own tab, the data's for one, with no groups of fields. */
	hasOwnPage?: boolean;
}

/** Registry sections whose settings the advanced settings do not show, not even under Other. */
const HIDDEN_REGISTRY_SLUGS: readonly string[] = [SETTINGS_SECTION_SLUGS.SAMPLING_PENALTIES];
/**
 * Settings the advanced settings do not show, not even under Other. The voice ones are in the
 * menu beside the chat form's microphone, auto-compact is in the context panel, and the input's
 * are kept for the agent app.
 */
const HIDDEN_KEYS: readonly string[] = [
	SETTINGS_KEYS.AGENTIC_AUTO_COMPACT,
	SETTINGS_KEYS.AGENTIC_AUTO_COMPACT_BUDGET_PERCENT,
	SETTINGS_KEYS.DISABLE_REASONING_PARSING,
	SETTINGS_KEYS.EXCLUDE_REASONING_FROM_CONTEXT,
	SETTINGS_KEYS.LIVE_MARKDOWN_PREVIEW,
	SETTINGS_KEYS.PASTE_LONG_TEXT_TO_FILE_LEN,
	SETTINGS_KEYS.SHOW_BUILD_VERSION,
	SETTINGS_KEYS.SHOW_RAW_OUTPUT_SWITCH,
	SETTINGS_KEYS.VOICE_INPUT_MODE,
	SETTINGS_KEYS.VOICE_MICROPHONE,
	SETTINGS_KEYS.VOICE_TRANSCRIPTION_LANGUAGE
];
/** Where a registry setting that no group names ends up, so none is lost. */
const OTHER_GROUP_TITLE = 'Other';
const SETTINGS_ADVANCED_LAYOUT: SettingsLayoutSection[] = [
	{
		groups: [
			{
				keys: [SETTINGS_KEYS.PDF_AS_IMAGE, SETTINGS_KEYS.PDF_DPI],
				title: 'Attachments'
			}
		],
		icon: SquarePen,
		slug: SETTINGS_SECTION_SLUGS.COMPOSER,
		title: SETTINGS_SECTION_TITLES.COMPOSER
	},
	{
		groups: [
			{ keys: [SETTINGS_KEYS.CONVERSATION_TABS], title: 'Conversations' },
			{
				keys: [
					SETTINGS_KEYS.RENDER_USER_CONTENT_AS_MARKDOWN,
					SETTINGS_KEYS.RENDER_THINKING_AS_MARKDOWN,
					SETTINGS_KEYS.FULL_HEIGHT_BLOCKS,
					SETTINGS_KEYS.ALWAYS_SHOW_MESSAGE_STATS
				],
				title: 'Rendering'
			},
			{
				keys: [SETTINGS_KEYS.SHOW_WORK_IN_PROGRESS, SETTINGS_KEYS.DISABLE_AUTO_SCROLL],
				title: 'While generating'
			},
			{
				isAdvanced: true,
				keys: [
					SETTINGS_KEYS.TITLE_GENERATION_USE_FIRST_LINE,
					SETTINGS_KEYS.TITLE_GENERATION_PROMPT
				],
				title: 'Titles'
			}
		],
		icon: MessageSquare,
		slug: SETTINGS_SECTION_SLUGS.MESSAGES,
		title: SETTINGS_SECTION_TITLES.MESSAGES
	},
	{
		groups: [
			{ keys: [SETTINGS_KEYS.SHOW_MODELS_MANAGER], title: 'Models manager' },
			{
				keys: [
					SETTINGS_KEYS.GROUP_MODELS_BY_FAMILY,
					SETTINGS_KEYS.SHOW_MODEL_CAPABILITIES_IN_SELECTOR,
					SETTINGS_KEYS.SHOW_RAW_MODEL_NAMES,
					SETTINGS_KEYS.SHOW_MODEL_ORG_NAME,
					SETTINGS_KEYS.SHOW_MODEL_ORG_NAME_ON_MOBILE,
					SETTINGS_KEYS.SHOW_MODEL_BADGES_IN_SELECTOR,
					SETTINGS_KEYS.SHOW_ALL_MODEL_BADGES_IN_SELECTOR
				],
				title: 'Names'
			}
		],
		icon: Box,
		slug: SETTINGS_SECTION_SLUGS.MODELS,
		title: SETTINGS_SECTION_TITLES.MODELS
	},
	{
		groups: [
			{ keys: [SETTINGS_KEYS.AGENTIC_MAX_TURNS], title: 'Agent loop' },
			{
				isAdvanced: true,
				keys: [SETTINGS_KEYS.MENTION_SEARCH_MAX_DEPTH],
				title: 'File mentions'
			},
			{
				isAdvanced: true,
				keys: [SETTINGS_KEYS.COMPACTION_PROMPT, SETTINGS_KEYS.COMPACTION_PRESERVED_STEPS],
				title: 'Compaction'
			},
			{
				isAdvanced: true,
				keys: [SETTINGS_KEYS.MCP_REQUEST_TIMEOUT_SECONDS],
				title: 'MCP'
			},
			{
				keys: [SETTINGS_KEYS.TOOL_CALL_SHOWN_ARG, SETTINGS_KEYS.SYMBOLIC_MATH_ENABLED],
				title: 'Tool calls'
			},
			{ keys: [SETTINGS_KEYS.SHOW_AGENTIC_TURN_STATS], title: 'Statistics' }
		],
		icon: Bot,
		requiresAgent: true,
		slug: SETTINGS_SECTION_SLUGS.AGENTIC,
		title: SETTINGS_SECTION_TITLES.AGENTIC
	},
	{
		groups: [],
		icon: Mic,
		registrySlug: SETTINGS_SECTION_SLUGS.VOICE,
		slug: SETTINGS_SECTION_SLUGS.VOICE,
		title: SETTINGS_SECTION_TITLES.VOICE
	},
	{
		groups: [],
		hasOwnPage: true,
		icon: Database,
		slug: SETTINGS_SECTION_SLUGS.IMPORT_EXPORT,
		title: SETTINGS_SECTION_TITLES.IMPORT_EXPORT
	},
	{
		groups: [
			{
				isAdvanced: true,
				keys: [SETTINGS_KEYS.PRE_ENCODE_CONVERSATION],
				title: 'Requests'
			},
			{
				isAdvanced: true,
				keys: [SETTINGS_KEYS.CUSTOM_JSON, SETTINGS_KEYS.CUSTOM_CSS],
				title: 'Custom JSON and CSS'
			}
		],
		icon: Code,
		slug: SETTINGS_SECTION_SLUGS.DEVELOPER,
		title: SETTINGS_SECTION_TITLES.DEVELOPER
	}
];

/** The API key's field, which General lists for a server that asks for a key, and nothing else does. */
export const SETTINGS_API_KEY_FIELDS: SettingsFieldConfig[] = SETTINGS_CHAT_SECTIONS.flatMap(
	(section) => section.fields ?? []
).filter((field) => field.key === SETTINGS_KEYS.API_KEY);

/**
 * The advanced settings' sections with their fields: the agent's only on a server that offers its
 * tools. A section or group left with no field is dropped, but for a section with its own page; a
 * registry setting no group names is listed under Other in the first section. The API key is never
 * here: General lists it for a server that asks for one. The tools have no section of their own: the tools panel beside the
 * chat form covers them.
 * @param serverOffersTools - llama-server offers its tools or its proxy
 */
export function settingsAdvancedSections(serverOffersTools: boolean): SettingsAdvancedSection[] {
	const offersAgent = AGENT_ENABLED && serverOffersTools;
	// what the first page already has is left out here, and so are the hidden settings
	const isLeftOut = (field: SettingsFieldConfig) =>
		Boolean(field.isEssential) ||
		field.key === SETTINGS_KEYS.API_KEY ||
		HIDDEN_KEYS.includes(field.key);
	const all = SETTINGS_CHAT_SECTIONS.filter(
		(section) => !HIDDEN_REGISTRY_SLUGS.includes(section.slug)
	)
		.flatMap((section) => section.fields ?? [])
		.filter((field) => !isLeftOut(field));
	const byKey = new Map(all.map((field) => [field.key, field]));
	const placed = new Set<string>();
	const resolve = (title: string, keys: string[] = [], isAdvanced = false): SettingsFieldGroup => ({
		fields: keys.flatMap((key) => {
			const field = byKey.get(key);

			if (!field) return [];

			placed.add(key);

			return [field];
		}),
		isAdvanced,
		title
	});
	const hasFields = (group: SettingsFieldGroup) => group.fields.length > 0;
	const sections = SETTINGS_ADVANCED_LAYOUT.filter(
		(section) => !section.requiresAgent || offersAgent
	).map((section): SettingsAdvancedSection => {
		const own = section.registrySlug
			? (SETTINGS_CHAT_SECTIONS.find((entry) => entry.slug === section.registrySlug)?.fields ?? [])
					.filter((field) => !isLeftOut(field))
					.map((field) => field.key)
			: [];
		const groups = [
			...section.groups.map((group) =>
				resolve(
					group.title,
					[...(group.keys ?? []), ...(offersAgent ? (group.agentKeys ?? []) : [])],
					group.isAdvanced
				)
			),
			resolve(section.title, own)
		].filter(hasFields);

		return {
			fields: groups.flatMap((group) => group.fields),
			groups,
			hasOwnPage: section.hasOwnPage,
			icon: section.icon,
			slug: section.slug,
			title: section.title
		};
	});
	// the agent's settings stay out of a plain chat, placed or not
	const agentKeys = new Set(
		SETTINGS_ADVANCED_LAYOUT.filter((section) => section.requiresAgent).flatMap((section) =>
			section.groups.flatMap((group) => group.keys ?? [])
		)
	);

	for (const section of SETTINGS_ADVANCED_LAYOUT) {
		for (const group of section.groups) for (const key of group.agentKeys ?? []) agentKeys.add(key);
	}

	const others = all.filter((field) => !placed.has(field.key) && !agentKeys.has(field.key));

	if (others.length > 0 && sections[0]) {
		sections[0].groups.push({ fields: others, title: OTHER_GROUP_TITLE });
	}

	return sections.filter((section) => section.hasOwnPage || section.groups.length > 0);
}

/** General's groups in the settings search, in the order General lists their settings. */
export const SETTINGS_GENERAL_GROUP_TITLES = {
	ADVANCED: 'Advanced',
	DISPLAY: SETTINGS_SECTION_TITLES.DISPLAY,
	FEATURES: 'Features',
	SYSTEM_MESSAGE: SYSTEM_MESSAGE_PLACEHOLDER
} as const;

/** The texts of the search for settings, in the settings, the phone sheet and the app's search. */
export const SETTINGS_SEARCH_TEXT = {
	NO_RESULTS: 'No settings match your search',
	PLACEHOLDER: 'Search settings',
	SECTION: 'Settings'
} as const;

/** What the settings show for this server, and so what a search for settings looks through. */
export interface SettingsSearchScope {
	/** The API key's field shows: the server is not known to answer without one. */
	apiKeyRequired: boolean;
	/** The MCP servers have their section. */
	mcpServersShown: boolean;
	/** The server offers its tools, and so the Agent settings. */
	serverOffersTools: boolean;
}

/**
 * Every section a search for settings looks through, in the order the settings show them: General
 * with its groups, the MCP servers, which draw a page of their own, then the advanced sections. A
 * setting for another kind of device is still here: the search leaves it out.
 */
export function settingsSearchSections(scope: SettingsSearchScope): SettingsAdvancedSection[] {
	const { ADVANCED, DISPLAY, FEATURES, SYSTEM_MESSAGE } = SETTINGS_GENERAL_GROUP_TITLES;
	const isText = (field: SettingsFieldConfig) => field.type === SettingsFieldType.TEXTAREA;
	const display = SETTINGS_ESSENTIAL_FIELDS.filter((field) => !isText(field));
	const generalGroups: SettingsFieldGroup[] = [
		{
			fields: scope.apiKeyRequired ? [...display, ...SETTINGS_API_KEY_FIELDS] : display,
			title: DISPLAY
		},
		{ fields: AGENT_ENABLED ? SETTINGS_FEATURE_FIELDS : [], title: FEATURES },
		{ fields: SETTINGS_ESSENTIAL_FIELDS.filter(isText), title: SYSTEM_MESSAGE },
		{ fields: SETTINGS_ADVANCED_SWITCH_FIELDS, title: ADVANCED }
	].filter((group) => group.fields.length > 0);
	const general = SETTINGS_CHAT_SECTIONS.find(
		(section) => section.slug === SETTINGS_SECTION_SLUGS.GENERAL
	);
	const ownPages = SETTINGS_CHAT_SECTIONS.filter(
		(section) => section.slug === SETTINGS_SECTION_SLUGS.EXTENSIONS && scope.mcpServersShown
	).map(
		(section): SettingsAdvancedSection => ({
			fields: [],
			groups: [],
			hasOwnPage: true,
			icon: section.icon,
			slug: section.slug,
			title: section.title
		})
	);

	return [
		...(general
			? [
					{
						fields: generalGroups.flatMap((group) => group.fields),
						groups: generalGroups,
						icon: general.icon,
						slug: general.slug,
						title: general.title
					}
				]
			: []),
		...ownPages,
		...settingsAdvancedSections(scope.serverOffersTools)
	];
}
