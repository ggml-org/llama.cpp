<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { ChevronLeft, ChevronRight, RefreshCw, SlidersHorizontal } from '@lucide/svelte';
	import { SearchInput } from '#lib/components/app/index.ts';
	import {
		SettingsChatDesktopSidebar,
		SettingsChatEssentials,
		SettingsChatFields,
		SettingsChatImportExportTab,
		SettingsChatMcpServersTab,
		SettingsChatMobileHeader,
		SettingsChatToolsTab,
		SettingsChatVoiceTab,
		SettingsFooter,
		SettingsHuggingFaceAccount,
		SettingsResetButton
	} from '#lib/components/app/settings/index.ts';
	import SettingsGroup from '#lib/components/app/settings/SettingsGroup.svelte';
	import type { SettingsFieldGroup } from '#lib/constants/index.ts';
	import {
		AGENTIC_ENABLED,
		ICON_CLASS_SM,
		NUMERIC_FIELDS,
		POSITIVE_INTEGER_FIELDS,
		SETTINGS_API_KEY_FIELDS,
		SETTINGS_CHAT_SECTIONS,
		SETTINGS_ESSENTIAL_FIELDS,
		SETTINGS_FEATURE_FIELDS,
		SETTINGS_KEYS,
		SETTINGS_SEARCH_TEXT,
		SETTINGS_SECTION_SLUGS,
		SETTINGS_SECTION_TITLES,
		settingsAdvancedSections,
		settingsChatSections,
		settingsSearchSections
	} from '#lib/constants/index.ts';
	import { SettingsFieldType } from '#lib/enums/settings.enums.ts';
	import { ColorMode } from '#lib/enums/ui.enums.ts';
	import { agenticMode } from '#lib/stores/agentic-mode.svelte.ts';
	import {
		deviceStore,
		modelsStore,
		serverStore,
		settingsStore,
		toolsStore
	} from '#lib/stores/index.ts';
	import type { SettingsSection, SettingsSectionTitle } from '#lib/types/index.ts';
	import { isSettingShownOn, revealSetting, searchSettingsSections } from '#lib/utils/index.ts';
	import { setMode } from 'mode-watcher';
	import { tick, untrack } from 'svelte';
	import { fade } from 'svelte/transition';

	const TEXT = {
		BACK: 'Back to settings',
		FEATURES: 'Features',
		SYSTEM_MESSAGE: 'System message'
	} as const;

	/** The plain chat's two levels: its short menu, and the advanced settings one step in. */
	const SettingsLevel = { ADVANCED: 'advanced', MAIN: 'main' } as const;

	type SettingsLevel = (typeof SettingsLevel)[keyof typeof SettingsLevel];

	const FADE_MS = 150;

	/** The plain chat's menu entry that opens the advanced settings. */
	const ADVANCED_ENTRY: SettingsSection = {
		icon: SlidersHorizontal,
		slug: SETTINGS_SECTION_SLUGS.ADVANCED,
		title: SETTINGS_SECTION_TITLES.ADVANCED
	};

	interface Props {
		initialSection?: string;
		/** The setting to bring into view in that section, e.g. one picked in the app's search. */
		initialKey?: string;
		/** Where the phone's section tabs pin, see SettingsChatMobileHeader */
		mobileHeaderClass?: string;
		onSectionChange?: (section: SettingsSectionTitle) => void;
		onClose?: () => void;
	}

	let { initialKey, initialSection, mobileHeaderClass, onClose, onSectionChange }: Props = $props();

	let level = $state<SettingsLevel>(SettingsLevel.MAIN);
	let contentEl = $state<HTMLDivElement>();

	function showLevel(next: SettingsLevel) {
		level = next;
		// each level opens on its first section
		activeSlug = undefined;
		void tick().then(scrollToTop);
	}

	// a section starts at its top, whether the dialog, the drawer or the page scrolls
	function scrollToTop() {
		let el: HTMLElement | null = contentEl ?? null;

		while (el) {
			const { overflowY } = getComputedStyle(el);

			if ((overflowY === 'auto' || overflowY === 'scroll') && el.scrollHeight > el.clientHeight)
				break;

			el = el.parentElement;
		}

		(el ?? document.scrollingElement)?.scrollTo({ top: 0 });
	}

	let localConfig: SettingsConfigType = $state({ ...settingsStore.config });
	// the config as the form last read it: Save writes only what was changed since, so settings
	// saved elsewhere meanwhile (an MCP server added, say) are not written back over
	let baseline: SettingsConfigType = { ...settingsStore.config };

	// the MCP servers show while Enable MCP is on, for a plain chat too
	const mcpEnabled = $derived(localConfig[SETTINGS_KEYS.ENABLE_MCP] !== false);
	const showMcpServers = $derived(
		settingsChatSections(agenticMode.enabled, mcpEnabled, false).some(
			(section) => section.slug === SETTINGS_SECTION_SLUGS.EXTENSIONS
		)
	);

	// the API key's field shows but for a server known to answer without one
	const apiKeyRequired = $derived(serverStore.asksForApiKey !== false);

	// every other setting, in sections by topic with a menu beside them; the agent's only on a
	// server that runs agents, the tools' in a plain chat too
	const advancedSections = $derived(
		settingsAdvancedSections(agenticMode.enabled, toolsStore.isAvailable).map((section) => ({
			...section,
			groups: section.groups.map(shownOnThisDevice).filter(hasFields)
		}))
	);

	// one short menu for a plain chat and an agent alike: the basics, then Advanced, with the
	// topics one level in
	const simpleSections = $derived<SettingsSection[]>([
		...registrySections(SETTINGS_SECTION_SLUGS.GENERAL),
		...(showMcpServers ? registrySections(SETTINGS_SECTION_SLUGS.EXTENSIONS) : []),
		...registrySections(SETTINGS_SECTION_SLUGS.IMPORT_EXPORT),
		ADVANCED_ENTRY
	]);

	// the short menu, while it is not inside the advanced settings
	const isSimpleMenu = $derived(level === SettingsLevel.MAIN);

	const isAdvancedLevel = $derived(level === SettingsLevel.ADVANCED);

	const menuSections = $derived(isSimpleMenu ? simpleSections : advancedSections);

	let activeSlug = $derived<string | undefined>(initialSection);

	// asked for a section of the advanced settings, the menu opens one level in
	$effect(() => {
		const slug = initialSection;

		untrack(() => {
			if (!slug) return;

			if (simpleSections.some((section) => section.slug === slug)) return;

			if (advancedSections.some((section) => section.slug === slug)) level = SettingsLevel.ADVANCED;
		});
	});
	// the opening setting comes into view once its section is drawn
	$effect(() => {
		const key = initialKey;

		untrack(() => {
			if (key) void tick().then(() => revealSetting(key));
		});
	});
	let activeSection = $derived(
		menuSections.find((section) => section.slug === activeSlug) ?? menuSections[0]
	);

	// a search shows the settings it finds in place of a section, ready to change there
	let searchQuery = $state('');
	const isSearching = $derived(searchQuery.trim() !== '');
	const searchResults = $derived(
		searchSettingsSections(
			settingsSearchSections({
				apiKeyRequired,
				chatsGetTools: toolsStore.isAvailable,
				mcpServersShown: showMcpServers,
				serverRunsAgents: agenticMode.enabled
			}),
			searchQuery,
			deviceStore.isMobile
		)
	);

	/** Opens a section found by the search, and brings a setting of it into view. */
	function openFound(slug: string, key?: string) {
		searchQuery = '';

		const inMain = simpleSections.some((section) => section.slug === slug);

		level = inMain ? SettingsLevel.MAIN : SettingsLevel.ADVANCED;
		activeSlug = slug;
		void tick().then(() => (key ? revealSetting(key) : scrollToTop()));
	}

	let activeGroups = $derived(
		advancedSections.find((section) => section.slug === activeSection?.slug)?.groups ?? []
	);

	function registrySections(slug: string): SettingsSection[] {
		return SETTINGS_CHAT_SECTIONS.filter((section) => section.slug === slug);
	}

	function shownOnThisDevice(group: SettingsFieldGroup): SettingsFieldGroup {
		return {
			...group,
			fields: group.fields.filter((field) => isSettingShownOn(field, deviceStore.isMobile))
		};
	}

	function hasFields(group: SettingsFieldGroup): boolean {
		return group.fields.length > 0;
	}

	function showSection(title: SettingsSectionTitle) {
		searchQuery = '';

		if (isSimpleMenu && title === ADVANCED_ENTRY.title) {
			showLevel(SettingsLevel.ADVANCED);

			return;
		}

		const found = menuSections.find((section) => section.title === title);

		if (found && found.slug !== activeSection?.slug) {
			activeSlug = found.slug;
			void tick().then(scrollToTop);
		}

		onSectionChange?.(title);
	}

	// a setting for another kind of device is left out
	let sectionFields = $derived(
		SETTINGS_ESSENTIAL_FIELDS.filter((field) => isSettingShownOn(field, deviceStore.isMobile))
	);
	// General shows the look first, then the texts, and the features last
	let displayFields = $derived(
		sectionFields.filter((field) => field.type !== SettingsFieldType.TEXTAREA)
	);
	let textFields = $derived(
		sectionFields.filter((field) => field.type === SettingsFieldType.TEXTAREA)
	);
	// the feature switches, for any server: MCP works in a plain chat too
	let featureFields = $derived(
		AGENTIC_ENABLED
			? SETTINGS_FEATURE_FIELDS.filter((field) => isSettingShownOn(field, deviceStore.isMobile))
			: []
	);

	// inputs hand back strings for numeric fields, so compare stringified values
	let hasChanges = $derived.by(() => {
		return changedKeys().length > 0;
	});

	let mobileHeader: { updateCarousel: () => void } | undefined;

	let fetchInitiated = false;

	$effect(() => {
		if (serverStore.isRouterMode && !fetchInitiated) {
			fetchInitiated = true;

			void modelsStore
				.fetch()
				.then(() => modelsStore.fetchRouterModels())
				.then(() => modelsStore.props.fetchModalitiesForLoadedModels())
				.then(() => modelsStore.ensureFirstModelSelected());
		}
	});

	function handleThemeChange(newTheme: string) {
		localConfig.theme = newTheme;
		setMode(newTheme as ColorMode);
	}

	function handleConfigChange(key: string, value: string | boolean) {
		localConfig[key] = value;
	}

	/** The keys the form changed since it last read the config. */
	function changedKeys(): string[] {
		const keys = new Set([...Object.keys(baseline), ...Object.keys(localConfig)]);

		return [...keys].filter(
			(key) => String(localConfig[key] ?? '') !== String(baseline[key] ?? '')
		);
	}

	/** Reads the config afresh into the form. */
	function readConfig() {
		baseline = { ...settingsStore.config };
		localConfig = { ...baseline };
	}

	function handleReset() {
		readConfig();
		setMode(localConfig.theme as ColorMode);
		mobileHeader?.updateCarousel();
	}

	function handleSave() {
		if (
			localConfig.customJson &&
			typeof localConfig.customJson === 'string' &&
			localConfig.customJson.trim()
		) {
			try {
				JSON.parse(localConfig.customJson);
			} catch (error) {
				alert('Invalid JSON in custom parameters. Please check the format and try again.');
				console.error(error);

				return;
			}
		}

		const processedConfig: Partial<SettingsConfigType> = Object.fromEntries(
			changedKeys().map((key) => [key, localConfig[key]])
		);

		for (const field of NUMERIC_FIELDS) {
			if (processedConfig[field] !== undefined && processedConfig[field] !== '') {
				const numValue = Number(processedConfig[field]);

				if (!isNaN(numValue)) {
					if ((POSITIVE_INTEGER_FIELDS as readonly string[]).includes(field)) {
						const entryByMinMax = SETTINGS_CHAT_SECTIONS.flatMap(
							(section) => section.fields ?? []
						).find((entry) => entry.key === field);
						const lo = entryByMinMax?.min ?? 1;
						const hi = entryByMinMax?.max ?? Number.POSITIVE_INFINITY;

						processedConfig[field] = Math.max(lo, Math.min(hi, Math.round(numValue)));
					} else {
						processedConfig[field] = numValue;
					}
				} else {
					alert(`Invalid numeric value for ${field}. Please enter a valid number.`);

					return;
				}
			}
		}

		settingsStore.updateMultipleConfig(processedConfig);
		readConfig();
		onClose?.();
	}

	export function reset() {
		readConfig();
	}
</script>

<div in:fade={{ duration: FADE_MS }} class="mx-auto flex size-full flex-col">
	<div class="flex flex-1 flex-col md:flex-row md:gap-4">
		<SettingsChatDesktopSidebar
			back={isAdvancedLevel
				? { label: TEXT.BACK, onclick: () => showLevel(SettingsLevel.MAIN) }
				: undefined}
			isActive={(section) => !isSearching && section.slug === activeSection?.slug}
			onSectionChange={showSection}
			sections={menuSections}
		>
			{#snippet header()}
				{@render search()}
			{/snippet}
		</SettingsChatDesktopSidebar>

		<div class="px-4 pb-2 md:hidden">
			{@render search()}
		</div>

		{#if isAdvancedLevel}
			<div class="px-4 md:hidden">
				{@render backToSettings()}
			</div>
		{/if}

		<SettingsChatMobileHeader
			bind:this={mobileHeader}
			class={mobileHeaderClass}
			isActive={(section) => !isSearching && section.slug === activeSection?.slug}
			onSectionChange={showSection}
			sections={menuSections}
		/>

		<div bind:this={contentEl} class="mx-auto max-w-2xl flex-1 px-4 md:mt-4">
			<div class="space-y-6 pt-3">
				{#if isSearching}
					{@render searchResultsContent()}
				{:else}
					{@render sectionContent()}
				{/if}

				<div class="mt-8 border-t border-border/30 pt-6 pb-6">
					<p class="text-caption text-muted-foreground">
						Settings are saved in browser's localStorage
					</p>
				</div>
			</div>

			<SettingsFooter {hasChanges} onSave={handleSave} />
		</div>
	</div>
</div>

{#snippet search()}
	<SearchInput bind:value={searchQuery} placeholder={SETTINGS_SEARCH_TEXT.PLACEHOLDER} size="sm" />
{/snippet}

{#snippet searchResultsContent()}
	<div class="min-w-0 space-y-10">
		{#each searchResults as section (section.slug)}
			<div class="space-y-4">
				<!-- the section's name leads to the section itself -->
				<button
					class="flex cursor-pointer items-center gap-2 text-label text-muted-foreground transition-colors hover:text-foreground"
					onclick={() => openFound(section.slug)}
					type="button"
				>
					<section.icon class={ICON_CLASS_SM} />

					{section.title}

					<ChevronRight class={ICON_CLASS_SM} />
				</button>

				{#each section.groups as group (group.title)}
					<SettingsGroup sub title={group.title}>
						{@render foundFields(group.fields, section.slug)}
					</SettingsGroup>
				{/each}
			</div>
		{:else}
			<p class="py-12 text-center text-body-sm text-muted-foreground">
				{SETTINGS_SEARCH_TEXT.NO_RESULTS}
			</p>
		{/each}
	</div>
{/snippet}

<!-- a found setting is drawn as its section draws it: the first page's look, the voice tab's
     pickers, or a plain field -->
{#snippet foundFields(fields: SettingsFieldConfig[], slug: string)}
	{@const firstPage = fields.filter((field) => field.isEssential)}
	{@const others = fields.filter((field) => !field.isEssential)}

	{#if firstPage.length > 0}
		{@render essentials(firstPage)}
	{/if}

	{#if others.length > 0}
		{#if slug === SETTINGS_SECTION_SLUGS.VOICE}
			<SettingsChatVoiceTab fields={others} {localConfig} onConfigChange={handleConfigChange} />
		{:else}
			<SettingsChatFields fields={others} {localConfig} onConfigChange={handleConfigChange} />
		{/if}
	{/if}
{/snippet}

{#snippet backToSettings()}
	<Button class="mb-2 justify-start" onclick={() => showLevel(SettingsLevel.MAIN)} variant="ghost">
		<ChevronLeft class="size-icon-md" />

		{TEXT.BACK}
	</Button>
{/snippet}

{#snippet essentials(fields: SettingsFieldConfig[])}
	<SettingsChatEssentials
		{fields}
		{localConfig}
		onConfigChange={handleConfigChange}
		onThemeChange={handleThemeChange}
	/>
{/snippet}

{#snippet features()}
	<SettingsChatEssentials
		fields={featureFields}
		{localConfig}
		onConfigChange={handleConfigChange}
	/>
{/snippet}

{#snippet sectionContent()}
	{#if activeSection}
		<div class="min-w-0 space-y-10">
			{#if activeSection.slug === SETTINGS_SECTION_SLUGS.GENERAL}
				<SettingsGroup sub title={SETTINGS_SECTION_TITLES.DISPLAY}>
					{@render essentials(displayFields)}

					{#if apiKeyRequired}
						<SettingsChatFields
							fields={SETTINGS_API_KEY_FIELDS}
							{localConfig}
							onConfigChange={handleConfigChange}
						/>
					{/if}
				</SettingsGroup>

				{#if textFields.length > 0}
					<SettingsGroup sub title={TEXT.SYSTEM_MESSAGE}>
						{@render essentials(textFields)}
					</SettingsGroup>
				{/if}

				{#if featureFields.length > 0}
					<SettingsGroup sub title={TEXT.FEATURES}>
						{@render features()}
					</SettingsGroup>
				{/if}

				<SettingsHuggingFaceAccount />
			{:else if activeSection.slug === SETTINGS_SECTION_SLUGS.EXTENSIONS}
				<SettingsChatMcpServersTab enabled={mcpEnabled} />
			{:else if activeSection.slug === SETTINGS_SECTION_SLUGS.IMPORT_EXPORT}
				<SettingsChatImportExportTab />
			{:else if activeSection.slug === SETTINGS_SECTION_SLUGS.TOOLS}
				<SettingsChatToolsTab />
			{:else}
				{@render groups(activeGroups, activeSection.slug)}

				{#if activeSection.slug === SETTINGS_SECTION_SLUGS.DEVELOPER}
					<div class="flex justify-end gap-2">
						<SettingsResetButton onReset={handleReset} />

						<Button onclick={() => window.location.reload()} variant="outline">
							<RefreshCw class="size-icon-md" />
							Reload app
						</Button>
					</div>
				{/if}
			{/if}
		</div>
	{/if}
{/snippet}

{#snippet groups(entries: SettingsFieldGroup[], slug: string)}
	{#each entries as group (group.title)}
		<SettingsGroup sub title={group.title}>
			{#if slug === SETTINGS_SECTION_SLUGS.VOICE}
				<SettingsChatVoiceTab
					fields={group.fields}
					{localConfig}
					onConfigChange={handleConfigChange}
				/>
			{:else}
				<SettingsChatFields
					fields={group.fields}
					{localConfig}
					onConfigChange={handleConfigChange}
				/>
			{/if}
		</SettingsGroup>
	{/each}
{/snippet}
