<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { ChevronRight, RefreshCw } from '@lucide/svelte';
	import { SearchInput } from '#lib/components/app/index.ts';
	import {
		SettingsChatDesktopSidebar,
		SettingsChatEssentials,
		SettingsChatFields,
		SettingsChatImportExportTab,
		SettingsChatMobileHeader,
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
		SETTINGS_ADVANCED_SWITCH_FIELDS,
		SETTINGS_API_KEY_FIELDS,
		SETTINGS_CHAT_SECTIONS,
		SETTINGS_ESSENTIAL_FIELDS,
		SETTINGS_FEATURE_FIELDS,
		SETTINGS_KEYS,
		SETTINGS_MODELS_MANAGER_FIELDS,
		SETTINGS_SEARCH_TEXT,
		SETTINGS_SECTION_SLUGS,
		SETTINGS_SECTION_TITLES,
		settingsAdvancedSections
	} from '#lib/constants/index.ts';
	import { SettingsFieldType } from '#lib/enums/settings.enums.ts';
	import { ColorMode } from '#lib/enums/ui.enums.ts';
	import { useSettingsForm } from '#lib/hooks/use-settings-form.svelte.ts';
	import { agenticMode } from '#lib/stores/agentic-mode.svelte.ts';
	import { deviceStore, modelsStore, serverStore, settingsStore } from '#lib/stores/index.ts';
	import type { SettingsSection, SettingsSectionTitle } from '#lib/types/index.ts';
	import { isSettingShownOn, revealSetting } from '#lib/utils/index.ts';
	import { setMode } from 'mode-watcher';
	import { type Snippet, tick, untrack } from 'svelte';
	import { fade } from 'svelte/transition';

	const TEXT = {
		FEATURES: 'Features',
		SYSTEM_MESSAGE: 'System message'
	} as const;

	const FADE_MS = 150;

	interface Props {
		initialSection?: string;
		/** The setting to bring into view in that section, e.g. one picked in the app's search. */
		initialKey?: string;
		/** Where the phone's section tabs pin, see SettingsChatMobileHeader */
		mobileHeaderClass?: string;
		/** Reports whether the section menu is on offer, so the dialog sizes itself around it. */
		onMenuVisibilityChange?: (shown: boolean) => void;
		onSectionChange?: (section: SettingsSectionTitle) => void;
		onClose?: () => void;
		/** The title over the content while the menu is hidden, e.g. the dialog's own. */
		title?: Snippet;
	}

	let {
		initialKey,
		initialSection,
		mobileHeaderClass,
		onClose,
		onMenuVisibilityChange,
		onSectionChange,
		title
	}: Props = $props();

	let contentEl = $state<HTMLDivElement>();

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

	// the advanced sections list in the menu while the switch in General is on
	const showAdvanced = $derived(localConfig[SETTINGS_KEYS.SHOW_ADVANCED_SETTINGS] === true);

	// the MCP servers have a dialog of their own, reached from the sidebar
	const form = useSettingsForm(() => false);

	// every other setting, in sections by topic with a menu beside them; the agent's only on a
	// server that runs agents
	const advancedSections = $derived(
		settingsAdvancedSections(agenticMode.enabled).map((section) => ({
			...section,
			groups: section.groups.map(form.shownOnThisDevice).filter(hasFields)
		}))
	);

	// one menu for a plain chat and an agent alike: the basics, then the advanced topics below
	// them while the switch in General is on
	const menuSections = $derived<SettingsSection[]>([
		...registrySections(SETTINGS_SECTION_SLUGS.GENERAL),
		...(showAdvanced ? advancedSections : [])
	]);

	// a menu of one section is no menu: General alone needs no tabs beside it
	const showMenu = $derived(menuSections.length > 1);

	// the dialog widens for the menu, so it hears when the menu comes and goes
	$effect(() => {
		onMenuVisibilityChange?.(showMenu);
	});

	let activeSlug = $derived<string | undefined>(initialSection);

	// asked for an advanced section, the switch that lists it turns on, so the section opens
	$effect(() => {
		const slug = initialSection;

		untrack(() => {
			if (!slug) return;

			if (menuSections.some((section) => section.slug === slug)) return;

			if (advancedSections.some((section) => section.slug === slug)) revealAdvanced();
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

	/**
	 * Lists the advanced sections for this visit, to open one asked for: the saved switch is left
	 * as it is, and the form does not count it as a change to save.
	 */
	function revealAdvanced() {
		localConfig[SETTINGS_KEYS.SHOW_ADVANCED_SETTINGS] = true;
		baseline[SETTINGS_KEYS.SHOW_ADVANCED_SETTINGS] = true;
	}

	/** Opens a section found by the search, and brings a setting of it into view. */
	function openFound(slug: string, key?: string) {
		form.searchQuery = '';

		// Data is a subsection of General now, so its slug opens General
		const target =
			slug === SETTINGS_SECTION_SLUGS.IMPORT_EXPORT ? SETTINGS_SECTION_SLUGS.GENERAL : slug;

		// an advanced section opens by listing it in the menu
		if (!menuSections.some((section) => section.slug === target)) revealAdvanced();

		activeSlug = target;
		void tick().then(() => (key ? revealSetting(key) : scrollToTop()));
	}

	let activeGroups = $derived(
		advancedSections.find((section) => section.slug === activeSection?.slug)?.groups ?? []
	);

	function registrySections(slug: string): SettingsSection[] {
		return SETTINGS_CHAT_SECTIONS.filter((section) => section.slug === slug);
	}

	function hasFields(group: SettingsFieldGroup): boolean {
		return group.fields.length > 0;
	}

	function showSection(title: SettingsSectionTitle) {
		form.searchQuery = '';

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
	// the feature switches, for any server: MCP works in a plain chat too, the models manager
	// opens an app surface of its own, and the switch that lists the advanced sections is on
	// offer wherever there are any
	let featureFields = $derived(
		[...(AGENTIC_ENABLED ? SETTINGS_FEATURE_FIELDS : []), ...SETTINGS_MODELS_MANAGER_FIELDS].filter(
			(field) => isSettingShownOn(field, deviceStore.isMobile)
		)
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

		// the advanced switch is kept as it is flipped, as on the phone's sheet: a menu coming and
		// going has no reason to wait behind Save
		if (key === SETTINGS_KEYS.SHOW_ADVANCED_SETTINGS) {
			baseline[key] = value;
			settingsStore.updateConfig(key, value);
		}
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
	<div class="flex flex-1 flex-col md:flex-row">
		<!-- the menu column's space travels with the dialog's width, in step with it, so the
		     settings column - one measure in both modes - never reflows between them; the menu
		     itself fades in a beat later and leaves quickly, and stays out of the tab order
		     while gone. overflow-clip, not overflow-hidden: the menu keeps its sticky place -->
		<div
			class="hidden shrink-0 overflow-clip transition-[width] duration-300 ease-out md:block {showMenu
				? 'w-68'
				: 'w-0'}"
		>
			<!-- the menu's column and the gap it keeps: the wrapper's width travels, the menu
			     fades inside it, and the wrapper carries no padding of its own so its closed
			     width is truly nil -->
			<div
				class="h-full w-68 pr-4 transition-[opacity,visibility] duration-150 ease-out {showMenu
					? 'delay-150 opacity-100 duration-200'
					: 'invisible opacity-0'}"
			>
				<SettingsChatDesktopSidebar
					isActive={(section) => !form.isSearching && section.slug === activeSection?.slug}
					onSectionChange={showSection}
					sections={menuSections}
				>
					{#snippet header()}
						{@render search()}
					{/snippet}
				</SettingsChatDesktopSidebar>
			</div>
		</div>

		<!-- the menu and the search for settings come with the advanced switch: with only
		     General on offer, all of it is already in view, so there is nothing to search -->
		{#if showMenu}
			<div class="px-4 pb-4 md:hidden">
				{@render search()}
			</div>

			<SettingsChatMobileHeader
				bind:this={mobileHeader}
				class={mobileHeaderClass}
				isActive={(section) => !form.isSearching && section.slug === activeSection?.slug}
				onSectionChange={showSection}
				sections={menuSections}
			/>
		{/if}

		<!-- the column keeps the header's left edge and one measure in both modes, so its width
		     and height hold still while the dialog travels between them: the dialog narrows to
		     the measure when the menu is off, and centres it beside the menu when the menu is
		     on -->
		<div bind:this={contentEl} class="mx-auto w-full min-w-0 max-w-2xl flex-1 px-4 md:px-0">
			<!-- with General alone the dialog's header carries only the close, so its title lives
			     here and scrolls along with the content -->
			{#if !showMenu}
				{@render title?.()}
			{/if}

			<div class="space-y-6 pt-6 md:pt-8">
				{#if form.isSearching}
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
	<SearchInput
		bind:value={form.searchQuery}
		placeholder={SETTINGS_SEARCH_TEXT.PLACEHOLDER}
		size="sm"
	/>
{/snippet}

{#snippet searchResultsContent()}
	<div class="min-w-0 space-y-12">
		{#each form.searchResults as section (section.slug)}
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
		<div class="min-w-0 space-y-12">
			{#if activeSection.slug === SETTINGS_SECTION_SLUGS.GENERAL}
				<SettingsGroup sub title={SETTINGS_SECTION_TITLES.DISPLAY}>
					{@render essentials(displayFields)}

					{#if form.apiKeyRequired}
						<SettingsChatFields
							fields={SETTINGS_API_KEY_FIELDS}
							{localConfig}
							onConfigChange={handleConfigChange}
						/>
					{/if}
				</SettingsGroup>

				{#if featureFields.length > 0}
					<SettingsGroup sub title={TEXT.FEATURES}>
						{@render features()}
					</SettingsGroup>
				{/if}

				{#if textFields.length > 0}
					<SettingsGroup sub title={TEXT.SYSTEM_MESSAGE}>
						{@render essentials(textFields)}
					</SettingsGroup>
				{/if}

				<SettingsHuggingFaceAccount />

				<!-- the data the user owns, as a major block of its own within General -->
				<SettingsGroup title={SETTINGS_SECTION_TITLES.IMPORT_EXPORT}>
					<SettingsChatImportExportTab parts={['export', 'import']} />
				</SettingsGroup>

				<!-- the switch that brings the rest of the settings goes last, at the very bottom -->
				{@render essentials(SETTINGS_ADVANCED_SWITCH_FIELDS)}
			{:else}
				{@render groups(activeGroups, activeSection.slug)}

				{#if activeSection.slug === SETTINGS_SECTION_SLUGS.DEVELOPER}
					<!-- the action that cannot be undone waits behind the advanced switch -->
					<SettingsChatImportExportTab parts={['delete']} />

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
