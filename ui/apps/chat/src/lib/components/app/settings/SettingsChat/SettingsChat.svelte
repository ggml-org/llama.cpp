<script lang="ts">
	import SettingsAgentPairing from './SettingsAgentPairing.svelte';
	import { DIVIDER_CLASS } from '@ggml-org/llama-ui/constants';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { ChevronRight, RefreshCw } from '@lucide/svelte';
	import { DialogConfirmMcpOff, SearchInput } from '#lib/components/app/index.ts';
	import {
		SettingsChatDesktopSidebar,
		SettingsChatEssentials,
		SettingsChatFields,
		SettingsChatImportExportTab,
		SettingsChatMcpServersTab,
		SettingsChatMobileHeader,
		SettingsChatVoiceTab
	} from '#lib/components/app/settings/index.ts';
	import SettingsGroup from '#lib/components/app/settings/SettingsGroup.svelte';
	import type { SettingsFieldGroup } from '#lib/constants/index.ts';
	import {
		ICON_CLASS_SM,
		NUMERIC_FIELDS,
		POSITIVE_INTEGER_FIELDS,
		SETTINGS_ADVANCED_SWITCH_FIELDS,
		SETTINGS_API_KEY_FIELDS,
		SETTINGS_CHAT_SECTIONS,
		SETTINGS_ESSENTIAL_FIELDS,
		SETTINGS_KEYS,
		SETTINGS_SEARCH_TEXT,
		SETTINGS_SECTION_SLUGS,
		SETTINGS_SHEET_TEXT,
		settingsAdvancedSections
	} from '#lib/constants/index.ts';
	import { SettingsFieldType } from '#lib/enums/settings.enums.ts';
	import { useSettingsForm } from '#lib/hooks/use-settings-form.svelte.ts';
	import { agentMode } from '#lib/stores/agent-mode.svelte.ts';
	import { deviceStore, modelsStore, serverStore, settingsStore } from '#lib/stores/index.ts';
	import { serverSessions } from '#lib/stores/server-sessions.svelte.ts';
	import { settingsReverts } from '#lib/stores/settings-reverts.svelte.ts';
	import type { SettingsSection, SettingsSectionTitle } from '#lib/types/index.ts';
	import { isSettingShownOn, revealSetting } from '#lib/utils/index.ts';
	import { tick, untrack } from 'svelte';
	import { fade } from 'svelte/transition';
	import { toast } from 'svelte-sonner';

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
	}

	let {
		initialKey,
		initialSection,
		mobileHeaderClass,
		onMenuVisibilityChange,
		onSectionChange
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

	// the store is the form's source of truth: every field commits as it is changed, and a field
	// keeps a Revert for the window while its value can be put back
	let localConfig = $derived(settingsStore.config);

	// a section asked for by a search or a link lists the advanced sections for this visit only,
	// leaving the saved switch as the user set it
	let advancedRevealed = $state(false);

	// the advanced sections list in the menu while the switch in General is on
	const showAdvanced = $derived(
		advancedRevealed || localConfig[SETTINGS_KEYS.SHOW_ADVANCED_SETTINGS] === true
	);

	// the switch, once used, decides again: a visit's reveal gives way to it
	$effect(() => {
		void localConfig[SETTINGS_KEYS.SHOW_ADVANCED_SETTINGS];

		untrack(() => (advancedRevealed = false));
	});

	const form = useSettingsForm();

	// every other setting, in sections by topic with a menu beside them; the agent's only on a
	// server that runs agents
	const advancedSections = $derived(
		settingsAdvancedSections(agentMode.fromServer).map((section) => ({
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

	// the dialog widens for the menu, so it hears when the menu comes and goes: the menu's
	// shape is the registry's, which the dialog cannot cheaply recompute for itself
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

	/** Lists the advanced sections in the menu for this visit, so a section asked for can open. */
	function revealAdvanced() {
		advancedRevealed = true;
	}

	/** Opens a section found by the search, and brings a setting of it into view. */
	function openFound(slug: string, key?: string) {
		form.searchQuery = '';

		// an advanced section opens by listing it in the menu
		if (!menuSections.some((section) => section.slug === slug)) revealAdvanced();

		activeSlug = slug;
		void tick().then(() => (key ? revealSetting(key) : scrollToTop()));
	}

	let activeGroups = $derived(
		advancedSections.find((section) => section.slug === activeSection?.slug)?.groups ?? []
	);

	function registrySections(slug: string): SettingsSection[] {
		return SETTINGS_CHAT_SECTIONS.filter((section) => section.slug === slug);
	}

	// General is one plain list, and a heading that repeats its section's name says nothing
	function groupHeading(
		group: SettingsFieldGroup,
		section: { slug: string; title: string }
	): string | undefined {
		const isPlain =
			section.slug === SETTINGS_SECTION_SLUGS.GENERAL || group.title === section.title;

		return isPlain ? undefined : group.title;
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
		settingsStore.updateTheme(newTheme);
	}

	// every field commits as it is changed, checked and adjusted as the old Save did it; the field
	// keeps a Revert for the window while its value can be put back
	let confirmingMcpOff = $state(false);

	// turning MCP off takes every tool away from chats, so it waits for a yes
	function handleConfigChange(key: string, value: string | boolean) {
		if (key === SETTINGS_KEYS.ENABLE_MCP && value === false) {
			confirmingMcpOff = true;

			return;
		}

		applyConfigChange(key, value);
	}

	function applyConfigChange(key: string, value: string | boolean) {
		if (key === SETTINGS_KEYS.CUSTOM_JSON && typeof value === 'string' && value.trim()) {
			try {
				JSON.parse(value);
			} catch {
				toast.error(SETTINGS_SHEET_TEXT.CUSTOM_JSON_INVALID);

				return;
			}
		}

		let committed: string | number | boolean = value;

		if (NUMERIC_FIELDS.includes(key) && value !== '') {
			const numeric = Number(value);
			const entry = SETTINGS_CHAT_SECTIONS.flatMap((section) => section.fields ?? []).find(
				(field) => field.key === key
			);

			if (isNaN(numeric)) {
				toast.error(SETTINGS_SHEET_TEXT.NEEDS_NUMBER(entry?.label ?? key));

				return;
			}

			if ((POSITIVE_INTEGER_FIELDS as readonly string[]).includes(key)) {
				committed = Math.max(
					entry?.min ?? 1,
					Math.min(entry?.max ?? Number.POSITIVE_INFINITY, Math.round(numeric))
				);
			} else {
				committed = numeric;
			}
		}

		const previous = localConfig[key];

		// a value that lands where it was is no change to save, nor to offer back
		if (String(previous ?? '') === String(committed)) return;

		settingsStore.updateConfig(key, committed);

		// a switch is undone by flipping it back
		if (typeof committed !== 'boolean') settingsReverts.record(key, previous);
	}
</script>

<div in:fade={{ duration: FADE_MS }} class="mx-auto flex size-full flex-col">
	<div class="flex flex-1 flex-col md:flex-row">
		<!-- the menu column's space travels with the dialog's width, in step with it, so the
		     settings column - one measure in both modes - never reflows between them; the menu
		     itself fades in a beat later and leaves quickly, and stays out of the tab order
		     while gone. overflow-clip, not overflow-hidden: the menu keeps its sticky place. The
		     4px on the left leave room for the search field's focus ring, which it would cut -->
		<div
			class="-ml-1 hidden shrink-0 overflow-clip pl-1 transition-[width] duration-300 ease-out md:block {showMenu
				? 'w-61'
				: 'w-0'}"
		>
			<!-- the menu's column and the gap it keeps: the wrapper's width travels, the menu
			     fades inside it, and the wrapper's padding and negative margin cancel out, so
			     closed it takes no space -->
			<div
				class="h-full w-56 border-r {DIVIDER_CLASS} pr-4 transition-[opacity,visibility] duration-150 ease-out {showMenu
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
				class={mobileHeaderClass}
				isActive={(section) => !form.isSearching && section.slug === activeSection?.slug}
				onSectionChange={showSection}
				sections={menuSections}
			/>
		{/if}

		<!-- the column keeps the header's left edge and one measure in both modes, so its width
		     and height hold still while the dialog travels between them: the dialog is as wide as
		     the measure when the menu is off, and as the menu and the measure when it is on -->
		<div bind:this={contentEl} class="mx-auto w-full min-w-0 max-w-2xl flex-1 px-4 md:px-0">
			<div class="py-4">
				{#if form.isSearching}
					{@render searchResultsContent()}
				{:else}
					{@render sectionContent()}
				{/if}
			</div>
		</div>
	</div>
</div>

<DialogConfirmMcpOff
	bind:open={confirmingMcpOff}
	onCancel={() => (confirmingMcpOff = false)}
	onConfirm={() => {
		confirmingMcpOff = false;
		applyConfigChange(SETTINGS_KEYS.ENABLE_MCP, false);
	}}
/>

{#snippet search()}
	<SearchInput
		bind:value={form.searchQuery}
		placeholder={SETTINGS_SEARCH_TEXT.PLACEHOLDER}
		size="sm"
	/>
{/snippet}

{#snippet searchResultsContent()}
	<div class="min-w-0 space-y-8">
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
					<SettingsGroup title={groupHeading(group, section)}>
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

{#snippet sectionContent()}
	{#if activeSection}
		<!-- General is one plain list, the other sections have groups -->
		<div
			class={[
				'min-w-0',
				activeSection.slug === SETTINGS_SECTION_SLUGS.GENERAL ? 'space-y-5' : 'space-y-8'
			]}
		>
			{#if activeSection.slug === SETTINGS_SECTION_SLUGS.GENERAL}
				{@render essentials(displayFields)}

				{#if agentMode.server && serverSessions.connected}
					<SettingsAgentPairing />
				{/if}

				{#if form.apiKeyRequired}
					<SettingsChatFields
						fields={SETTINGS_API_KEY_FIELDS}
						{localConfig}
						onConfigChange={handleConfigChange}
					/>
				{/if}

				{@render essentials(textFields)}

				<!-- the switch that brings the rest of the settings goes last, at the very bottom, under
				     a line so it does not read as part of the list -->
				<div class="border-t border-divider pt-5">
					{@render essentials(SETTINGS_ADVANCED_SWITCH_FIELDS)}
				</div>
			{:else if activeSection.slug === SETTINGS_SECTION_SLUGS.IMPORT_EXPORT}
				<SettingsChatImportExportTab />
			{:else if activeSection.slug === SETTINGS_SECTION_SLUGS.EXTENSIONS}
				{@const section = activeSection}

				<!-- the switch closes the servers' list, and steps aside in a server's details or the add form -->
				<SettingsChatMcpServersTab>
					{#snippet footer()}
						{@render groups(activeGroups, section)}
					{/snippet}
				</SettingsChatMcpServersTab>
			{:else}
				{@render groups(activeGroups, activeSection)}

				{#if activeSection.slug === SETTINGS_SECTION_SLUGS.DEVELOPER}
					<div class="flex justify-end gap-2">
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

{#snippet groups(entries: SettingsFieldGroup[], section: { slug: string; title: string })}
	{#each entries as group (group.title)}
		<SettingsGroup title={groupHeading(group, section)}>
			{#if section.slug === SETTINGS_SECTION_SLUGS.VOICE}
				<SettingsChatVoiceTab
					fields={group.fields}
					{localConfig}
					onConfigChange={handleConfigChange}
					withPicker
				/>
			{:else if group.inColumns}
				<div class="grid gap-5 md:grid-cols-2">
					<SettingsChatFields
						fields={group.fields}
						{localConfig}
						onConfigChange={handleConfigChange}
					/>
				</div>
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
