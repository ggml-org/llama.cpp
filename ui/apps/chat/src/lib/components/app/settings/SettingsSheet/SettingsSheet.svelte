<!--
	A phone's settings: a full-height sheet, laid out as the settings dialog is. Its first page has
	the theme, the few settings most people change, the feature switches with a row for the MCP
	servers under Enable MCP, and a row for the data. The other settings sit behind an Advanced
	settings row, which pushes a page with a row per topic; the Tools row pushes the tools' own
	pages. A search on the first page shows the settings it finds in place of it. A change applies
	as it is made, the native way, so there is nothing to save.
-->
<script lang="ts">
	import SettingsSheetTools, { type SettingsToolsView } from './SettingsSheetTools.svelte';
	import {
		InsetList,
		InsetListRow,
		SheetHeader,
		SheetPages,
		useSheetPages
	} from '@ggml-org/llama-ui/app/sheets';
	import { SHEET_CONTENT_CLASS } from '@ggml-org/llama-ui/constants';
	import * as AlertDialog from '@ggml-org/llama-ui/ui/alert-dialog';
	import * as Drawer from '@ggml-org/llama-ui/ui/drawer';
	import { RefreshCw, RotateCcw, SlidersHorizontal } from '@lucide/svelte';
	import { SearchInput } from '#lib/components/app/index.ts';
	import {
		SettingsChatFieldsInset,
		SettingsChatImportExportTab,
		SettingsChatMcpServersTab,
		SettingsChatVoiceTab,
		SettingsHuggingFaceAccount
	} from '#lib/components/app/settings/index.ts';
	import {
		AGENTIC_ENABLED,
		NUMERIC_FIELDS,
		POSITIVE_INTEGER_FIELDS,
		SETTINGS_API_KEY_FIELDS,
		SETTINGS_CHAT_SECTIONS,
		SETTINGS_ESSENTIAL_FIELDS,
		SETTINGS_FEATURE_FIELDS,
		SETTINGS_KEYS,
		SETTINGS_SEARCH_TEXT,
		SETTINGS_SECTION_SLUGS,
		SETTINGS_SHEET_TEXT,
		SETTINGS_SHEET_THEMES,
		settingsAdvancedSections,
		settingsChatSections,
		settingsSearchSections,
		SHEET_FULL_HEIGHT_CLASS
	} from '#lib/constants/index.ts';
	import { SettingsSheetPage } from '#lib/enums/index.ts';
	import { SettingsFieldType } from '#lib/enums/settings.enums.ts';
	import { ColorMode } from '#lib/enums/ui.enums.ts';
	import { useToolsPanel } from '#lib/hooks/use-tools-panel.svelte.ts';
	import { agenticMode } from '#lib/stores/agentic-mode.svelte.ts';
	import {
		deviceStore,
		mcpStore,
		modelsStore,
		serverStore,
		settingsStore,
		toolsStore
	} from '#lib/stores/index.ts';
	import type { SettingsSection, SettingsTarget } from '#lib/types/index.ts';
	import {
		getToolDisplay,
		isSettingShownOn,
		revealSetting,
		searchSettingsSections
	} from '#lib/utils/index.ts';
	import { setMode } from 'mode-watcher';
	import { tick, untrack } from 'svelte';
	import { toast } from 'svelte-sonner';

	interface Props {
		open?: boolean;
		/** Where it opens, e.g. on a setting picked in the app's search; its first page if not set. */
		target?: SettingsTarget | null;
	}

	let { open = $bindable(false), target = null }: Props = $props();

	type Page =
		| { id: SettingsSheetPage.ROOT }
		| { id: SettingsSheetPage.ADVANCED }
		| { id: SettingsSheetPage.SECTION; slug: string }
		| SettingsToolsView;

	/** The smallest value a positive whole number setting takes when its field names none. */
	const POSITIVE_INTEGER_MIN = 1;

	const pages = useSheetPages<Page>({ id: SettingsSheetPage.ROOT });
	const page = $derived(pages.page);

	const toolsPanel = useToolsPanel();

	// the first page's own settings: the essential ones, but for the theme, which has the tiles
	const essentialFields = $derived(
		SETTINGS_ESSENTIAL_FIELDS.filter(
			(field) => field.key !== SETTINGS_KEYS.THEME && isSettingShownOn(field, deviceStore.isMobile)
		)
	);
	// as in the settings dialog's General: the look first, the texts, then the features
	const displayFields = $derived(
		essentialFields.filter((field) => field.type !== SettingsFieldType.TEXTAREA)
	);
	const textFields = $derived(
		essentialFields.filter((field) => field.type === SettingsFieldType.TEXTAREA)
	);

	// the sections with a page of their own on the first level, as in the settings dialog: the
	// MCP servers, on a server that runs agents while Enable MCP is on, beside that switch, and
	// the data in a group of its own
	const mcpSections = $derived(
		settingsChatSections(agenticMode.enabled, mcpStore.isFeatureEnabled, false).filter(
			(entry) => entry.slug === SETTINGS_SECTION_SLUGS.EXTENSIONS
		)
	);
	const dataSections = SETTINGS_CHAT_SECTIONS.filter(
		(entry) => entry.slug === SETTINGS_SECTION_SLUGS.IMPORT_EXPORT
	);
	const mainSections = $derived([...mcpSections, ...dataSections]);

	// the API key's field shows but for a server known to answer without one
	const apiKeyRequired = $derived(serverStore.asksForApiKey !== false);

	// every other setting, in sections by topic: the agent's only on a server that runs agents, the
	// tools' in a plain chat too; a setting for another kind of device is left out
	const advancedSections = $derived(
		settingsAdvancedSections(agenticMode.enabled, toolsStore.isAvailable)
			.map((entry) => ({
				...entry,
				groups: entry.groups
					.map((group) => ({
						...group,
						fields: group.fields.filter((field) => isSettingShownOn(field, deviceStore.isMobile))
					}))
					.filter((group) => group.fields.length > 0)
			}))
			.filter((entry) => entry.hasOwnPage || entry.groups.length > 0)
	);

	const allFields = SETTINGS_CHAT_SECTIONS.flatMap((entry) => entry.fields ?? []);

	let config = $derived(settingsStore.config);
	let showResetDialog = $state(false);

	let slug = $derived(page.id === SettingsSheetPage.SECTION ? page.slug : undefined);
	let advancedSection = $derived(advancedSections.find((entry) => entry.slug === slug));
	let section = $derived(advancedSection ?? mainSections.find((entry) => entry.slug === slug));

	const title = $derived.by(() => {
		switch (page.id) {
			case SettingsSheetPage.ADVANCED:
				return SETTINGS_SHEET_TEXT.ADVANCED;
			case SettingsSheetPage.SECTION:
				return section?.title ?? SETTINGS_SHEET_TEXT.TITLE;
			case SettingsSheetPage.TOOLS:
				return SETTINGS_SHEET_TEXT.TOOLS;
			case SettingsSheetPage.TOOL_GROUP:
				return (
					toolsStore.toolGroups.find((group) => group.key === page.groupKey)?.label ??
					SETTINGS_SHEET_TEXT.TOOLS
				);
			case SettingsSheetPage.TOOL: {
				const entry = toolsStore.toolGroups
					.flatMap((group) => group.tools)
					.find((tool) => tool.key === page.toolKey);

				return entry ? getToolDisplay(entry).label : SETTINGS_SHEET_TEXT.TOOL;
			}
			default:
				return SETTINGS_SHEET_TEXT.TITLE;
		}
	});

	// a section's number fields show the server's defaults, which a router reads off its models
	let fetchInitiated = false;

	$effect(() => {
		if (open && serverStore.isRouterMode && advancedSection && !fetchInitiated) {
			fetchInitiated = true;

			void modelsStore
				.fetch()
				.then(() => modelsStore.fetchRouterModels())
				.then(() => modelsStore.props.fetchModalitiesForLoadedModels())
				.then(() => modelsStore.ensureFirstModelSelected());
		}
	});

	let scrollEl = $state<HTMLDivElement | null>(null);
	// where each page below the top one was scrolled, to come back to it
	let scrollStack: number[] = [];

	// each opening starts on the first page, or on the setting it was opened for
	$effect(() => {
		if (open) {
			untrack(() => {
				pages.reset();
				scrollStack = [];
				searchQuery = '';

				if (target) openFound(target.slug, target.key);
			});
		}
	});

	// a search shows the settings it finds in place of the first page, ready to change there
	let searchQuery = $state('');
	const searchResults = $derived(
		searchSettingsSections(
			settingsSearchSections({
				apiKeyRequired,
				chatsGetTools: toolsStore.isAvailable,
				mcpServersShown: mcpSections.length > 0,
				serverRunsAgents: agenticMode.enabled
			}),
			searchQuery,
			deviceStore.isMobile
		)
	);

	/** Opens the page a section found by the search draws on, and brings a setting into view. */
	function openFound(slug: string, key?: string) {
		searchQuery = '';

		if (slug === SETTINGS_SECTION_SLUGS.TOOLS) {
			openPage({ id: SettingsSheetPage.ADVANCED });
			openPage({ id: SettingsSheetPage.TOOLS });
		} else if (advancedSections.some((entry) => entry.slug === slug)) {
			openPage({ id: SettingsSheetPage.ADVANCED });
			openPage({ id: SettingsSheetPage.SECTION, slug });
		} else if (mainSections.some((entry) => entry.slug === slug)) {
			openPage({ id: SettingsSheetPage.SECTION, slug });
		}

		if (key) void tick().then(() => revealSetting(key, false));
	}

	function scrollTo(top: number) {
		void tick().then(() => scrollEl?.scrollTo({ top }));
	}

	// a pushed page starts at its top, and back returns to where the page below was left
	function openPage(next: Page) {
		if (next.id === SettingsSheetPage.TOOLS) toolsPanel.handleOpen();

		scrollStack.push(scrollEl?.scrollTop ?? 0);
		pages.push(next);
		scrollTo(0);
	}

	function goBack() {
		pages.pop();
		scrollTo(scrollStack.pop() ?? 0);
	}

	/** Saves one change as it is made, checked and coupled as the desktop's Save does it. */
	function commit(key: string, value: string | boolean) {
		const updates: Record<string, string | number | boolean> = { [key]: value };

		if (key === SETTINGS_KEYS.CUSTOM_JSON && typeof value === 'string' && value.trim()) {
			try {
				JSON.parse(value);
			} catch {
				toast.error(SETTINGS_SHEET_TEXT.CUSTOM_JSON_INVALID);

				return;
			}
		}

		if (NUMERIC_FIELDS.includes(key) && value !== '') {
			const numeric = Number(value);
			const field = allFields.find((entry) => entry.key === key);

			if (isNaN(numeric)) {
				toast.error(SETTINGS_SHEET_TEXT.NEEDS_NUMBER(field?.label ?? key));

				return;
			}

			if (POSITIVE_INTEGER_FIELDS.includes(key)) {
				updates[key] = Math.max(
					field?.min ?? POSITIVE_INTEGER_MIN,
					Math.min(field?.max ?? Number.POSITIVE_INFINITY, Math.round(numeric))
				);
			} else {
				updates[key] = numeric;
			}
		}

		settingsStore.updateMultipleConfig(updates);
	}

	function setTheme(theme: string) {
		settingsStore.updateTheme(theme);
	}

	function handleConfirmReset() {
		settingsStore.forceSyncWithServerDefaults();
		setMode(settingsStore.config.theme as ColorMode);
		showResetDialog = false;
		toast.success(SETTINGS_SHEET_TEXT.RESET_DONE);
	}
</script>

<!-- full width over the sidebar, so it does not read as part of the page slid aside; the drag
     handle stays above the header, which lies over the page -->
<Drawer.Root bind:open shouldScaleBackground={false}>
	<Drawer.Content
		class="gap-0 overflow-hidden {SHEET_FULL_HEIGHT_CLASS} {SHEET_CONTENT_CLASS} [&>div:first-child]:relative [&>div:first-child]:z-20"
	>
		<SheetHeader canGoBack={pages.canGoBack} floating onBack={goBack} {title} />

		<Drawer.Description class="sr-only">{SETTINGS_SHEET_TEXT.DESCRIPTION}</Drawer.Description>

		<SheetPages
			bind:ref={scrollEl}
			class="gap-8 px-4 pt-16 pb-[max(1.5rem,var(--safe-area-bottom))]"
			pageKey={JSON.stringify(page)}
			{pages}
		>
			{#if page.id === SettingsSheetPage.ROOT}
				{@render rootPage()}
			{:else if page.id === SettingsSheetPage.ADVANCED}
				{@render sectionRows(advancedSections)}
			{:else if page.id !== SettingsSheetPage.SECTION}
				<SettingsSheetTools onOpen={openPage} view={page} />
			{:else if section}
				{@render sectionPage(section.slug)}
			{/if}
		</SheetPages>
	</Drawer.Content>
</Drawer.Root>

<AlertDialog.Root bind:open={showResetDialog}>
	<AlertDialog.Content>
		<AlertDialog.Header>
			<AlertDialog.Title>{SETTINGS_SHEET_TEXT.RESET_TITLE}</AlertDialog.Title>

			<AlertDialog.Description>{SETTINGS_SHEET_TEXT.RESET_DESCRIPTION}</AlertDialog.Description>
		</AlertDialog.Header>

		<AlertDialog.Footer>
			<AlertDialog.Cancel>{SETTINGS_SHEET_TEXT.CANCEL}</AlertDialog.Cancel>

			<AlertDialog.Action onclick={handleConfirmReset}>
				{SETTINGS_SHEET_TEXT.RESET_CONFIRM}
			</AlertDialog.Action>
		</AlertDialog.Footer>
	</AlertDialog.Content>
</AlertDialog.Root>

{#snippet themeTile(theme: ColorMode)}
	{@const isDark = theme === ColorMode.DARK}

	{#if theme === ColorMode.SYSTEM}
		<span class="absolute inset-0 bg-neutral-50"></span>

		<span class="absolute inset-0 bg-neutral-900 [clip-path:polygon(100%_0,100%_100%,0_100%)]"
		></span>
	{:else}
		<span class={['absolute inset-0', isDark ? 'bg-neutral-900' : 'bg-neutral-50']}></span>
	{/if}

	<span
		class={[
			'absolute top-2.5 left-2.5 h-1 w-1/2 rounded-full',
			isDark ? 'bg-neutral-600' : 'bg-neutral-300'
		]}
	></span>

	<span
		class={[
			'absolute top-5 left-2.5 h-1 w-1/3 rounded-full',
			isDark ? 'bg-neutral-700' : 'bg-neutral-200'
		]}
	></span>
{/snippet}

{#snippet rootPage()}
	<SearchInput bind:value={searchQuery} placeholder={SETTINGS_SEARCH_TEXT.PLACEHOLDER} />

	{#if searchQuery.trim()}
		{@render searchResultsPage()}
	{:else}
		{@render firstPage()}
	{/if}
{/snippet}

{#snippet searchResultsPage()}
	{#each searchResults as entry (entry.slug)}
		{#if entry.hasOwnPage}
			{@render sectionRows([entry])}
		{:else}
			{#each entry.groups as group (group.title)}
				{@const title =
					group.title === entry.title ? entry.title : `${entry.title} · ${group.title}`}

				{#if entry.slug === SETTINGS_SECTION_SLUGS.VOICE}
					<SettingsChatVoiceTab
						fields={group.fields}
						inset
						localConfig={config}
						onConfigChange={commit}
					/>
				{:else}
					<SettingsChatFieldsInset
						fields={group.fields}
						localConfig={config}
						onConfigChange={commit}
						onThemeChange={setTheme}
						{title}
					/>
				{/if}
			{/each}
		{/if}
	{:else}
		<p class="py-12 text-center text-body-sm text-muted-foreground">
			{SETTINGS_SEARCH_TEXT.NO_RESULTS}
		</p>
	{/each}
{/snippet}

{#snippet firstPage()}
	<InsetList class="grid grid-cols-3 gap-3 p-3" title={SETTINGS_SHEET_TEXT.APPEARANCE}>
		{#each SETTINGS_SHEET_THEMES as theme (theme.value)}
			{@const selected = config.theme === theme.value}

			<button
				aria-pressed={selected}
				class="flex flex-col items-center gap-2"
				onclick={() => setTheme(theme.value)}
				type="button"
			>
				<span
					class={[
						'relative block aspect-[4/3] w-full overflow-hidden rounded-xl border border-border/60',
						selected && 'ring-2 ring-(--action-primary) ring-offset-2 ring-offset-background'
					]}
				>
					{@render themeTile(theme.value)}
				</span>

				<span class={['text-caption', selected ? 'text-foreground' : 'text-muted-foreground']}>
					{theme.label}
				</span>
			</button>
		{/each}
	</InsetList>

	<SettingsChatFieldsInset
		fields={displayFields}
		localConfig={config}
		onConfigChange={commit}
		onThemeChange={setTheme}
	/>

	{#if apiKeyRequired}
		<SettingsChatFieldsInset
			fields={SETTINGS_API_KEY_FIELDS}
			localConfig={config}
			onConfigChange={commit}
		/>
	{/if}

	{#if textFields.length > 0}
		<SettingsChatFieldsInset
			fields={textFields}
			localConfig={config}
			onConfigChange={commit}
			title={SETTINGS_SHEET_TEXT.SYSTEM_MESSAGE}
		/>
	{/if}

	{#if AGENTIC_ENABLED}
		<SettingsChatFieldsInset
			fields={SETTINGS_FEATURE_FIELDS}
			localConfig={config}
			onConfigChange={commit}
			title={SETTINGS_SHEET_TEXT.MCP}
		>
			{#each mcpSections as entry (entry.slug)}
				{@render sectionRow(entry, SETTINGS_SHEET_TEXT.MANAGE_MCP_SERVERS)}
			{/each}
		</SettingsChatFieldsInset>
	{/if}

	<SettingsHuggingFaceAccount inset />

	{@render sectionRows(dataSections)}

	<InsetList caption={SETTINGS_SHEET_TEXT.SAVED_NOTE}>
		<InsetListRow
			chevron
			icon={SlidersHorizontal}
			onclick={() => openPage({ id: SettingsSheetPage.ADVANCED })}
		>
			<span class="flex-1">{SETTINGS_SHEET_TEXT.ADVANCED}</span>
		</InsetListRow>
	</InsetList>
{/snippet}

{#snippet sectionRow(entry: SettingsSection, label: string = entry.title)}
	<InsetListRow
		chevron
		icon={entry.icon}
		onclick={() =>
			openPage(
				entry.slug === SETTINGS_SECTION_SLUGS.TOOLS
					? { id: SettingsSheetPage.TOOLS }
					: { id: SettingsSheetPage.SECTION, slug: entry.slug }
			)}
	>
		<span class="flex-1">{label}</span>
	</InsetListRow>
{/snippet}

{#snippet sectionRows(entries: SettingsSection[], caption?: string)}
	<InsetList {caption}>
		{#each entries as entry (entry.slug)}
			{@render sectionRow(entry)}
		{/each}
	</InsetList>
{/snippet}

{#snippet sectionPage(slug: string)}
	{#if slug === SETTINGS_SECTION_SLUGS.EXTENSIONS}
		<!-- the list comes from the extension registry, not from settings fields; its cards are the
		     sheet's groups themselves, so no group surface wraps them -->
		<SettingsChatMcpServersTab />
	{:else if slug === SETTINGS_SECTION_SLUGS.IMPORT_EXPORT}
		<SettingsChatImportExportTab inset />
	{:else if slug === SETTINGS_SECTION_SLUGS.VOICE}
		<SettingsChatVoiceTab
			fields={advancedSection?.fields ?? []}
			inset
			localConfig={config}
			onConfigChange={commit}
		/>
	{:else}
		{#each advancedSection?.groups ?? [] as group (group.title)}
			<SettingsChatFieldsInset
				fields={group.fields}
				localConfig={config}
				onConfigChange={commit}
				title={group.title}
			/>
		{/each}

		{#if slug === SETTINGS_SECTION_SLUGS.DEVELOPER}
			<InsetList title={SETTINGS_SHEET_TEXT.APP}>
				<InsetListRow icon={RefreshCw} onclick={() => window.location.reload()}>
					{SETTINGS_SHEET_TEXT.RELOAD_APP}
				</InsetListRow>

				{#if settingsStore.hasCustomSettings}
					<InsetListRow
						bodyClass="text-destructive"
						icon={RotateCcw}
						iconClass="text-destructive"
						onclick={() => (showResetDialog = true)}
					>
						{SETTINGS_SHEET_TEXT.RESET}
					</InsetListRow>
				{/if}
			</InsetList>
		{/if}
	{/if}
{/snippet}
