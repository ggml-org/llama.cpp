<script lang="ts">
	import * as Dialog from '@ggml-org/llama-ui/ui/dialog';
	import {
		Archive,
		ArrowDown,
		ArrowLeft,
		ArrowUp,
		ChevronDown,
		CornerDownLeft,
		Loader2,
		MessageSquare,
		Pin,
		X
	} from '@lucide/svelte';
	import { ActionIcon, KeyboardShortcutInfo, ModelOrgAvatar } from '#lib/components/app/index.ts';
	import { ModelsDiscoverDetailsContainer } from '#lib/components/app/models/discover/index.ts';
	import type { SettingsAdvancedSection } from '#lib/constants/index.ts';
	import {
		CONVERSATION_SEARCH_CONTENT_DEBOUNCE_MS,
		CONVERSATION_SEARCH_CONTENT_LIMIT,
		CONVERSATION_SEARCH_HUB_DEBOUNCE_MS,
		CONVERSATION_SEARCH_HUB_LIMIT,
		CONVERSATION_SEARCH_MATCH_LIMIT,
		CONVERSATION_SEARCH_RECENT_LIMIT,
		CONVERSATION_SEARCH_SECTION_LIMIT,
		DISCOVER_ICON,
		ICON_CLASS_DEFAULT,
		ICON_CLASS_SM,
		ICON_CLASS_XS,
		SETTINGS_KEYS,
		SETTINGS_SEARCH_TEXT,
		SETTINGS_SECTION_SLUGS,
		settingsChatSections,
		settingsSearchSections,
		SIDEBAR_ACTIONS_ITEMS
	} from '#lib/constants/index.ts';
	import { KeyboardKey, SidebarAction } from '#lib/enums/index.ts';
	import { useDebouncedSearch } from '#lib/hooks/use-debounced-search.svelte.ts';
	import {
		type ConversationContentMatch,
		ConversationSearchService,
		HuggingFaceService
	} from '#lib/services/index.ts';
	import { RouterService } from '#lib/services/router.service.ts';
	import { agenticMode } from '#lib/stores/agentic-mode.svelte.ts';
	import {
		conversationsStore,
		deviceStore,
		modelsDiscoverStore,
		serverStore,
		settingsStore,
		toolsStore,
		uiStore
	} from '#lib/stores/index.ts';
	import type { DatabaseConversation } from '#lib/types/database.js';
	import type { HfModelInfo } from '#lib/types/huggingface.js';
	import type { SettingsTarget } from '#lib/types/index.ts';
	import type { ConversationSearchSnippet } from '#lib/utils/conversation-search.ts';
	import {
		formatRelativeTime,
		isIMEComposing,
		orgOf,
		searchSettingsSections
	} from '#lib/utils/index.ts';
	import { goto } from '#lib/utils/navigation.ts';
	import { type Component, untrack } from 'svelte';
	import { SvelteMap } from 'svelte/reactivity';

	interface Props {
		open: boolean;
		/** Runs a sidebar action picked from the actions section. */
		onAction?: (action: SidebarAction) => void;
		/** Opens the settings on a setting picked from the settings section. */
		onOpenSetting?: (target: SettingsTarget) => void;
	}

	let { onAction, onOpenSetting, open = $bindable() }: Props = $props();

	/** A setting the search found, the section it sits in and where it opens. */
	interface SettingHit {
		label: string;
		section: SettingsAdvancedSection;
		target: SettingsTarget;
	}

	interface SearchEntry {
		icon: Component;
		id: string;
		keys?: string[];
		label: string;
		meta?: string;
		/** Org whose avatar stands in for the icon, e.g. a Hub model's base org. */
		org?: string;
		pinned?: boolean;
		/** Where the query matched, shown under the label */
		snippet?: ConversationSearchSnippet;
		run: () => void;
	}

	interface SearchSection {
		entries: SearchEntry[];
		/** Renders a toggle under the entries, revealing the chats filed away in the archive. */
		archivedToggle?: boolean;
		/** Whether the category has more results than it shows beside the others. */
		hasMore?: boolean;
		/** What "Show more" holds on to; the title changes with the query, this does not. */
		id: string;
		/** Results still on their way; the section shows while they load. */
		loading?: boolean;
		title: string;
	}

	let query = $state('');
	/** Whether the chats filed away in the archive join the results. */
	let showArchived = $state(false);
	let highlighted = $state(0);
	let inputRef = $state<HTMLInputElement | null>(null);
	/** The Hub repo picked from the results, shown in place of them. */
	let selectedModel = $state<SearchEntry | null>(null);
	/** The category "Show more" opened, alone; without it every category shows its top few. */
	let expandedSection = $state<string | null>(null);

	const needle = $derived(query.trim().toLowerCase());
	const limit = $derived(
		needle ? CONVERSATION_SEARCH_MATCH_LIMIT : CONVERSATION_SEARCH_RECENT_LIMIT
	);

	function matches(label: string): boolean {
		return !needle || label.toLowerCase().includes(needle);
	}

	function chatEntry(
		conversation: DatabaseConversation,
		snippet?: ConversationSearchSnippet
	): SearchEntry {
		return {
			icon: conversation.archived ? Archive : MessageSquare,
			id: `chat-${conversation.id}`,
			label: conversation.name,
			meta: formatRelativeTime(conversation.lastModified),
			pinned: conversation.pinned,
			run: () => close(() => goto(RouterService.chat(conversation.id))),
			snippet
		};
	}

	const recentConversations = $derived(
		[...conversationsStore.conversations].sort((a, b) => b.lastModified - a.lastModified)
	);

	// a filed-away chat rests out of the results, reachable only through the archive toggle
	const titleMatches = $derived(
		recentConversations.filter((conversation) => matches(conversation.name))
	);

	// a filed-away chat counts toward the toggle whether the query met its title or its
	// messages, so a chat matched only by what was said in it is still uncoverable
	const archivedMatchConversations = $derived.by((): DatabaseConversation[] => {
		if (!needle) return [];

		const byId = new SvelteMap<string, DatabaseConversation>();

		for (const conversation of titleMatches) {
			if (conversation.archived) byId.set(conversation.id, conversation);
		}

		for (const { conversation } of contentMatches) {
			if (conversation.archived && !byId.has(conversation.id)) {
				byId.set(conversation.id, conversation);
			}
		}

		return [...byId.values()];
	});

	const hasArchivedMatches = $derived(archivedMatchConversations.length > 0);

	// the archive folds itself away once its chats stop matching, and with the query
	$effect(() => {
		if (!hasArchivedMatches) showArchived = false;
	});

	// a category opened on its own gives up no room to its neighbours, so it lists all it has
	const chatEntries = $derived(
		titleMatches
			.filter((conversation) => !conversation.archived)
			.slice(0, expandedSection === 'chats' ? titleMatches.length : limit)
			.map((conversation) => chatEntry(conversation))
	);

	// opened on their own, or with the chats, the archived chats list all they have
	const archivedEntries = $derived.by((): SearchEntry[] => {
		if (!showArchived) return [];

		const all = expandedSection === 'chats' || expandedSection === 'archived';

		return archivedMatchConversations
			.slice(0, all ? archivedMatchConversations.length : limit)
			.map((conversation) => chatEntry(conversation));
	});

	// chats found by what was said in them, not by their title; scanned once typing settles
	let contentMatches = $state.raw<ConversationContentMatch[]>([]);

	const contentSearch = useDebouncedSearch({
		canRun: () => open,
		debounceMs: CONVERSATION_SEARCH_CONTENT_DEBOUNCE_MS,
		getQuery: () => query.trim(),
		run: async (term, _signal, isCurrent) => {
			// a chat already listed by its title is not scanned again
			const byTitle = new Set(titleMatches.map((conversation) => conversation.id));

			try {
				const found = await ConversationSearchService.searchContent(
					recentConversations.filter((conversation) => !byTitle.has(conversation.id)),
					term,
					{ isCurrent, limit: CONVERSATION_SEARCH_CONTENT_LIMIT }
				);

				if (isCurrent()) contentMatches = found;
			} catch {
				if (isCurrent()) contentMatches = [];
			}
		}
	});

	const contentEntries = $derived(
		needle
			? contentMatches
					// a filed-away chat does not slip in through its messages: it shows in Archived
					.filter(({ conversation }) => !conversation.archived)
					.map(({ conversation, snippet }) => ({
						...chatEntry(conversation, snippet),
						id: `message-${conversation.id}`
					}))
			: []
	);

	// Discover data: the catalog suggestions, and Hugging Face matches once typing settles
	const isDiscoverEnabled = $derived(uiStore.isDiscoverEnabled);

	// the catalog loads once a session; opening the search asks for it if it has not yet.
	// untracked: fetch() toggles its loading flag synchronously
	$effect(() => {
		if (open && isDiscoverEnabled) untrack(() => void modelsDiscoverStore.fetch());
	});

	/** A Hub repo as a result; picking it shows the repo's details under the search. */
	function modelEntry(model: HfModelInfo, section: string): SearchEntry {
		const range = modelsDiscoverStore.cachedSizeRangeFor(model.id);
		const entry: SearchEntry = {
			icon: DISCOVER_ICON,
			id: `${section}-${model.id}`,
			label: model.id,
			meta: range
				? HuggingFaceService.formatSizeRange(range.min, range.max)
				: `${HuggingFaceService.formatDownloads(model.downloads)} downloads`,
			// the model's own org, the way the model cards show it
			org: orgOf(HuggingFaceService.getBaseModels(model)[0]) || orgOf(model.id),
			run: () => (selectedModel = entry)
		};

		return entry;
	}

	/** Back from a picked repo to the results it was picked from. */
	function clearSelectedModel() {
		selectedModel = null;
		inputRef?.focus();
	}

	/** One category on its own, to read past the few it shows beside the others. */
	function showSection(id: string) {
		expandedSection = id;
		highlighted = 0;
	}

	/** Back from a single category to the top results of every one. */
	function collapseSection() {
		expandedSection = null;
		highlighted = 0;
		inputRef?.focus();
	}

	const suggestedEntries = $derived.by((): SearchEntry[] => {
		if (!isDiscoverEnabled || !needle) return [];

		const inCatalog = modelsDiscoverStore.catalogModels.filter((model) => matches(model.id));

		return inCatalog
			.slice(0, expandedSection === 'suggested' ? inCatalog.length : limit)
			.map((model) => modelEntry(model, 'suggested'));
	});

	// the dialog keeps its own results: the Discover search stays as it was
	let hubResults = $state.raw<HfModelInfo[]>([]);

	const hubSearch = useDebouncedSearch({
		canRun: () => open && isDiscoverEnabled,
		debounceMs: CONVERSATION_SEARCH_HUB_DEBOUNCE_MS,
		getQuery: () => query.trim(),
		run: async (term, _signal, isCurrent) => {
			try {
				const results = await HuggingFaceService.searchByQuery(term, {
					limit: CONVERSATION_SEARCH_HUB_LIMIT
				});

				if (isCurrent()) hubResults = modelsDiscoverStore.baseOrgFirst(results);
			} catch {
				// offline or rate limited: the local results stand on their own
				if (isCurrent()) hubResults = [];
			}
		}
	});

	$effect(() => {
		const term = query.trim();
		const isOpen = open;
		const withHub = isDiscoverEnabled;

		untrack(() => {
			if (!isOpen || !term) {
				contentSearch.cancel();
				hubSearch.cancel();
				contentMatches = [];
				hubResults = [];

				return;
			}

			contentSearch.setLoading(true);
			contentSearch.run(term);

			if (!withHub) {
				hubSearch.cancel();
				hubResults = [];

				return;
			}

			hubSearch.setLoading(true);
			hubSearch.run(term);
		});
	});

	// a suggestion that matches is listed once, under the suggestions
	const hubEntries = $derived.by((): SearchEntry[] => {
		if (!needle) return [];

		const suggested = new Set(suggestedEntries.map((entry) => entry.label));

		return hubResults
			.filter((model) => !suggested.has(model.id))
			.map((model) => modelEntry(model, 'hub'));
	});

	const actionEntries = $derived.by((): SearchEntry[] =>
		// every sidebar action the sidebar shows but Search itself, which is what opened this
		// dialog, and the models manager on a phone, which picks its models in the selector
		SIDEBAR_ACTIONS_ITEMS.filter(
			(item) =>
				item.action &&
				item.action !== SidebarAction.SEARCH &&
				uiStore.isSidebarActionShown(item.action) &&
				(item.action !== SidebarAction.MANAGE_MODELS || !deviceStore.isMobile)
		)
			.map((item) => ({
				icon: item.icon,
				id: `action-${item.action}`,
				keys: item.keys,
				label: item.tooltip,
				run: () => close(() => onAction?.(item.action!))
			}))
			.filter((entry) => matches(entry.label))
	);

	// the settings a query finds, as the settings show them for this server: those named by it
	// first, then those it finds in their help or their section
	const settingEntries = $derived.by((): SearchEntry[] => {
		if (!needle) return [];

		const found = searchSettingsSections(
			settingsSearchSections({
				apiKeyRequired: serverStore.asksForApiKey !== false,
				chatsGetTools: toolsStore.isAvailable,
				mcpServersShown: settingsChatSections(
					agenticMode.enabled,
					settingsStore.config[SETTINGS_KEYS.ENABLE_MCP] !== false,
					false
				).some((section) => section.slug === SETTINGS_SECTION_SLUGS.EXTENSIONS),
				serverRunsAgents: agenticMode.enabled
			}),
			query,
			deviceStore.isMobile
		).flatMap((section): SettingHit[] =>
			section.hasOwnPage
				? [{ label: section.title, section, target: { slug: section.slug } }]
				: (section.fields ?? []).map((field) => ({
						label: field.label,
						section,
						target: { key: field.key, slug: section.slug }
					}))
		);
		const named = found.filter((entry) => matches(entry.label));
		const rest = found.filter((entry) => !matches(entry.label));
		const entries = [...named, ...rest];

		return entries
			.slice(0, expandedSection === 'settings' ? entries.length : limit)
			.map(({ label, section, target }) => ({
				icon: section.icon,
				id: `setting-${target.key ?? target.slug}`,
				label,
				meta: section.title,
				run: () => close(() => onOpenSetting?.(target))
			}));
	});

	// your own chats first; the Hub answers last, so it comes last and never moves a row above it
	const sections = $derived<SearchSection[]>(
		[
			{
				archivedToggle: hasArchivedMatches,
				entries: chatEntries,
				id: 'chats',
				title: needle ? 'Chats' : 'Recents'
			},
			...(archivedEntries.length > 0
				? [{ entries: archivedEntries, id: 'archived', title: 'Archived' }]
				: []),
			{
				entries: contentEntries,
				id: 'messages',
				loading: contentSearch.isSearching && !!needle,
				title: 'In messages'
			},
			{ entries: suggestedEntries, id: 'suggested', title: 'Suggested models' },
			{ entries: actionEntries, id: 'actions', title: 'Actions' },
			{ entries: settingEntries, id: 'settings', title: SETTINGS_SEARCH_TEXT.SECTION },
			{
				entries: hubEntries,
				id: 'hub',
				loading: hubSearch.isSearching && !!needle,
				title: 'On Hugging Face'
			}
			// the Chats section stays for its archive toggle even with no chat of its own to show
		].filter((section) => section.entries.length > 0 || section.loading || section.archivedToggle)
	);

	// every category keeps its top few beside the others; the one opened by "Show more" stands
	// alone with all of its results
	const visibleSections = $derived.by((): SearchSection[] => {
		if (expandedSection) {
			return (
				sections
					// the archived chats a query found stay with the chats they were filed from
					.filter(
						(section) =>
							section.id === expandedSection ||
							(expandedSection === 'chats' && section.id === 'archived')
					)
					.map((section) => ({ ...section, hasMore: false }))
			);
		}

		return sections.map((section) => ({
			...section,
			entries: section.entries.slice(0, CONVERSATION_SEARCH_SECTION_LIMIT),
			hasMore: section.entries.length > CONVERSATION_SEARCH_SECTION_LIMIT
		}));
	});

	const entries = $derived(visibleSections.flatMap((section) => section.entries));
	const activeIndex = $derived(Math.min(highlighted, entries.length - 1));

	const emptyMessage = $derived(needle ? 'No results found' : 'No chats yet');

	/** Closes the search first, so a dialog opened by `next` takes the focus. */
	function close(next: () => void) {
		handleOpenChange(false);
		next();
	}

	function move(step: number) {
		if (entries.length === 0) return;

		highlighted = (activeIndex + step + entries.length) % entries.length;
		document.getElementById(`search-result-${highlighted}`)?.scrollIntoView({ block: 'nearest' });
	}

	function handleKeydown(event: KeyboardEvent) {
		// while an IME is composing, Enter confirms a candidate and the arrows move through them
		if (isIMEComposing(event)) return;

		// a picked repo replaces the results: there is nothing to move through or open
		if (selectedModel) return;

		if (event.key === KeyboardKey.ARROW_DOWN) {
			event.preventDefault();
			move(1);
		} else if (event.key === KeyboardKey.ARROW_UP) {
			event.preventDefault();
			move(-1);
		} else if (event.key === KeyboardKey.ENTER) {
			event.preventDefault();
			entries[activeIndex]?.run();
		}
	}

	function handleOpenChange(nextOpen: boolean) {
		if (!nextOpen) {
			query = '';
			highlighted = 0;
			selectedModel = null;
			showArchived = false;
			expandedSection = null;
		}

		open = nextOpen;
	}
</script>

{#snippet hint(label: string, keys: (string | Component)[])}
	<span class="flex items-center gap-1.5">
		{label}

		<span class="flex items-center gap-1">
			{#each keys as Key, index (index)}
				<kbd
					class="inline-flex h-5 min-w-5 items-center justify-center rounded border border-border/60 px-1 font-sans text-caption"
				>
					{#if typeof Key === 'string'}
						{Key}
					{:else}
						<Key class={ICON_CLASS_XS} />
					{/if}
				</kbd>
			{/each}
		</span>
	</span>
{/snippet}

{#snippet row(entry: SearchEntry, index: number | null, isActive: boolean)}
	<button
		aria-selected={isActive}
		class="flex w-full cursor-pointer items-center gap-2.5 rounded-md px-2.5 py-2 text-left text-body-sm transition-colors max-md:rounded-xl max-md:py-3 max-md:text-body {isActive
			? 'bg-accent text-accent-foreground'
			: ''}"
		id={index === null ? undefined : `search-result-${index}`}
		onclick={entry.run}
		onmousemove={() => {
			if (index !== null) highlighted = index;
		}}
		role="option"
		tabindex={-1}
		type="button"
	>
		{#if entry.org && HuggingFaceService.isEnabled()}
			<ModelOrgAvatar class="shrink-0" org={entry.org} size="size-icon-md" />
		{:else}
			<entry.icon class="{ICON_CLASS_DEFAULT} shrink-0 text-muted-foreground" />
		{/if}

		{#if entry.snippet}
			<span class="flex min-w-0 flex-1 flex-col">
				<span class="truncate">{entry.label}</span>

				<span class="truncate text-caption text-muted-foreground">
					{entry.snippet.before}<mark class="bg-transparent font-medium text-foreground"
						>{entry.snippet.match}</mark
					>{entry.snippet.after}
				</span>
			</span>
		{:else}
			<span class="min-w-0 flex-1 truncate">{entry.label}</span>
		{/if}

		{#if entry.pinned}
			<Pin aria-label="Pinned" class="{ICON_CLASS_SM} shrink-0 text-muted-foreground" />
		{/if}

		{#if entry.meta}
			<span class="max-w-2/5 shrink-0 truncate text-caption text-muted-foreground">
				{entry.meta}
			</span>
		{/if}

		{#if entry.keys && !deviceStore.isMobile}
			<KeyboardShortcutInfo class="opacity-100" keys={entry.keys} />
		{/if}

		{#if index !== null}
			<CornerDownLeft
				class="{ICON_CLASS_SM} shrink-0 max-md:hidden text-muted-foreground {isActive
					? 'opacity-100'
					: 'opacity-0'}"
			/>
		{/if}
	</button>
{/snippet}

{#snippet search()}
	<div class="border-b border-border/30 px-4 py-3 dark:border-border/20">
		<div class="flex items-center gap-2">
			<input
				bind:this={inputRef}
				bind:value={query}
				aria-activedescendant={entries.length > 0 && !selectedModel
					? `search-result-${activeIndex}`
					: undefined}
				aria-controls="search-results"
				aria-expanded="true"
				autocomplete="off"
				class="h-10 min-w-0 flex-1 border-0 bg-transparent px-1 text-title font-normal outline-none placeholder:text-muted-foreground focus:outline-none focus-visible:ring-0"
				oninput={() => {
					highlighted = 0;
					selectedModel = null;
					expandedSection = null;
				}}
				onkeydown={handleKeydown}
				placeholder="Search"
				role="combobox"
				spellcheck={false}
			/>

			<ActionIcon
				ariaLabel="Close search"
				class="size-8 shrink-0 text-muted-foreground"
				icon={X}
				iconSize={ICON_CLASS_DEFAULT}
				onclick={() => handleOpenChange(false)}
			/>
		</div>
	</div>

	{#if selectedModel}
		<!-- the picked repo stays in sight; picking it again goes back to the results -->
		<div class="border-b border-border/30 p-2 dark:border-border/20" role="listbox">
			{@render row({ ...selectedModel, run: clearSelectedModel }, null, true)}
		</div>

		<!-- the details pane leaves its right edge to its host, as Discover pads it -->
		<div class="min-h-0 flex-1 overflow-y-auto pr-6">
			<ModelsDiscoverDetailsContainer compact modelId={selectedModel.label} />
		</div>
	{:else}
		<div class="min-h-0 flex-1 overflow-y-auto p-2" id="search-results" role="listbox">
			{#if expandedSection}
				<!-- the other categories are a click away again -->
				<button
					class="mb-1 flex w-full cursor-pointer items-center gap-2.5 rounded-md px-2.5 py-2 text-left text-body-sm text-muted-foreground transition-colors hover:bg-accent hover:text-accent-foreground max-md:rounded-xl max-md:py-3 max-md:text-body"
					onclick={collapseSection}
					type="button"
				>
					<ArrowLeft class="{ICON_CLASS_DEFAULT} shrink-0" />

					<span class="min-w-0 flex-1 truncate">All results</span>
				</button>
			{/if}

			{#each visibleSections as section, sectionIndex (section.id)}
				{@const offset = visibleSections
					.slice(0, sectionIndex)
					.reduce((total, previous) => total + previous.entries.length, 0)}

				<div class="flex flex-col gap-0.5 {sectionIndex > 0 ? 'mt-3' : ''}" role="group">
					<p
						class="flex items-center gap-1.5 px-2.5 pt-1 pb-1.5 text-label-sm text-muted-foreground"
					>
						{section.title}

						{#if section.loading}
							<Loader2 aria-label="Searching" class="{ICON_CLASS_XS} animate-spin" />
						{/if}
					</p>

					{#each section.entries as entry, entryIndex (entry.id)}
						{@const index = offset + entryIndex}
						{@const isActive = index === activeIndex && !deviceStore.isMobile}

						<!-- a phone has no keyboard to move a highlight with: no row is lit there -->
						{@render row(entry, index, isActive)}
					{/each}

					{#if section.hasMore}
						<!-- the rest of this category, on its own, with the way back above it -->
						<button
							class="mt-0.5 flex w-full cursor-pointer items-center gap-2.5 rounded-md px-2.5 py-2 text-left text-body-sm text-muted-foreground transition-colors hover:bg-accent hover:text-accent-foreground max-md:rounded-xl max-md:py-3 max-md:text-body"
							onclick={() => showSection(section.id)}
							type="button"
						>
							<ChevronDown class="{ICON_CLASS_DEFAULT} shrink-0" />

							<span class="min-w-0 flex-1 truncate">Show more</span>
						</button>
					{/if}

					{#if section.archivedToggle}
						<!-- the filed-away chats a query matched, one click away -->
						<button
							class="text-muted-foreground hover:text-foreground flex w-full cursor-pointer items-center gap-2.5 rounded-md px-2.5 py-2 text-left text-body-sm transition-colors max-md:rounded-xl max-md:py-3"
							onclick={() => {
								showArchived = !showArchived;
								highlighted = 0;
							}}
							type="button"
						>
							<Archive class="{ICON_CLASS_DEFAULT} shrink-0" />

							<span class="min-w-0 flex-1 truncate">
								{#if showArchived}
									Hide archived
								{:else}
									Show {archivedMatchConversations.length} archived
								{/if}
							</span>
						</button>
					{/if}
				</div>
			{:else}
				<p class="px-3 py-12 text-center text-body-sm text-muted-foreground">{emptyMessage}</p>
			{/each}
		</div>
	{/if}

	<div
		class="flex items-center gap-5 border-t border-border/30 px-4 py-2.5 text-caption text-muted-foreground max-md:hidden dark:border-border/20"
	>
		{#if selectedModel}
			{@render hint('Back', ['Esc'])}
		{:else}
			{@render hint('Close', ['Esc'])}

			{@render hint('Navigate', [ArrowUp, ArrowDown])}

			<span class="ml-auto">{@render hint('Open', [CornerDownLeft])}</span>
		{/if}
	</div>
{/snippet}

<!-- like every dialog, a phone shows it full screen -->
<Dialog.Root onOpenChange={handleOpenChange} {open}>
	<Dialog.Content
		class="top-[12%] flex h-[min(36rem,76dvh)]! w-full max-w-3xl! md:w-[calc(100%-2rem)] translate-y-0 flex-col gap-0 overflow-hidden rounded-xl p-0"
		onEscapeKeydown={(event) => {
			// Esc steps back from a picked repo, then from a single category, before it closes
			if (!selectedModel && !expandedSection) return;

			event.preventDefault();

			if (selectedModel) clearSelectedModel();
			else collapseSection();
		}}
		onOpenAutoFocus={(event) => {
			event.preventDefault();
			inputRef?.focus();
		}}
	>
		<Dialog.Title class="sr-only">Search</Dialog.Title>

		{@render search()}
	</Dialog.Content>
</Dialog.Root>
