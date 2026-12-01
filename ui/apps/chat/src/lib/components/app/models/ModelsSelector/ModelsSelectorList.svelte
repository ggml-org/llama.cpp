<script lang="ts">
	import ModelsSelectorDownloadItem from './ModelsSelectorDownloadItem.svelte';
	import { DialogConfirmation, DialogConfirmDownload } from '#lib/components/app/dialogs/index.ts';
	import {
		GroupedList,
		ModelAvatar,
		ModelsSection,
		ModelsSelectorOption
	} from '#lib/components/app/index.ts';
	import {
		LOCAL_BACKEND_ID,
		MODEL_ROW_WINDOW,
		SELECTOR_GROUP_STICKY_OFFSET,
		SETTINGS_KEYS,
		VOICE_DICTATION_SWITCH_TEXT
	} from '#lib/constants/index.ts';
	import { ModelDownloadConfirmAction } from '#lib/enums/index.ts';
	import { modelsStore, settingsStore, voiceStore } from '#lib/stores/index.ts';
	import type { ModelRowDress } from '#lib/types/models.js';
	import {
		type GroupedModelOptions,
		groupModelFamilies,
		type ModelFamilyGroup,
		type ModelItem,
		modelsUnderSharedFamilies,
		NO_SHARED_FAMILY_MODELS,
		repoOf,
		windowLocalGroups
	} from '#lib/utils/index.ts';

	interface Props {
		groups: GroupedModelOptions;
		currentModel: string | null;
		activeId: string | null;
		sectionHeaderClass?: string;
		onSelect: (modelId: string) => void;
		renderOption?: import('svelte').Snippet<[ModelItem, ModelRowDress]>;
		/** Favorite models of every backend, listed in their own section. */
		favorites?: ModelItem[];
		/** Loaded models of every llama-compat backend, leading the list. */
		loaded?: ModelItem[];
		/** Keep the organization name on every model id, whether or not it tells models apart. */
		showOrgName?: boolean;
	}

	let {
		activeId,
		currentModel,
		favorites = [],
		groups,
		loaded = [],
		onSelect,
		renderOption,
		sectionHeaderClass = 'm-0 px-2 py-2 text-body-sm font-semibold text-muted-foreground/70 select-none',
		showOrgName = false
	}: Props = $props();
	let render = $derived(renderOption ?? defaultOption);
	// models are grouped into families only where the setting asks for it; elsewhere every row
	// stands on its own, and dresses like it
	const groupedByFamily = $derived(
		settingsStore.config[SETTINGS_KEYS.GROUP_MODELS_BY_FAMILY] === true
	);
	// the models that share a family heading with another: the heading carries the base org and
	// names the family for all of them, so their rows take the quantizer's avatar and no org name
	const groupedIds = $derived(
		groupedByFamily
			? modelsUnderSharedFamilies(
					groups.available.flatMap((group) => group.items),
					(row) => row.option.model,
					(row) => row.option.id
				)
			: NO_SHARED_FAMILY_MODELS
	);

	/**
	 * How a row is dressed. A model alone — with no family heading above it — wears its base org's
	 * avatar and needs no org name, unless the setting keeps organization names on at all times.
	 */
	function dressOf(item: ModelItem): ModelRowDress {
		const grouped = groupedIds.has(item.option.id);

		return { baseOrgAvatar: !grouped, hideOrgName: !showOrgName && !grouped };
	}
	// a loaded model that only transcribes dictation hangs under the conversation's own model, whose
	// microphone it serves; the conversation's model stays with the chat models, even when it dictates
	const isDictationOnly = (item: ModelItem) =>
		item.option.model === voiceStore.dictationModel && item.option.model !== currentModel;
	let loadedForDictation = $derived(loaded.filter(isDictationOnly));
	let loadedForChat = $derived(loaded.filter((item) => !isDictationOnly(item)));
	// the models are paged in a window, so the parent row is not always on screen: without it the
	// dictation model still hangs at the end of the section, rather than disappearing
	let hasDictationParent = $derived(
		loadedForChat.some((item) => item.option.model === currentModel)
	);
	// a large catalog mounts a window at a time: the sentinel at the end of the list
	// grows the window when it scrolls into view
	let visibleCount = $state(MODEL_ROW_WINDOW);
	let sentinelEl = $state<HTMLElement | null>(null);
	const localGroups = $derived(windowLocalGroups(groups, visibleCount));
	const localRowCount = $derived(
		groups.available.reduce((count, group) => count + group.items.length, 0)
	);
	const hasMoreLocal = $derived(localGroups.shown < localRowCount);

	$effect(() => {
		const sentinel = sentinelEl;

		if (!sentinel || !hasMoreLocal) return;

		// scroll does not bubble, so listen in the capture phase and ask the
		// sentinel where it is instead of guessing which ancestor scrolls
		const onScroll = () => {
			const rect = sentinel.getBoundingClientRect();

			// grow only when the end of the list is on screen: otherwise every scroll
			// event of the page would mount the whole catalog
			if (rect.top > window.innerHeight || rect.bottom < 0) return;

			visibleCount += MODEL_ROW_WINDOW;
		};

		document.addEventListener('scroll', onScroll, { capture: true, passive: true });
		onScroll();

		return () => document.removeEventListener('scroll', onScroll, { capture: true });
	});
	// section headers stick below the dropdown's search block: `--dropdown-sticky-height`
	// comes from DropdownMenuSearchable and falls back to 0 in the mobile sheet
	let headerClass = $derived(`${sectionHeaderClass} sticky z-10 bg-popover`);
	const headerStyle = 'top: var(--dropdown-sticky-height, 0px)';

	/** In-flight / paused downloads, tracked by the status feed. */
	// only a running download belongs in the selector; a paused one waits in the
	// manager table, where its partial files are resumed or dropped
	let downloadEntries = $derived(
		modelsStore.status.getDownloadEntries().filter((entry) => !entry.isPaused)
	);

	// cancel is confirmed once for the whole list, so one dialog serves every row
	// The target is kept while the dialog closes so its copy stays rendered.
	let pendingCancel = $state('');
	let cancelOpen = $state(false);

	function requestCancel(repoWithTag: string) {
		pendingCancel = repoWithTag;
		cancelOpen = true;
	}

	// a model that only transcribes is not an ordinary pick: the conversation changes what it is
	// for, so the branch asks first. The target stays while the dialog closes, so its copy holds.
	let pendingDictation = $state<ModelItem | null>(null);
	let dictationOpen = $state(false);

	function requestDictationSwitch(item: ModelItem) {
		pendingDictation = item;
		dictationOpen = true;
	}

	function confirmDictationSwitch() {
		dictationOpen = false;

		if (pendingDictation) onSelect(pendingDictation.option.id);
	}
</script>

{#snippet familyHeading({ group: family }: { group: ModelFamilyGroup<ModelItem> })}
	<!-- a family of one needs no heading: the row below says all the heading would, and the row
	     dresses for the absence (its base org's avatar, no org name in its id) -->
	{#if family.entries.length > 1}
		<div class="flex items-center gap-2 px-2 py-1.5 select-none max-md:py-2.5">
			<ModelAvatar
				option={family.entries[0].option}
				showBaseModelAvatar
				showQuantBadge={false}
				size="size-6"
			/>

			<span class="truncate text-body-sm font-semibold text-muted-foreground/70">
				{family.label}
			</span>

			<span class="text-caption text-muted-foreground">
				{family.entries.length} models
			</span>
		</div>
	{/if}
{/snippet}

{#snippet listItem({ depth, entry }: { depth: number; entry: ModelItem })}
	<div style="padding-left: {depth * 16}px">{@render render(entry, dressOf(entry))}</div>
{/snippet}

{#snippet listRows(items: ModelItem[], prefix: string)}
	{#if groupedByFamily}
		<GroupedList
			group={familyHeading}
			groups={groupModelFamilies(items, (row) => row.option.model).map((family) => ({
				entries: family.entries,
				group: family,
				key: `${prefix}-${family.key}`
			}))}
			initialCollapsed={modelsStore.collapsedGroupsUnder(prefix)}
			item={listItem}
			keyOf={(row) => `${prefix}-${row.option.id}`}
			onCollapsedChange={(key, collapsed) => modelsStore.setGroupCollapsed(prefix, key, collapsed)}
			stickyStyle={SELECTOR_GROUP_STICKY_OFFSET}
		/>
	{:else}
		<GroupedList item={listItem} {items} keyOf={(row) => `${prefix}-${row.option.id}`} />
	{/if}
{/snippet}

{#snippet dictationBranch(item: ModelItem, dress: ModelRowDress)}
	<!-- the model that transcribes for this conversation hangs off its model's row: it is there for
	     the microphone rather than to chat with, and choosing it is asked about first -->
	<div class="relative pl-5" data-slot="model-dictation-branch">
		<span
			aria-hidden="true"
			class="absolute top-0 left-3 h-1/2 w-2 rounded-bl-md border-l border-b border-border/70"
		></span>

		<ModelsSelectorOption
			baseOrgAvatar={dress.baseOrgAvatar}
			hideOrgName={dress.hideOrgName}
			isFav={modelsStore.favoriteModelIds.has(item.option.model)}
			isHighlighted={false}
			isSelected={false}
			onKeyDown={() => {}}
			onMouseEnter={() => {}}
			onSelect={() => requestDictationSwitch(item)}
			option={item.option}
		/>
	</div>
{/snippet}

{#snippet defaultOption(item: ModelItem, dress: ModelRowDress)}
	{@const { option } = item}
	{@const isSelected = currentModel === option.model || activeId === option.id}
	{@const isFav = modelsStore.favoriteModelIds.has(option.model)}

	<ModelsSelectorOption
		baseOrgAvatar={dress.baseOrgAvatar}
		hideOrgName={dress.hideOrgName}
		{isFav}
		isHighlighted={false}
		{isSelected}
		onKeyDown={() => {}}
		onMouseEnter={() => {}}
		{onSelect}
		{option}
	/>
{/snippet}

{#if loaded.length > 0}
	<ModelsSection
		count={loaded.length}
		label="Loaded models"
		persistKey="loaded"
		revealChevronOnHover
		sticky
	>
		{#each loadedForChat as item (item.option.id)}
			{@render render(item, dressOf(item))}

			{#if item.option.model === currentModel && loadedForDictation.length > 0}
				{#each loadedForDictation as child (child.option.id)}
					{@render dictationBranch(child, dressOf(child))}
				{/each}
			{/if}
		{/each}

		{#if loadedForDictation.length > 0 && !hasDictationParent}
			{#each loadedForDictation as child (child.option.id)}
				{@render dictationBranch(child, dressOf(child))}
			{/each}
		{/if}
	</ModelsSection>
{/if}

{#if favorites.length > 0}
	<!-- Favorites come first; the sections below skip them -->
	<ModelsSection label="Favorites" persistKey="favorites" revealChevronOnHover sticky>
		{#each favorites as item (`fav-${item.option.id}`)}
			{@render render(item, dressOf(item))}
		{/each}
	</ModelsSection>
{/if}

{#if downloadEntries.length > 0}
	<p class={headerClass} style={headerStyle}>Downloading</p>

	{#each downloadEntries as entry (entry.repoWithTag)}
		<ModelsSelectorDownloadItem
			{entry}
			onRequestCancel={requestCancel}
			{showOrgName}
			sidecars={modelsStore.status.getDraftSidecars(repoOf(entry.repoWithTag))}
		/>
	{/each}
{/if}

{#snippet localRows()}
	{@render listRows(
		localGroups.available.flatMap((group) => group.items),
		'local'
	)}

	{#if hasMoreLocal}
		<div bind:this={sentinelEl} aria-hidden="true" class="h-px"></div>
	{/if}
{/snippet}

<!-- the server's own models are listed as they are, since there is no other provider yet to tell
     them from; with favorites or loaded models above, they sit in a section of their own, as
     those do -->
{#if groups.available.length > 0}
	{#if favorites.length > 0 || loaded.length > 0}
		<ModelsSection label="Other models" persistKey={LOCAL_BACKEND_ID} revealChevronOnHover sticky>
			{@render localRows()}
		</ModelsSection>
	{:else}
		{@render localRows()}
	{/if}
{/if}

<DialogConfirmation
	cancelText={VOICE_DICTATION_SWITCH_TEXT.CANCEL}
	confirmText={VOICE_DICTATION_SWITCH_TEXT.CONFIRM}
	description={VOICE_DICTATION_SWITCH_TEXT.BODY(pendingDictation?.option.model ?? '')}
	onCancel={() => (dictationOpen = false)}
	onConfirm={confirmDictationSwitch}
	open={dictationOpen}
	title={VOICE_DICTATION_SWITCH_TEXT.TITLE}
/>

<DialogConfirmDownload
	action={ModelDownloadConfirmAction.CANCEL}
	onClose={() => (cancelOpen = false)}
	onConfirm={() => void modelsStore.status.cancelDownload(pendingCancel)}
	open={cancelOpen}
	repoWithTag={pendingCancel}
/>
