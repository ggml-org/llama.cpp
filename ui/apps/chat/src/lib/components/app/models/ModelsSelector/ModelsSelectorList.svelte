<script lang="ts">
	import ModelsSelectorDownloadItem from './ModelsSelectorDownloadItem.svelte';
	import ModelsSelectorModelRow from './ModelsSelectorModelRow.svelte';
	import { Mic } from '@lucide/svelte';
	import { DialogConfirmation, DialogConfirmDownload } from '#lib/components/app/dialogs/index.ts';
	import { GroupedList, ModelAvatar, ModelsSelectorOption } from '#lib/components/app/index.ts';
	import {
		MODEL_ROW_WINDOW,
		MODELS_SELECTOR_FAMILY_HEADING_CLASS,
		SELECTOR_GROUP_STICKY_OFFSET,
		SETTINGS_KEYS,
		VOICE_DICTATION_SWITCH_TEXT
	} from '#lib/constants/index.ts';
	import { ModelDownloadConfirmAction } from '#lib/enums/index.ts';
	import { modelsStore, settingsStore, voiceStore } from '#lib/stores/index.ts';
	import type { ModelRowDress } from '#lib/types/models.js';
	import type { ModelOption } from '#lib/types/models.js';
	import {
		type GroupedModelOptions,
		groupModelFamilies,
		type ModelFamilyGroup,
		type ModelItem,
		type ModelItemGroup,
		modelItemGroups,
		modelsUnderSharedFamilies,
		NO_SHARED_FAMILY_MODELS,
		repoOf,
		windowLocalGroups
	} from '#lib/utils/index.ts';
	import { SvelteSet } from 'svelte/reactivity';

	interface Props {
		groups: GroupedModelOptions;
		currentModel: string | null;
		activeId: string | null;
		sectionHeaderClass?: string;
		onSelect: (modelId: string) => void;
		/**
		 * One file of a model: hung under the line naming it, or standing on its own when it is that
		 * model's only file, which the dress says.
		 */
		renderOption?: import('svelte').Snippet<[ModelItem, ModelRowDress]>;
		/** Favorite models of every backend, listed after the loaded ones. */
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
	 * avatar; the org name follows the setting on every row. A model with one file has no line
	 * above it either, so its row says the model itself.
	 */
	function dressOf(item: ModelItem, standalone = false): ModelRowDress {
		const grouped = groupedIds.has(item.option.id);

		return { baseOrgAvatar: !grouped, hideOrgName: !showOrgName, standalone };
	}

	/** The files a model's line stands over, which each get a row of their own. */
	function filesOf(group: ModelItemGroup): ModelOption[] {
		return group.items.map((item) => item.option);
	}

	// the list holds models with the files they come in, so one model is one line with its quants
	// under it rather than a line per file
	// the conversation's model leads the list, wherever it would otherwise sit, and the rows below
	// leave it out
	// every model the lists hold, once each: the conversation's and the dictation's are found here
	// wherever they would otherwise sit, loaded or not
	const allGroups = $derived.by(() => {
		const seen = new SvelteSet<string>();

		return modelItemGroups(
			[...loaded, ...favorites, ...groups.available.flatMap((group) => group.items)].filter(
				(item) => !seen.has(item.option.id) && seen.add(item.option.id)
			)
		);
	});
	const selectedGroup = $derived(
		currentModel
			? (allGroups.find((group) =>
					group.items.some((item) => item.option.model === currentModel)
				) ?? null)
			: null
	);
	const isSelected = (group: ModelItemGroup) => group.key === selectedGroup?.key;
	// a model that only transcribes dictation hangs under the conversation's own model, whose
	// microphone it serves; a model the conversation chats with stays with the chat models, even when
	// one of its files also takes the dictation
	const isDictationOnly = (group: ModelItemGroup) =>
		!group.items.some((item) => item.option.model === currentModel) &&
		group.items.some((item) => item.option.model === voiceStore.dictationModel);
	const isUp = (group: ModelItemGroup) =>
		group.items.some((item) => modelsStore.isModelRunning(item.option.model));
	let isSelectedUp = $derived(currentModel !== null && modelsStore.isModelRunning(currentModel));
	// it hangs there loaded or not, so the conversation's model shows what its microphone will use;
	// only one that is up while the conversation's model is not stays an ordinary loaded row,
	// since nothing loaded is there for it to hang off
	let dictationChildren = $derived(
		selectedGroup
			? allGroups.filter((group) => isDictationOnly(group) && (isSelectedUp || !isUp(group)))
			: []
	);
	// the rows below leave out what the conversation's model already shows
	const isInSelected = (group: ModelItemGroup) =>
		isSelected(group) || dictationChildren.some((child) => child.key === group.key);
	const favoriteGroups = $derived(
		modelItemGroups(favorites).filter((group) => !isInSelected(group))
	);
	let loadedRest = $derived(modelItemGroups(loaded).filter((group) => !isInSelected(group)));
	// a model's files stay folded under its line until it is opened: the models opened, by the key
	// of their group
	const opened = new SvelteSet<string>();

	function toggleFolded(key: string): void {
		if (opened.has(key)) opened.delete(key);
		else opened.add(key);
	}

	/** The file a folded line wears, and a click on it picks: the conversation's, else one that is up, else the first. */
	function badgeFileOf(group: ModelItemGroup): ModelOption | null {
		const files = filesOf(group);

		return (
			files.find((file) => file.model === currentModel) ??
			files.find((file) => modelsStore.isModelRunning(file.model)) ??
			files[0] ??
			null
		);
	}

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

{#snippet familyHeading({ group: family }: { group: ModelFamilyGroup<ModelItemGroup> })}
	<!-- a family of one needs no heading: the row below says all the heading would, and the row
	     dresses for the absence (its base org's avatar, no org name in its id) -->
	{#if family.entries.length > 1}
		<div class={MODELS_SELECTOR_FAMILY_HEADING_CLASS}>
			<ModelAvatar
				option={family.entries[0].base.option}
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

{#snippet fileRow(item: ModelItem, dress: ModelRowDress, onPick?: (item: ModelItem) => void)}
	{#if onPick}
		<ModelsSelectorOption
			baseOrgAvatar={dress.baseOrgAvatar}
			hideOrgName={dress.hideOrgName}
			isFav={modelsStore.isFavorite(item.option.model)}
			isHighlighted={false}
			isSelected={false}
			onKeyDown={() => {}}
			onMouseEnter={() => {}}
			onSelect={() => onPick(item)}
			option={item.option}
			standalone={dress.standalone ?? false}
		/>
	{:else}
		{@render render(item, dress)}
	{/if}
{/snippet}

{#snippet quantRows(
	group: ModelItemGroup,
	dress: ModelRowDress,
	onPick?: (item: ModelItem) => void,
	hasChild = false
)}
	<!-- the files hang off the line naming their model, joined to it by a rail down the gutter its
	     avatar sits above: the quant and its drafts are all these rows say, the name is above -->
	{#each group.items as item, i (item.option.id)}
		<div class="relative pl-7" data-slot="model-quant-branch">
			<!-- a curved elbow into each file, as the dictation model's; the rail runs on past it
			     while more rows hang below -->
			<span
				aria-hidden="true"
				class="absolute top-0 left-4.5 h-4.5 w-2 rounded-bl-md border-b border-l border-border/70"
			></span>

			{#if i < group.items.length - 1}
				<span aria-hidden="true" class="absolute top-0 bottom-0 left-4.5 w-px bg-border/70"></span>
			{/if}

			{#if hasChild && item.option.model === currentModel}
				<!-- the dictation model hangs off the file the conversation chats with, a level
				     further in -->
				<div class="relative">
					{@render fileRow(item, { ...dress, standalone: false }, onPick)}

					{@render childRail()}
				</div>

				{@render dictationNodes()}
			{:else}
				{@render fileRow(item, { ...dress, standalone: false }, onPick)}
			{/if}
		</div>
	{/each}
{/snippet}

{#snippet modelGroup(
	group: ModelItemGroup,
	dress: ModelRowDress,
	onPick?: (item: ModelItem) => void,
	hasChild = false
)}
	{@const files = filesOf(group)}
	{@const expanded = opened.has(group.key)}

	{#if files.length > 1}
		<!-- a model that comes in several files is one line naming it, with the files under it; one
		     file needs no such pair, its own row says the name and the quant alike -->
		<div class="relative">
			<ModelsSelectorModelRow
				badgeFile={badgeFileOf(group)}
				baseOrgAvatar={dress.baseOrgAvatar}
				{expanded}
				hideOrgName={dress.hideOrgName}
				isFav={modelsStore.isFavorite(group.base.option.model)}
				models={files}
				onSelect={() => {
					const file = badgeFileOf(group) ?? group.base.option;
					const item = group.items.find((entry) => entry.option.id === file.id) ?? group.base;

					if (onPick) onPick(item);
					else onSelect(item.option.id);
				}}
				onToggle={() => toggleFolded(group.key)}
				option={group.base.option}
			/>

			<!-- folded, the line still has the dictation node hanging off it -->
			{#if !expanded && hasChild}
				{@render childRail()}
			{/if}
		</div>

		{#if expanded}
			{@render quantRows(group, dress, onPick, hasChild)}
		{:else if hasChild}
			{@render dictationNodes()}
		{/if}
	{:else}
		<div class="relative">
			{@render fileRow(group.base, dressOf(group.base, true), onPick)}

			{#if hasChild}
				{@render childRail()}
			{/if}
		</div>

		{#if hasChild}
			{@render dictationNodes()}
		{/if}
	{/if}
{/snippet}

{#snippet dictationNodes()}
	{#each dictationChildren as child (child.key)}
		{@render dictationBranch(child, dressOf(child.base))}
	{/each}
{/snippet}

{#snippet childRail()}
	<span aria-hidden="true" class="absolute top-1/2 bottom-0 left-4.5 w-px bg-border/70"></span>
{/snippet}

{#snippet listItem({
	depth,
	entry
}: {
	depth: number;
	entry: ModelItemGroup & { nested?: boolean };
})}
	<!-- a family of one has no heading, so its model stands level with the rest rather than under
	     a heading that is not there -->
	<div style="padding-left: {entry.nested ? depth * 16 : 0}px">
		{@render modelGroup(entry, dressOf(entry.base))}
	</div>
{/snippet}

{#snippet listRows(models: ModelItemGroup[], prefix: string)}
	{#if groupedByFamily}
		<GroupedList
			group={familyHeading}
			groups={groupModelFamilies(models, (model) => model.base.option.model).map((family) => ({
				entries: family.entries.map((entry) => ({
					...entry,
					nested: family.entries.length > 1
				})),
				group: family,
				key: `${prefix}-${family.key}`
			}))}
			initialCollapsed={modelsStore.collapsedGroupsUnder(prefix)}
			item={listItem}
			keyOf={(model) => `${prefix}-${model.key}`}
			onCollapsedChange={(key, collapsed) => modelsStore.setGroupCollapsed(prefix, key, collapsed)}
			stickyStyle={SELECTOR_GROUP_STICKY_OFFSET}
		/>
	{:else}
		<GroupedList item={listItem} items={models} keyOf={(model) => `${prefix}-${model.key}`} />
	{/if}
{/snippet}

{#snippet dictationBranch(group: ModelItemGroup, dress: ModelRowDress)}
	<!-- the model that transcribes for this conversation hangs off the line of the model it serves:
	     it is there for the microphone rather than to chat with, and taking one of its files as the
	     conversation's model is asked about first -->
	<div class="relative pl-11" data-slot="model-dictation-branch">
		<!-- the elbow into the microphone that says why this model hangs here, at the height of its
		     own row -->
		<span
			aria-hidden="true"
			class="absolute top-0 left-4.5 h-4.5 w-2 rounded-bl-md border-b border-l border-border/70"
		></span>

		<Mic
			aria-hidden="true"
			class="absolute top-4.5 left-8 size-icon-sm -translate-y-1/2 text-muted-foreground"
		/>

		{@render modelGroup(group, dress, requestDictationSwitch)}
	</div>
{/snippet}

{#snippet defaultOption(item: ModelItem, dress: ModelRowDress)}
	{@const { option } = item}
	{@const isSelected = currentModel === option.model || activeId === option.id}
	{@const isFav = modelsStore.isFavorite(option.model)}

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
		standalone={dress.standalone ?? false}
	/>
{/snippet}

<!-- one list without headings, in the order of what matters now: the conversation's model, the
     models that are up, the favorites, then the rest. Each part leaves out what one above shows -->
{#if selectedGroup}
	{@render modelGroup(
		selectedGroup,
		dressOf(selectedGroup.base),
		undefined,
		dictationChildren.length > 0
	)}
{/if}

{#each loadedRest as group (group.key)}
	{@render modelGroup(group, dressOf(group.base))}
{/each}

{#each favoriteGroups as group (`fav-${group.key}`)}
	{@render modelGroup(group, dressOf(group.base))}
{/each}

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
		modelItemGroups(localGroups.available.flatMap((group) => group.items)).filter(
			(group) => !isInSelected(group)
		),
		'local'
	)}

	{#if hasMoreLocal}
		<div bind:this={sentinelEl} aria-hidden="true" class="h-px"></div>
	{/if}
{/snippet}

<!-- the server's own models are listed as they are, since there is no other provider yet to tell
     them from -->
{#if groups.available.length > 0}
	{@render localRows()}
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
