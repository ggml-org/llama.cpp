<script lang="ts">
	import ModelLoadHighlight from '../ModelLoadHighlight.svelte';
	import ModelsSelectorReasoning from './ModelsSelectorReasoning.svelte';
	import ModelsSelectorReasoningBadge from './ModelsSelectorReasoningBadge.svelte';
	import { buttonVariants } from '@ggml-org/llama-ui/ui/button';
	import * as DropdownMenu from '@ggml-org/llama-ui/ui/dropdown-menu';
	import * as Tooltip from '@ggml-org/llama-ui/ui/tooltip';
	import {
		DropdownMenuSearchable,
		ModelId,
		ModelsSelectorList,
		ModelsSelectorOption
	} from '#lib/components/app/index.ts';
	import {
		CHAT_FORM_CONTROL_TEXT_CLASS,
		CHAT_FORM_PANEL_GAP_PX,
		MODEL_ICON,
		MODEL_TRIGGER_CLEAR_CLASS,
		MODEL_TRIGGER_CONTENT_CLASS,
		MODEL_TRIGGER_PADDING_CLASS
	} from '#lib/constants/index.ts';
	import { KeyboardKey, ServerModelStatus } from '#lib/enums/index.ts';
	import type { UseModelsSelectorReturn } from '#lib/hooks/use-models-selector.svelte.ts';
	import { ModelsService } from '#lib/services/models.service.ts';
	import { modelsStore, uiStore } from '#lib/stores/index.ts';
	import type { ModelOption, ModelRowDress, ModelSidecarBadge } from '#lib/types/models.js';
	import type { ModelItem } from '#lib/utils/index.ts';
	import {
		chatFormCardAnchor,
		isDefaultOrgModel,
		modelLoadFraction,
		repoOf,
		sideOffsetToChatFormBottom
	} from '#lib/utils/index.ts';

	interface Props {
		/** The selector state this shell renders; the owner derives it once. */
		ms: UseModelsSelectorReturn;
		currentModel?: string | null;
		disabled?: boolean;
		/** Model id the list highlights from the keyboard; the owner tracks it. */
		highlightedId?: string | null;
		/** Bind the menu's open state, so the owner sees the close too. */
		open?: boolean;
		showOrgName?: boolean;
		/** Draft badges on the trigger's model; the list keeps them regardless. */
		showTriggerBadges?: boolean;
		onHighlight?: (id: string | null) => void;
		onManageModels?: () => void;
		onModelKeyAction?: (modelId: string, unload: boolean) => void;
		onSearchKeyDown?: (event: KeyboardEvent) => void;
		/** The chat's reasoning effort in place of the manager entry at the foot. */
		showReasoning?: boolean;
		/** The trigger's look: clear under the chat form, a secondary button beside a message. */
		triggerVariant?: 'ghost' | 'secondary';
	}

	let {
		currentModel = null,
		disabled = false,
		highlightedId = null,
		ms,
		onHighlight,
		onManageModels,
		onModelKeyAction,
		onSearchKeyDown,
		open = $bindable(false),
		showOrgName = false,
		showReasoning = false,
		showTriggerBadges = false,
		triggerVariant = 'ghost'
	}: Props = $props();

	// clear means no fill and no blur at rest, so it shows the colour behind it
	const triggerClass = $derived(
		buttonVariants({
			class: [
				CHAT_FORM_CONTROL_TEXT_CLASS,
				MODEL_TRIGGER_PADDING_CLASS,
				triggerVariant === 'ghost' ? MODEL_TRIGGER_CLEAR_CLASS : undefined
			],
			size: 'xs',
			variant: triggerVariant
		})
	);

	let triggerRef = $state<HTMLElement | null>(null);
	// under the chat form the menu opens upward, its bottom edge level with the form's
	const formOffset = $derived(open ? sideOffsetToChatFormBottom(triggerRef) : undefined);
	// inside the form's card it opens clear of the card, under it or above it
	const cardAnchor = $derived(open ? chatFormCardAnchor(triggerRef) : null);

	const selectedOption = $derived(ms.getDisplayOption());
	const empty = $derived(
		ms.isEmpty && !modelsStore.status.getDownloadEntries().some((entry) => !entry.isPaused)
	);
	const triggerModel = $derived(selectedOption?.model ?? null);

	let triggerStatus = $derived(
		triggerModel
			? modelsStore.routerModels.find((m) => m.id === triggerModel)?.status?.value
			: undefined
	);
	let triggerLoading = $derived(
		!!triggerModel &&
			(triggerStatus === ServerModelStatus.LOADING ||
				modelsStore.status.isOperationInProgress(triggerModel))
	);
	let triggerLoadPercent = $derived(
		triggerModel && triggerLoading
			? Math.round(modelLoadFraction(modelsStore.status.getLoadProgress(triggerModel)) * 100)
			: 0
	);

	/** Draft sidecar as it reads in the trigger tooltip, with its own quant. */
	function draftSidecarLabel(baseModel: string, badge: ModelSidecarBadge): string {
		const baseRepo = repoOf(baseModel);

		// a sidecar of the model's own repo reads as a bare tag, a foreign one keeps its id
		if (badge.repo === baseRepo) {
			return `${badge.kind.toUpperCase()}${badge.quant ? `:${badge.quant}` : ''}`;
		}

		return ModelsService.buildDownloadTag(badge.repo, badge.quant, badge.kind);
	}

	/** Raw id of the selected model, plus every draft sidecar it pulls. */
	function triggerTooltipLabel(option: ModelOption): string {
		const drafts = (option.draftSidecars ?? []).map((badge) =>
			draftSidecarLabel(option.model, badge)
		);

		return [option.model, ...drafts].join(' + ');
	}

	function handleManageModels() {
		open = false;

		// let the menu finish closing before the models page takes focus
		setTimeout(() => (onManageModels ? onManageModels() : uiStore.openModelsManager()), 0);
	}
</script>

{#snippet selectorTriggerInner()}
	<span class="{MODEL_TRIGGER_CONTENT_CLASS} flex min-w-0 items-center gap-0.5">
		{#if selectedOption}
			<ModelId
				class="min-w-0 overflow-hidden"
				draftSidecars={showTriggerBadges ? selectedOption.draftSidecars : []}
				hideOrgName={!showOrgName || isDefaultOrgModel(selectedOption.model)}
				hideQuantization={!showTriggerBadges}
				hideTags
				modelId={selectedOption.model}
				showDraftQuant
			/>

			<!-- in the model's column -->
			{#if showReasoning}
				<ModelsSelectorReasoningBadge />
			{/if}
		{:else}
			<span class="min-w-0 font-medium">Select model</span>
		{/if}
	</span>

	<!-- just the model's name: the chat form shows its loading spinner where the context gauge sits -->

	{#if triggerLoading}
		<ModelLoadHighlight percent={triggerLoadPercent} />
	{/if}
{/snippet}

{#snippet modelOption(item: ModelItem, dress: ModelRowDress)}
	{@const { option } = item}
	{@const isSelected = currentModel === option.model || ms.activeId === option.id}
	{@const isHighlighted = option.id === highlightedId}
	{@const isFav = ms.isFavorite(option.model)}

	<ModelsSelectorOption
		baseOrgAvatar={dress.baseOrgAvatar}
		hideOrgName={dress.hideOrgName}
		{isFav}
		{isHighlighted}
		{isSelected}
		onKeyDown={(event) => {
			if (event.key === KeyboardKey.ENTER || event.key === KeyboardKey.SPACE) {
				event.preventDefault();
				onModelKeyAction?.(option.id, event.altKey);
			}
		}}
		onMouseEnter={() => onHighlight?.(option.id)}
		onSelect={ms.handleSelect}
		{option}
		standalone={dress.standalone ?? false}
	/>
{/snippet}

<DropdownMenu.Root bind:open onOpenChange={ms.handleOpenChange}>
	<!-- focus coming back from the menu after a pick shows no tooltip; a keyboard's still does -->
	<Tooltip.Root ignoreNonKeyboardFocus>
		<Tooltip.Trigger>
			<!-- prevent another nested button element -->
			{#snippet child({ props })}
				<DropdownMenu.Trigger
					{...props}
					bind:ref={triggerRef}
					class={[
						triggerClass,
						'relative max-md:h-8 max-md:px-2.25 max-md:text-body-sm',
						!ms.isCurrentModelInCache
							? 'border-line-danger-soft bg-surface-danger !text-fg-danger hover:bg-surface-danger/80'
							: 'text-foreground',
						open && 'text-foreground',
						'max-w-[min(calc(100vw-4rem) md:max-w-[min(calc(100cqw-9rem),25rem)]'
					]}
					disabled={disabled || ms.updating}
				>
					{@render selectorTriggerInner()}
				</DropdownMenu.Trigger>
			{/snippet}
		</Tooltip.Trigger>

		{#if selectedOption}
			<Tooltip.Content>
				<p class="font-mono">{triggerTooltipLabel(selectedOption)}</p>
			</Tooltip.Content>
		{/if}
	</Tooltip.Root>

	<!-- the details drawer opens over the menu: the menu stays open under its backdrop -->
	<DropdownMenu.Content
		align="end"
		class="flex w-full flex-col overflow-hidden md:min-w-80 md:w-md max-w-[calc(100vw-2rem)] p-0! max-h-[min(40rem,calc(var(--bits-dropdown-menu-content-available-height)-1rem))]"
		customAnchor={cardAnchor}
		data-under-details={uiStore.isModelDetailsOpen || undefined}
		onCloseAutoFocus={(event) => {
			// bits-ui re-mounts the focus scope when the drawer opens or closes, so this runs with the menu still open; trigger focus would show its tooltip
			if (open) event.preventDefault();
		}}
		onFocusOutside={(event) => {
			if (uiStore.isModelDetailsOpen) event.preventDefault();
		}}
		onInteractOutside={(event) => {
			if (uiStore.isModelDetailsOpen) event.preventDefault();
		}}
		onOpenAutoFocus={(event) => event.preventDefault()}
		side={formOffset === undefined ? undefined : 'top'}
		sideOffset={cardAnchor ? CHAT_FORM_PANEL_GAP_PX : formOffset}
	>
		<DropdownMenuSearchable
			emptyMessage={ms.emptyMessage}
			footer={showReasoning || uiStore.isModelsManagerShown ? pickerFooter : undefined}
			isEmpty={empty && ms.isCurrentModelInCache}
			onSearchChange={(v) => ms.setSearchTerm(v)}
			{onSearchKeyDown}
			placeholder="Search models..."
			scrollport
			searchClass="bg-transparent"
			searchValue={ms.searchTerm}
		>
			<!-- Option list; the search header sticks to the top of the list's scrollport, and
		     the footer stays under it. -->
			{@render pickerContent('px-1.5')}
		</DropdownMenuSearchable>
	</DropdownMenu.Content>
</DropdownMenu.Root>

<!-- the reasoning effort when the model has one; otherwise the way into the full manager, which hides with the
manager's other entry points -->
{#snippet pickerFooter()}
	{#if showReasoning}
		<ModelsSelectorReasoning />
	{:else}
		<!-- the same inset and padding as the rows above, so the foot reads as part of the list -->
		<DropdownMenu.Group class="px-1.5">
			<DropdownMenu.Item class="gap-2 p-2" onSelect={handleManageModels}>
				<MODEL_ICON class="size-icon-md shrink-0 text-muted-foreground" />

				Manage models
			</DropdownMenu.Item>
		</DropdownMenu.Group>
	{/if}
{/snippet}

{#snippet pickerContent(listClass: string)}
	<div class={['models-list', listClass]}>
		{#if !ms.isCurrentModelInCache && currentModel && !modelsStore.status.isDownloadInProgress(currentModel)}
			<!-- Show unavailable model as first option (disabled) -->
			<button
				aria-disabled="true"
				aria-selected="true"
				class="flex w-full cursor-not-allowed items-center bg-surface-danger p-2 text-left text-body-sm text-fg-danger"
				disabled
				role="option"
				type="button"
			>
				<ModelId
					class="flex-1"
					hideOrgName={!showOrgName}
					hideQuantization
					modelId={currentModel}
				/>

				<span class="ml-2 text-caption whitespace-nowrap opacity-70">(not available)</span>
			</button>
		{/if}

		{#if empty}
			<p class="px-4 py-3 text-body-sm text-muted-foreground">{ms.emptyMessage}</p>
		{/if}

		<ModelsSelectorList
			activeId={ms.activeId}
			{currentModel}
			favorites={ms.favoriteItems}
			groups={ms.groupedFilteredOptions}
			loaded={ms.loadedItems}
			onSelect={ms.handleSelect}
			renderOption={modelOption}
			{showOrgName}
		/>
	</div>
{/snippet}

<style>
	/* bits-ui copies the content z-index to its floating wrapper only on mount, and the drawer portal is inserted before the wrapper, so at equal z-50 the menu covers the drawer; lower the wrapper while the drawer is open */
	:global([data-bits-floating-content-wrapper]:has(> [data-under-details])) {
		z-index: 40 !important;
	}
</style>
