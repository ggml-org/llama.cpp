<script lang="ts">
	import ModelLoadHighlight from '../ModelLoadHighlight.svelte';
	import ModelsSelectorReasoningBadge from './ModelsSelectorReasoningBadge.svelte';
	import { buttonVariants } from '@ggml-org/llama-ui/ui/button';
	import * as Tooltip from '@ggml-org/llama-ui/ui/tooltip';
	import { Loader2 } from '@lucide/svelte';
	import {
		ChatFormActionReasoning,
		ModelId,
		ModelsSelectorDropdown,
		ModelsSelectorSheet
	} from '#lib/components/app/index.ts';
	import {
		CHAT_FORM_CONTROL_TEXT_CLASS,
		CHAT_FORM_KEY_SURFACE_CLASS,
		DROPDOWN_MENU_CONTENT_SEARCH_SELECTOR,
		MODEL_ICON,
		MODEL_TRIGGER_CLEAR_CLASS,
		MODEL_TRIGGER_CONTENT_CLASS,
		MODEL_TRIGGER_PADDING_CLASS,
		MODELS_SHEET_QUICK_COUNT,
		SETTINGS_KEYS
	} from '#lib/constants/index.ts';
	import { KeyboardKey, ServerModelStatus } from '#lib/enums/index.ts';
	import { useChatFormModel } from '#lib/hooks/use-chat-form-model.svelte.ts';
	import { useModelsSelector } from '#lib/hooks/use-models-selector.svelte.ts';
	import {
		deviceStore,
		modelsStore,
		serverStore,
		settingsStore,
		uiStore,
		voiceStore
	} from '#lib/stores/index.ts';
	import { isDefaultOrgModel, modelLoadFraction, pickQuickModels } from '#lib/utils/index.ts';
	import { untrack } from 'svelte';

	interface Props {
		/** Model to show, when the caller owns it, e.g. the model of one message. */
		currentModel?: string | null;
		disabled?: boolean;
		forceForegroundText?: boolean;
		onModelChange?: (modelId: string, modelName: string) => Promise<boolean> | boolean | void;
		/** The chat's reasoning effort at the foot of the picker (the chat form's selector). */
		showReasoning?: boolean;
		/** The trigger's look: clear under the chat form, a secondary button beside a message. */
		triggerVariant?: 'ghost' | 'secondary';
		useGlobalSelection?: boolean;
	}

	let {
		currentModel = null,
		disabled = false,
		forceForegroundText = false,
		onModelChange,
		showReasoning = false,
		triggerVariant = 'ghost',
		useGlobalSelection = false
	}: Props = $props();

	// a phone opens the picker in a drawer, a desktop keeps the anchored dropdown
	let isMobile = $derived(deviceStore.isMobile);

	// clear means no fill and no blur at rest, so it shows the colour behind it; in a phone's chat
	// form the trigger is a key like the + beside it
	const triggerClass = $derived(
		buttonVariants({
			class: [
				CHAT_FORM_CONTROL_TEXT_CLASS,
				MODEL_TRIGGER_PADDING_CLASS,
				triggerVariant !== 'ghost'
					? undefined
					: isMobile
						? CHAT_FORM_KEY_SURFACE_CLASS
						: MODEL_TRIGGER_CLEAR_CLASS
			],
			size: 'xs',
			variant: triggerVariant
		})
	);

	// one setting for every model id in the selector: the trigger, the dropdown's rows and the
	// sheet's. A phone, where the selector is narrow, needs its own setting too; raw model names
	// already carry the org, so the name stays out of their way
	let showOrgName = $derived(
		settingsStore.config[SETTINGS_KEYS.SHOW_RAW_MODEL_NAMES] !== true &&
			(settingsStore.config[SETTINGS_KEYS.SHOW_MODEL_ORG_NAME] ?? false) &&
			(!isMobile || settingsStore.config[SETTINGS_KEYS.SHOW_MODEL_ORG_NAME_ON_MOBILE] === true)
	);
	let isOffline = $derived(!!serverStore.error);

	// the button carries the model's name alone unless asked for more: quantization and draft
	// badges as a pair, the list keeps them regardless
	let showTriggerBadges = $derived(
		(settingsStore.config[SETTINGS_KEYS.SHOW_MODEL_BADGES_IN_SELECTOR] ?? false) === true
	);

	/** A phone's trigger: a finger's size, and the body text a phone reads. */
	const MODEL_TRIGGER_PHONE_CLASS = $derived([
		'relative max-md:gap-1.5 max-md:text-body-sm',
		// as a key of the chat form it is as tall and as round as the keys beside it
		triggerVariant === 'ghost'
			? 'max-md:h-9 max-md:rounded-full max-md:px-3.5'
			: 'max-md:h-8 max-md:px-2.25'
	]);

	let isOpen = $state(false);
	let highlightedId = $state<string | null>(null);

	const formModel = useChatFormModel();

	// the store's pick wins while it differs from the conversation's model: the
	// trigger follows the model the user just picked, whose load state and
	// progress it reports, not the one the last answer came from
	let selectorModel = $derived.by(() => {
		const storeModel = modelsStore.selectedModelName;

		if (storeModel && storeModel !== formModel.conversationModel) {
			return storeModel;
		}

		return formModel.conversationModel;
	});

	// the caller's model comes first, then the pick, then the conversation's
	let displayModel = $derived(currentModel ?? selectorModel);

	const ms = useModelsSelector({
		currentModel: () => displayModel,
		onModelChange: () => onModelChange,
		onOpenChange: (open) => {
			isOpen = open;
			highlightedId = null;
		},
		useGlobalSelection: () => useGlobalSelection
	});

	const selectedOption = $derived(ms.getDisplayOption());

	// the models in reach on a phone: the chat's, the dictation's, the loaded ones, favorites,
	// then the recently picked
	let quickItems = $derived(
		pickQuickModels({
			activeId: ms.activeId,
			dictationModel: voiceStore.dictationModel,
			favoriteIds: modelsStore.favoriteRepoIds,
			limit: MODELS_SHEET_QUICK_COUNT,
			// the Loaded section takes a model's whole family, so of its items only the files that
			// are actually running are loaded for the quick list
			loadedIds: new Set(
				ms.loadedItems
					.filter((item) => modelsStore.isModelLoaded(item.option.model))
					.map((item) => item.option.id)
			),
			options: ms.options.filter((option) => !modelsStore.isHidden(option.id)),
			recentIds: modelsStore.recentModelIds
		})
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

	$effect(() => {
		void ms.searchTerm;
		highlightedId = null;
	});

	// Keyboard navigation follows the on-screen row order, not the flat option list order.
	let visualOrder = $derived.by(() => {
		const order: string[] = [];

		for (const item of ms.favoriteItems) order.push(item.option.id);
		for (const group of ms.groupedFilteredOptions.available) {
			for (const item of group.items) order.push(item.option.id);
		}

		return order;
	});

	let highlightedIndex = $derived(highlightedId ? visualOrder.indexOf(highlightedId) : -1);

	function moveHighlight(direction: 1 | -1) {
		const len = visualOrder.length;

		if (len === 0) {
			highlightedId = null;

			return;
		}

		let index = highlightedIndex;

		if (index === -1) {
			index = direction === 1 ? 0 : len - 1;
		} else {
			index = (index + direction + len) % len;
		}

		highlightedId = visualOrder[index];
	}

	// Alt+Enter only unloads and keeps the picker open.
	async function handleModelKeyAction(modelId: string, unload: boolean) {
		if (!unload) {
			void ms.handleSelect(modelId);

			return;
		}

		const status = modelsStore.getModelStatus(modelId);

		if (status === ServerModelStatus.LOADING) return;

		await modelsStore.status.unload(modelId);
	}

	function handleSearchKeyDown(event: KeyboardEvent) {
		if (event.isComposing) return;

		if (event.key === KeyboardKey.ARROW_DOWN) {
			event.preventDefault();
			moveHighlight(1);
		} else if (event.key === KeyboardKey.ARROW_UP) {
			event.preventDefault();
			moveHighlight(-1);
		} else if (event.key === KeyboardKey.ENTER) {
			event.preventDefault();

			if (highlightedId) {
				void handleModelKeyAction(highlightedId, event.altKey);
			} else if (visualOrder.length > 0) {
				highlightedId = visualOrder[0];
			}
		}
	}

	// the details drawer's chat actions finish the pick, so an open picker closes too
	$effect(() => {
		if (!uiStore.modelsSelectorCloseSignal) return;

		untrack(() => {
			if (isOpen) ms.handleOpenChange(false);
		});
	});

	// bits-ui auto-focuses the opened content, which can yank the page scroll: the
	// content prevents that and this focuses the search input instead
	$effect(() => {
		if (!isOpen || isMobile) return;

		let frames = 0;
		let handle = requestAnimationFrame(function focusSearch() {
			const input = document.querySelector<HTMLElement>(DROPDOWN_MENU_CONTENT_SEARCH_SELECTOR);

			if (input) {
				input.focus({ preventScroll: true });

				return;
			}

			if (frames++ < 20) handle = requestAnimationFrame(focusSearch);
		});

		return () => cancelAnimationFrame(handle);
	});

	export function open() {
		ms.handleOpenChange(true);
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

<!-- a server still starting, before any model is known -->
{#if serverStore.isConnecting && ms.options.length === 0}
	<div class="flex items-center gap-2 text-caption text-muted-foreground" role="status">
		<Loader2 class="size-icon-sm animate-spin" />

		Connecting...
	</div>
{:else if ms.loading && ms.options.length === 0 && ms.isMultiModel}
	<div class="flex items-center gap-2 text-caption text-muted-foreground">
		<Loader2 class="size-icon-sm animate-spin" />

		Loading models...
	</div>
{:else if ms.options.length === 0 && ms.isMultiModel}
	{#if displayModel}
		<span
			class="inline-flex items-center gap-1.5 rounded-sm bg-muted-foreground/10 px-1.5 py-1 text-caption text-muted-foreground"
			style="max-width: min(calc(100cqw - 10rem), 48rem)"
		>
			<MODEL_ICON class="size-icon-sm shrink-0" />
		</span>
	{:else}
		<span class="text-caption text-muted-foreground">No models yet.</span>
	{/if}
{:else if ms.isMultiModel}
	{#if isMobile}
		<button
			class={[triggerClass, MODEL_TRIGGER_PHONE_CLASS]}
			disabled={disabled || ms.updating}
			onclick={() => ms.handleOpenChange(true)}
			style="max-width: min(calc(100vw-4rem), 32rem)"
			type="button"
		>
			{@render selectorTriggerInner()}
		</button>

		<ModelsSelectorSheet
			bind:open={isOpen}
			activeId={ms.activeId}
			emptyMessage={ms.emptyMessage}
			favoriteItems={ms.favoriteItems}
			groups={ms.groupedFilteredOptions}
			hideOrgName={!showOrgName}
			{highlightedId}
			isEmpty={ms.isEmpty && ms.isCurrentModelInCache}
			loadedItems={ms.loadedItems}
			onOpenChange={ms.handleOpenChange}
			onSearchChange={(v) => ms.setSearchTerm(v)}
			onSearchKeyDown={handleSearchKeyDown}
			onSelect={ms.handleSelect}
			{quickItems}
			searchTerm={ms.searchTerm}
			{showReasoning}
			unavailableModel={ms.isCurrentModelInCache ? null : displayModel}
		/>
	{:else}
		<ModelsSelectorDropdown
			bind:open={isOpen}
			currentModel={displayModel}
			disabled={disabled || isOffline}
			{highlightedId}
			{ms}
			onHighlight={(id) => (highlightedId = id)}
			onModelKeyAction={(id, unload) => void handleModelKeyAction(id, unload)}
			onSearchKeyDown={handleSearchKeyDown}
			{showOrgName}
			{showReasoning}
			{showTriggerBadges}
			{triggerVariant}
		/>
	{/if}
{:else if isMobile}
	<!-- a phone has no manager: the single model still gets the drawer, so its
	     load control, actions and information stay reachable -->
	<button
		class={[triggerClass, MODEL_TRIGGER_PHONE_CLASS]}
		disabled={disabled || ms.updating}
		onclick={() => ms.handleOpenChange(true)}
		style="max-width: min(calc(100vw-4rem), 32rem)"
		type="button"
	>
		{@render selectorTriggerInner()}
	</button>

	<ModelsSelectorSheet
		bind:open={isOpen}
		activeId={ms.activeId}
		emptyMessage={ms.emptyMessage}
		favoriteItems={ms.favoriteItems}
		groups={ms.groupedFilteredOptions}
		hideOrgName={!showOrgName}
		{highlightedId}
		isEmpty={ms.isEmpty && ms.isCurrentModelInCache}
		loadedItems={ms.loadedItems}
		onOpenChange={ms.handleOpenChange}
		onSearchChange={(v) => ms.setSearchTerm(v)}
		onSearchKeyDown={handleSearchKeyDown}
		onSelect={ms.handleSelect}
		{quickItems}
		searchTerm={ms.searchTerm}
		{showReasoning}
		unavailableModel={ms.isCurrentModelInCache ? null : displayModel}
	/>
{:else}
	<!-- a lone llama.cpp server has nothing to choose from: the trigger opens the
	     manager instead, so the button is its own affordance. With the manager hidden
	     there is nothing to open, so it is only a label: no pointer, hover or focus -->
	<!-- focus coming back from the menu after a pick shows no tooltip; a keyboard's still does -->
	<Tooltip.Root ignoreNonKeyboardFocus>
		<Tooltip.Trigger>
			<!-- prevent another nested button element -->
			{#snippet child({ props })}
				<button
					{...props}
					class={[
						triggerClass,
						uiStore.isModelsManagerShown
							? 'cursor-pointer hover:bg-muted-foreground/20'
							: 'cursor-default',
						!ms.isCurrentModelInCache
							? 'bg-surface-danger text-fg-danger! hover:bg-surface-danger/80 hover:text-fg-danger'
							: forceForegroundText
								? 'text-foreground'
								: 'text-foreground',
						isOpen && 'text-foreground'
					]}
					disabled={disabled || ms.updating}
					onclick={uiStore.isModelsManagerShown ? () => ms.handleOpenChange(true) : undefined}
					style="max-width: min(calc(100cqw - 6.5rem), 32rem)"
					tabindex={uiStore.isModelsManagerShown ? undefined : -1}
				>
					{#if selectedOption}
						<ModelId
							class="{MODEL_TRIGGER_CONTENT_CLASS} min-w-0 overflow-hidden"
							draftSidecars={showTriggerBadges ? selectedOption.draftSidecars : []}
							hideOrgName={!showOrgName || isDefaultOrgModel(selectedOption.model)}
							hideQuantization={!showTriggerBadges}
							hideTags
							modelId={selectedOption.model}
							showDraftQuant
						/>
					{/if}
				</button>
			{/snippet}
		</Tooltip.Trigger>
	</Tooltip.Root>

	<!-- a lone model has no picker to hold the reasoning effort: it keeps its own button -->
	{#if showReasoning}
		<ChatFormActionReasoning />
	{/if}
{/if}
