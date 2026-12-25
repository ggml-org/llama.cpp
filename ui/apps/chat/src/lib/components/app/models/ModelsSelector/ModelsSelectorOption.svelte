<!--
	One file of a model, hanging under the line that names it (ModelsSelectorModelRow): its quant and
	the drafts that came with it, the microphone that links it to the conversation's dictation and the
	control that loads it. The heart is not here - a favorite is the model, not one of its files - and
	neither is its name, which the line above already says.
-->
<script lang="ts">
	import ModelLoadHighlight from '../ModelLoadHighlight.svelte';
	import { MODEL_QUANT_BADGE_CLASS, ModelDraftSidecars } from '@ggml-org/llama-ui/models';
	import { Heart, HeartOff, Info, Mic, MicOff } from '@lucide/svelte';
	import { DialogConfirmDictationUnlink } from '#lib/components/app/dialogs/index.ts';
	import {
		ContextMenuActions,
		ModelAvatar,
		ModelCapabilities,
		ModelId,
		ModelLoadControl,
		ModelRowActions
	} from '#lib/components/app/index.ts';
	import {
		MODEL_LOAD_ICONS,
		MODELS_SELECTOR_NAME_CLASS,
		SETTINGS_KEYS
	} from '#lib/constants/index.ts';
	import { ModelNameStyle, ServerModelStatus } from '#lib/enums/index.ts';
	import { ModelsService } from '#lib/services/models.service.ts';
	import {
		modelsStore,
		serverStore,
		settingsStore,
		uiStore,
		voiceStore
	} from '#lib/stores/index.ts';
	import type { MenuAction } from '#lib/types/index.ts';
	import type { ModelOption } from '#lib/types/models.js';
	import {
		badgedDraftSidecars,
		modelLoadFraction,
		modelLoadProgressText,
		quantOf
	} from '#lib/utils/index.ts';

	interface Props {
		option: ModelOption;
		isSelected: boolean;
		isHighlighted: boolean;
		isFav: boolean;
		/** The model's only file, so this row carries its avatar, name and heart as well. */
		standalone?: boolean;
		/** The base organization's avatar, for a model no family heading stands over. */
		baseOrgAvatar?: boolean;
		hideOrgName?: boolean;
		onSelect: (modelId: string) => void;
		onMouseEnter: () => void;
		onKeyDown: (e: KeyboardEvent) => void;
	}

	let {
		baseOrgAvatar,
		hideOrgName = false,
		isFav,
		isHighlighted,
		isSelected,
		onKeyDown,
		onMouseEnter,
		onSelect,
		option,
		standalone = false
	}: Props = $props();

	let serverStatus = $derived(modelsStore.getModelStatus(option.model));
	let isOperationInProgress = $derived(modelsStore.status.isOperationInProgress(option.model));
	let isFailed = $derived(serverStatus === ServerModelStatus.FAILED);
	let isSleeping = $derived(serverStatus === ServerModelStatus.SLEEPING);
	let isLoaded = $derived(modelsStore.isModelRunning(option.model));
	let isLoading = $derived(serverStatus === ServerModelStatus.LOADING || isOperationInProgress);

	let loadProgress = $derived(isLoading ? modelsStore.status.getLoadProgress(option.model) : null);
	let loadPercent = $derived(Math.round(modelLoadFraction(loadProgress) * 100));
	let loadTitle = $derived(modelLoadProgressText(loadProgress));
	// the row's tooltip carries the file's full raw name, since the row itself shows only its quant,
	// and the load's progress while one is running
	let rowTitle = $derived(loadTitle ? `${loadTitle} · ${option.model}` : option.model);
	let quant = $derived(quantOf(option));
	let draftBadges = $derived(badgedDraftSidecars(option));
	// a lone file's own quant, which its row wears beside the name; none when the id names none
	let fileQuant = $derived(
		option.parsedId?.quantization ?? ModelsService.parseModelId(option.model).quantization ?? null
	);
	let showCapabilities = $derived(
		settingsStore.config[SETTINGS_KEYS.SHOW_MODEL_CAPABILITIES_IN_SELECTOR] ?? false
	);
	// the parameters, the quant and the drafts by default; the tags and aliases on request
	let showAllBadges = $derived(
		settingsStore.config[SETTINGS_KEYS.MODEL_NAME_STYLE] === ModelNameStyle.DETAILED
	);
	// the part this model plays in voice input, which its line above badges and this row's menu names
	let voiceRole = $derived(voiceStore.roleOf(option.model));

	// the row's right-click menu: what its icons do, in words, and the way into the model's
	// details, which no icon carries any longer
	let contextMenuOpen = $state(false);
	// the model this conversation chose for dictation, rather than the one Automatic picked
	let dictationChosen = $derived(
		voiceStore.isDictationModel(option.model) && !voiceStore.dictationIsAutomatic
	);
	// unlinking gives the model's memory back to the conversation, so it asks first; the model is
	// kept while the dialog closes, so its copy stays rendered
	let pendingUnlink = $state('');
	let unlinkOpen = $state(false);

	function handleDictation() {
		if (!dictationChosen) {
			voiceStore.linkDictation(option.model);

			return;
		}

		if (voiceStore.wouldUnloadOnUnlink(option.model)) {
			pendingUnlink = option.model;
			unlinkOpen = true;

			return;
		}

		voiceStore.unlinkDictation(option.model);
	}

	const actions = $derived.by((): MenuAction[] => {
		const list: MenuAction[] = [];

		// a router loads and unloads on request; a lone server keeps its one model loaded
		if (serverStore.isRouterMode) {
			list.push(
				isLoading
					? {
							icon: MODEL_LOAD_ICONS.cancel,
							label: 'Cancel loading',
							onclick: () => void modelsStore.status.cancelLoad(option.model)
						}
					: isLoaded || isSleeping
						? {
								icon: MODEL_LOAD_ICONS.unload,
								label: 'Unload',
								onclick: () => void modelsStore.status.unload(option.model)
							}
						: {
								icon: MODEL_LOAD_ICONS.load,
								label: 'Load',
								onclick: () => void modelsStore.status.load(option.model)
							}
			);
		}

		// the heart is the model's, so the menu offers it on the model's behalf
		list.push({
			icon: isFav ? HeartOff : Heart,
			label: isFav ? 'Remove from favorites' : 'Add to favorites',
			onclick: () => modelsStore.toggleFavorite(option.model)
		});

		if (serverStore.isRouterMode && voiceRole !== null) {
			list.push({
				icon: dictationChosen ? MicOff : Mic,
				label: voiceStore.dictationMenuLabel(option.model),
				onclick: handleDictation
			});
		}

		// the details sit last, behind a divider: they leave the row rather than change it
		list.push({
			icon: Info,
			label: 'Manage model',
			onclick: () => uiStore.openModelDetails(option.id),
			separator: true
		});

		return list;
	});
</script>

<ContextMenuActions bind:open={contextMenuOpen} {actions}>
	<div
		aria-selected={isSelected || isHighlighted}
		class={[
			// a menu item's corner, as the manage-models row under the list has: one rounding for the lot
			'group relative flex w-full items-center gap-2 rounded-md px-2 text-left text-body-sm focus:outline-none',
			// a file hanging under its model keeps a shorter line than a row standing on its own
			standalone ? 'py-2' : 'py-1',
			'cursor-pointer',
			// skip layout and paint for rows scrolled out of the long lists
			'[content-visibility:auto] [contain-intrinsic-size:auto_2rem] max-md:[contain-intrinsic-size:auto_3rem]',
			// a phone gives the row and its tappable area room to breathe
			'max-md:gap-2.5 max-md:px-2.5 max-md:py-2.5',
			isSelected && !isHighlighted && 'bg-accent/50',
			isHighlighted && 'bg-accent',
			(isSelected || isHighlighted) && 'text-accent-foreground',
			'hover:bg-accent',
			'focus:bg-accent',
			// the row stays lit while its menu is open, as the sidebar's rows do
			contextMenuOpen && !isSelected && !isHighlighted && 'bg-accent/50',
			isLoaded ? 'text-popover-foreground' : 'text-muted-foreground',
			// a file the server is not loading waits in dim, the loaded one keeps the row's light
			!standalone && !isLoaded && 'opacity-60'
		]}
		onclick={() => onSelect(option.id)}
		onkeydown={onKeyDown}
		onmouseenter={onMouseEnter}
		role="option"
		tabindex="0"
		title={rowTitle}
	>
		{#if standalone}
			<!-- one file, so this row is the model's line too: it wears the avatar, the name and the
			     heart a model with several files leaves to the line above them -->
			<ModelAvatar {option} showBaseModelAvatar={baseOrgAvatar} size="size-5 max-md:size-7" />

			<span class="flex min-w-0 flex-1 items-center gap-1.5">
				<ModelId
					aliases={showAllBadges ? option.aliases : undefined}
					class="min-w-0"
					hideCapabilities
					hideModalities
					{hideOrgName}
					hideQuantization
					hideTags={showAllBadges ? undefined : true}
					modalities={option.modalities}
					modelId={option.model}
					nameClass={MODELS_SELECTOR_NAME_CLASS}
					tags={option.tags}
				/>

				<!-- the quant and the drafts as a file's row wears them, each draft with its own quant -->
				{#if fileQuant}
					<span class={MODEL_QUANT_BADGE_CLASS}>{fileQuant}</span>
				{/if}

				{#if draftBadges.length > 0}
					<ModelDraftSidecars draftSidecars={draftBadges} showQuant />
				{/if}
			</span>

			{#if showCapabilities}
				<ModelCapabilities {option} />
			{/if}
		{:else}
			<span class={MODEL_QUANT_BADGE_CLASS}>{quant}</span>

			{#if draftBadges.length > 0}
				<!-- each draft wears its own quant, which is what tells two of them apart once the
				     model's name is not there to carry them -->
				<ModelDraftSidecars draftSidecars={draftBadges} showQuant />
			{/if}

			<span class="min-w-0 flex-1"></span>
		{/if}

		<span class="flex shrink-0 items-center gap-1 max-md:gap-2.5">
			<ModelRowActions {isFav} onDictation={handleDictation} {option} showFavorite={standalone} />

			<ModelLoadControl {isFailed} {isLoaded} {isLoading} {isSleeping} {option} />
		</span>

		{#if isLoading}
			<ModelLoadHighlight percent={loadPercent} />
		{/if}
	</div>
</ContextMenuActions>

<!-- the unlink the row's microphone and its menu's item both lead to -->
{#if unlinkOpen}
	<DialogConfirmDictationUnlink model={pendingUnlink} onClose={() => (unlinkOpen = false)} />
{/if}
