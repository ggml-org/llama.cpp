<script lang="ts">
	import ModelLoadHighlight from '../ModelLoadHighlight.svelte';
	import { Heart, HeartOff, Info, Mic, MicOff } from '@lucide/svelte';
	import { DialogConfirmDictationUnlink } from '#lib/components/app/dialogs/index.ts';
	import {
		ContextMenuActions,
		ModelAvatar,
		ModelCapabilities,
		ModelId,
		ModelLoadControl,
		ModelRowActions,
		ModelVoiceRole
	} from '#lib/components/app/index.ts';
	import {
		MODEL_LOAD_ICONS,
		SETTINGS_KEYS,
		VOICE_DICTATION_MODEL_LABEL
	} from '#lib/constants/index.ts';
	import { ServerModelStatus } from '#lib/enums/index.ts';
	import {
		modelsStore,
		serverStore,
		settingsStore,
		uiStore,
		voiceStore
	} from '#lib/stores/index.ts';
	import type { MenuAction } from '#lib/types/index.ts';
	import type { ModelOption } from '#lib/types/models.js';
	import { modelLoadFraction, modelLoadProgressText } from '#lib/utils/index.ts';

	interface Props {
		option: ModelOption;
		isSelected: boolean;
		isHighlighted: boolean;
		isFav: boolean;
		hideOrgName?: boolean;
		/** The base organization's avatar, for a row no family heading stands over. */
		baseOrgAvatar?: boolean;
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
		option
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
	// the row's tooltip carries the model's full raw name - the row itself shortens it and truncates
	// what is left - and the load's progress while one is running
	let rowTitle = $derived(loadTitle ? `${loadTitle} · ${option.model}` : option.model);
	let modalities = $derived(option.modalities);
	// the part this model plays in voice input: a model whose part is listening is marked at the
	// head of its row, between its avatar and its name, rather than by a pill after the name
	let voiceRole = $derived(voiceStore.roleOf(option.model));
	let showCapabilities = $derived(
		settingsStore.config[SETTINGS_KEYS.SHOW_MODEL_CAPABILITIES_IN_SELECTOR] ?? false
	);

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
			// a menu item's corner, as the reasoning row under the list has: one rounding for the lot
			'group relative flex w-full items-center gap-2 rounded-md p-2 text-left text-body-sm transition focus:outline-none',
			'cursor-pointer',
			// skip layout and paint for rows scrolled out of the long lists
			'[content-visibility:auto] [contain-intrinsic-size:auto_2.25rem] max-md:[contain-intrinsic-size:auto_3rem]',
			// a phone gives the row and its tappable area room to breathe
			'max-md:gap-2.5 max-md:px-2.5 max-md:py-2.5',
			isSelected && !isHighlighted && 'bg-accent/50',
			isHighlighted && 'bg-accent',
			(isSelected || isHighlighted) && 'text-accent-foreground',
			'hover:bg-accent',
			'focus:bg-accent',
			// the row stays lit while its menu is open, as the sidebar's rows do
			contextMenuOpen && !isSelected && !isHighlighted && 'bg-accent/50',
			isLoaded ? 'text-popover-foreground' : 'text-muted-foreground'
		]}
		onclick={() => onSelect(option.id)}
		onkeydown={onKeyDown}
		onmouseenter={onMouseEnter}
		role="option"
		tabindex="0"
		title={rowTitle}
	>
		<!-- the model that transcribes for this conversation leads its row, ahead of its own avatar,
		     with the microphone its actions also carry: ahead of the avatar it marks what the row is
		     for, among the actions it is the press that hands the microphone back -->
		{#if voiceStore.isDictationModel(option.model)}
			<span
				aria-label={VOICE_DICTATION_MODEL_LABEL.mark}
				class="flex shrink-0 items-center text-destructive"
				data-slot="model-dictation-mark"
				role="img"
				title={VOICE_DICTATION_MODEL_LABEL.mark}
			>
				<Mic aria-hidden="true" class="size-3.5" />
			</span>
		{/if}

		<!-- a family heading already carries the base org, so a row under it wears the quantizer's;
		     a row standing alone wears the base org itself -->
		<ModelAvatar {option} showBaseModelAvatar={baseOrgAvatar} size="size-5 max-md:size-7" />

		<!-- the voice role says what kind of model this is, which is what the badges beside the name
		     say: it rides with them, where a wide name cannot push it down to the row's actions -->
		<span class="flex min-w-0 flex-1 items-center gap-1.5">
			<ModelId
				aliases={option.aliases}
				class="min-w-0"
				draftSidecars={option.draftSidecars}
				hideCapabilities
				hideModalities
				{hideOrgName}
				{modalities}
				modelId={option.model}
				tags={option.tags}
			/>

			<ModelVoiceRole model={option.model} />
		</span>

		{#if showCapabilities}
			<ModelCapabilities {option} />
		{/if}

		<div class="flex shrink-0 items-center gap-1 max-md:gap-2.5">
			<ModelRowActions {isFav} onDictation={handleDictation} {option} />

			<ModelLoadControl {isFailed} {isLoaded} {isLoading} {isSleeping} {option} />
		</div>

		{#if isLoading}
			<ModelLoadHighlight percent={loadPercent} />
		{/if}
	</div>
</ContextMenuActions>

<!-- the unlink the row's microphone and its menu's item both lead to -->
{#if unlinkOpen}
	<DialogConfirmDictationUnlink model={pendingUnlink} onClose={() => (unlinkOpen = false)} />
{/if}
