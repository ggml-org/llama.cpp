<!--
	One model of the selector's list, above the files it comes in: its name, what kind of model it is
	and the heart it shares with every one of them. The line loads nothing itself, so its dot reports
	what any of its files is doing - the same dot a file's row shows, only without the load action
	behind it - and it folds those files away on a click. Folded, it wears the badges of the one file
	that matters here, so it reads as an ordinary option; open, it wears none and a rail drops from
	under its avatar into the gutter the files are joined by.
-->
<script lang="ts">
	import ModelAvatar from '../ModelAvatar.svelte';
	import ModelCapabilities from '../ModelCapabilities.svelte';
	import ModelId from '../ModelId.svelte';
	import ModelLoadControl from '../ModelLoadControl.svelte';
	import ModelRowActions from '../ModelRowActions.svelte';
	import { ModelDraftSidecars } from '@ggml-org/llama-ui/models';
	import { Badge } from '@ggml-org/llama-ui/ui/badge';
	import { ChevronDown, ChevronRight } from '@lucide/svelte';
	import { MODELS_SELECTOR_NAME_CLASS, SETTINGS_KEYS } from '#lib/constants/index.ts';
	import { KeyboardKey, ServerModelStatus } from '#lib/enums/index.ts';
	import { modelsStore, settingsStore } from '#lib/stores/index.ts';
	import type { ModelOption } from '#lib/types/models.js';
	import { badgedDraftSidecars, quantOf } from '#lib/utils/index.ts';

	interface Props {
		/** The model as the listing names it, which every file of it shares. */
		option: ModelOption;
		/** The files of this model the section lists; their states make this line's dot. */
		models: ModelOption[];
		isFav: boolean;
		/** The files are listed below; folded, this line takes the one file's badges. */
		expanded: boolean;
		/** The file a folded line wears: the conversation's, else the one that is up. */
		badgeFile?: ModelOption | null;
		/** The base organization's avatar, for a model no family heading stands over. */
		baseOrgAvatar?: boolean;
		hideOrgName?: boolean;
		/** Fold the files away, or let them out. */
		onToggle: () => void;
		/** Pick this model: the file its folded line wears, as a click on an ordinary option does. */
		onSelect: () => void;
	}

	let {
		badgeFile = null,
		baseOrgAvatar,
		expanded,
		hideOrgName = false,
		isFav,
		models,
		onSelect,
		onToggle,
		option
	}: Props = $props();

	const isOfStatus = (model: ModelOption, status: ServerModelStatus): boolean =>
		modelsStore.getModelStatus(model.model) === status;
	// the model is up when any of its files is, and busy while any of them is coming up: the dot
	// stands for the family rather than for one of its files
	let anyLoaded = $derived(models.some((model) => modelsStore.isModelRunning(model.model)));
	let anyLoading = $derived(
		models.some((model) => isOfStatus(model, ServerModelStatus.LOADING)) ||
			models.some((model) => modelsStore.status.isOperationInProgress(model.model))
	);
	let anySleeping = $derived(
		!anyLoaded && models.some((model) => isOfStatus(model, ServerModelStatus.SLEEPING))
	);
	let anyFailed = $derived(
		!anyLoaded && !anyLoading && models.some((model) => isOfStatus(model, ServerModelStatus.FAILED))
	);
	let showCapabilities = $derived(
		settingsStore.config[SETTINGS_KEYS.SHOW_MODEL_CAPABILITIES_IN_SELECTOR] ?? false
	);
	// the parameters, the quant and the drafts by default; the tags and aliases on request
	let showAllBadges = $derived(
		settingsStore.config[SETTINGS_KEYS.SHOW_ALL_MODEL_BADGES_IN_SELECTOR] === true
	);

	function handleKeydown(event: KeyboardEvent): void {
		if (event.key === KeyboardKey.SPACE) event.preventDefault();

		if (event.key === KeyboardKey.ENTER || event.key === KeyboardKey.SPACE) onSelect();
	}
</script>

<!-- the line picks the model, in the file it wears folded; its chevron lets the other files out -->
<div
	class="group relative flex w-full cursor-pointer items-center gap-2 rounded-md p-2 text-left text-body-sm transition hover:bg-accent/40 focus:outline-none max-md:gap-2.5 max-md:px-2.5"
	onclick={onSelect}
	onkeydown={handleKeydown}
	role="button"
	tabindex="0"
>
	<!-- the rail down to the first file, from under the avatar whose centre it stands below -->
	{#if expanded}
		<span aria-hidden="true" class="absolute top-1/2 left-4.5 bottom-0 w-px bg-border/70"></span>
	{/if}

	<!-- a family heading already carries the base org, so a model under it wears the quantizer's; a
	     model standing alone wears the base org itself -->
	<ModelAvatar {option} showBaseModelAvatar={baseOrgAvatar} size="size-5 max-md:size-7" />

	<span class="flex min-w-0 flex-1 items-center gap-1.5">
		<!-- no quant and no draft of its own: those belong to the files, except folded below -->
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
			title={option.model}
		/>

		{#if !expanded && badgeFile}
			<!-- folded, the line is an ordinary option again: the quant and the drafts of the one file
			     the conversation is using, or the one of them that is up -->
			<Badge class="h-5 shrink-0 px-1.5 text-caption-sm" variant="secondary">
				{quantOf(badgeFile)}
			</Badge>

			<ModelDraftSidecars draftSidecars={badgedDraftSidecars(badgeFile)} showQuant />
		{/if}

		<!-- the chevron after the model id and its badges: pointing at it folded, down at the files open -->
		<!-- the line itself picks the model; only the chevron folds its files in and out -->
		<button
			aria-expanded={expanded}
			aria-label={expanded ? 'Hide quants' : 'Show quants'}
			class="flex size-5 shrink-0 cursor-pointer items-center justify-center rounded-sm text-muted-foreground hover:bg-accent hover:text-foreground"
			onclick={(event) => {
				event.stopPropagation();
				onToggle();
			}}
			onkeydown={(event) => event.stopPropagation()}
			type="button"
		>
			{#if expanded}
				<ChevronDown class="size-icon-sm" />
			{:else}
				<ChevronRight class="size-icon-sm" />
			{/if}
		</button>
	</span>

	{#if showCapabilities}
		<ModelCapabilities {option} />
	{/if}

	<span class="flex shrink-0 items-center gap-1 max-md:gap-2.5">
		<ModelRowActions {isFav} {option} showMic={false} />

		<ModelLoadControl
			isFailed={anyFailed}
			isLoaded={anyLoaded}
			isLoading={anyLoading}
			isSleeping={anySleeping}
			{option}
			showAction={false}
		/>
	</span>
</div>
