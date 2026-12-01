<!--
	One model of the selector's list, above the files it comes in: its name, what kind of model it is
	and the heart it shares with every one of them. The line loads nothing itself and wears none of
	their quants - those are the rows hanging under it (ModelsSelectorOption) - so its dot reports
	what any of them is doing, the same dot a file's row shows, only without the load action behind
	it. A rail drops from under its avatar into the gutter the files are joined by.
-->
<script lang="ts">
	import ModelAvatar from '../ModelAvatar.svelte';
	import ModelCapabilities from '../ModelCapabilities.svelte';
	import ModelId from '../ModelId.svelte';
	import ModelLoadControl from '../ModelLoadControl.svelte';
	import ModelRowActions from '../ModelRowActions.svelte';
	import ModelVoiceRole from '../ModelVoiceRole.svelte';
	import { SETTINGS_KEYS } from '#lib/constants/index.ts';
	import { ServerModelStatus } from '#lib/enums/index.ts';
	import { modelsStore, settingsStore } from '#lib/stores/index.ts';
	import type { ModelOption } from '#lib/types/models.js';

	interface Props {
		/** The model as the listing names it, which every file of it shares. */
		option: ModelOption;
		/** The files of this model the section lists; their states make this line's dot. */
		models: ModelOption[];
		isFav: boolean;
		/** The base organization's avatar, for a model no family heading stands over. */
		baseOrgAvatar?: boolean;
		hideOrgName?: boolean;
	}

	let { baseOrgAvatar, hideOrgName = false, isFav, models, option }: Props = $props();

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
</script>

<!-- the line names the model rather than choosing it, so it takes no click and no tab stop: the
     files below are the choices, and each can be loaded on its own -->
<div
	class="group relative flex w-full items-center gap-2 p-2 text-left text-body-sm max-md:gap-2.5 max-md:px-2.5"
>
	<!-- the rail down to the first file, from under the avatar whose centre it stands below -->
	<span aria-hidden="true" class="absolute top-1/2 left-4.5 bottom-0 w-px bg-border/70"></span>

	<!-- a family heading already carries the base org, so a model under it wears the quantizer's; a
	     model standing alone wears the base org itself -->
	<ModelAvatar {option} showBaseModelAvatar={baseOrgAvatar} size="size-5 max-md:size-7" />

	<span class="flex min-w-0 flex-1 items-center gap-1.5">
		<!-- no quant and no draft: both belong to the files below, where they tell one from another -->
		<ModelId
			aliases={option.aliases}
			class="min-w-0"
			hideCapabilities
			hideModalities
			{hideOrgName}
			hideQuantization
			modalities={option.modalities}
			modelId={option.model}
			tags={option.tags}
			title={option.model}
		/>

		<ModelVoiceRole model={option.model} />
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
