<script lang="ts">
	import { Heart, HeartOff, Info, Mic, MicOff } from '@lucide/svelte';
	import { DialogConfirmDictationUnlink } from '#lib/components/app/dialogs/index.ts';
	import { ActionIcon } from '#lib/components/app/index.ts';
	import { VOICE_DICTATION_MODEL_LABEL } from '#lib/constants/index.ts';
	import { modelsStore, serverStore, uiStore, voiceStore } from '#lib/stores/index.ts';
	import type { ModelOption } from '#lib/types/models.js';

	interface Props {
		isFav: boolean;
		option: ModelOption;
		/** Selector rows reveal the actions on hover, table rows keep them visible. */
		revealOnHover?: boolean;
	}

	let { isFav, option, revealOnHover = true }: Props = $props();

	// the favorite heart and the dictation model's microphone stay visible, so the reveal
	// applies to the other icons
	// any router model that hears can be the one that transcribes dictation
	let canDictate = $derived(serverStore.isRouterMode && voiceStore.roleOf(option.model) !== null);
	let dictates = $derived(voiceStore.isDictationModel(option.model));
	// the model this conversation chose for dictation, rather than the one Automatic picked
	let chosen = $derived(dictates && !voiceStore.dictationIsAutomatic);
	// unlinking gives the model's memory back to the conversation, so it asks first; the model is
	// kept while the dialog closes, so its copy stays rendered
	let pendingUnlink = $state('');
	let unlinkOpen = $state(false);

	function handleDictation() {
		if (!chosen) {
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
	let micClass = $derived(
		dictates
			? 'size-icon-lg text-destructive hover:text-destructive'
			: 'size-icon-lg hover:text-foreground'
	);
	let dictationLabel = $derived.by(() => {
		if (!dictates) return VOICE_DICTATION_MODEL_LABEL.use;

		return voiceStore.dictationIsAutomatic
			? VOICE_DICTATION_MODEL_LABEL.automatic
			: VOICE_DICTATION_MODEL_LABEL.chosen;
	});

	const revealClass =
		'pointer-events-none opacity-0 group-hover:pointer-events-auto group-hover:opacity-100 [@media(pointer:coarse)]:pointer-events-auto [@media(pointer:coarse)]:opacity-100';
</script>

<div
	class="flex items-center justify-center gap-1 max-md:gap-2.5"
	onclick={(event) => event.stopPropagation()}
	onkeydown={(event) => event.stopPropagation()}
	role="presentation"
>
	<span class={revealOnHover ? revealClass : ''}>
		<ActionIcon
			class="size-icon-lg hover:text-foreground"
			icon={Info}
			iconSize="size-icon-md"
			onclick={() => uiStore.openModelDetails(option.id)}
			tooltip="Manage model"
			tooltipAsTitle
		/>
	</span>

	{#if canDictate}
		<!-- like the heart: lit on the model that dictates, among the hover actions on the others;
		     a press links a model to the conversation's dictation, or unlinks the chosen one -->
		<span
			class={[
				!dictates && revealOnHover ? revealClass : '',
				// a linked model keeps its place while the icon changes under the pointer
				chosen && 'flex size-5 items-center justify-center'
			]}
			data-dictates={dictates || undefined}
			data-slot="model-dictation-action"
		>
			{#if chosen}
				<!-- the crossed microphone waits for the pointer, as the broken heart of a favorite
				     does: the row shows the lit microphone, and what a press would undo only once the
				     pointer is on it — on touch, where nothing hovers, it stays -->
				<span class="group-hover:hidden [@media(pointer:coarse)]:hidden">
					<ActionIcon
						class={micClass}
						icon={Mic}
						iconSize="size-icon-md"
						onclick={handleDictation}
						tooltip={dictationLabel}
						tooltipAsTitle
					/>
				</span>

				<span class="hidden group-hover:flex [@media(pointer:coarse)]:flex">
					<ActionIcon
						class={micClass}
						icon={MicOff}
						iconSize="size-icon-md"
						onclick={handleDictation}
						tooltip={dictationLabel}
						tooltipAsTitle
					/>
				</span>
			{:else}
				<ActionIcon
					class={micClass}
					icon={Mic}
					iconSize="size-icon-md"
					onclick={handleDictation}
					tooltip={dictationLabel}
					tooltipAsTitle
				/>
			{/if}
		</span>
	{/if}

	{#if isFav}
		<span class="flex size-5 items-center justify-center">
			<span class="flex group-hover:hidden [@media(pointer:coarse)]:hidden">
				<ActionIcon
					class="size-icon-lg text-rose-500"
					icon={Heart}
					iconSize="size-icon-md"
					onclick={() => modelsStore.toggleFavorite(option.model)}
					tooltip="Remove from favorites"
					tooltipAsTitle
				/>
			</span>

			<span class="hidden group-hover:flex [@media(pointer:coarse)]:flex">
				<ActionIcon
					class="size-icon-lg hover:text-foreground"
					icon={HeartOff}
					iconSize="size-icon-md"
					onclick={() => modelsStore.toggleFavorite(option.model)}
					tooltip="Remove from favorites"
					tooltipAsTitle
				/>
			</span>
		</span>
	{:else}
		<span class={revealOnHover ? revealClass : ''}>
			<ActionIcon
				class="size-icon-lg hover:text-foreground"
				icon={Heart}
				iconSize="size-icon-md"
				onclick={() => modelsStore.toggleFavorite(option.model)}
				tooltip="Add to favorites"
				tooltipAsTitle
			/>
		</span>
	{/if}
</div>

{#if unlinkOpen}
	<DialogConfirmDictationUnlink model={pendingUnlink} onClose={() => (unlinkOpen = false)} />
{/if}
