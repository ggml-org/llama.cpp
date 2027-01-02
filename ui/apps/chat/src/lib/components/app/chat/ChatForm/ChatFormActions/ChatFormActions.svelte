<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { LoaderCircle, SkipForward, Square, X } from '@lucide/svelte';
	import {
		ChatFormActionRecord,
		ChatFormActionsAdd,
		ChatFormActionSubmit,
		ChatFormActionVoiceMenu,
		ChatFormContextGauge,
		ModelsSelector
	} from '#lib/components/app/index.ts';
	import {
		CHAT_FORM_CONTROLS_FADE_MS,
		CHAT_FORM_CONTROLS_GROW_MS,
		ICON_CLASS_DEFAULT,
		ICON_STRIP_TRANSITION_DURATION,
		SET_WORKING_DIRECTORY_LABEL,
		VOICE_MODE_MESSAGE
	} from '#lib/constants/index.ts';
	import { setChatFormActionsContext } from '#lib/contexts/index.ts';
	import { useChatFormModel } from '#lib/hooks/use-chat-form-model.svelte.ts';
	import { useShowContextGauge } from '#lib/hooks/use-context-gauge.svelte.ts';
	import { ChatService } from '#lib/services/index.ts';
	import {
		contextStatsStore,
		conversationsStore,
		deviceStore,
		toolsStore
	} from '#lib/stores/index.ts';
	import { abbreviateWorkingDir } from '#lib/utils/index.ts';
	import type { Snippet } from 'svelte';
	import { cubicInOut } from 'svelte/easing';
	import { fade, slide } from 'svelte/transition';

	interface Props {
		canSend?: boolean;
		class?: string;
		disabled?: boolean;
		/** Lay the actions out in the row around them, the add button first, the rest last. */
		inline?: boolean;
		isLoading?: boolean;
		isReasoning?: boolean;
		/** A send was asked for and waits for the dictated text to be refined. */
		isSendWaiting?: boolean;
		/** The dictated text in the message is still being refined. */
		isVoiceRefining?: boolean;
		/** Why the microphone can't record, shown on its button. */
		micWarning?: string | null;
		/** While a recording runs: its waveform, in the room left of the actions. */
		recording?: Snippet;
		/** Voice input: whether the microphone shows, what it does, and why it can't. */
		voice?: {
			action: string;
			hint: string | null;
			show: boolean;
			/** A recording runs: the microphone shows it, and a press stops it. */
			recording?: boolean;
			unavailableReason: string | null;
			/** The pointer or the focus came to the microphone button, a press may follow */
			prepare?: () => void;
			/** It left without a press */
			unprepare?: () => void;
		};
		showAddButton?: boolean;
		showModelSelector?: boolean;
		showPermissionMode?: boolean;
		/** Draws the context gauge and model selector here; off when the form shows them below. */
		showModelControls?: boolean;
		/** The chat's working directory, which the + menu names. */
		workingDirectory?: string | null;
		onFileUpload?: () => void;
		onFilesSelect?: (files: File[]) => void;
		onMicClick?: () => void;
		onStop?: () => void;
		/** Leaves system message mode: the button sits at the very left of the row. */
		onSystemModeExit?: () => void;
		onSystemPromptClick?: () => void;
		/** Called as the + menu opens. */
		onAddMenuOpen?: () => void;
		onToolsClick?: () => void;
		onWorkingDirectoryChange?: (directory: string | null) => void;
		onWorkingDirectoryClick?: () => void;
	}

	let {
		canSend = false,
		class: className = '',
		disabled = false,
		inline = false,
		isLoading = false,
		isReasoning = false,
		isSendWaiting = false,
		isVoiceRefining = false,
		micWarning = null,
		onAddMenuOpen,
		onFilesSelect,
		onFileUpload,
		onMicClick,
		onStop,
		onSystemModeExit,
		onSystemPromptClick,
		onToolsClick,
		onWorkingDirectoryChange,
		onWorkingDirectoryClick,
		recording,
		showAddButton = true,
		showModelControls = true,
		showModelSelector = true,
		showPermissionMode = false,
		voice,
		workingDirectory = null
	}: Props = $props();

	const formModel = useChatFormModel();

	let hasAudioModality = $derived(formModel.hasAudioModality);
	let hasVideoModality = $derived(formModel.hasVideoModality);
	let hasVisionModality = $derived(formModel.hasVisionModality);
	let hasModelSelected = $derived(formModel.hasModelSelected);
	let isSelectedModelInCache = $derived(formModel.isSelectedModelInCache);
	let submitTooltip = $derived.by(() => {
		if (!hasModelSelected) return 'Please select a model first';

		if (!isSelectedModelInCache) return 'Selected model is not available, please select another';

		return '';
	});

	// the microphone sits beside the send or stop button: on an empty message whenever the
	// server has a model that hears, and while a reply streams or the message has text or a
	// recording, disabled with its reason when no model can take a recording, so more can be
	// said without clearing it
	let showStop = $derived(isLoading && !canSend);
	let showRecord = $derived.by(() => {
		if (!voice?.show) return false;

		if (voice.recording) return true;

		return showStop || canSend ? !voice.unavailableReason : true;
	});

	let selectorModelRef: ModelsSelector | undefined = $state(undefined);

	export function openModelSelector() {
		selectorModelRef?.open();
	}
	// the streaming assistant message carries both the completion id and the model that
	// produced it, targeting reasoning control from the same source keeps them consistent
	let activeMessage = $derived(
		conversationsStore.activeMessages[conversationsStore.activeMessages.length - 1]
	);

	const showContextGauge = useShowContextGauge();
	const hasContext = $derived(showContextGauge.current || !!contextStatsStore.activeModelId);

	setChatFormActionsContext({
		get disabled() {
			return disabled;
		},
		get hasAudioModality() {
			return hasAudioModality;
		},
		get hasVideoModality() {
			return hasVideoModality;
		},
		get hasVisionModality() {
			return hasVisionModality;
		},
		get onAddMenuOpen() {
			return onAddMenuOpen;
		},
		get onFilesSelect() {
			return onFilesSelect;
		},
		get onFileUpload() {
			return onFileUpload;
		},
		get onSystemPromptClick() {
			return onSystemPromptClick;
		},
		get onToolsClick() {
			return onToolsClick;
		},
		get onWorkingDirectoryChange() {
			return onWorkingDirectoryChange;
		},
		get onWorkingDirectoryClick() {
			return onWorkingDirectoryClick;
		},
		get workingDirectory() {
			return workingDirectory
				? abbreviateWorkingDir(workingDirectory, toolsStore.serverHome)
				: null;
		},
		get workingDirectoryLabel() {
			return this.workingDirectory ?? SET_WORKING_DIRECTORY_LABEL;
		},
		get workingDirectoryPath() {
			return workingDirectory;
		}
	});
</script>

<div
	style:container-type={inline ? undefined : 'inline-size'}
	class={[
		inline ? 'contents' : 'flex w-full items-center gap-3',
		className,
		!showAddButton && 'justify-end'
	]}
>
	{#if onSystemModeExit}
		<!-- slides in beside the + button, which glides over as the room opens up -->
		<div
			transition:slide={{ axis: 'x', duration: ICON_STRIP_TRANSITION_DURATION }}
			class={['flex items-center', inline && 'order-first']}
		>
			<Button
				class="group size-8 rounded-full p-0 max-md:size-9"
				onclick={onSystemModeExit}
				title="Leave system message"
				type="button"
				variant="secondary"
			>
				<span class="sr-only">Leave system message</span>

				<X class={ICON_CLASS_DEFAULT} />
			</Button>
		</div>
	{/if}

	{#if showAddButton}
		<div
			class={[
				'flex items-center gap-2',
				inline ? 'order-first' : 'mr-auto',
				recording && 'max-md:hidden'
			]}
		>
			<ChatFormActionsAdd />
		</div>
	{/if}

	{#if recording}
		<div class="min-w-0 flex-1">
			{@render recording()}
		</div>
	{/if}

	<!-- the model and its gauge leave the form before the room under it opens for them, and come
	     back once that room has closed. The gauge, the model and the voice chevron stand the same
	     distance apart, as their visible edges show it -->
	{#if showModelControls}
		<div
			class:min-w-0={deviceStore.isMobileWebView}
			in:fade={{
				delay: CHAT_FORM_CONTROLS_FADE_MS + CHAT_FORM_CONTROLS_GROW_MS,
				duration: CHAT_FORM_CONTROLS_FADE_MS,
				easing: cubicInOut
			}}
			out:fade={{ duration: CHAT_FORM_CONTROLS_FADE_MS, easing: cubicInOut }}
			class={['flex items-center gap-0.5 md:gap-1.5', recording && 'max-md:hidden']}
		>
			<!-- The WebView shows context in the picker. Other phones use the top corner. -->
			{#if hasContext && (!deviceStore.isMobile || deviceStore.isMobileWebView)}
				<ChatFormContextGauge />
			{/if}

			{#if showModelSelector}
				<!-- the model selector and its reasoning trigger -->
				<div class="flex min-w-0 items-center gap-0">
					<ModelsSelector
						bind:this={selectorModelRef}
						{disabled}
						forceForegroundText
						showContext={deviceStore.isMobileWebView && hasContext}
						{showPermissionMode}
						showReasoning
						useGlobalSelection
					/>
				</div>
			{/if}
		</div>
	{/if}

	{#if isVoiceRefining}
		<span
			class="flex items-center gap-1.5 text-caption whitespace-nowrap text-muted-foreground"
			data-slot="voice-refining"
			role="status"
		>
			<LoaderCircle class="size-icon-sm animate-spin" />

			{isSendWaiting ? VOICE_MODE_MESSAGE.sendAfterRefining : VOICE_MODE_MESSAGE.refining}
		</span>
	{/if}

	{#if isReasoning && !canSend}
		<Button
			class="group size-8 rounded-full p-0 max-md:size-9"
			onclick={() =>
				ChatService.stopReasoning(activeMessage?.completionId ?? '', activeMessage?.model)}
			title="Skip reasoning"
			type="button"
			variant="secondary"
		>
			<span class="sr-only">Skip reasoning</span>

			<SkipForward
				class="{ICON_CLASS_DEFAULT} stroke-muted-foreground group-hover:stroke-foreground"
			/>
		</Button>
	{/if}

	{#snippet record()}
		<ChatFormActionRecord
			action={voice?.action}
			{disabled}
			hint={voice?.hint}
			isRecording={voice?.recording}
			{micWarning}
			{onMicClick}
			onPrepare={voice?.prepare}
			onPrepareEnd={voice?.unprepare}
			secondary
			unavailableReason={voice?.unavailableReason}
		/>
	{/snippet}

	{#if showRecord}
		<ChatFormActionVoiceMenu children={record} {disabled} />
	{/if}

	{#if showStop}
		<Button
			class="group size-8 rounded-full p-0 max-md:size-9 hover:bg-destructive/10!"
			onclick={onStop}
			type="button"
			variant="secondary"
		>
			<span class="sr-only">Stop</span>

			<Square
				class="size-icon-md fill-muted-foreground stroke-muted-foreground group-hover:fill-destructive group-hover:stroke-destructive hover:fill-destructive hover:stroke-destructive"
			/>
		</Button>
	{:else if !deviceStore.isMobileWebView || canSend || isSendWaiting}
		<ChatFormActionSubmit
			canSend={canSend && (showModelSelector ? hasModelSelected && isSelectedModelInCache : true)}
			{disabled}
			loading={isSendWaiting}
			showErrorState={showModelSelector && hasModelSelected && !isSelectedModelInCache}
			tooltipLabel={submitTooltip}
		/>
	{/if}
</div>
