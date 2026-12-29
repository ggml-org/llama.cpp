<script lang="ts">
	import ChatScreenActionScrollDown from './ChatScreenActionScrollDown.svelte';
	import ChatScreenDialogsAndAlerts from './ChatScreenDialogsAndAlerts.svelte';
	import ChatScreenGreeting from './ChatScreenGreeting.svelte';
	import ChatScreenMobileHeader from './ChatScreenMobileHeader.svelte';
	import {
		ChatFormContextGauge,
		ChatMessages,
		ChatScreenDeepLinkPrompt,
		ChatScreenDragOverlay,
		ChatScreenForm,
		ChatScreenServerError,
		ChatScreenStreamResumeStatus
	} from '#lib/components/app/index.ts';
	import {
		CHAT_FORM_BOTTOM_OFFSET,
		CHAT_FORM_CHROME_FADE_MS,
		CHAT_FORM_EASE_OUT,
		CHAT_FORM_MOVE_IN_EASING,
		CHAT_FORM_MOVE_IN_MS,
		CHAT_FORM_MOVE_OUT_EASING,
		CHAT_FORM_MOVE_OUT_FADE_END,
		CHAT_FORM_MOVE_OUT_MS,
		CHAT_FORM_MOVE_SHIFT_PX,
		CHAT_FORM_MOVE_TO_BOTTOM_IN_MS,
		CHAT_FORM_MOVE_TO_BOTTOM_OUT_MS,
		ROUTES
	} from '#lib/constants/index.ts';
	import { MessageRole } from '#lib/enums/index.ts';
	import { useChatScreenActiveModel } from '#lib/hooks/use-chat-screen-active-model.svelte.ts';
	import { useChatScreenDragAndDrop } from '#lib/hooks/use-chat-screen-drag-and-drop.svelte.ts';
	import { useChatScreenFileUpload } from '#lib/hooks/use-chat-screen-file-upload.svelte.ts';
	import { useShowContextGauge } from '#lib/hooks/use-context-gauge.svelte.ts';
	import { useKeyboardShortcuts } from '#lib/hooks/use-keyboard-shortcuts.svelte.ts';
	import { createStickToBottom } from '#lib/hooks/use-stick-to-bottom.svelte.ts';
	import {
		chatStore,
		conversationsStore,
		deviceStore,
		serverStore,
		settingsStore,
		uiStore
	} from '#lib/stores/index.ts';
	import type { DatabaseMessageExtra } from '#lib/types/index.ts';
	import { parseFilesToMessageExtras } from '#lib/utils/browser-only.ts';
	import { disableScrollHandling, onNavigate } from '$app/navigation';
	import { page } from '$app/state';
	import { tick, untrack } from 'svelte';
	import { fade } from 'svelte/transition';

	let { showCenteredEmpty = false } = $props();

	let emptyFileNames = $state<string[]>([]);
	let showDeleteDialog = $state(false);
	let showEmptyFileDialog = $state(false);
	// a `?q=` link opens on its conversation: the prompt shows as sent until the sent message and its reply replace it
	// (on a chat route, only once that conversation is loaded, so its history doesn't pop in above it)
	let deepLinkPrompt = $derived(
		!conversationsStore.activeMessages.some((m) => m.role === MessageRole.ASSISTANT) &&
			(!page.params.id || conversationsStore.activeConversation?.id === page.params.id)
			? uiStore.deepLinkPrompt
			: null
	);
	let isEmpty = $derived(
		showCenteredEmpty &&
			!deepLinkPrompt &&
			conversationsStore.activeMessages.length === 0 &&
			!chatStore.isLoading
	);
	// where the form is drawn: follows `isEmpty` once the form has faded out
	let isFormCentered = $state(untrack(() => isEmpty));
	// it fades while it moves between the centered and bottom positions (see moveForm);
	// otherwise its position eases with the form expanding and collapsing
	let isFormMoving = $state(false);
	let isFormHeldAtBottom = $state(false);
	let isFormLifted = $derived(isFormCentered && !isFormHeldAtBottom);
	let formWrapper: HTMLElement | undefined = $state();
	let chatScreenForm: ChatScreenForm | undefined = $state();
	let activeErrorDialog = $derived(chatStore.errorDialogState);
	let hasPropsError = $derived(!!serverStore.error && !serverStore.isConnecting);
	let isCurrentConversationLoading = $derived(chatStore.isLoading || chatStore.isStreaming());
	let chatFormBottomPosition = $derived.by(() => {
		if (!deviceStore.isMobile) return CHAT_FORM_BOTTOM_OFFSET.desktop;

		if (deviceStore.isStandalone) return CHAT_FORM_BOTTOM_OFFSET.installedApp;

		if (deviceStore.isIOSSafari) return CHAT_FORM_BOTTOM_OFFSET.iosSafari;

		return CHAT_FORM_BOTTOM_OFFSET.phoneBrowser;
	});
	// how far the form floats in from the screen's sides on a phone (its wrapper's
	// left and right below); the expanded sheet insets its content by as much
	let chatFormSideInset = $derived(deviceStore.isStandalone ? '1rem' : '0.5rem');

	// The page is the scroller: it follows new content while the reader sits at
	// the bottom, and otherwise leaves their position alone.
	const stick = createStickToBottom();
	const showContextGauge = useShowContextGauge();
	let stickPin: HTMLDivElement | undefined = $state();
	const activeModel = useChatScreenActiveModel();
	const fileUpload = useChatScreenFileUpload({
		activeModelId: () => activeModel.activeModelId,
		capabilities: () => ({
			hasAudio: activeModel.hasAudioModality,
			hasVideo: activeModel.hasVideoModality,
			hasVision: activeModel.hasVisionModality
		})
	});
	const dragAndDrop = useChatScreenDragAndDrop({
		onDrop: fileUpload.handleFileUpload
	});
	const { handleKeydown } = useKeyboardShortcuts({
		deleteActiveConversation: () => {
			if (conversationsStore.activeConversation) {
				showDeleteDialog = true;
			}
		}
	});

	async function handleDeleteConfirm() {
		const conversation = conversationsStore.activeConversation;

		if (conversation) {
			await conversationsStore.deleteConversation(conversation.id);
		}

		showDeleteDialog = false;
	}

	async function handleSendMessage(
		message: string,
		files?: ChatUploadedFile[],
		attachments?: DatabaseMessageExtra[]
	): Promise<boolean> {
		// before the cleared form collapses: it fades into the conversation from the bottom
		isFormHeldAtBottom = isEmpty && uiStore.isComposerExpanded;

		try {
			return await sendMessage(message, files, attachments);
		} finally {
			// the send failed or was refused: the new chat stays, and so may the centering
			if (isEmpty) isFormHeldAtBottom = false;
		}
	}

	async function sendMessage(
		message: string,
		files?: ChatUploadedFile[],
		attachments: DatabaseMessageExtra[] = []
	): Promise<boolean> {
		const plainFiles = files ? $state.snapshot(files) : undefined;
		const result = plainFiles
			? await parseFilesToMessageExtras(plainFiles, activeModel.activeModelId ?? undefined)
			: undefined;

		if (result?.emptyFiles && result.emptyFiles.length > 0) {
			emptyFileNames = result.emptyFiles;
			showEmptyFileDialog = true;

			if (files) {
				const emptyFileNamesSet = new Set(result.emptyFiles);

				fileUpload.uploadedFiles = fileUpload.uploadedFiles.filter(
					(file) => !emptyFileNamesSet.has(file.name)
				);
			}

			return false;
		}

		// Sending glides to the bottom; a new conversation's first message lands at the top instead
		const sendLanding = conversationsStore.activeConversation ? null : { id: null };

		if (sendLanding) {
			landing = sendLanding;
			stick.holdForLanding();
		} else {
			stick.glideToBottom();
		}

		const extras = [...attachments, ...(result?.extras ?? [])];

		try {
			await chatStore.sendMessage(message, extras.length > 0 ? extras : undefined);
		} finally {
			// the send ended without its message landing (it failed or was aborted)
			if (sendLanding && landing === sendLanding) {
				landing = null;
				stick.releaseLanding();
			}
		}

		return true;
	}

	let lastScrolledConversationId: string | null = null;
	/** The new conversation a send is landing in; its id is set once it shows up. */
	let landing: { id: string | null } | null = null;

	// Every navigation lands anew: this screen outlives its routes, so coming
	// back to the conversation it last landed on (via the new-chat screen)
	// must not count as already landed. The landing also owns the scroll
	// position, so SvelteKit's own reset (or restore, on back/forward) would
	// only move the previous conversation, still on screen, to its top.
	onNavigate((navigation) => {
		lastScrolledConversationId = null;

		if (landing?.id && navigation.to?.params?.id !== landing.id) landing = null;

		if (navigation.to?.params?.id) disableScrollHandling();
	});

	// Lands at the bottom of a conversation the first time its messages render.
	// The resize observer keeps it there while the list settles (lazy rows,
	// syntax highlighting, images) without polling for a stable height.
	async function handleMessagesReady(messageCount: number) {
		const id = conversationsStore.activeConversation?.id ?? null;

		// the conversation a send creates is the first one to show up after it
		if (landing && !landing.id) landing.id = id;

		const isLanding = !!id && landing?.id === id;

		// the reply's row comes after the first message: that message is on the page
		if (
			isLanding &&
			conversationsStore.activeMessages.some((m) => m.role === MessageRole.ASSISTANT)
		) {
			landing = null;
			stick.releaseLanding();
		}

		if (messageCount === 0 || !id || id === lastScrolledConversationId) return;

		lastScrolledConversationId = id;
		await tick();

		// the first message stays at the top, where the page put it
		if (isLanding) return;

		stick.scrollToBottom();
	}

	/**
	 * Moves the form between its centered and bottom positions: it fades out
	 * where it is, drifting toward where it goes, and fades
	 * back in from the other side once it is there. Reduced motion keeps only
	 * the fade. Re-reads `isEmpty` after each move, so a flip back mid-move
	 * ends where the screen is. A phone keeps the form at the bottom either way, so there it
	 * only switches, at once.
	 */
	async function moveForm() {
		if (isFormMoving) return;

		if (deviceStore.isMobile) {
			isFormCentered = isEmpty;
			isFormHeldAtBottom = false;

			return;
		}

		isFormMoving = true;

		while (formWrapper && isFormCentered !== isEmpty) {
			const toCenter = isEmpty;
			const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
			const shift = reduceMotion ? 0 : (toCenter ? -1 : 1) * CHAT_FORM_MOVE_SHIFT_PX;
			const shown = { opacity: 1, transform: 'translateY(0)' };
			// `transform` moves the form on top of the offset that centers it
			const leave = formWrapper.animate(
				[
					shown,
					{
						offset: CHAT_FORM_MOVE_OUT_FADE_END,
						opacity: 0,
						transform: `translateY(${shift * CHAT_FORM_MOVE_OUT_FADE_END}px)`
					},
					{ opacity: 0, transform: `translateY(${shift}px)` }
				],
				{
					duration: toCenter ? CHAT_FORM_MOVE_OUT_MS : CHAT_FORM_MOVE_TO_BOTTOM_OUT_MS,
					easing: CHAT_FORM_MOVE_OUT_EASING,
					fill: 'forwards'
				}
			);

			await leave.finished.catch(() => {});

			isFormCentered = toCenter;
			await tick();
			// lay the new position out while the bottom transition is off, so it does not slide
			formWrapper?.getBoundingClientRect();

			// cancelled in the same frame the entry starts, so it never flashes
			leave.cancel();
			formWrapper?.animate([{ opacity: 0, transform: `translateY(${-shift}px)` }, shown], {
				duration: toCenter ? CHAT_FORM_MOVE_IN_MS : CHAT_FORM_MOVE_TO_BOTTOM_IN_MS,
				easing: CHAT_FORM_MOVE_IN_EASING
			});
		}

		isFormCentered = isEmpty;
		isFormMoving = false;
		isFormHeldAtBottom = false;
	}

	$effect(() => {
		if (isEmpty !== isFormCentered) untrack(() => void moveForm());
	});

	function handleErrorDialogOpenChange(open: boolean) {
		if (!open) {
			chatStore.dismissErrorDialog();
		}
	}

	$effect(() => {
		stick.setEnabled(!settingsStore.config.disableAutoScroll);
	});

	$effect(() => {
		stick.attach(document.documentElement, document.body, stickPin);

		return () => stick.detach();
	});

	// the form growing (the editor expanding, more lines) keeps the latest message
	// in view above it while the reader sits at the bottom
	$effect(() => {
		if (formWrapper) return stick.followSizeOf(formWrapper);
	});
</script>

{#if dragAndDrop.isDragOver}
	<ChatScreenDragOverlay />
{/if}

<svelte:window onkeydown={handleKeydown} onscroll={() => stick.handleScroll()} />

<div
	style:--chat-form-bottom-position="var(--webview-form-bottom, {chatFormBottomPosition})"
	style:--chat-form-side-inset="var(--webview-form-side, {chatFormSideInset})"
	class={[
		'chat-screen flex grow flex-col min-h-[calc(100dvh-1rem)] md:min-h-[calc(100dvh-var(--titlebar-area-height)-var(--chat-tabs-offset,0px))] px-4 md:py-0 pt-(--page-top) pb-48',
		// a chat's form row reaches the window's bottom (it pads itself, see ChatForm). By where
		// the form is drawn, not by the route: that changes while the form is still in view
		isFormCentered ? 'md:pb-4' : 'md:pb-0',
		// the lifted form's row hangs below it; measured from the sticky form's place at the
		// bottom, it would make an empty page scroll
		isFormLifted && 'md:overflow-y-clip'
	]}
	ondragenter={dragAndDrop.dragHandlers.dragenter}
	ondragleave={dragAndDrop.dragHandlers.dragleave}
	ondragover={dragAndDrop.dragHandlers.dragover}
	ondrop={dragAndDrop.dragHandlers.drop}
	role="main"
>
	<!-- a phone pins the gauge to the top right, across from the menu toggle; like the toggle,
		     it steps aside while the expanded chat form covers the screen and its collapse key -->
	{#if deviceStore.isMobile && !deviceStore.isMobileWebView && showContextGauge.current && !uiStore.isComposerExpanded}
		<div transition:fade={{ duration: CHAT_FORM_CHROME_FADE_MS }}>
			<ChatFormContextGauge
				class="sidebar-reveal-pin-top fixed top-(--corner-control-top) right-4 z-20"
				corner
			/>
		</div>
	{/if}

	<!-- a phone's chat shows its title and working directory between the corner keys; a new
		     chat has neither yet, and offers the directory in the + menu instead. Like the keys,
		     it steps aside while the expanded chat form covers the screen -->
	{#if deviceStore.isMobile && page.params.id && !uiStore.isComposerExpanded}
		<div transition:fade={{ duration: CHAT_FORM_CHROME_FADE_MS }}>
			<ChatScreenMobileHeader
				onWorkingDirectoryClick={() => chatScreenForm?.openWorkingDirectoryPicker()}
			/>
		</div>
	{/if}

	{#if !isEmpty}
		<ChatMessages
			messages={deepLinkPrompt ? [] : conversationsStore.activeMessages}
			onMessagesReady={handleMessagesReady}
		/>

		{#if deepLinkPrompt}
			<ChatScreenDeepLinkPrompt prompt={deepLinkPrompt} />
		{/if}
	{/if}

	<!-- the scroll anchor that keeps the page at its bottom, see createStickToBottom -->
	<div bind:this={stickPin} aria-hidden="true" class="stick-to-bottom-pin"></div>

	<div
		bind:this={formWrapper}
		style:--chat-form-resize-ease={isFormLifted ? CHAT_FORM_EASE_OUT : undefined}
		style:padding-top="var(--chat-form-padding-top)"
		class={[
			// moves between the centered and bottom positions with a fade (see moveForm), at
			// the same height in the page, so the messages never shift
			'group/chat-form-host pointer-events-none md:sticky fixed mt-auto max-md:z-10',
			// the opening fade (see useAppOpen) takes the form and the greeting as one
			'app-open-fade',
			// a phone holds it in place on screen while the page is slid aside
			deviceStore.isMobile && 'sidebar-reveal-pin-bottom',
			// on a phone the expanded form is a sheet: flush with the screen's sides and bottom
			uiStore.isComposerExpanded
				? 'bottom-0 right-0 left-0'
				: 'inset-x-(--chat-form-side-inset) bottom-(--chat-form-bottom-position)',
			// Lifted on a new chat until the resting card's top edge is on the screen's middle,
			// by its sticky bottom offset and not a translate, which a quick reversal starts a
			// frame ahead of the card's height
			isFormLifted && 'md:[--chat-form-drop:calc(50dvh-1rem-var(--chat-form-resting-height))]',
			isFormLifted && !uiStore.isComposerExpanded
				? 'md:bottom-[calc(var(--chat-form-drop)+1rem)]'
				: // the row under the form reaches the bottom and pads itself (see ChatForm)
					'md:bottom-0',
			!isFormMoving &&
				'transition-[left,right,bottom] duration-400 ease-[var(--chat-form-resize-ease,cubic-bezier(0.3,1.12,0.5,1))] max-md:transition-none motion-reduce:transition-none'
		]}
		data-chat-form-lifted={isFormLifted || undefined}
	>
		{#if !deviceStore.isMobileWebView}
			<ChatScreenGreeting faded={uiStore.isComposerExpanded} isEmpty={isFormLifted} />
		{/if}

		<ChatScreenServerError />

		{#if page.params.id}
			<ChatScreenStreamResumeStatus />
		{/if}

		<div class="pointer-events-none flex flex-col gap-6 items-center w-full">
			{#if stick.farFromBottom && page.route.id === ROUTES.CHAT && page.params.id}
				<ChatScreenActionScrollDown onclick={() => stick.scrollToBottom('smooth')} />
			{/if}
		</div>

		<ChatScreenForm
			bind:this={chatScreenForm}
			bind:uploadedFiles={fileUpload.uploadedFiles}
			class="pointer-events-auto conversation-chat-form"
			disabled={hasPropsError || chatStore.isEditing()}
			isAttaching={fileUpload.isReadingMention}
			isLoading={isCurrentConversationLoading}
			onFileMention={fileUpload.handleFileMention}
			onFileRemove={fileUpload.handleFileRemove}
			onFileUpload={fileUpload.handleFileUpload}
			onMessageChange={fileUpload.syncFileMentions}
			onSend={handleSendMessage}
			onStop={() => chatStore.stopGeneration()}
		/>
	</div>
</div>

<ChatScreenDialogsAndAlerts
	{activeErrorDialog}
	{emptyFileNames}
	{fileUpload}
	{handleDeleteConfirm}
	{handleErrorDialogOpenChange}
	{showDeleteDialog}
	{showEmptyFileDialog}
/>
