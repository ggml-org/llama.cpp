<script lang="ts">
	import ContextGaugeDrawer from './ChatFormContextGauge/ContextGaugeDrawer.svelte';
	import { VoiceSpokenText } from '@ggml-org/llama-ui/voice';
	import {
		microphoneUnavailableReason,
		PauseDetector,
		VOICE_LEVELS_INTERVAL_MS,
		warmUpVoiceCapture
	} from '@ggml-org/llama-voice';
	import { VoiceRecorder } from '@ggml-org/llama-voice/svelte';
	import { Maximize, Minimize } from '@lucide/svelte';
	import {
		ActionIcon,
		ChatAttachmentsList,
		ChatFormActions,
		ChatFormActionsRecording,
		ChatFormBackgroundTasks,
		ChatFormContextGauge,
		ChatFormCurrentWorkingDirectory,
		ChatFormInput,
		ChatFormInputFileInputInvisible,
		ChatFormPermissionMode,
		ChatFormPickers,
		ChatFormSystemMessageAttachment,
		ChatFormSystemMessageChip,
		ChatFormToolsPopover,
		ModelsSelector
	} from '#lib/components/app/index.ts';
	import {
		CHAT_FORM_ATTACHMENT_ENTER_CLASS,
		CHAT_FORM_ATTACHMENT_IMAGE_HEIGHT_CLASS,
		CHAT_FORM_CONTROLS_EASE,
		CHAT_FORM_CONTROLS_FADE_MS,
		CHAT_FORM_CONTROLS_GROW_MS,
		CHAT_FORM_CONTROLS_SWAP_MS,
		CHAT_FORM_HEIGHT_TRANSITION_MS,
		CHAT_FORM_PLAIN_GAP_PX,
		CHAT_FORM_ROW_HEIGHT_PX,
		CHAT_FORM_SINGLE_ROW_MAX_TEXT_LINES,
		CLIPBOARD_CONTENT_QUOTE_PREFIX,
		ICON_CLASS_DEFAULT,
		OPEN_OVERLAY_SELECTOR,
		SETTING_CONFIG_DEFAULT,
		SETTINGS_KEYS,
		SYSTEM_MESSAGE_PLACEHOLDER,
		UI_DATA_ATTRS,
		VOICE_AUTO_SEND_PAUSE_MS,
		VOICE_EDITOR_SELECTOR
	} from '#lib/constants/index.ts';
	import {
		ChatFormVoiceState,
		FileExtensionText,
		FileMentionEntryType,
		KeyboardKey,
		MessageRole,
		MimeTypeText,
		SpecialFileType,
		VoiceMode
	} from '#lib/enums/index.ts';
	import { type ComposerHandle, extensions } from '#lib/extensions/index.ts';
	import { useChatFormExpansion } from '#lib/hooks/use-chat-form-expansion.svelte.ts';
	import { useChatFormPickers } from '#lib/hooks/use-chat-form-pickers.svelte.ts';
	import {
		useChatFormVoice,
		type VoiceRecorderLike
	} from '#lib/hooks/use-chat-form-voice.svelte.ts';
	import { useSmoothHeight } from '#lib/hooks/use-smooth-height.svelte.ts';
	import { agentMode } from '#lib/stores/agent-mode.svelte.ts';
	import {
		backgroundTasksStore,
		chatStore,
		contextStatsStore,
		conversationsStore,
		deviceStore,
		modelsStore,
		serverStore,
		settingsStore,
		toolsStore,
		uiStore,
		voiceTranscriptsStore
	} from '#lib/stores/index.ts';
	import type { FileMentionEntry } from '#lib/types/index.ts';
	import {
		buildMentionInsertion,
		findMentionToken,
		getConversationModel,
		isIMEComposing,
		parseClipboardContent,
		uuid
	} from '#lib/utils/index.ts';
	import { onMount, tick, untrack } from 'svelte';
	import type { ClassValue } from 'svelte/elements';
	import { toast } from 'svelte-sonner';

	interface Props {
		// Data
		attachments?: DatabaseMessageExtra[];
		uploadedFiles?: ChatUploadedFile[];
		value?: string;

		// UI State
		class?: ClassValue;
		disabled?: boolean;
		/** Grow into a large editor once the message holds markdown or several lines. */
		expandable?: boolean;
		isLoading?: boolean;
		placeholder?: string;
		showAddButton?: boolean;
		/** List the conversation's background tasks under the form; one form on the page does. */
		showBackgroundTasks?: boolean;
		showModelSelector?: boolean;
		/** Writing the system message: the form takes the system message's dashed, muted look. */
		systemMode?: boolean;

		// Event Handlers
		onAttachmentRemove?: (index: number) => void;
		/** A file was picked with an `@` mention, by its path on the server. */
		onFileMention?: (path: string) => void;
		onFilesAdd?: (files: File[]) => void;
		onStop?: () => void;
		onSubmit?: () => void;
		onSystemPromptClick?: (draft: { message: string; files: ChatUploadedFile[] }) => void;
		/** Leaves system message mode from the mouse: the close button in the corner. */
		onSystemModeExit?: () => void;
		onUploadedFileRemove?: (fileId: string) => void;
		onUploadedFilesChange?: (files: ChatUploadedFile[]) => void;
		onValueChange?: (value: string) => void;

		/** Records voice input; tests and stories pass a fake, the app a VoiceRecorder. */
		voiceRecorder?: VoiceRecorderLike;
	}

	let {
		attachments = [],
		class: className = '',
		disabled = false,
		expandable = false,
		isLoading = false,
		onAttachmentRemove,
		onFileMention,
		onFilesAdd,
		onStop,
		onSubmit,
		onSystemModeExit,
		onSystemPromptClick,
		onUploadedFileRemove,
		onUploadedFilesChange,
		onValueChange,
		placeholder = 'Type a message...',
		showAddButton = true,
		showBackgroundTasks = false,
		showModelSelector = true,
		systemMode = false,
		uploadedFiles = $bindable([]),
		value = $bindable(''),
		voiceRecorder
	}: Props = $props();

	// Component References

	let chatFormActionsRef: ChatFormActions | undefined = $state(undefined);
	// under the form, with the context gauge, at all times
	let modelSelectorRef: ModelsSelector | undefined = $state(undefined);
	// on a llama-server without --agent there is no row of agent controls under the form, so the
	// model and its context sit in the form, before the microphone and send
	// a phone keeps the model in the form whatever the mode: the row under it is too narrow for it,
	// and the gauge has its own key in the screen's corner
	let agentRowHidden = $derived(!agentMode.fromServer);
	let modelControlsInForm = $derived(deviceStore.isMobile || agentRowHidden);

	function openSelector() {
		if (modelControlsInForm) chatFormActionsRef?.openModelSelector();
		else modelSelectorRef?.open();
	}
	let fileInputRef: ChatFormInputFileInputInvisible | undefined = $state(undefined);
	let pickersRef: { handleKeydown: (event: KeyboardEvent) => boolean } | undefined =
		$state(undefined);
	let inputRef: ChatFormInput | undefined = $state(undefined);
	let workingDirectoryRef: ChatFormCurrentWorkingDirectory | undefined = $state(undefined);

	// Voice input
	const recorder: VoiceRecorderLike = untrack(() => voiceRecorder) ?? new VoiceRecorder();
	/** Why this page can't record at all (no HTTPS, no recorder), which no tap fixes. */
	let micUnavailableReason = $state<string | null>(null);
	/** Why the last start failed (denied, no microphone, busy); the next tap tries again. */
	let micError = $state<string | null>(null);

	// Invisible anchor the pickers' popovers float above: the line being written, or on a
	// phone the form's top edge
	let pickerAnchor: HTMLDivElement | null = $state(null);
	let pickerAnchorBox = $state({ height: 1, top: 0 });

	// the tools panel the + menu's Tools row opens under the form
	let isToolsPanelOpen = $state(false);

	let cwd = $derived(
		conversationsStore.activeConversation?.cwd ?? conversationsStore.preferences.pendingCwd
	);

	let systemMessage = $derived(
		conversationsStore.activeMessages.find((m) => m.role === MessageRole.SYSTEM)
	);
	// A new chat shows the system message written for it as an attachment, until the first
	// message sends it. A conversation with one offers it in a chip under the form.
	// A placeholder is one nobody has written yet
	let systemMessageAttachment = $derived.by(() => {
		if (conversationsStore.activeConversation) return null;

		const content = chatStore.pendingSystemMessage;

		return content && content.trim() && content !== SYSTEM_MESSAGE_PLACEHOLDER ? content : null;
	});
	// only one written for this chat: the global one from Settings needs no reminder
	let systemMessageChip = $derived.by(() => {
		const content = conversationsStore.activeConversation ? systemMessage?.content : undefined;
		const globalContent = String(settingsStore.config[SETTINGS_KEYS.SYSTEM_MESSAGE] ?? '');

		return content && content.trim() !== globalContent.trim() ? content : undefined;
	});

	// the card eases only while the agent controls swap places; a route change, a new chat or the
	// first measurement put it where it belongs at once
	let isSwapping = $state(false);
	let swappedFrom: boolean | null = null;

	$effect(() => {
		const inForm = agentRowHidden;

		// until the server has said what it offers, the form takes its place without easing
		if (!agentMode.settled) {
			swappedFrom = null;

			return;
		}

		if (swappedFrom === null || swappedFrom === inForm) {
			swappedFrom = inForm;

			return;
		}

		swappedFrom = inForm;
		isSwapping = true;

		const timer = setTimeout(() => (isSwapping = false), CHAT_FORM_CONTROLS_SWAP_MS);

		return () => clearTimeout(timer);
	});
	// the row keeps its room only for what shows in it: on a phone, where the model is in the form,
	// that is the background tasks or a custom system message
	let rowHasAgentItems = $derived(
		!modelControlsInForm ||
			(showBackgroundTasks &&
				backgroundTasksStore.available &&
				backgroundTasksStore.tasks.length > 0)
	);
	let rowExpanded = $derived((!agentRowHidden && rowHasAgentItems) || Boolean(systemMessageChip));
	const rowHeight = $derived(
		deviceStore.isMobileWebView && !rowExpanded ? CHAT_FORM_PLAIN_GAP_PX : CHAT_FORM_ROW_HEIGHT_PX
	);
	// how far the card rests below its place in plain chat: down into the agent row's room, to a
	// small gap above the row's bottom, so the page's layout (and the messages) never change
	let cardDrop = $derived(rowExpanded ? 0 : rowHeight - CHAT_FORM_PLAIN_GAP_PX);
	// the agent controls under the card fade together: in once the room has opened, out before it
	// closes; hidden, they take no focus
	let agentItem = $derived({
		'aria-hidden': agentRowHidden || undefined,
		inert: agentRowHidden,
		style: `opacity: ${agentRowHidden ? 0 : 1}; transition: opacity ${CHAT_FORM_CONTROLS_FADE_MS}ms ${CHAT_FORM_CONTROLS_EASE} ${agentRowHidden ? 0 : CHAT_FORM_CONTROLS_FADE_MS + CHAT_FORM_CONTROLS_GROW_MS}ms`
	});

	// a system message is the same whichever model answers: its editor offers no selector
	let isModelSelectorShown = $derived(showModelSelector && !systemMode);
	let showWorkingDirectory = $derived(conversationsStore.preferences.hasEnabledCwdTools());
	// On a desktop the folder shows under the form while its tools are on, set or not, and the
	// + menu repeats it. A phone has no chip: a chat shows the folder in its header (see
	// ChatScreenMobileHeader), and a new chat, which has no header yet, in the + menu
	// the mode is for llama-server's own tools: without them, MCP servers' calls ask as in Auto
	let showPermissionMode = $derived(conversationsStore.preferences.areServerToolsOn());
	let permissionInPicker = $derived(
		deviceStore.isMobileWebView && isModelSelectorShown && !agentRowHidden && showPermissionMode
	);
	let showWorkingDirectoryChip = $derived(showWorkingDirectory && !deviceStore.isMobile);
	let isWorkingDirectoryInAddMenu = $derived(
		showWorkingDirectory && (!deviceStore.isMobile || !conversationsStore.activeConversation)
	);

	// what extensions add to the form: slash commands, the pickers they open, and
	// attachments that wait outside the form's files
	let contributedCommands = $derived(extensions.contributions('composerCommands'));
	let contributedPickers = $derived(extensions.contributions('composerPickers'));
	let contributedAttachments = $derived(extensions.contributions('composerAttachments'));

	const composer: ComposerHandle = {
		addUploadedFile(file) {
			uploadedFiles = [...uploadedFiles, file];
			onUploadedFilesChange?.(uploadedFiles);
		},
		closePicker: () => pickers.closePicker(),
		focusInput: () => inputRef?.focus(),
		openPicker: (id, query) => pickers.openPicker(id, query),
		updateUploadedFile(id, update) {
			uploadedFiles = uploadedFiles.map((f) => (f.id === id ? update(f) : f));
			onUploadedFilesChange?.(uploadedFiles);
		}
	};

	const pickers = useChatFormPickers({
		canCompact: () => chatStore.canCompact(conversationsStore.activeMessages),
		canEditSystemMessage: () => !!onSystemPromptClick && !systemMode,
		// a phone picks in a drawer with its own search field, and a touch screen opens no
		// typed pickers (see opensOnInput)
		editsCwdInline: () => !deviceStore.isMobile && !deviceStore.isTouch,
		focusInput: refocusInput,
		getCaretOffset: () => inputRef?.getCaretOffset(),
		getComposer: () => composer,
		getContributedCommands: () => contributedCommands,
		getCwd: () => cwd,
		getPickersRef: () => pickersRef,
		getServerHome: () => toolsStore.serverHome ?? null,
		getShowModelSelector: () => isModelSelectorShown,
		getValue: () => value,
		hasCwdTools: () => conversationsStore.preferences.hasEnabledCwdTools(),
		onCompact: () => chatStore.compactConversation(),
		onSystemMessage: () => onSystemPromptClick?.({ files: uploadedFiles, message: value }),
		openModelSelector: openSelector,
		// TODO: no typed pickers with an on-screen keyboard for now: each mobile browser moves
		// the page its own way as it opens, so a list by the form can not stay clear of the
		// text. A drawer with its own search field (as the directory picker is) could.
		opensOnInput: () => !deviceStore.isTouch,
		setCaretOffset: (offset) => {
			inputRef?.setCaretOffset(offset);
			// the caret moved without typing, e.g. onto the `/cwd` line the + menu just added
			measurePickerAnchor();
		},
		setValue: (v) => {
			value = v;
			onValueChange?.(v);
		}
	});

	const voice = useChatFormVoice({
		addVoiceFile: (file) => {
			uploadedFiles = [...uploadedFiles, file];
			onUploadedFilesChange?.(uploadedFiles);
		},
		getCaretOffset: () => inputRef?.getCaretOffset() ?? value.length,
		getSelection: () => inputRef?.beginDictation(),
		getValue: () => value,
		onMicError: (message) => (micError = message),
		recorder,
		// on a phone placing the caret would open the keyboard
		setCaretOffset: (offset) => {
			if (!deviceStore.isMobile) inputRef?.setCaretOffset(offset);
		},
		setValue: (next, isDictation) => {
			if (isDictation) inputRef?.writeDictation(next);

			value = next;
			onValueChange?.(next);
		}
	});

	async function handleWorkingDirectoryChange(newDir: string | null) {
		// Committing a directory consumes the `/cwd` line and keeps the message below it; the
		// chip's clear-X path has no line to consume.
		pickers.consumeCwdCommand();

		await conversationsStore.preferences.setCwd(newDir);

		if (conversationsStore.activeConversation) {
			await chatStore.recordCwdChange(newDir?.trim() || null);
		}
	}

	let currentConfig = $derived(settingsStore.config);

	let pasteLongTextToFileLength = $derived.by(() => {
		const n = Number(currentConfig.pasteLongTextToFileLen);

		return Number.isNaN(n) ? Number(SETTING_CONFIG_DEFAULT.pasteLongTextToFileLen) : n;
	});

	let isRouter = $derived(serverStore.isRouterMode);
	let conversationModel = $derived(
		getConversationModel(conversationsStore.activeMessages as DatabaseMessage[])
	);
	let activeModelId = $derived(modelsStore.activeModelId);

	let hasModelSelected = $derived(
		!isRouter || !!conversationModel || !!modelsStore.selectedModelId
	);
	let hasLoadingAttachments = $derived(uploadedFiles.some((f) => f.isLoading));
	let hasAttachments = $derived(
		(attachments && attachments.length > 0) || (uploadedFiles && uploadedFiles.length > 0)
	);
	let canSubmit = $derived(value.trim().length > 0 || hasAttachments);
	// while a voice message records, what is being said shows in the empty message box; once
	// it stops, the text goes with the clip, as its transcript
	let voicePlaceholder = $derived(
		voice.isActive && voice.liveCaption && !value.trim() ? voice.liveCaption : null
	);

	// while a reply streams, sending what is recorded waits for its first words in the form
	let hasVoiceText = $derived(!!value.trim() || !!voice.liveCaption);
	// a recording can be sent as it is: the send button stops it and sends
	let canSendRecording = $derived(voice.isActive && (!isLoading || hasVoiceText));
	// what a voice message says beside typed text runs under the text; an empty message shows it
	// in place of its placeholder
	let voiceCaption = $derived(
		voice.isActive && voice.mode === VoiceMode.VOICE_MESSAGE && !voicePlaceholder
			? voice.liveCaption
			: ''
	);

	const EXPANDED_SHEET_FILL = 'max-md:bg-(--chat-form-sheet-fill)';

	let cardEl: HTMLDivElement | undefined = $state();
	let actionsEl: HTMLDivElement | undefined = $state();

	const expansion = useChatFormExpansion({
		// on a phone this leaves focus where it is: focusing would open the keyboard
		focusInput: () => inputRef?.focus(),
		getActions: () => actionsEl,
		getCard: () => cardEl,
		getContent: () => inputRef?.getContentDOM(),
		getEditorBox: () => inputRef?.getBox(),
		// the conversation the message is for: its draft arrives without a remount
		getResetKey: () => conversationsStore.activeConversation?.id,
		getValue: () => value,
		isEnabled: () => expandable
	});
	let isExpanded = $derived(expansion.isExpanded);

	// One line of text shares the actions' row; a second line, or one that wraps beside the
	// actions, takes the two rows. It stays there until the text is shorter than where it
	// wrapped, as the wider row of its own would fit it again and flip it straight back
	let textHeight = $state<number | null>(null);
	let wrappedAtLength = Infinity;
	let lastLength = 0;
	let canBeSingleRow = $derived(
		!deviceStore.isMobile &&
			!isExpanded &&
			!voice.isActive &&
			!hasAttachments &&
			!systemMessageAttachment &&
			!contributedAttachments.some((source) => source.hasPending()) &&
			!value.includes('\n')
	);
	// starts as it will settle, so a phone never draws a frame of the single row
	let isSingleRow = $state(untrack(() => canBeSingleRow));

	// Re-runs after its own switch too, and measures the text as it is laid out then: the
	// height the input last reported can be the other layout's
	$effect(() => {
		void textHeight;

		const length = value.length;

		// an emptied form tries the one row again; one that wraps while empty keeps the two rows
		if (!length && lastLength) wrappedAtLength = Infinity;

		lastLength = length;

		// not a candidate for the one row: nothing to measure, and measuring would force a layout
		// of the page on every keystroke for nothing
		if (!canBeSingleRow) {
			isSingleRow = false;

			return;
		}

		const fitsOneLine = textLines() < CHAT_FORM_SINGLE_ROW_MAX_TEXT_LINES;

		if (isSingleRow && !fitsOneLine) {
			isSingleRow = false;
			wrappedAtLength = length;
		} else if (!isSingleRow && length < wrappedAtLength) {
			isSingleRow = true;
		}
	});
	let isPickerOpen = $derived(
		pickers.isCommandPickerOpen ||
			pickers.isMentionPickerOpen ||
			pickers.openPickerId !== null ||
			pickers.isWorkingDirectoryPickerOpen
	);

	// On a phone the sheet's pickers float by its actions, which ride above the keyboard
	let activePickerAnchor = $derived(
		isExpanded && deviceStore.isMobile ? (actionsEl ?? null) : pickerAnchor
	);

	// The anchor covers the caret's line, kept within the form when the line is scrolled out
	// of the editor's view; on a phone the form's top edge
	function measurePickerAnchor() {
		const line = deviceStore.isMobile ? null : inputRef?.getCaretRect();
		const form = pickerAnchor?.parentElement?.getBoundingClientRect();

		if (!line || !form) {
			pickerAnchorBox = { height: 1, top: 0 };

			return;
		}

		const top = Math.min(Math.max(line.top - form.top, 0), form.height);

		pickerAnchorBox = { height: Math.max(line.bottom - line.top, 1), top };
	}

	// before the popover is drawn, and again as the query is typed and the line moves
	$effect.pre(() => {
		if (!isPickerOpen) return;

		void value;

		measurePickerAnchor();
	});
	// shown on hover (always on touch screens) while collapsed, always while expanded: on
	// the phone sheet it keeps the collapsed card's place, below the status bar
	let expandToggleClass = $derived(
		[
			'absolute top-2.5 right-2.5 z-10 h-8 w-8 rounded-full text-muted-foreground transition-opacity duration-150',
			isExpanded
				? 'max-md:top-safe-2.5 max-md:right-[calc(0.625rem+var(--chat-form-side-inset,0.5rem))]'
				: 'opacity-0 group-hover/chat-form:opacity-100 focus-visible:opacity-100 [@media(hover:none)]:opacity-100'
		].join(' ')
	);

	onMount(() => {
		micUnavailableReason = microphoneUnavailableReason();
	});

	/** Lines the text takes up as laid out now. */
	function textLines(): number {
		const content = inputRef?.getContentDOM();
		const lineHeight = content ? parseFloat(getComputedStyle(content).lineHeight) : 0;

		return content && lineHeight ? content.offsetHeight / lineHeight : 0;
	}

	/** Expands for a message put back after a send failed, unless it fits one line. */
	export function expandForMessage() {
		if (value.includes('\n') || textLines() >= CHAT_FORM_SINGLE_ROW_MAX_TEXT_LINES) {
			expansion.expandForMessage();
		}
	}

	export function focus() {
		inputRef?.focus();
	}

	export function openWorkingDirectoryPicker() {
		pickers.handleWorkingDirectoryOpen();
	}

	export function openModelSelector() {
		openSelector();
	}

	export function checkModelSelected(): boolean {
		if (!hasModelSelected) {
			openSelector();

			return false;
		}

		return true;
	}

	// A mention and the attachment it added point at each other: hovering either one dims
	// the rest of the message and the other attachments
	let focusedMentionPath = $state<string | null>(null);

	function handleMentionHover(event: MouseEvent) {
		const target = event.target instanceof Element ? event.target : null;
		const path =
			target
				?.closest(`[${UI_DATA_ATTRS.MENTION_PATH}]`)
				?.getAttribute(UI_DATA_ATTRS.MENTION_PATH) ?? null;
		const isAttached = uploadedFiles.some((file) => file.mentionPath === path);

		focusedMentionPath = path && isAttached ? path : null;
	}

	$effect(() => {
		const path = focusedMentionPath;

		if (!cardEl || !path) return;

		const card = cardEl;
		const mark = () => {
			for (const element of card.querySelectorAll(`[${UI_DATA_ATTRS.MENTION_PATH}]`)) {
				element.toggleAttribute(
					UI_DATA_ATTRS.MENTION_ACTIVE,
					element.getAttribute(UI_DATA_ATTRS.MENTION_PATH) === path
				);
			}
		};
		// the editor redraws its badges as it likes: a new one is marked too
		const observer = new MutationObserver(mark);

		mark();
		observer.observe(card, { childList: true, subtree: true });

		return () => {
			observer.disconnect();

			for (const element of card.querySelectorAll(`[${UI_DATA_ATTRS.MENTION_ACTIVE}]`)) {
				element.removeAttribute(UI_DATA_ATTRS.MENTION_ACTIVE);
			}
		};
	});

	// listened for on the card as a whole: the badges are drawn by the editor
	$effect(() => {
		if (!cardEl) return;

		const card = cardEl;
		const clear = () => (focusedMentionPath = null);

		card.addEventListener('mouseover', handleMentionHover);
		card.addEventListener('mouseleave', clear);

		return () => {
			card.removeEventListener('mouseover', handleMentionHover);
			card.removeEventListener('mouseleave', clear);
		};
	});

	function handleFileSelect(files: File[]) {
		onFilesAdd?.(files);
	}

	function handleFileUpload() {
		fileInputRef?.click();
	}

	function handleFileRemove(fileId: string) {
		if (fileId.startsWith('attachment-')) {
			const index = parseInt(fileId.replace('attachment-', ''), 10);

			if (!isNaN(index) && index >= 0 && index < attachments.length) {
				onAttachmentRemove?.(index);
			}
		} else {
			const removed = uploadedFiles.find((file) => file.id === fileId);

			if (removed?.voice) voiceTranscriptsStore.forget(removed.name);

			onUploadedFileRemove?.(fileId);
		}
	}

	function handleKeydown(event: KeyboardEvent) {
		// Pickers consume navigation/escape keys first; when consumed, skip
		// the enter-to-submit logic below and keep the key from the editor.
		// The directory picker takes the keys typed on its `/cwd` line; in the message below
		// it only Escape, so Enter and the arrows there stay the message's
		const isDirectoryKey = pickers.isCaretInCwdCommand() || event.key === KeyboardKey.ESCAPE;

		if (
			(isDirectoryKey && workingDirectoryRef?.handleKeydown(event)) ||
			pickers.handleKeydown(event)
		) {
			event.preventDefault();

			return;
		}

		if (event.key === KeyboardKey.ENTER && !event.shiftKey && !isIMEComposing(event)) {
			const isModifier = event.ctrlKey || event.metaKey;
			// Enter sends and Ctrl/Cmd+Enter adds a line, the other way round when sending
			// on Enter is off or the keyboard is on screen, whose Return has no Shift;
			// Shift+Enter always adds one. Skipping submit lets the editor's newline through
			const sendOnEnter = currentConfig.sendOnEnter !== false && !deviceStore.isTouch;

			if (isModifier === sendOnEnter) return;

			event.preventDefault();

			void send();
		}
	}

	function handlePaste(event: ClipboardEvent) {
		if (!event.clipboardData) return;

		const files = Array.from(event.clipboardData.items)
			.filter((item) => item.kind === 'file')
			.map((item) => item.getAsFile())
			.filter((file): file is File => file !== null);

		if (files.length > 0) {
			event.preventDefault();
			onFilesAdd?.(files);

			return;
		}

		const text = event.clipboardData.getData(MimeTypeText.PLAIN);

		if (text.startsWith(CLIPBOARD_CONTENT_QUOTE_PREFIX)) {
			const parsed = parseClipboardContent(text);

			if (parsed.textAttachments.length > 0 || parsed.mcpPromptAttachments.length > 0) {
				event.preventDefault();
				value = parsed.message;
				onValueChange?.(parsed.message);

				// Handle text attachments as files
				if (parsed.textAttachments.length > 0) {
					const attachmentFiles = parsed.textAttachments.map(
						(att) =>
							new File([att.content], att.name, {
								type: MimeTypeText.PLAIN
							})
					);

					onFilesAdd?.(attachmentFiles);
				}

				// Handle MCP prompt attachments as ChatUploadedFile with mcpPrompt data
				if (parsed.mcpPromptAttachments.length > 0) {
					const mcpPromptFiles: ChatUploadedFile[] = parsed.mcpPromptAttachments.map((att) => ({
						file: new File([att.content], `${att.name}${FileExtensionText.TXT}`, {
							type: MimeTypeText.PLAIN
						}),
						id: uuid(),
						isLoading: false,
						mcpPrompt: {
							arguments: att.arguments,
							promptName: att.promptName,
							serverName: att.serverName
						},
						name: att.name,
						size: att.content.length,
						textContent: att.content,
						type: SpecialFileType.MCP_PROMPT
					}));

					uploadedFiles = [...uploadedFiles, ...mcpPromptFiles];
					onUploadedFilesChange?.(uploadedFiles);
				}

				setTimeout(() => {
					inputRef?.focus();
				}, 10);

				return;
			}
		}

		if (
			text.length > 0 &&
			pasteLongTextToFileLength > 0 &&
			text.length > pasteLongTextToFileLength
		) {
			event.preventDefault();

			const textFile = new File([text], 'Pasted', {
				type: MimeTypeText.PLAIN
			});

			onFilesAdd?.([textFile]);
		}
	}

	// Deferred so the closing popover's focus scope tears down first -
	// bits-ui yanks a synchronous focus() back into the still-mounted popover.
	function refocusInput() {
		queueMicrotask(() => inputRef?.focus());
	}

	// A flow outside the chat, e.g. the models page returning to it, asks for the
	// composer back. Focus on a frame of its own, once the route has settled.
	$effect(() => {
		if (!uiStore.composerFocusRequested) return;

		uiStore.composerFocusRequested = false;

		setTimeout(() => inputRef?.focus(), 0);
	});

	// Splice the mention link in place of the `@<query>` token. Uses the
	// live cursor, not a stale snapshot - the token may have been edited.
	function handleMentionSelect(entry: FileMentionEntry) {
		const cursor = inputRef?.getCaretOffset() ?? value.length;
		const token = findMentionToken(value, cursor);

		if (!token) return;

		const built = buildMentionInsertion(entry, value, token);

		if (!built) return;

		// one undoable edit; the input reports the new value like typing
		inputRef?.replaceText(built.newValue, built.caretOffset);

		if (entry.type === FileMentionEntryType.FILE) onFileMention?.(entry.path);
	}

	function handleMicClick() {
		// a phone shows no tooltip on a tap, so the reason comes as a toast
		if (voice.isActive) {
			void voice.stop();

			return;
		}

		if (micUnavailableReason) {
			toast.error(micUnavailableReason);

			return;
		}

		void voice.start();
	}

	// the audio set-up takes a moment, so it is made while the message is being written;
	// it asks for no microphone, so the browser shows no recording indicator
	function handleFocusIn(event: FocusEvent) {
		if (voice.showButton && !voice.isActive) warmUpVoiceCapture();

		// the voice message's live text shown as the placeholder turns into text to edit
		if (voicePlaceholder && (event.target as Element | null)?.closest(VOICE_EDITOR_SELECTOR)) {
			voice.adoptLiveText();
		}
	}

	// a send asked for while the dictated text is still being refined waits for it
	let isSendWaiting = $state(false);

	/** Sends the message; dictated text that is still being refined is sent refined. */
	async function submit() {
		if (!canSubmit || disabled || hasLoadingAttachments || isSendWaiting) return;

		// sending closes the directory picker first, so its `/cwd` command is not sent as text
		if (pickers.isWorkingDirectoryPickerOpen) {
			pickers.handleWorkingDirectoryClose();

			if (!canSubmit) return;
		}

		if (voice.isRefining) {
			isSendWaiting = true;

			try {
				await voice.settled();
				await tick();
			} finally {
				isSendWaiting = false;
			}

			if (!canSubmit || disabled || hasLoadingAttachments) return;
		}

		onSubmit?.();
	}

	/** Stops the recording and sends the message once its text or clip is in the form. */
	async function handleStopAndSend() {
		await voice.stop();
		await tick();
		await submit();
	}

	/** Enter and the send button: a running recording stops and goes with the message. */
	function send() {
		return voice.isActive ? handleStopAndSend() : submit();
	}

	// recording, streaming, the caption, attachments and the switch between one row and two change
	// the card's height: it eases from the old height to the new one instead of jumping. Typing is
	// left out, so the text grows under the caret at once
	let cardColumnEl: HTMLDivElement | undefined = $state();
	const cardHeight = useSmoothHeight(() => cardEl, {
		durationMs: CHAT_FORM_HEIGHT_TRANSITION_MS,
		easing: CHAT_FORM_CONTROLS_EASE,
		isEnabled: () => !isExpanded
	});
	let cardHeightKey = $derived(
		[
			voice.isActive,
			voice.state,
			isLoading,
			isSingleRow,
			!!voiceCaption,
			(attachments?.length ?? 0) + uploadedFiles.length
		].join()
	);

	// plays once every change of this update is drawn, the switch between one row and two included
	$effect.pre(() => {
		void cardHeightKey;

		untrack(() => {
			cardHeight.capture();

			void tick().then(() => {
				// the column's parts size to their content, unlike the column, which the card stretches
				cardHeight.watch([...(cardColumnEl?.children ?? [])] as HTMLElement[]);

				cardHeight.play();
			});
		});
	});

	// a voice message goes out by itself once the speaker pauses, as in a conversation; dictation
	// stays in the input to be read over
	let endOfTurn: PauseDetector | null = null;

	$effect(() => {
		const level = voice.levels.at(-1) ?? 0;

		if (
			voice.state !== ChatFormVoiceState.RECORDING ||
			voice.mode !== VoiceMode.VOICE_MESSAGE ||
			isLoading
		) {
			endOfTurn = null;

			return;
		}

		endOfTurn ??= new PauseDetector({
			intervalMs: VOICE_LEVELS_INTERVAL_MS,
			maxSegmentMs: Infinity,
			pauseMs: VOICE_AUTO_SEND_PAUSE_MS
		});

		if (!endOfTurn.push(level)) return;

		endOfTurn = null;
		untrack(() => void handleStopAndSend());
	});

	// Escape drops a recording, or else stops the reply, wherever the focus is. On the body, so it
	// runs before the overlays' document listeners: a tooltip closing on Escape does not take the key
	function handleBodyKeydown(event: KeyboardEvent) {
		if (event.key !== KeyboardKey.ESCAPE || event.defaultPrevented) return;

		if (document.querySelector(OPEN_OVERLAY_SELECTOR)) return;

		if (voice.isActive) {
			event.preventDefault();
			voice.cancel();

			return;
		}

		// the system message editor and a message edit take Escape in their own window listeners
		if (!isLoading || systemMode || chatStore.isEditing() || isIMEComposing(event)) return;

		event.preventDefault();
		onStop?.();
	}
</script>

<svelte:body onkeydown={handleBodyKeydown} />

{#snippet recordingRow()}
	<ChatFormActionsRecording
		elapsedMs={voice.elapsedMs}
		levels={voice.levels}
		mode={voice.mode}
		onCancel={voice.cancel}
		quiet={voice.quiet}
		state={voice.state}
	/>
{/snippet}

{#snippet systemMessageLeading()}
	{#if systemMessageAttachment}
		<ChatFormSystemMessageAttachment content={systemMessageAttachment} {disabled} />
	{/if}
{/snippet}

<ChatFormInputFileInputInvisible bind:this={fileInputRef} onFileSelect={handleFileSelect} />

<form
	class={[
		// one flex column in both states, so expanding changes only sizes, which ease
		'relative flex flex-col',
		// expanded, the form never outgrows the room under the tabs (the whole screen on a
		// phone): the page never scrolls, the editor does
		isExpanded &&
			'max-h-[calc(100dvh-var(--chat-tabs-offset,0px)-var(--chat-form-padding-top)-2rem)] max-md:max-h-dvh',
		className
	]}
	onfocusin={handleFocusIn}
	onsubmit={(event) => {
		event.preventDefault();
		void send();
	}}
>
	<!-- the pickers' own triggers fill this box, so all of them share the anchor -->
	<div
		bind:this={pickerAnchor}
		style:height="{pickerAnchorBox.height}px"
		style:top="{pickerAnchorBox.top}px"
		class="pointer-events-none absolute right-0 left-0"
	>
		<ChatFormPickers
			bind:this={pickersRef}
			anchor={activePickerAnchor}
			commandQuery={pickers.commandQuery}
			commands={pickers.availableCommands}
			{composer}
			isCommandPickerOpen={pickers.isCommandPickerOpen}
			isMentionPickerOpen={pickers.isMentionPickerOpen}
			mentionQuery={pickers.mentionQuery}
			onCommandPickerClose={pickers.handleCommandPickerClose}
			onCommandSelect={pickers.handleCommandSelect}
			onMentionOpened={() => inputRef?.focus()}
			onMentionPickerClose={pickers.handleMentionPickerClose}
			onMentionSelect={handleMentionSelect}
			onPickerClose={pickers.handlePickerClose}
			openPickerId={pickers.openPickerId}
			pickerQuery={pickers.pickerQuery}
			pickers={contributedPickers}
			scopePath={pickers.mentionScopePath}
		/>
	</div>

	<!-- in plain chat the card rests lower, in the room the agent row keeps (see cardDrop) -->
	<div
		style:--chat-form-card-drop="{cardDrop}px"
		style:transition={isSwapping
			? `translate ${CHAT_FORM_CONTROLS_GROW_MS}ms ${CHAT_FORM_CONTROLS_EASE} ${CHAT_FORM_CONTROLS_FADE_MS}ms`
			: undefined}
		class={[
			'relative z-10 flex min-h-0 shrink flex-col translate-y-(--chat-form-card-drop) md:group-data-[chat-form-lifted]/chat-form-host:translate-y-0',
			'motion-reduce:transition-none'
		]}
	>
		<!-- behind the card the page's background fades in over its upper half and stays solid over
		     its lower half, so messages scrolling under the form are gone by its rounded corners -->
		<div
			aria-hidden="true"
			class="pointer-events-none absolute inset-x-0 top-0 bottom-0 -z-10 bg-linear-to-b from-transparent via-background via-50% to-background md:group-data-[chat-form-lifted]/chat-form-host:hidden"
		></div>

		<div
			bind:this={cardEl}
			class={[
				'chat-form-surface group/chat-form relative flex shrink flex-col overflow-hidden outline-none transition-[min-height,padding,border-radius,border-color,background-color] duration-400 ease-[var(--chat-form-resize-ease,cubic-bezier(0.3,1.12,0.5,1))] motion-reduce:transition-none',
				isSingleRow ? 'rounded-(--chat-form-single-row-radius)' : 'rounded-4xl md:rounded-3xl',
				// on a phone the sheet's animation moves it (see useChatFormExpansion): only its
				// border, hidden on the sheet, fades back in after
				'max-md:transition-[border-color] max-md:duration-200',
				// Expanded, it opens to about half the screen, or on a new chat (where the page
				// sets how far the form drops) to its collapsed height plus that drop, so its top
				// edge stays put. The collapsed height is held at the card's real one while it moves
				'[--chat-form-expanded-min-height:calc(var(--chat-form-drop)+var(--chat-form-collapsed-height))]',
				isExpanded
					? 'min-h-[min(var(--chat-form-expanded-min-height,50dvh),calc(100dvh-var(--chat-tabs-offset,0px)-var(--chat-form-padding-top)-5rem))]'
					: ['min-h-0', expandable && !isSingleRow && 'md:min-h-(--chat-form-collapsed-height)'],
				// the phone sheet's fill is opaque, so Safari's toolbar strip can match it and it
				// needs no backdrop blur, the costliest thing to repaint
				(isExpanded || expansion.isBlurHeld) && 'max-md:backdrop-blur-none',
				isExpanded && [
					// its actions keep the collapsed form's gap from the screen's bottom, or ride
					// 0.5rem above the keyboard (unset, the second term is 0)
					'max-md:min-h-dvh max-md:rounded-none max-md:pb-[max(var(--chat-form-bottom-position,0px),calc(var(--keyboard-inset,-0.5rem)+0.5rem))]',
					// clear of the status bar, which an installed app draws over the page
					'max-md:pt-safe',
					// no rim, ring or visible border along the screen's edges; the border stays
					// transparent so nothing inside shifts by its width
					'max-md:[--glass-edge:transparent] max-md:[--glass-edge-focus:transparent] max-md:[--glass-highlight:transparent]',
					'max-md:border-transparent max-md:focus-within:border-transparent max-md:dark:border-transparent max-md:dark:focus-within:border-transparent',
					EXPANDED_SHEET_FILL
				],
				// a dashed outline stands in for the card's edge, drawn inside it: the card keeps its size
				systemMode &&
					'!bg-muted !outline-2 -outline-offset-2 !outline-dashed !outline-border/50 [--glass-edge-focus:transparent] [--glass-edge:transparent]',
				disabled && 'cursor-not-allowed opacity-60'
			]}
			{...{ [UI_DATA_ATTRS.MENTION_FOCUS]: focusedMentionPath !== null || undefined }}
			data-single-row={isSingleRow || undefined}
			data-slot="input-area"
		>
			<!-- a single row has no room for it: a message that fits one row stays in it -->
			{#if expandable && !isSingleRow}
				<ActionIcon
					class={expandToggleClass}
					icon={isExpanded ? Minimize : Maximize}
					iconSize={ICON_CLASS_DEFAULT}
					onclick={expansion.toggle}
					tooltip={isExpanded ? 'Collapse editor' : 'Expand editor'}
				/>
			{/if}

			<div
				bind:this={cardColumnEl}
				class={[
					'relative flex flex-1 shadow-(--elevation-control) transition-shadow focus-within:shadow-(--elevation-surface)',
					// the add button, the text and the rest of the actions, or the text above them
					isSingleRow
						? 'items-center gap-2 rounded-(--chat-form-single-row-radius) px-3 py-2.5 in-data-height-easing:mt-auto in-data-height-easing:flex-none'
						: 'min-h-12 flex-col rounded-4xl py-2 pb-2.25 md:rounded-3xl md:py-3!',
					// the phone sheet is wider than the collapsed card by the page's side inset: its
					// content is inset by as much, so nothing reflows while it moves
					isExpanded && 'max-md:px-(--chat-form-side-inset)',
					// the sheet meets the screen's edges: no corners, and no shadow along them
					isExpanded && 'max-md:rounded-none max-md:shadow-none max-md:focus-within:shadow-none'
				]}
			>
				<ChatFormInput
					bind:contentHeight={textHeight}
					bind:this={inputRef}
					bind:value
					class={isSingleRow ? 'pr-1' : ['px-5 py-1.5 md:pt-0', expandable && 'pr-12']}
					compact={isSingleRow}
					{disabled}
					expanded={isExpanded}
					onInput={() => {
						voice.handleUserInput();
						pickers.handleInput();
						onValueChange?.(value);
					}}
					onKeydown={handleKeydown}
					onPaste={handlePaste}
					placeholder={voicePlaceholder ?? placeholder}
				/>

				{#each contributedAttachments as source (source)}
					<source.component class="mb-3" />
				{/each}

				<!-- under the text, above the actions: the message reads first, what goes with it after.
				     Never in a single row, which the form leaves while anything is attached -->
				<ChatAttachmentsList
					bind:uploadedFiles
					activeModelId={activeModelId ?? undefined}
					{attachments}
					class="pt-2 pb-3 {CHAT_FORM_ATTACHMENT_ENTER_CLASS}"
					imageHeight={CHAT_FORM_ATTACHMENT_IMAGE_HEIGHT_CLASS}
					leading={systemMessageAttachment ? systemMessageLeading : undefined}
					limitToSingleRow
					onFileRemove={handleFileRemove}
					style="scroll-padding: 1rem;"
				/>

				<!-- its own box, so the phone sheet can hold it by the bottom edge while it moves -->
				<div bind:this={actionsEl} class={isSingleRow ? 'contents' : 'relative mt-auto'}>
					{#if voiceCaption}
						<p
							aria-live="polite"
							class="line-clamp-2 px-5 pb-2 text-body-sm break-words text-muted-foreground"
							data-slot="voice-caption"
						>
							<VoiceSpokenText live text={voiceCaption} />
						</p>
					{/if}

					<ChatFormActions
						bind:this={chatFormActionsRef}
						canSend={canSubmit || canSendRecording}
						class={isSingleRow ? undefined : 'px-3'}
						{disabled}
						inline={isSingleRow}
						isLoading={isLoading && !systemMode}
						isReasoning={chatStore.isReasoning}
						{isSendWaiting}
						isVoiceRefining={voice.isRefining}
						micWarning={micUnavailableReason ?? micError}
						onAddMenuOpen={() => (isToolsPanelOpen = false)}
						onFileUpload={handleFileUpload}
						onFilesSelect={handleFileSelect}
						onMicClick={handleMicClick}
						{onStop}
						onSystemModeExit={systemMode ? onSystemModeExit : undefined}
						onSystemPromptClick={() =>
							onSystemPromptClick?.({ files: uploadedFiles, message: value })}
						onToolsClick={() => (isToolsPanelOpen = true)}
						onWorkingDirectoryChange={handleWorkingDirectoryChange}
						onWorkingDirectoryClick={isWorkingDirectoryInAddMenu
							? pickers.handleWorkingDirectoryOpen
							: undefined}
						recording={voice.isActive ? recordingRow : undefined}
						{showAddButton}
						showModelControls={modelControlsInForm}
						showModelSelector={isModelSelectorShown}
						showPermissionMode={permissionInPicker}
						voice={{
							action: voice.label,
							hint: voice.hint,
							prepare: voice.prepare,
							recording: voice.isActive,
							show: voice.showButton,
							unavailableReason: voice.unavailableReason,
							unprepare: voice.unprepare
						}}
						workingDirectory={cwd}
					/>
				</div>
			</div>
		</div>
	</div>

	{#if deviceStore.isMobile}
		<ContextGaugeDrawer />
	{/if}

	<!-- iOS Safari tints its bottom toolbar from a solid fixed element at the screen's bottom
	     edge: this strip carries the sheet's fill while it rests -->
	{#if isExpanded && !expansion.isSheetMoving && deviceStore.isIOSSafari}
		<div
			aria-hidden="true"
			class={[
				'pointer-events-none fixed inset-x-0 bottom-0 -z-10 h-3 md:hidden',
				EXPANDED_SHEET_FILL
			]}
		></div>
	{/if}

	<ChatFormToolsPopover bind:open={isToolsPanelOpen} anchor={cardEl} />

	<!-- The chips sit under the card. On a new chat, where the page centres the form, they
	     hang below it and take no room: the card stays where it is as they come and go. Writing a
	     system message is about that message alone, so the folder, the approvals, the model and its
	     context step out with it -->
	{#if !systemMode}
		<!-- the row under the card keeps its room whether its agent controls show or not, so the
		     messages above never move: in plain chat the card slides down into that room instead
		     (see cardDrop); on a new chat the row hangs below and takes no room -->
		<div
			class={[
				// down to the screen's bottom on the page's own background, so messages scrolling under
				// the form never show below it; the padding is the form's gap from the bottom
				'w-full bg-background md:pb-2',
				'md:group-data-[chat-form-lifted]/chat-form-host:absolute md:group-data-[chat-form-lifted]/chat-form-host:top-full md:group-data-[chat-form-lifted]/chat-form-host:bg-transparent md:group-data-[chat-form-lifted]/chat-form-host:pb-0'
			]}
		>
			<div
				style:height={rowExpanded ? undefined : `${rowHeight}px`}
				style:min-height="{rowHeight}px"
				class="flex w-full flex-wrap items-center gap-x-1 gap-y-1 px-1 pt-1.5"
			>
				<!-- every control here is the same 24px key with the same text, centred on one line: the
				     row sets their place under the card, none of them its own -->
				{#if showWorkingDirectory}
					<!-- opened from the chip, the + menu, a phone chat's header or `/cwd` -->
					<div {...agentItem}>
						<ChatFormCurrentWorkingDirectory
							bind:query={pickers.workingDirectoryQuery}
							bind:this={workingDirectoryRef}
							anchor={cardEl}
							directory={cwd}
							{disabled}
							inline={pickers.isWorkingDirectoryInline}
							isOpen={pickers.isWorkingDirectoryPickerOpen}
							onChange={handleWorkingDirectoryChange}
							onClose={pickers.handleWorkingDirectoryClose}
							onOpen={pickers.handleWorkingDirectoryOpen}
							showChip={showWorkingDirectoryChip}
						/>
					</div>
				{/if}

				{#if systemMessageChip}
					<ChatFormSystemMessageChip content={systemMessageChip} {disabled} />
				{/if}

				{#if showBackgroundTasks}
					<!-- the shell tool's tasks running in the background, an agent control like the rest -->
					<div {...agentItem}>
						<ChatFormBackgroundTasks />
					</div>
				{/if}

				<!-- across from the folder: the approvals with llama-server's tools on, the model
				     and its context; all of them fade in and out together -->
				<div {...agentItem} class="ml-auto flex items-center gap-0.5">
					{#if showPermissionMode && !permissionInPicker}
						<ChatFormPermissionMode {disabled} />
					{/if}

					{#if isModelSelectorShown && !deviceStore.isMobile}
						<!-- the model selector and its reasoning trigger -->
						<div class="flex items-center gap-0">
							<ModelsSelector
								bind:this={modelSelectorRef}
								{disabled}
								forceForegroundText
								showReasoning
								useGlobalSelection
							/>
						</div>
					{/if}

					<!-- right of the model: its spinner while it loads, how full the context is (empty on
					     a new chat), and for a model not loaded the context it would have -->
					<!-- only while the row is shown: with the model in the form, the form has the gauge, and two
					     would open their popovers together, as they share one open state -->
					{#if !agentRowHidden && !deviceStore.isMobile && contextStatsStore.activeModelId}
						<ChatFormContextGauge class="size-6" />
					{/if}
				</div>
			</div>
		</div>
	{/if}
</form>

<style>
	/* While a mention or the attachment it added is hovered (see handleMentionHover), the
	   pair stays as it is and the rest of the message and the other attachments step back */
	.chat-form-surface :global(.cm-content),
	.chat-form-surface :global([data-mention-path]),
	.chat-form-surface :global([data-attachment] > *) {
		transition:
			color 150ms ease-out,
			opacity 150ms ease-out;
	}

	.chat-form-surface[data-mention-focus] :global(.cm-content) {
		color: color-mix(in oklab, currentColor 40%, transparent);
	}

	.chat-form-surface[data-mention-focus]
		:global(.cm-content [data-mention-path]:not([data-mention-active])),
	.chat-form-surface[data-mention-focus] :global([data-attachment]:not([data-mention-active]) > *) {
		opacity: 0.4;
	}
</style>
