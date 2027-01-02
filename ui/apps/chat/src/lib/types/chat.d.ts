import type { ApiChatCompletionToolCall, ApiChatMessageData } from './api';
import type { DatabaseMessage, DatabaseMessageExtra } from './database';
import type {
	AttachmentAction,
	AttachmentItemEnabledWhen,
	AttachmentMenuItemId,
	ChatFormCommandAction,
	ErrorDialogType,
	FileMentionEntryType,
	MessageRole
} from '#lib/enums/index.ts';
import type { ComposerCommand } from '#lib/extensions/points/composer.ts';
import type { Component } from 'svelte';

/**
 * A single item in the chat form attachment menu.
 */
export interface AttachmentMenuItem {
	/** Unique identifier for the item */
	id: AttachmentMenuItemId;
	/** Display label */
	label: string;
	/** Lucide icon component */
	icon: Component;
	/** Extra CSS class applied to the item (e.g. for test selectors) */
	class?: string;
	/** Whether the item requires a specific modality to be enabled */
	enabledWhen?: AttachmentItemEnabledWhen;
	/** Tooltip shown when the item is disabled */
	disabledTooltip?: string;
	/** Callback key on the Props interface to invoke when clicked */
	action: AttachmentAction;
	/** Whether this item has a tooltip even when enabled (uses dynamic text) */
	hasEnabledTooltip?: boolean;
}

export interface ChatUploadedFile {
	id: string;
	name: string;
	size: number;
	type: string;
	file: File;
	preview?: string;
	/** Pages of a PDF whose first page `preview` shows, so a thumbnail can count the rest. */
	pdfPageCount?: number;
	textContent?: string;
	mcpPrompt?: {
		serverName: string;
		promptName: string;
		arguments?: Record<string, string>;
	};
	isLoading?: boolean;
	loadError?: string;
	/** A voice message recorded in the chat form. */
	voice?: ChatUploadedVoice;
	/** Path of the server file an `@` mention attached: the attachment lives as long as the mention. */
	mentionPath?: string;
}

/** What a voice message recorded in the chat form carries besides its WAV file. */
export interface ChatUploadedVoice {
	durationMs: number;
	peaks: number[];
}

export interface ChatAttachmentDisplayItem {
	id: string;
	name: string;
	size?: number;
	preview?: string;
	isImage: boolean;
	isLoading?: boolean;
	loadError?: string;
	uploadedFile?: ChatUploadedFile;
	attachment?: DatabaseMessageExtra;
	attachmentIndex?: number;
	textContent?: string;
}

export interface ChatMessageSiblingInfo {
	message: DatabaseMessage;
	siblingIds: string[];
	currentIndex: number;
	totalSiblings: number;
}

export interface ChatMessagePromptProgress {
	cache: number;
	processed: number;
	time_ms: number;
	total: number;
}

export interface ChatMessageTimings {
	cache_n?: number;
	predicted_ms?: number;
	predicted_n?: number;
	prompt_ms?: number;
	prompt_n?: number;
	agentic?: ChatMessageAgenticTimings;
	/**
	 * Compaction nodes only: the summarization request that wrote the summary,
	 * kept apart from the prompt timings the post-compaction pre-encode stamps
	 * for the context gauge (those describe the reduced context, not the work
	 * the summary cost).
	 */
	compaction?: ChatMessageCompactionTimings;
}

export interface ChatMessageCompactionTimings {
	cache_n?: number;
	predicted_ms?: number;
	predicted_n?: number;
	prompt_ms?: number;
	prompt_n?: number;
}

export interface ChatMessageAgenticTimings {
	turns: number;
	toolCallsCount: number;
	toolsMs: number;
	toolCalls?: ChatMessageToolCallTiming[];
	perTurn?: ChatMessageAgenticTurnStats[];
	/** Wall time of the whole task, from the prompt to the last token, waits included. */
	totalMs?: number;
	llm: {
		predicted_n: number;
		predicted_ms: number;
		prompt_n: number;
		prompt_ms: number;
	};
}

export interface ChatMessageAgenticTurnStats {
	turn: number;
	llm: {
		predicted_n: number;
		predicted_ms: number;
		prompt_n: number;
		prompt_ms: number;
	};
	toolCalls: ChatMessageToolCallTiming[];
	toolsMs: number;
}

export interface ChatMessageToolCallTiming {
	/** The call's id; older messages lack it and the wall-clock times. */
	id?: string;
	name: string;
	duration_ms: number;
	success: boolean;
	/** Wall-clock start and end (ms since epoch), waits for approval included. */
	startedAt?: number;
	endedAt?: number;
}

/**
 * Callbacks for streaming chat responses (used by both agentic and non-agentic paths)
 */
export interface ChatStreamCallbacks {
	onChunk?: (chunk: string) => void;
	onReasoningChunk?: (chunk: string) => void;
	onToolCallsStreaming?: (toolCalls: ApiChatCompletionToolCall[]) => void;
	onModel?: (model: string) => void;
	onCompletionId?: (id: string) => void;
	onTimings?: (timings?: ChatMessageTimings, promptProgress?: ChatMessagePromptProgress) => void;
	onAssistantTurnComplete?: (
		content: string,
		reasoningContent: string | undefined,
		timings: ChatMessageTimings | undefined,
		toolCalls: ApiChatCompletionToolCall[] | undefined
	) => Promise<void>;
	createToolResultMessage?: (
		toolCallId: string,
		content: string,
		extras?: DatabaseMessageExtra[],
		toolCwd?: string
	) => Promise<DatabaseMessage>;
	updateToolResultMessage?: (
		messageId: string,
		content: string,
		extras?: DatabaseMessageExtra[]
	) => Promise<void>;
	createAssistantMessage?: () => Promise<DatabaseMessage>;
	onFlowComplete?: (timings?: ChatMessageTimings) => void;
	onError?: (error: Error) => void;
	onTurnComplete?: (intermediateTimings: ChatMessageTimings) => void;
	/**
	 * Before each step of the run, with the last request's timings: resolve the messages the step
	 * sends instead, e.g. once the conversation was compacted, or nothing to send them as they are.
	 */
	prepareTurn?: (
		lastTimings: ChatMessageTimings | undefined
	) => Promise<ApiChatMessageData[] | undefined>;
}

/**
 * Error dialog state for displaying server/timeout errors
 */
export interface ErrorDialogState {
	type: ErrorDialogType;
	message: string;
	contextInfo?: { n_prompt_tokens: number; n_ctx: number };
}

/**
 * Live processing stats during prefill
 */
export interface LiveProcessingStats {
	tokensProcessed: number;
	totalTokens: number;
	timeMs: number;
	tokensPerSecond: number;
	etaSecs?: number;
}

/**
 * Live generation stats during token generation
 */
export interface LiveGenerationStats {
	tokensGenerated: number;
	timeMs: number;
	tokensPerSecond: number;
}

/**
 * Options for getting attachment display items
 */
export interface AttachmentDisplayItemsOptions {
	uploadedFiles?: ChatUploadedFile[];
	attachments?: DatabaseMessageExtra[];
}

/**
 * Result of file processing operation
 */
export interface FileProcessingResult {
	extras: DatabaseMessageExtra[];
	emptyFiles: Pick<ChatUploadedFile, 'id' | 'name'>[];
	failedFiles: string[];
}

/**
 * A file or folder picked in the @-mention picker. `path` is the absolute
 * server-side path; `name` is the basename.
 */
export interface FileMentionEntry {
	path: string;
	name: string;
	type: FileMentionEntryType;
}

/** What gates the built-in slash commands. */
export interface ChatCommandsOptions {
	/** Gates `/compact`. */
	canCompact: () => boolean;
	/** Gates `/model`. */
	showModelSelector: boolean;
	/** Gates `/cwd`. */
	hasCwdTools: () => boolean;
	/** Gates `/system-message`. */
	canEditSystemMessage: () => boolean;
}

interface ChatFormCommandBase {
	name: string;
	description: string;
	/** Extra search terms that should match this command in the picker. */
	keywords?: string[];
	disabled: boolean;
	/** Takes an argument after a space (`/cwd ~/git`); the others end at their name. */
	takesArgument?: boolean;
}

/** A built-in slash command: the chat form knows what its `action` does. */
interface ChatFormBuiltInCommand extends ChatFormCommandBase {
	action: ChatFormCommandAction;
}

/** A slash command an extension contributes: it brings what it does. */
interface ChatFormContributedCommand extends ChatFormCommandBase {
	run: ComposerCommand['run'];
}

/**
 * A slash command surfaced by the `/` command picker. `disabled` marks a
 * command whose backing capability is unavailable (e.g. `/cwd` when no
 * tool uses a working directory): visible but greyed out and not selectable.
 */
export type ChatFormCommand = ChatFormBuiltInCommand | ChatFormContributedCommand;

/**
 * Data shown in the message delete confirmation dialog.
 */
export interface ChatMessageDeletionInfo {
	totalCount: number;
	userMessages: number;
	assistantMessages: number;
	messageTypes: string[];
}

/**
 * Conversation-level message operations owned by ChatMessages (store calls + list
 * refresh + user-action notification), passed to each ChatMessage as a prop.
 */
export interface ChatMessageActions {
	copy: (message: DatabaseMessage, contentOverride?: string) => void;
	delete: (message: DatabaseMessage) => void;
	navigateToSibling: (siblingId: string) => void;
	editWithBranching: (
		message: DatabaseMessage,
		newContent: string,
		newExtras?: DatabaseMessageExtra[]
	) => void;
	editWithReplacement: (
		message: DatabaseMessage,
		newContent: string,
		shouldBranch: boolean
	) => void;
	editUserMessagePreserveResponses: (
		message: DatabaseMessage,
		newContent: string,
		newExtras?: DatabaseMessageExtra[]
	) => void;
	regenerateWithBranching: (message: DatabaseMessage, modelOverride?: string) => void;
	/** Re-runs the summary of an existing compaction node and replaces it. */
	regenerateCompaction: (message: DatabaseMessage) => void;
	continueAssistantMessage: (message: DatabaseMessage) => void;
	forkConversation: (
		message: DatabaseMessage,
		options: { name: string; includeAttachments: boolean }
	) => void;
}

/**
 * Per-message actions and state. Set once per message in ChatMessage.svelte and
 * consumed by its descendants (action icons, branching controls).
 */
export interface ChatMessageActionsContext {
	readonly siblingInfo: ChatMessageSiblingInfo | null;
	readonly deletionInfo: ChatMessageDeletionInfo | null;
	readonly showDeleteDialog: boolean;
	readonly showForkDialog: boolean;
	copy: () => void;
	requestDelete: () => void;
	confirmDelete: () => void;
	setShowDeleteDialog: (show: boolean) => void;
	setShowForkDialog: (show: boolean) => void;
	navigateToSibling: (siblingId: string) => void;
	forkConversation?: (options: { name: string; includeAttachments: boolean }) => void;
	/** Shares the conversation up to this message; absent in a build without sharing. */
	share?: () => void;
}

export interface ChatMessageEditState {
	readonly isEditing: boolean;
	readonly editedContent: string;
	readonly editedExtras: DatabaseMessageExtra[];
	readonly editedUploadedFiles: ChatUploadedFile[];
	readonly originalContent: string;
	readonly originalExtras: DatabaseMessageExtra[];
	readonly showSaveOnlyOption: boolean;
	readonly showBranchAfterEditOption: boolean;
	readonly shouldBranchAfterEdit: boolean;
	readonly messageRole: MessageRole;
	readonly rawEditContent?: string;
}

export interface ChatMessageEditActions {
	setContent: (content: string) => void;
	setExtras: (extras: DatabaseMessageExtra[]) => void;
	setUploadedFiles: (files: ChatUploadedFile[]) => void;
	save: () => void;
	saveOnly: () => void;
	cancel: () => void;
	startEdit: () => void;
}

export interface ChatMessageAssistantEditActions {
	setShouldBranchAfterEdit: (value: boolean) => void;
}

export type ChatMessageEditContext = ChatMessageEditState &
	ChatMessageEditActions &
	Partial<ChatMessageAssistantEditActions>;

/**
 * Actions and capability flags for the ChatForm add-menu. Set once in
 * ChatFormActions.svelte and consumed by its deep descendants (the add sheet
 * and dropdown) to avoid relaying them through props.
 */
export interface ChatFormActionsContext {
	readonly disabled: boolean;
	readonly hasAudioModality: boolean;
	readonly hasVideoModality: boolean;
	readonly hasVisionModality: boolean;
	onFileUpload?: () => void;
	/** Adds files picked outside the form's own file input, such as the camera or photo library. */
	onFilesSelect?: (files: File[]) => void;
	onSystemPromptClick?: () => void;
	/** Called as the + menu opens. */
	onAddMenuOpen?: () => void;
	/** Opens the tools panel under the chat form; set where the + menu offers it. */
	onToolsClick?: () => void;
	/** Opens the working directory picker; set where the + menu offers it. */
	onWorkingDirectoryClick?: () => void;
	/** The working directory's name in the + menu, or what sets one. */
	readonly workingDirectoryLabel: string;
	/** The working directory's abbreviated path, or null when none is set. */
	readonly workingDirectory: string | null;
	/** The working directory's full path, as the picker takes it; null when none is set. */
	readonly workingDirectoryPath: string | null;
	/** Sets or clears the working directory; set where it can be picked in place. */
	onWorkingDirectoryChange?: (directory: string | null) => void;
}
