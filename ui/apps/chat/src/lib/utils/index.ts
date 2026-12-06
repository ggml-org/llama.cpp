/**
 * Unified exports for all utility functions
 * Import utilities from '#lib/utils/index.ts' for cleaner imports
 *
 * For browser-only utilities (pdf-processing, audio-recording, svg-to-png,
 * webp-to-png, process-uploaded-files, convert-files-to-extra), use:
 * import { ... } from '#lib/utils/browser-only.ts'
 */

// API utilities
export { getAuthHeaders, getJsonHeaders, sanitizeHeaders } from './api-headers';
export { ApiError, apiDelete, apiFetch, apiFetchWithParams, apiPost } from './api-fetch';
export { withBase } from './base-path';
export { getServerBase, loadServerConfig, serverUrl, setServerBase } from './server-config';
export { validateApiKey } from './api-key-validation';

// Attachment utilities
export { getAttachmentDisplayItems, isMcpPrompt, isMcpResource } from './attachment-display';
export {
	imageExtras,
	isAudioFile,
	isImageFile,
	isMediaExtra,
	isPdfFile,
	isTextFile,
	isVideoFile
} from './attachment-type';

// Textarea utilities
export { default as autoResizeTextarea } from './autoresize-textarea';

// Branching utilities
export {
	filterByLeafNodeId,
	findMessageById,
	findLeafNode,
	findDescendantMessages,
	getMessageSiblings,
	buildSiblingInfoMap
} from './branching';

// Conversation traces (sharing to Hugging Face)
export {
	buildConversationTrace,
	buildTracePreview,
	type ConversationTraceOptions
} from './conversation-trace';

// Code
export {
	highlightCode,
	isHighlightLanguageLoaded,
	loadHighlightLanguages,
	detectIncompleteCodeBlock,
	splitGluedClosingCodeFences,
	trimCodePadding,
	type IncompleteCodeBlock
} from './code';

// Config helpers
export {
	setConfigValue,
	getConfigValue,
	configToParameterRecord,
	isSettingShownOn
} from './config-helpers';

// Settings search
export { revealSetting, searchSettingsSections, SETTING_ROW_ATTRIBUTE } from './settings-search';

// CORS Proxy
export { buildProxiedIconUrl, buildProxiedUrl, buildProxiedHeaders } from './cors-proxy';

// URL utilities
export { extractRootDomain, sanitizeExternalUrl, canonicalizeServerUrl } from './url';

// Model list helpers
export {
	badgedDraftSidecars,
	filterModelOptions,
	groupModelOptions,
	modelItemGroups,
	optionsByRepo,
	pickQuickModels,
	quantOf,
	windowLocalGroups,
	type GroupedModelOptions,
	type ModelItem,
	type ModelItemGroup,
	type OrgGroup
} from './model-list';

// Progress helpers
export { modelLoadFraction, modelLoadProgressText } from './progress';

// Conversation utilities
export {
	createMessageCountMap,
	getMessageCount,
	getConversationModel,
	buildConversationTree,
	collectForkFamily,
	type ConversationTreeItem
} from './conversation-utils';

// Clipboard utilities
export {
	copyToClipboard,
	copyCodeToClipboard,
	formatMessageForClipboard,
	parseClipboardContent,
	hasClipboardAttachments
} from './clipboard';

// File preview utilities
export { getFileTypeLabel } from './file-preview';
export { getPreviewText, generateConversationTitle } from './text';

// File type utilities
export {
	getFileTypeCategory,
	getFileTypeCategoryByExtension,
	getFileTypeByExtension,
	isFileTypeSupported
} from './file-type';

// Formatting utilities
export {
	formatFileSize,
	formatParameters,
	formatNumber,
	formatJsonPretty,
	formatTime,
	formatLocalIso,
	formatElapsedTime,
	formatPerformanceTime,
	formatRelativeTime,
	formatAttachmentText,
	formatTokensPerSecond
} from './formatters';

// IME utilities
export { hasPointerMoved } from './has-pointer-moved';
export { isIMEComposing } from './is-ime-composing';
export { shouldTypeToFocus } from './type-to-focus';

// LaTeX utilities
export { maskInlineLaTeX, preprocessLaTeX } from './latex-protection';

// Modality file validation utilities
export {
	isFileTypeSupportedByModel,
	filterFilesByModalities,
	generateModalityErrorMessage
} from './modality-file-validation';

// Model name utilities
export {
	isDefaultOrgModel,
	isValidModelName,
	normalizeModelName,
	orgOf,
	repoOf
} from './model-names';

// Sidecar token utilities
export {
	directoryOf,
	isAuxSidecar,
	isDraftSidecar,
	isServerSidecarFile,
	sidecarFromFileToken,
	sidecarFromTag
} from './sidecars';

// Portal utilities
export { portalToBody } from './portal-to-body';

// Haptic utilities
export { hapticTap } from './haptics';

// Precision utilities
export { normalizeFloatingPoint, normalizeNumber } from './precision';

// Syntax highlighting utilities
export { loadHighlightTheme } from './highlight-theme';
export { getLanguageFromFilename } from './syntax-highlight-language';

// Text file utilities
export { isTextFileByName, readFileAsText, isLikelyTextFile } from './text-files';

// Debounce utilities
export { debounce } from './debounce';

// Sanitization utilities
export { sanitizeKeyValuePairKey, sanitizeKeyValuePairValue } from './sanitize';

// Image error fallback utilities
export { getImageErrorFallbackHtml } from './image-error-fallback';

// SSE-with-JSON stream iterator (used by server tool streaming, decoupled
// from chat.service.ts which embeds its own SSE parser for resume support)
export { extractSseDataPayload, parseSseJsonStream, splitSseRecords } from './sse';

// Stream session identity (conversation-id based)
export { streamIdentity } from './stream-identity';

// MCP utilities
export {
	detectMcpTransportFromUrl,
	parseMcpServerSettings,
	getMcpLogLevelIcon,
	getMcpLogLevelClass,
	isImageMimeType,
	parseResourcePath,
	getDisplayName,
	getResourceDisplayName,
	isCodeResource,
	isImageResource,
	getResourceIcon,
	getResourceTextContent,
	getResourceBlobContent,
	downloadResourceContent,
	getMcpIconUrl,
	getMcpServerFaviconFallback,
	getMcpServerLabel
} from './mcp';

// URI Template utilities
export {
	extractTemplateVariables,
	expandTemplate,
	isTemplateComplete,
	normalizeResourceUri,
	type UriTemplateVariable
} from './uri-template';

// Data URL utilities
export { createBase64DataUrl } from './data-url';
export { sleep } from './sleep';
export { appendTaskOutput, emptyTaskLog } from './background-tasks';

// Header utilities
export { parseHeadersToArray, serializeHeaders } from './headers';

// Working-directory display helpers (HOME-style tilde abbreviation)
export {
	abbreviateWorkingDir,
	abbreviateHome,
	lastPathSegment,
	formatCwdMessage,
	parseCwdMessage,
	CWD_CHANGED_PREFIX,
	CWD_CLEARED_TEXT,
	type CwdMessageInfo
} from './path-display';

// Working-directory picker search helpers
export {
	splitPathQuery,
	toHomeRelativeQuery,
	toScopeSeparators,
	buildCaseInsensitiveGlob,
	buildFuzzyGlobs,
	fuzzyDistance,
	buildGlobSearchArgs,
	rankEntries,
	isHiddenPath,
	joinPath,
	highlightMatch,
	type PathQuery
} from './working-directory';

export { resolveTabTarget, resolveTabView, resolveWindowCloseTab, type TabView } from './chat-tabs';

// Shared `file_glob_search` runner with a short-lived result cache
export { runFolderSearch, runGlobSearch, runGlobSearchWithChildren } from './glob-search';

// Mention-token detection (for the `@`-triggered file/folder mention picker)
export {
	findMentionToken,
	takeMentionDismissSnapshot,
	type MentionDismissSnapshot
} from './mention-token';

// Slash-command token detection (for the `/`-triggered command picker)
export {
	type CommandToken,
	findCommandToken,
	insertCwdCommand,
	isCommandDismissed,
	locateCwdCommand,
	removeCommandToken,
	replaceWithCwdCommand,
	takeCommandDismissSnapshot,
	type CommandDismissSnapshot
} from './command-token';

// Mention-badge visual contract (used by the chat form input / rehype
// DOM paths that build the same chip without a Svelte mount)
export {
	containsFileMentionLink,
	fileMentionLinkRe,
	encodeFileLinkPath,
	decodeFileLinkPath,
	MENTION_BADGE_CLASSNAME,
	MENTION_BADGE_ICON_CLASSNAME,
	MENTION_BADGE_SVG_ATTRIBUTES,
	MENTION_BADGE_FILE_ICON_PATHS,
	MENTION_BADGE_FOLDER_ICON_PATHS,
	getMentionBadgeIconPaths,
	getMentionBadgeLabel,
	splitMentionSegments,
	stripMentionLinks,
	buildMentionInsertion
} from './mention-badge';

// Chat template utilities
export {
	detectThinkingSupport,
	detectThinkingSupportWithReason
} from './chat-template-thinking-detector';

// Agentic content utilities (structured section derivation)
export {
	deriveAgenticSections,
	buildAssistantRawOutput,
	parseToolResultWithMedia,
	splitSearchSummaryList,
	hasAgenticContent,
	isSectionExpandedByDefault,
	showsReplyStatus,
	classifyToolResult,
	classifyContinueIntent
} from './agentic';

// Line-level unified diff for tool result rendering (`edit_file` block)
export { computeLineDiff, prefixFor, renderUnifiedDiff, type DiffLine } from './compute-line-diff';

// Partial-incremental JSON parser for streaming tool arguments
export { memoizeBounded } from './memoize-bounded';

// `exec_shell_command` result parsing
export { parseExecShellCommandError } from './parse-exec-shell-error';
export {
	parseExecShellCommandExitStatus,
	isExitCodeSummaryLine,
	type ExecShellExitStatus
} from './parse-exec-shell-status';

// Search-result parsing (web-search / fetch MCP tools)
export {
	SUPPORTED_WEB_SEARCH_TOOL_NAMES,
	extractSearchResults,
	extractSearchQuery,
	faviconForUrl,
	isWebSearchToolName,
	looksLikeSearchResult
} from './search-results';

// Cache utilities
export { TTLCache, ReactiveTTLMap } from './cache-ttl';

// Redaction utilities
export { redactValue } from './redact';

// Request inspection utilities
export {
	getRequestUrl,
	getRequestMethod,
	getRequestBody,
	summarizeRequestBody,
	formatDiagnosticErrorMessage,
	extractJsonRpcMethods,
	type RequestBodySummary
} from './request-helpers';

// Abort signal utilities
export {
	throwIfAborted,
	isAbortError,
	createLinkedController,
	createTimeoutSignal,
	withAbortSignal
} from './abort';

// Tool-call meta utilities. Parsers for each server tool live next to
// their renderer family under
// `src/lib/components/app/chat/ChatMessages/ChatMessage/ChatMessageToolCall/parsers/`.
// This module only carries the helpers that genuinely cross tool
// boundaries (currently: parsing the tool-result blob into a JSON
// object).
export { parseToolCallShownArgOverrides, toolCallShownArg } from './tool-call-shown-arg';
export { tryParseToolResultObject } from './tool-call-meta';

// Per-tool UI metadata (label + icon) used by the tool-call chrome.
// Re-exported through $lib/utils so renderer components can read the
// label without depending on $lib/constants directly.
export { getToolArgNames, getToolDisplay, getToolUi } from './tool-ui';

// Chat command picker

export { getChatCommands } from './chat-commands';
export {
	canCompactMessages,
	compactionCut,
	compactionTokensBefore,
	lastContextBearingMessage,
	sliceAtLastCompaction
} from './compaction';

// Sandbox tool definition
// SANDBOX_TOOL_DEFINITION is deprecated; kept for backward compatibility.
export { buildSandboxToolDefinition, SANDBOX_TOOL_DEFINITION } from './sandbox-tool';

// Browser `get_datetime` executor (the browser clock, not the server's)
export { executeGetDatetimeTool } from './get-datetime';

// Browser fallback for the server's get_info tool
export { detectOs, executeBrowserInfoTool } from './browser-info';

// Tool-use support detection from a chat template
export { detectToolUseSupport } from './chat-template-tool-detector';

// Model memory estimation
export { minMemoryTierGb } from './model-compatibility';

// GGUF file metadata, e.g. which encoders an mmproj carries
export { type GgufMetadata, type GgufValue, readGgufMetadata } from './gguf-metadata';

// Cryptography utilities

export { uuid } from './uuid';

// CSS utilities
export { remToPx } from './css';

// Menus opened from the chat form, or from the row under it
export {
	chatFormCardAnchor,
	type ChatFormMenuAnchor,
	sideOffsetToChatFormBottom
} from './chat-form-menu';

// Audio format helper (used by agentic store and chat service)
export { getAudioInputFormat } from './audio-format';
export {
	groupModelFamilies,
	modelFamilyKey,
	modelsUnderSharedFamilies,
	type ModelFamilyGroup,
	NO_SHARED_FAMILY_MODELS
} from './model-families';

// Svelte actions
export { nearViewport } from './near-viewport';

// Voice: what a recording becomes for the conversation's model
export {
	type DictationModelInput,
	dictationModelFor,
	isTranscriptionOnlyModel,
	resolveVoiceMode,
	voiceModeLabel,
	type VoiceModeInput,
	voiceModelRole,
	type VoiceModeResolution
} from './voice-mode';
