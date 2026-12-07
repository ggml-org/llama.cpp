/**
 * Unified exports for all type definitions
 * Import types from '#lib/types/index.ts' for cleaner imports
 */

// API types
export type {
	ApiChatMessageContentPart,
	ApiContextSizeError,
	ApiErrorResponse,
	ApiChatMessageData,
	ApiModelStatus,
	ApiModelDataEntry,
	ApiModelLoadStage,
	ApiModelsSseProgress,
	ApiModelsSseData,
	ApiModelsSseDownloadProgressData,
	ApiModelsSseDownloadFailedData,
	ApiModelsSseEvent,
	ApiModelsDownloadRequest,
	ApiModelsDownloadResponse,
	ApiModelDetails,
	ApiLlamaCppServerProps,
	ApiChatCompletionRequest,
	ApiChatCompletionToolCallFunctionDelta,
	ApiChatCompletionToolCallDelta,
	ApiChatCompletionToolCall,
	ApiChatCompletionStreamChunk,
	ApiChatCompletionResponse,
	ApiSlotData,
	ApiProcessingState,
	ApiModelsLoadResponse,
	ApiModelsListResponse,
	ApiModelsUnloadResponse,
	AudioInputFormat,
	ApiStreamSession
} from './api';

// HuggingFace types
export type {
	HfCatalogBuild,
	HfCatalogEntry,
	HfCatalogSize,
	HfModelApiResponse,
	HfModelCardData,
	HfModelDetails,
	HfModelDetailInfo,
	HfModelGguf,
	HfModelInfo,
	HfModelSearchParams,
	HfMmprojEncoders,
	HfModelSibling,
	HfModelSiblingRef
} from './huggingface';

// Chat types
export type {
	AttachmentMenuItem,
	ChatUploadedFile,
	ChatUploadedVoice,
	ChatAttachmentDisplayItem,
	ChatMessageSiblingInfo,
	ChatMessageActions,
	ChatMessageActionsContext,
	ChatMessageDeletionInfo,
	ChatMessageEditContext,
	ChatMessageEditState,
	ChatMessageEditActions,
	ChatMessageAssistantEditActions,
	ChatFormActionsContext,
	ChatMessagePromptProgress,
	ChatMessageTimings,
	ChatMessageAgenticTimings,
	ChatMessageCompactionTimings,
	ChatMessageAgenticTurnStats,
	ChatMessageToolCallTiming,
	ChatStreamCallbacks,
	ErrorDialogState,
	LiveProcessingStats,
	LiveGenerationStats,
	AttachmentDisplayItemsOptions,
	FileProcessingResult,
	FileMentionEntry,
	ChatFormCommand,
	ChatCommandsOptions,
	ControlAction
} from './chat.d';

// Database types
export type {
	McpServerOverride,
	DatabaseConversation,
	DatabaseMessageExtraAudioFile,
	DatabaseMessageExtraVideoFile,
	DatabaseMessageExtraImageFile,
	DatabaseMessageExtraLegacyContext,
	DatabaseMessageExtraMcpPrompt,
	DatabaseMessageExtraMcpResource,
	DatabaseMessageExtraPdfFile,
	DatabaseMessageExtraTextFile,
	DatabaseMessageExtra,
	DatabaseMessage,
	ExportedConversation,
	ExportedConversations
} from './database';

// Model types
export type {
	ModelCapabilities,
	ModelModalities,
	ModelOption,
	ModelDownloadEntry,
	ModelDownloadFileProgress,
	ModelDownloadFilesProgress,
	ModelLoadProgress,
	ModelSidecarBadge,
	ModalityCapabilities
} from './models';

// Models discover types
export type {
	ModelBitDepthRow,
	ModelCompanionDraft,
	ModelDownloadEntryState,
	ModelQuantChip,
	ModelQuantOption,
	ModelSelectableFile
} from './models-discover';

// Settings types
export type {
	SettingsConfigValue,
	SettingsFieldConfig,
	SettingsChatServiceOptions,
	SettingsConfigType,
	SettingsExportType,
	ParameterValue,
	ParameterRecord,
	ParameterInfo,
	SyncableParameter,
	SettingsEntry,
	SettingsSectionTitle,
	SettingsSectionEntry,
	SettingsSection,
	SettingsTarget
} from './settings';

// Common types
export type {
	KeyValuePair,
	BinaryDetectionOptions,
	ClipboardTextAttachment,
	ClipboardMcpPromptAttachment,
	ClipboardAttachment,
	ParsedClipboardContent
} from './common';

// MCP types
export type {
	ClientCapabilities,
	ServerCapabilities,
	Implementation,
	MCPConnectionLog,
	MCPServerInfo,
	MCPCapabilitiesInfo,
	MCPToolInfo,
	MCPPromptInfo,
	MCPConnectionDetails,
	MCPPhaseCallback,
	MCPConnection,
	HealthCheckState,
	HealthCheckParams,
	MCPServerConfig,
	MCPClientConfig,
	MCPServerSettingsEntry,
	MCPServerDisplayInfo,
	RecommendedMCPServer,
	MCPToolCall,
	OpenAIToolDefinition,
	ServerStatus,
	ToolCallParams,
	ToolExecutionResult,
	ServerToolInfo,
	Tool,
	Prompt,
	GetPromptResult,
	PromptMessage,
	MCPProgressState,
	MCPResourceAnnotations,
	MCPResourceIcon,
	MCPResource,
	MCPResourceTemplate,
	MCPTextResourceContent,
	MCPBlobResourceContent,
	MCPResourceContent,
	MCPReadResourceResult,
	MCPResourceInfo,
	MCPResourceTemplateInfo,
	MCPCachedResource,
	MCPResourceAttachment,
	MCPResourceSubscription,
	MCPServerResources
} from './mcp';

// Group types
export type { Group } from './groups';

// Search result types
export type { SearchResult } from './search';

// Glob search types (working-directory / mention pickers)
export type {
	GlobEntry,
	GlobSearchArgs,
	GlobSearchResult,
	GlobEntryResult,
	GlobSearchChildOptions,
	GlobSearchChildResult
} from './glob';

// Agentic types
export type {
	AgenticConfig,
	AgenticToolCallPayload,
	AgenticMessage,
	AgenticAssistantMessage,
	AgenticToolCallList,
	AgenticChatCompletionRequest,
	AgenticSession,
	AgenticFlowCallbacks,
	AgenticFlowOptions,
	AgenticFlowParams,
	AgenticFlowResult,
	SteeringMessage,
	PendingPermissionRequest,
	AgenticSection,
	ToolResultLine,
	ContinueIntent
} from './agentic';

// Navigation types
export type { DesktopIconStripItem, MenuAction } from './navigation';

// Tools types
export type {
	BackgroundTask,
	BackgroundTaskLog,
	BackgroundTaskOutput,
	BackgroundTasksEvent,
	EditFileEdit,
	EditFileMeta,
	EditFileTitleMeta,
	ToolEntry,
	ToolGroup,
	ToolUiEntry,
	WriteFileMeta,
	WriteFileTitleMeta
} from './tools';

// Reasoning
export type { ReasoningEffortLevel } from './reasoning';

// Splash
export type { SplashDimensions } from './splash';
