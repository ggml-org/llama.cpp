/**
 * Settings key constants for ChatSettings configuration.
 *
 * These keys correspond to properties in SettingsConfigType and are used
 * in settings field configurations to ensure consistency.
 */
export const SETTINGS_KEYS = {
	AGENTIC_AUTO_COMPACT: 'agenticAutoCompact',
	AGENTIC_AUTO_COMPACT_BUDGET_PERCENT: 'agenticAutoCompactBudgetPercent',
	AGENTIC_MAX_TURNS: 'agenticMaxTurns',
	ALWAYS_SHOW_MESSAGE_STATS: 'alwaysShowMessageStats',
	API_KEY: 'apiKey',
	BACKEND_SAMPLING: 'backend_sampling',
	COMPACTION_PRESERVED_STEPS: 'compactionPreservedSteps',
	COMPACTION_PROMPT: 'compactionPrompt',
	CONVERSATION_TABS: 'conversationTabs',
	CUSTOM_CSS: 'customCss',
	// PY_INTERPRETER_ENABLED: 'pyInterpreterEnabled',
	CUSTOM_JSON: 'customJson',
	DISABLE_AUTO_SCROLL: 'disableAutoScroll',
	// Developer
	DISABLE_REASONING_PARSING: 'disableReasoningParsing',
	DRY_ALLOWED_LENGTH: 'dry_allowed_length',
	DRY_BASE: 'dry_base',
	DRY_MULTIPLIER: 'dry_multiplier',
	DRY_PENALTY_LAST_N: 'dry_penalty_last_n',
	DYNATEMP_EXPONENT: 'dynatemp_exponent',
	DYNATEMP_RANGE: 'dynatemp_range',
	ENABLE_MCP: 'enableMcp',
	EXCLUDE_REASONING_FROM_CONTEXT: 'excludeReasoningFromContext',
	FREQUENCY_PENALTY: 'frequency_penalty',
	FULL_HEIGHT_BLOCKS: 'fullHeightBlocks',
	GROUP_MODELS_BY_FAMILY: 'groupModelsByFamily',
	LIVE_MARKDOWN_PREVIEW: 'liveMarkdownPreview',
	MAX_TOKENS: 'max_tokens',
	MCP_REQUEST_TIMEOUT_SECONDS: 'mcpRequestTimeoutSeconds',
	// MCP
	MCP_SERVERS: 'mcpServers',
	MENTION_SEARCH_MAX_DEPTH: 'mentionSearchMaxDepth',
	MIN_P: 'min_p',
	MODEL_NAME_STYLE: 'modelNameStyle',
	// Display
	PASTE_LONG_TEXT_TO_FILE_LEN: 'pasteLongTextToFileLen',
	PDF_AS_IMAGE: 'pdfAsImage',
	PDF_DPI: 'pdfDpi',
	// Performance
	PRE_ENCODE_CONVERSATION: 'preEncodeConversation',
	PRESENCE_PENALTY: 'presence_penalty',
	RENDER_THINKING_AS_MARKDOWN: 'renderThinkingAsMarkdown',
	RENDER_USER_CONTENT_AS_MARKDOWN: 'renderUserContentAsMarkdown',
	// Penalties
	REPEAT_LAST_N: 'repeat_last_n',
	REPEAT_PENALTY: 'repeat_penalty',
	SAMPLERS: 'samplers',
	SEARCH_HUGGING_FACE_MODELS: 'searchHuggingFaceModels',
	SEND_ON_ENTER: 'sendOnEnter',
	SHOW_ADVANCED_SETTINGS: 'showAdvancedSettings',
	SHOW_AGENTIC_TURN_STATS: 'showAgenticTurnStats',
	SHOW_BUILD_VERSION: 'showBuildVersion',
	// Display
	SHOW_MESSAGE_STATS: 'showMessageStats',
	SHOW_MODEL_CAPABILITIES_IN_SELECTOR: 'showModelCapabilitiesInSelector',
	SHOW_MODELS_MANAGER: 'showModelsManager',
	SHOW_RAW_OUTPUT_SWITCH: 'showRawOutputSwitch',
	SHOW_SIDEBAR_ROW_DETAILS: 'showSidebarRowDetails',
	SHOW_SYSTEM_MESSAGE: 'showSystemMessage',
	SHOW_WORK_IN_PROGRESS: 'showWorkInProgress',
	SYMBOLIC_MATH_ENABLED: 'symbolicMathEnabled',
	SYSTEM_MESSAGE: 'systemMessage',
	// Sampling
	TEMPERATURE: 'temperature',
	// General
	THEME: 'theme',
	TITLE_GENERATION_PROMPT: 'titleGenerationPrompt',
	TITLE_GENERATION_USE_FIRST_LINE: 'titleGenerationUseFirstLine',
	TITLE_GENERATION_USE_LLM: 'titleGenerationUseLLM',
	TOOL_CALL_SHOWN_ARG: 'toolCallShownArg',
	TOOL_CALL_SHOWN_ARG_OVERRIDES: 'toolCallShownArgOverrides',
	TOP_K: 'top_k',
	TOP_P: 'top_p',
	TYP_P: 'typ_p',
	// Voice
	VOICE_AUTO_GAIN: 'voiceAutoGain',
	VOICE_BOOST: 'voiceBoost',
	VOICE_ECHO_CANCELLATION: 'voiceEchoCancellation',
	VOICE_INPUT_MODE: 'voiceInputMode',
	VOICE_MICROPHONE: 'voiceMicrophone',
	VOICE_NOISE_SUPPRESSION: 'voiceNoiseSuppression',
	VOICE_TRANSCRIBE_MESSAGES: 'voiceTranscribeMessages',
	VOICE_TRANSCRIPTION_LANGUAGE: 'voiceTranscriptionLanguage',
	VOICE_TRANSCRIPTION_MODEL: 'voiceTranscriptionModel',
	XTC_PROBABILITY: 'xtc_probability',
	XTC_THRESHOLD: 'xtc_threshold'
} as const;
