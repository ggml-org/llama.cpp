export enum ToolSource {
	BROWSER = 'browser',
	CUSTOM = 'custom',
	MCP = 'mcp',
	SERVER = 'server'
}

/**
 * Where a built-in tool runs, which is what it can reach. A new place to run tools, such as a
 * Linux machine in the browser, is a new member here and an entry in TOOL_ENVIRONMENT_UI.
 */
export enum ToolEnvironment {
	BROWSER = 'browser',
	COMPUTER = 'computer'
}

/** The `type` of a tool in llama-server's `/tools` listing. */
export enum ServerToolType {
	/** A tool of one of the MCP servers llama-server runs, from `--mcp-servers-config` */
	MCP = 'mcp',
	SERVER = 'server'
}

export enum ToolPermissionDecision {
	ALWAYS = 'always',
	ALWAYS_SERVER = 'always_server',
	DENY = 'deny',
	ONCE = 'once'
}

/** Bypassing permissions takes two confirmations: are you sure, then typing a phrase. */
export enum BypassConfirmStep {
	SURE = 'sure',
	TYPE = 'type'
}

/** When a tool call waits for the user's approval. */
export enum ToolPermissionMode {
	/** Ask before every call, always allowed or not. */
	ASK = 'ask',
	/** Ask, unless the tool was always allowed. */
	AUTO = 'auto',
	/** Run every call without asking. */
	BYPASS = 'bypass'
}

export enum ToolResponseField {
	ERROR = 'error',
	PLAIN_TEXT = 'plain_text_response'
}

/**
 * Entry types accepted by the `file_glob_search` tool's `type` parameter.
 * Mirrors the server-side validation in server-tools.cpp.
 */
export enum GlobSearchType {
	ALL = 'all',
	DIR = 'dir',
	FILE = 'file'
}

/**
 * Wire-format identifiers for server and browser tools. The string
 * value matches what the model emits in tool call names, so comparing
 * against `BuiltInTool.SERVER_READ_FILE` is equivalent to comparing
 * against the raw `'read_file'` literal - the enum just keeps the two in
 * lock-step and gives TypeScript a single source of truth for autocomplete
 * / rename support.
 *
 * The `SERVER_` / `BROWSER_` prefixes mirror the tool's primary source
 * (llama-server vs llama-ui). `get_info` is the exception: it is served by
 * the server, but llama-ui falls back to a browser implementation when the
 * server does not provide it, so it can surface under both categories in
 * the UI while keeping a single wire name.
 */
export enum BuiltInTool {
	BROWSER_GET_DATETIME = 'get_datetime',
	BROWSER_READ_MEDIA = 'read_media',
	BROWSER_RUN_JAVASCRIPT = 'run_javascript',
	BROWSER_SEARCH_CHATS = 'search_chat',
	SERVER_BACKGROUND_TASK = 'background_task',
	SERVER_EDIT_FILE = 'edit_file',
	SERVER_EXEC_SHELL_COMMAND = 'exec_shell_command',
	SERVER_FILE_GLOB_SEARCH = 'file_glob_search',
	SERVER_GET_INFO = 'get_info',
	SERVER_GREP_SEARCH = 'grep_search',
	SERVER_READ_FILE = 'read_file',
	SERVER_WRITE_FILE = 'write_file',
	SUBAGENT = 'subagent'
}

/** Wire values of the `search_chats` `message_selection` parameter */
export enum SearchChatsMessageSelection {
	EARLIEST = 'earliest',
	LATEST = 'latest',
	MATCHING = 'matching'
}

/** Wire values of the `search_chats` `order_timestamp` parameter */
export enum SearchChatsOrder {
	ASC = 'asc',
	DESC = 'desc'
}

/** What a background task is doing, as llama-server names it */
export enum BackgroundTaskStatus {
	EXITED = 'exited',
	RUNNING = 'running',
	STOPPED = 'stopped'
}

/** The events llama-server sends on `GET /tools/tasks/events` */
export enum BackgroundTasksServerEvent {
	SNAPSHOT = 'snapshot',
	TASK_EXITED = 'task_exited',
	TASK_OUTPUT = 'task_output',
	TASK_STARTED = 'task_started'
}

/**
 * JSON Schema types used in tool definitions
 */
export enum JsonSchemaType {
	ARRAY = 'array',
	BOOLEAN = 'boolean',
	NUMBER = 'number',
	OBJECT = 'object',
	STRING = 'string'
}
