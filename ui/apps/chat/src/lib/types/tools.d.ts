import type {
	BackgroundTasksServerEvent,
	BackgroundTaskStatus,
	ServerToolType,
	ToolSource
} from '#lib/enums/index.ts';
import type { Component } from 'svelte';

/**
 * UI metadata for a server or browser tool, keyed by its `BuiltInTool` id.
 */
export interface ToolUiEntry {
	icon: Component;
	label: string;
	source: ToolSource.SERVER | ToolSource.BROWSER;
}

export interface ToolEntry {
	source: ToolSource;
	/** For a tool listed under a group, the group's display name (an MCP server's label) */
	serverName?: string;
	/** For a tool listed under a group, the group's id (an MCP server's id), part of the keys */
	serverId?: string;
	/** Stable selection identity: <source>:name, or <source>-<serverId>:name under a group */
	key: string;
	definition: OpenAIToolDefinition;
	/** Listed for UI display/toggling only; not runnable and omitted from LLM requests */
	previewOnly?: boolean;
}

export interface ToolGroup {
	source: ToolSource;
	/** Stable identity for keyed rendering and toggles, unique per group */
	key: string;
	label: string;
	/** For a group a tool provider lists, its id (an MCP server's id); unset for a category group */
	serverId?: string;
	tools: ToolEntry[];
}

export interface WriteFileMeta {
	/** Undefined until the call streams a path; content renders without it. */
	fileName?: string;
	filePath?: string;
	language: string;
	/** Undefined until the args carry a content string; an empty write is ''. */
	content?: string;
	bytesWritten?: number;
	resultMessage?: string;
	errorMessage?: string;
}

/** Everything the write_file block title and status pill show; the full meta
 *  ( with the embedded file content ) stays body-only so collapsed blocks
 *  never parse the content blob. */
export interface WriteFileTitleMeta {
	fileName?: string;
	filePath?: string;
	language: string;
	bytesWritten?: number;
	resultMessage?: string;
	errorMessage?: string;
}

export interface EditFileEdit {
	oldText: string;
	newText: string;
}

export interface EditFileMeta {
	/** Undefined until the call streams a path; the edits render without it. */
	fileName?: string;
	filePath?: string;
	edits: EditFileEdit[];
	resultMessage?: string;
	editsApplied?: number;
	errorMessage?: string;
}

/** Everything the edit_file block title and status pill show; the full meta
 *  ( with the embedded edit strings ) stays body-only so collapsed blocks
 *  never parse the args blob. */
export interface EditFileTitleMeta {
	fileName?: string;
	filePath?: string;
	resultMessage?: string;
	editsApplied?: number;
	errorMessage?: string;
}

/**
 * A command llama-server keeps running for one conversation after the tool call
 * that started it returned, as its routes answer it (`tools/server/README-dev.md`).
 * The server owns the list; Llama Chat only reads it.
 */
export interface BackgroundTask {
	/** the server's id of the command: the call that started it and the task it became share it */
	id: number;
	command: string;
	/** the model's description of the call, may be empty */
	description: string;
	/** the working directory the command runs in */
	cwd: string;
	/** unix seconds */
	started_at: number;
	status: BackgroundTaskStatus;
}

/** One read of `GET /tools/tasks/output`: the task, and what it printed since the offset asked */
export interface BackgroundTaskOutput extends BackgroundTask {
	output: string;
	/** where the read after this one starts */
	next: number;
	/** bytes the server dropped between the offset asked and where `output` starts */
	skipped?: number;
}

/** What the chat has read of a task's output, so a re-read only asks for the new bytes */
export interface BackgroundTaskLog {
	text: string;
	/** the offset the next read starts at */
	offset: number;
	/** what was dropped from the front, so the text does not start at the beginning */
	skipped: number;
}

/** One event of `GET /tools/tasks/events` */
export type BackgroundTasksEvent =
	/** the conversation's tasks right now, sent first */
	| { event: BackgroundTasksServerEvent.SNAPSHOT; tasks: BackgroundTask[] }
	| {
			event: BackgroundTasksServerEvent.TASK_EXITED | BackgroundTasksServerEvent.TASK_STARTED;
			task: BackgroundTask;
	  }
	/** a task printed: the offset its output reaches now */
	| { event: BackgroundTasksServerEvent.TASK_OUTPUT; id: number; offset: number };

export interface OpenAIToolDefinition {
	type: 'function';
	function: {
		name: string;
		description?: string;
		parameters: Record<string, unknown>;
	};
}

export interface ServerToolInfo {
	display_name: string;
	/** The MCP server llama-server runs the tool from, for a tool of type `mcp`; missing on older servers. */
	mcp_server?: string;
	tool: string;
	type: ServerToolType;
	permissions: {
		write: boolean;
	};
	uses_cwd: boolean;
	definition: OpenAIToolDefinition;
}

/** What running a tool gives the model: its text, and whether it failed. */
export interface ToolExecutionResult {
	content: string;
	isError: boolean;
}
