/**
 * ToolsService - Stateless server tools API layer
 *
 * Fetches the server's /tools listing and streams tool execution results.
 * No reactive state; consumed by toolsStore.
 */

import { API_TOOLS, HEADERS, HOME_TILDE, SEARCH } from '#lib/constants/index.ts';
import { BuiltInTool, GlobSearchType, ToolResponseField } from '#lib/enums/index.ts';
import type { GlobEntry, ServerToolInfo, ToolExecutionResult } from '#lib/types/index.ts';
import { getJsonHeaders } from '#lib/utils/api-headers.ts';
import { apiFetch, buildCaseInsensitiveGlob, joinPath, lastPathSegment } from '#lib/utils/index.ts';
import { serverUrl } from '#lib/utils/server-config.ts';
import { parseSseJsonStream, type SseJsonEvent } from '#lib/utils/sse.ts';

export class ToolsService {
	/**
	 * Execute a server tool on the server.
	 *
	 * @param cwd - Working directory for the tool call, sent as the
	 * x-tool-cwd request header. The server resolves relative paths
	 * against it; the model cannot override it.
	 * @param conversationId - The conversation the call belongs to, sent as the
	 * X-Conversation-Id header: a command it starts can then move to the
	 * background as a task of that conversation.
	 */
	static async executeTool(
		toolName: string,
		params: Record<string, unknown>,
		signal?: AbortSignal,
		cwd?: string,
		conversationId?: string
	): Promise<ToolExecutionResult> {
		const result = await apiFetch<Record<string, unknown>>(API_TOOLS.EXECUTE, {
			body: JSON.stringify({ params, tool: toolName }),
			headers: toolHeaders(cwd, conversationId),
			method: 'POST',
			signal
		});

		if (ToolResponseField.ERROR in result) {
			return { content: String(result[ToolResponseField.ERROR]), isError: true };
		}

		if (ToolResponseField.PLAIN_TEXT in result) {
			return { content: String(result[ToolResponseField.PLAIN_TEXT]), isError: false };
		}

		return { content: JSON.stringify(result), isError: false };
	}

	/**
	 * Execute a server tool and return the raw JSON response. Unlike
	 * executeTool, this preserves structured fields (e.g. file_glob_search's
	 * `entries` and `base`) that the flattened ToolExecutionResult drops.
	 *
	 * @param respType - sent as the x-resp-type request header. Only read_file
	 * honors it, with `base64` to get the raw bytes instead of decoded text.
	 */
	static async executeToolRaw(
		toolName: string,
		params: Record<string, unknown>,
		signal?: AbortSignal,
		cwd?: string,
		respType?: string
	): Promise<Record<string, unknown>> {
		const headers: Record<string, string> = {};

		if (cwd) headers[HEADERS.X_TOOL_CWD_HEADER] = cwd;

		if (respType) headers[HEADERS.X_RESP_TYPE_HEADER] = respType;

		return apiFetch<Record<string, unknown>>(API_TOOLS.EXECUTE, {
			body: JSON.stringify({ params, tool: toolName }),
			headers: Object.keys(headers).length > 0 ? headers : undefined,
			method: 'POST',
			signal
		});
	}

	/**
	 * Fetch the list of server tools from the server.
	 *
	 * @returns Array of tool definitions in OpenAI-compatible format
	 */
	static async list(): Promise<ServerToolInfo[]> {
		return apiFetch<ServerToolInfo[]>(API_TOOLS.LIST);
	}

	/**
	 * Resolve a folder name picked in the browser (a native directory picker
	 * exposes only the leaf name) to a server-side absolute path. Returns null
	 * when the server cannot find it.
	 */
	static async resolveDirectoryPath(
		name: string,
		homeBase: string | null = null
	): Promise<string | null> {
		try {
			const res = await ToolsService.executeToolRaw(BuiltInTool.SERVER_FILE_GLOB_SEARCH, {
				include: buildCaseInsensitiveGlob(name),
				limit: SEARCH.NATIVE_LIMIT,
				max_depth: SEARCH.NATIVE_MAX_DEPTH,
				path: homeBase ?? HOME_TILDE,
				type: GlobSearchType.DIR
			});
			const base = typeof res.base === 'string' ? res.base : '';
			const entries = Array.isArray(res.entries) ? (res.entries as GlobEntry[]) : [];
			const match = entries.find(
				(entry) => lastPathSegment(entry.path).toLowerCase() === name.toLowerCase()
			);

			return match ? joinPath(base, match.path) : null;
		} catch {
			return null;
		}
	}

	/**
	 * Stream a server tool's output chunks from the server. The server
	 * `POST /tools` endpoint with `{stream: true}` emits `data: {"chunk": "..."}`
	 * events followed by a terminal `data: {"done": true}` (optionally with
	 * `error`). Yields the chunk string for each partial event.
	 *
	 * The terminal event's `error` field, if present, is yielded as a final
	 * synthetic chunk prefixed with an error marker so the accumulated content
	 * already carries the failure context for the caller.
	 *
	 * Throws synchronously if the server rejects the request (e.g. tool does
	 * not support streaming, or 4xx/5xx response). The HTTP fetch goes through
	 * a minimal text/event-stream reader since the chat SSE parser in
	 * chat.service.ts embeds extra resume logic that is unnecessary here.
	 */
	static async *streamTool(
		toolName: string,
		params: Record<string, unknown>,
		signal?: AbortSignal,
		cwd?: string,
		conversationId?: string
	): AsyncGenerator<ToolStreamEvent> {
		const headers = { ...getJsonHeaders(), ...toolHeaders(cwd, conversationId) };
		const response = await fetch(serverUrl(API_TOOLS.EXECUTE), {
			body: JSON.stringify({ params, stream: true, tool: toolName }),
			headers,
			method: 'POST',
			signal
		});

		if (!response.ok || !response.body) {
			const detail = await formatNonOkResponse(response);

			throw new Error(detail);
		}

		const iterator = parseSseJsonStream<ToolServerEvent>(response, signal);

		while (true) {
			const next: IteratorResult<SseJsonEvent<ToolServerEvent>> = await iterator.next();

			if (next.done) return;

			const event = next.value.data;

			if (event.exec_id !== undefined) {
				yield { chunk: null, done: false, execId: event.exec_id };
			}

			if (event.chunk) {
				yield { chunk: event.chunk, done: false };
			}

			if (event.done) {
				yield { chunk: null, done: true, error: event.error };

				return;
			}
		}
	}
}

/**
 * One event from streaming a tool's output.
 *   - During execution: `chunk` is a non-empty text fragment, `done: false`.
 *   - On terminal event: `done: true`, `error` populated if the call failed,
 *     and `chunk` is null.
 */
export interface ToolStreamEvent {
	chunk: string | null;
	done: boolean;
	error?: string;
	/** The server's id of the command an `exec_shell_command` call runs, sent first */
	execId?: number;
}

/** Wire shape of one SSE event from `POST /tools?stream=true`. */
interface ToolServerEvent {
	chunk?: string;
	done?: boolean;
	error?: string;
	exec_id?: number;
}

/** The headers that tell the server where a tool call runs and which conversation it is for */
function toolHeaders(cwd?: string, conversationId?: string): Record<string, string> {
	const headers: Record<string, string> = {};

	if (cwd) headers[HEADERS.X_TOOL_CWD_HEADER] = cwd;

	if (conversationId) headers[HEADERS.X_CONVERSATION_ID_HEADER] = conversationId;

	return headers;
}

async function formatNonOkResponse(response: Response): Promise<string> {
	const status = `${response.status} ${response.statusText}`.trim();

	try {
		const errBody = (await response.clone().json()) as { error?: string; message?: string };

		if (errBody?.error) return `${status}: ${errBody.error}`;

		if (errBody?.message) return `${status}: ${errBody.message}`;
	} catch (error) {
		console.error('[tools] Non-JSON error response, falling back to raw text:', error);
		try {
			const text = await response.text();

			if (text.trim()) return `${status}: ${text.trim()}`;
		} catch (error) {
			console.error('[tools] Failed to read error response as text:', error);
		}
	}

	return status || `HTTP ${response.status}`;
}
