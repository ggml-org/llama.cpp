/**
 * The MCP servers llama-server keeps for the browser in its mcp.json, beside the
 * stdio ones it runs: read when the extension starts, and written back as the
 * servers added here change, where llama-server lets the page write the file.
 * Without llama-server, or with one that doesn't keep them, `file` stays null
 * and the servers live in the browser only.
 */

import { API_MCP_SERVERS } from '#lib/constants/index.ts';
import { apiFetch, apiFetchWithParams } from '#lib/utils/index.ts';

export interface McpConfigFileServer {
	headers?: Record<string, string>;
	name: string;
	url: string;
}

export interface McpConfigFile {
	/** Where the file is, given only where it is writable. */
	path?: string;
	servers: McpConfigFileServer[];
	writable: boolean;
}

class McpConfigFileStore {
	file = $state<McpConfigFile | null>(null);

	get writable(): boolean {
		return this.file?.writable ?? false;
	}

	async load(): Promise<void> {
		try {
			const file = await apiFetch<McpConfigFile>(API_MCP_SERVERS);

			// an answer without the list is not the file's: nothing to mirror
			this.file = Array.isArray(file?.servers) ? file : null;
		} catch {
			this.file = null;
		}
	}

	async remove(name: string): Promise<void> {
		this.file = await apiFetchWithParams<McpConfigFile>(
			API_MCP_SERVERS,
			{ name },
			{ method: 'DELETE' }
		);
	}

	async save(server: McpConfigFileServer): Promise<void> {
		this.file = await apiFetch<McpConfigFile>(API_MCP_SERVERS, {
			body: JSON.stringify(server),
			method: 'POST'
		});
	}
}

export const mcpConfigFile = new McpConfigFileStore();
