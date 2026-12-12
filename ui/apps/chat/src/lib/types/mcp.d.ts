/**
 * Minimum fields needed to display or identify an MCP server.
 */
export interface MCPServerDisplayInfo {
	id: string;
	name?: string;
	/** User-defined display name, takes precedence over every automatic label. */
	displayName?: string;
	url: string;
}

export type MCPServerSettingsEntry = MCPServerDisplayInfo & {
	/** The server's name in llama-server's mcp.json, when it is kept there. */
	configName?: string;
	enabled: boolean;
	headers?: string;
	iconUrl?: string;
	useProxy?: boolean;
};
