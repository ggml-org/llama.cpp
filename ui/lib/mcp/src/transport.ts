import { MCP_SSE, WEBSOCKET_URL_PREFIXES } from './constants.js';
import { MCPTransportType } from './enums.js';

/**
 * The transport a server's URL implies: WebSocket for ws:// and wss://, SSE for an
 * `/sse` endpoint, Streamable HTTP for anything else.
 */
export function detectMcpTransportFromUrl(url: string): MCPTransportType {
	const normalized = url.trim().toLowerCase();

	if (WEBSOCKET_URL_PREFIXES.some((prefix) => normalized.startsWith(prefix))) {
		return MCPTransportType.WEBSOCKET;
	}

	if (
		normalized.endsWith(MCP_SSE.ENDPOINT) ||
		normalized.endsWith(MCP_SSE.ENDPOINT_SLASH) ||
		normalized.includes(MCP_SSE.ENDPOINT_QUERY)
	) {
		return MCPTransportType.SSE;
	}

	return MCPTransportType.STREAMABLE_HTTP;
}
