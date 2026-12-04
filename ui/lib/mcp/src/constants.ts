import type { ClientCapabilities, Implementation } from './types.js';

/** What a connection uses when neither the app nor the server config says otherwise. */
export const MCP_CLIENT_DEFAULTS = {
	capabilities: { tools: { listChanged: true } } as ClientCapabilities,
	clientInfo: { name: 'llama-mcp', version: '1.0.0' } as Implementation,
	connectionTimeoutMs: 10_000,
	// long-running tools
	requestTimeoutSeconds: 300
} as const;

/** Backoff policy for reconnecting to a dropped MCP server. */
export const MCP_RECONNECT = {
	/** Per-attempt timeout for a single reconnection attempt before giving up and backing off. */
	ATTEMPT_TIMEOUT_MS: 15_000,
	BACKOFF_MULTIPLIER: 2,
	INITIAL_DELAY: 1000,
	MAX_DELAY: 30000
};

/** Query parameter that marks a page load as an MCP sign-in coming back. */
export const MCP_OAUTH_CALLBACK_PARAM = 'mcp_oauth';

export const AUTHORIZATION_HEADER = 'Authorization';

/** Image type of a tool result image that names none. */
export const DEFAULT_IMAGE_MIME_TYPE = 'image/png';

/** Header names whose values are redacted in connection logs. */
export const REDACTED_HEADERS = new Set([
	'authorization',
	'api-key',
	'cookie',
	'mcp-session-id',
	'proxy-authorization',
	'set-cookie',
	'x-auth-token',
	'x-api-key'
]);

/** Headers redacted down to their last characters in connection logs: header name -> visible chars. */
export const PARTIAL_REDACT_HEADERS = new Map<string, number>([['mcp-session-id', 5]]);
