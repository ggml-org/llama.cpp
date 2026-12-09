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

/** Standard SSE endpoint paths, which a server URL names its transport by. */
export const MCP_SSE = {
	ENDPOINT: '/sse',
	ENDPOINT_QUERY: '/sse?',
	ENDPOINT_SLASH: '/sse/'
} as const;

/** URL prefixes of a WebSocket server. */
export const WEBSOCKET_URL_PREFIXES = ['ws://', 'wss://'];

/** Icon URI schemes the spec allows a client to load. */
export const MCP_ICON_SAFE_PROTOCOLS = new Set(['https:', 'data:']);

/** Icon types a browser renders safely; a server may send any string. */
export const MCP_ICON_ALLOWED_MIME_TYPES = new Set([
	'image/png',
	'image/jpeg',
	'image/jpg',
	'image/svg+xml',
	'image/webp',
	'image/x-icon',
	'image/vnd.microsoft.icon'
]);

/** Two theme-less icons are read as a light and dark pair, in that order. */
export const THEMED_ICON_PAIR_COUNT = 2;

/** What joins the text parts of a read resource. */
export const RESOURCE_TEXT_CONTENT_SEPARATOR = '\n\n';
