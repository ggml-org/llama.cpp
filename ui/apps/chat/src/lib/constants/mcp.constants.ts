import { MCP_CLIENT_DEFAULTS } from '@ggml-org/llama-mcp';
import Globe from '@lucide/svelte/icons/globe';
import Radio from '@lucide/svelte/icons/radio';
import Zap from '@lucide/svelte/icons/zap';
import { MimeTypeImage } from '#lib/enums/files.enums.ts';
import { MCPTransportType } from '#lib/enums/index.ts';
import type { Implementation } from '#lib/types/index.ts';
import type { Component } from 'svelte';

export { MCP_RECONNECT } from '@ggml-org/llama-mcp';

export const DEFAULT_CLIENT_VERSION = '1.0.0';
const MCP_CLIENT_NAME = 'llama-ui-mcp';

/** MIME types considered safe for rendering MCP server icons; a server may send any string */
export const MCP_ALLOWED_ICON_MIME_TYPES = new Set<string>([
	MimeTypeImage.PNG,
	MimeTypeImage.JPEG,
	MimeTypeImage.JPG,
	MimeTypeImage.SVG,
	MimeTypeImage.WEBP,
	MimeTypeImage.ICO,
	MimeTypeImage.ICO_MICROSOFT
]);

/** The name the app registers under for an MCP sign-in, shown on the authorization page. */
export const MCP_OAUTH_CLIENT_NAME = 'Llama Chat';

export const DEFAULT_MCP_CONFIG = {
	...MCP_CLIENT_DEFAULTS,
	clientInfo: { name: MCP_CLIENT_NAME, version: DEFAULT_CLIENT_VERSION } as Implementation
} as const;

export const MCP_SERVER_ID_PREFIX = 'LlamaUI-MCP-Server';

/** Maximum number of MCP server avatars to display in the chat form */
export const MAX_DISPLAYED_MCP_AVATARS = 4;

/** Expected count when two theme-less icons represent a light/dark pair */
export const EXPECTED_THEMED_ICON_PAIR_COUNT = 2;

/** CORS proxy connection settings */
export const CORS_PROXY = {
	/** Header prefix for headers that should be forwarded by the CORS proxy */
	HEADER_PREFIX: 'x-llama-server-proxy-header-',
	/** CORS proxy URL query parameter name */
	URL_PARAM: 'url'
} as const;

/** Standard SSE endpoint path indicators */
export const MCP_SSE = {
	ENDPOINT: '/sse',
	ENDPOINT_QUERY: '/sse?',
	ENDPOINT_SLASH: '/sse/'
} as const;

/** Human-readable labels for MCP transport types */
export const MCP_TRANSPORT_LABELS: Record<MCPTransportType, string> = {
	[MCPTransportType.SSE]: 'SSE',
	[MCPTransportType.STREAMABLE_HTTP]: 'HTTP',
	[MCPTransportType.WEBSOCKET]: 'WebSocket'
};

/** Icon components for MCP transport types */
export const MCP_TRANSPORT_ICONS: Record<MCPTransportType, Component> = {
	[MCPTransportType.SSE]: Radio,
	[MCPTransportType.STREAMABLE_HTTP]: Globe,
	[MCPTransportType.WEBSOCKET]: Zap
};

/** Why Enable MCP is on and read-only: llama-server runs MCP servers of its own. */
export const ENABLE_MCP_SERVER_RUNS_NOTE =
	'On while llama-server runs MCP servers from its --mcp-servers-config.';

/**
 * The surface an MCP server's card sits on: a card of its own in Settings, and on a phone, where
 * the cards sit straight in a sheet, the inset group surface every other sheet group has.
 */
export const MCP_SERVER_CARD_SURFACE_CLASS = 'max-md:inset-group-surface';
