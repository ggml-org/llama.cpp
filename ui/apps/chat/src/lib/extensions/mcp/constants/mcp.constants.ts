import { MCPTransportType } from '@ggml-org/llama-mcp';
import Globe from '@lucide/svelte/icons/globe';
import Radio from '@lucide/svelte/icons/radio';
import Zap from '@lucide/svelte/icons/zap';
import type { Component } from 'svelte';

/** The name the app registers under for an MCP sign-in, shown on the authorization page. */
export const MCP_OAUTH_CLIENT_NAME = 'Llama Chat';

/** Maximum number of MCP server avatars to display in the chat form */
export const MAX_DISPLAYED_MCP_AVATARS = 4;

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

/**
 * The surface an MCP server's card sits on: a card of its own in Settings, and on a phone, where
 * the cards sit straight in a sheet, the inset group surface every other sheet group has.
 */
export const MCP_SERVER_CARD_SURFACE_CLASS = 'max-md:inset-group-surface';
