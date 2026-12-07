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

/** What the badge of a server llama-server runs as a command says: it is reached over stdio. */
export const MCP_STDIO_TRANSPORT_LABEL = 'stdio';

/** The words for an MCP server llama-server runs from its config file, on its card and details. */
export const MCP_LLAMA_SERVER_TEXT = {
	CONFIG_NOTE:
		'llama-server starts this server from its config file. To change or remove it, edit the file and restart llama-server.',
	RUN_BY: 'Run by llama-server',
	STARTED_BY: 'Started by',
	STARTED_BY_VALUE: 'llama-server',
	USE_TOOLS: (name: string) => `Use the tools of ${name}`
} as const;

/** Plain words for an MCP server's card and details view, for people who don't know MCP. */
export const MCP_SERVER_CARD_TEXT = {
	ADDRESS: 'Address',
	BACK: 'MCP servers',
	BROWSE_RESOURCES: 'Browse',
	CONNECTED: 'Connected',
	CONNECTED_IN: 'Connected in',
	CONNECTING: 'Connecting…',
	CONNECTION: 'Connection',
	CONNECTION_LOG: 'Connection log',
	CONNECTION_TYPE: 'Connection type',
	DETAILS: 'Details',
	EDIT: 'Edit',
	FAILED: "Couldn't connect",
	INSTRUCTIONS: 'Instructions for the model',
	INSTRUCTIONS_HINT: 'The server gives these to the model so it knows how to use it.',
	MORE: 'More options',
	NEEDS_SIGN_IN: 'Sign in to use it',
	NO: 'No',
	OFF: 'Off',
	PROMPT_ARGUMENTS: 'Arguments',
	PROMPT_COUNT: (count: number) => `${count} ${count === 1 ? 'prompt' : 'prompts'}`,
	PROMPT_NO_DETAILS: 'No description or arguments.',
	PROMPT_REQUIRED: 'required',
	PROMPTS: 'Prompts',
	PROMPTS_HINT: 'Ready-made prompts you can start a message with',
	PROMPTS_MORE: (count: number) => `and ${count} more, in the chat's / menu`,
	PROTOCOL_VERSION: 'Protocol version',
	RECONNECT: 'Reconnect',
	REMOVE: 'Remove',
	RESOURCE_COUNT: (count: number) => `${count} ${count === 1 ? 'resource' : 'resources'}`,
	RESOURCES: 'Files and data',
	RESOURCES_HINT: 'Content you can attach to a message',
	THROUGH_PROXY: 'Through llama-server',
	TOOL_COUNT: (count: number) => `${count} ${count === 1 ? 'tool' : 'tools'}`,
	TOOLS: 'Tools',
	TOOLS_HINT: 'What the model can call through this server',
	WHAT_IT_OFFERS: 'What it offers',
	YES: 'Yes'
} as const;

/** The lamp beside an MCP server's status: off, waiting (connecting or sign-in), failed, connected. */
/** Between a server's status and each count of what it offers, e.g. "Connected · 3 tools". */
export const MCP_STATUS_SEPARATOR = ' · ';

export const MCP_STATUS_LAMP_CLASS = {
	CONNECTED: 'status-lamp orb-success',
	FAILED: 'status-lamp orb-danger',
	OFF: 'bg-muted-foreground/50',
	WAITING: 'status-lamp orb-warning'
} as const;

/** What a server card's sign-in row says, for an OAuth server and for the Hugging Face account. */
export const MCP_SIGN_IN_TEXT = {
	CANCEL: 'Cancel',
	FINISH: 'Finish signing in',
	FINISH_DETAIL: 'In the window that opened.',
	HF_DETAIL: 'Lets this server act as you on the Hugging Face Hub.',
	HF_SIGNED_IN_DETAIL: 'This server uses your Hugging Face account.',
	HF_TITLE: 'Use your Hugging Face account',
	OPTIONAL: 'Works without signing in',
	REQUIRED: 'Sign in required',
	REQUIRED_DETAIL: 'This server works only once you sign in.',
	SIGN_IN: 'Sign in',
	SIGN_IN_AGAIN: 'Sign in again',
	SIGN_IN_AGAIN_DETAIL: 'To let this server use your Hugging Face account.',
	SIGN_OUT: 'Sign out',
	SIGNED_IN: 'Signed in',
	signedInAs: (name: string) => `Signed in as ${name}`,
	withHost: (host: string) => `With ${host}.`
} as const;

/** What a server card's token row says, for a server signed in with a bearer token. */
export const MCP_TOKEN_TEXT = {
	ADD: 'Add token',
	CHANGE: 'Change',
	endingIn: (tail: string) => `Bearer token ending in ${tail}.`,
	NOT_ACCEPTED: 'Token not accepted',
	NOT_ACCEPTED_DETAIL: 'The server turned this token down. Update it to connect again.',
	REQUIRED: 'Token required',
	REQUIRED_DETAIL: 'This server needs a token and offers no sign-in.',
	SIGNED_IN: 'Signed in with a token',
	UPDATE: 'Update token'
} as const;

/** How many of a token's last characters the token row shows, enough to tell tokens apart. */
export const MCP_TOKEN_VISIBLE_CHARS = 4;

/** A connection error that means the credentials were refused, whatever the server's wording. */
export const MCP_AUTH_REJECTED_PATTERN =
	/\b401\b|unauthori[sz]ed|invalid[_ ]token|needs credentials/i;

/** The name a server gets in llama-server's mcp.json when it has none of its own and no host. */
export const MCP_CONFIG_NAME_FALLBACK = 'mcp-server';

/** What the MCP servers page says about llama-server's mcp.json. */
export const MCP_CONFIG_FILE_TEXT = {
	savedIn: (path: string) => `Saved in ${path}, with the MCP servers llama-server runs.`
} as const;
