import { MCP_CLIENT_DEFAULTS } from '@ggml-org/llama-mcp';

const MCP_CLIENT_NAME = 'llama-ui-mcp';
const MCP_CLIENT_VERSION = '1.0.0';

export const DEFAULT_MCP_CONFIG = {
	...MCP_CLIENT_DEFAULTS,
	clientInfo: { name: MCP_CLIENT_NAME, version: MCP_CLIENT_VERSION }
} as const;

export const MCP_SERVER_ID_PREFIX = 'LlamaUI-MCP-Server';

/** CORS proxy connection settings */
export const CORS_PROXY = {
	/** Header prefix for headers that should be forwarded by the CORS proxy */
	HEADER_PREFIX: 'x-llama-server-proxy-header-',
	/** CORS proxy URL query parameter name */
	URL_PARAM: 'url'
} as const;

/** The question asked before Enable MCP is turned off. */
export const MCP_TURN_OFF_TEXT = {
	BODY: 'The model stops calling tools in chats: your MCP servers and the tools that run in the browser. Your servers stay saved for when you turn MCP back on.',
	CANCEL: 'Keep MCP on',
	CONFIRM: 'Turn off',
	TITLE: 'Turn off MCP?'
} as const;

/** Why Enable MCP is on and read-only: llama-server runs MCP servers of its own. */
export const ENABLE_MCP_SERVER_RUNS_NOTE =
	'On while llama-server runs MCP servers from its --mcp-servers-config.';
