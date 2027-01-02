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

/** Why Enable MCP is on and read-only: llama-server runs MCP servers of its own. */
export const ENABLE_MCP_SERVER_RUNS_NOTE =
	'On while llama-server runs MCP servers from its --mcp-servers-config.';
