/**
 * The MCP client (`@ggml-org/llama-mcp`) as Llama Chat runs it: llama-server's
 * CORS proxy with its API key, the app's base path for the sign-in callback,
 * and the app's storage key for the servers' tokens.
 *
 * The extension takes the client's runtime from here, never from the package
 * itself, so it is configured before its first use. Types can come from the
 * package directly.
 */

import { configureMcp } from '@ggml-org/llama-mcp';
import {
	CORS_PROXY,
	CORS_PROXY_ENDPOINT,
	DEFAULT_MCP_CONFIG,
	MCP_OAUTH_LOCALSTORAGE_KEY
} from '#lib/constants/index.ts';
import { MCP_OAUTH_CLIENT_NAME } from '#lib/extensions/mcp/constants/index.ts';
import { buildProxiedUrl, getAuthHeaders, withBase } from '#lib/utils/index.ts';

configureMcp({
	clientInfo: DEFAULT_MCP_CONFIG.clientInfo,
	debug: import.meta.env.DEV && Boolean(import.meta.env.VITE_DEBUG),
	oauth: {
		clientName: MCP_OAUTH_CLIENT_NAME,
		returnUrl: () => new URL(withBase('/'), window.location.origin).href,
		storageKey: MCP_OAUTH_LOCALSTORAGE_KEY
	},
	proxy: {
		headerPrefix: CORS_PROXY.HEADER_PREFIX,
		headers: getAuthHeaders,
		path: CORS_PROXY_ENDPOINT,
		url: buildProxiedUrl
	}
});

export * from '@ggml-org/llama-mcp';
