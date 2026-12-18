/**
 * @ggml-org/llama-mcp - The MCP client of llama.cpp's frontend apps
 *
 * Connects to MCP servers over Streamable HTTP, SSE or WebSocket, negotiates
 * the stateless protocol with a fallback to the session handshake, runs tools,
 * prompts and resources, and signs in to servers that use OAuth. No framework:
 * the app keeps its own reactive state and passes what the client needs from
 * it once, with configureMcp().
 */

export {
	configureMcp,
	type McpOptions,
	type McpProxy,
	watchSignInRequired
} from './config.js';
export {
	DEFAULT_IMAGE_MIME_TYPE,
	MCP_CLIENT_DEFAULTS,
	MCP_OAUTH_CALLBACK_PARAM,
	MCP_RECONNECT,
	PARTIAL_REDACT_HEADERS,
	REDACTED_HEADERS
} from './constants.js';
export {
	MCPConnectionPhase,
	MCPContentType,
	MCPLogLevel,
	MCPRefType,
	MCPTransportType
} from './enums.js';
export { sanitizeHeaders } from './headers.js';
export { getMcpIconUrl, isValidMcpIconUri } from './icons.js';
export { mcpOAuthFetch } from './oauth/fetch.js';
export { findMcpSignInOffer } from './oauth/offer.js';
export { McpAuthRequirement, probeMcpAuth } from './oauth/probe.js';
export {
	createOAuthState,
	McpCredentialsRequiredError,
	McpOAuthProvider,
	type McpOAuthProviderOptions,
	mcpOAuthRedirectUrl,
	McpSignInRequiredError
} from './oauth/provider.js';
export { revokeMcpOAuthTokens } from './oauth/revoke.js';
export {
	McpOAuthFlowMode,
	type McpOAuthPendingFlow,
	type McpOAuthRecord,
	mcpOAuthStorage
} from './oauth/storage.js';
export { reconnectWithBackoff } from './reconnect.js';
export { getResourceBlobContent, getResourceTextContent } from './resources.js';
export { MCPService } from './service.js';
export { detectMcpTransportFromUrl } from './transport.js';
export type * from './types.js';
