/**
 * The MCP SDK's runtime code, as one module MCPService loads on demand
 *
 * The SDK with its zod schemas and JSON Schema validator is the heaviest
 * part of the MCP client. Imported only through MCPService.loadSdk(), so an
 * app that bundles the client loads it only when a server is used. Everything else
 * imports the SDK for types only.
 */

export {
	auth,
	Client,
	discoverOAuthProtectedResourceMetadata,
	RegistrationRejectedError,
	SdkError,
	SdkErrorCode,
	SdkHttpError,
	SSEClientTransport,
	StreamableHTTPClientTransport
} from '@modelcontextprotocol/client';
export { WebSocketClientTransport } from './websocket-transport.js';
