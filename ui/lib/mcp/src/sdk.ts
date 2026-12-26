/**
 * The MCP SDK's runtime code, as one module MCPService loads on demand
 *
 * The SDK with its zod schemas and JSON Schema validator is the heaviest
 * part of the MCP client. Imported only through MCPService.loadSdk(), so an
 * app that bundles the client loads it only when a server is used. Everything else
 * imports the SDK for types only.
 */

import { Client, type McpSubscription } from '@modelcontextprotocol/client';

export {
	auth,
	discoverOAuthProtectedResourceMetadata,
	RegistrationRejectedError,
	SdkError,
	SdkErrorCode,
	SdkHttpError,
	SSEClientTransport,
	StreamableHTTPClientTransport
} from '@modelcontextprotocol/client';
export { WebSocketClientTransport } from './websocket-transport.js';

/**
 * The SDK's connect() waits for the server to accept the list-changed stream, and fails when that takes too long.
 * This client opens the stream in the background.
 */
export class McpClient extends Client {
	private connecting = false;

	override async connect(...args: Parameters<Client['connect']>): Promise<void> {
		this.connecting = true;

		try {
			await super.connect(...args);
		} finally {
			this.connecting = false;
		}
	}

	override async listen(...args: Parameters<Client['listen']>): Promise<McpSubscription> {
		const opening = super.listen(...args);

		if (!this.connecting) return opening;

		return {
			close: async () => (await opening).close(),
			closed: opening.then(
				(subscription) => subscription.closed,
				(error) => {
					this.onerror?.(error);

					// 'local': a stream that never opened is not opened again
					return 'local';
				}
			),
			honoredFilter: args[0]
		};
	}
}
