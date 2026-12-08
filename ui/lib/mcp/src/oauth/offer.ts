/**
 * Whether a server that answers without signing in still offers a sign-in: its OAuth protected
 * resource metadata (RFC 9728) names an authorization server.
 */

import { MCPService } from '../service.js';
import type { MCPServerConfig } from '../types.js';
import { mcpOAuthFetch } from './fetch.js';

/**
 * The authorization server a server offers a sign-in with, or null when it offers none or could
 * not use one: a WebSocket server, or one sent an Authorization header of the user's own.
 */
export async function findMcpSignInOffer(
	serverName: string,
	config: MCPServerConfig
): Promise<URL | null> {
	if (!MCPService.createOAuthProvider(serverName, config)) return null;

	try {
		const { discoverOAuthProtectedResourceMetadata } = await MCPService.loadSdk();
		const metadata = await discoverOAuthProtectedResourceMetadata(
			config.url,
			undefined,
			mcpOAuthFetch(config.useProxy ?? false)
		);
		const issuer = metadata.authorization_servers?.[0];

		return issuer ? new URL(issuer) : null;
	} catch {
		// no metadata, or none the page can read: no sign-in on offer
		return null;
	}
}
