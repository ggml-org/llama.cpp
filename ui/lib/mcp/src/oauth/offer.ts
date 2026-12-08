/**
 * Whether a server that answers without signing in still offers a sign-in: its OAuth protected
 * resource metadata (RFC 9728) names an authorization server.
 */

import { MCPService } from '../service.js';
import type { MCPServerConfig } from '../types.js';
import { mcpOAuthFetch } from './fetch.js';

/** The first status of a response that says the server could not be reached, e.g. a proxy's 502 */
const UNREACHABLE_STATUS_MIN = 500;

/**
 * The authorization server a server offers a sign-in with, or null when it offers none or could
 * not use one: a WebSocket server, or one sent an Authorization header of the user's own.
 * Throws when the server gave no answer, so the caller can ask again.
 */
export async function findMcpSignInOffer(
	serverName: string,
	config: MCPServerConfig
): Promise<URL | null> {
	if (!MCPService.createOAuthProvider(serverName, config)) return null;

	const oauthFetch = mcpOAuthFetch(config.useProxy ?? false);
	let answered = false;

	try {
		const { discoverOAuthProtectedResourceMetadata } = await MCPService.loadSdk();
		const metadata = await discoverOAuthProtectedResourceMetadata(
			config.url,
			undefined,
			async (url, init) => {
				const response = await oauthFetch(url, init);

				answered ||= response.status < UNREACHABLE_STATUS_MIN;

				return response;
			}
		);
		const issuer = metadata.authorization_servers?.[0];

		return issuer ? new URL(issuer) : null;
	} catch (error) {
		if (!answered) throw error;

		// no metadata, or none the page can read: no sign-in on offer
		return null;
	}
}
