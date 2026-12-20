/**
 * Token revocation (RFC 7009) for signing out of a server: both tokens, since a
 * server need not drop the access token along with the refresh token.
 */

import { mcpOAuthFetch } from './fetch.js';
import type { McpOAuthRecord } from './storage.js';
import type { FetchLike } from '@modelcontextprotocol/client';

const FORM_CONTENT_TYPE = 'application/x-www-form-urlencoded';

/** Revoke a record's tokens where its authorization server offers revocation; failures are logged. */
export async function revokeMcpOAuthTokens(
	record: McpOAuthRecord,
	useProxy: boolean
): Promise<void> {
	// OpenID provider metadata does not list the endpoint: read it from the raw metadata
	const metadata = record.discoveryState?.authorizationServerMetadata as
		| { revocation_endpoint?: unknown }
		| undefined;
	const endpoint = metadata?.revocation_endpoint;
	const client = record.clientInformation;

	if (typeof endpoint !== 'string' || !client || !record.tokens) return;

	const fetchFn = mcpOAuthFetch(useProxy);
	const { access_token: accessToken, refresh_token: refreshToken } = record.tokens;
	const revocations = [revoke(endpoint, accessToken, 'access_token', client, fetchFn)];

	if (refreshToken)
		revocations.push(revoke(endpoint, refreshToken, 'refresh_token', client, fetchFn));

	await Promise.all(revocations);
}

async function revoke(
	endpoint: string,
	token: string,
	tokenTypeHint: string,
	client: { client_id: string; client_secret?: string },
	fetchFn: FetchLike
): Promise<void> {
	const fields: Record<string, string> = {
		client_id: client.client_id,
		token,
		token_type_hint: tokenTypeHint
	};

	if (client.client_secret) fields.client_secret = client.client_secret;

	try {
		await fetchFn(endpoint, {
			body: new URLSearchParams(fields).toString(),
			headers: { 'Content-Type': FORM_CONTENT_TYPE },
			method: 'POST'
		});
	} catch (error) {
		// the tokens are forgotten either way
		console.warn('[MCP OAuth] Could not revoke the token:', error);
	}
}
