/**
 * The Hugging Face account's token for the Hub's MCP server.
 *
 * The Hub's MCP server signs in like any other server. Without a sign-in of its own, it takes the
 * token of the account the app is signed in with, if that token lets it act for the account, so
 * the user does not sign in twice. Only the Hub's own MCP endpoint gets the token.
 */

import { errorMessage, isHuggingFaceMcpUrl } from '@ggml-org/llama-huggingface';
import { HEADERS, HUGGING_FACE_ENABLED, HUGGING_FACE_MCP_SCOPE } from '#lib/constants/index.ts';
import { bearerTokenOf, hasAuthorizationHeader } from '#lib/extensions/mcp/bearer-token.ts';
import { mcpOAuthFlow } from '#lib/extensions/mcp/oauth/flow.svelte.ts';
import { huggingFace } from '#lib/stores/index.ts';
import { toast } from 'svelte-sonner';

/** What a server needs to say, to be given the account's token. */
export interface HuggingFaceAccountServer {
	headers?: string;
	url: string;
}

/**
 * The header that signs a server in with the account: the Bearer token, only for the Hub's MCP
 * endpoint, and never over an Authorization the user set themselves.
 */
export function huggingFaceAccountHeaders(
	server: HuggingFaceAccountServer,
	token: string | null
): Record<string, string> | undefined {
	if (!token) return undefined;

	if (!isHuggingFaceMcpUrl(server.url) || hasAuthorizationHeader(server.headers)) return undefined;

	return { [HEADERS.AUTHORIZATION]: `${HEADERS.BEARER}${token}` };
}

/** The account's token the Hub's MCP server refused: not sent again, so its own sign-in works. */
let refusedToken: string | null = null;

/** The account's header for a server, with the token held now. The server's own sign-in wins. */
export function currentHuggingFaceAccountHeaders(
	server: HuggingFaceAccountServer & { id: string }
): Record<string, string> | undefined {
	if (!HUGGING_FACE_ENABLED || !huggingFace.grants(HUGGING_FACE_MCP_SCOPE)) return undefined;

	const token = huggingFace.accessToken;

	if (token === refusedToken || mcpOAuthFlow.isSignedIn(server)) return undefined;

	return huggingFaceAccountHeaders(server, token);
}

/** The account's token among the headers a server was sent, if it was sent that and not its own. */
export function sentHuggingFaceAccountToken(
	server: HuggingFaceAccountServer,
	sentHeaders: Record<string, string> | undefined
): string | null {
	if (hasAuthorizationHeader(server.headers)) return null;

	return sentHeaders?.[HEADERS.AUTHORIZATION]?.slice(HEADERS.BEARER.length) ?? null;
}

/**
 * Stops sending the account's token once a server refused it.
 * @returns Whether that token is what the server was sent, so it is worth connecting without it
 */
export function dropRefusedHuggingFaceAccount(
	server: HuggingFaceAccountServer,
	sentHeaders: Record<string, string> | undefined
): boolean {
	const sent = sentHuggingFaceAccountToken(server, sentHeaders);

	if (!sent) return false;

	refusedToken = sent;

	return true;
}

/** Renews the account's token when it is due, so the next connection is built with a live one. */
export async function refreshHuggingFaceAccount(server: HuggingFaceAccountServer): Promise<void> {
	if (!HUGGING_FACE_ENABLED || !isHuggingFaceMcpUrl(server.url)) return;

	try {
		await huggingFace.freshToken();
	} catch {
		// a failed renewal leaves the old token: once refused, the server connects without it
	}
}

/**
 * Signs the Hugging Face account in with the bearer token the Hub's MCP server is set up with:
 * the server is the Hugging Face MCP server, so its token is the account's too, for sharing as
 * for the Hub. A token the Hub refuses is said in a toast and leaves the account as it was.
 */
export function signInHuggingFaceAccountWithToken(server: HuggingFaceAccountServer): void {
	if (!HUGGING_FACE_ENABLED || !isHuggingFaceMcpUrl(server.url)) return;

	const token = bearerTokenOf(server.headers);

	if (!token || token === huggingFace.accessToken) return;

	void huggingFace.signIn(token).catch((error) => toast.error(errorMessage(error)));
}

/**
 * Signs the Hugging Face account out when the removed Hub MCP server's own token is what signed
 * it in. A sign-in with Hugging Face stays: sharing and the Hub use it without the server too.
 */
export function signOutHuggingFaceAccountOf(server: HuggingFaceAccountServer): void {
	if (!HUGGING_FACE_ENABLED || !isHuggingFaceMcpUrl(server.url)) return;

	const token = bearerTokenOf(server.headers);

	if (token && token === huggingFace.accessToken) huggingFace.signOut();
}
