/**
 * The Hugging Face account as a way to sign in to the Hub's MCP server.
 *
 * The app has one Hugging Face sign-in, for sharing and the Hub alike, made with or without the
 * Hub's MCP server. Once signed in, that server takes the account's token as a Bearer header and
 * answers for the user, with no switch to turn on. Only the Hub's own MCP endpoint gets the token.
 */

import { errorMessage, isHuggingFaceMcpUrl } from '@ggml-org/llama-huggingface';
import { HUGGING_FACE_ENABLED, HUGGING_FACE_MCP_SCOPE } from '#lib/constants/index.ts';
import { bearerTokenOf } from '#lib/extensions/mcp/bearer-token.ts';
import { huggingFace } from '#lib/stores/index.ts';
import { toast } from 'svelte-sonner';

const AUTHORIZATION_HEADER = 'authorization';
const BEARER_PREFIX = 'Bearer ';

/** What a server needs to say, to be given the account's token. */
export interface HuggingFaceAccountServer {
	headers?: string;
	url: string;
}

/** Whether the server's own headers already carry an Authorization, which the account never replaces. */
function hasOwnAuthorization(headers: string | undefined): boolean {
	if (!headers?.trim()) return false;

	try {
		const parsed: unknown = JSON.parse(headers);

		return (
			typeof parsed === 'object' &&
			parsed !== null &&
			Object.keys(parsed).some((key) => key.toLowerCase() === AUTHORIZATION_HEADER)
		);
	} catch {
		return false;
	}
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

	if (!isHuggingFaceMcpUrl(server.url) || hasOwnAuthorization(server.headers)) return undefined;

	return { Authorization: `${BEARER_PREFIX}${token}` };
}

/** The account's header for a server, with the token held now. */
export function currentHuggingFaceAccountHeaders(
	server: HuggingFaceAccountServer
): Record<string, string> | undefined {
	return huggingFaceAccountHeaders(server, HUGGING_FACE_ENABLED ? huggingFace.accessToken : null);
}

/** Renews the account's token when it is due, so the next connection is built with a live one. */
export async function refreshHuggingFaceAccount(server: HuggingFaceAccountServer): Promise<void> {
	if (!HUGGING_FACE_ENABLED || !isHuggingFaceMcpUrl(server.url)) return;

	try {
		await huggingFace.freshToken();
	} catch {
		// a failed renewal leaves the old token, which the server refuses: the card says so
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

/** Whether the account is signed in and its token lets the Hub's MCP server act for it. */
export function huggingFaceAccountCanSignIn(): boolean {
	return (
		HUGGING_FACE_ENABLED && huggingFace.user !== null && huggingFace.grants(HUGGING_FACE_MCP_SCOPE)
	);
}
