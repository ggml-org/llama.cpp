/**
 * The bearer token a server is set up with, as the form's Bearer field writes it into the
 * server's headers: the value of its Authorization header after the Bearer scheme.
 */

import { HEADERS } from '#lib/constants/index.ts';
import type { KeyValuePair } from '#lib/types/index.ts';
import { parseHeadersToArray, serializeHeaders } from '#lib/utils/index.ts';

const AUTHORIZATION_KEY = HEADERS.AUTHORIZATION.toLowerCase();
const BEARER_SCHEME = HEADERS.BEARER.toLowerCase();

function isAuthorization(pair: KeyValuePair): boolean {
	return pair.key.trim().toLowerCase() === AUTHORIZATION_KEY;
}

function isBearerHeader(pair: KeyValuePair): boolean {
	return isAuthorization(pair) && pair.value.trim().toLowerCase().startsWith(BEARER_SCHEME);
}

/** The server's bearer token, or null when its headers carry none. */
export function bearerTokenOf(headersJson: string | undefined): string | null {
	const header = parseHeadersToArray(headersJson ?? '').find(isBearerHeader);

	return header ? header.value.trim().slice(HEADERS.BEARER.length).trim() || null : null;
}

/** Whether the headers carry an Authorization of any scheme, which the user set themselves. */
export function hasAuthorizationHeader(headersJson: string | undefined): boolean {
	return parseHeadersToArray(headersJson ?? '').some(isAuthorization);
}

/** The headers without the bearer token. Every other header stays, a Basic Authorization too. */
export function withoutBearerToken(headersJson: string): string {
	return serializeHeaders(parseHeadersToArray(headersJson).filter((pair) => !isBearerHeader(pair)));
}
