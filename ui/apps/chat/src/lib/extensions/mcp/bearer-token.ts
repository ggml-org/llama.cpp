/**
 * The bearer token a server is set up with, as the edit form's Bearer field writes it into the
 * server's headers: the value of its Authorization header after the Bearer scheme.
 */

import { HEADERS } from '#lib/constants/index.ts';
import { parseHeadersToArray } from '#lib/utils/index.ts';

/** The server's bearer token, or null when its headers carry none. */
export function bearerTokenOf(headersJson: string | undefined): string | null {
	const header = parseHeadersToArray(headersJson ?? '').find(
		(pair) =>
			pair.key.trim().toLowerCase() === HEADERS.AUTHORIZATION.toLowerCase() &&
			pair.value.trim().toLowerCase().startsWith(HEADERS.BEARER.toLowerCase())
	);

	return header ? header.value.trim().slice(HEADERS.BEARER.length).trim() : null;
}
