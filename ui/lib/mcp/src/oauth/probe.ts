/**
 * Whether a server needs signing in, asked before it is added: an MCP server that requires
 * authorization answers an unauthenticated request with 401 (MCP authorization spec). One that
 * answers it is usable without signing in, which may still be offered.
 */

import { mcpOptions } from '../config.js';
import { mcpOAuthFetch } from './fetch.js';
import { LATEST_PROTOCOL_VERSION } from '@modelcontextprotocol/client';

export enum McpAuthRequirement {
	/** The server answered without credentials: signing in is optional. */
	OPTIONAL = 'optional',
	/** The server turned the request down with 401: signing in is required. */
	REQUIRED = 'required',
	/** The server could not be asked (unreachable, CORS, not HTTP): nothing is known. */
	UNKNOWN = 'unknown'
}

const HTTP_UNAUTHORIZED = 401;
const PROBE_TIMEOUT_MS = 8000;
const PROBE_REQUEST_ID = 'llama-auth-probe';

/**
 * Sends `initialize` without credentials and reads the answer's status. A server that answers
 * without CORS headers cannot be read from the page: it is asked again through the CORS proxy,
 * when there is one.
 */
export async function probeMcpAuth(
	url: string,
	options: { proxyAvailable: boolean; signal?: AbortSignal; useProxy: boolean }
): Promise<McpAuthRequirement> {
	const { proxyAvailable, signal, useProxy } = options;
	const direct = await askWithoutCredentials(url, useProxy, signal);

	if (direct !== null || useProxy || !proxyAvailable || signal?.aborted) {
		return direct ?? McpAuthRequirement.UNKNOWN;
	}

	return (await askWithoutCredentials(url, true, signal)) ?? McpAuthRequirement.UNKNOWN;
}

/** The requirement the server's answer shows; null when the request did not get an answer. */
async function askWithoutCredentials(
	url: string,
	useProxy: boolean,
	signal?: AbortSignal
): Promise<McpAuthRequirement | null> {
	try {
		const response = await mcpOAuthFetch(useProxy)(url, {
			body: JSON.stringify({
				id: PROBE_REQUEST_ID,
				jsonrpc: '2.0',
				method: 'initialize',
				params: {
					capabilities: {},
					clientInfo: mcpOptions().clientInfo,
					protocolVersion: LATEST_PROTOCOL_VERSION
				}
			}),
			headers: {
				Accept: 'application/json, text/event-stream',
				'Content-Type': 'application/json'
			},
			method: 'POST',
			signal: signal
				? AbortSignal.any([signal, AbortSignal.timeout(PROBE_TIMEOUT_MS)])
				: AbortSignal.timeout(PROBE_TIMEOUT_MS)
		});

		// the body is not needed, and a stream would keep the request open
		void response.body?.cancel();

		if (response.status === HTTP_UNAUTHORIZED) return McpAuthRequirement.REQUIRED;

		return response.ok ? McpAuthRequirement.OPTIONAL : McpAuthRequirement.UNKNOWN;
	} catch {
		// unreachable, or refused by CORS: no answer to read
		return null;
	}
}
