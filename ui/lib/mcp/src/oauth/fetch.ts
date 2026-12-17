/**
 * The fetch the OAuth steps a sign-in runs itself use: the callback's token
 * exchange, sign-out's revocation. Through the CORS proxy, like the server's
 * own traffic, when the server is reached through it.
 */

import { mcpProxy } from '../config.js';
import { MCPService } from '../service.js';
import type { FetchLike } from '@modelcontextprotocol/client';

export function mcpOAuthFetch(useProxy: boolean): FetchLike {
	if (!useProxy) return (url, init) => fetch(url, init);

	return (url, init) => {
		const proxied = MCPService.proxiedRequestUrl(url);

		if (!proxied) return fetch(url, init);

		// the proxy forwards only the headers it is told to, under its prefix; its own key stays as it is
		const { headerPrefix, headers: proxyHeaders } = mcpProxy();
		const headers = new Headers(proxyHeaders());

		for (const [key, value] of new Headers(init?.headers).entries()) {
			headers.set(`${headerPrefix}${key}`, value);
		}

		return fetch(proxied, { ...init, headers });
	};
}
