/**
 * CORS Proxy utility for routing requests through llama-server's CORS proxy.
 */

import { serverUrl } from './server-config';
import { CORS_PROXY, CORS_PROXY_ENDPOINT } from '#lib/constants/index.ts';

/**
 * Build a proxied URL that routes through llama-server's CORS proxy.
 * @param targetUrl - The original URL to proxy
 * @returns URL pointing to the CORS proxy with target encoded
 */
export function buildProxiedUrl(targetUrl: string): URL {
	const proxyPath = serverUrl(CORS_PROXY_ENDPOINT);
	const proxyUrl = new URL(proxyPath, window.location.origin);

	proxyUrl.searchParams.set(CORS_PROXY.URL_PARAM, targetUrl);

	return proxyUrl;
}
