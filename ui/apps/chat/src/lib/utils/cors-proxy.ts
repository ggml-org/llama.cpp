/**
 * CORS Proxy utility for routing requests through llama-server's CORS proxy.
 */

import { serverUrl } from './server-config';
import { CORS_PROXY, CORS_PROXY_ENDPOINT } from '#lib/constants/index.ts';
import { UrlProtocol } from '#lib/enums/index.ts';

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

/**
 * Route a remote icon through the CORS proxy so it renders inside the UI's
 * cross-origin isolation. Inline data URLs are left alone, and with the proxy
 * off the origin URL stands in, so the caller keeps its own fallback.
 */
export function buildProxiedIconUrl(
	iconUrl: string | null,
	proxyAvailable: boolean
): string | null {
	if (!iconUrl || !proxyAvailable || iconUrl.startsWith(UrlProtocol.DATA)) return iconUrl;

	return buildProxiedUrl(iconUrl).toString();
}
