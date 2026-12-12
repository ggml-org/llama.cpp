import type { McpProxy } from '../src/index.js';

/** A proxy shaped like llama-server's /cors-proxy. */
export const TEST_PROXY: McpProxy = {
	headerPrefix: 'x-llama-server-proxy-header-',
	headers: () => ({}),
	path: '/cors-proxy',
	url: (target) => {
		const url = new URL('http://localhost:8080/cors-proxy');

		url.searchParams.set('url', target);

		return url;
	}
};
