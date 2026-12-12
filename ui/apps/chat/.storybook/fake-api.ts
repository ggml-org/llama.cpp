import { modelServerProps } from '../tests/stories/chat/form/fixtures';

/** The paths the Vite dev server proxies to llama-server. */
const PROXIED_PATHS = ['/props', '/tools', '/slots', '/models', '/v1/'];

// a text-only model: stories that need vision seed their own props
const TEXT_ONLY = { audio: false, video: false, vision: false };

const EMPTY_LIST = { data: [], object: 'list' };

const json = (body: unknown) =>
	new Response(JSON.stringify(body), { headers: { 'Content-Type': 'application/json' } });

function answer(path: string): Response {
	if (path.startsWith('/props')) return json(modelServerProps({ modalities: TEXT_ONLY }));
	if (path.startsWith('/tools')) return json([]);
	return json(EMPTY_LIST);
}

/**
 * Stories run without a llama-server, so a request for one of its endpoints would fall through to the
 * dev proxy and fail there. Answer them with harmless results; a story that needs more installs its own
 * fetch on top of this one.
 */
export function installDefaultFakeApi(): void {
	const realFetch = window.fetch;

	window.fetch = (input, init) => {
		const raw = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
		const url = new URL(raw, window.location.href);

		if (
			url.origin === window.location.origin &&
			PROXIED_PATHS.some((path) => url.pathname.startsWith(path))
		) {
			return Promise.resolve(answer(url.pathname));
		}

		return realFetch(input, init);
	};
}
