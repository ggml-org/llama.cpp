export function isAgent() {
	return window.location.pathname.endsWith('/agent');
}

export function reroute({ url }: { url: URL }) {
	if (typeof window === 'undefined') return;
	if (!isAgent()) return '/simple';
	if (url.hash === '#/simple') return '/';
}
