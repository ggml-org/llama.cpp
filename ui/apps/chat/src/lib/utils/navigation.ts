import { REPLACE_HISTORY_LINK_ATTRIBUTE } from '#lib/constants/index.ts';
import { deviceStore } from '#lib/stores/device.svelte.ts';
import { goto as kitGoto } from '$app/navigation';

/**
 * An installed app (standalone PWA) keeps a single history entry: every navigation replaces the
 * current one. With nothing to go back to, iOS offers no edge swipe for history, so the left edge
 * stays free for dragging the sidebar open; on Android the system back gesture leaves the app.
 * A browser tab keeps normal history, with back and forward.
 */
export function shouldReplaceHistory(): boolean {
	return deviceStore.isStandalone;
}

/**
 * SvelteKit's `goto`, replacing the current history entry in an installed app unless the caller
 * says otherwise. App code navigates through this one, never `$app/navigation`'s directly.
 */
export function goto(...[url, options]: Parameters<typeof kitGoto>): ReturnType<typeof kitGoto> {
	return kitGoto(url, { ...options, replace: options?.replace ?? shouldReplaceHistory() });
}

/** Does the same for links: SvelteKit reads the option from <body> when no closer element sets it. */
export function syncLinkHistoryMode(): void {
	document.body.toggleAttribute(REPLACE_HISTORY_LINK_ATTRIBUTE, shouldReplaceHistory());
}
