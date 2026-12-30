import {
	APP_OPEN_MS,
	APP_OPEN_SERVER_WAIT_MS,
	APP_OPEN_WAIT_MAX_MS
} from '#lib/constants/index.ts';
import { conversationsStore, deviceStore, groupsStore, serverStore } from '#lib/stores/index.ts';

/**
 * Fades a native app's window in on open (a browser tab shows the app as it loads).
 * `data-app-open` on `<html>` goes `waiting` (`.app-open-fade` hidden, see app.css), then `opening` once the chats, groups and maybe the server's answer are in, then `done`.
 */
export function useAppOpen(): void {
	if (!deviceStore.isAppWindow) return;

	// set before the page is drawn, so the elements never show before the fade
	document.documentElement.dataset.appOpen = 'waiting';

	let phase = $state<'opening' | 'done' | null>(null);
	let isServerWaitOver = $state(false);

	const isReady = $derived(
		(serverStore.props !== null || isServerWaitOver) &&
			conversationsStore.isInitialized &&
			groupsStore.isInitialized
	);

	// a server that takes longer shows as connecting, in the model selector
	$effect(() => {
		const timer = setTimeout(() => (isServerWaitOver = true), APP_OPEN_SERVER_WAIT_MS);

		return () => clearTimeout(timer);
	});

	$effect(() => {
		if (phase === null && isReady) phase = 'opening';
	});

	// a store that never settles still lets the app show
	$effect(() => {
		const timer = setTimeout(() => (phase ??= 'opening'), APP_OPEN_WAIT_MAX_MS);

		return () => clearTimeout(timer);
	});

	$effect(() => {
		if (!phase) return;

		document.documentElement.dataset.appOpen = phase;

		if (phase !== 'opening') return;

		const timer = setTimeout(() => (phase = 'done'), APP_OPEN_MS);

		return () => clearTimeout(timer);
	});
}
