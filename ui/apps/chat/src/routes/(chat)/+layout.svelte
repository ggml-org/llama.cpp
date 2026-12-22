<script lang="ts">
	import { ChatScreen, ChatTabs } from '#lib/components/app/index.ts';
	import { NEW_CHAT_TAB_ID, URL_PARAMS } from '#lib/constants/index.ts';
	import { deviceStore, settingsStore, tabsStore, uiStore } from '#lib/stores/index.ts';
	import { page } from '$app/state';
	import { onDestroy } from 'svelte';

	let { children } = $props();

	// set before ChatScreen starts, so a `?q=` link never draws the new-chat screen first
	uiStore.deepLinkPrompt = page.url.searchParams.get(URL_PARAMS.QUERY);

	// the new-chat screen is the bare `#/` route (no conversation id)
	let showCenteredEmpty = $derived(!page.params.id);

	let showTabs = $derived(
		Boolean(settingsStore.config.conversationTabs) &&
			(page.params.id || tabsStore.openTabs.some((id) => id !== NEW_CHAT_TAB_ID))
	);

	$effect(() => {
		const id = page.params.id ?? (page.route.id === '/(chat)' ? NEW_CHAT_TAB_ID : undefined);

		if (id && settingsStore.config.conversationTabs) {
			tabsStore.syncWithRoute(id);
		}
	});

	onDestroy(() => tabsStore.leaveTabs());
</script>

<!-- the tab bar's height with its padding, so the chat column still fits the viewport; in the
     title bar strip, only what of the bar the strip can't hold -->
<div
	class={[
		showTabs && 'md:[--chat-tabs-offset:var(--chat-tabs-height)]',
		showTabs &&
			(deviceStore.isWindowControlsOverlay
				? 'md:[--chat-tabs-height:max(0px,calc(var(--chat-tabs-bar-height)-var(--titlebar-area-height)))]'
				: 'md:[--chat-tabs-height:calc(var(--chat-tabs-padding-top)+var(--chat-tabs-bar-height))]')
	]}
>
	{#if showTabs}
		<ChatTabs />
	{/if}

	<ChatScreen {showCenteredEmpty} />
</div>

{@render children?.()}
