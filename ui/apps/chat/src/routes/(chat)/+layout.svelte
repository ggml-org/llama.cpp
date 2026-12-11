<script lang="ts">
	import { ChatScreen, ChatTabs } from '#lib/components/app/index.ts';
	import { NEW_CHAT_TAB_ID } from '#lib/constants/index.ts';
	import { deviceStore, settingsStore, tabsStore } from '#lib/stores/index.ts';
	import { page } from '$app/state';

	let { children } = $props();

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
</script>

<!-- the offset is the tab bar's full height (pt-3.25 + h-10), so the chat
     column still fits the viewport and only scrolls when the messages overflow; in the title
     bar strip, only what of the tab bar (h-10) the strip can't hold -->
<div
	class={showTabs
		? deviceStore.isWindowControlsOverlay
			? 'md:[--chat-tabs-height:max(0px,calc(2.5rem-var(--titlebar-area-height)))] md:[--chat-tabs-offset:max(0px,calc(2.5rem-var(--titlebar-area-height)))]'
			: 'md:[--chat-tabs-height:3.3125rem] md:[--chat-tabs-offset:3.3125rem]'
		: ''}
>
	{#if showTabs}
		<ChatTabs />
	{/if}

	<ChatScreen {showCenteredEmpty} />
</div>

{@render children?.()}
