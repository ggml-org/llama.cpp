<script lang="ts">
	import ChatTabsItem from './ChatTabsItem.svelte';
	import ChatTabsNewChatButton from './ChatTabsNewChatButton.svelte';
	import { ArrowRightToLine, ListX, Square, SquarePen, X } from '@lucide/svelte';
	import {
		ContextMenuActions,
		ConversationActions,
		ScrollCarousel
	} from '#lib/components/app/index.ts';
	import {
		CHAT_TABS_MAX_WIDTH,
		NEW_CHAT_LABEL,
		NEW_CHAT_TAB_ID,
		SHORTCUT_CLOSE_TAB,
		UI_DATA_ATTRS,
		UNNAMED_CHAT_LABEL
	} from '#lib/constants/index.ts';
	import { useScrollCarousel } from '#lib/hooks/use-scroll-carousel.svelte.ts';
	import {
		chatStore,
		conversationsStore,
		deviceStore,
		tabsStore,
		uiStore
	} from '#lib/stores/index.ts';
	import type { MenuAction } from '#lib/types/index.ts';
	import { resolveTabView } from '#lib/utils/index.ts';
	import { page } from '$app/state';
	import { tick } from 'svelte';

	const carousel = useScrollCarousel();

	let view = $derived(resolveTabView(page, tabsStore.openTabs));

	let activeId = $derived(view.activeId);

	let tabs = $derived(
		view.ids.map((id) => {
			if (id === NEW_CHAT_TAB_ID) {
				return { href: view.hrefFor(id), icon: SquarePen, id, name: NEW_CHAT_LABEL };
			}

			const conversation = conversationsStore.conversations.find((c) => c.id === id);

			return {
				conversation,
				href: view.hrefFor(id),
				id,
				name: conversation?.name ?? UNNAMED_CHAT_LABEL
			};
		})
	);

	// hide the New chat button while a new-chat tab is already open
	let showNewChatButton = $derived(!view.ids.includes(NEW_CHAT_TAB_ID));

	let loadingIds = $derived(new Set(chatStore.getAllLoadingChats()));

	function handleClose(id: string) {
		void tabsStore.close(id, id === activeId, view);
	}

	/**
	 * ⌘W (Ctrl+W) closes the active tab, as in a browser, while there is one to close: a
	 * conversation, or a new-chat tab beside others. Closing the last conversation lands on a new
	 * chat, and the next ⌘W is left alone, for the window to close. A browser keeps the shortcut
	 * to itself, so this only takes effect in an app window that hands it to the page first, like
	 * the Llama app's.
	 */
	function handleCloseShortcut(event: KeyboardEvent) {
		const isCloseShortcut =
			event.key.toLowerCase() === 'w' &&
			(event.metaKey || event.ctrlKey) &&
			!event.shiftKey &&
			!event.altKey;

		if (!isCloseShortcut || event.defaultPrevented || !activeId) return;

		if (activeId === NEW_CHAT_TAB_ID && view.ids.length <= 1) return;

		event.preventDefault();
		handleClose(activeId);
	}

	function handleStop(id: string, event: MouseEvent) {
		event.stopPropagation();
		void chatStore.stopGenerationForChat(id);
	}

	function tabActions(id: string): MenuAction[] {
		const isLoading = loadingIds.has(id);
		const others = view.ids.filter((tabId) => tabId !== id);
		const toTheRight = view.ids.slice(view.ids.indexOf(id) + 1);

		return [
			...(isLoading
				? [
						{
							icon: Square,
							label: 'Stop generation',
							onclick: () => void chatStore.stopGenerationForChat(id)
						}
					]
				: []),
			{
				icon: X,
				label: 'Close tab',
				onclick: () => handleClose(id),
				separator: isLoading,
				// the shortcut closes the active tab only
				shortcut: id === activeId ? SHORTCUT_CLOSE_TAB : undefined
			},
			{
				disabled: others.length === 0,
				icon: ListX,
				label: 'Close other tabs',
				onclick: () => void tabsStore.closeMany(others, id, activeId, view)
			},
			{
				disabled: toTheRight.length === 0,
				icon: ArrowRightToLine,
				label: 'Close tabs to the right',
				onclick: () => void tabsStore.closeMany(toTheRight, id, activeId, view)
			}
		];
	}

	function handleAuxClick(id: string, event: MouseEvent) {
		// middle-click closes, like browser tabs
		if (event.button === 1) {
			event.preventDefault();
			handleClose(id);
		}
	}

	let previousTabIds = new Set<string>();
	let previousActiveId: string | null = null;

	$effect(() => {
		const currentIds = new Set(tabs.map((t) => t.id));
		const hasAddedTab = tabs.some((t) => !previousTabIds.has(t.id));

		previousTabIds = currentIds;

		const activeChanged = activeId !== previousActiveId;

		previousActiveId = activeId;

		// scroll when the active tab changes (a click) or when a new tab is added
		if (!hasAddedTab && !activeChanged) return;

		// wait for the new tab to be laid out before scrolling to it
		void tick().then(() => {
			const el = carousel.scrollContainer?.querySelector<HTMLElement>(
				`[${UI_DATA_ATTRS.ACTIVE_TAB}]`
			);

			if (el) {
				carousel.scrollToCenter(el);
			}
		});
	});
</script>

{#snippet tabItem(tab: (typeof tabs)[number], actions: MenuAction[])}
	<ContextMenuActions {actions}>
		<ChatTabsItem
			isActive={tab.id === activeId}
			isLoading={loadingIds.has(tab.id)}
			onActivate={(id) => tabsStore.activate(id)}
			onAuxClick={handleAuxClick}
			onClose={handleClose}
			onStop={handleStop}
			{tab}
		/>
	</ContextMenuActions>
{/snippet}

<svelte:window onkeydown={handleCloseShortcut} />

<nav
	aria-label="Open conversations"
	class={[
		// as wide as its tabs, so the fade behind them covers no more than they do; the max width
		// below still caps it, and the tabs scroll past that
		'group sticky hidden md:block w-fit chat-top-fade transition-[padding] duration-200 ease-in-out',
		// with the title bar given to the page, in it, centered on the window buttons as tabs in a
		// browser's title bar: over the drag region (z-20), which keeps the strip's bare
		// background, and under the sidebar (z-26) and its toggle (z-30); and
		// with the sidebar closed, clear of the buttons and the sidebar toggle beside them (the
		// toggle ends 1.75rem past the title bar area's x, the column starts 3.5rem in)
		deviceStore.isWindowControlsOverlay
			? [
					'top-0 z-25 md:-mt-(--titlebar-area-height) pt-[max(0px,calc((var(--titlebar-area-height)-2.5rem)/2))]',
					uiStore.isSidebarExpanded
						? 'pl-1'
						: 'pl-[max(0.25rem,calc(var(--titlebar-area-x)-1.25rem))]'
				]
			: 'top-(--titlebar-area-height) z-10 pl-1 pt-3.25',
		uiStore.isSidebarExpanded
			? CHAT_TABS_MAX_WIDTH.EXPANDED_SIDEBAR
			: CHAT_TABS_MAX_WIDTH.COLLAPSED_SIDEBAR
	]}
>
	<div class="relative">
		<ScrollCarousel
			{carousel}
			class="h-10"
			containerClass="flex h-10 min-w-0 items-center"
			innerClass="items-center gap-1.25 *:[-webkit-app-region:no-drag] *:[app-region:no-drag]"
		>
			{#each tabs as tab (tab.id)}
				<!-- a chat's tab also offers what its sidebar row does, after the tab's own actions -->
				{#if tab.conversation}
					<ConversationActions
						conversation={tab.conversation}
						isActive={tab.id === activeId}
						leadingActions={tabActions(tab.id)}
						showOpenInNewTab={false}
					>
						{#snippet children(actions)}
							{@render tabItem(tab, actions)}
						{/snippet}
					</ConversationActions>
				{:else}
					{@render tabItem(tab, tabActions(tab.id))}
				{/if}
			{/each}

			{#if showNewChatButton}
				<ChatTabsNewChatButton
					onclick={() => void tabsStore.openInNewTab(NEW_CHAT_TAB_ID, { activate: true })}
				/>
			{/if}
		</ScrollCarousel>

		<div
			class="pointer-events-none absolute inset-y-0 left-0 z-5 w-8 bg-gradient-to-r from-background to-transparent transition-opacity {carousel.canScrollLeft
				? 'opacity-100'
				: 'opacity-0'}"
		></div>

		<div
			class="pointer-events-none absolute inset-y-0 right-0 z-5 w-8 bg-gradient-to-l from-background to-transparent transition-opacity {carousel.canScrollRight
				? 'opacity-100'
				: 'opacity-0'}"
		></div>
	</div>
</nav>
