<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import {
		PanelLeft,
		PanelLeftClose,
		PanelLeftOpen,
		Search,
		Settings,
		SquarePen
	} from '@lucide/svelte';
	import {
		ActionIcon,
		DialogConversationArchive,
		DialogConversationDelete,
		DialogConversationRename,
		DialogConversationShare,
		DialogDiscoverModels,
		DialogGroup,
		DialogGroupPicker,
		DialogMcpServers,
		DialogSearch,
		DialogSettingsChat,
		Logo,
		ModelsManagerModelDrawer,
		SettingsSheet,
		SidebarNavigationActions,
		SidebarNavigationConversationList
	} from '#lib/components/app/index.ts';
	import {
		ROUTES,
		SETTINGS_SECTION_SLUGS,
		SIDEBAR_COLLAPSE_WIDTH,
		SIDEBAR_COLLAPSED_WIDTH,
		SIDEBAR_CONTENT_FADE_MS,
		SIDEBAR_KEYS_TEXT,
		SIDEBAR_MAX_WIDTH,
		SIDEBAR_MIN_WIDTH,
		SIDEBAR_OVERSTRETCH_PX,
		SIDEBAR_REVEAL_ACTION_DELAY_MS,
		SIDEBAR_SETTLE_MS,
		SIDEBAR_TOGGLE_MS,
		TITLEBAR_CORNER_REACH
	} from '#lib/constants/index.ts';
	import { SidebarAction, TooltipSide } from '#lib/enums/index.ts';
	import { useKeyboardShortcuts } from '#lib/hooks/use-keyboard-shortcuts.svelte.ts';
	import { useMarqueeSelection } from '#lib/hooks/use-marquee-selection.svelte.ts';
	import { RouterService } from '#lib/services/router.service.ts';
	import { chatStore, conversationsStore, deviceStore, uiStore } from '#lib/stores/index.ts';
	import type { SettingsTarget } from '#lib/types/index.ts';
	import { buildConversationTree, hapticTap, remToPx } from '#lib/utils/index.ts';
	import { goto } from '#lib/utils/navigation.ts';
	import { resolve } from '$app/paths';
	import { page } from '$app/state';
	import { tick, untrack } from 'svelte';
	import { SvelteSet } from 'svelte/reactivity';
	import { fade } from 'svelte/transition';

	const { handleKeydown } = useKeyboardShortcuts({
		openModelsManager: () => handleSidebarAction(SidebarAction.MANAGE_MODELS),
		openSearch: () => handleSidebarAction(SidebarAction.SEARCH),
		openSettings: () => handleSidebarAction(SidebarAction.SETTINGS),
		toggleSidebar: () => toggleExpandedMode()
	});

	let innerWidth = $state(0);
	let logoHovered = $state(false);
	let titlebarToggleHovered = $state(false);
	/** Set while the pointer is in the area that shows the title bar's sidebar toggle. */
	let isTitlebarCornerHovered = $state(false);
	let titlebarToggleEl = $state<HTMLElement | null>(null);
	/** Set while the collapsed sidebar is revealed by hovering its logo, until the pointer leaves it. */
	let isPeeking = $state(false);
	/** Set after the toggle closes the sidebar under the pointer, until the pointer leaves the logo. */
	let isPeekSuppressed = $state(false);
	/** Keeps the collapsed sidebar in its strip-width slot while it slides closed or before it slides open. */
	let isDocked = $state(false);
	/** Drops the transitions for the frame the sidebar swaps between docked and floating, out of sight. */
	let isSnapping = $state(false);
	let dockTimeout: ReturnType<typeof setTimeout> | undefined;

	const isOnMobile = $derived(deviceStore.isMobile);
	const isHiddenByChatForm = $derived(
		isOnMobile && uiStore.isComposerExpanded && !uiStore.isSidebarExpanded
	);
	// the collapsed sidebar shows only its logo until it is peeked at, which fades the rest in
	const isStripHidden = $derived(!uiStore.isSidebarExpanded && !isOnMobile && !isPeeking);
	// once settled, the collapsed sidebar keeps its full width, floating over the page,
	// so a peek only fades it in instead of resizing it
	const isFloating = $derived(!uiStore.isSidebarExpanded && !isOnMobile && !isDocked);
	// on desktop the logo is the sidebar's toggle: a click keeps it always shown, the next
	// lets it go back to auto-hiding
	const isLogoToggle = $derived(innerWidth > 768);
	// a desktop install that can give its title bar to the page: the sidebar sits right under the title bar
	const isFlushTop = $derived(
		deviceStore.isDesktopWebApp && deviceStore.supportsWindowControlsOverlay && !isOnMobile
	);
	// title bar given to the page: a key beside the window buttons toggles the sidebar, in place of the logo
	const isTitlebarToggleShown = $derived(deviceStore.isWindowControlsOverlay && !isOnMobile);
	// Chrome draws its window buttons where it likes, on a box of the theme color (the page
	// background) that can't be see-through: there the sidebar stays below the title bar strip
	// rather than running up under the buttons, and the toggle beside them stays shown
	const isChromeOverlay = $derived(isTitlebarToggleShown && deviceStore.isDesktopChromium);

	/** Swaps between docked and floating without a transition, on the next frames. */
	function snapDocked(docked: boolean, then?: () => void) {
		isSnapping = true;
		isDocked = docked;

		requestAnimationFrame(() =>
			requestAnimationFrame(() => {
				isSnapping = false;
				then?.();
			})
		);
	}

	function toggleExpandedMode() {
		clearTimeout(dockTimeout);

		if (isOnMobile) {
			uiStore.isSidebarExpanded = !uiStore.isSidebarExpanded;

			return;
		}

		if (uiStore.isSidebarExpanded) {
			// slide closed at strip width, kept hidden under the pointer, then float once out of sight
			isPeeking = false;
			isPeekSuppressed = true;
			isDocked = true;
			uiStore.isSidebarExpanded = false;
			dockTimeout = setTimeout(() => snapDocked(false), SIDEBAR_TOGGLE_MS);

			return;
		}

		if (isPeeking) {
			// already shown at full width, so only the page slides aside
			isDocked = false;
			uiStore.isSidebarExpanded = true;

			return;
		}

		// dock to strip width out of sight, then slide open from there
		snapDocked(true, () => {
			isDocked = false;
			uiStore.isSidebarExpanded = true;
		});
	}

	function peek() {
		if (!isPeekSuppressed) {
			isPeeking = true;
		}
	}

	function handleAsideFocusOut(event: FocusEvent) {
		if (!asideEl?.contains(event.relatedTarget as Node | null)) {
			isPeeking = false;
		}
	}

	$effect(() => {
		if (!uiStore.isSidebarExpanded) {
			if (isSelectionMode) exitSelectionMode();
		}
	});

	$effect(() => {
		if (deviceStore.isMobile && page.route.id === ROUTES.SEARCH) {
			uiStore.isSidebarExpanded = false;
		}
	});

	let currentChatId = $derived(page.params.id);
	let searchOpen = $state(false);

	// a phone shows the search as a full-height sheet, once the sidebar has stepped aside
	function openSearch() {
		afterMobileClose(() => (searchOpen = true));
	}

	let isSelectionMode = $state(false);
	let selectedIds = new SvelteSet<string>();

	let settingsDialogOpen = $state(false);
	// where the settings open: a setting picked in the search, or their first page
	let settingsTarget = $state<SettingsTarget | null>(null);

	// a menu's "Manage …" row asks for a section
	$effect(() => {
		const slug = uiStore.settingsSectionRequest;

		if (!slug) return;

		uiStore.settingsSectionRequest = null;
		openSettingsAt({ slug });
	});
	// a phone's settings: a sheet over the page, where a desktop or tablet opens the dialog
	let settingsSheetOpen = $state(false);
	let renameDraft = $state('');
	let renameOriginalTitle = $state('');

	// a filed-away chat shows in no section, so a selection never reaches it
	const sidebarConversations = $derived(
		conversationsStore.conversations.filter((c) => !c.archived)
	);

	const renderedOrderIds = $derived(
		buildConversationTree(sidebarConversations).map((t) => t.conversation.id)
	);

	const allSelectedArePinned = $derived.by(() => {
		if (selectedIds.size === 0) return false;

		const convs = conversationsStore.conversations;

		for (const id of selectedIds) {
			const c = convs.find((conv) => conv.id === id);

			if (c && !c.pinned) return false;
		}

		return true;
	});

	const pinStateIsMixed = $derived.by(() => {
		if (selectedIds.size === 0) return false;

		const convs = conversationsStore.conversations;

		let anyPinned = false;
		let anyUnpinned = false;

		for (const id of selectedIds) {
			const c = convs.find((conv) => conv.id === id);

			if (!c) continue;

			if (c.pinned) anyPinned = true;
			else anyUnpinned = true;

			if (anyPinned && anyUnpinned) return true;
		}

		return false;
	});

	const visibleSelectionStats = $derived.by(() => {
		const visibleIds = sidebarConversations.map((c) => c.id);

		let selectedVisible = 0;

		for (const id of visibleIds) {
			if (selectedIds.has(id)) selectedVisible++;
		}

		return {
			selectedVisibleCount: selectedVisible,
			visibleCount: visibleIds.length
		};
	});

	function enterSelectionMode(id?: string) {
		isSelectionMode = true;

		if (id !== undefined) {
			selectedIds.add(id);
		}
	}

	function exitSelectionMode() {
		isSelectionMode = false;
		selectedIds.clear();
	}

	function toggleSelected(id: string) {
		if (selectedIds.has(id)) {
			selectedIds.delete(id);
		} else {
			selectedIds.add(id);
		}
	}

	function toggleSelectAllVisible() {
		const visibleIds = sidebarConversations.map((c) => c.id);
		const allSelected = visibleIds.length > 0 && visibleIds.every((id) => selectedIds.has(id));

		if (allSelected) {
			for (const id of visibleIds) selectedIds.delete(id);
		} else {
			for (const id of visibleIds) selectedIds.add(id);
		}
	}

	async function handleBulkDelete() {
		const ids = Array.from(selectedIds);

		if (ids.length === 0) return;

		await conversationsStore.bulkDeleteConversations(ids);
		exitSelectionMode();
	}

	async function handleBulkPinToggle() {
		const ids = Array.from(selectedIds);

		if (ids.length === 0) return;

		await conversationsStore.bulkToggleConversationPin(ids);
	}

	/** A chat filed away, with its fork family, leaves the sidebar and so the selection. */
	function dropArchivedFromSelection() {
		const shown = new Set(sidebarConversations.map((c) => c.id));

		for (const id of [...selectedIds]) {
			if (!shown.has(id)) selectedIds.delete(id);
		}
	}

	async function handleBulkArchive() {
		const ids = Array.from(selectedIds);

		if (ids.length === 0) return;

		await conversationsStore.bulkSetConversationsArchived(ids, true);
		dropArchivedFromSelection();
	}

	async function handleBulkExport() {
		const ids = Array.from(selectedIds);

		if (ids.length === 0) return;

		await conversationsStore.bulkExportConversations(ids);
	}

	const marquee = useMarqueeSelection({
		enabled: () => isSelectionMode,
		orderedIds: () => renderedOrderIds,
		selectedIds: () => selectedIds
	});

	function handleRowMouseDown(id: string, event: MouseEvent) {
		if (!isSelectionMode) return;

		marquee.rowMouseDown(id, event);
	}

	function handleSelectionClick(id: string, options: { shiftKey: boolean }): void {
		if (!isSelectionMode) return;

		marquee.rowClick(id, options.shiftKey);
	}

	function selectConversation(id: string) {
		navigateBehind(() => goto(RouterService.chat(id)));
	}

	// the sidebar hosts the rename and delete dialogs for every conversation menu, tabs included
	let renameTarget = $derived(
		conversationsStore.conversations.find((conv) => conv.id === uiStore.conversationRenameId)
	);

	let renameTargetId = $derived(renameTarget?.id);

	// a fresh draft every time the rename dialog opens, not when the conversation changes under it
	$effect.pre(() => {
		if (!renameTargetId) return;

		untrack(() => {
			renameOriginalTitle = renameTarget?.name ?? '';
			renameDraft = renameOriginalTitle;
		});
	});

	async function handleRenameConfirm() {
		const id = renameTarget?.id;

		if (!id) return;

		const nextName = renameDraft.trim();

		if (!nextName || nextName === renameOriginalTitle.trim()) return;

		await conversationsStore.updateConversationName(id, nextName);

		uiStore.conversationRenameId = null;
	}

	function handleRenameCancel() {
		uiStore.conversationRenameId = null;
		renameDraft = '';
		renameOriginalTitle = '';
	}

	async function handleDeleteConfirm() {
		const id = uiStore.conversationDeleteId;

		uiStore.conversationDeleteId = null;

		if (!id) return;

		await conversationsStore.deleteConversation(id, { deleteWithForks: false });
	}

	function handleDeleteCancel() {
		uiStore.conversationDeleteId = null;
	}

	async function handleArchiveConfirm() {
		const id = uiStore.conversationArchiveId;

		uiStore.conversationArchiveId = null;

		if (!id) return;

		await conversationsStore.setConversationArchived(id, true);
		dropArchivedFromSelection();
	}

	function handleArchiveCancel() {
		uiStore.conversationArchiveId = null;
	}

	function handleStopGeneration(id: string) {
		chatStore.stopGenerationForChat(id);
	}

	/**
	 * A phone opens the page a tap in its sidebar goes to while the current one is still aside,
	 * and slides the sidebar shut once that page has rendered, so it is ready, settled, as it
	 * slides back. Anything else navigates at once.
	 */
	function navigateBehind(go: () => Promise<unknown>): void {
		if (!deviceStore.isMobile || !uiStore.isSidebarExpanded) {
			void go();

			return;
		}

		void go()
			.then(tick)
			.finally(() => requestAnimationFrame(() => (uiStore.isSidebarExpanded = false)));
	}

	/**
	 * A phone slides its open sidebar shut first, and only then opens what a tap in it asks for,
	 * so a dialog or the search screen appears once the sidebar is out of the way. Anything else
	 * acts at once.
	 */
	function afterMobileClose(run: () => void): void {
		if (!deviceStore.isMobile || !uiStore.isSidebarExpanded) {
			run();

			return;
		}

		uiStore.isSidebarExpanded = false;
		setTimeout(run, SIDEBAR_REVEAL_ACTION_DELAY_MS);
	}

	let asideEl = $state<HTMLElement | null>(null);
	/** Set briefly after a drag ends past a bound, while the width springs back to it. */
	let isSettling = $state(false);

	// the tab bar sits outside the sidebar, so the width lives on the root
	$effect(() => {
		const width = uiStore.sidebarWidth;

		if (width === null) {
			document.documentElement.style.removeProperty('--sidebar-width');
		} else {
			document.documentElement.style.setProperty('--sidebar-width', `${width}px`);
		}
	});

	// labels and the conversation list fade with the live width, so they follow
	// both the toggle's width transition and a drag below the minimum width
	$effect(() => {
		const el = asideEl;

		if (!el) return;

		const collapsedPx = remToPx(SIDEBAR_COLLAPSED_WIDTH);
		const minPx = remToPx(SIDEBAR_MIN_WIDTH);
		const observer = new ResizeObserver(([entry]) => {
			const fade = (entry.contentRect.width - collapsedPx) / (minPx - collapsedPx);

			el.style.setProperty('--sidebar-fade', String(Math.min(1, Math.max(0, fade))));
		});

		observer.observe(el);

		return () => observer.disconnect();
	});

	function handleResizePointerDown(event: PointerEvent) {
		if (!asideEl || isOnMobile) return;

		event.preventDefault();

		const handle = event.currentTarget as HTMLElement;
		const left = asideEl.getBoundingClientRect().left;
		const minPx = remToPx(SIDEBAR_MIN_WIDTH);
		const maxPx = remToPx(SIDEBAR_MAX_WIDTH);
		const collapsePx = remToPx(SIDEBAR_COLLAPSE_WIDTH);
		const startWidth = uiStore.sidebarWidth;

		let willCollapse = false;

		handle.setPointerCapture(event.pointerId);
		uiStore.isSidebarResizing = true;

		/** Rubber-band offset: grows with the distance, ever slower, never past the overstretch. */
		function stretch(distance: number): number {
			return SIDEBAR_OVERSTRETCH_PX * (1 - 1 / (distance / SIDEBAR_OVERSTRETCH_PX + 1));
		}

		function onPointerMove(moveEvent: PointerEvent) {
			const pointerWidth = moveEvent.clientX - left;

			// past either bound the edge resists harder the further it is pulled,
			// until a pull below the collapse width snaps it to the pointer
			willCollapse = pointerWidth < collapsePx;

			const width = willCollapse
				? Math.max(0, pointerWidth)
				: pointerWidth < minPx
					? minPx - stretch(minPx - pointerWidth)
					: pointerWidth > maxPx
						? maxPx + stretch(pointerWidth - maxPx)
						: pointerWidth;

			// persisted once on release, not on every move
			uiStore.sidebarWidth = Math.round(width);
		}

		function onPointerUp() {
			handle.removeEventListener('pointermove', onPointerMove);
			handle.removeEventListener('pointerup', onPointerUp);
			handle.removeEventListener('pointercancel', onPointerCancel);

			uiStore.isSidebarResizing = false;

			// it reopens at its width from before the drag, without springing on the way out
			if (willCollapse) {
				uiStore.sidebarWidth = startWidth;
				toggleExpandedMode();

				return;
			}

			if (uiStore.sidebarWidth === startWidth) return;

			const width = uiStore.sidebarWidth ?? minPx;
			const clamped = Math.min(maxPx, Math.max(minPx, width));

			if (clamped !== width) {
				isSettling = true;
				setTimeout(() => (isSettling = false), SIDEBAR_SETTLE_MS);
			}

			uiStore.setSidebarWidth(Math.round(clamped));
		}

		function onPointerCancel() {
			willCollapse = false;
			onPointerUp();
		}

		handle.addEventListener('pointermove', onPointerMove);
		handle.addEventListener('pointerup', onPointerUp);
		handle.addEventListener('pointercancel', onPointerCancel);
	}

	/** A dialog owns the screen on a phone, so the expanded list steps aside for it. */
	function openDialog(open: () => void): void {
		afterMobileClose(open);
	}

	/** Runs a sidebar action, whether picked from the icon strip, the search dialog or a shortcut. */
	function handleSidebarAction(action: SidebarAction): void {
		switch (action) {
			case SidebarAction.NEW_CHAT:
				navigateBehind(() => conversationsStore.openNewChat({ inNewTab: true }));

				break;
			case SidebarAction.SEARCH:
				openSearch();

				break;
			case SidebarAction.MANAGE_MODELS:
				openDialog(() => uiStore.openModelsManager());

				break;
			case SidebarAction.MCP_SERVERS:
				openDialog(() => uiStore.openMcpServers());

				break;
			// a dialog on a desktop or tablet; on a phone, a sheet
			case SidebarAction.SETTINGS:
				openSettingsAt(null);

				break;
		}
	}

	/** Where the title bar toggle's strip and the open sidebar end, measured as they change rather
	 *  than on every pointer move, which would force a layout per move while a reply streams. */
	let titlebarCorner = { bottom: 0, right: 0, sidebarRight: 0 };

	$effect(() => {
		const toggle = titlebarToggleEl;
		const aside = asideEl;

		if (!isTitlebarToggleShown || !toggle) return;

		const measure = () => {
			const { bottom, right } = toggle.getBoundingClientRect();

			titlebarCorner = {
				bottom,
				right,
				sidebarRight: aside?.getBoundingClientRect().right ?? right
			};
		};
		// the toggle moves with the title bar (entering full screen resizes the window), the sidebar's
		// edge with its width
		const observer = new ResizeObserver(measure);

		observer.observe(toggle);

		if (aside) observer.observe(aside);

		window.addEventListener('resize', measure);
		measure();

		return () => {
			observer.disconnect();
			window.removeEventListener('resize', measure);
		};
	});

	/**
	 * Shows the title bar's sidebar toggle while the pointer is near it, as in a macOS sidebar:
	 * anywhere in the open sidebar's header, or in a corner around the window buttons and the
	 * toggle while the sidebar is closed, reaching below the title bar so the pointer needn't
	 * find the strip itself. Tracked from the pointer's position, not an element over the area,
	 * which would take clicks from the page under it. A browser's title bar keeps pointer events
	 * from its drag region, so there only the part below it reacts.
	 */
	function trackTitlebarCorner({ clientX: x, clientY: y }: PointerEvent) {
		if (!isTitlebarToggleShown) return;

		const { bottom, right, sidebarRight } = titlebarCorner;

		isTitlebarCornerHovered = uiStore.isSidebarExpanded
			? x <= sidebarRight && y <= bottom
			: x <= right + TITLEBAR_CORNER_REACH.x && y <= bottom + TITLEBAR_CORNER_REACH.y;
	}

	/** Opens the settings on a section and a setting in it, or on their first page. */
	function openSettingsAt(target: SettingsTarget | null): void {
		// the MCP servers have a dialog of their own, reached from the sidebar while Enable MCP is
		// on; while it is off, the settings open on their first page, where its switch is
		const isMcpServers = target?.slug === SETTINGS_SECTION_SLUGS.EXTENSIONS;

		if (isMcpServers && uiStore.isSidebarActionShown(SidebarAction.MCP_SERVERS)) {
			openDialog(() => uiStore.openMcpServers());

			return;
		}

		settingsTarget = isMcpServers ? null : target;

		// the sheet rises over the sidebar, which stays open behind it
		if (isOnMobile) settingsSheetOpen = true;
		else openDialog(() => (settingsDialogOpen = true));
	}
</script>

<svelte:window
	bind:innerWidth
	onblur={() => (isTitlebarCornerHovered = false)}
	onkeydown={handleKeydown}
	onpointermove={trackTitlebarCorner}
/>
<svelte:document onpointerleave={() => (isTitlebarCornerHovered = false)} />

{#if innerWidth > 768 || page.route.id !== ROUTES.SEARCH}
	<!-- svelte-ignore a11y_no_static_element_interactions -->
	<aside
		bind:this={asideEl}
		class={[
			'fixed md:sticky top-0 left-0 md:left-0 md:ml-2 pt-2 z-0 w-(--sidebar-reveal)',
			// over the chat's tabs (z-25) where it peeks over the page, when they sit in the title bar
			isTitlebarToggleShown ? 'md:z-26' : 'md:z-20',
			// with the title bar given to the page, up under the window buttons as in a macOS
			// sidebar, which sit in its header, except in Chrome, below the strip; else right under
			// the browser's title bar, or a little below the top
			isChromeOverlay
				? 'h-dvh md:top-[calc(var(--titlebar-area-height)+0.5rem)] md:mt-[calc(var(--titlebar-area-height)+0.5rem)] md:h-[calc(100dvh-var(--titlebar-area-height)-1.125rem)]'
				: isFlushTop && !isTitlebarToggleShown
					? 'h-dvh md:top-1 md:mt-1 md:h-[calc(100dvh-0.875rem)]'
					: 'h-dvh md:top-2 md:mt-2 md:h-[calc(100dvh-1.125rem)]',
			// phone: it stays put under the page, which slides aside to uncover it
			isOnMobile && 'bg-(--sidebar-reveal-bg)',
			// concentric with the footer group inset in it (--surface-sidebar-radius in app.css)
			'md:rounded-(--surface-sidebar-radius)',
			'flex flex-col justify-between',
			// desktop only: on a phone the background follows the reveal frame by frame
			'md:transition-[width,padding,margin,background-color,box-shadow,backdrop-filter] md:duration-200 md:ease-out',
			(uiStore.isSidebarResizing || isSnapping) && 'md:duration-0',
			isSettling && 'md:duration-300 md:ease-[cubic-bezier(0.34,1.56,0.64,1)]',
			isDocked && !uiStore.isSidebarExpanded ? 'md:w-12' : 'md:w-(--sidebar-width)',
			(uiStore.isSidebarExpanded || (isFloating && isPeeking)) &&
				'md:sidebar-surface max-md:shadow-(--elevation-surface)',
			isFloating && 'md:-mr-[calc(var(--sidebar-width)-3rem)]',
			isStripHidden && 'md:pointer-events-none',
			// on a phone the expanded chat form fills the screen, so the logo button over
			// its corner fades away (and goes inert) until the form collapses
			'max-md:transition-opacity',
			isHiddenByChatForm && 'opacity-0',
			uiStore.isSidebarExpanded && 'is-expanded'
		]}
		inert={isHiddenByChatForm || (isOnMobile && !uiStore.isSidebarExpanded)}
		onfocusin={peek}
		onfocusout={handleAsideFocusOut}
		onmouseleave={() => (isPeeking = false)}
	>
		<!-- phone: inset so the logo lands where the page's menu toggle sits. Desktop: rows keep the open width while the sidebar slides or is dragged narrower, clipped instead of reflowing -->
		<div
			style:--sidebar-min-width={SIDEBAR_MIN_WIDTH}
			class={[
				'flex min-h-0 flex-1 flex-col md:overflow-x-clip md:*:w-[max(var(--sidebar-width),var(--sidebar-min-width))]',
				isOnMobile && 'sidebar-reveal-content px-2 pt-[calc(var(--corner-control-top)-0.5rem)]'
			]}
		>
			{#if isTitlebarToggleShown}
				<!-- the header the window buttons and the sidebar toggle sit in, centered in the title bar:
				     the actions start a fixed distance below their center, whatever the title bar's height;
				     in Chrome the sidebar starts below them, with no header -->
				{#if !isChromeOverlay}
					<div
						aria-hidden="true"
						class="h-[calc(var(--titlebar-area-height)/2+0.75rem)] shrink-0"
					></div>
				{/if}
			{:else}
				<div class="px-2 flex items-center justify-between">
					<div
						class="relative"
						onmouseenter={() => {
							logoHovered = true;
							peek();
						}}
						onmouseleave={() => {
							logoHovered = false;
							isPeekSuppressed = false;
						}}
						role="button"
						tabindex="0"
					>
						<!-- the chat form's add-button key whenever the sidebar shows, open or peeking;
						     no fill while it is hidden; hover and focus never change the fill -->
						<ActionIcon
							ariaLabel={!uiStore.isSidebarExpanded
								? 'Expand navigation'
								: isLogoToggle
									? 'Collapse navigation'
									: 'Go to start'}
							class="pointer-events-auto size-10 rounded-full! md:size-9 {isStripHidden
								? 'bg-transparent! hover:bg-transparent!'
								: 'matte-key bg-card! hover:bg-card! dark:bg-muted-foreground/15! dark:hover:bg-muted-foreground/15!'}"
							href={uiStore.isSidebarExpanded && !isLogoToggle ? resolve(ROUTES.START) : undefined}
							icon={isLogoToggle && logoHovered
								? uiStore.isSidebarExpanded
									? PanelLeftClose
									: PanelLeftOpen
								: Logo}
							iconSize="size-4.5 md:size-4"
							onclick={!uiStore.isSidebarExpanded || isLogoToggle ? toggleExpandedMode : undefined}
							size="lg"
							tooltip={!uiStore.isSidebarExpanded
								? 'Open Sidebar'
								: isLogoToggle
									? 'Close Sidebar'
									: undefined}
							tooltipSide={TooltipSide.RIGHT}
						/>
					</div>

					<!-- a phone reaches search from a round key across from the logo, in place of the
					     Search row among the sidebar's actions -->
					{#if isOnMobile}
						<ActionIcon
							ariaLabel="Search"
							class="matte-key size-10 rounded-full! bg-card! hover:bg-card! dark:bg-muted-foreground/15! dark:hover:bg-muted-foreground/15!"
							icon={Search}
							iconSize="size-4.5"
							onclick={() => handleSidebarAction(SidebarAction.SEARCH)}
							size="lg"
						/>
					{/if}
				</div>
			{/if}

			<!-- the hidden strip's content goes inert, not only invisible: descendants can opt
			     back into visibility (an open CollapsibleRegion) and pointer events (the inline
			     style of a context-menu trigger), and would catch clicks meant for the page -->
			<div
				in:fade={{ duration: SIDEBAR_CONTENT_FADE_MS }}
				out:fade={{ duration: SIDEBAR_CONTENT_FADE_MS }}
				class="flex min-h-0 flex-1 flex-col gap-7 max-md:mt-6 md:gap-1 md:transition-opacity md:duration-150 md:ease-out {isStripHidden
					? 'md:opacity-0 md:invisible'
					: ''}"
				inert={isStripHidden}
			>
				<!-- a phone has New chat and Settings pinned under the conversations instead -->
				{#if !isOnMobile}
					<SidebarNavigationActions
						class="px-2 md:mb-3 {isTitlebarToggleShown && !isChromeOverlay ? '' : 'md:mt-3'}"
						onAction={handleSidebarAction}
						onNavigate={navigateBehind}
					/>
				{/if}

				<!-- on a phone only the conversations scroll, fading out above the pinned keys -->
				<div
					class="flex min-h-0 flex-1 flex-col overflow-y-auto opacity-(--sidebar-fade) max-md:pb-6 max-md:mask-[linear-gradient(to_bottom,black_calc(100%-1.5rem),transparent)]"
				>
					<SidebarNavigationConversationList
						{allSelectedArePinned}
						allVisibleSelected={visibleSelectionStats.visibleCount > 0 &&
							visibleSelectionStats.selectedVisibleCount === visibleSelectionStats.visibleCount}
						class="px-2"
						conversations={conversationsStore.conversations}
						{currentChatId}
						{isSelectionMode}
						onBulkArchive={handleBulkArchive}
						onBulkDelete={handleBulkDelete}
						onBulkExport={handleBulkExport}
						onBulkPinToggle={handleBulkPinToggle}
						onCloseSelection={exitSelectionMode}
						onEnterSelectionMode={enterSelectionMode}
						onRowMouseDown={handleRowMouseDown}
						onSelect={selectConversation}
						onSelectAllToggle={toggleSelectAllVisible}
						onSelectionClick={handleSelectionClick}
						onStop={handleStopGeneration}
						onToggleSelect={toggleSelected}
						{pinStateIsMixed}
						{selectedIds}
						someVisibleSelected={visibleSelectionStats.selectedVisibleCount > 0 &&
							visibleSelectionStats.selectedVisibleCount < visibleSelectionStats.visibleCount}
						visibleCount={visibleSelectionStats.visibleCount}
					/>
				</div>

				<!-- a phone keeps its own keys pinned under the conversations: Settings to the left
				     corner, New chat to the right; on a wider screen those actions sit at the top of the
				     sidebar with the rest -->
				{#if isOnMobile}
					<div class="flex shrink-0 items-center justify-between px-2 pb-safe-3">
						<ActionIcon
							ariaLabel={SIDEBAR_KEYS_TEXT.SETTINGS}
							class="matte-key size-12 rounded-full! bg-card! hover:bg-card! dark:bg-muted-foreground/15! dark:hover:bg-muted-foreground/15!"
							icon={Settings}
							iconSize="size-5"
							onclick={() => {
								hapticTap();
								handleSidebarAction(SidebarAction.SETTINGS);
							}}
							size="lg"
						/>

						<!-- the sidebar's main action, so the one primary key on it -->
						<Button
							class="h-12 rounded-(--chat-form-single-row-radius) text-body"
							onclick={() => {
								hapticTap();
								handleSidebarAction(SidebarAction.NEW_CHAT);
							}}
							size="lg"
						>
							<SquarePen class="size-icon-md" />

							{SIDEBAR_KEYS_TEXT.NEW_CHAT}
						</Button>
					</div>
				{/if}
			</div>
		</div>

		{#if uiStore.isSidebarExpanded && !isOnMobile}
			<!-- svelte-ignore a11y_no_static_element_interactions -->
			<div
				class="peer absolute inset-y-3 -right-1 z-20 hidden w-2 cursor-ew-resize touch-none select-none md:block"
				data-slot="sidebar-resize-handle"
				ondblclick={() => uiStore.setSidebarWidth(null)}
				onpointerdown={handleResizePointerDown}
				title="Drag to resize or hide, double-click to reset"
			></div>

			<!-- the edge strip is clipped to the sidebar's rounded corners without
			     clipping the sidebar itself; faint on hover, solid while dragging -->
			<div
				class={[
					'pointer-events-none absolute inset-0 hidden overflow-hidden rounded-[inherit] transition-opacity duration-150 md:block',
					uiStore.isSidebarResizing ? 'opacity-100' : 'opacity-0 peer-hover:opacity-100'
				]}
			>
				<div
					class={[
						'absolute inset-y-0 right-0 w-1.5',
						uiStore.isSidebarResizing ? 'bg-foreground/15' : 'bg-foreground/6'
					]}
				></div>
			</div>
		{/if}
	</aside>
{/if}

{#if isTitlebarToggleShown}
	<!-- beside the window buttons, in the sidebar's header while it is open; out of the title bar's
	     drag region. Shown while the pointer is near (see trackTitlebarCorner), and for keyboard focus
	     too, so tabbing to it doesn't land on nothing; always in Chrome, whose title bar keeps the
	     pointer from the page -->
	<div
		bind:this={titlebarToggleEl}
		class={[
			'titlebar-start fixed z-30 flex items-center transition-opacity duration-150 has-[:focus-visible]:opacity-100',
			isChromeOverlay || isTitlebarCornerHovered ? 'opacity-100' : 'opacity-0'
		]}
	>
		<!-- hover on the button itself, not the strip's full height, swaps the icon -->
		<span
			class="flex"
			onmouseenter={() => (titlebarToggleHovered = true)}
			onmouseleave={() => (titlebarToggleHovered = false)}
			role="presentation"
		>
			<ActionIcon
				ariaLabel={uiStore.isSidebarExpanded ? 'Collapse navigation' : 'Expand navigation'}
				class="size-7 rounded-md text-foreground hover:bg-muted-foreground/15!"
				icon={titlebarToggleHovered
					? uiStore.isSidebarExpanded
						? PanelLeftClose
						: PanelLeftOpen
					: PanelLeft}
				iconSize="size-4"
				onclick={toggleExpandedMode}
				tooltip={uiStore.isSidebarExpanded ? 'Close Sidebar' : 'Open Sidebar'}
			/>
		</span>
	</div>
{/if}

<DialogConversationRename
	bind:open={() => !!renameTarget, (open) => !open && handleRenameCancel()}
	bind:value={renameDraft}
	currentTitle={renameOriginalTitle}
	onCancel={handleRenameCancel}
	onConfirm={handleRenameConfirm}
/>

<DialogConversationArchive
	bind:open={() => uiStore.conversationArchiveId !== null, (open) => !open && handleArchiveCancel()}
	onCancel={handleArchiveCancel}
	onConfirm={handleArchiveConfirm}
/>

<DialogConversationDelete
	bind:open={() => uiStore.conversationDeleteId !== null, (open) => !open && handleDeleteCancel()}
	onCancel={handleDeleteCancel}
	onConfirm={handleDeleteConfirm}
/>

<DialogSettingsChat
	bind:open={settingsDialogOpen}
	initialKey={settingsTarget?.key}
	initialSection={settingsTarget?.slug}
/>

{#if isOnMobile}
	<SettingsSheet bind:open={settingsSheetOpen} target={settingsTarget} />
{/if}

<DialogSearch
	bind:open={searchOpen}
	onAction={handleSidebarAction}
	onOpenSetting={openSettingsAt}
/>

<DialogMcpServers bind:open={uiStore.mcpServersOpen} />

<DialogDiscoverModels bind:open={uiStore.discoverModelsOpen} />

<DialogGroup />

<DialogGroupPicker />

<DialogConversationShare />

<ModelsManagerModelDrawer />

<style>
	aside {
		@media (max-width: 768px) {
			--size: 1.125rem;
		}
	}
</style>
