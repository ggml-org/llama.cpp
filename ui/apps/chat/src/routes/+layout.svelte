<script lang="ts">
	import '../app.css';
	import * as Tooltip from '@ggml-org/llama-ui/ui/tooltip';
	import {
		DialogConfirmation,
		DialogConfirmToolChange,
		DialogConversationSelection,
		DialogImportConversationPreview,
		DialogImportConversationsResult,
		DialogSettingsImportPreview,
		DropImportOverlay,
		GlassKey,
		MenuIcon,
		SidebarNavigation
	} from '#lib/components/app/index.ts';
	import { PwaMetaTags, PwaRefreshAlert } from '#lib/components/pwa/index.ts';
	import {
		BOX_BORDER,
		CHAT_FORM_CHROME_FADE_MS,
		DESKTOP_APP_THEME_COLOR_SELECTOR,
		FAVICON_PATHS,
		FAVICON_SELECTORS,
		HEADERS,
		HTTP_STATUS,
		NEW_CHAT_TAB_ID,
		ROUTES,
		SETTINGS_KEYS,
		TOOLTIP_DELAY_DURATION
	} from '#lib/constants/index.ts';
	import { MimeTypeApplication } from '#lib/enums/index.ts';
	import { useDropImport } from '#lib/hooks/use-drop-import.svelte.ts';
	import { useKeyboardShortcuts } from '#lib/hooks/use-keyboard-shortcuts.svelte.ts';
	import { usePwa } from '#lib/hooks/use-pwa.svelte.ts';
	import { useSidebarReveal } from '#lib/hooks/use-sidebar-reveal.svelte.ts';
	import { RouterService } from '#lib/services/router.service.ts';
	import { startHuggingFace } from '#lib/stores/huggingface.svelte.ts';
	import {
		chatStore,
		conversationsStore,
		deviceStore,
		mcpStore,
		modelsStore,
		serverStore,
		settingsStore,
		tabsStore,
		uiStore,
		versionStore
	} from '#lib/stores/index.ts';
	import { initStores } from '#lib/stores/init.ts';
	import { hapticTap, toRgb } from '#lib/utils/index.ts';
	import { goto, syncLinkHistoryMode } from '#lib/utils/navigation.ts';
	import { serverUrl } from '#lib/utils/server-config.ts';
	import { browser } from '$app/env';
	import { afterNavigate } from '$app/navigation';
	import { page } from '$app/state';
	import { mode, ModeWatcher } from 'mode-watcher';
	import { untrack } from 'svelte';
	import { onMount } from 'svelte';
	import { fade } from 'svelte/transition';
	import { Toaster } from 'svelte-sonner';

	let { children } = $props();

	// migrations and store startup, ordered explicitly instead of import side effects
	void initStores();

	let innerHeight = $state<number | undefined>();
	let innerWidth = $state(browser ? window.innerWidth : 0);

	let chatSidebar: { editActiveConversation?: () => void } | undefined = $state();

	let showBuildVersion = $derived(
		settingsStore.config[SETTINGS_KEYS.SHOW_BUILD_VERSION] as boolean
	);

	// Keep the hook object intact: destructuring would read its getters once and freeze them
	const pwa = usePwa();

	function updateFavicon() {
		const dark = deviceStore.systemTheme.isDark;

		let icoLink = document.querySelector(FAVICON_SELECTORS.ICO_48X48) as HTMLLinkElement | null;

		if (icoLink) {
			icoLink.href = dark ? FAVICON_PATHS.ICO_DARK : FAVICON_PATHS.ICO_LIGHT;
		}

		let svgLink = document.querySelector(FAVICON_SELECTORS.SVG_ANY) as HTMLLinkElement | null;

		if (svgLink) {
			svgLink.href = dark ? FAVICON_PATHS.SVG_DARK : FAVICON_PATHS.SVG_LIGHT;
		}
	}

	function navigateToTab(direction: -1 | 1) {
		// only makes sense with conversation tabs enabled
		if (!settingsStore.config.conversationTabs) return;

		const openTabs = tabsStore.openTabs;

		if (openTabs.length === 0) return;

		const activeId = page.params.id ?? NEW_CHAT_TAB_ID;
		const idx = openTabs.indexOf(activeId);
		// active tab not in list (e.g. a non-chat route): start from an edge
		const targetIdx =
			idx === -1
				? direction === 1
					? 0
					: openTabs.length - 1
				: (idx + direction + openTabs.length) % openTabs.length;

		void tabsStore.activate(openTabs[targetIdx]);
	}

	function navigateToConversation(direction: -1 | 1) {
		const allConvs = conversationsStore.conversations;

		if (allConvs.length === 0) return;

		const currentId = page.params.id;

		if (!currentId) {
			goto(RouterService.chat(allConvs[direction === 1 ? 0 : allConvs.length - 1].id));

			return;
		}

		const idx = allConvs.findIndex((c) => c.id === currentId);

		if (idx === -1) return;

		const targetIdx = idx + direction;

		if (targetIdx >= 0 && targetIdx < allConvs.length) {
			goto(RouterService.chat(allConvs[targetIdx].id));
		} else {
			conversationsStore.openNewChat();
		}
	}

	// the phone's menu key: opening the sidebar lands with a haptic tap, as a native drawer does
	function toggleSidebar() {
		if (!uiStore.isSidebarExpanded) hapticTap();

		uiStore.isSidebarExpanded = !uiStore.isSidebarExpanded;
	}

	const sidebarReveal = useSidebarReveal();

	const isRevealed = $derived(uiStore.isSidebarExpanded || sidebarReveal.dragOffset !== null);

	// phone only: the page slides aside by the sidebar's width, or follows the finger mid-drag
	const revealTransform = $derived.by(() => {
		if (!deviceStore.isMobile) return undefined;

		if (sidebarReveal.dragOffset !== null)
			return `translate3d(${sidebarReveal.dragOffset}px, 0, 0)`;

		return uiStore.isSidebarExpanded ? 'translateX(var(--sidebar-reveal))' : undefined;
	});

	// the models page returns to wherever it was reached from, by any kind of navigation
	afterNavigate(({ shallow, type }) => {
		// clearing deep-link params is a shallow goto, not a visit to another page
		if (shallow && type === 'goto') return;

		uiStore.rememberModelsReturnRoute();
	});

	// Global drag-and-drop import (works on any route)
	const dropImport = useDropImport();

	// Global keyboard shortcuts
	const { handleKeydown } = useKeyboardShortcuts({
		editActiveConversation: () => chatSidebar?.editActiveConversation?.(),
		navigateToNextConversation: () => navigateToConversation(1),
		navigateToNextTab: () => navigateToTab(1),
		navigateToPrevConversation: () => navigateToConversation(-1),
		navigateToPrevTab: () => navigateToTab(-1)
	});

	function checkApiKey() {
		const apiKey = settingsStore.config.apiKey;

		// Without a stored key there is nothing to re-validate here; the keyless
		// 401 case is handled by validateApiKey() at navigation time, and the
		// reload below must never fire in a keyless loop.
		if (!apiKey || apiKey.trim() === '') {
			return;
		}

		untrack(() => {
			if (
				(page.route.id === ROUTES.START ||
					page.route.id === ROUTES.CHAT ||
					page.route.id === ROUTES.MODELS) &&
				page.status !== HTTP_STATUS.UNAUTHORIZED &&
				page.status !== HTTP_STATUS.FORBIDDEN
			) {
				const headers: Record<string, string> = {
					[HEADERS.CONTENT_TYPE]: MimeTypeApplication.JSON,
					[HEADERS.AUTHORIZATION]: `${HEADERS.BEARER}${apiKey.trim()}`
				};

				fetch(serverUrl('/props'), { headers })
					.then((response) => {
						if (
							response.status === HTTP_STATUS.UNAUTHORIZED ||
							response.status === HTTP_STATUS.FORBIDDEN
						) {
							window.location.reload();
						}
					})
					.catch((e) => {
						console.error('Error checking API key:', e);
					});
			}
		});
	}

	onMount(() => {
		updateFavicon();

		startHuggingFace();

		// snapshot of every backend running stream on first load, populates the sidebar spinners
		// so the user sees each conv that has a live inference, even ones not opened yet
		void chatStore.syncRemoteRunningStreams();
	});

	// refresh that snapshot when the tab returns to the foreground, a stream may have advanced
	// or ended while it was hidden. snapshot only, no polling
	function handleVisibilityChange() {
		if (document.visibilityState !== 'visible') return;

		void chatStore.syncRemoteRunningStreams();
	}

	$effect(() => {
		void deviceStore.systemTheme.isDark;

		updateFavicon();
	});

	// a desktop install colors its title bar from theme-color: keep one in step with the page background
	$effect(() => {
		if (!deviceStore.isDesktopWebApp) return;

		void mode.current;

		let meta = document.head.querySelector<HTMLMetaElement>(DESKTOP_APP_THEME_COLOR_SELECTOR);

		if (!meta) {
			meta = document.createElement('meta');
			meta.name = 'theme-color';
			meta.dataset.desktopApp = '';
			document.head.prepend(meta);
		}

		const themeColor = meta;

		// read once the theme class is on the page
		requestAnimationFrame(() => {
			themeColor.content = toRgb(getComputedStyle(document.body).backgroundColor);
		});
	});

	// an installed app replaces history on link clicks too, see #lib/utils/navigation.ts
	$effect(() => {
		void deviceStore.isStandalone;

		syncLinkHistoryMode();
	});

	// Initialize server properties on app load (run once)
	$effect(() => {
		// Only fetch if we don't already have props
		if (!serverStore.props) {
			untrack(() => {
				serverStore.fetch();
			});
		}
	});

	// Sync settings when server props are loaded
	$effect(() => {
		const serverProps = serverStore.props;

		if (serverProps) {
			untrack(() => {
				settingsStore.syncWithServerDefaults();
			});
		}
	});

	// Inject custom CSS at runtime through an attachment on the head style node, which reruns when
	// the setting changes; textContent keeps the value as text, never parsed as HTML
	function customCss(node: HTMLStyleElement) {
		node.textContent = (settingsStore.config.customCss as string | undefined) ?? '';
	}

	// Fetch router models when in router mode (for status and modalities)
	// Wait for models to be loaded first, run only once
	let routerModelsFetched = false;

	$effect(() => {
		const isRouter = serverStore.isRouterMode;
		const modelsCount = modelsStore.models.length;

		// Only fetch router models once when we have models loaded and in router mode
		if (isRouter && modelsCount > 0 && !routerModelsFetched) {
			routerModelsFetched = true;

			untrack(() => {
				modelsStore.fetchRouterModels();
			});
		}
	});

	// Live model status and load progress via the /models/sse feed (router mode)
	$effect(() => {
		if (!browser) return;

		if (!serverStore.isRouterMode) return;

		untrack(() => {
			modelsStore.status.subscribe();
		});

		return () => {
			modelsStore.status.unsubscribe();
		};
	});

	// Background MCP server health checks on app load.
	// Health-check every configured server with a URL - including disabled ones -
	// so the MCP servers dialog can display health metadata for servers that are
	// currently turned off. Disabled servers never get promoted to active
	// connections (see runHealthCheck), so their tools/prompts/resources stay
	// out of the chat-side stores.
	// Only IDLE servers are checked; already-resolved (SUCCESS / ERROR) servers
	// keep their existing state, so adding or removing a server does not flash
	// every other card back through skeleton state.
	$effect(() => {
		if (!browser) return;

		// Enable MCP off: no server is checked or connected, open connections close
		if (!mcpStore.isFeatureEnabled) {
			untrack(() => void mcpStore.shutdown());

			return;
		}

		const mcpServers = mcpStore.getServers();
		const serversWithUrls = mcpServers.filter((s) => s.url.trim());

		if (serversWithUrls.length > 0) {
			untrack(() => {
				// Run health checks in background (don't await)
				mcpStore.runHealthChecksForServers(serversWithUrls, true).catch((error) => {
					console.warn('[layout] MCP health checks failed:', error);
				});
			});
		}
	});

	// Monitor API key changes and redirect to error page if removed or changed when required
	$effect(() => {
		checkApiKey();
	});
</script>

<svelte:head>
	{#if settingsStore.config.customCss}
		<style {@attach customCss}></style>
	{/if}

	<PwaMetaTags />
</svelte:head>

<svelte:window bind:innerHeight bind:innerWidth onkeydown={handleKeydown} />
<svelte:document
	ondragenter={dropImport.dragHandlers.dragenter}
	ondragleave={dropImport.dragHandlers.dragleave}
	ondragover={dropImport.dragHandlers.dragover}
	ondrop={dropImport.dragHandlers.drop}
	onvisibilitychange={handleVisibilityChange}
/>

<!-- first in the page: drag regions apply in page order, so later no-drag ones cut out of it -->
{#if deviceStore.isWindowControlsOverlay}
	<div aria-hidden="true" class="titlebar-drag-region z-20 bg-background"></div>
{/if}

<Tooltip.Provider delayDuration={TOOLTIP_DELAY_DURATION}>
	<!-- clip, not hide: the page slid aside for the phone sidebar must not widen the document,
		 or iOS pans it sideways and leaves it stuck there -->
	<div class="flex flex-col overflow-x-clip md:flex-row">
		<SidebarNavigation />

		<!-- min-w-0 lets the chat column shrink below its content width, so wide
		     code blocks and tables scroll inside their own containers instead of
		     stretching the page into a horizontal scrollbar -->
		<!-- svelte-ignore a11y_no_static_element_interactions -->
		<div
			style:transform={revealTransform}
			class={[
				// clear of the title bar strip when the page runs under the title bar
				'min-w-0 flex-1 md:pt-(--titlebar-area-height)',
				deviceStore.isMobile && 'relative z-10 bg-background',
				// the installed iOS app sizes the locked, slid page to the screen less its status bar,
				// so it reaches down by that much more; locked, it cannot scroll by it
				deviceStore.isMobile &&
					(sidebarReveal.isRevealed ? 'min-h-[calc(100dvh+var(--safe-area-top))]' : 'min-h-dvh'),
				deviceStore.isMobile &&
					sidebarReveal.dragOffset === null &&
					'transition-transform duration-300 ease-sheet',
				// slid aside: nothing inside scrolls or takes a tap, which lands on the page itself and
				// closes the sidebar; forced on every descendant, as the fixed bars opt back into events
				sidebarReveal.isRevealed && 'touch-none [&_*]:pointer-events-none!'
			]}
			onclickcapture={sidebarReveal.handleClickCapture}
			onpointercancel={sidebarReveal.handlePointerUp}
			onpointerdown={sidebarReveal.handlePointerDown}
			onpointermove={sidebarReveal.handlePointerMove}
			onpointerup={sidebarReveal.handlePointerUp}
			ontransitionend={sidebarReveal.handleTransitionEnd}
		>
			<!-- the installed app's status bar sits over the page: what scrolls under it fades out;
			     the expanded chat form keeps clear of the bar itself -->
			{#if deviceStore.isMobile && !uiStore.isComposerExpanded}
				<div
					transition:fade={{ duration: CHAT_FORM_CHROME_FADE_MS }}
					aria-hidden="true"
					class="status-bar-fade sidebar-reveal-pin-top pointer-events-none fixed inset-x-0 top-0 z-20"
				></div>

				{#if deviceStore.isIOSSafari}
					<div
						aria-hidden="true"
						class="status-bar-edge sidebar-reveal-pin-top fixed inset-x-0 top-0 z-20"
					></div>

					<!-- under the chat form, which keeps its taps where the two overlap -->
					<div
						aria-hidden="true"
						class="screen-bottom-edge sidebar-reveal-pin-bottom fixed inset-x-0 bottom-0 z-6"
					></div>
				{/if}

				<!-- over the content, under the chat form (see its wrapper in ChatScreen) -->
				<div
					aria-hidden="true"
					class="screen-bottom-fade sidebar-reveal-pin-bottom pointer-events-none fixed inset-x-0 bottom-0 z-5"
				></div>
			{/if}

			<!-- the phone sidebar sits under the page, so its toggle rides on the page; it steps
			     aside while the expanded chat form covers the screen -->
			{#if deviceStore.isMobile && page.route.id !== ROUTES.SEARCH && !uiStore.isComposerExpanded}
				<div transition:fade={{ duration: CHAT_FORM_CHROME_FADE_MS }}>
					<GlassKey
						class="sidebar-reveal-pin-top fixed top-(--corner-control-top) left-4 z-30"
						icon={MenuIcon}
						label={uiStore.isSidebarExpanded ? 'Collapse navigation' : 'Expand navigation'}
						onclick={toggleSidebar}
					/>
				</div>
			{/if}

			{@render children?.()}
		</div>

		<!-- frames the slid page as a rounded card; its corners are masked in the sidebar tint -->
		{#if deviceStore.isMobile}
			<!-- a soft shadow cast on the sidebar beside the slid page, so the two read apart. It lies
			     above the frame below: the frame paints a band of the sidebar's tint around the page
			     to round its corners, which would cut the shadow's inner part off at a hard edge. An
			     outer shadow paints only outside its own rounded shape, so the page stays clear -->
			<div
				style:transform={revealTransform}
				aria-hidden="true"
				class={[
					'pointer-events-none fixed inset-0 z-25 rounded-[2.5rem]',
					'shadow-[-0.5rem_0_2rem_-0.25rem_rgb(0_0_0/0.12)] dark:shadow-[-0.5rem_0_2rem_-0.25rem_rgb(0_0_0/0.45)]',
					sidebarReveal.dragOffset === null &&
						'transition-[transform,opacity] duration-300 ease-sheet',
					isRevealed
						? 'opacity-100'
						: 'opacity-0 [transition-delay:0ms,150ms] [transition-duration:300ms,150ms]'
				]}
			></div>

			<div
				style:transform={revealTransform}
				aria-hidden="true"
				class={[
					'pointer-events-none fixed inset-0 z-20 overflow-hidden',
					sidebarReveal.dragOffset === null &&
						'transition-[transform,opacity] duration-300 ease-sheet',
					// on close the corners hold until the page is nearly home, then fade
					isRevealed
						? 'opacity-100'
						: 'opacity-0 [transition-delay:0ms,150ms] [transition-duration:300ms,150ms]'
				]}
			>
				<div
					class="absolute inset-0 rounded-[2.5rem] shadow-[0_0_0_2.5rem_var(--sidebar-reveal-bg)] {BOX_BORDER}"
				></div>
			</div>
		{/if}
	</div>

	<ModeWatcher />

	<Toaster closeButton richColors theme={mode.current} />

	{#if dropImport.isDragOver}
		<DropImportOverlay />
	{/if}

	<DialogConversationSelection
		bind:open={dropImport.ui.showSelection}
		conversations={dropImport.ui.availableConversations}
		messageCountMap={dropImport.ui.selectionMessageCountMap}
		mode="import"
		onCancel={dropImport.cancelSelection}
		onConfirm={dropImport.handleSelectionConfirm}
	/>

	<DialogSettingsImportPreview
		bind:open={dropImport.ui.showSettingsPreview}
		diff={dropImport.ui.settingsDiff}
		onCancel={dropImport.cancelSettingsImport}
		onConfirm={dropImport.confirmSettingsImport}
	/>

	<DialogImportConversationPreview
		bind:open={dropImport.ui.showPreview}
		messages={dropImport.ui.previewData?.messages}
		onCancel={dropImport.cancelPreview}
		onConfirm={dropImport.confirmImportSingle}
	/>

	<DialogConfirmation
		bind:open={dropImport.ui.showOpenImported}
		cancelText="Not now"
		confirmText="Open"
		description={dropImport.ui.openImported?.alreadyInLibrary
			? `"${dropImport.ui.openImported.conv.name}" was already in your library. Open it now?`
			: `"${dropImport.ui.openImported?.conv.name ?? ''}" is now in your library. Open it now?`}
		onCancel={dropImport.cancelOpenImported}
		onConfirm={dropImport.confirmOpenImported}
		title={dropImport.ui.openImported?.alreadyInLibrary
			? 'Already in your library'
			: 'Conversation imported'}
	/>

	<DialogImportConversationsResult
		bind:open={dropImport.ui.showOpenBulk}
		conversations={dropImport.ui.importedConversations}
		messageCountMap={dropImport.ui.bulkMessageCountMap}
		onClose={dropImport.cancelBulk}
		onOpen={dropImport.openConversation}
	/>

	<DialogConfirmToolChange />

	<!-- a debug tool, kept with the tests and loaded on demand, so it stays out of the production bundle -->
	{#if import.meta.env.DEV && import.meta.env.VITE_DEBUG}
		{#await import('../../tests/debug/ViewportProbe.svelte') then { default: ViewportProbe }}
			<ViewportProbe />
		{/await}
	{/if}
</Tooltip.Provider>

<!-- PWA update prompt + version -->
<div class="fixed right-4 bottom-4 z-9999 flex flex-col items-end gap-1">
	{#if showBuildVersion && versionStore.build}
		<span class="text-caption-sm tabular-nums text-muted-foreground">{versionStore.build}</span>
	{/if}

	<PwaRefreshAlert needRefresh={pwa.needRefresh} updateServiceWorker={pwa.updateServiceWorker} />
</div>
