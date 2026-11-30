<script lang="ts">
	import ChatFormCurrentWorkingDirectoryChip from './ChatFormCurrentWorkingDirectoryChip.svelte';
	import ChatFormCurrentWorkingDirectoryResultsList from './ChatFormCurrentWorkingDirectoryResultsList.svelte';
	import { SearchInput } from '@ggml-org/llama-ui/app/forms';
	import * as Drawer from '@ggml-org/llama-ui/ui/drawer';
	import * as Popover from '@ggml-org/llama-ui/ui/popover';
	import { FolderOpen, X } from '@lucide/svelte';
	import {
		CHAT_FORM_CHIP_SPLIT,
		CHAT_FORM_CHIP_TRANSITION_MS,
		CHAT_FORM_PATH_PICKER_CHIP_WIDTH_CLASS,
		CHAT_FORM_PATH_PICKER_WIDTH_CLASS,
		DEFAULT_MOBILE_BREAKPOINT,
		HOME_TILDE,
		SEARCH,
		UI_DATA_ATTRS
	} from '#lib/constants/index.ts';
	import { BuiltInTool, KeyboardKey, ToolSource } from '#lib/enums/index.ts';
	import { useDebouncedSearch } from '#lib/hooks/use-debounced-search.svelte.ts';
	import { usePickerNavigation } from '#lib/hooks/use-picker-navigation.svelte.ts';
	import { useScrollActiveRow } from '#lib/hooks/use-scroll-active-row.svelte.ts';
	import { ToolsService } from '#lib/services/tools.service.ts';
	import { conversationsStore, deviceStore, toolsStore } from '#lib/stores/index.ts';
	import type { GlobSearchChildResult } from '#lib/types/glob.js';
	import {
		abbreviateHome,
		isIMEComposing,
		runFolderSearch,
		toHomeRelativeQuery
	} from '#lib/utils/index.ts';
	import { page } from '$app/state';
	import { cubicInOut } from 'svelte/easing';

	// Microtask delay so the popover's focus scope tears down first.
	const FOCUS_DELAY_MS = 0;

	interface Props {
		class?: string;
		disabled?: boolean;
		directory?: string | null;
		/** Controlled open state; the host owns it so the chip, the + menu and the
		 * `/cwd` slash command open the picker through the same path. */
		isOpen: boolean;
		/** The path is typed on the chat input's `/cwd` line: no search field of its own, and
		 * the host forwards the input's keys through `handleKeydown`. */
		inline?: boolean;
		/** Two-way bound query, kept in sync with the text after `/cwd `. */
		query: string;
		/** Anchor at the form's top edge so the popover floats above the box. */
		customAnchor?: HTMLElement | null;
		onChange?: (directory: string | null) => void;
		/** Lets the host refocus the chat input after the popover closes. */
		onClose?: () => void;
		/** Fired when the chip is clicked so the host can open the picker. */
		onOpen?: () => void;
		/** Renders the chip trigger; off when the host anchors its own trigger. */
		showChip?: boolean;
	}

	let {
		class: className = '',
		customAnchor = null,
		directory = null,
		disabled = false,
		inline = false,
		isOpen,
		onChange,
		onClose,
		onOpen,
		query = $bindable(''),
		showChip = true
	}: Props = $props();

	// File System Access API is opt-in (Chrome / Edge / Opera): the popover
	// exposes a "Browse" button only when available.
	const pickerSupported =
		typeof window !== 'undefined' && typeof window.showDirectoryPicker === 'function';

	// When the server does not serve file_glob_search or the user disabled
	// it, the picker still opens for manual entry but explains why search is
	// unavailable instead of firing searches that would only fail. Browse is
	// hidden too: it resolves the picked folder name through the same tool.
	const fileSearchKey = $derived(toolsStore.getPermissionKey(BuiltInTool.SERVER_FILE_GLOB_SEARCH));
	// effective policy: the active conversation's tool policy, or global defaults
	const fileSearchEnabled = $derived(
		fileSearchKey !== null &&
			conversationsStore.preferences.isToolEnabled(fileSearchKey) &&
			conversationsStore.preferences.isCategoryEnabled(ToolSource.SERVER)
	);
	const searchUnavailableMessage = $derived(
		fileSearchKey === null
			? 'File search is unavailable on this server - type a full path and press Enter'
			: 'File search is disabled - type a full path and press Enter, or enable "Search files" in Settings > Tools'
	);

	let searchInputRef: HTMLInputElement | null = $state(null);
	// opened from the chip, the picker hangs from it as the model and permission menus do
	let chipRef: HTMLButtonElement | null = $state(null);

	/** The gap to the form's top edge for `/cwd`, and to the chip it opened from. */
	const INLINE_SIDE_OFFSET = 12;
	const CHIP_SIDE_OFFSET = 4;

	let queryResults = $state<string[]>([]);
	let searchError = $state<string | null>(null);
	let listContainer = $state<HTMLDivElement | null>(null);

	const nav = usePickerNavigation({
		count: () => queryResults.length,
		isOpen: () => isOpen,
		onClose: closePicker,
		onSelect: (index) => commit(queryResults[index])
	});

	let homeBase = $derived(toolsStore.serverHome);

	// Resolve home eagerly so the chip can abbreviate before the picker opens.
	$effect(() => {
		if (typeof window === 'undefined') return;

		void toolsStore.resolveServerHome();
	});

	// HTML `autofocus` is unreliable on dynamically shown elements.
	$effect(() => {
		if (!isOpen || inline) return;

		setTimeout(() => searchInputRef?.focus(), FOCUS_DELAY_MS);
	});

	$effect(() => {
		if (!isOpen) return;

		const q = query.trim();

		nav.reset(-1);

		if (q && fileSearchEnabled) {
			search.run(q);
		} else {
			search.cancel();
			queryResults = [];
			searchError = null;
			nav.reset(-1);
			searchScope = homeBase ?? HOME_TILDE;
		}
	});

	useScrollActiveRow({
		dataAttr: UI_DATA_ATTRS.RESULT_INDEX,
		getContainer: () => listContainer,
		getCount: () => queryResults.length,
		getIndex: () => nav.hoveredIndex,
		getTrigger: () => nav.scrollTrigger
	});

	let searchScope = $state(HOME_TILDE);

	// An exactly-typed directory is "entered": the shared search lists its
	// children too, so path navigation does not require a trailing slash.
	const search = useDebouncedSearch({
		canRun: () => isOpen && fileSearchEnabled,
		debounceMs: SEARCH.DEBOUNCE_MS,
		getQuery: () => query.trim(),
		run: async (q, signal, isCurrent) => {
			const trimmed = q.trim();

			if (!trimmed) {
				queryResults = [];
				searchError = null;
				nav.reset(-1);
				searchScope = homeBase ?? HOME_TILDE;

				return;
			}

			// Every round of results starts with its first folder highlighted. A stale
			// search must not touch the list: the next one is already running.
			const show = (res: GlobSearchChildResult) => {
				if (!isCurrent()) return;

				searchScope = res.exactDir ?? res.args.path;
				queryResults = res.entries.map((e) => e.path).slice(0, SEARCH.MAX_RESULTS_SHOWN);
				searchError = res.error ?? null;

				if (queryResults.length > 0) {
					nav.reset(0);
					nav.bumpScroll(); // scroll the list back to the top (first item is hovered)
				} else {
					nav.reset(-1);
				}
			};

			try {
				show(await runFolderSearch(trimmed, homeBase, signal, show));
			} catch (err) {
				if (!isCurrent() || signal.aborted) return;

				queryResults = [];
				nav.reset(-1);
				searchError = err instanceof Error ? err.message : String(err);
			}
		}
	});
	// Single funnel for every local close so the host refocus always fires.
	function closePicker() {
		onClose?.();
	}

	function commit(path: string) {
		onChange?.(path);
		closePicker();
	}

	function setDirectory(value: string) {
		const trimmed = value.trim();

		if (!trimmed) return;

		onChange?.(trimmed);
	}

	// The browser picker exposes only the leaf name, so the folder is resolved
	// to a server-side path first. A folder the server cannot locate keeps the
	// previous cwd and fails visibly instead of committing a bare leaf name.
	async function browseNative() {
		if (disabled || !window.showDirectoryPicker) return;

		try {
			const handle = await window.showDirectoryPicker();
			const path = await ToolsService.resolveDirectoryPath(handle.name, homeBase);

			if (path) {
				setDirectory(path);
				closePicker();
			} else {
				// keep the previous cwd and fail visibly instead of committing a
				// bare leaf name that would resolve against the server cwd
				searchError = `Could not resolve "${handle.name}" to a server path`;
			}
		} catch (err) {
			// user cancelled - silently ignore; other errors are logged
			if (err instanceof DOMException && err.name === 'AbortError') return;

			console.error('[ChatFormCurrentWorkingDirectory] showDirectoryPicker failed:', err);
		}
	}

	function handleSubmit() {
		const value = query.trim();

		if (!value) {
			closePicker();

			return;
		}

		setDirectory(toHomeRelativeQuery(value, homeBase));
		closePicker();
	}

	/** True when the key was the picker's: the chat input then leaves it alone. */
	function handlePickerKeydown(event: KeyboardEvent): boolean {
		// a key that confirms or moves within an IME composition belongs to the text
		if (isIMEComposing(event)) return false;

		// Enter picks a suggestion, never the typed text: before the results arrive it does
		// nothing. Only without file search, where nothing is suggested, does it take the path
		// as typed
		if (event.key === KeyboardKey.ENTER && !event.shiftKey) {
			event.preventDefault();

			if (nav.hoveredIndex >= 0 && queryResults[nav.hoveredIndex]) {
				commit(queryResults[nav.hoveredIndex]);
			} else if (!fileSearchEnabled) {
				handleSubmit();
			}

			return true;
		}

		if (
			(event.key === KeyboardKey.ARROW_DOWN || event.key === KeyboardKey.ARROW_UP) &&
			queryResults.length > 0
		) {
			event.preventDefault();
			nav.move(event.key === KeyboardKey.ARROW_DOWN ? 1 : -1);

			return true;
		}

		if (inline && event.key === KeyboardKey.ESCAPE) {
			event.preventDefault();
			closePicker();

			return true;
		}

		return false;
	}

	/** The chat input's keys while the path is typed on its `/cwd` line. */
	export function handleKeydown(event: KeyboardEvent): boolean {
		if (!isOpen || !inline) return false;

		return handlePickerKeydown(event);
	}

	// Inline, the chat input is the picker's field: pressing in the form (to move the caret,
	// say) keeps the picker open
	function handleInteractOutside(event: PointerEvent) {
		const target = event.target;

		if (inline && target instanceof Node && customAnchor?.closest('form')?.contains(target)) {
			event.preventDefault();
		}
	}

	function clearDirectory(event?: MouseEvent) {
		// Stop the click from bubbling into the chip button and re-opening
		// the picker on top of the now-cleared state.
		event?.stopPropagation();
		event?.preventDefault();
		onChange?.(null);
		closePicker();
	}

	function handleDismiss(event?: MouseEvent) {
		event?.stopPropagation();
		event?.preventDefault();

		if (directory) {
			clearDirectory(event);
		}
	}

	function handleOpenChange(open: boolean) {
		if (open) {
			void toolsStore.resolveServerHome();
		} else {
			search.cancel();
			// bits-ui-initiated close (Escape on the content, outside-click) -
			// the only path that bypasses closePicker().
			onClose?.();
		}
	}

	// the chip leaves with the directory it showed, instead of emptying while it fades out
	let chipDirectory = $state<string | null>(null);

	$effect(() => {
		if (directory) chipDirectory = directory;
	});

	// A route change swaps the chip along with the whole form, which fades on its own: only a
	// directory set or cleared on the same route animates. The effect runs before the DOM
	// update that adds or removes the chip, so the transition sees the change as it starts.
	const ROUTE_SWAP_WINDOW_MS = 100;
	let routeChangedAt = -Infinity;

	const routeJustChanged = () => performance.now() - routeChangedAt < ROUTE_SWAP_WINDOW_MS;

	$effect.pre(() => {
		void page.params.id;

		routeChangedAt = performance.now();
	});

	// two steps: the box that holds the chip resizes to its full height first (the form below
	// it follows), then the chip fades in; leaving runs the same curve backwards, so it fades
	// out before the box closes
	function chipTransition(node: Element) {
		const height = node.getBoundingClientRect().height;

		return {
			css: (t: number) => {
				const resize = cubicInOut(Math.min(t / CHAT_FORM_CHIP_SPLIT, 1));
				const fade = Math.max((t - CHAT_FORM_CHIP_SPLIT) / (1 - CHAT_FORM_CHIP_SPLIT), 0);

				return `overflow: hidden; height: ${height * resize}px; opacity: ${fade};`;
			},
			delay: 0,
			duration: routeJustChanged() ? 0 : CHAT_FORM_CHIP_TRANSITION_MS
		};
	}

	// what the picker lists above the search scope: its search field, results, Browse or Clear
	const hasRowsAbove = $derived(
		!inline ||
			!fileSearchEnabled ||
			(!!query.trim() && (search.isSearching || queryResults.length > 0 || !!searchError)) ||
			pickerSupported ||
			!!directory
	);

	let innerWidth = $state(0);
	const showTooltip = $derived(innerWidth > DEFAULT_MOBILE_BREAKPOINT);
</script>

{#if showChip}
	<div transition:chipTransition class="grid">
		<button
			bind:this={chipRef}
			class={[
				'justify-self-start flex min-w-0 w-auto items-center gap-1 mt-1.5 py-1 px-2 backdrop-blur-2xl rounded-md',
				className
			]}
			{disabled}
			onclick={onOpen}
			type="button"
		>
			<ChatFormCurrentWorkingDirectoryChip
				directory={directory ?? chipDirectory}
				{disabled}
				{homeBase}
				onClear={handleDismiss}
				{showTooltip}
			/>
		</button>
	</div>
{/if}

<!-- the drawer's version is roomier: the header's inset, rows spaced for a finger and
     lined up with the search results, and text sized for a phone -->
{#snippet picker(inDrawer: boolean)}
	<!-- inline there is no search field to keep room for, only the rows below the line -->
	<div
		class={inDrawer
			? 'flex flex-col gap-1 px-4'
			: ['flex flex-col justify-between p-2', !inline && 'min-h-22']}
	>
		{#if !inline}
			<SearchInput
				bind:ref={searchInputRef}
				bind:value={query}
				class="w-full"
				onClose={closePicker}
				placeholder="Choose working directory"
			/>
		{/if}

		{#if !fileSearchEnabled}
			<div class="px-2 py-1.5 text-body-sm text-muted-foreground">{searchUnavailableMessage}</div>
		{:else if query.trim() && (search.isSearching || queryResults.length > 0 || searchError)}
			<ChatFormCurrentWorkingDirectoryResultsList
				bind:container={listContainer}
				error={searchError}
				hoveredIndex={nav.hoveredIndex}
				isSearching={search.isSearching}
				onCommit={commit}
				onHover={(index) => nav.setHover(index)}
				rawQuery={query}
				results={queryResults}
			/>
		{/if}

		{#if pickerSupported && fileSearchEnabled}
			<button
				class={[
					'flex cursor-pointer items-center outline-hidden select-none hover:bg-accent hover:text-accent-foreground',
					inDrawer
						? 'mt-1 gap-2 rounded-lg px-2 py-2.5 text-body'
						: '-mt-1 gap-2 rounded-sm px-2 py-1.5 text-body-sm'
				]}
				onclick={browseNative}
				type="button"
			>
				<FolderOpen class="size-4 shrink-0 text-muted-foreground" />

				<span>Browse</span>
			</button>
		{/if}

		{#if directory}
			<button
				class={[
					'flex cursor-pointer items-center outline-hidden select-none hover:bg-accent hover:text-accent-foreground',
					inDrawer
						? 'gap-2 rounded-lg px-2 py-2.5 text-body'
						: 'gap-2 rounded-sm px-2 py-1.5 text-body-sm'
				]}
				onclick={clearDirectory}
				type="button"
			>
				<X class="size-4 shrink-0 text-muted-foreground" />

				<span>Clear working directory</span>
			</button>
		{/if}

		<!-- where it searched, only beside results it found -->
		{#if homeBase && fileSearchEnabled && queryResults.length > 0}
			<!-- a line only under something: an inline `/cwd` with nothing typed shows the scope alone -->
			{#if hasRowsAbove}
				<div
					aria-hidden="true"
					class={['h-px', inDrawer ? 'my-1 bg-border/60' : '-mx-2 my-2 bg-border/20']}
				></div>
			{/if}

			<span
				class={['font-mono', inDrawer ? 'px-2 py-2 text-caption' : 'px-2 py-1.5 text-caption-sm']}
			>
				Searching in:

				<span class="truncate text-muted-foreground/70" title={searchScope}
					>{abbreviateHome(searchScope, homeBase)}</span
				>
			</span>
		{/if}
	</div>
{/snippet}

<!-- a phone picks in a drawer from the screen's bottom; elsewhere a popover above the form -->
{#if deviceStore.isMobile}
	<Drawer.Root onOpenChange={handleOpenChange} open={isOpen}>
		<Drawer.Content class="gap-0" onkeydown={handlePickerKeydown}>
			<Drawer.Header>
				<Drawer.Title>Working directory</Drawer.Title>

				<Drawer.Description class="sr-only"
					>Choose the directory the chat works in</Drawer.Description
				>
			</Drawer.Header>

			<div class="pb-safe-4">
				{@render picker(true)}
			</div>
		</Drawer.Content>
	</Drawer.Root>
{:else}
	<!-- `/cwd` opens nothing until a first character follows it -->
	<Popover.Root onOpenChange={handleOpenChange} open={isOpen && (!inline || !!query.trim())}>
		<Popover.Trigger
			aria-hidden="true"
			class="pointer-events-none absolute inset-0 opacity-0"
			tabindex={-1}
		>
			<span class="sr-only">Open working directory picker</span>
		</Popover.Trigger>

		<!-- inline, the focus stays in the chat input, where the path is typed: a trap would
		     pull it into the list as the + menu closes -->
		<Popover.Content
			align="start"
			class={[
				inline ? CHAT_FORM_PATH_PICKER_WIDTH_CLASS : CHAT_FORM_PATH_PICKER_CHIP_WIDTH_CLASS,
				'rounded-xl p-0'
			]}
			customAnchor={inline ? customAnchor : (chipRef ?? customAnchor)}
			onCloseAutoFocus={(event) => event.preventDefault()}
			onInteractOutside={handleInteractOutside}
			onOpenAutoFocus={(event) => event.preventDefault()}
			onkeydown={handlePickerKeydown}
			preventScroll={false}
			side="top"
			sideOffset={inline ? INLINE_SIDE_OFFSET : CHIP_SIDE_OFFSET}
			trapFocus={!inline}
		>
			{@render picker(false)}
		</Popover.Content>
	</Popover.Root>
{/if}

<svelte:window bind:innerWidth />
