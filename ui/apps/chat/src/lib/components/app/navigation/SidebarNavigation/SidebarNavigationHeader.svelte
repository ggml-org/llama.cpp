<script lang="ts">
	import { PanelLeftClose, PanelLeftOpen, Search } from '@lucide/svelte';
	import { ActionIcon, Logo } from '#lib/components/app/index.ts';
	import {
		KEY_GAP_REACH_CLASS,
		KEY_HOVER_FILL_CLASS,
		ROUTES,
		SIDEBAR_ROW_HOVER_FORCED_CLASS
	} from '#lib/constants/index.ts';
	import { TooltipSide } from '#lib/enums/index.ts';
	import { uiStore } from '#lib/stores/index.ts';
	import { resolve } from '$app/paths';

	interface Props {
		/** On desktop the logo toggles the sidebar; on a phone it leads to the start page. */
		isLogoToggle: boolean;
		isOnMobile: boolean;
		onSearch: () => void;
		onToggle: () => void;
	}

	let { isLogoToggle, isOnMobile, onSearch, onToggle }: Props = $props();

	// the logo mark is drawn a size down; the toggle's icon takes the size of the icons under it
	const LOGO_SIZE_CLASS = 'size-4.5 md:size-3.5';
	const TOGGLE_ICON_SIZE_CLASS = 'size-4.5 md:size-icon-md';

	let logoHovered = $state(false);
	let showsToggleIcon = $derived(isLogoToggle && logoHovered);
</script>

<div class="px-2 md:px-(--sidebar-key-inset) flex items-center justify-between">
	<div
		class="relative"
		onmouseenter={() => (logoHovered = true)}
		onmouseleave={() => (logoHovered = false)}
		role="presentation"
	>
		<!-- desktop: the logo alone marks the toggle, with no fill at rest; on hover it fills like the rows under it in the open sidebar, and like the rail's keys in the collapsed one. A phone has no hover, so its key keeps the fill -->
		<ActionIcon
			ariaLabel={!uiStore.isSidebarExpanded
				? 'Expand navigation'
				: isLogoToggle
					? 'Collapse navigation'
					: 'Go to start'}
			class="pointer-events-auto size-10 rounded-full! transition-[scale] md:size-9 {KEY_GAP_REACH_CLASS} {isOnMobile
				? 'matte-key bg-card! hover:bg-card! dark:bg-muted-foreground/15! dark:hover:bg-muted-foreground/15!'
				: uiStore.isSidebarExpanded
					? SIDEBAR_ROW_HOVER_FORCED_CLASS
					: KEY_HOVER_FILL_CLASS}"
			href={uiStore.isSidebarExpanded && !isLogoToggle ? resolve(ROUTES.START) : undefined}
			icon={showsToggleIcon ? (uiStore.isSidebarExpanded ? PanelLeftClose : PanelLeftOpen) : Logo}
			iconSize={showsToggleIcon ? TOGGLE_ICON_SIZE_CLASS : LOGO_SIZE_CLASS}
			onclick={!uiStore.isSidebarExpanded || isLogoToggle ? onToggle : undefined}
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
			onclick={onSearch}
			size="lg"
		/>
	{/if}
</div>
