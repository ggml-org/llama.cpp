<script lang="ts">
	import { PanelLeftClose, PanelLeftOpen, Search } from '@lucide/svelte';
	import { ActionIcon, Logo } from '#lib/components/app/index.ts';
	import { ROUTES } from '#lib/constants/index.ts';
	import { TooltipSide } from '#lib/enums/index.ts';
	import { uiStore } from '#lib/stores/index.ts';
	import { resolve } from '$app/paths';

	interface Props {
		/** On desktop the logo toggles the sidebar; on a phone it leads to the start page. */
		isLogoToggle: boolean;
		isOnMobile: boolean;
		/** The collapsed sidebar's hidden strip, which shows the logo with no fill. */
		isStripHidden: boolean;
		/** The pointer came onto the logo, to peek the collapsed sidebar. */
		onLogoEnter: () => void;
		onLogoLeave: () => void;
		onSearch: () => void;
		onToggle: () => void;
	}

	let {
		isLogoToggle,
		isOnMobile,
		isStripHidden,
		onLogoEnter,
		onLogoLeave,
		onSearch,
		onToggle
	}: Props = $props();

	let logoHovered = $state(false);
</script>

<div class="px-2 flex items-center justify-between">
	<div
		class="relative"
		onmouseenter={() => {
			logoHovered = true;
			onLogoEnter();
		}}
		onmouseleave={() => {
			logoHovered = false;
			onLogoLeave();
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
