<script lang="ts">
	import { PanelLeft, PanelLeftClose, PanelLeftOpen } from '@lucide/svelte';
	import { ActionIcon } from '#lib/components/app/index.ts';
	import { TITLEBAR_CORNER_REACH } from '#lib/constants/index.ts';
	import { uiStore } from '#lib/stores/index.ts';

	interface Props {
		/** The sidebar, whose header shows the toggle while it is open. */
		aside: HTMLElement | null;
		/** Show only while the pointer is near, as in a macOS sidebar; else always. */
		showOnHover: boolean;
		onToggle: () => void;
	}

	let { aside, onToggle, showOnHover }: Props = $props();

	let toggleEl = $state<HTMLElement | null>(null);
	let isButtonHovered = $state(false);
	/** Set while the pointer is in the area that shows the toggle. */
	let isCornerHovered = $state(false);

	/** Where the toggle and the open sidebar end, measured on resize rather than per pointer move. */
	let corner = { bottom: 0, right: 0, sidebarRight: 0 };

	$effect(() => {
		const toggle = toggleEl;
		const sidebar = aside;

		if (!showOnHover || !toggle) return;

		const measure = () => {
			const { bottom, right } = toggle.getBoundingClientRect();

			corner = { bottom, right, sidebarRight: sidebar?.getBoundingClientRect().right ?? right };
		};
		const observer = new ResizeObserver(measure);

		observer.observe(toggle);

		if (sidebar) observer.observe(sidebar);

		window.addEventListener('resize', measure);
		measure();

		return () => {
			observer.disconnect();
			window.removeEventListener('resize', measure);
		};
	});

	/**
	 * Shows the toggle while the pointer is in the open sidebar's header, or near the window buttons
	 * while it is closed; tracked by position, since an element over the area would take its clicks.
	 */
	function trackCorner({ clientX: x, clientY: y }: PointerEvent) {
		if (!showOnHover) return;

		const { bottom, right, sidebarRight } = corner;

		isCornerHovered = uiStore.isSidebarExpanded
			? x <= sidebarRight && y <= bottom
			: x <= right + TITLEBAR_CORNER_REACH.x && y <= bottom + TITLEBAR_CORNER_REACH.y;
	}
</script>

<svelte:window onblur={() => (isCornerHovered = false)} onpointermove={trackCorner} />
<svelte:document onpointerleave={() => (isCornerHovered = false)} />

<!-- beside the window buttons, out of the drag region; shown on hover and keyboard focus -->
<div
	bind:this={toggleEl}
	class={[
		'titlebar-start titlebar-no-drag fixed z-30 flex items-center transition-opacity duration-150 has-[:focus-visible]:opacity-100',
		!showOnHover || isCornerHovered ? 'opacity-100' : 'opacity-0'
	]}
>
	<!-- hover on the button itself, not the strip's full height, swaps the icon -->
	<span
		class="flex"
		onmouseenter={() => (isButtonHovered = true)}
		onmouseleave={() => (isButtonHovered = false)}
		role="presentation"
	>
		<ActionIcon
			ariaLabel={uiStore.isSidebarExpanded ? 'Collapse navigation' : 'Expand navigation'}
			class="size-7 rounded-md text-foreground hover:bg-muted-foreground/15!"
			icon={isButtonHovered
				? uiStore.isSidebarExpanded
					? PanelLeftClose
					: PanelLeftOpen
				: PanelLeft}
			iconSize="size-4"
			onclick={onToggle}
			tooltip={uiStore.isSidebarExpanded ? 'Close Sidebar' : 'Open Sidebar'}
		/>
	</span>
</div>
