<script lang="ts">
	import {
		SIDEBAR_DRAG_HIGHLIGHT_CLASS,
		SIDEBAR_SECTION_HOVER_CLASS,
		SIDEBAR_SECTION_RADIUS_CLASS,
		SIDEBAR_SECTION_TINT_CLASS
	} from '#lib/constants/index.ts';
	import { sidebarDragStore } from '#lib/stores/index.ts';
	import type { Snippet } from 'svelte';
	import type { ClassValue } from 'svelte/elements';

	interface Props {
		class?: ClassValue;
		/** Receives the id of the conversation dropped on the zone. */
		onDrop: (convId: string) => Promise<void> | void;
		/** The section this zone is. */
		sectionId: string;
		/** Whether the chat is in this section already; dropping it here would change nothing. */
		holds: (convId: string) => boolean;
		/** Keeps the section tinted while its menu is open, which takes the pointer off its heading. */
		highlighted?: boolean;
		/** Keeps the section's surface at all times, as Pinned does: the tint the others take under the pointer. */
		tinted?: boolean;
		heading: Snippet;
		children: Snippet;
	}

	let {
		children,
		class: className,
		heading,
		highlighted = false,
		holds,
		onDrop,
		sectionId,
		tinted = false
	}: Props = $props();

	$effect(() => sidebarDragStore.registerZone(sectionId, { holds, onDrop }));

	let isOver = $derived(sidebarDragStore.targetSectionId === sectionId);
	// the section being moved follows the pointer, marked like a section a chat is dragged over
	let isLifted = $derived(sidebarDragStore.sectionId === sectionId);
	let isDragging = $derived(
		sidebarDragStore.convId !== null ||
			sidebarDragStore.sectionId !== null ||
			sidebarDragStore.settling
	);
</script>

<div
	class={[
		// a sliver of padding around its rows, with corners that follow theirs
		SIDEBAR_SECTION_RADIUS_CLASS,
		'md:p-(--sidebar-section-padding)',
		className,
		// a drag's highlight eases; the tint under a pointed-at heading follows the pointer at once
		isDragging
			? 'transition-[background-color,box-shadow] duration-200 ease-out motion-reduce:transition-none'
			: [SIDEBAR_SECTION_HOVER_CLASS, highlighted && SIDEBAR_SECTION_TINT_CLASS],
		tinted && SIDEBAR_SECTION_TINT_CLASS,
		(isOver || isLifted) && SIDEBAR_DRAG_HIGHLIGHT_CLASS
	]}
	data-sidebar-section={sectionId}
>
	{@render heading()}

	{@render children()}
</div>
