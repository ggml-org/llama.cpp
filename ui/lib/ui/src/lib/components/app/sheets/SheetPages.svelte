<!--
	The body of a sheet with pages: it shows the page on top of a `useSheetPages` stack and fades from
	one page to the next as they are pushed and popped. Each page scrolls on its own, so the page
	coming in can be scrolled into place while the one leaving still shows, without a jump.
-->
<script generics="P" lang="ts">
	import type { Snippet } from 'svelte';
	import { cn } from '../../ui/utils';
	import type { SheetPagesState } from './sheet-pages.svelte';

	interface Props {
		children: Snippet;
		/** Classes of each page: its padding and the gap between its groups. */
		class?: string;
		/** Keep the first page's height as the floor of the pages pushed over it, so a short sheet does not jump. */
		keepFirstPageHeight?: boolean;
		/** Identifies the page shown; a change of it slides to the new page. */
		pageKey: string;
		pages: SheetPagesState<P>;
		/** The page shown, which scrolls: to read or set its scroll position. */
		ref?: HTMLDivElement | null;
		scrollClass?: string;
	}

	let {
		children,
		class: className,
		keepFirstPageHeight = false,
		pageKey,
		pages,
		ref = $bindable(null),
		scrollClass
	}: Props = $props();

	let firstPageHeight = $state(0);

	let minHeight = $derived(
		keepFirstPageHeight && pages.canGoBack && firstPageHeight ? `${firstPageHeight}px` : undefined
	);

	function change(node: Element, params: { incoming: boolean }) {
		return pages.transition(node, params);
	}

	// the ref follows the page coming in, and is not cleared when the one leaving goes
	function showPage(node: HTMLDivElement) {
		ref = node;
	}
</script>

<div
	style:min-height={minHeight}
	class="grid min-h-0 flex-1 grid-cols-[minmax(0,1fr)] grid-rows-[minmax(0,1fr)] overflow-hidden"
>
	{#key pageKey}
		<div
			{@attach showPage}
			in:change={{ incoming: true }}
			out:change={{ incoming: false }}
			class={cn(
				'col-start-1 row-start-1 min-h-0 overflow-x-hidden overflow-y-auto overscroll-contain',
				scrollClass
			)}
		>
			<div
				bind:clientHeight={
					() => firstPageHeight,
					(height) => {
						if (!pages.canGoBack && height) firstPageHeight = height;
					}
				}
				class={cn('flex min-w-0 flex-col', className)}
			>
				{@render children()}
			</div>
		</div>
	{/key}
</div>
