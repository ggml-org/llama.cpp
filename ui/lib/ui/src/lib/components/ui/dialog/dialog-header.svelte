<script lang="ts" module>
	export type DialogHeaderVariant = 'default' | 'bar';
</script>

<script lang="ts">
	import XIcon from '@lucide/svelte/icons/x';
	import { cn, type WithElementRef } from '../utils';
	import { DIALOG_DIVIDER_CLASS, PANEL_CLOSE_MOBILE_CLASS } from '../../../constants';
	import { Dialog as DialogPrimitive } from 'bits-ui';
	import type { HTMLAttributes } from 'svelte/elements';

	let {
		children,
		class: className,
		ref = $bindable(null),
		showCloseButton = true,
		variant = 'default',
		...restProps
	}: WithElementRef<HTMLAttributes<HTMLDivElement>> & {
		showCloseButton?: boolean;
		/** `bar`: a title bar flush with a `panel` dialog, its title, any actions and the close in
		 *  one row over a line, while the `Dialog.Body` below it scrolls. */
		variant?: DialogHeaderVariant;
	} = $props();

	const isBar = $derived(variant === 'bar');
</script>

<!--
	Header is `sticky`, so it stays at the top while the dialog body scrolls. The close
	button lives here (not in the body) so it sticks together with the title. `sticky`
	makes it the containing block, so the close can be absolutely placed at its corner.
	The bar keeps its close in the row instead, after the title and its actions.
-->
<div
	bind:this={ref}
	class={cn(
		isBar
			? [
					'flex shrink-0 flex-row items-center gap-2 border-b px-4 py-3 text-left',
					'[&_[data-slot=dialog-title]]:text-label [&_[data-slot=dialog-title]]:leading-5 [&_[data-slot=dialog-title]]:font-medium',
					DIALOG_DIVIDER_CLASS
				]
			: 'flex flex-col gap-2 text-center sm:text-left sticky top-0 z-50 bg-background md:bg-transparent',
		className
	)}
	data-slot="dialog-header"
	data-variant={variant}
	{...restProps}
>
	{@render children?.()}

	{#if showCloseButton}
		<DialogPrimitive.Close
			class={cn(
				'rounded-xs opacity-70 ring-offset-background transition-opacity hover:opacity-100 focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus:outline-hidden disabled:pointer-events-none [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*="size-"])]:size-icon-md',
				isBar
					? '-my-1 ml-auto max-md:-my-2.5 max-md:-mr-3'
					: 'absolute top-0 right-0 max-md:-top-3 max-md:-right-3',
				PANEL_CLOSE_MOBILE_CLASS
			)}
		>
			<XIcon />

			<span class="sr-only">Close</span>
		</DialogPrimitive.Close>
	{/if}
</div>
