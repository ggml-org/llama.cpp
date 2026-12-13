<script lang="ts" module>
	import { tv } from '../utils';

	// a quiet button for what a form carries along (a working directory, a system message,
	// background tasks): muted text and a small icon, the text's colour on hover
	export const chipVariants = tv({
		base: 'flex w-auto min-w-0 items-center gap-1 rounded-md px-2 py-1 text-caption text-muted-foreground backdrop-blur-2xl outline-none hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/50 disabled:pointer-events-none disabled:opacity-50 [&_svg:not([class*=size-])]:size-icon-sm [&_svg]:shrink-0'
	});
</script>

<script lang="ts">
	import { cn, type WithElementRef } from '../utils';
	import type { HTMLButtonAttributes } from 'svelte/elements';

	let {
		children,
		class: className,
		ref = $bindable(null),
		type = 'button',
		...restProps
	}: WithElementRef<HTMLButtonAttributes> = $props();
</script>

<button
	bind:this={ref}
	class={cn(chipVariants(), className)}
	data-slot="chip"
	{type}
	{...restProps}
>
	{@render children?.()}
</button>
