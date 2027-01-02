<script lang="ts">
	import { cn, type WithElementRef } from '../utils';
	import type { HTMLAttributes } from 'svelte/elements';

	let {
		children,
		class: className,
		ref = $bindable(null),
		...restProps
	}: WithElementRef<HTMLAttributes<HTMLDivElement>> = $props();
</script>

<!-- the part of a `panel` dialog that scrolls, under its `bar` header, which stays put -->
<div
	bind:this={ref}
	class={cn('min-h-0 flex-1 overflow-y-auto p-4', className)}
	data-slot="dialog-body"
	{...restProps}
>
	{@render children?.()}
</div>
