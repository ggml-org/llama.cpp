<script lang="ts">
	import { cn, type WithElementRef } from '../utils.js';
	import type { HTMLAttributes } from 'svelte/elements';

	let {
		children,
		class: className,
		ref = $bindable(null),
		...restProps
	}: WithElementRef<HTMLAttributes<HTMLTableSectionElement>> = $props();
</script>

<thead
	bind:this={ref}
	class={cn('[&_tr]:border-b [&_tr]:border-divider', className)}
	data-slot="table-header"
	{...restProps}
>
	{@render children?.()}
</thead>
