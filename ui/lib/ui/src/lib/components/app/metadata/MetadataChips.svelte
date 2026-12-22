<script lang="ts">
	import { cn } from '../../ui/utils.js';
	import type { Snippet } from 'svelte';

	interface Props {
		children: Snippet;
		class?: string;
	}

	let { children, class: className }: Props = $props();
</script>

<!-- a wrapping row of metadata chips, and any small action that sits among them, spaced so
     each chip reads as its own pair -->
<div class={cn('flex flex-wrap items-center gap-2.5', className)} data-slot="metadata-chips">
	{@render children()}
</div>
