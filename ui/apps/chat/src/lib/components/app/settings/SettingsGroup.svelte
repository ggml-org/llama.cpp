<script lang="ts">
	import type { Snippet } from 'svelte';

	interface Props {
		title?: string;
		/** Heads something that cannot be undone, in the danger colour. */
		destructive?: boolean;
		children: Snippet;
	}

	let { children, destructive = false, title }: Props = $props();
</script>

<div>
	{#if title}
		<h4 class={['mb-3 text-body', destructive ? 'text-destructive' : 'text-muted-foreground']}>
			{title}
		</h4>
	{/if}

	<div class="space-y-5">
		{@render children()}
	</div>
</div>
