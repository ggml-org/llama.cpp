<script lang="ts">
	import type { Snippet } from 'svelte';

	interface Props {
		title: string;
		/** A group inside a section: a quieter heading, one level below the section's. */
		sub?: boolean;
		/** Heads something that cannot be undone, in the danger colour. */
		destructive?: boolean;
		children: Snippet;
	}

	let { children, destructive = false, sub = false, title }: Props = $props();
</script>

<div>
	{#if sub}
		<h4 class={['mb-6 text-body', destructive ? 'text-destructive' : 'text-muted-foreground']}>
			{title}
		</h4>
	{:else}
		<h3 class={['mb-8 text-body font-semibold', destructive && 'text-destructive']}>{title}</h3>
	{/if}

	<div class="space-y-6">
		{@render children()}
	</div>
</div>
