<script lang="ts">
	import type { Snippet } from 'svelte';

	interface Props {
		/** What the row is about, in a word or three. */
		title: string;
		/** One line under the title: what it means for this server. */
		detail?: string;
		/** The round mark at the start: an icon, an avatar or a spinner. */
		leading: Snippet;
		/** The button at the end. */
		action?: Snippet;
	}

	let { action, detail, leading, title }: Props = $props();
</script>

<!-- a server's sign-in, as one quiet row: a round mark, what it is about, and its button -->
<div class="flex items-center gap-3 rounded-lg bg-background/60 px-3 py-2.5 dark:bg-background/40">
	<span
		class="flex size-8 shrink-0 items-center justify-center overflow-hidden rounded-full bg-muted text-muted-foreground"
	>
		{@render leading()}
	</span>

	<span class="flex min-w-0 flex-1 flex-col">
		<span class="line-clamp-2 text-label">{title}</span>

		{#if detail}
			<span class="line-clamp-2 text-caption text-muted-foreground">{detail}</span>
		{/if}
	</span>

	{#if action}
		<span class="shrink-0">{@render action()}</span>
	{/if}
</div>
