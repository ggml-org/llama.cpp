<!-- A section of a server's details, on the surface the Discover model details use: a title row,
     then its rows split by hairlines. The same for a server by URL and one llama-server runs. -->
<script lang="ts">
	import type { Component, Snippet } from 'svelte';

	interface Props {
		icon: Component;
		title: string;
		hint: string;
		/** The section's rows; a section with a title row alone has none. */
		children?: Snippet;
		/** Drawn at the end of the title row, such as a switch for all of the section. */
		trailing?: Snippet;
	}

	let { children, hint, icon: Icon, title, trailing }: Props = $props();
</script>

<section class="rounded-2xl bg-muted/60 elevated-control dark:bg-muted/75">
	<header class="flex items-center gap-3 px-4 pt-3.5 pb-3">
		<div class="flex min-w-0 flex-1 flex-col gap-0.5">
			<h3 class="flex items-center gap-2 text-label">
				<Icon class="size-icon-md shrink-0 text-muted-foreground" />

				{title}
			</h3>

			<p class="text-caption text-muted-foreground">{hint}</p>
		</div>

		{@render trailing?.()}
	</header>

	{@render children?.()}
</section>
