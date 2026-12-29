<script lang="ts">
	import * as Card from '@ggml-org/llama-ui/ui/card';
	import type { RecommendedMCPServer } from '#lib/extensions/mcp/types.ts';
	import { mode } from 'mode-watcher';

	interface Props {
		server: RecommendedMCPServer;
		onClick?: () => void;
		selected?: boolean;
		dimmed?: boolean;
	}

	let { dimmed = false, onClick, selected = false, server }: Props = $props();

	let activeIconUrl = $derived.by(() => {
		const isDark = mode.current === 'dark';

		if (isDark && server.iconUrlDark) return server.iconUrlDark;

		if (!isDark && server.iconUrlLight) return server.iconUrlLight;

		return server.iconUrl;
	});
</script>

<Card.Root
	class={`relative gap-3! select-none bg-muted/30 p-4 transition-all ${onClick ? 'cursor-pointer hover:bg-muted/50 hover:opacity-100' : ''} ${selected ? 'bg-muted/30 ring-1 ring-primary/40' : ''} ${dimmed ? 'opacity-50' : ''}`}
	onclick={onClick}
>
	<div class="flex min-w-0 items-center gap-2">
		{#if activeIconUrl}
			<img
				alt=""
				class="size-5 shrink-0 rounded"
				decoding="async"
				loading="lazy"
				src={activeIconUrl}
			/>
		{/if}

		<h4 class="min-w-0 flex-1 truncate font-medium">{server.name}</h4>
	</div>

	<p class="text-caption text-muted-foreground">{server.description}</p>
</Card.Root>
