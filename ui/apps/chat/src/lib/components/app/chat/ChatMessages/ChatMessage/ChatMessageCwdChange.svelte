<script lang="ts">
	import { Folder, FolderX } from '@lucide/svelte';
	import type { DatabaseMessage } from '#lib/types/index.ts';
	import { parseCwdMessage } from '#lib/utils/index.ts';

	interface Props {
		class?: string;
		message: DatabaseMessage;
	}

	let { class: className = '', message }: Props = $props();

	// Parse the synthetic message content in the UI so the row reuses the
	// exact same text the model saw, including any guidance suffix.
	let info = $derived(parseCwdMessage(message.content));
</script>

{#if info}
	<div class="text-muted-foreground flex items-center gap-2 py-1.5 {className}">
		{#if info.path === null}
			<FolderX class="text-muted-foreground/60 size-icon-sm shrink-0" />

			<span class="text-foreground/80 text-label">Working directory cleared</span>
		{:else}
			<Folder class="text-muted-foreground/60 mt-0.5 size-3.5 shrink-0 self-start" />

			<div class="flex min-w-0 flex-wrap items-baseline gap-x-1">
				<span class="text-foreground/80 text-label">Set working directory to</span>

				<span class="font-mono text-foreground/90 text-body-sm wrap-anywhere" title={info.path}>
					{info.display}
				</span>
			</div>
		{/if}
	</div>
{/if}
