<script lang="ts">
	import { ToolSource } from '#lib/enums/index.ts';
	import { type ExtensionRegistry, extensions } from '#lib/extensions/index.ts';
	import { toolsStore } from '#lib/stores/index.ts';
	import type { Snippet } from 'svelte';

	interface Props {
		/** Enable MCP as the settings show it, before it is saved; the saved setting by default. */
		enabled?: boolean;
		/** The registry whose pages are listed. The app's own by default; stories and tests pass another. */
		registry?: ExtensionRegistry;
		/** The host's heading, handed to each page to draw at the top of its content. */
		title?: Snippet;
	}

	let { enabled, registry = extensions, title }: Props = $props();

	// what extensions manage from Settings, e.g. the MCP servers: an empty state until something is added
	const pages = $derived(registry.contributions('settingsActions'));
	const isOff = $derived(!(enabled ?? toolsStore.isSourceEnabled(ToolSource.MCP)));
</script>

<div class="flex h-full flex-col gap-6">
	{#if isOff}
		<p class="text-body-sm text-muted-foreground">
			MCP is off. Turn on Enable MCP in General to add and use MCP servers.
		</p>
	{:else}
		{#each pages as action (action.id)}
			<section class="flex flex-1 flex-col" data-slot="settings-action-page">
				<action.page {title} />
			</section>
		{/each}
	{/if}
</div>
