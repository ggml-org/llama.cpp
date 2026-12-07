<script lang="ts">
	import { SETTINGS_KEYS } from '#lib/constants/index.ts';
	import { type ExtensionRegistry, extensions } from '#lib/extensions/index.ts';
	import { settingsStore } from '#lib/stores/index.ts';

	interface Props {
		/** Enable MCP as the settings show it, before it is saved; the saved setting by default. */
		enabled?: boolean;
		/** The registry whose pages are listed. The app's own by default; stories and tests pass another. */
		registry?: ExtensionRegistry;
	}

	let { enabled, registry = extensions }: Props = $props();

	// what extensions manage from Settings, e.g. the MCP servers: an empty state until something is added
	const pages = $derived(registry.contributions('settingsActions'));
</script>

<div class="flex h-full flex-col gap-6">
	{#if !(enabled ?? settingsStore.config[SETTINGS_KEYS.ENABLE_MCP])}
		<p class="text-body-sm text-muted-foreground">
			MCP is off. Turn on Enable MCP in General to add and use MCP servers.
		</p>
	{:else}
		{#each pages as action (action.id)}
			<section class="flex flex-1 flex-col" data-slot="settings-action-page">
				<action.page />
			</section>
		{/each}
	{/if}
</div>
