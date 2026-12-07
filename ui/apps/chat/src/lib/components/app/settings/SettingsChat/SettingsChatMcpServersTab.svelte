<script lang="ts">
	import { SettingsMcpServers } from '#lib/components/app/settings/index.ts';
	import { mcpStore } from '#lib/stores/index.ts';

	interface Props {
		/** Enable MCP as the settings show it, before it is saved; the saved setting by default. */
		enabled?: boolean;
	}

	let { enabled }: Props = $props();
</script>

<div class="flex h-full flex-col gap-6">
	{#if enabled ?? mcpStore.isFeatureEnabled}
		<section class="flex flex-1 flex-col" data-slot="settings-action-page">
			<SettingsMcpServers />
		</section>
	{:else}
		<p class="text-body-sm text-muted-foreground">
			MCP is off. Turn on Enable MCP in General to add and use MCP servers.
		</p>
	{/if}
</div>
