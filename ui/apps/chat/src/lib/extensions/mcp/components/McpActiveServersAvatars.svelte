<script lang="ts">
	import * as Tooltip from '@ggml-org/llama-ui/ui/tooltip';
	import { McpLogo } from '#lib/components/app/misc/index.ts';
	import { ICON_CLASS_DEFAULT } from '#lib/constants/index.ts';
	import { ToolSource } from '#lib/enums/index.ts';
	import { MAX_DISPLAYED_MCP_AVATARS } from '#lib/extensions/mcp/constants/index.ts';
	import { HealthCheckStatus } from '#lib/extensions/mcp/enums.ts';
	import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
	import { conversationsStore } from '#lib/stores/index.ts';

	interface Props {
		class?: string;
		onclick?: () => void;
	}

	let { class: className = '', onclick }: Props = $props();

	let mcpServers = $derived(mcpStore.getServers().filter((s) => s.enabled));
	// respect the active conversation's tool policy, not just global enablement
	let enabledMcpServersForChat = $derived(
		mcpServers.filter(
			(s) =>
				s.url.trim() &&
				conversationsStore.preferences.isCategoryEnabled(ToolSource.MCP) &&
				conversationsStore.preferences.isServerToolsEnabled(s.id)
		)
	);
	let healthyEnabledMcpServers = $derived(
		enabledMcpServersForChat.filter((s) => {
			const healthState = mcpStore.getHealthCheckState(s.id);

			return healthState.status !== HealthCheckStatus.ERROR;
		})
	);
	let hasEnabledMcpServers = $derived(enabledMcpServersForChat.length > 0);
	let extraServersCount = $derived(
		Math.max(0, healthyEnabledMcpServers.length - MAX_DISPLAYED_MCP_AVATARS)
	);
	let mcpFavicons = $derived(
		healthyEnabledMcpServers
			.slice(0, MAX_DISPLAYED_MCP_AVATARS)
			.map((s) => ({
				id: s.id,
				name: mcpStore.getServerDisplayName(s.id),
				url: mcpStore.getServerFavicon(s.id)
			}))
			.filter((f) => f.url !== null)
	);
</script>

{#if !hasEnabledMcpServers}
	<button
		class={[
			'inline-flex cursor-pointer items-center gap-0.75 opacity-70 transition-opacity hover:opacity-100',
			className,
			'opacity-50 hover:opacity-100'
		]}
		{onclick}
	>
		<Tooltip.Root>
			<Tooltip.Trigger>
				<McpLogo class={ICON_CLASS_DEFAULT} />
			</Tooltip.Trigger>

			<Tooltip.Content>
				<p>MCP Servers</p>
			</Tooltip.Content>
		</Tooltip.Root>
	</button>
{:else if mcpFavicons.length > 0}
	<button class={['inline-flex items-center gap-0.75', className]} {onclick}>
		<div class="flex -space-x-1">
			{#each mcpFavicons as favicon (favicon.id)}
				<Tooltip.Root>
					<Tooltip.Trigger>
						<div class="box-shadow-lg overflow-hidden rounded-full bg-muted ring-1 ring-muted">
							<img
								alt=""
								class={ICON_CLASS_DEFAULT}
								onerror={(e) => {
									(e.currentTarget as HTMLImageElement).style.display = 'none';
								}}
								src={favicon.url}
							/>
						</div>
					</Tooltip.Trigger>

					<Tooltip.Content>
						<p>{favicon.name}</p>
					</Tooltip.Content>
				</Tooltip.Root>
			{/each}
		</div>

		{#if extraServersCount > 0}
			<span class="text-caption text-muted-foreground">+{extraServersCount}</span>
		{/if}
	</button>
{/if}
