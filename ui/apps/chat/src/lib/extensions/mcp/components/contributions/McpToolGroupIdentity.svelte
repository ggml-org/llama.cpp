<script lang="ts">
	import { SquareTerminal } from '@lucide/svelte';
	import { ICON_CLASS_DEFAULT } from '#lib/constants/index.ts';
	import { McpServerIdentity } from '#lib/extensions/mcp/components/index.ts';
	import { LLAMA_SERVER_MCP_GROUP_PREFIX } from '#lib/extensions/mcp/llama-server.ts';
	import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
	import type { ToolGroupIdentityProps } from '#lib/extensions/points/tools.ts';

	let { groupId, label }: ToolGroupIdentityProps = $props();
</script>

<!-- a server llama-server runs is a local command: a terminal for its icon -->
{#if groupId.startsWith(LLAMA_SERVER_MCP_GROUP_PREFIX)}
	<span class="flex min-w-0 items-center gap-1.5">
		<SquareTerminal class="{ICON_CLASS_DEFAULT} shrink-0 text-muted-foreground" />

		<span class="truncate">{label}</span>
	</span>
{:else}
	<McpServerIdentity
		displayName={label}
		faviconUrl={mcpStore.getServerFavicon(groupId)}
		iconClass={ICON_CLASS_DEFAULT}
		iconRounded="rounded-sm"
		showVersion={false}
	/>
{/if}
