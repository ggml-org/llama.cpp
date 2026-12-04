<!--
	The + menu's MCP servers row while Enable MCP is on, in a plain chat too: a switch per MCP
	server whose tools the chat can reach.
-->
<script lang="ts">
	import * as DropdownMenu from '@ggml-org/llama-ui/ui/dropdown-menu';
	import { Switch } from '@ggml-org/llama-ui/ui/switch';
	import { Info } from '@lucide/svelte';
	import { McpLogo } from '#lib/components/app/mcp/index.ts';
	import { ATTACHMENT_MENU_TEXT, ICON_CLASS_DEFAULT } from '#lib/constants/index.ts';
	import { useToolsPanel } from '#lib/hooks/use-tools-panel.svelte.ts';
	import { mcpStore } from '#lib/stores/index.ts';

	const toolsPanel = useToolsPanel();
	const servers = $derived(mcpStore.getServers());
	// with no row to show: none added, none switched on, or the ones on still without tools
	// (connecting, failed, or offering none)
	const emptyHint = $derived(
		servers.length === 0
			? ATTACHMENT_MENU_TEXT.NO_MCP_SERVERS
			: servers.some((server) => server.enabled)
				? ATTACHMENT_MENU_TEXT.NO_MCP_TOOLS
				: ATTACHMENT_MENU_TEXT.NO_ENABLED_MCP_SERVERS
	);
</script>

<DropdownMenu.Sub onOpenChange={(open) => open && toolsPanel.handleOpen()}>
	<DropdownMenu.SubTrigger class="flex cursor-pointer items-center gap-2">
		<McpLogo class={ICON_CLASS_DEFAULT} />

		<span>{ATTACHMENT_MENU_TEXT.MCP_SERVERS}</span>
	</DropdownMenu.SubTrigger>

	<DropdownMenu.SubContent class="max-h-80 w-60 overflow-y-auto">
		{#each toolsPanel.mcpGroups as group (group.key)}
			{@const favicon = toolsPanel.getFavicon(group)}
			<DropdownMenu.Item
				class="flex cursor-pointer items-center gap-2"
				disabled={toolsPanel.isGroupDisabled(group)}
				onSelect={(event) => {
					// the menu stays open, as a switch is flipped in place
					event.preventDefault();
					toolsPanel.toggleGroupByKey(group.key);
				}}
			>
				{#if favicon}
					<img
						alt=""
						class="{ICON_CLASS_DEFAULT} shrink-0 rounded-sm"
						onerror={(e) => {
							(e.currentTarget as HTMLImageElement).style.display = 'none';
						}}
						src={favicon}
					/>
				{:else}
					<McpLogo class="{ICON_CLASS_DEFAULT} shrink-0" />
				{/if}

				<span class="min-w-0 flex-1 truncate">{group.label}</span>

				<Switch
					checked={toolsPanel.getGroupCheckState(group).checked}
					class="pointer-events-none"
					tabindex={-1}
				/>
			</DropdownMenu.Item>
		{:else}
			<!-- none with tools yet: they are added and switched on in Settings -->
			<div class="flex gap-2 px-2 py-1.5 text-body-sm text-muted-foreground">
				<Info class="mt-0.5 {ICON_CLASS_DEFAULT} shrink-0" />

				<span>{emptyHint}</span>
			</div>
		{/each}
	</DropdownMenu.SubContent>
</DropdownMenu.Sub>
