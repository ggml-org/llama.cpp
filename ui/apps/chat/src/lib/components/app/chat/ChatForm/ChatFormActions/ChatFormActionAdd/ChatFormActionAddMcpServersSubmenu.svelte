<script lang="ts">
	import * as DropdownMenu from '@ggml-org/llama-ui/ui/dropdown-menu';
	import { Switch } from '@ggml-org/llama-ui/ui/switch';
	import { Blocks } from '@lucide/svelte';
	import { McpLogo } from '#lib/components/app/misc/index.ts';
	import {
		ATTACHMENT_MENU_TEXT,
		ICON_CLASS_DEFAULT,
		SETTINGS_SECTION_SLUGS
	} from '#lib/constants/index.ts';
	import { useToolsPanel } from '#lib/hooks/use-tools-panel.svelte.ts';
	import { toolsStore, uiStore } from '#lib/stores/index.ts';

	const toolsPanel = useToolsPanel();

	const mcpServers = $derived(toolsPanel.otherGroups);
	// MCP servers set up but switched off: listed too, their switch off
	const offMcpServers = $derived(toolsPanel.offGroups);
</script>

<!-- with no MCP server yet there is nothing to switch: the row goes to where one is added -->
{#if mcpServers.length + offMcpServers.length === 0}
	<DropdownMenu.Item
		class="flex cursor-pointer items-center gap-2"
		onSelect={() => uiStore.openSettingsSection(SETTINGS_SECTION_SLUGS.EXTENSIONS)}
	>
		<McpLogo class={ICON_CLASS_DEFAULT} />

		<span>{ATTACHMENT_MENU_TEXT.ADD_MCP_SERVERS}</span>
	</DropdownMenu.Item>
{:else}
	<DropdownMenu.Sub onOpenChange={(open) => open && toolsPanel.handleOpen()}>
		<DropdownMenu.SubTrigger class="flex cursor-pointer items-center gap-2">
			<McpLogo class={ICON_CLASS_DEFAULT} />

			<span class="flex-1">{ATTACHMENT_MENU_TEXT.MCP_SERVERS}</span>
		</DropdownMenu.SubTrigger>

		<DropdownMenu.SubContent class="max-h-80 w-60 overflow-y-auto">
			{#each mcpServers as group (group.key)}
				<DropdownMenu.Item
					class="flex cursor-pointer items-center gap-2"
					disabled={toolsPanel.isGroupDisabled(group)}
					onSelect={(event) => {
						// the menu stays open, as a switch is flipped in place
						event.preventDefault();
						toolsPanel.toggleGroupByKey(group.key);
					}}
				>
					{@const GroupIdentity = toolsStore.getGroupIdentity(group)}
					{@const favicon = toolsStore.getGroupIcon(group)}

					{#if GroupIdentity && group.serverId}
						<!-- the identity draws the logo and the name itself -->
						<span class="flex min-w-0 flex-1">
							<GroupIdentity groupId={group.serverId} label={group.label} />
						</span>
					{:else}
						{#if favicon}
							<img alt="" class="{ICON_CLASS_DEFAULT} shrink-0 rounded-sm" src={favicon} />
						{:else}
							<Blocks class="{ICON_CLASS_DEFAULT} shrink-0" />
						{/if}

						<span class="min-w-0 flex-1 truncate">{group.label}</span>
					{/if}

					<Switch
						checked={toolsPanel.isGroupChecked(group)}
						class="pointer-events-none"
						tabindex={-1}
					/>
				</DropdownMenu.Item>
			{/each}

			{#each offMcpServers as group (group.key)}
				<DropdownMenu.Item
					class="flex cursor-pointer items-center gap-2"
					onSelect={(event) => {
						event.preventDefault();
						void group.enable();
					}}
				>
					{#if group.icon}
						<img alt="" class="{ICON_CLASS_DEFAULT} shrink-0 rounded-sm" src={group.icon} />
					{:else}
						<Blocks class="{ICON_CLASS_DEFAULT} shrink-0" />
					{/if}

					<span class="min-w-0 flex-1 truncate">{group.label}</span>

					<Switch checked={false} class="pointer-events-none" tabindex={-1} />
				</DropdownMenu.Item>
			{/each}

			<DropdownMenu.Separator />

			<DropdownMenu.Item
				class="cursor-pointer"
				onSelect={() => uiStore.openSettingsSection(SETTINGS_SECTION_SLUGS.EXTENSIONS)}
			>
				<span>{ATTACHMENT_MENU_TEXT.MANAGE_MCP_SERVERS}</span>
			</DropdownMenu.Item>
		</DropdownMenu.SubContent>
	</DropdownMenu.Sub>
{/if}
