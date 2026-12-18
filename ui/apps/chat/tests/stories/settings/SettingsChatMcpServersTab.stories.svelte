<script lang="ts" module>
	import { defineMeta } from '@storybook/addon-svelte-csf';
	import SettingsChatMcpServersTab from '#lib/components/app/settings/SettingsChat/SettingsChatMcpServersTab.svelte';
	import { ExtensionRegistry } from '#lib/extensions/index.ts';
	import { contributeSettings } from '#lib/extensions/mcp/settings.ts';
	import { expect } from 'storybook/test';

	// the MCP section of the settings: what extensions manage there, e.g. the MCP servers
	const { Story } = defineMeta({
		component: SettingsChatMcpServersTab,
		parameters: {
			layout: 'centered'
		},
		title: 'Llama Chat/Settings/SettingsChatMcpServersTab'
	});

	// a registry of the story's own, with MCP's page only, so nothing here touches the app's extensions
	const withServers = new ExtensionRegistry();

	withServers.register({
		id: 'mcp',
		load: async () => ({ default: { activate: (ctx) => contributeSettings(ctx) } })
	});
</script>

{#snippet frame(args: { enabled?: boolean; registry?: ExtensionRegistry })}
	<div class="w-[min(32rem,calc(100vw-2rem))]">
		<SettingsChatMcpServersTab {...args} />
	</div>
{/snippet}

<!-- the MCP servers page: an empty state until a server is added -->
<Story
	args={{ enabled: true, registry: withServers }}
	beforeEach={async () => {
		await withServers.activateAll();
	}}
	name="ServersPage"
	play={async ({ canvas }) => {
		await expect(await canvas.findByText('Add your first MCP server')).toBeVisible();
	}}
	template={frame}
/>

<!-- with Enable MCP off, the section shows only its switch, so the page draws nothing -->
<Story
	args={{ enabled: false, registry: withServers }}
	beforeEach={async () => {
		await withServers.activateAll();
	}}
	name="Off"
	play={async ({ canvas }) => {
		// the registry is active, so the page would be drawn by now if MCP were on
		await expect(canvas.queryByText('Add your first MCP server')).toBeNull();
	}}
	template={frame}
/>
