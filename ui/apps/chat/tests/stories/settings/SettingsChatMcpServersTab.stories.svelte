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

	// stands in for the Enable MCP switch the settings hand over as the footer
	const FOOTER_TEXT = 'Enable MCP switch';

	// a registry of the story's own, with MCP's page only, so nothing here touches the app's extensions
	const withServers = new ExtensionRegistry();

	withServers.register({
		id: 'mcp',
		load: async () => ({ default: { activate: (ctx) => contributeSettings(ctx) } })
	});
</script>

{#snippet frame(args: { enabled?: boolean; registry?: ExtensionRegistry })}
	<div class="w-[min(32rem,calc(100vw-2rem))]">
		<SettingsChatMcpServersTab {...args}>
			{#snippet footer()}
				<p>{FOOTER_TEXT}</p>
			{/snippet}
		</SettingsChatMcpServersTab>
	</div>
{/snippet}

<!-- the MCP servers page: an empty state until a server is added, with the switch under it -->
<Story
	args={{ enabled: true, registry: withServers }}
	beforeEach={async () => {
		await withServers.activateAll();
	}}
	name="ServersPage"
	play={async ({ canvas }) => {
		const empty = await canvas.findByText('Add your first MCP server');
		const footer = canvas.getByText(FOOTER_TEXT);

		await expect(empty).toBeVisible();
		await expect(footer).toBeVisible();
		await expect(
			empty.compareDocumentPosition(footer) & Node.DOCUMENT_POSITION_FOLLOWING
		).toBeTruthy();
	}}
	template={frame}
/>

<!-- with Enable MCP off, the section shows only its switch: the page is not drawn -->
<Story
	args={{ enabled: false, registry: withServers }}
	beforeEach={async () => {
		await withServers.activateAll();
	}}
	name="Off"
	play={async ({ canvas }) => {
		// the registry is active, so the page would be drawn by now if MCP were on
		await expect(canvas.queryByText('Add your first MCP server')).toBeNull();
		await expect(canvas.getByText(FOOTER_TEXT)).toBeVisible();
	}}
	template={frame}
/>
