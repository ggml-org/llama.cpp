<script lang="ts">
	import {
		ChatFormMcpResourcesList,
		DialogMcpResourcesBrowser
	} from '#lib/extensions/mcp/components/index.ts';
	import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
	import type { MCPResourceInfo } from '#lib/extensions/mcp/types.ts';
	import type { ComposerAttachmentsProps } from '#lib/extensions/points/composer.ts';

	let { class: className }: ComposerAttachmentsProps = $props();

	let isResourceDialogOpen = $state(false);
	let preSelectedResourceUri = $state<string | undefined>(undefined);
</script>

<!-- draws nothing while no resource is attached -->
<ChatFormMcpResourcesList
	class={className}
	onResourceClick={(uri) => {
		preSelectedResourceUri = uri;
		isResourceDialogOpen = true;
	}}
/>

<DialogMcpResourcesBrowser
	bind:open={isResourceDialogOpen}
	onAttach={(resource: MCPResourceInfo) => {
		mcpStore.attachResource(resource.uri);
	}}
	onOpenChange={(newOpen: boolean) => {
		if (!newOpen) {
			preSelectedResourceUri = undefined;
		}
	}}
	preSelectedUri={preSelectedResourceUri}
/>
