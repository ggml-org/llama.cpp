<script lang="ts">
	import { AttachmentType } from '#lib/enums/index.ts';
	import {
		ChatAttachmentsListItemMcpResource,
		DialogMcpResourcePreview
	} from '#lib/extensions/mcp/components/index.ts';
	import type { MCPResourceAttachment } from '#lib/extensions/mcp/types.ts';
	import type { AttachmentRendererProps } from '#lib/extensions/points/renderers.ts';
	import type { DatabaseMessageExtraMcpResource } from '#lib/types/index.ts';

	let { class: className = '', item }: AttachmentRendererProps = $props();

	// the preview dialog is mounted on the first click
	let previewExtra = $state<DatabaseMessageExtraMcpResource | null>(null);
	let previewOpen = $state(false);

	let extra = $derived(
		item.attachment?.type === AttachmentType.MCP_RESOURCE ? item.attachment : null
	);

	function toMcpResourceAttachment(
		extra: DatabaseMessageExtraMcpResource,
		id: string
	): MCPResourceAttachment {
		return {
			id,
			resource: {
				name: extra.name,
				serverName: extra.serverName,
				title: extra.name,
				uri: extra.uri
			}
		};
	}

	function openPreview(extra: DatabaseMessageExtraMcpResource) {
		previewExtra = extra;
		previewOpen = true;
	}
</script>

{#if extra}
	<ChatAttachmentsListItemMcpResource
		attachment={toMcpResourceAttachment(extra, item.id)}
		class="flex-shrink-0 {className}"
		onclick={() => openPreview(extra)}
	/>
{/if}

{#if previewExtra}
	<DialogMcpResourcePreview bind:open={previewOpen} extra={previewExtra} />
{/if}
