<script lang="ts">
	import { AttachmentType } from '#lib/enums/index.ts';
	import { ChatMessageMcpPrompt } from '#lib/extensions/mcp/components/index.ts';
	import type { MessageRendererProps } from '#lib/extensions/points/renderers.ts';

	let { class: className = '', message }: MessageRendererProps = $props();

	// the renderer claims only a message whose single extra is an MCP prompt
	let mcpPrompt = $derived.by(() => {
		const extra = message.extra?.[0];

		return extra?.type === AttachmentType.MCP_PROMPT ? extra : null;
	});
</script>

{#if mcpPrompt}
	<ChatMessageMcpPrompt class={className} {mcpPrompt} {message} />
{/if}
