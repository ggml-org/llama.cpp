<script lang="ts">
	import * as DropdownMenu from '@ggml-org/llama-ui/ui/dropdown-menu';
	import { PencilRuler } from '@lucide/svelte';
	import { ATTACHMENT_MENU_TEXT, ICON_CLASS_DEFAULT } from '#lib/constants/index.ts';
	import { useToolsPanel } from '#lib/hooks/use-tools-panel.svelte.ts';

	interface Props {
		/** Opens the tools panel under the chat form. */
		onTools?: () => void;
	}

	let { onTools }: Props = $props();

	const toolsPanel = useToolsPanel();

	// every tool the panel lists, the built-in ones and the MCP servers' too
	const toolCounts = $derived(toolsPanel.allToolCounts);
</script>

<!-- every tool a chat can have, whichever MCP server brings it, whether or not the Computer is on -->
{#if toolCounts.total > 0}
	<DropdownMenu.Item class="flex cursor-pointer items-center gap-2" onclick={() => onTools?.()}>
		<PencilRuler class={ICON_CLASS_DEFAULT} />

		<span class="flex-1">{ATTACHMENT_MENU_TEXT.TOOLS}</span>

		<span class="text-caption text-muted-foreground tabular-nums">
			{toolCounts.enabled}/{toolCounts.total}
		</span>
	</DropdownMenu.Item>
{/if}
