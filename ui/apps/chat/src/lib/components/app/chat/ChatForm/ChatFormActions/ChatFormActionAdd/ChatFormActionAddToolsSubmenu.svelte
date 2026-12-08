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

	const groups = $derived([...toolsPanel.categoryGroups, ...toolsPanel.providerGroups]);
	const enabledCount = $derived(
		groups.reduce((count, group) => count + toolsPanel.getEnabledToolCount(group), 0)
	);
</script>

<!-- the tools open in a panel under the chat form, as wide as it -->
<DropdownMenu.Item
	class="flex cursor-pointer items-center gap-2"
	onclick={() => {
		toolsPanel.handleOpen();
		onTools?.();
	}}
>
	<PencilRuler class={ICON_CLASS_DEFAULT} />

	<span class="flex-1">{ATTACHMENT_MENU_TEXT.TOOLS}</span>

	{#if toolsPanel.totalToolCount > 0}
		<span class="text-caption text-muted-foreground tabular-nums">
			{enabledCount}/{toolsPanel.totalToolCount}
		</span>
	{/if}
</DropdownMenu.Item>
