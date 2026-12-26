<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import * as DropdownMenu from '@ggml-org/llama-ui/ui/dropdown-menu';
	import { Ellipsis, Pencil, RefreshCw, Trash2 } from '@lucide/svelte';
	import { MCP_SERVER_CARD_TEXT as TEXT } from '#lib/extensions/mcp/constants/index.ts';

	interface Props {
		isHealthChecking: boolean;
		onEdit: () => void;
		onRefresh: () => void;
		onDelete: () => void;
	}

	let { isHealthChecking, onDelete, onEdit, onRefresh }: Props = $props();
</script>

<!-- the everyday changes, one click away; the details carry everything else -->
<DropdownMenu.Root>
	<DropdownMenu.Trigger>
		{#snippet child({ props })}
			<Button
				{...props}
				aria-label={TEXT.MORE}
				class="size-7 text-muted-foreground"
				size="icon"
				variant="ghost"
			>
				<Ellipsis class="size-icon-md" />
			</Button>
		{/snippet}
	</DropdownMenu.Trigger>

	<DropdownMenu.Content align="end">
		<DropdownMenu.Item onclick={onEdit}>
			<Pencil />

			{TEXT.EDIT}
		</DropdownMenu.Item>

		<DropdownMenu.Item disabled={isHealthChecking} onclick={onRefresh}>
			<RefreshCw />

			{TEXT.RECONNECT}
		</DropdownMenu.Item>

		<DropdownMenu.Separator />

		<DropdownMenu.Item onclick={onDelete} variant="destructive">
			<Trash2 />

			{TEXT.REMOVE}
		</DropdownMenu.Item>
	</DropdownMenu.Content>
</DropdownMenu.Root>
