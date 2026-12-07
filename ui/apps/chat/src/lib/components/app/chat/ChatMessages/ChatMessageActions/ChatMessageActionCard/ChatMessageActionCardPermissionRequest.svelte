<script lang="ts">
	import { Button, buttonVariants } from '@ggml-org/llama-ui/ui/button';
	import * as ButtonGroup from '@ggml-org/llama-ui/ui/button-group';
	import * as DropdownMenu from '@ggml-org/llama-ui/ui/dropdown-menu';
	import { cn } from '@ggml-org/llama-ui/utils';
	import { ChevronDown, ShieldQuestion } from '@lucide/svelte';
	import { ChatMessageActionCard } from '#lib/components/app/index.ts';
	import {
		TOOL_PERMISSION_REQUEST_TEXT as TEXT,
		TOOL_SERVER_LABELS
	} from '#lib/constants/index.ts';
	import { ToolPermissionDecision, ToolPermissionMode, ToolSource } from '#lib/enums/index.ts';
	import { conversationsStore } from '#lib/stores/index.ts';

	interface Props {
		toolName: string;
		serverLabel: string;
		/**
		 * The shell command the call would run, shown in full: the trace row may
		 * show the model's own description of it, which is not what gets executed.
		 */
		command?: string;
		onDecision: (decision: ToolPermissionDecision) => void;
	}

	let { command, onDecision, serverLabel, toolName }: Props = $props();
</script>

{#snippet allowOnce()}
	<Button onclick={() => onDecision(ToolPermissionDecision.ONCE)} size="sm" variant="outline">
		{TEXT.ALLOW_ONCE}
	</Button>
{/snippet}

<ChatMessageActionCard icon={ShieldQuestion}>
	{#snippet message()}
		Allow use of <span class="font-semibold">{toolName}</span>{#if serverLabel}
			&nbsp;from <span class="font-semibold">{serverLabel}</span>{/if}?
	{/snippet}

	{#snippet detail()}
		{#if command}
			<pre
				class="mb-3 max-h-40 overflow-auto rounded-md bg-(--surface-code) px-3 py-2 font-mono text-caption whitespace-pre-wrap break-words">{command}</pre>
		{/if}
	{/snippet}

	{#snippet actions()}
		<!-- Always ask keeps no approvals: there is only this call to allow -->
		{#if conversationsStore.preferences.permissionMode() === ToolPermissionMode.ASK}
			{@render allowOnce()}
		{:else}
			<DropdownMenu.Root>
				<ButtonGroup.Root>
					{@render allowOnce()}

					<ButtonGroup.Separator />

					<DropdownMenu.Trigger
						aria-label={TEXT.MORE_OPTIONS}
						class={cn(
							buttonVariants({ size: 'sm', variant: 'outline' }),
							'inline-flex cursor-pointer items-center !px-2'
						)}
					>
						<ChevronDown class="size-icon-sm" />
					</DropdownMenu.Trigger>
				</ButtonGroup.Root>

				<DropdownMenu.Content align="start" class="min-w-32">
					<DropdownMenu.Item onclick={() => onDecision(ToolPermissionDecision.ALWAYS)}>
						{TEXT.ALWAYS_ALLOW}
						<pre>{toolName}</pre>
						{TEXT.TOOL}
					</DropdownMenu.Item>

					<!-- a tool with no server label is an MCP server's -->
					<DropdownMenu.Item onclick={() => onDecision(ToolPermissionDecision.ALWAYS_SERVER)}>
						{TEXT.ALWAYS_ALLOW_ALL_FROM(serverLabel || TOOL_SERVER_LABELS[ToolSource.MCP])}
					</DropdownMenu.Item>
				</DropdownMenu.Content>
			</DropdownMenu.Root>
		{/if}

		<Button onclick={() => onDecision(ToolPermissionDecision.DENY)} size="sm" variant="destructive">
			{TEXT.DENY}
		</Button>
	{/snippet}
</ChatMessageActionCard>
