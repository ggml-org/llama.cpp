<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import * as Collapsible from '@ggml-org/llama-ui/ui/collapsible';
	import { ChevronDown, SquareTerminal } from '@lucide/svelte';
	import { ActionIconCopyToClipboard } from '#lib/components/app/index.ts';
	import { MCP_SERVER_CARD_SURFACE_CLASS } from '#lib/extensions/mcp/constants/index.ts';
	import {
		LLAMA_SERVER_MCP_CONFIG_EXAMPLE,
		LLAMA_SERVER_MCP_CONFIG_OPTION
	} from '#lib/extensions/mcp/llama-server.ts';

	interface Props {
		class?: string;
		/** Offers to hide the how-to for good. */
		onDismiss?: () => void;
		open?: boolean;
	}

	let { class: className, onDismiss, open = $bindable(false) }: Props = $props();

	const command = `llama-server ${LLAMA_SERVER_MCP_CONFIG_OPTION} mcp.json`;
</script>

{#snippet step(number: number, title: string, text: string, copyLabel: string)}
	<div class="flex flex-col gap-2 py-3 first:pt-0">
		<p class="flex items-center gap-2 text-body-sm text-muted-foreground">
			<span
				class="flex size-5 shrink-0 items-center justify-center rounded-full border border-primary/15 bg-primary/[0.07] text-caption-sm text-foreground tabular-nums"
			>
				{number}
			</span>

			{title}
		</p>

		<!-- the box of the model details' serve command: a recessed code well with its copy at the side -->
		<div
			class="relative overflow-hidden rounded-lg bg-background py-2.5 pr-10 pl-4 elevated-control dark:bg-background/50"
		>
			<pre class="overflow-x-auto py-0.5 font-mono text-caption text-foreground/90">{text}</pre>

			<div class="absolute top-1.5 right-1.5">
				<ActionIconCopyToClipboard ariaLabel={copyLabel} {text} />
			</div>
		</div>
	</div>
{/snippet}

<!-- how to use an MCP server that runs as a local command: a page cannot start one, so
     llama-server does, from its config file -->
<!-- the MCP server cards' surface, corners and padding, so it sits with them -->
<Collapsible.Root
	bind:open
	class={['card-surface rounded-xl bg-muted/30', MCP_SERVER_CARD_SURFACE_CLASS, className]}
>
	<div class="flex items-center">
		<Collapsible.Trigger
			class="flex min-w-0 flex-1 cursor-pointer items-center gap-3 p-4 text-left"
		>
			<SquareTerminal class="size-icon-lg shrink-0 text-muted-foreground" />

			<span class="flex min-w-0 flex-1 flex-col">
				<span class="text-label">Use a local MCP server</span>

				<span class="text-caption text-muted-foreground">
					Runs as a command on your computer (stdio)
				</span>
			</span>

			<ChevronDown
				class="size-icon-md shrink-0 text-muted-foreground transition-transform duration-200 ease-out-quint {open
					? 'rotate-180'
					: ''}"
			/>
		</Collapsible.Trigger>

		{#if onDismiss}
			<Button class="mr-3 text-muted-foreground" onclick={onDismiss} size="sm" variant="ghost">
				Dismiss
			</Button>
		{/if}
	</div>

	<Collapsible.Content>
		<div class="flex flex-col divide-y divide-border/50 px-4 pb-1 dark:divide-border/35">
			{@render step(
				1,
				'List it in a config file, as iMCP or a filesystem server would be',
				LLAMA_SERVER_MCP_CONFIG_EXAMPLE,
				'Copy the config example'
			)}

			{@render step(2, 'Start llama-server with it', command, 'Copy the command')}

			<p class="py-3 text-caption text-muted-foreground">
				llama-server starts the server, not this page. Its tools then show up here and in the tools
				menu, and llama-server runs them when a model calls them.
			</p>
		</div>
	</Collapsible.Content>
</Collapsible.Root>
