<!-- The prompts a connected server offers, in its details: the first few, each opening to its
     description and arguments -->
<script lang="ts">
	import * as Collapsible from '@ggml-org/llama-ui/ui/collapsible';
	import { ChevronDown, MessageSquare } from '@lucide/svelte';
	import McpServerDetailsSection from '#lib/extensions/mcp/components/McpServerCard/McpServerDetailsSection.svelte';
	import {
		MCP_SERVER_CARD_TEXT as TEXT,
		MCP_STATUS_SEPARATOR
	} from '#lib/extensions/mcp/constants/index.ts';
	import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
	import type { MCPPromptInfo } from '#lib/extensions/mcp/types.ts';

	/** How many of a server's prompts the details list; the rest are in the chat's / menu. */
	const PROMPTS_SHOWN = 5;

	interface Props {
		serverId: string;
		/** The server is connected right now: its prompts are asked for only then. */
		isConnected: boolean;
	}

	let { isConnected, serverId }: Props = $props();

	let prompts = $state<MCPPromptInfo[]>([]);
	let shownPrompts = $derived(prompts.slice(0, PROMPTS_SHOWN));

	$effect(() => {
		const id = serverId;

		prompts = [];

		if (!isConnected) return;

		let cancelled = false;

		void mcpStore
			.getServerPrompts(id)
			.then((list) => {
				if (!cancelled) prompts = list;
			})
			.catch(() => {});

		return () => {
			cancelled = true;
		};
	});
</script>

<McpServerDetailsSection
	hint={TEXT.PROMPTS_HINT}
	icon={MessageSquare}
	title={prompts.length ? [TEXT.PROMPTS, prompts.length].join(MCP_STATUS_SEPARATOR) : TEXT.PROMPTS}
>
	<div class="flex flex-col divide-y divide-border/50 px-4 pb-1 dark:divide-border/35">
		{#each shownPrompts as prompt (prompt.name)}
			<Collapsible.Root>
				<Collapsible.Trigger
					class="group/prompt flex w-full cursor-pointer items-center gap-2 py-2.5 text-left"
				>
					<span class="flex min-w-0 flex-1 flex-col gap-0.5">
						<span class="truncate font-mono text-caption">{prompt.name}</span>

						{#if prompt.title && prompt.title !== prompt.name}
							<span class="truncate text-caption text-muted-foreground">
								{prompt.title}
							</span>
						{/if}
					</span>

					<ChevronDown
						class="size-icon-sm shrink-0 text-muted-foreground transition-transform duration-200 ease-out-quint group-data-[state=open]/prompt:rotate-180"
					/>
				</Collapsible.Trigger>

				<Collapsible.Content>
					<div class="flex flex-col gap-2 pb-3 text-caption">
						{#if prompt.description}
							<p class="text-muted-foreground">{prompt.description}</p>
						{/if}

						{#if prompt.arguments?.length}
							<div class="flex flex-col gap-1">
								<span class="text-label-sm">{TEXT.PROMPT_ARGUMENTS}</span>

								<ul class="flex flex-col gap-1">
									{#each prompt.arguments as argument (argument.name)}
										<li class="flex flex-wrap items-baseline gap-x-1.5">
											<span class="font-mono">{argument.name}</span>

											{#if argument.required}
												<span class="text-fg-warning">{TEXT.PROMPT_REQUIRED}</span>
											{/if}

											{#if argument.description}
												<span class="text-muted-foreground">{argument.description}</span>
											{/if}
										</li>
									{/each}
								</ul>
							</div>
						{/if}

						{#if !prompt.description && !prompt.arguments?.length}
							<p class="text-muted-foreground">{TEXT.PROMPT_NO_DETAILS}</p>
						{/if}
					</div>
				</Collapsible.Content>
			</Collapsible.Root>
		{/each}

		{#if prompts.length > PROMPTS_SHOWN}
			<p class="py-2.5 text-caption text-muted-foreground">
				{TEXT.PROMPTS_MORE(prompts.length - PROMPTS_SHOWN)}
			</p>
		{/if}
	</div>
</McpServerDetailsSection>
