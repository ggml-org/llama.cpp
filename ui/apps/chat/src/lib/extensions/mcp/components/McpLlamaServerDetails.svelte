<!-- An MCP server llama-server runs, a level below the list, as an MCP server's by URL is: what it
     offers is its tools alone, and its config file is where it is changed -->
<script lang="ts">
	import { MetadataChip, MetadataChips } from '@ggml-org/llama-ui/app/metadata';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Switch } from '@ggml-org/llama-ui/ui/switch';
	import { ChevronLeft, PencilRuler } from '@lucide/svelte';
	import { McpServerIdentity } from '#lib/extensions/mcp/components/index.ts';
	import { useLlamaServerView } from '#lib/extensions/mcp/components/llama-server-view.svelte.ts';
	import McpServerDetailsSection from '#lib/extensions/mcp/components/McpServerCard/McpServerDetailsSection.svelte';
	import {
		MCP_LLAMA_SERVER_TEXT as LLAMA_TEXT,
		MCP_SERVER_CARD_TEXT as TEXT,
		MCP_STDIO_TRANSPORT_LABEL
	} from '#lib/extensions/mcp/constants/index.ts';
	import type { LlamaServerMcpServer } from '#lib/extensions/mcp/llama-server.ts';
	import { useToolsPanel } from '#lib/hooks/use-tools-panel.svelte.ts';

	interface Props {
		server: LlamaServerMcpServer;
		/** Back to the list of servers. */
		onBack: () => void;
	}

	let { onBack, server }: Props = $props();

	const view = useLlamaServerView(() => server);
	// the server's tools as the tool policy knows them, so its switches are the + menu's
	const toolsPanel = useToolsPanel();
	let toolEntries = $derived(
		new Map((view.toolGroup?.tools ?? []).map((entry) => [entry.definition.function.name, entry]))
	);
</script>

{#snippet toolsBody()}
	<!-- a long list scrolls inside its section, not the page -->
	<ul
		class="flex max-h-80 flex-col divide-y divide-border/50 overflow-y-auto px-4 pb-1 dark:divide-border/35"
	>
		{#each view.tools as tool (tool.name)}
			{@const entry = toolEntries.get(tool.name)}

			<li class="flex items-start gap-3 py-2.5">
				<span class="flex min-w-0 flex-1 flex-col gap-0.5">
					<span class="font-mono text-caption">{tool.name}</span>

					{#if tool.description}
						<span class="line-clamp-3 text-caption text-muted-foreground">
							{tool.description}
						</span>
					{/if}
				</span>

				<!-- the same switch the + menu and the Tools panel use for this tool -->
				{#if entry}
					<Switch
						bind:checked={() => toolsPanel.isToolEnabled(entry), () => toolsPanel.toggleTool(entry)}
						aria-label="Use {tool.name}"
						class="mt-0.5 shrink-0"
						disabled={toolsPanel.isToolParentDisabled(entry)}
					/>
				{/if}
			</li>
		{/each}
	</ul>
{/snippet}

<div class="flex flex-col gap-6 pb-4">
	<!-- in the place of the list's heading, and kept in view while the details scroll: the
	     blur keeps it readable over what scrolls under -->
	<Button
		class="sticky top-0 z-10 -mb-2 self-start backdrop-blur-md"
		onclick={onBack}
		size="sm"
		variant="ghost"
	>
		<ChevronLeft />

		{TEXT.BACK}
	</Button>

	<!-- padded as the sections below, so its text and its switch line up with theirs -->
	<div class="flex flex-col gap-4 px-4">
		<header class="flex items-start justify-between gap-3">
			<div class="flex min-w-0 flex-col gap-2.5">
				<!-- no icon from llama-server: the MCP logo, as for an MCP server by URL without one -->
				<McpServerIdentity
					displayName={server.name}
					iconClass="size-5"
					iconRounded="rounded"
					nameClass="text-title"
				/>

				<span class="flex items-center gap-1.5 text-caption text-muted-foreground">
					<span class="size-2 shrink-0 rounded-full {view.status.lamp}"></span>

					{view.status.label}
				</span>
			</div>

			<Switch
				aria-label={LLAMA_TEXT.USE_TOOLS(server.name)}
				checked={view.enabled}
				class="mt-1 shrink-0"
				onCheckedChange={view.setEnabled}
			/>
		</header>

		<p class="text-body-sm text-muted-foreground">{LLAMA_TEXT.CONFIG_NOTE}</p>

		<!-- the connection at a glance, as for an MCP server by URL -->
		<MetadataChips>
			<MetadataChip label={TEXT.CONNECTION_TYPE} value={MCP_STDIO_TRANSPORT_LABEL} />

			<MetadataChip label={LLAMA_TEXT.STARTED_BY} value={LLAMA_TEXT.STARTED_BY_VALUE} />
		</MetadataChips>
	</div>

	{#if view.tools.length > 0}
		{#snippet toolsAll()}
			{#if view.toolGroup}
				{@const group = view.toolGroup}

				<Switch
					bind:checked={
						() => toolsPanel.isGroupChecked(group), () => toolsPanel.toggleGroupByKey(group.key)
					}
					aria-label="{TEXT.TOOLS}: {server.name}"
					disabled={toolsPanel.isGroupDisabled(group)}
				/>
			{/if}
		{/snippet}

		<McpServerDetailsSection
			hint={TEXT.TOOLS_HINT}
			icon={PencilRuler}
			title={view.toolGroup
				? `${TEXT.TOOLS} · ${toolsPanel.getEnabledToolCount(view.toolGroup)}/${view.tools.length}`
				: `${TEXT.TOOLS} · ${view.tools.length}`}
			trailing={toolsAll}
		>
			{@render toolsBody()}
		</McpServerDetailsSection>
	{/if}
</div>
