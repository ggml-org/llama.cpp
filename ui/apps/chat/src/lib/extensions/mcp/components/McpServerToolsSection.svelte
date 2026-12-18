<!-- A server's tools in its details, each with the switch the + menu and the Tools panel use for
     it. The same for a server by URL and one llama-server runs. -->
<script lang="ts">
	import { Switch } from '@ggml-org/llama-ui/ui/switch';
	import { PencilRuler } from '@lucide/svelte';
	import McpServerDetailsSection from '#lib/extensions/mcp/components/McpServerCard/McpServerDetailsSection.svelte';
	import {
		MCP_SERVER_CARD_TEXT as TEXT,
		MCP_STATUS_SEPARATOR
	} from '#lib/extensions/mcp/constants/index.ts';
	import { useToolsPanel } from '#lib/hooks/use-tools-panel.svelte.ts';
	import type { ToolGroup } from '#lib/types/index.ts';

	interface Props {
		/** The server's name, for the label of the switch of all its tools. */
		serverName: string;
		/** The tools the server reports. */
		tools: { description?: string; name: string }[];
		/** The server's tools as the tool policy knows them; without it the list has no switches. */
		toolGroup?: ToolGroup;
	}

	let { serverName, toolGroup, tools }: Props = $props();

	const toolsPanel = useToolsPanel();
	let toolEntries = $derived(
		new Map((toolGroup?.tools ?? []).map((entry) => [entry.definition.function.name, entry]))
	);
	let count = $derived(
		toolGroup ? `${toolsPanel.getEnabledToolCount(toolGroup)}/${tools.length}` : `${tools.length}`
	);
</script>

{#snippet allTools()}
	{#if toolGroup}
		{@const group = toolGroup}

		<Switch
			bind:checked={
				() => toolsPanel.isGroupChecked(group), () => toolsPanel.toggleGroupByKey(group.key)
			}
			aria-label="{TEXT.TOOLS}: {serverName}"
			disabled={toolsPanel.isGroupDisabled(group)}
		/>
	{/if}
{/snippet}

<McpServerDetailsSection
	hint={TEXT.TOOLS_HINT}
	icon={PencilRuler}
	title={[TEXT.TOOLS, count].join(MCP_STATUS_SEPARATOR)}
	trailing={allTools}
>
	<!-- a long list scrolls inside its section, not the page -->
	<ul
		class="flex max-h-80 flex-col divide-y divide-border/50 overflow-y-auto px-4 pb-1 dark:divide-border/35"
	>
		{#each tools as tool (tool.name)}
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
</McpServerDetailsSection>
