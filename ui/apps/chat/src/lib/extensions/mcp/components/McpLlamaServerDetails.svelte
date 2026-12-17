<!-- An MCP server llama-server runs, a level below the list, as an MCP server's by URL is: what it
     offers is its tools alone, and its config file is where it is changed -->
<script lang="ts">
	import { MetadataChip, MetadataChips } from '@ggml-org/llama-ui/app/metadata';
	import { McpServerIdentity } from '#lib/extensions/mcp/components/index.ts';
	import { useLlamaServerView } from '#lib/extensions/mcp/components/llama-server-view.svelte.ts';
	import McpServerBackButton from '#lib/extensions/mcp/components/McpServerBackButton.svelte';
	import McpServerToolsSection from '#lib/extensions/mcp/components/McpServerToolsSection.svelte';
	import {
		MCP_LLAMA_SERVER_TEXT as LLAMA_TEXT,
		MCP_SERVER_CARD_TEXT as TEXT,
		MCP_STDIO_TRANSPORT_LABEL
	} from '#lib/extensions/mcp/constants/index.ts';
	import type { LlamaServerMcpServer } from '#lib/extensions/mcp/llama-server.ts';

	interface Props {
		server: LlamaServerMcpServer;
		/** Back to the list of servers. */
		onBack: () => void;
	}

	let { onBack, server }: Props = $props();

	const view = useLlamaServerView(() => server);
</script>

<div class="flex flex-col gap-6 pb-4">
	<McpServerBackButton class="-mb-2" onclick={onBack} />

	<div class="flex flex-col gap-4 p-2">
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
		</header>

		<p class="text-body-sm text-muted-foreground">{LLAMA_TEXT.CONFIG_NOTE}</p>

		<!-- the connection at a glance, as for an MCP server by URL -->
		<MetadataChips>
			<MetadataChip label={TEXT.CONNECTION_TYPE} value={MCP_STDIO_TRANSPORT_LABEL} />

			<MetadataChip label={LLAMA_TEXT.STARTED_BY} value={LLAMA_TEXT.STARTED_BY_VALUE} />
		</MetadataChips>
	</div>

	{#if view.tools.length > 0}
		<McpServerToolsSection serverName={server.name} toolGroup={view.toolGroup} tools={view.tools} />
	{/if}
</div>
