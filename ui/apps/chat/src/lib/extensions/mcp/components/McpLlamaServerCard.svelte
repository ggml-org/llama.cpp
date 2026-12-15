<script lang="ts">
	import { Badge } from '@ggml-org/llama-ui/ui/badge';
	import * as Card from '@ggml-org/llama-ui/ui/card';
	import { SquareTerminal } from '@lucide/svelte';
	import { McpServerCardHeader } from '#lib/extensions/mcp/components/index.ts';
	import { useLlamaServerView } from '#lib/extensions/mcp/components/llama-server-view.svelte.ts';
	import McpServerTransportBadge from '#lib/extensions/mcp/components/McpServerTransportBadge.svelte';
	import {
		MCP_LLAMA_SERVER_TEXT as LLAMA_TEXT,
		MCP_SERVER_CARD_SURFACE_CLASS,
		MCP_STDIO_TRANSPORT_LABEL
	} from '#lib/extensions/mcp/constants/index.ts';
	import type { LlamaServerMcpServer } from '#lib/extensions/mcp/llama-server.ts';

	interface Props {
		server: LlamaServerMcpServer;
		/** Opens the server's details, as an MCP server's by URL does. */
		onDetails: () => void;
	}

	let { onDetails, server }: Props = $props();

	const view = useLlamaServerView(() => server);
</script>

<!-- an MCP server llama-server runs from its config file: read-only here, its tools can be
     switched off like those of any other server. Laid out as an MCP server's by URL, with the same
     header: llama-server reports no icon for its servers, so the MCP logo stands in -->
<Card.Root class={['!gap-4 bg-muted/30 p-4', MCP_SERVER_CARD_SURFACE_CLASS]}>
	<McpServerCardHeader
		displayName={server.name}
		{onDetails}
		statusLabel={view.status.label}
		statusLampClass={view.status.lamp}
	/>

	<!-- how it is reached, in the same row as an MCP server's by URL -->
	<div class="flex min-w-0 items-center gap-1.5">
		<McpServerTransportBadge icon={SquareTerminal} label={MCP_STDIO_TRANSPORT_LABEL} />

		<Badge class="h-5 px-1.5 text-caption-sm" variant="secondary">{LLAMA_TEXT.RUN_BY}</Badge>
	</div>

	<p class="line-clamp-2 text-caption text-muted-foreground">{LLAMA_TEXT.CONFIG_NOTE}</p>
</Card.Root>
