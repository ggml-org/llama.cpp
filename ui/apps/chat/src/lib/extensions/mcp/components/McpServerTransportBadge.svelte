<!-- How an MCP server is reached, the same badge on every MCP server's card: HTTP, SSE or
     WebSocket for a server by URL, stdio for one llama-server runs -->
<script lang="ts">
	import { Badge } from '@ggml-org/llama-ui/ui/badge';
	import type { Component } from 'svelte';

	interface Props {
		icon: Component;
		label: string;
	}

	let { icon: Icon, label }: Props = $props();
</script>

<Badge class="h-5 gap-1 px-1.5 text-caption-sm" variant="outline">
	<Icon class="size-icon-xs" />

	{label}
</Badge>
