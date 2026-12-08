<script lang="ts">
	import { Badge } from '@ggml-org/llama-ui/ui/badge';
	import * as Card from '@ggml-org/llama-ui/ui/card';
	import { Skeleton } from '@ggml-org/llama-ui/ui/skeleton';
	import {
		McpServerCardActions,
		McpServerCardDeleteDialog,
		McpServerCardHeader
	} from '#lib/extensions/mcp/components/index.ts';
	import { useMcpServerView } from '#lib/extensions/mcp/components/McpServerCard/mcp-server-view.svelte.ts';
	import McpServerCardHuggingFace from '#lib/extensions/mcp/components/McpServerCard/McpServerCardHuggingFace.svelte';
	import McpServerCardSignIn from '#lib/extensions/mcp/components/McpServerCard/McpServerCardSignIn.svelte';
	import McpServerCardToken from '#lib/extensions/mcp/components/McpServerCard/McpServerCardToken.svelte';
	import McpServerTransportBadge from '#lib/extensions/mcp/components/McpServerTransportBadge.svelte';
	import {
		MCP_AUTH_REJECTED_PATTERN,
		MCP_SERVER_CARD_SURFACE_CLASS,
		MCP_TRANSPORT_ICONS,
		MCP_TRANSPORT_LABELS
	} from '#lib/extensions/mcp/constants/index.ts';
	import type { MCPServerSettingsEntry } from '#lib/types/index.ts';

	interface Props {
		server: MCPServerSettingsEntry;
		enabled?: boolean;
		onToggle: (enabled: boolean) => void;
		onDelete: () => void;
		/** Opens the server's details, where everything the card leaves out is. */
		onDetails: () => void;
		/** Opens the details with the server's form: the card itself never turns into one. */
		onEdit: () => void;
	}

	let { enabled, onDelete, onDetails, onEdit, onToggle, server }: Props = $props();

	const view = useMcpServerView(
		() => server,
		() => enabled
	);

	// a refused or missing token has its own row, which says what to do instead of the raw error
	let isTokenRefusal = $derived(
		!!view.errorMessage && MCP_AUTH_REJECTED_PATTERN.test(view.errorMessage)
	);
	let showDeleteDialog = $state(false);
</script>

<!-- the essentials: who the server is, whether it works, and what it needs from you. The
     rest is in its details -->
<Card.Root class={['!gap-4 bg-muted/30 p-4', MCP_SERVER_CARD_SURFACE_CLASS]}>
	<McpServerCardHeader
		disabled={view.isError}
		displayName={view.displayName}
		enabled={view.isOn}
		faviconUrl={view.faviconUrl}
		{onDetails}
		{onToggle}
		serverInfo={view.serverInfo}
		statusLabel={view.status.label}
		statusLampClass={view.status.lamp}
	>
		{#snippet actions()}
			<McpServerCardActions
				isHealthChecking={view.isConnecting}
				onDelete={() => (showDeleteDialog = true)}
				{onEdit}
				onRefresh={view.reconnect}
			/>
		{/snippet}
	</McpServerCardHeader>

	<!-- how and where it is reached, as on the cards of the servers llama-server runs -->
	<div class="flex min-w-0 items-center gap-1.5">
		<McpServerTransportBadge
			icon={MCP_TRANSPORT_ICONS[view.transportType]}
			label={MCP_TRANSPORT_LABELS[view.transportType]}
		/>

		<Badge class="h-5 min-w-0 shrink px-1.5 text-caption-sm" title={server.url} variant="secondary">
			<span class="truncate">{view.shortAddress}</span>
		</Badge>
	</div>

	{#if view.isPending}
		<div class="space-y-1.5">
			<Skeleton class="h-3 w-full" />

			<Skeleton class="h-3 w-2/3" />
		</div>
	{:else if view.errorMessage && !isTokenRefusal}
		<p class="line-clamp-2 text-caption text-fg-danger">{view.errorMessage}</p>
	{:else if view.serverInfo?.description}
		<p class="line-clamp-2 text-caption text-muted-foreground">
			{view.serverInfo.description}
		</p>
	{/if}

	<McpServerCardSignIn connected={view.isConnected} {server} />

	<McpServerCardToken
		connected={view.isConnected}
		errorMessage={view.errorMessage}
		{onEdit}
		{server}
	/>

	<McpServerCardHuggingFace {server} />
</Card.Root>

<McpServerCardDeleteDialog
	bind:open={showDeleteDialog}
	displayName={view.displayName}
	onConfirm={onDelete}
	onOpenChange={(open) => (showDeleteDialog = open)}
/>
