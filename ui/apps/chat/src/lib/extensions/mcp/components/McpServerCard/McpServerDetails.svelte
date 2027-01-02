<script lang="ts">
	import { MetadataChip, MetadataChips } from '@ggml-org/llama-ui/app/metadata';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Database, Pencil, RefreshCw, Trash2 } from '@lucide/svelte';
	import {
		McpConnectionLogs,
		McpServerCardDeleteDialog,
		McpServerCardEditForm,
		McpServerIdentity
	} from '#lib/extensions/mcp/components/index.ts';
	import McpServerBackButton from '#lib/extensions/mcp/components/McpServerBackButton.svelte';
	import { useMcpServerView } from '#lib/extensions/mcp/components/McpServerCard/mcp-server-view.svelte.ts';
	import McpServerCardHuggingFace from '#lib/extensions/mcp/components/McpServerCard/McpServerCardHuggingFace.svelte';
	import McpServerCardSignIn from '#lib/extensions/mcp/components/McpServerCard/McpServerCardSignIn.svelte';
	import McpServerCardToken from '#lib/extensions/mcp/components/McpServerCard/McpServerCardToken.svelte';
	import McpServerDetailsSection from '#lib/extensions/mcp/components/McpServerCard/McpServerDetailsSection.svelte';
	import McpServerPromptsSection from '#lib/extensions/mcp/components/McpServerPromptsSection.svelte';
	import McpServerToolsSection from '#lib/extensions/mcp/components/McpServerToolsSection.svelte';
	import {
		MCP_SERVER_CARD_TEXT as TEXT,
		MCP_TRANSPORT_LABELS
	} from '#lib/extensions/mcp/constants/index.ts';
	import { toolsStore } from '#lib/stores/index.ts';
	import type { MCPServerSettingsEntry } from '#lib/types/index.ts';
	import { onMount, tick } from 'svelte';

	interface Props {
		server: MCPServerSettingsEntry;
		/** Back to the list of servers. */
		onBack: () => void;
		onUpdate: (updates: Partial<MCPServerSettingsEntry>) => void;
		onDelete: () => void;
		onBrowseResources?: () => void;
		/** Opens on the server's form, as the card's Edit and token buttons ask. */
		editing?: boolean;
	}

	let { editing = false, onBack, onBrowseResources, onDelete, onUpdate, server }: Props = $props();

	const view = useMcpServerView(() => server);

	// the server's tools as the tool policy knows them, so its switches are the + menu's
	let toolGroup = $derived(toolsStore.toolGroups.find((group) => group.serverId === server.id));

	let isEditing = $state(false);
	let showDeleteDialog = $state(false);
	let editFormRef: McpServerCardEditForm | null = $state(null);

	/** One line of what is known of the connection; a fact with no value is left out. */
	interface ConnectionFact {
		label: string;
		value: string | undefined;
	}

	let facts = $derived.by(() => {
		const known: ConnectionFact[] = [
			{
				label: TEXT.CONNECTION_TYPE,
				value: view.transportType ? MCP_TRANSPORT_LABELS[view.transportType] : undefined
			},
			{ label: TEXT.THROUGH_PROXY, value: server.useProxy ? TEXT.YES : TEXT.NO },
			{ label: TEXT.PROTOCOL_VERSION, value: view.protocolVersion },
			{
				label: TEXT.CONNECTED_IN,
				value: view.connectionTimeMs === undefined ? undefined : `${view.connectionTimeMs} ms`
			}
		];

		return known.filter((fact): fact is { label: string; value: string } => !!fact.value);
	});

	async function startEditing() {
		isEditing = true;
		await tick();
		editFormRef?.setInitialValues(
			server.url,
			server.headers || '',
			server.useProxy || false,
			view.displayName
		);
	}

	function saveEditing(url: string, headers: string, useProxy: boolean, name?: string) {
		view.saveEdit(onUpdate, url, headers, useProxy, name);
		isEditing = false;
	}

	onMount(() => {
		if (editing) startEditing();
	});
</script>

<!-- one server, a level below the list: everything its card leaves out -->
<div class="flex flex-col gap-6 pb-4">
	<McpServerBackButton class="-mb-2" onclick={onBack} />

	<div class="flex flex-col gap-4 p-2">
		<header class="flex items-start justify-between gap-3">
			<div class="flex min-w-0 flex-col gap-2.5">
				<McpServerIdentity
					displayName={view.displayName}
					faviconUrl={view.faviconUrl}
					iconClass="size-5"
					iconRounded="rounded"
					nameClass="text-title"
					serverInfo={view.serverInfo}
				/>

				<span class="flex items-center gap-1.5 text-caption text-muted-foreground">
					<span class="size-2 shrink-0 rounded-full {view.status.lamp}"></span>

					{view.status.label}
				</span>
			</div>
		</header>

		{#if view.serverInfo?.description}
			<p class="text-body-sm text-muted-foreground">{view.serverInfo.description}</p>
		{/if}

		<!-- the connection at a glance, as Discover lists a model's metadata -->
		<MetadataChips>
			<MetadataChip label={TEXT.ADDRESS} mono value={server.url} />

			{#each facts as fact (fact.label)}
				<MetadataChip label={fact.label} value={fact.value} />
			{/each}
		</MetadataChips>

		{#if view.errorMessage}
			<p class="rounded-lg bg-surface-danger px-3 py-2 text-caption text-fg-danger">
				{view.errorMessage}
			</p>
		{/if}

		<McpServerCardSignIn connected={view.isConnected} {server} />

		<McpServerCardToken
			connected={view.isConnected}
			errorMessage={view.errorMessage}
			onEdit={startEditing}
			{server}
		/>

		<McpServerCardHuggingFace {server} />
	</div>

	{#if isEditing}
		<McpServerCardEditForm
			bind:this={editFormRef}
			onCancel={() => (isEditing = false)}
			onSave={saveEditing}
			serverId={server.id}
			serverLabel={view.displayName}
			serverUrl={server.url}
			serverUseProxy={server.useProxy}
		/>
	{:else}
		{#if view.tools.length > 0}
			<McpServerToolsSection serverName={view.displayName} {toolGroup} tools={view.tools} />
		{/if}

		{#if view.capabilities?.server.prompts}
			<McpServerPromptsSection isConnected={view.isConnected} serverId={server.id} />
		{/if}

		{#if view.capabilities?.server.resources}
			{#snippet resourcesBrowse()}
				{#if onBrowseResources}
					<Button onclick={onBrowseResources} size="sm" variant="outline">
						{TEXT.BROWSE_RESOURCES}
					</Button>
				{/if}
			{/snippet}

			<McpServerDetailsSection
				hint={TEXT.RESOURCES_HINT}
				icon={Database}
				title={TEXT.RESOURCES}
				trailing={resourcesBrowse}
			/>
		{/if}

		{#if view.instructions}
			<section class="flex flex-col gap-2">
				<div class="flex flex-col px-1">
					<h3 class="text-label">{TEXT.INSTRUCTIONS}</h3>

					<p class="text-caption text-muted-foreground">{TEXT.INSTRUCTIONS_HINT}</p>
				</div>

				<p
					class="max-h-48 overflow-y-auto rounded-2xl bg-muted/60 px-4 py-3 text-caption whitespace-pre-wrap text-muted-foreground elevated-control dark:bg-muted/75"
				>
					{view.instructions}
				</p>
			</section>
		{/if}

		{#if view.logs.length > 0}
			<McpConnectionLogs connectionTimeMs={view.connectionTimeMs} logs={view.logs} />
		{/if}

		<div class="flex flex-wrap items-center justify-between gap-2 border-t border-border/30 pt-4">
			<div class="flex gap-2">
				<Button onclick={startEditing} size="sm" variant="secondary">
					<Pencil />

					{TEXT.EDIT}
				</Button>

				<Button disabled={view.isConnecting} onclick={view.reconnect} size="sm" variant="secondary">
					<RefreshCw class={view.isConnecting ? 'animate-spin' : ''} />

					{TEXT.RECONNECT}
				</Button>
			</div>

			<Button
				class="text-fg-danger hover:text-fg-danger"
				onclick={() => (showDeleteDialog = true)}
				size="sm"
				variant="ghost"
			>
				<Trash2 />

				{TEXT.REMOVE}
			</Button>
		</div>
	{/if}
</div>

<McpServerCardDeleteDialog
	bind:open={showDeleteDialog}
	displayName={view.displayName}
	onConfirm={onDelete}
	onOpenChange={(open) => (showDeleteDialog = open)}
/>
