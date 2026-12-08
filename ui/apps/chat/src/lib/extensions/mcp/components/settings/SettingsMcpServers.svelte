<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import * as Empty from '@ggml-org/llama-ui/ui/empty';
	import { Plus } from '@lucide/svelte';
	import {
		DialogMcpResourcesBrowser,
		DialogMcpServerAddNew,
		McpServerCard,
		McpServerCardSkeleton
	} from '#lib/extensions/mcp/components/index.ts';
	import McpLlamaServerCard from '#lib/extensions/mcp/components/McpLlamaServerCard.svelte';
	import McpLlamaServerDetails from '#lib/extensions/mcp/components/McpLlamaServerDetails.svelte';
	import McpServerDetails from '#lib/extensions/mcp/components/McpServerCard/McpServerDetails.svelte';
	import { mcpConfigFile } from '#lib/extensions/mcp/config-file.svelte.ts';
	import { MCP_CONFIG_FILE_TEXT } from '#lib/extensions/mcp/constants/index.ts';
	import { HealthCheckStatus } from '#lib/extensions/mcp/enums.ts';
	import { llamaServerMcpServers } from '#lib/extensions/mcp/llama-server.ts';
	import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
	import { enableAllToolsForServer } from '#lib/extensions/mcp/tools.ts';
	import { goto } from '#lib/utils/navigation.ts';
	import { page } from '$app/state';
	import { onMount, type Snippet } from 'svelte';
	import { fade } from 'svelte/transition';

	/** How long the list or a server's details takes to fade, one after the other. */
	const VIEW_FADE_MS = 150;

	interface Props {
		class?: string;
		/** The host's heading: above the list, and gone while a server's details are open. */
		title?: Snippet;
	}

	let { class: className, title }: Props = $props();

	let servers = $derived(mcpStore.getServers());
	// the servers llama-server runs from its config file, read-only here
	let llamaServers = $derived(llamaServerMcpServers());

	let isAddingServer = $state(false);
	let isResourcesDialogOpen = $state(false);

	// the server whose details are open, a level below the list; gone with the server
	let detailsServerId = $state<string | null>(null);
	let detailsServer = $derived(servers.find((server) => server.id === detailsServerId));
	// or the details of a server llama-server runs, found by its tool group
	let detailsLlamaGroupId = $state<string | null>(null);
	let detailsLlamaServer = $derived(
		llamaServers.find((server) => server.groupId === detailsLlamaGroupId)
	);
	/** The details open on the server's form, when the card's Edit or token button asked. */
	let isEditingDetails = $state(false);

	function openDetails(id: string, editing = false) {
		isEditingDetails = editing;
		detailsServerId = id;
	}

	async function toggleServer(server: (typeof servers)[number]): Promise<void> {
		const wasEnabled = server.enabled;

		mcpStore.updateServer(server.id, { enabled: !wasEnabled });

		if (!wasEnabled) {
			// Promote the connection so tools/prompts/resources become
			// available right away instead of waiting for the next chat-init.
			await mcpStore.runHealthCheck(server, true);
			enableAllToolsForServer(server.id);
		}
	}

	onMount(() => {
		if (page.url.searchParams.has('add')) {
			isAddingServer = true;

			const newUrl = new URL(page.url.href);

			newUrl.searchParams.delete('add');

			goto(newUrl, { replace: true, shallow: true });
		}
	});

	// Each card decides for itself whether to render based on its own
	// health-check state, so adding a server only flashes the new card
	// (not every other already-loaded card) until its health check resolves.
	// Disabled servers never receive a startup health check, so IDLE only
	// counts as pending when the server is enabled; otherwise the real card
	// renders and keeps the enable toggle reachable.
	function isServerPending(serverId: string, enabled: boolean): boolean {
		const status = mcpStore.getHealthCheckState(serverId).status;

		return (
			status === HealthCheckStatus.CONNECTING || (status === HealthCheckStatus.IDLE && enabled)
		);
	}
</script>

<!-- the list and a server's details share one cell, so one fades out where the other fades in -->
<div in:fade={{ duration: VIEW_FADE_MS }} class="grid h-full">
	<DialogMcpResourcesBrowser bind:open={isResourcesDialogOpen} />

	{#if detailsServer}
		{@const shown = detailsServer}

		<div
			in:fade={{ delay: VIEW_FADE_MS, duration: VIEW_FADE_MS }}
			out:fade={{ duration: VIEW_FADE_MS }}
			class="col-start-1 row-start-1 min-w-0"
		>
			<McpServerDetails
				editing={isEditingDetails}
				onBack={() => (detailsServerId = null)}
				onBrowseResources={() => (isResourcesDialogOpen = true)}
				onDelete={() => mcpStore.removeServer(shown.id)}
				onToggle={() => toggleServer(shown)}
				onUpdate={(updates) => mcpStore.updateServer(shown.id, updates)}
				server={shown}
			/>
		</div>
	{:else if detailsLlamaServer}
		{@const shown = detailsLlamaServer}

		<div
			in:fade={{ delay: VIEW_FADE_MS, duration: VIEW_FADE_MS }}
			out:fade={{ duration: VIEW_FADE_MS }}
			class="col-start-1 row-start-1 min-w-0"
		>
			<McpLlamaServerDetails onBack={() => (detailsLlamaGroupId = null)} server={shown} />
		</div>
	{:else}
		<div
			in:fade={{ delay: VIEW_FADE_MS, duration: VIEW_FADE_MS }}
			out:fade={{ duration: VIEW_FADE_MS }}
			class="col-start-1 row-start-1 flex min-w-0 flex-col"
		>
			{@render serverList()}
		</div>
	{/if}
</div>

{#snippet serverList()}
	{#if title}
		<div class="mb-4">
			{@render title()}
		</div>
	{/if}

	<DialogMcpServerAddNew bind:open={isAddingServer} />

	{#if servers.length === 0 && llamaServers.length === 0}
		<div class="flex flex-1 items-center justify-center pb-20 pt-10 my-auto">
			<Empty.Root class="max-w-md">
				<Empty.Header>
					<Empty.Media variant="icon">
						<Plus />
					</Empty.Media>

					<Empty.Title>Add your first MCP server</Empty.Title>

					<Empty.Description>Connect one by its URL.</Empty.Description>
				</Empty.Header>

				<Empty.Content>
					<Button onclick={() => (isAddingServer = true)} size="sm">
						<Plus />

						Add MCP server
					</Button>
				</Empty.Content>
			</Empty.Root>
		</div>
	{:else}
		<!-- one column: a card reads as a row of the list, and its details open in the same width -->
		<div class="grid gap-4 {className}">
			{#each servers as server (server.id)}
				{#if isServerPending(server.id, server.enabled)}
					<McpServerCardSkeleton />
				{:else}
					<McpServerCard
						enabled={server.enabled}
						onDelete={() => mcpStore.removeServer(server.id)}
						onDetails={() => openDetails(server.id)}
						onEdit={() => openDetails(server.id, true)}
						onToggle={() => toggleServer(server)}
						{server}
					/>
				{/if}
			{/each}

			{#each llamaServers as server (server.groupId)}
				<McpLlamaServerCard onDetails={() => (detailsLlamaGroupId = server.groupId)} {server} />
			{/each}

			{#if !isAddingServer}
				<Empty.Root class="border">
					<Empty.Header>
						<Empty.Media variant="icon">
							<Plus />
						</Empty.Media>

						<Empty.Title>Add another MCP server</Empty.Title>

						<Empty.Description>Connect one by its URL.</Empty.Description>
					</Empty.Header>

					<Empty.Content>
						<Button onclick={() => (isAddingServer = true)} size="sm">
							<Plus />

							Add MCP server
						</Button>
					</Empty.Content>
				</Empty.Root>
			{/if}
		</div>
	{/if}

	{#if mcpConfigFile.file?.path}
		<p class="mt-3 text-caption text-muted-foreground">
			{MCP_CONFIG_FILE_TEXT.savedIn(mcpConfigFile.file.path)}
		</p>
	{/if}
{/snippet}
