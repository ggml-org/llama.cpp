<script lang="ts">
	import { MetadataChip, MetadataChips } from '@ggml-org/llama-ui/app/metadata';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import * as Collapsible from '@ggml-org/llama-ui/ui/collapsible';
	import { Switch } from '@ggml-org/llama-ui/ui/switch';
	import {
		ChevronDown,
		ChevronLeft,
		Database,
		MessageSquare,
		Pencil,
		PencilRuler,
		RefreshCw,
		Trash2
	} from '@lucide/svelte';
	import {
		McpConnectionLogs,
		McpServerCardDeleteDialog,
		McpServerCardEditForm,
		McpServerIdentity
	} from '#lib/extensions/mcp/components/index.ts';
	import { useMcpServerView } from '#lib/extensions/mcp/components/McpServerCard/mcp-server-view.svelte.ts';
	import McpServerCardHuggingFace from '#lib/extensions/mcp/components/McpServerCard/McpServerCardHuggingFace.svelte';
	import McpServerCardSignIn from '#lib/extensions/mcp/components/McpServerCard/McpServerCardSignIn.svelte';
	import McpServerCardToken from '#lib/extensions/mcp/components/McpServerCard/McpServerCardToken.svelte';
	import McpServerDetailsSection from '#lib/extensions/mcp/components/McpServerCard/McpServerDetailsSection.svelte';
	import {
		MCP_SERVER_CARD_TEXT as TEXT,
		MCP_TRANSPORT_LABELS
	} from '#lib/extensions/mcp/constants/index.ts';
	import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
	import type { MCPPromptInfo } from '#lib/extensions/mcp/types.ts';
	import { useToolsPanel } from '#lib/hooks/use-tools-panel.svelte.ts';
	import { toolsStore } from '#lib/stores/index.ts';
	import type { MCPServerSettingsEntry } from '#lib/types/index.ts';
	import { onMount, type Snippet, tick } from 'svelte';

	/** How many of a server's prompts the details list; the rest are in the chat's / menu. */
	const PROMPTS_SHOWN = 5;

	interface Props {
		server: MCPServerSettingsEntry;
		/** Back to the list of servers. */
		onBack: () => void;
		onToggle: (enabled: boolean) => void;
		onUpdate: (updates: Partial<MCPServerSettingsEntry>) => void;
		onDelete: () => void;
		onBrowseResources?: () => void;
		/** Opens on the server's form, as the card's Edit and token buttons ask. */
		editing?: boolean;
	}

	let {
		editing = false,
		onBack,
		onBrowseResources,
		onDelete,
		onToggle,
		onUpdate,
		server
	}: Props = $props();

	const view = useMcpServerView(() => server);

	// the server's tools as the tool policy knows them, so its switches are the + menu's
	const toolsPanel = useToolsPanel();
	let toolGroup = $derived(toolsStore.toolGroups.find((group) => group.serverId === server.id));
	let toolEntries = $derived(
		new Map((toolGroup?.tools ?? []).map((entry) => [entry.definition.function.name, entry]))
	);

	let isEditing = $state(false);
	let showDeleteDialog = $state(false);
	let editFormRef: McpServerCardEditForm | null = $state(null);

	// the server's prompts, asked for once it is connected and says it has some
	let prompts = $state<MCPPromptInfo[]>([]);
	let shownPrompts = $derived(prompts.slice(0, PROMPTS_SHOWN));

	$effect(() => {
		const id = server.id;
		const offersPrompts = view.isConnected && !!view.capabilities?.server.prompts;

		prompts = [];

		if (!offersPrompts) return;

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

<!-- a section of the details, in the frame every server's details share -->
{#snippet section(
	Icon: typeof PencilRuler,
	title: string,
	hint: string,
	body: Snippet,
	trailing?: Snippet
)}
	<McpServerDetailsSection {hint} icon={Icon} {title} {trailing}>
		{@render body()}
	</McpServerDetailsSection>
{/snippet}

<!-- one server, a level below the list: everything its card leaves out -->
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

			<Switch
				aria-label="Use {view.displayName}"
				checked={view.isOn}
				class="mt-1 shrink-0"
				disabled={view.isError}
				onCheckedChange={onToggle}
			/>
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
									bind:checked={
										() => toolsPanel.isToolEnabled(entry), () => toolsPanel.toggleTool(entry)
									}
									aria-label="Use {tool.name}"
									class="mt-0.5 shrink-0"
									disabled={toolsPanel.isToolParentDisabled(entry)}
								/>
							{/if}
						</li>
					{/each}
				</ul>
			{/snippet}

			{#snippet toolsAll()}
				{#if toolGroup}
					<Switch
						bind:checked={
							() => toolsPanel.isGroupChecked(toolGroup),
							() => toolsPanel.toggleGroupByKey(toolGroup.key)
						}
						aria-label="{TEXT.TOOLS}: {view.displayName}"
						disabled={toolsPanel.isGroupDisabled(toolGroup)}
					/>
				{/if}
			{/snippet}

			{@render section(
				PencilRuler,
				toolGroup
					? `${TEXT.TOOLS} · ${toolsPanel.getEnabledToolCount(toolGroup)}/${view.tools.length}`
					: `${TEXT.TOOLS} · ${view.tools.length}`,
				TEXT.TOOLS_HINT,
				toolsBody,
				toolsAll
			)}
		{/if}

		{#if view.capabilities?.server.prompts}
			{#snippet promptsBody()}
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
			{/snippet}

			{@render section(
				MessageSquare,
				prompts.length ? `${TEXT.PROMPTS} · ${prompts.length}` : TEXT.PROMPTS,
				TEXT.PROMPTS_HINT,
				promptsBody
			)}
		{/if}

		{#if view.capabilities?.server.resources}
			{#snippet resourcesBrowse()}
				{#if onBrowseResources}
					<Button onclick={onBrowseResources} size="sm" variant="outline">
						{TEXT.BROWSE_RESOURCES}
					</Button>
				{/if}
			{/snippet}

			{#snippet noBody()}{/snippet}

			{@render section(Database, TEXT.RESOURCES, TEXT.RESOURCES_HINT, noBody, resourcesBrowse)}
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
