<script lang="ts">
	import { Checkbox } from '@ggml-org/llama-ui/ui/checkbox';
	import * as Collapsible from '@ggml-org/llama-ui/ui/collapsible';
	import { Braces, ChevronDown, ChevronRight, FolderOpen, Loader2 } from '@lucide/svelte';
	import { ICON_CLASS_DEFAULT } from '#lib/constants/index.ts';
	import { McpServerIdentity } from '#lib/extensions/mcp/components/index.ts';
	import {
		buildResourceTree,
		countTreeResources,
		type ResourceTreeNode,
		sortTreeChildren
	} from '#lib/extensions/mcp/components/McpResourcesBrowser/mcp-resources-browser.ts';
	import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
	import type {
		MCPResourceInfo,
		MCPResourceTemplateInfo,
		MCPServerResources
	} from '#lib/extensions/mcp/types.ts';
	import { getDisplayName, getResourceIcon } from '#lib/extensions/mcp/utils.ts';
	import { SvelteSet } from 'svelte/reactivity';

	interface Props {
		serverName: string;
		serverRes: MCPServerResources;
		isExpanded: boolean;
		selectedUris: Set<string>;
		selectedTemplateUri?: string | null;
		expandedFolders: SvelteSet<string>;
		onToggleServer: () => void;
		onToggleFolder: (folderId: string) => void;
		onSelect?: (resource: MCPResourceInfo, shiftKey?: boolean) => void;
		onToggle?: (resource: MCPResourceInfo, checked: boolean) => void;
		onTemplateSelect?: (template: MCPResourceTemplateInfo) => void;
		searchQuery?: string;
	}

	let {
		expandedFolders,
		isExpanded,
		onSelect,
		onTemplateSelect,
		onToggle,
		onToggleFolder,
		onToggleServer,
		searchQuery = '',
		selectedTemplateUri,
		selectedUris,
		serverName,
		serverRes
	}: Props = $props();

	let serverDisplayName = $derived(mcpStore.getServerDisplayName(serverName));
	let serverFaviconUrl = $derived(mcpStore.getServerFavicon(serverName));

	const hasResources = $derived(serverRes.resources.length > 0);
	const hasTemplates = $derived(serverRes.templates.length > 0);
	const hasContent = $derived(hasResources || hasTemplates);
	const resourceTree = $derived(buildResourceTree(serverRes.resources, serverName, searchQuery));

	const templateInfos = $derived<MCPResourceTemplateInfo[]>(
		serverRes.templates.map((t) => ({
			annotations: t.annotations,
			description: t.description,
			icons: t.icons,
			mimeType: t.mimeType,
			name: t.name,
			serverName,
			title: t.title,
			uriTemplate: t.uriTemplate
		}))
	);

	function handleResourceClick(resource: MCPResourceInfo, event: MouseEvent) {
		onSelect?.(resource, event.shiftKey);
	}

	function handleCheckboxChange(resource: MCPResourceInfo, checked: boolean) {
		onToggle?.(resource, checked);
	}

	function isResourceSelected(resource: MCPResourceInfo): boolean {
		return selectedUris.has(resource.uri);
	}
</script>

{#snippet renderTreeNode(node: ResourceTreeNode, depth: number, parentPath: string)}
	{@const isFolder = !node.resource && node.children.size > 0}
	{@const folderId = `${serverName}:${parentPath}/${node.name}`}
	{@const isFolderExpanded = expandedFolders.has(folderId)}

	{#if isFolder}
		{@const folderCount = countTreeResources(node)}
		<Collapsible.Root onOpenChange={() => onToggleFolder(folderId)} open={isFolderExpanded}>
			<Collapsible.Trigger
				class="flex w-full items-center gap-2 rounded px-2 py-1 text-body-sm hover:bg-muted/50"
			>
				{#if isFolderExpanded}
					<ChevronDown class="size-icon-xs" />
				{:else}
					<ChevronRight class="size-icon-xs" />
				{/if}

				<FolderOpen class="size-icon-sm text-muted-foreground" />

				<span class="font-medium">{node.name}</span>

				<span class="text-caption text-muted-foreground">({folderCount})</span>
			</Collapsible.Trigger>

			<Collapsible.Content>
				<div class="ml-4 flex flex-col gap-0.5 border-l border-border/50 pl-2">
					{#each sortTreeChildren( [...node.children.values()] ) as child (child.resource?.uri || `${serverName}:${parentPath}/${node.name}/${child.name}`)}
						{@render renderTreeNode(child, depth + 1, `${parentPath}/${node.name}`)}
					{/each}
				</div>
			</Collapsible.Content>
		</Collapsible.Root>
	{:else if node.resource}
		{@const resource = node.resource}
		{@const ResourceIcon = getResourceIcon(resource.mimeType, resource.uri)}
		{@const isSelected = isResourceSelected(resource)}
		{@const resourceDisplayName = resource.title || getDisplayName(node.name)}

		<div class="group flex w-full items-center gap-2">
			{#if onToggle}
				<Checkbox
					checked={isSelected}
					class={ICON_CLASS_DEFAULT}
					onCheckedChange={(checked: boolean | 'indeterminate') =>
						handleCheckboxChange(resource, checked === true)}
				/>
			{/if}

			<button
				class={[
					'flex flex-1 items-center gap-2 rounded px-2 py-1 text-left text-body-sm transition-colors',
					'hover:bg-muted/50',
					isSelected && 'bg-muted'
				]}
				onclick={(e: MouseEvent) => handleResourceClick(resource, e)}
				title={resourceDisplayName}
			>
				<ResourceIcon class="size-icon-sm shrink-0 text-muted-foreground" />

				<span class="min-w-0 flex-1 truncate text-left">
					{resourceDisplayName}
				</span>
			</button>
		</div>
	{/if}
{/snippet}

<Collapsible.Root onOpenChange={onToggleServer} open={isExpanded}>
	<Collapsible.Trigger
		class="flex w-full items-center gap-2 rounded px-2 py-1.5 text-body-sm hover:bg-muted/50"
	>
		{#if isExpanded}
			<ChevronDown class="size-icon-sm" />
		{:else}
			<ChevronRight class="size-icon-sm" />
		{/if}

		<span class="inline-flex flex-col items-start gap-1 text-left">
			<div class="inline-flex min-w-0 items-center gap-1.5">
				<McpServerIdentity
					displayName={serverDisplayName}
					faviconUrl={serverFaviconUrl}
					iconClass={ICON_CLASS_DEFAULT}
					showVersion={false}
				/>
			</div>

			<span class="text-caption text-muted-foreground">
				({serverRes.resources.length} resource{serverRes.resources.length !== 1
					? 's'
					: ''}{#if hasTemplates}, {serverRes.templates.length} template{serverRes.templates
						.length !== 1
						? 's'
						: ''}{/if})
			</span>
		</span>

		{#if serverRes.loading}
			<Loader2 class="ml-auto size-icon-xs animate-spin text-muted-foreground" />
		{/if}
	</Collapsible.Trigger>

	<Collapsible.Content>
		<div class="ml-4 flex flex-col gap-0.5 border-l border-border/50 pl-2">
			{#if serverRes.error}
				<div class="py-1 text-caption text-fg-danger">
					Error: {serverRes.error}
				</div>
			{:else if !hasContent}
				<div class="py-1 text-caption text-muted-foreground">No resources</div>
			{:else}
				{#if hasResources}
					{#each sortTreeChildren( [...resourceTree.children.values()] ) as child (child.resource?.uri || `${serverName}:${child.name}`)}
						{@render renderTreeNode(child, 1, '')}
					{/each}
				{/if}

				{#if hasTemplates && onTemplateSelect}
					{#if hasResources}
						<div class="my-1 border-t border-border/30"></div>
					{/if}

					<div class="py-0.5 text-label-sm tracking-wide text-muted-foreground/70 uppercase">
						Templates
					</div>

					{#each templateInfos as template (template.uriTemplate)}
						<button
							class={[
								'flex w-full items-center gap-2 rounded px-2 py-1 text-left text-body-sm transition-colors',
								'hover:bg-muted/50',
								selectedTemplateUri === template.uriTemplate && 'bg-muted'
							]}
							onclick={() => onTemplateSelect(template)}
							title={template.uriTemplate}
						>
							<Braces class="size-icon-sm shrink-0 text-muted-foreground" />

							<span class="min-w-0 flex-1 truncate text-left">
								{template.title || template.name}
							</span>
						</button>
					{/each}
				{/if}
			{/if}
		</div>
	</Collapsible.Content>
</Collapsible.Root>
