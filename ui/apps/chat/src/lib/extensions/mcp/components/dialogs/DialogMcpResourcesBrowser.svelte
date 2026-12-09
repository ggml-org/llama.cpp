<script lang="ts">
	import { DIALOG_DIVIDER_CLASS } from '@ggml-org/llama-ui/constants';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import * as Dialog from '@ggml-org/llama-ui/ui/dialog';
	import { Braces, Loader2, Plus, X } from '@lucide/svelte';
	import { ICON_CLASS_DEFAULT, PANEL_CLOSE_MOBILE_CLASS } from '#lib/constants/index.ts';
	import {
		McpResourcePreview,
		McpResourcesBrowser,
		McpResourceTemplateForm
	} from '#lib/extensions/mcp/components/index.ts';
	import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
	import type {
		MCPResourceContent,
		MCPResourceInfo,
		MCPResourceTemplateInfo
	} from '#lib/extensions/mcp/types.ts';
	import { getResourceDisplayName } from '#lib/extensions/mcp/utils.ts';
	import { deviceStore } from '#lib/stores/index.ts';
	import { SvelteSet } from 'svelte/reactivity';
	import { toast } from 'svelte-sonner';

	interface Props {
		open?: boolean;
		onOpenChange?: (open: boolean) => void;
		onAttach?: (resource: MCPResourceInfo) => void;
		preSelectedUri?: string;
	}

	let { onAttach, onOpenChange, open = $bindable(false), preSelectedUri }: Props = $props();

	let selectedResources = new SvelteSet<string>();
	let lastSelectedUri = $state<string | null>(null);
	let isAttaching = $state(false);

	let selectedTemplate = $state<MCPResourceTemplateInfo | null>(null);
	let templatePreviewUri = $state<string | null>(null);
	let templatePreviewContent = $state<MCPResourceContent[] | null>(null);
	let templatePreviewLoading = $state(false);
	let templatePreviewError = $state<string | null>(null);

	const totalCount = $derived(mcpStore.resources.totalResourceCount);

	$effect(() => {
		if (open) {
			loadResources();

			if (preSelectedUri) {
				selectedResources.clear();
				selectedResources.add(preSelectedUri);
				lastSelectedUri = preSelectedUri;
			}
		}
	});

	async function loadResources() {
		const initialized = await mcpStore.ensureInitialized();

		if (initialized) {
			await mcpStore.fetchAllResources();
		}
	}

	function handleOpenChange(newOpen: boolean) {
		open = newOpen;
		onOpenChange?.(newOpen);

		if (!newOpen) {
			selectedResources.clear();
			lastSelectedUri = null;
			clearTemplateState();
		}
	}

	function clearTemplateState() {
		selectedTemplate = null;
		templatePreviewUri = null;
		templatePreviewContent = null;
		templatePreviewLoading = false;
		templatePreviewError = null;
	}

	function handleTemplateSelect(template: MCPResourceTemplateInfo) {
		selectedResources.clear();
		lastSelectedUri = null;

		if (
			selectedTemplate?.uriTemplate === template.uriTemplate &&
			selectedTemplate?.serverName === template.serverName
		) {
			clearTemplateState();

			return;
		}

		selectedTemplate = template;
		templatePreviewUri = null;
		templatePreviewContent = null;
		templatePreviewLoading = false;
		templatePreviewError = null;
	}

	async function handleTemplateResolve(uri: string, serverName: string) {
		templatePreviewUri = uri;
		templatePreviewContent = null;
		templatePreviewLoading = true;
		templatePreviewError = null;

		try {
			const content = await mcpStore.readResourceByUri(serverName, uri);

			if (content) {
				templatePreviewContent = content;
			} else {
				templatePreviewError = 'Failed to read resource';
			}
		} catch (error) {
			templatePreviewError = error instanceof Error ? error.message : 'Unknown error';
		} finally {
			templatePreviewLoading = false;
		}
	}

	function handleTemplateCancelForm() {
		clearTemplateState();
	}

	async function handleAttachTemplateResource() {
		if (!templatePreviewUri || !selectedTemplate || !templatePreviewContent) return;

		isAttaching = true;

		try {
			const knownResource = mcpStore.resources.findResourceByUri(templatePreviewUri);

			if (knownResource) {
				if (!mcpStore.resources.isAttached(knownResource.uri)) {
					await mcpStore.attachResource(knownResource.uri);
				}

				toast.success(`Resource attached: ${knownResource.title || knownResource.name}`);
			} else {
				if (mcpStore.resources.isAttached(templatePreviewUri)) {
					toast.info('Resource already attached');
					handleOpenChange(false);

					return;
				}

				const resourceInfo: MCPResourceInfo = {
					name: templatePreviewUri.split('/').pop() || templatePreviewUri,
					serverName: selectedTemplate.serverName,
					uri: templatePreviewUri
				};
				const attachment = mcpStore.resources.addAttachment(resourceInfo);

				mcpStore.resources.updateAttachmentContent(attachment.id, templatePreviewContent);

				toast.success(`Resource attached: ${resourceInfo.name}`);
			}

			handleOpenChange(false);
		} catch (error) {
			console.error('Failed to attach template resource:', error);
		} finally {
			isAttaching = false;
		}
	}

	function handleResourceSelect(resource: MCPResourceInfo, shiftKey: boolean = false) {
		clearTemplateState();

		if (shiftKey && lastSelectedUri) {
			const allResources = getAllResourcesFlatInTreeOrder();
			const lastIndex = allResources.findIndex((r) => r.uri === lastSelectedUri);
			const currentIndex = allResources.findIndex((r) => r.uri === resource.uri);

			if (lastIndex !== -1 && currentIndex !== -1) {
				const start = Math.min(lastIndex, currentIndex);
				const end = Math.max(lastIndex, currentIndex);

				for (let i = start; i <= end; i++) {
					selectedResources.add(allResources[i].uri);
				}
			}
		} else {
			selectedResources.clear();
			selectedResources.add(resource.uri);
			lastSelectedUri = resource.uri;
		}
	}

	function handleResourceToggle(resource: MCPResourceInfo, checked: boolean) {
		clearTemplateState();

		if (checked) {
			selectedResources.add(resource.uri);
		} else {
			selectedResources.delete(resource.uri);
		}

		lastSelectedUri = resource.uri;
	}

	function getAllResourcesFlatInTreeOrder(): MCPResourceInfo[] {
		const allResources: MCPResourceInfo[] = [];
		const resourcesMap = mcpStore.resources.serverResources;

		for (const [serverName, serverRes] of resourcesMap.entries()) {
			for (const resource of serverRes.resources) {
				allResources.push({ ...resource, serverName });
			}
		}

		return allResources.sort((a, b) => {
			const aName = getResourceDisplayName(a);
			const bName = getResourceDisplayName(b);

			return aName.localeCompare(bName);
		});
	}

	async function handleAttach() {
		if (selectedResources.size === 0) return;

		isAttaching = true;

		try {
			const allResources = getAllResourcesFlatInTreeOrder();
			const resourcesToAttach = allResources.filter((r) => selectedResources.has(r.uri));

			for (const resource of resourcesToAttach) {
				await mcpStore.attachResource(resource.uri);
				onAttach?.(resource);
			}

			const count = resourcesToAttach.length;

			toast.success(
				count === 1
					? `Resource attached: ${resourcesToAttach[0].name}`
					: `${count} resources attached`
			);

			handleOpenChange(false);
		} catch (error) {
			console.error('Failed to attach resources:', error);
		} finally {
			isAttaching = false;
		}
	}

	const selectedTemplateUri = $derived(selectedTemplate?.uriTemplate ?? null);

	const hasTemplateResult = $derived(
		!!selectedTemplate && !!templatePreviewContent && !!templatePreviewUri
	);
</script>

<Dialog.Root onOpenChange={handleOpenChange} {open}>
	<Dialog.Content
		class="max-h-[80vh] md:max-w-4xl! w-full! overflow-hidden p-0"
		onOpenAutoFocus={(event) => deviceStore.isMobile && event.preventDefault()}
	>
		<Dialog.Header class="border-b {DIALOG_DIVIDER_CLASS} px-4 py-3" showCloseButton={false}>
			<Dialog.Title class="flex items-center gap-2">
				<span>MCP Resources</span>

				{#if totalCount > 0}
					<span class="text-body-sm font-normal text-muted-foreground">({totalCount})</span>
				{/if}
			</Dialog.Title>

			<Dialog.Description>
				Browse and attach resources from connected MCP servers to your chat context.
			</Dialog.Description>

			<!-- the body is flush with the dialog, so the corner close needs its own inset -->
			<Dialog.Close
				class="absolute top-0 right-0 rounded-xs opacity-70 ring-offset-background transition-opacity hover:opacity-100 focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus:outline-hidden max-md:top-1 max-md:right-1 {PANEL_CLOSE_MOBILE_CLASS}"
			>
				<X class="size-4" />

				<span class="sr-only">Close</span>
			</Dialog.Close>
		</Dialog.Header>

		<div class="flex h-125 min-w-0">
			<div class="w-72 shrink-0 overflow-y-auto border-r {DIALOG_DIVIDER_CLASS} p-4">
				<McpResourcesBrowser
					expandToUri={preSelectedUri}
					onSelect={handleResourceSelect}
					onTemplateSelect={handleTemplateSelect}
					onToggle={handleResourceToggle}
					{selectedTemplateUri}
					selectedUris={selectedResources}
				/>
			</div>

			<div class="min-w-0 flex-1 overflow-auto p-4">
				{#if selectedTemplate && !templatePreviewContent}
					<div class="flex h-full flex-col">
						<div class="mb-3 flex items-center gap-2">
							<Braces class="{ICON_CLASS_DEFAULT} text-muted-foreground" />

							<span class="text-label">
								{selectedTemplate.title || selectedTemplate.name}
							</span>
						</div>

						{#if selectedTemplate.description}
							<p class="mb-4 text-caption text-muted-foreground">
								{selectedTemplate.description}
							</p>
						{/if}

						<div class="mb-4 rounded-md border border-border/50 bg-muted/30 px-3 py-2">
							<p class="font-mono text-caption break-all text-muted-foreground">
								{selectedTemplate.uriTemplate}
							</p>
						</div>

						{#if templatePreviewLoading}
							<div class="flex flex-1 items-center justify-center">
								<Loader2 class="size-6 animate-spin text-muted-foreground" />
							</div>
						{:else if templatePreviewError}
							<div class="flex flex-1 flex-col items-center justify-center gap-2 text-fg-danger">
								<span class="text-body-sm">{templatePreviewError}</span>

								<Button
									onclick={() => {
										templatePreviewError = null;
									}}
									size="sm"
									variant="outline"
								>
									Try again
								</Button>
							</div>
						{:else}
							<McpResourceTemplateForm
								onCancel={handleTemplateCancelForm}
								onResolve={handleTemplateResolve}
								template={selectedTemplate}
							/>
						{/if}
					</div>
				{:else if hasTemplateResult}
					<!-- Template resolved: show preview -->
					<McpResourcePreview
						preloadedContent={templatePreviewContent}
						resource={{
							name: templatePreviewUri?.split('/').pop() || (templatePreviewUri ?? ''),
							serverName: selectedTemplate?.serverName || '',
							uri: templatePreviewUri ?? ''
						}}
					/>
				{:else if selectedResources.size === 1}
					{@const allResources = getAllResourcesFlatInTreeOrder()}
					{@const selectedResource = allResources.find((r) => selectedResources.has(r.uri))}

					<McpResourcePreview resource={selectedResource ?? null} />
				{:else if selectedResources.size > 1}
					<div class="flex flex-col gap-10">
						{#each getAllResourcesFlatInTreeOrder() as resource (resource.uri)}
							{#if selectedResources.has(resource.uri)}
								<McpResourcePreview {resource} />
							{/if}
						{/each}
					</div>
				{:else}
					<div class="flex h-full items-center justify-center text-body-sm text-muted-foreground">
						Select a resource to preview
					</div>
				{/if}
			</div>
		</div>

		<Dialog.Footer class="border-t {DIALOG_DIVIDER_CLASS} px-6 py-4">
			<Button onclick={() => handleOpenChange(false)} variant="outline">Cancel</Button>

			{#if hasTemplateResult}
				<Button disabled={isAttaching} onclick={handleAttachTemplateResource}>
					{#if isAttaching}
						<Loader2 class="mr-2 {ICON_CLASS_DEFAULT} animate-spin" />
					{:else}
						<Plus class="mr-2 {ICON_CLASS_DEFAULT}" />
					{/if}

					Attach Resource
				</Button>
			{:else}
				<Button disabled={selectedResources.size === 0 || isAttaching} onclick={handleAttach}>
					{#if isAttaching}
						<Loader2 class="mr-2 {ICON_CLASS_DEFAULT} animate-spin" />
					{:else}
						<Plus class="mr-2 {ICON_CLASS_DEFAULT}" />
					{/if}

					Attach {selectedResources.size > 0 ? `(${selectedResources.size})` : 'Resource'}
				</Button>
			{/if}
		</Dialog.Footer>
	</Dialog.Content>
</Dialog.Root>
