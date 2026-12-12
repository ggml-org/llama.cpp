<script lang="ts">
	import { getResourceBlobContent, getResourceTextContent } from '@ggml-org/llama-mcp';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { AlertCircle, Download, FileText, Loader2 } from '@lucide/svelte';
	import { ActionIconCopyToClipboard } from '#lib/components/app/index.ts';
	import { ICON_CLASS_DEFAULT } from '#lib/constants/index.ts';
	import { MimeTypeApplication, MimeTypeText } from '#lib/enums/index.ts';
	import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
	import type { MCPResourceContent, MCPResourceInfo } from '#lib/extensions/mcp/types.ts';
	import { downloadResourceContent, isImageMimeType } from '#lib/extensions/mcp/utils.ts';
	import { createBase64DataUrl } from '#lib/utils/index.ts';

	interface Props {
		resource: MCPResourceInfo | null;
		/** Pre-loaded content (e.g., from template resolution). Skips store fetch when provided. */
		preloadedContent?: MCPResourceContent[] | null;
		class?: string;
	}

	let { class: className, preloadedContent, resource }: Props = $props();

	let content = $state<MCPResourceContent[] | null>(null);
	let isLoading = $state(false);
	let error = $state<string | null>(null);

	$effect(() => {
		if (resource) {
			if (preloadedContent) {
				content = preloadedContent;
				isLoading = false;
				error = null;
			} else {
				loadContent(resource.uri);
			}
		} else {
			content = null;
			error = null;
		}
	});

	async function loadContent(uri: string) {
		isLoading = true;
		error = null;

		try {
			const result = await mcpStore.readResource(uri);

			if (result) {
				content = result;
			} else {
				error = 'Failed to load resource content';
			}
		} catch (e) {
			error = e instanceof Error ? e.message : 'Unknown error';
		} finally {
			isLoading = false;
		}
	}

	function handleDownload() {
		const text = getResourceTextContent(content);

		if (!text || !resource) return;

		downloadResourceContent(
			text,
			resource.mimeType || MimeTypeText.PLAIN,
			resource.name || 'resource.txt'
		);
	}
</script>

<div class={['flex flex-col gap-3', className]}>
	{#if !resource}
		<div class="flex flex-col items-center justify-center gap-2 py-8 text-muted-foreground">
			<FileText class="size-8 opacity-50" />

			<span class="text-body-sm">Select a resource to preview</span>
		</div>
	{:else}
		<div class="flex items-start justify-between gap-2">
			<div class="min-w-0 flex-1">
				<h3 class="truncate font-medium">{resource.title || resource.name}</h3>

				<p class="truncate text-caption text-muted-foreground">{resource.uri}</p>

				{#if resource.description}
					<p class="mt-1 text-body-sm text-muted-foreground">{resource.description}</p>
				{/if}
			</div>

			<div class="flex items-center gap-1">
				<ActionIconCopyToClipboard
					ariaLabel="Copy content"
					canCopy={!isLoading && !!getResourceTextContent(content)}
					text={getResourceTextContent(content)}
				/>

				<Button
					class="size-7 p-0"
					disabled={isLoading || !getResourceTextContent(content)}
					onclick={handleDownload}
					size="sm"
					title="Download content"
					variant="ghost"
				>
					<Download class="size-icon-md" />
				</Button>
			</div>
		</div>

		<div class="min-h-50 overflow-auto rounded-md border bg-muted/30 p-3 break-all">
			{#if isLoading}
				<div class="flex items-center justify-center py-8">
					<Loader2 class="size-6 animate-spin text-muted-foreground" />
				</div>
			{:else if error}
				<div class="flex flex-col items-center justify-center gap-2 py-8 text-fg-danger">
					<AlertCircle class="size-6" />

					<span class="text-body-sm">{error}</span>
				</div>
			{:else if content}
				{@const textContent = getResourceTextContent(content)}
				{@const blobContent = getResourceBlobContent(content)}

				{#if textContent}
					<pre class="font-mono text-caption break-words whitespace-pre-wrap">{textContent}</pre>
				{/if}

				{#each blobContent as blob (blob.uri)}
					{#if isImageMimeType(blob.mimeType ?? MimeTypeApplication.OCTET_STREAM)}
						<img
							alt="Resource content"
							class="max-w-full rounded"
							src={createBase64DataUrl(
								blob.mimeType ?? MimeTypeApplication.OCTET_STREAM,
								blob.blob
							)}
						/>
					{:else}
						<div
							class="flex items-center gap-2 rounded bg-muted p-2 text-body-sm text-muted-foreground"
						>
							<FileText class={ICON_CLASS_DEFAULT} />

							<span>Binary content ({blob.mimeType || 'unknown type'})</span>
						</div>
					{/if}
				{/each}

				{#if !textContent && blobContent.length === 0}
					<div class="py-4 text-center text-body-sm text-muted-foreground">
						No content available
					</div>
				{/if}
			{/if}
		</div>

		{#if resource.mimeType || resource.annotations}
			<div class="flex flex-wrap gap-2 text-caption text-muted-foreground">
				{#if resource.mimeType}
					<span class="rounded bg-muted px-1.5 py-0.5">{resource.mimeType}</span>
				{/if}

				{#if resource.annotations?.priority !== undefined}
					<span class="rounded bg-muted px-1.5 py-0.5">
						Priority: {resource.annotations.priority}
					</span>
				{/if}

				<span class="rounded bg-muted px-1.5 py-0.5">
					Server: {resource.serverName}
				</span>
			</div>
		{/if}
	{/if}
</div>
