<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import * as Dialog from '@ggml-org/llama-ui/ui/dialog';
	import { Download } from '@lucide/svelte';
	import { ActionIconCopyToClipboard, SyntaxHighlightedCode } from '#lib/components/app/index.ts';
	import { MIME_TYPE_SUBSTRINGS } from '#lib/constants/index.ts';
	import { MimeTypeText } from '#lib/enums/index.ts';
	import { DEFAULT_RESOURCE_FILENAME } from '#lib/extensions/mcp/constants/index.ts';
	import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
	import {
		downloadResourceContent,
		isCodeResource,
		isImageResource
	} from '#lib/extensions/mcp/utils.ts';
	import { deviceStore } from '#lib/stores/index.ts';
	import type { DatabaseMessageExtraMcpResource } from '#lib/types/index.ts';
	import { getLanguageFromFilename } from '#lib/utils/index.ts';

	interface Props {
		open: boolean;
		onOpenChange?: (open: boolean) => void;
		extra: DatabaseMessageExtraMcpResource;
	}

	let { extra, onOpenChange, open = $bindable() }: Props = $props();

	const serverName = $derived(mcpStore.getServerDisplayName(extra.serverName));
	const favicon = $derived(mcpStore.getServerFavicon(extra.serverName));

	function getLanguage(): string {
		if (extra.mimeType?.includes(MIME_TYPE_SUBSTRINGS.JSON)) return MIME_TYPE_SUBSTRINGS.JSON;

		if (extra.mimeType?.includes(MIME_TYPE_SUBSTRINGS.JAVASCRIPT))
			return MIME_TYPE_SUBSTRINGS.JAVASCRIPT;

		if (extra.mimeType?.includes(MIME_TYPE_SUBSTRINGS.TYPESCRIPT))
			return MIME_TYPE_SUBSTRINGS.TYPESCRIPT;

		const name = extra.name || extra.uri || '';

		return getLanguageFromFilename(name) || 'plaintext';
	}

	function handleDownload() {
		if (!extra.content) return;

		downloadResourceContent(
			extra.content,
			extra.mimeType || MimeTypeText.PLAIN,
			extra.name || DEFAULT_RESOURCE_FILENAME
		);
	}
</script>

<Dialog.Root bind:open {onOpenChange}>
	<Dialog.Content
		class="grid max-h-[90vh] max-w-5xl overflow-hidden p-4 sm:w-auto sm:max-w-6xl"
		onOpenAutoFocus={(event) => deviceStore.isMobile && event.preventDefault()}
	>
		<Dialog.Header>
			<Dialog.Title class="pr-8">{extra.name}</Dialog.Title>

			<Dialog.Description>
				<div class="flex items-center gap-2">
					<span class="text-caption text-muted-foreground">{extra.uri}</span>

					{#if serverName}
						<span class="flex items-center gap-1 text-caption text-muted-foreground">
							·
							{#if favicon}
								<img
									alt=""
									class="size-3 shrink-0 rounded-sm"
									onerror={(e) => {
										(e.currentTarget as HTMLImageElement).style.display = 'none';
									}}
									src={favicon}
								/>
							{/if}
							{serverName}
						</span>
					{/if}

					{#if extra.mimeType}
						<span class="rounded bg-muted px-1.5 py-0.5 text-caption">{extra.mimeType}</span>
					{/if}
				</div>
			</Dialog.Description>
		</Dialog.Header>

		<div class="flex items-center justify-end gap-1">
			<ActionIconCopyToClipboard
				ariaLabel="Copy content"
				canCopy={!!extra.content}
				text={extra.content}
			/>

			<Button
				class="size-7 p-0"
				disabled={!extra.content}
				onclick={handleDownload}
				size="sm"
				title="Download content"
				variant="ghost"
			>
				<Download class="size-icon-md" />
			</Button>
		</div>

		<div class="overflow-auto">
			{#if isImageResource(extra.mimeType, extra.uri) && extra.content}
				<div class="flex items-center justify-center">
					<img
						alt={extra.name}
						class="max-h-[70vh] max-w-full rounded object-contain"
						src={extra.content.startsWith('data:')
							? extra.content
							: `data:${extra.mimeType || 'image/png'};base64,${extra.content}`}
					/>
				</div>
			{:else if isCodeResource(extra.mimeType, extra.uri) && extra.content}
				<SyntaxHighlightedCode code={extra.content} language={getLanguage()} maxHeight="70vh" />
			{:else if extra.content}
				<pre
					class="max-h-[70vh] overflow-auto rounded-md border bg-muted/30 p-4 font-mono text-body-sm break-words whitespace-pre-wrap">{extra.content}</pre>
			{:else}
				<div class="py-8 text-center text-body-sm text-muted-foreground">No content available</div>
			{/if}
		</div>
	</Dialog.Content>
</Dialog.Root>
