<script lang="ts">
	import { parseRunJavascriptMeta } from './parsers/run-javascript';
	import ToolCallBlock from './ToolCallBlock.svelte';
	import { Terminal, XCircle } from '@lucide/svelte';
	import { SyntaxHighlightedCode } from '#lib/components/app/index.ts';
	import { MAX_HEIGHT_CODE_BLOCK, SETTINGS_KEYS } from '#lib/constants/index.ts';
	import { FileTypeText } from '#lib/enums/index.ts';
	import { settingsStore } from '#lib/stores/index.ts';
	import type { AgenticSection } from '#lib/types/index.ts';

	interface Props {
		section: AgenticSection;
		open: boolean;
		isStreaming: boolean;
		onToggle?: () => void;
	}

	let { isStreaming, onToggle, open, section }: Props = $props();

	const fullHeightBlocks = $derived(
		Boolean(settingsStore.config[SETTINGS_KEYS.FULL_HEIGHT_BLOCKS])
	);

	const runJsMeta = $derived(parseRunJavascriptMeta(section));
</script>

<ToolCallBlock {isStreaming} meta={runJsMeta} {onToggle} {open} {section}>
	{#snippet children(meta, ctx)}
		{#if ctx.isPending}
			<div class="rounded bg-muted/20 p-2 text-caption text-muted-foreground/70 italic">
				Running...
			</div>
		{:else if meta?.errorMessage}
			<div
				class="flex items-start gap-2 rounded bg-surface-danger p-2 text-caption text-fg-danger italic"
			>
				<XCircle class="mt-0.5 size-icon-xs shrink-0" />

				<span>{meta.errorMessage}</span>
			</div>

			<div class="mt-3">
				<SyntaxHighlightedCode
					code={meta.code}
					language={FileTypeText.JAVASCRIPT}
					maxHeight={fullHeightBlocks ? undefined : MAX_HEIGHT_CODE_BLOCK}
					streaming={ctx.isCodeStreaming}
				/>
			</div>
		{:else if meta}
			<SyntaxHighlightedCode
				code={meta.code}
				language={FileTypeText.JAVASCRIPT}
				maxHeight={fullHeightBlocks ? undefined : MAX_HEIGHT_CODE_BLOCK}
				streaming={ctx.isCodeStreaming}
			/>

			<div class="mb-2 mt-3 flex items-center gap-2 text-caption text-muted-foreground/70">
				<Terminal class="size-icon-xs" />

				<span>Console</span>

				{#if meta.timeoutMs != null}
					<span class="font-mono">&middot;&nbsp;timeout&nbsp;{meta.timeoutMs}&nbsp;ms</span>
				{/if}
			</div>

			{#if section.toolResult}
				<div class="mt-1">
					<SyntaxHighlightedCode
						code={section.toolResult}
						language={FileTypeText.JAVASCRIPT}
						maxHeight={fullHeightBlocks ? undefined : MAX_HEIGHT_CODE_BLOCK}
					/>
				</div>
			{:else}
				<div class="rounded bg-muted/20 p-2 text-caption text-muted-foreground/70 italic">
					No output
				</div>
			{/if}
		{/if}
	{/snippet}
</ToolCallBlock>
