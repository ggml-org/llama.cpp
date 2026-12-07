<script lang="ts">
	import {
		editFileDiffStats,
		parseEditFileMeta,
		parseEditFileTitleMeta
	} from './parsers/edit-file';
	import ToolCallBlock from './ToolCallBlock.svelte';
	import ToolCallTitle from './ToolCallTitle.svelte';
	import { XCircle } from '@lucide/svelte';
	import { SyntaxHighlightedCode } from '#lib/components/app/index.ts';
	import {
		MAX_HEIGHT_CODE_BLOCK,
		RESULT_STAT_SEPARATOR,
		SETTINGS_KEYS
	} from '#lib/constants/index.ts';
	import { AgenticSectionType, FileTypeText } from '#lib/enums/index.ts';
	import { settingsStore, toolsStore } from '#lib/stores/index.ts';
	import type { AgenticSection } from '#lib/types/index.ts';
	import {
		abbreviateHome,
		computeLineDiff,
		formatJsonPretty,
		prefixFor
	} from '#lib/utils/index.ts';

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

	const editFileMeta = $derived(parseEditFileTitleMeta(section));
	// body-only: the full meta parses the embedded edit strings, and these two
	// deriveds are read solely from the children snippet, which renders only
	// while the block is expanded
	const editFileBody = $derived(parseEditFileMeta(section));
	const home = $derived(toolsStore.serverHome);
	const editDiffs = $derived(
		(editFileBody?.edits ?? []).map((edit) => computeLineDiff(edit.oldText, edit.newText))
	);

	// Lines added and removed, for the title once the edit has applied. The
	// title always renders and sections are rebuilt on every streamed chunk,
	// so the parse and diff are remembered per call instead of re-run each time.
	const diffStats = $derived(
		section.type === AgenticSectionType.TOOL_CALL && section.toolResult
			? editFileDiffStats(section)
			: null
	);
</script>

<ToolCallBlock {isStreaming} meta={editFileMeta} {onToggle} {open} {section}>
	{#snippet titleSnippet(phrase)}
		<ToolCallTitle
			label={phrase.label}
			target={abbreviateHome(editFileMeta?.filePath ?? '', home)}
			targetTitle={editFileMeta?.filePath}
		>
			{#if diffStats}
				<span class="shrink-0 font-mono text-caption">
					<span class="text-fg-success">+{diffStats.added}</span>

					<span class="text-fg-danger">-{diffStats.removed}</span>
				</span>
			{/if}

			{#if editFileMeta?.errorMessage}
				<span class="shrink-0 text-caption italic text-muted-foreground/70">(failed)</span>
			{/if}
		</ToolCallTitle>
	{/snippet}

	{#snippet children(_meta, ctx)}
		{#if editFileBody?.errorMessage}
			<div
				class="flex items-start gap-2 rounded bg-surface-danger p-2 text-caption text-fg-danger italic"
			>
				<XCircle class="mt-0.5 size-icon-xs shrink-0" />

				<span>{editFileBody.errorMessage}</span>
			</div>
		{:else if editFileBody?.edits.length}
			{#each editDiffs as diffLines, ei (ei)}
				<div class={ei === 0 ? '' : 'mt-3'}>
					<div class="mb-1.5 text-caption text-muted-foreground/70 italic">
						Edit {ei + 1}&nbsp;of&nbsp;{editFileBody.edits.length}
					</div>

					<div
						style:max-height={fullHeightBlocks ? undefined : MAX_HEIGHT_CODE_BLOCK}
						class="diff-block"
					>
						<div class="diff-pre">
							{#each diffLines as line, li (li)}
								<div class="diff-line diff-{line.kind}">
									<span class="diff-old-num">{line.oldLine ?? ''}</span>

									<span class="diff-marker">{prefixFor(line.kind)}</span>

									<span class="diff-new-num">{line.newLine ?? ''}</span>

									<span class="diff-text">{line.text || ' '}</span>
								</div>
							{/each}
						</div>
					</div>
				</div>
			{/each}

			<div class="mt-1.5 text-caption text-muted-foreground/70 italic">
				{#if editFileBody.resultMessage}
					{editFileBody.resultMessage}{editFileBody.editsApplied != null
						? RESULT_STAT_SEPARATOR
						: ''}{/if}

				{#if editFileBody.editsApplied != null}
					<span class="font-mono">{editFileBody.editsApplied}</span>
					{editFileBody.editsApplied === 1 ? 'edit' : 'edits'}&nbsp;applied
				{/if}
			</div>
		{:else if section.toolArgs}
			<!-- no usable edits: not streamed yet, or a same-named tool with other arg names -->
			<SyntaxHighlightedCode
				code={formatJsonPretty(section.toolArgs)}
				language={FileTypeText.JSON}
				maxHeight={fullHeightBlocks ? undefined : MAX_HEIGHT_CODE_BLOCK}
				streaming={ctx.isCodeStreaming}
			/>
		{:else if ctx.isStreaming}
			<div class="rounded bg-muted/20 p-2 text-caption text-muted-foreground/70 italic">
				Receiving arguments...
			</div>
		{:else}
			<div class="rounded bg-muted/20 p-2 text-caption text-muted-foreground/70 italic">
				No edits
			</div>
		{/if}
	{/snippet}
</ToolCallBlock>

<style>
	.diff-block {
		overflow: auto;
		border-radius: 0.75rem;
		border-width: 1px;
		border-color: color-mix(in oklch, var(--line-default) 30%, transparent);
		background: var(--surface-code);
		box-shadow: 0 1px 2px 0 rgb(0 0 0 / 0.05);
	}

	:global(.dark) .diff-block {
		border-color: color-mix(in oklch, var(--line-default) 20%, transparent);
	}

	/* Each row is a 4-column grid: old-line#, marker, new-line#, text.
	 * The gutters stay fixed-width so the text column lines up unversally. */
	.diff-line {
		display: grid;
		grid-template-columns: 3.25rem 1.5rem 3.25rem 1fr;
		font-family: var(--font-mono);
		font-size: 11px;
		line-height: 1.65;
		align-items: stretch;
	}

	.diff-old-num,
	.diff-new-num {
		text-align: right;
		padding-right: 0.5rem;
		user-select: none;
		color: color-mix(in oklch, var(--fg-muted) 70%, transparent);
		font-variant-numeric: tabular-nums;
	}

	.diff-marker {
		text-align: center;
		color: color-mix(in oklch, var(--fg-muted) 70%, transparent);
		user-select: none;
	}

	.diff-line.diff-add {
		background-color: #f0fff4;
		color: #22863a;
	}
	.diff-line.diff-add .diff-new-num,
	.diff-line.diff-add .diff-marker {
		color: #22863a;
	}

	.diff-line.diff-remove {
		background-color: #ffeef0;
		color: #b31d28;
	}
	.diff-line.diff-remove .diff-old-num,
	.diff-line.diff-remove .diff-marker {
		color: #b31d28;
	}

	.diff-line.diff-add .diff-old-num,
	.diff-line.diff-remove .diff-new-num {
		/* Empty gutter columns for add/remove rows mirror git unification
		 * (added lines don't have an old number, removed lines don't have a
		 * new number). Keep them visible so columns stay aligned across
		 * mixed rows. */
		opacity: 0;
	}

	.diff-text {
		padding-left: 0.4rem;
		padding-right: 0.5rem;
		white-space: pre;
		overflow-x: auto;
		min-width: 0;
	}

	:global(.dark) .diff-line.diff-add {
		background-color: #033a16;
		color: #aff5b4;
	}
	:global(.dark) .diff-line.diff-add .diff-new-num,
	:global(.dark) .diff-line.diff-add .diff-marker {
		color: #aff5b4;
	}
	:global(.dark) .diff-line.diff-remove {
		background-color: #67060c;
		color: #ffdcd7;
	}
	:global(.dark) .diff-line.diff-remove .diff-old-num,
	:global(.dark) .diff-line.diff-remove .diff-marker {
		color: #ffdcd7;
	}
</style>
