<script lang="ts">
	import '#lib/styles/katex-custom.scss';
	import { getHtmlBlockProcessor } from './markdown-processor';
	import { Markdown } from '@ggml-org/llama-ui/app/markdown';
	import { MarkdownCopyKind, MarkdownStreamingBlockKind } from '@ggml-org/llama-ui/enums';
	import {
		ActionIconCopyToClipboard,
		CodeBlockActions,
		DialogCodePreview,
		DialogMermaidPreview
	} from '#lib/components/app/index.ts';
	import { SETTINGS_KEYS } from '#lib/constants/index.ts';
	import { AttachmentType, ColorMode } from '#lib/enums/index.ts';
	import { createStickToBottom } from '#lib/hooks/use-stick-to-bottom.svelte.ts';
	import { mediaGalleryStore, settingsStore } from '#lib/stores/index.ts';
	import type { DatabaseMessageExtra } from '#lib/types/database.js';
	import { copyCodeToClipboard, copyToClipboard, loadHighlightTheme } from '#lib/utils/index.ts';
	import { mode } from 'mode-watcher';

	interface Props {
		attachments?: DatabaseMessageExtra[];
		content: string;
		class?: string;
		disableMath?: boolean;
		/** Render raw HTML found in the markdown (sanitized) instead of escaping it. */
		allowHtml?: boolean;
	}

	let {
		allowHtml = false,
		attachments,
		class: className = '',
		content,
		disableMath = false
	}: Props = $props();

	const DEFAULT_PREVIEW_LANGUAGE = 'text';
	const FULL_HEIGHT_CLASS = 'full-height-code-blocks';
	const INCOMPLETE_DIAGRAM_LABEL = 'Diagram incomplete';
	const ATTACHMENT_KEY_SEPARATOR = '\n';

	let previewDialogOpen = $state(false);
	let previewCode = $state('');
	let previewLanguage = $state(DEFAULT_PREVIEW_LANGUAGE);
	let diagramPreviewOpen = $state(false);
	let diagramPreviewSvgHtml = $state('');

	// Follows the code that streams into a fixed-height block.
	const streamingScroll = createStickToBottom();
	let keptAttachments: DatabaseMessageExtra[] | undefined;
	let keptAttachmentsKey = '';

	// The same attachments in a new array keep the processor, so the component keeps its finished blocks
	const processor = $derived.by(() => {
		const key = (attachments ?? [])
			.map(
				(extra) =>
					`${extra.type}:${extra.name}:${'base64Url' in extra ? extra.base64Url.length : 0}`
			)
			.join(ATTACHMENT_KEY_SEPARATOR);

		if (!keptAttachments || key !== keptAttachmentsKey) {
			keptAttachments = attachments;
			keptAttachmentsKey = key;
		}

		return getHtmlBlockProcessor({ attachments: keptAttachments, disableMath });
	});
	const surfaceClass = $derived(
		settingsStore.config[SETTINGS_KEYS.FULL_HEIGHT_BLOCKS]
			? `${className} ${FULL_HEIGHT_CLASS}`
			: className
	);

	function copy(text: string, kind: MarkdownCopyKind) {
		return kind === MarkdownCopyKind.CODE ? copyCodeToClipboard(text) : copyToClipboard(text);
	}

	function openCodePreview(code: string, language: string) {
		previewCode = code;
		previewLanguage = language;
		previewDialogOpen = true;
	}

	function openDiagramPreview(svgHtml: string) {
		diagramPreviewSvgHtml = svgHtml;
		diagramPreviewOpen = true;
	}

	function updateDiagramPreview(svgHtml: string) {
		if (diagramPreviewOpen) diagramPreviewSvgHtml = svgHtml;
	}

	function handlePreviewDialogOpenChange(open: boolean) {
		previewDialogOpen = open;

		if (!open) {
			previewCode = '';
			previewLanguage = DEFAULT_PREVIEW_LANGUAGE;
		}
	}

	function handleDiagramPreviewOpenChange(open: boolean) {
		diagramPreviewOpen = open;

		if (!open) diagramPreviewSvgHtml = '';
	}

	// an attachment's image opens the conversation's slideshow at it
	function handleClick(event: MouseEvent): boolean {
		const image = (event.target as HTMLElement).closest('img');
		const attachment =
			image &&
			attachments?.find(
				(extra) =>
					extra.type === AttachmentType.IMAGE && extra.base64Url === image.getAttribute('src')
			);

		if (!attachment) return false;

		event.preventDefault();
		mediaGalleryStore.show(attachment);

		return true;
	}

	$effect(() => {
		loadHighlightTheme(mode.current === ColorMode.DARK);
	});
</script>

<Markdown
	{allowHtml}
	class={surfaceClass}
	{content}
	{copy}
	{disableMath}
	onCodePreview={openCodePreview}
	onDiagramPreview={openDiagramPreview}
	onDiagramPreviewUpdate={updateDiagramPreview}
	onclick={handleClick}
	{processor}
	{streamingScroll}
>
	{#snippet streamingActions(block, kind)}
		{#if kind === MarkdownStreamingBlockKind.CODE}
			<CodeBlockActions
				code={block.code}
				disabled
				language={block.language || DEFAULT_PREVIEW_LANGUAGE}
				onPreview={openCodePreview}
			/>
		{:else}
			<ActionIconCopyToClipboard
				ariaLabel={INCOMPLETE_DIAGRAM_LABEL}
				canCopy={false}
				text={block.code}
			/>
		{/if}
	{/snippet}
</Markdown>

<DialogCodePreview
	code={previewCode}
	language={previewLanguage}
	onOpenChange={handlePreviewDialogOpenChange}
	open={previewDialogOpen}
/>

<DialogMermaidPreview
	onOpenChange={handleDiagramPreviewOpenChange}
	open={diagramPreviewOpen}
	svgHtml={diagramPreviewSvgHtml}
/>
