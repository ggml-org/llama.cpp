<script lang="ts" module>
	import { createBlockProcessor, type HtmlBlockProcessor } from '#lib/markdown/processor.js';
	import type { ScrollFollower } from '#lib/components/app/markdown/types.js';
	import {
		BooleanString,
		MarkdownCopyKind,
		MarkdownStreamingBlockKind
	} from '#lib/enums/index.js';

	const DATA_URL_PREFIX = 'data:';
	const BLOCK_ID_PREFIX = 'block';
	// with no new text for this long, the parser closes what it kept open
	const FINISH_DELAY_MS = 300;
	const MATH_SKELETON_DELAY_MS = 1000;
	/** What stands for a diagram that is still being written. */
	const STREAMING_PLACEHOLDER = {
		MERMAID: 'Generating diagram...',
		SVG: 'Rendering svg...'
	} as const;
	const ownProcessors = new Map<boolean, HtmlBlockProcessor>();

	// the passes alone, for an app that adds none
	function ownProcessor(disableMath: boolean): HtmlBlockProcessor {
		let processor = ownProcessors.get(disableMath);

		if (!processor) {
			processor = createBlockProcessor({ disableMath });
			ownProcessors.set(disableMath, processor);
		}

		return processor;
	}
</script>

<script lang="ts">
	import { type HtmlBlock, MdsvexBlocks } from '#lib/markdown/blocks.js';
	import {
		detectIncompleteCodeBlock,
		type IncompleteCodeBlock,
		splitGluedClosingCodeFences
	} from '#lib/markdown/code-fences.js';
	import {
		MARKDOWN_CLASS,
		MARKDOWN_DATA_ATTRS,
		MARKDOWN_SELECTOR,
		MERMAID_BLOCK_CLASS,
		MERMAID_LANGUAGE,
		SVG
	} from '#lib/markdown/constants/index.js';
	import { getCodeInfoFromTarget } from '#lib/markdown/dom/code-info.js';
	import {
		getDiagramButtonAction,
		renderMermaidDiagrams,
		renderSvgDiagrams,
		toggleDiagramSource
	} from '#lib/markdown/dom/diagrams.js';
	import { getImageErrorFallbackHtml } from '#lib/markdown/dom/image-error-fallback.js';
	import { sanitizeSvg } from '#lib/markdown/dom/sanitize-svg.js';
	import { mountSvgShadow } from '#lib/markdown/dom/svg-shadow.js';
	import { preprocessLaTeX } from '#lib/markdown/latex-protection.js';
	import { escapeHtml, LINE_BREAK_HTML, NEWLINE_REGEX } from '#lib/markdown/text.js';
	import { renderParsedBlock } from '#lib/markdown/render.js';
	import MarkdownSurface from '#lib/components/app/markdown/MarkdownSurface.svelte';
	import { highlightCode } from '#lib/utils/index.js';
	import { CODE_BLOCK, CODE_BLOCK_CLASS } from '#lib/constants/index.js';
	import { Skeleton } from '#lib/components/ui/skeleton/index.js';
	import { onDestroy, type Snippet } from 'svelte';
	import { SvelteMap } from 'svelte/reactivity';

	interface Props {
		content: string;
		class?: string;
		disableMath?: boolean;
		/** Render raw HTML found in the markdown (sanitized) instead of escaping it. */
		allowHtml?: boolean;
		/** The passes that finish a block, when the app adds its own to them. */
		processor?: HtmlBlockProcessor;
		/** Writes to the clipboard. An app gives its own to tell the user about it. */
		copy?: (text: string, kind: MarkdownCopyKind) => Promise<unknown>;
		/** A click the app handles itself: true keeps the component from handling it. */
		onclick?: (event: MouseEvent) => boolean | void;
		/** The preview button of a code block was pressed. */
		onCodePreview?: (code: string, language: string) => void;
		/** A diagram was pressed, to zoom it. */
		onDiagramPreview?: (svgHtml: string) => void;
		/** A new render of the pressed diagram, while it still streams. It must not open anything. */
		onDiagramPreviewUpdate?: (svgHtml: string) => void;
		/** The buttons in the header of a block that is still streaming. */
		streamingActions?: Snippet<[IncompleteCodeBlock, MarkdownStreamingBlockKind]>;
		/** Keeps the end of a streaming code block in view. */
		streamingScroll?: ScrollFollower;
	}

	interface MarkdownBlock {
		id: string;
		html: string;
	}

	let {
		allowHtml = false,
		class: className = '',
		content,
		copy = (text) => navigator.clipboard.writeText(text),
		disableMath = false,
		onclick,
		onCodePreview,
		onDiagramPreview,
		onDiagramPreviewUpdate,
		processor,
		streamingActions,
		streamingScroll
	}: Props = $props();

	let containerRef = $state<HTMLDivElement>();
	let renderedBlocks = $state<MarkdownBlock[]>([]);
	let fallbackHtml = $state('');
	let incompleteCodeBlock = $state<IncompleteCodeBlock | null>(null);
	let mathPending = $state(false);
	// a short formula closes before its placeholder would be seen
	let mathSkeletonVisible = $state(false);

	$effect(() => {
		if (!mathPending) return;

		const timer = setTimeout(() => (mathSkeletonVisible = true), MATH_SKELETON_DELAY_MS);

		return () => {
			clearTimeout(timer);
			mathSkeletonVisible = false;
		};
	});
	const streamingSvgCode = $derived.by(() => {
		const block = incompleteCodeBlock;

		if (!block) return null;

		if (block.language === SVG.LANGUAGE) return block.code;

		if (block.language === SVG.XML_LANGUAGE && block.code.trimStart().startsWith(SVG.TAG_PREFIX))
			return block.code;

		return null;
	});
	const liveSvgHtml = $derived(streamingSvgCode !== null ? sanitizeSvg(streamingSvgCode) : '');

	// Derived rather than called inline in the template so it only recomputes when
	// the block actually changes. Auto-detection is disabled while streaming: it
	// costs ~38ms a call and re-guesses the language on every chunk.
	const streamingLanguage = $derived(incompleteCodeBlock?.language || CODE_BLOCK.DEFAULT_LANGUAGE);
	const streamingCodeHtml = $derived(
		incompleteCodeBlock
			? highlightCode(incompleteCodeBlock.code, streamingLanguage, false)
			: ''
	);
	const streamingBlockKind = $derived.by((): MarkdownStreamingBlockKind => {
		if (incompleteCodeBlock?.language === MERMAID_LANGUAGE) return MarkdownStreamingBlockKind.MERMAID;

		return streamingSvgCode !== null
			? MarkdownStreamingBlockKind.SVG
			: MarkdownStreamingBlockKind.CODE;
	});
	let svgPreviewLive = $state(false);
	let streamingSvgHost = $state<HTMLDivElement | null>(null);

	// The app gets each new render of the streaming svg it was asked to show
	$effect(() => {
		if (svgPreviewLive && liveSvgHtml) onDiagramPreviewUpdate?.(liveSvgHtml);
	});

	// Mount the streaming svg into its shadow host on every chunk so it renders live
	$effect(() => {
		if (streamingSvgHost) mountSvgShadow(streamingSvgHost, liveSvgHtml, SVG.INLINE_SHADOW_STYLE);
	});

	let streamingCodeScrollContainer = $state<HTMLDivElement>();

	let pendingMarkdown: string | null = null;
	let isProcessing = false;

	// Per-instance cache of each parsed block's final HTML, so a block that did not change is not transformed again
	// Garbage collected when component is destroyed (on conversation change)
	const transformCache = new SvelteMap<string, string>();
	let previousContent = '';
	let cacheProcessor: HtmlBlockProcessor | undefined;
	// counts the renders, so a slow one does not replace a newer one
	let renderCount = 0;

	let parsedBlocks: MdsvexBlocks | null = null;
	let parsedBlocksKey = '';
	let finishTimer: ReturnType<typeof setTimeout> | undefined;

	/**
	 * Runs each block the parser wrote through the sanitizer and the passes.
	 * A block whose HTML did not change comes from the cache.
	 */
	async function transformBlocks(blocks: readonly HtmlBlock[]): Promise<MarkdownBlock[]> {
		const blockProcessor = cacheProcessor ?? processor ?? ownProcessor(disableMath);
		const nextBlocks: MarkdownBlock[] = [];

		for (const block of blocks) {
			let html = transformCache.get(block.html);

			if (html === undefined) {
				html = await renderParsedBlock(block.html, blockProcessor);
				transformCache.set(block.html, html);
			}

			nextBlocks.push({ html, id: `${BLOCK_ID_PREFIX}-${block.idx}` });
		}

		return nextBlocks;
	}

	/**
	 * Removes click event listeners from copy and preview buttons.
	 * Called on component destroy.
	 */
	function cleanupEventListeners() {
		if (!containerRef) return;

		const copyButtons = containerRef.querySelectorAll<HTMLButtonElement>(MARKDOWN_SELECTOR.COPY_BTN);
		const previewButtons = containerRef.querySelectorAll<HTMLButtonElement>(MARKDOWN_SELECTOR.PREVIEW_BTN);

		for (const button of copyButtons) {
			button.removeEventListener('click', handleCopyClick);
		}

		for (const button of previewButtons) {
			button.removeEventListener('click', handlePreviewClick);
		}
	}

	/**
	 * Handles click events on copy buttons within code blocks.
	 * Copies the raw code content to the clipboard.
	 * @param event - The click event from the copy button
	 */
	async function handleCopyClick(event: Event) {
		event.preventDefault();
		event.stopPropagation();

		const target = event.currentTarget as HTMLButtonElement | null;

		if (!target) {
			return;
		}

		const info = getCodeInfoFromTarget(target);

		if (!info) {
			return;
		}

		try {
			await copy(info.rawCode, MarkdownCopyKind.CODE);
		} catch (error) {
			console.error('Failed to copy code:', error);
		}
	}

	/**
	 * Handles click events on preview buttons within HTML code blocks.
	 * Opens a preview dialog with the rendered HTML content.
	 * @param event - The click event from the preview button
	 */
	function handlePreviewClick(event: Event) {
		event.preventDefault();
		event.stopPropagation();

		const target = event.currentTarget as HTMLButtonElement | null;

		if (!target) {
			return;
		}

		const info = getCodeInfoFromTarget(target);

		if (!info) {
			return;
		}

		onCodePreview?.(info.rawCode, info.language);
	}

	/**
	 * Draws the Markdown as one HTML block per top-level node. The parser takes only the text
	 * that is new, and only blocks whose HTML changed are transformed again.
	 * A code block still being written is drawn apart, so it stays interactive.
	 * @param rawMarkdown - The raw markdown string to process
	 */
	async function processMarkdown(rawMarkdown: string) {
		// Text glued to a closing code fence is not a fence to the parser -
		// the block would swallow it. Split it onto its own line first.
		const markdown = splitGluedClosingCodeFences(rawMarkdown);
		const blockProcessor = processor ?? ownProcessor(disableMath);

		// other passes finish a block differently: transform every block again
		if (blockProcessor !== cacheProcessor) {
			transformCache.clear();
			cacheProcessor = blockProcessor;
			previousContent = '';
		}

		// Early exit if content unchanged (can happen with rapid coalescing)
		if (markdown === previousContent) {
			return;
		}

		clearTimeout(finishTimer);
		renderCount++;

		if (!markdown) {
			renderedBlocks = [];
			incompleteCodeBlock = null;
			mathPending = false;
			previousContent = '';

			return;
		}

		const incompleteBlock = detectIncompleteCodeBlock(markdown);
		const source = incompleteBlock ? markdown.slice(0, incompleteBlock.openingIndex) : markdown;
		const key = `${allowHtml}:${disableMath}`;

		if (!parsedBlocks || parsedBlocksKey !== key) {
			parsedBlocks?.destroy();
			parsedBlocks = new MdsvexBlocks({ allowHtml, disableMath });
			parsedBlocksKey = key;
		}

		const blocks = source.trim() ? parsedBlocks.update(preprocessLaTeX(source)) : [];

		renderedBlocks = await transformBlocks(blocks);
		mathPending = source.trim() ? parsedBlocks.mathPending : false;
		fallbackHtml = '';
		incompleteCodeBlock = incompleteBlock;
		previousContent = markdown;

		if (!source.trim()) return;

		finishTimer = setTimeout(async () => {
			if (isProcessing || !parsedBlocks) return;

			const count = renderCount;
			const finishedBlocks = await transformBlocks(parsedBlocks.finish());

			if (count !== renderCount) return;

			renderedBlocks = finishedBlocks;
			mathPending = false;
		}, FINISH_DELAY_MS);
	}

	/**
	 * Attaches click event listeners to copy and preview buttons in code blocks.
	 * Uses data-listener-bound attribute to prevent duplicate bindings.
	 */
	function setupCodeBlockActions() {
		if (!containerRef) return;

		const wrappers = containerRef.querySelectorAll<HTMLElement>(MARKDOWN_SELECTOR.CODE_BLOCK_WRAPPER);

		for (const wrapper of wrappers) {
			const copyButton = wrapper.querySelector<HTMLButtonElement>(MARKDOWN_SELECTOR.COPY_BTN);
			const previewButton = wrapper.querySelector<HTMLButtonElement>(MARKDOWN_SELECTOR.PREVIEW_BTN);

			if (copyButton && copyButton.getAttribute(MARKDOWN_DATA_ATTRS.LISTENER_BOUND) !== BooleanString.TRUE) {
				copyButton.setAttribute(MARKDOWN_DATA_ATTRS.LISTENER_BOUND, BooleanString.TRUE);
				copyButton.addEventListener('click', handleCopyClick);
			}

			if (
				previewButton &&
				previewButton.getAttribute(MARKDOWN_DATA_ATTRS.LISTENER_BOUND) !== BooleanString.TRUE
			) {
				previewButton.setAttribute(MARKDOWN_DATA_ATTRS.LISTENER_BOUND, BooleanString.TRUE);
				previewButton.addEventListener('click', handlePreviewClick);
			}
		}
	}

	/**
	 * Attaches error handlers to images to show fallback UI when loading fails (e.g., CORS).
	 * Uses data-error-bound attribute to prevent duplicate bindings.
	 */
	function setupImageErrorHandlers() {
		if (!containerRef) return;

		const images = containerRef.querySelectorAll<HTMLImageElement>(MARKDOWN_SELECTOR.IMAGE_NOT_ERROR_BOUND);

		for (const img of images) {
			img.setAttribute(MARKDOWN_DATA_ATTRS.ERROR_BOUND, BooleanString.TRUE);
			img.addEventListener('error', handleImageError);
		}
	}

	/**
	 * Opens the mermaid diagram in a full-screen preview dialog with zoom/pan support.
	 * Also handles copy and preview button clicks for mermaid blocks.
	 * Uses event delegation: a single handler on the container.
	 */
	async function handleContentClick(event: MouseEvent) {
		if (onclick?.(event)) return;

		const target = event.target as HTMLElement;

		if (toggleDiagramSource(target)) {
			event.preventDefault();
			event.stopPropagation();

			return;
		}

		const action = getDiagramButtonAction(target);

		if (action) {
			event.preventDefault();
			event.stopPropagation();

			if ('copy' in action) {
				try {
					await copy(action.copy, MarkdownCopyKind.DIAGRAM);
				} catch (error) {
					console.error('Failed to copy diagram source:', error);
				}

				return;
			}

			svgPreviewLive = false;
			onDiagramPreview?.(action.previewSvg);

			return;
		}

		// A click on the header chrome targets the action buttons, never the
		// diagram. Guard so a header click can not fall through to the click to
		// zoom branches below, whatever the scroll position or stacking.
		if (target.closest(`.${CODE_BLOCK_CLASS.HEADER}`)) return;

		// Open preview when clicking the svg block itself. A final block carries its
		// source, a streaming block does not and is mirrored live into the dialog.
		const svgEl = target.closest(`.${SVG.BLOCK_CLASS}`);

		if (svgEl) {
			const source = svgEl.getAttribute(SVG.SOURCE_ATTR);

			svgPreviewLive = source === null;
			onDiagramPreview?.(source === null ? liveSvgHtml : sanitizeSvg(source));

			return;
		}

		// Otherwise, open preview when clicking on the mermaid diagram itself
		const mermaidEl = target.closest(`.${MERMAID_BLOCK_CLASS}`);

		if (!mermaidEl) return;

		const svg = mermaidEl.querySelector('svg');

		if (!svg) return;

		svgPreviewLive = false;
		onDiagramPreview?.(svg.outerHTML);
	}

	/**
	 * Handles image load errors by replacing the image with a fallback UI.
	 * Shows a placeholder with a link to open the image in a new tab.
	 */
	function handleImageError(event: Event) {
		const img = event.target as HTMLImageElement;

		if (!img || !img.src) return;

		// Don't handle data URLs or already-handled images
		if (
			img.src.startsWith(DATA_URL_PREFIX) ||
			img.getAttribute(MARKDOWN_DATA_ATTRS.ERROR_HANDLED) === BooleanString.TRUE
		)
			return;

		img.setAttribute(MARKDOWN_DATA_ATTRS.ERROR_HANDLED, BooleanString.TRUE);

		const src = img.src;
		// Create fallback element
		const fallback = document.createElement('div');

		fallback.className = MARKDOWN_CLASS.IMAGE_LOAD_ERROR;
		fallback.innerHTML = getImageErrorFallbackHtml(src);

		// Replace image with fallback
		img.parentNode?.replaceChild(fallback, img);
	}

	/**
	 * Queues markdown for processing with coalescing support.
	 * Only processes the latest markdown when multiple updates arrive quickly.
	 * Uses requestAnimationFrame to yield to browser paint between batches.
	 * @param markdown - The markdown content to render
	 */
	async function updateRenderedBlocks(markdown: string) {
		pendingMarkdown = markdown;

		if (isProcessing) {
			return;
		}

		isProcessing = true;

		try {
			while (pendingMarkdown !== null) {
				const nextMarkdown = pendingMarkdown;

				pendingMarkdown = null;

				await processMarkdown(nextMarkdown);

				// Yield to browser for paint. During this, new chunks coalesce
				// into pendingMarkdown, so we always render the latest state.
				if (pendingMarkdown !== null) {
					await new Promise((resolve) => requestAnimationFrame(resolve));
				}
			}
		} catch (error) {
			console.error('Failed to process markdown:', error);
			renderedBlocks = [];
			fallbackHtml = escapeHtml(markdown).replace(NEWLINE_REGEX, LINE_BREAK_HTML);
		} finally {
			isProcessing = false;
		}
	}

	$effect(() => {
		void processor;
		updateRenderedBlocks(content);
	});

	$effect(() => {
		const hasRenderedBlocks = renderedBlocks.length > 0;
		const hasFallback = Boolean(fallbackHtml);

		if ((hasRenderedBlocks || hasFallback) && containerRef) {
			setupCodeBlockActions();
			setupImageErrorHandlers();
			renderMermaidDiagrams(containerRef);
			renderSvgDiagrams(containerRef);
		}
	});

	// Follow the streaming code block while the reader stays at its bottom; the
	// resize observer does the pinning, so no polling for a stable height.
	$effect(() => {
		streamingScroll?.attach(streamingCodeScrollContainer);

		return () => streamingScroll?.detach();
	});

	onDestroy(() => {
		clearTimeout(finishTimer);
		parsedBlocks?.destroy();
		cleanupEventListeners();
	});
</script>

<MarkdownSurface bind:ref={containerRef} class={className} onclick={handleContentClick}>
	{#each renderedBlocks as block (block.id)}
		<div class="markdown-block" {...{ [MARKDOWN_DATA_ATTRS.BLOCK_ID]: block.id }}>
			{@html block.html}
		</div>
	{/each}

	{#if fallbackHtml}
		<div class="markdown-block">
			<!-- eslint-disable-next-line no-at-html-tags -->
			{@html fallbackHtml}
		</div>
	{/if}

	{#if mathSkeletonVisible}
		<div aria-hidden="true" class="markdown-block my-4 flex justify-center" data-math-pending>
			<Skeleton class="h-10 w-2/5" />
		</div>
	{/if}

	{#if incompleteCodeBlock}
		{#if incompleteCodeBlock.language === MERMAID_LANGUAGE}
			<div class="mermaid-block-wrapper streaming-mermaid-block">
				<div class="code-block-header">
					<span class="code-language">{MERMAID_LANGUAGE}</span>

					<div class="code-block-actions">
						{@render streamingActions?.(incompleteCodeBlock, streamingBlockKind)}
					</div>
				</div>

				<div class="mermaid-loading-placeholder">
					<span class="mermaid-loading-text">{STREAMING_PLACEHOLDER.MERMAID}</span>
				</div>
			</div>
		{:else if streamingSvgCode !== null}
			<div class="svg-block-wrapper streaming-svg-block">
				<div class="code-block-header">
					<span class="code-language">{SVG.LANGUAGE}</span>

					<div class="code-block-actions">
						{@render streamingActions?.(incompleteCodeBlock, streamingBlockKind)}
					</div>
				</div>

				{#if liveSvgHtml}
					<div class="svg-scroll-container">
						<div class={SVG.BLOCK_CLASS}>
							<div bind:this={streamingSvgHost}></div>
						</div>
					</div>
				{:else}
					<div class="mermaid-loading-placeholder">
						<span class="mermaid-loading-text">{STREAMING_PLACEHOLDER.SVG}</span>
					</div>
				{/if}
			</div>
		{:else}
			<div class="code-block-wrapper streaming-code-block relative">
				<div class="code-block-header">
					<span class="code-language">{streamingLanguage}</span>

					{@render streamingActions?.(incompleteCodeBlock, streamingBlockKind)}
				</div>

				<div
					bind:this={streamingCodeScrollContainer}
					class="streaming-code-scroll-container"
					onscroll={() => streamingScroll?.handleScroll()}
				>
					<pre class="streaming-code-pre"><code
							class="hljs language-{streamingLanguage}"
							>{@html streamingCodeHtml}</code
						></pre>
				</div>
			</div>
		{/if}
	{/if}
</MarkdownSurface>
