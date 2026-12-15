// The passes MarkdownContent runs over each block of HTML the mdsvex parser wrote.
//
// The frozen plugin chain is expensive to build, so processors without attachments are shared
// process-wide per math flag; ones with attachments are cached by the attachments array identity.

import { rehypeAutolinkLiterals } from './plugins/rehype/autolink-literals';
import { rehypeEnhanceCodeBlocks } from './plugins/rehype/enhance-code-blocks';
import { rehypeEnhanceLinks } from './plugins/rehype/enhance-links';
import { rehypeEnhanceMermaidBlocks } from './plugins/rehype/enhance-mermaid-blocks';
import { rehypeEnhanceSvgBlocks } from './plugins/rehype/enhance-svg-blocks';
import { rehypeEnhanceTables } from './plugins/rehype/enhance-tables';
import { rehypeFileBadge } from './plugins/rehype/file-badge';
import { rehypeGfmEmphasis } from './plugins/rehype/gfm-emphasis';
import { rehypeLazyHighlight } from './plugins/rehype/lazy-highlight';
import { rehypeLazyKatex } from './plugins/rehype/lazy-katex';
import { rehypeMermaidPre } from './plugins/rehype/mermaid-pre';
import { rehypeRtlSupport } from './plugins/rehype/rehype-rtl-support';
import { rehypeResolveAttachmentImages } from './plugins/rehype/resolve-attachment-images';
import { rehypeSoftBreaks } from './plugins/rehype/soft-breaks';
import { rehypeSvgPre } from './plugins/rehype/svg-pre';
import { rehypeRestoreTableHtml } from './plugins/rehype/table-html-restorer';
import { FileTypeText } from '#lib/enums/files.enums.ts';
import type { DatabaseMessageExtra } from '#lib/types/database.js';
import { fromHtmlIsomorphic } from 'hast-util-from-html-isomorphic';
import rehypeStringify from 'rehype-stringify';
import { unified } from 'unified';

export interface MarkdownProcessorOptions {
	attachments?: DatabaseMessageExtra[];
	disableMath?: boolean;
	/** Keep raw HTML found in the Markdown (sanitized) instead of showing it as text. */
	allowHtml?: boolean;
}

// The passes that add the app's rendering to the parsed HTML, and the serializer
// eslint-disable-next-line @typescript-eslint/no-explicit-any
function useEnhancers(processor: any, { attachments, disableMath }: MarkdownProcessorOptions) {
	let proc = processor;

	if (!disableMath) {
		proc = proc.use(rehypeLazyKatex); // Render math using KaTeX, loaded on the first message with math
	}

	return proc
		.use(rehypeLazyHighlight, {
			aliases: { [FileTypeText.XML]: [FileTypeText.SVELTE, FileTypeText.VUE] }
		}) // Add syntax highlighting, loading highlight.js with the first message that has a code block
		.use(rehypeRestoreTableHtml) // Restore limited HTML (e.g. <br>, <ul>) inside Markdown tables
		.use(rehypeEnhanceTables) // Wrap tables in a horizontal scroll container
		.use(rehypeEnhanceLinks) // Add target="_blank" to links
		.use(rehypeFileBadge) // Render file:// anchors as inline badge chips
		.use(rehypeMermaidPre) // Convert mermaid blocks to <pre class="mermaid">
		.use(rehypeSvgPre) // Convert svg blocks to <pre class="svg-block">
		.use(rehypeEnhanceCodeBlocks) // Wrap code blocks with header and actions
		.use(rehypeEnhanceMermaidBlocks) // Wrap mermaid blocks with header and actions
		.use(rehypeEnhanceSvgBlocks) // Wrap svg blocks with header and actions
		.use(rehypeResolveAttachmentImages, { attachments })
		.use(rehypeRtlSupport) // Add bidirectional text support
		.use(rehypeStringify, { allowDangerousHtml: true }); // Convert to HTML string
}

export interface HtmlBlockProcessor {
	/** The final HTML of one block of HTML the mdsvex parser wrote. */
	render(html: string): Promise<string>;
}

const htmlProcessors = new Map<boolean, HtmlBlockProcessor>();
const attachmentHtmlProcessors = new WeakMap<object, Map<boolean, HtmlBlockProcessor>>();

function buildHtmlProcessor(options: MarkdownProcessorOptions): HtmlBlockProcessor {
	const proc = unified().use(rehypeGfmEmphasis).use(rehypeSoftBreaks).use(rehypeAutolinkLiterals);
	const pipeline = useEnhancers(proc, options);

	return {
		async render(html) {
			const tree = fromHtmlIsomorphic(html, { fragment: true });

			return pipeline.stringify(await pipeline.run(tree));
		}
	};
}

/** The processor for blocks from MdsvexBlocks: it parses nothing, the HTML is already there. */
export function getHtmlBlockProcessor(options: MarkdownProcessorOptions): HtmlBlockProcessor {
	const disableMath = Boolean(options.disableMath);

	let processors = htmlProcessors;

	if (options.attachments && options.attachments.length > 0) {
		processors = attachmentHtmlProcessors.get(options.attachments) ?? new Map();
		attachmentHtmlProcessors.set(options.attachments, processors);
	}

	let cached = processors.get(disableMath);

	if (!cached) {
		cached = buildHtmlProcessor(options);
		processors.set(disableMath, cached);
	}

	return cached;
}
