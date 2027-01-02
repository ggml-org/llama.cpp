// The app's Markdown block processor: the package's passes, plus the app's own for file links and attachments.

import { rehypeFileBadge } from './rehype/file-badge';
import { rehypeResolveAttachmentImages } from './rehype/resolve-attachment-images';
import { createBlockProcessor, type HtmlBlockProcessor } from '@ggml-org/llama-ui/markdown';
import { FileTypeText } from '#lib/enums/files.enums.ts';
import type { DatabaseMessageExtra } from '#lib/types/database.js';

export interface MarkdownProcessorOptions {
	attachments?: DatabaseMessageExtra[];
	disableMath?: boolean;
	/** Keep raw HTML found in the Markdown (sanitized) instead of showing it as text. */
	allowHtml?: boolean;
}

const HIGHLIGHT_ALIASES = { [FileTypeText.XML]: [FileTypeText.SVELTE, FileTypeText.VUE] };
const htmlProcessors = new Map<boolean, HtmlBlockProcessor>();
const attachmentHtmlProcessors = new WeakMap<object, Map<boolean, HtmlBlockProcessor>>();

/** The processor for blocks from MdsvexBlocks, one per math setting and attachment list. */
export function getHtmlBlockProcessor(options: MarkdownProcessorOptions): HtmlBlockProcessor {
	const disableMath = Boolean(options.disableMath);

	let processors = htmlProcessors;

	if (options.attachments && options.attachments.length > 0) {
		processors = attachmentHtmlProcessors.get(options.attachments) ?? new Map();
		attachmentHtmlProcessors.set(options.attachments, processors);
	}

	let cached = processors.get(disableMath);

	if (!cached) {
		cached = createBlockProcessor({
			disableMath,
			highlightAliases: HIGHLIGHT_ALIASES,
			passes: [
				rehypeFileBadge, // file:// anchors as inline badge chips
				[rehypeResolveAttachmentImages, { attachments: options.attachments }]
			]
		});
		processors.set(disableMath, cached);
	}

	return cached;
}
