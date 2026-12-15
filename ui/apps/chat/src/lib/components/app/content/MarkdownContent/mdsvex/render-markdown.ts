// Markdown to the HTML the app shows: the mdsvex parser, the sanitizer, then the shared passes.

import {
	getHtmlBlockProcessor,
	type HtmlBlockProcessor,
	type MarkdownProcessorOptions
} from '../markdown-processor';
import { PARSED_BLOCK_HTML_CONFIG } from '../safe-html-config';
import { MdsvexBlocks } from './mdsvex-blocks';
import { preprocessLaTeX, splitGluedClosingCodeFences } from '#lib/utils/index.ts';
import DOMPurify from 'dompurify';

/** The final HTML of one block the parser wrote. The parser keeps raw HTML as written, so the block is sanitized before the passes add controls. */
export function renderParsedBlock(html: string, processor: HtmlBlockProcessor): Promise<string> {
	return processor.render(DOMPurify.sanitize(html, PARSED_BLOCK_HTML_CONFIG) as unknown as string);
}

/** The HTML of a whole, finished Markdown document. */
export async function renderMarkdown(
	markdown: string,
	options: MarkdownProcessorOptions = {}
): Promise<string> {
	const blocks = new MdsvexBlocks(options);
	const processor = getHtmlBlockProcessor(options);

	let html = '';

	blocks.update(preprocessLaTeX(splitGluedClosingCodeFences(markdown)));

	for (const block of blocks.finish()) html += await renderParsedBlock(block.html, processor);

	blocks.destroy();

	return html;
}
