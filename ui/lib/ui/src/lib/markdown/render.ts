// From Markdown text to the HTML the page shows, for a document that is finished.

import { MdsvexBlocks } from "#lib/markdown/blocks.js";
import { splitGluedClosingCodeFences } from "#lib/markdown/code-fences.js";
import type { GfmToPfmOptions } from "#lib/markdown/gfm-to-pfm.js";
import { preprocessLaTeX } from "#lib/markdown/latex-protection.js";
import type { HtmlBlockProcessor } from "#lib/markdown/processor.js";
import { PARSED_BLOCK_HTML_CONFIG } from "#lib/markdown/sanitize.js";
import { escapeHtml } from "#lib/markdown/text.js";
import DOMPurify from "dompurify";

/** The final HTML of one block the parser wrote. The parser keeps raw HTML as written, so the block is sanitized before the passes add controls. */
export function renderParsedBlock(
  html: string,
  processor: HtmlBlockProcessor,
): Promise<string> {
  // with no DOM to sanitize in, the block is shown as text
  if (!DOMPurify.isSupported) return Promise.resolve(escapeHtml(html));

  return processor.render(
    DOMPurify.sanitize(html, PARSED_BLOCK_HTML_CONFIG) as unknown as string,
  );
}

/** The HTML of a whole, finished Markdown document. */
export async function renderMarkdown(
  markdown: string,
  processor: HtmlBlockProcessor,
  options: GfmToPfmOptions = {},
): Promise<string> {
  const blocks = new MdsvexBlocks(options);

  let html = "";

  blocks.update(preprocessLaTeX(splitGluedClosingCodeFences(markdown)));

  for (const block of blocks.finish())
    html += await renderParsedBlock(block.html, processor);

  blocks.destroy();

  return html;
}
