// The passes that turn the HTML of a parsed block into what the page shows.

import { rehypeAutolinkLiterals } from "#lib/markdown/rehype/autolink-literals.js";
import { rehypeEnhanceCodeBlocks } from "#lib/markdown/rehype/enhance-code-blocks.js";
import { rehypeEnhanceLinks } from "#lib/markdown/rehype/enhance-links.js";
import { rehypeEnhanceMermaidBlocks } from "#lib/markdown/rehype/enhance-mermaid-blocks.js";
import { rehypeEnhanceSvgBlocks } from "#lib/markdown/rehype/enhance-svg-blocks.js";
import { rehypeEnhanceTables } from "#lib/markdown/rehype/enhance-tables.js";
import { rehypeLazyHighlight } from "#lib/markdown/rehype/lazy-highlight.js";
import { rehypeLazyKatex } from "#lib/markdown/rehype/lazy-katex.js";
import { rehypeMermaidPre } from "#lib/markdown/rehype/mermaid-pre.js";
import { rehypeRtlSupport } from "#lib/markdown/rehype/rehype-rtl-support.js";
import { rehypeSoftBreaks } from "#lib/markdown/rehype/soft-breaks.js";
import { rehypeSvgPre } from "#lib/markdown/rehype/svg-pre.js";
import { rehypeTaskInputs } from "#lib/markdown/rehype/task-inputs.js";
import { rehypeUnresolvedReferences } from "#lib/markdown/rehype/unresolved-references.js";
import { rehypeRestoreTableHtml } from "#lib/markdown/rehype/table-html-restorer.js";
import { fromHtmlIsomorphic } from "hast-util-from-html-isomorphic";
import rehypeStringify from "rehype-stringify";
import { type PluggableList, unified } from "unified";

export interface BlockProcessorOptions {
  disableMath?: boolean;
  /** Languages highlighted with another language's grammar: grammar name to the names it also covers. */
  highlightAliases?: Record<string, string[]>;
  /** The app's own rehype passes. They run on the finished tree, before text direction is set. */
  passes?: PluggableList;
}

export interface HtmlBlockProcessor {
  /** The final HTML of one block of HTML the parser wrote. */
  render(html: string): Promise<string>;
}

/** The processor for blocks from MdsvexBlocks: it parses no Markdown, the HTML is already there. */
export function createBlockProcessor(
  options: BlockProcessorOptions = {},
): HtmlBlockProcessor {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let proc: any = unified()
    .use(rehypeTaskInputs)
    .use(rehypeUnresolvedReferences)
    .use(rehypeSoftBreaks)
    .use(rehypeAutolinkLiterals);

  // KaTeX loads with the first block that has math
  if (!options.disableMath) proc = proc.use(rehypeLazyKatex);

  const pipeline = proc
    .use(rehypeLazyHighlight, { aliases: options.highlightAliases }) // highlight.js loads with the first code block
    .use(rehypeRestoreTableHtml) // <br> and lists written inside table cells
    .use(rehypeEnhanceTables) // a horizontal scroll container
    .use(rehypeEnhanceLinks) // target="_blank"
    .use(rehypeMermaidPre) // <pre class="mermaid">
    .use(rehypeSvgPre) // <pre class="svg-block">
    .use(rehypeEnhanceCodeBlocks) // header and actions
    .use(rehypeEnhanceMermaidBlocks)
    .use(rehypeEnhanceSvgBlocks)
    .use(options.passes ?? [])
    .use(rehypeRtlSupport)
    .use(rehypeStringify, { allowDangerousHtml: true });

  return {
    async render(html) {
      const tree = fromHtmlIsomorphic(html, { fragment: true });

      return pipeline.stringify(await pipeline.run(tree));
    },
  };
}
