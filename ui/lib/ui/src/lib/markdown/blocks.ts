// Parses Markdown with the mdsvex runtime, as it arrives, into one HTML string per top-level block.

import { escapeHtml } from "#lib/markdown/text.js";
import { type HtmlBlock, HtmlStream } from "mdsvex/runtime";

const MATH_LANGUAGE_CLASS = "language-math";
const MARKDOWN_FLAVOR = "gfm";
const MATH_BLOCK_HTML_PREFIX = '<div class="math math-display"';
const MATH_BLOCK_DELIMITER = "$$";
const EMPTY_MATH_HTML = `<code class="${MATH_LANGUAGE_CLASS}"></code>`;

export interface MarkdownSyntaxOptions {
  /** Keep raw HTML for the sanitizer instead of showing it as text. */
  allowHtml?: boolean;
  disableMath?: boolean;
}
// mdsvex wraps this in an element with a math-inline or math-display class, which rehype-katex renders later
function mathPlaceholder(latex: string): string {
  return `<code class="${MATH_LANGUAGE_CLASS}">${escapeHtml(latex)}</code>`;
}

export type { HtmlBlock };

/** One document that grows at its end: only the new text goes to the parser. */
export class MdsvexBlocks {
  private ended = false;
  private fed = "";
  private pendingMath = false;
  private stream: HtmlStream | null = null;

  /** A math block is still being written: update() left it out, a placeholder can stand for it. */
  get mathPending(): boolean {
    return this.pendingMath;
  }

  constructor(private options: MarkdownSyntaxOptions = {}) {}

  destroy() {
    this.stream?.destroy();
    this.stream = null;
  }

  /** The blocks once no more text comes: the parser closes what it kept open. */
  finish(): readonly HtmlBlock[] {
    if (!this.stream) return [];

    if (!this.ended) this.stream.end();

    this.ended = true;
    // a math block that never closed is drawn as it is
    this.pendingMath = false;

    return this.stream.blocks;
  }

  /** The blocks of `markdown`, GitHub Flavored, which may still grow. */
  update(markdown: string): readonly HtmlBlock[] {
    const { blocks } = this.feed(markdown);
    const last = blocks[blocks.length - 1];

    // KaTeX draws half a formula as an error, so a math block at the end waits for its closing line
    this.pendingMath =
      Boolean(last?.html.startsWith(MATH_BLOCK_HTML_PREFIX)) &&
      (last.html.includes(EMPTY_MATH_HTML) ||
        !markdown.trimEnd().endsWith(MATH_BLOCK_DELIMITER));

    return this.pendingMath ? blocks.slice(0, -1) : blocks;
  }

  private feed(source: string): HtmlStream {
    if (!this.stream || this.ended || !source.startsWith(this.fed)) {
      this.stream?.destroy();
      this.stream = new HtmlStream({
        flavor: MARKDOWN_FLAVOR,
        math: mathPlaceholder,
        math_syntax: !this.options.disableMath,
        raw_html: this.options.allowHtml ?? false,
      });
      this.fed = "";
      this.ended = false;
    }

    if (source.length > this.fed.length)
      this.stream.write(source.slice(this.fed.length));

    this.fed = source;

    return this.stream;
  }
}
