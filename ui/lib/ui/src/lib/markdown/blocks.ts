// Parses Markdown with the mdsvex runtime, as it arrives, into one HTML string per top-level block.

import {
  gfmToPfm,
  type GfmToPfmOptions,
  gfmToPfmStreamed,
} from "#lib/markdown/gfm-to-pfm.js";
import { EMPHASIS_MARKER } from "#lib/markdown/constants/index.js";
import { escapeHtml } from "#lib/markdown/text.js";
import type { ParsePlugin } from "@mdsvex/parse";
import { type HtmlBlock, HtmlStream } from "mdsvex/runtime";

const MATH_LANGUAGE_CLASS = "language-math";
// The marker tells an emphasis node the parser made from raw <strong> and <em>; rehypeGfmEmphasis reads it.
const markEmphasis = {
  parse(node: { attrs: Record<string, unknown> }) {
    node.attrs[EMPHASIS_MARKER.ATTRIBUTE] = "";
  },
};
const gfmEmphasisMarks = {
  emphasis: markEmphasis,
  name: "gfm-emphasis-marks",
  strong_emphasis: markEmphasis,
} as ParsePlugin;

// mdsvex wraps this in an element with a math-inline or math-display class, which rehype-katex renders later
function mathPlaceholder(latex: string): string {
  return `<code class="${MATH_LANGUAGE_CLASS}">${escapeHtml(latex)}</code>`;
}

export type { HtmlBlock };

/** One document that grows at its end: only the new text goes to the parser. */
export class MdsvexBlocks {
  private ended = false;
  private fed = "";
  private markdown = "";
  private pendingMath = false;
  private stream: HtmlStream | null = null;

  /** A math block is still being written: update() left it out, a placeholder can stand for it. */
  get mathPending(): boolean {
    return this.pendingMath;
  }

  constructor(private options: GfmToPfmOptions = {}) {}

  destroy() {
    this.stream?.destroy();
    this.stream = null;
  }

  /** The blocks once no more text comes: the parser closes what it kept open. */
  finish(): readonly HtmlBlock[] {
    if (!this.stream) return [];

    if (!this.ended) {
      // a math block that never closed is drawn as it is
      const stream = this.feed(gfmToPfm(this.markdown, this.options));

      stream.end();
      this.pendingMath = false;
    }

    this.ended = true;

    return this.stream.blocks;
  }

  /** The blocks of `markdown`, GitHub Flavored, which may still grow. */
  update(markdown: string): readonly HtmlBlock[] {
    this.markdown = markdown;

    // KaTeX draws half a formula as an error, so a math block waits for its closing line
    const { mathPending, source } = gfmToPfmStreamed(markdown, this.options);

    this.pendingMath = mathPending;

    return this.feed(source).blocks;
  }

  private feed(source: string): HtmlStream {
    if (!this.stream || this.ended || !source.startsWith(this.fed)) {
      this.stream?.destroy();
      this.stream = new HtmlStream({
        math: mathPlaceholder,
        plugins: [gfmEmphasisMarks],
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
