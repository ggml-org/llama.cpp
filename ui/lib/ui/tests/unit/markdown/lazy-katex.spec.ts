import { MdsvexBlocks } from "#lib/markdown/blocks.js";
import { rehypeLazyKatex } from "#lib/markdown/rehype/lazy-katex.js";
import type { Root } from "hast";
import { fromHtmlIsomorphic } from "hast-util-from-html-isomorphic";
import rehypeStringify from "rehype-stringify";
import { unified } from "unified";
import { describe, expect, it } from "vite-plus/test";

const processor = unified().use(rehypeLazyKatex).use(rehypeStringify);

function parse(markdown: string): Root {
  const blocks = new MdsvexBlocks();

  blocks.update(markdown);

  const html = blocks
    .finish()
    .map((block) => block.html)
    .join("");

  return fromHtmlIsomorphic(html, { fragment: true });
}

async function render(markdown: string): Promise<string> {
  return processor.stringify((await processor.run(parse(markdown))) as Root);
}

describe("rehypeLazyKatex", () => {
  it("renders inline and display math with KaTeX", async () => {
    const html = await render("Area $`\\pi r^2`$\n\n```math\nE = mc^2\n```");

    expect(html.match(/class="katex"/g)).toHaveLength(2);
    expect(html).toContain("katex-display");
  });

  it("leaves a message without math as it is, in the same pass", () => {
    const tree = processor.runSync(parse("Just text and `code`")) as Root;

    expect(processor.stringify(tree)).toBe(
      "<p>Just text and <code>code</code></p>",
    );
  });
});
