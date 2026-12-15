import { MdsvexBlocks } from "#lib/markdown/blocks.js";
import { gfmToPfm, gfmToPfmStreamed } from "#lib/markdown/gfm-to-pfm.js";
import { preprocessLaTeX } from "#lib/markdown/latex-protection.js";
import { createBlockProcessor } from "#lib/markdown/processor.js";
import { describe, expect, it } from "vite-plus/test";

// Model output the mdsvex parser alone would read as PFM, with what each must draw
const GFM_SAMPLES: [string, string[]][] = [
  [
    "**bold**, *italic*, __b__, _i_, ***both*** and **a *b* c**.",
    [
      '<strong dir="auto">bold</strong>, <em dir="auto">italic</em>',
      '<strong dir="auto">b</strong>, <em dir="auto">i</em>',
      '<em dir="auto"><strong dir="auto">both</strong></em>',
      '<strong dir="auto">a <em dir="auto">b</em> c</strong>',
    ],
  ],
  [
    "**Note:**text and **5**x faster",
    ['<strong dir="auto">Note:</strong>text', '<strong dir="auto">5</strong>x'],
  ],
  [
    "~5 and ~10 people, 2^n, O(n^2), {a: 1}, x < y, ~~gone~~",
    [
      '~5 and ~10 people, 2^n, O(n^2), {a: 1}, x &#x3C; y, <del dir="auto">gone</del>',
    ],
  ],
  [
    "call Foo::bar[0], arr[0][1], cite [1][2], see file.ts:12[1]\n\n::note",
    ["call Foo::bar[0], arr[0][1], cite [1][2], see file.ts:12[1]", ">::note<"],
  ],
  [
    "Euler $e^{i\\pi}+1=0$ and price $5 and $10.\n\n$$\n\\int_0^1 x\\,dx\n$$\n\nand \\(a_b\\)",
    ['class="katex"', "katex-display", "and price $5 and $10."],
  ],
  [
    "See https://example.com/a_b?x=1, www.x.com. Mail a@b.co and <https://a.b>.",
    [
      'href="https://example.com/a_b?x=1"',
      'href="http://www.x.com"',
      'href="mailto:a@b.co"',
      'href="https://a.b"',
    ],
  ],
  ["line one\nline two\n\n- a\n  b", ["line one<br>line two", ">a<br>b</li>"]],
  [
    '| a | b |\n|:--|--:|\n| 1 | x<br>y |\n\ntext <div>raw</div> <img src=x onerror="alert(1)">',
    [
      'class="table-wrapper"',
      "x<br>y</td>",
      "&#x3C;div>raw&#x3C;/div> &#x3C;img src=x",
    ],
  ],
  [
    '```python\nprint("hi {x}")\n```\n\n~~~js\nlet a = `x`\n~~~\n\n`{a}` and `<b>`',
    [
      "language-python",
      '"hi {x}"',
      "language-js",
      '<code dir="auto">{a}</code>',
      "&#x3C;b></code>",
    ],
  ],
  [
    "> quote **b**\n\n1. step\n\n   ```sh\n   ls\n   ```\n2. next\n\n---\n\n## Heading",
    [
      "<blockquote",
      'quote <strong dir="auto">b</strong>',
      "language-sh",
      "<hr>",
      '<h2 dir="auto">Heading</h2>',
    ],
  ],
  [
    '[ref][r] and [text](https://e.com "t") ![alt](a.png)\n\n[r]: https://x.y',
    [
      '<a href="https://x.y"',
      '<a href="https://e.com" title="t"',
      '<img src="a.png" alt="alt">',
    ],
  ],
];

// code block ids are random
function comparable(html: string): string {
  return html
    .replace(/ data-[\w-]+="[^"]*"/g, "")
    .replace(/\n+(?=<)/g, "")
    .replace(/>\n+/g, ">");
}

async function render(
  markdown: string,
  allowHtml = false,
  chunkSize = 0,
): Promise<string> {
  const source = preprocessLaTeX(markdown);
  const blocks = new MdsvexBlocks({ allowHtml });

  for (
    let end = chunkSize || source.length;
    chunkSize && end < source.length;
    end += chunkSize
  ) {
    blocks.update(source.slice(0, end));
  }

  blocks.update(source);

  const processor = createBlockProcessor();

  let html = "";

  for (const block of blocks.finish())
    html += await processor.render(block.html);

  return html;
}

describe("Markdown through the mdsvex parser", () => {
  it.each(GFM_SAMPLES)(
    "draws %j as GitHub Flavored Markdown",
    async (markdown, fragments) => {
      const html = await render(markdown);

      for (const fragment of fragments) expect(html).toContain(fragment);
    },
  );

  it.each(GFM_SAMPLES)(
    "draws %j the same when it arrives in pieces",
    async (markdown) => {
      expect(comparable(await render(markdown, false, 3))).toBe(
        comparable(await render(markdown)),
      );
    },
  );

  it("keeps footnotes", async () => {
    const html = await render("Claim[^1].\n\n[^1]: The note.");

    expect(html).toContain("doc-noteref");
    expect(html).toContain("The note.");
  });

  it("keeps raw HTML for the sanitizer only when asked", async () => {
    const markdown = "a <b>bold</b> <Foo bar={1} />";

    expect(await render(markdown)).not.toContain("<b>");
    expect(await render(markdown, true)).toContain("<b");
  });
});

describe("a math block still streaming", () => {
  const OPEN = "Text:\n\n$$\n\\frac{a}{";
  const MATH_CLASS = "math-display";

  it("waits for its closing line", () => {
    const blocks = new MdsvexBlocks();
    const html = (markdown: string) =>
      blocks
        .update(markdown)
        .map((block) => block.html)
        .join("");

    expect(html(OPEN)).toBe("<p>Text:</p>");
    expect(blocks.mathPending).toBe(true);
    expect(html(`${OPEN}b}\n$$`)).toContain(MATH_CLASS);
    expect(blocks.mathPending).toBe(false);
  });

  it("is drawn when the text ends without one", () => {
    const blocks = new MdsvexBlocks();

    blocks.update(OPEN);

    expect(
      blocks
        .finish()
        .map((block) => block.html)
        .join(""),
    ).toContain(MATH_CLASS);
  });
});

describe("links and inputs", () => {
  const draw = (html: string) =>
    createBlockProcessor({ disableMath: true }).render(html);

  it("links no part of a word and no package version", async () => {
    const html = await draw(
      "<p>see awww.example.com, npm i foo@1.2.3 and a@b.co</p>",
    );

    expect(html).not.toContain('www.example.com"');
    expect(html).not.toContain("mailto:foo@1.2.3");
    expect(html).toContain('href="mailto:a@b.co"');
  });

  it("keeps only checkboxes, which cannot be changed", async () => {
    const html = await draw(
      '<p><input type="checkbox" checked> a <input type="password"></p>',
    );

    expect(html).toContain('type="checkbox"');
    expect(html).toContain("disabled");
    expect(html).not.toContain("password");
  });
});

describe("gfmToPfm", () => {
  it("leaves code as written", () => {
    const markdown =
      "`{a} ^ ~ :x[y] <b> $1$`\n\n```\n{a} ^ ~ :x[y] <b> $1$\n```";

    expect(gfmToPfm(markdown)).toBe(markdown);
  });

  it("reads a formula that starts or ends on the line of its delimiter", () => {
    expect(gfmToPfm("a\n\n$$ x = y\n+ z\n$$\n\nb")).toBe(
      "a\n\n```math\nx = y\n+ z\n```\n\nb",
    );
    expect(gfmToPfm("$$\nx = y\n+ z $$\n\nb")).toBe(
      "```math\nx = y\n+ z\n```\n\nb",
    );
    expect(gfmToPfm("$$x = y$$")).toBe("$`x = y`$");
    expect(gfmToPfmStreamed("a\n\n$$ x = y\n+ z")).toEqual({
      mathPending: true,
      source: "a\n",
    });
  });

  it("gives a tilde fence more backticks than a fence inside it", () => {
    expect(gfmToPfm("~~~md\n```js\nlet a\n```\n~~~\n\nafter")).toBe(
      "````````md\n```js\nlet a\n```\n````````\n\nafter",
    );
  });

  it("writes dollar math as PFM math", () => {
    expect(gfmToPfm("a $x^2$ b")).toBe("a $`x^2`$ b");
    expect(gfmToPfm("$$\nx\n$$")).toBe("```math\nx\n```");
    expect(gfmToPfm("a $x$ b", { disableMath: true })).toBe("a $x$ b");
    expect(gfmToPfmStreamed("a\n\n$$\nx")).toEqual({
      mathPending: true,
      source: "a\n",
    });
  });

  it("writes a setext heading as an ATX heading", () => {
    expect(gfmToPfm("Title\n===\ntext")).toBe("# Title\n\ntext");
    expect(gfmToPfm("Sub\n---")).toBe("## Sub\n");
    expect(gfmToPfm("- item\n---")).toBe("- item\n---");
  });

  it("keeps a reference link only when its definition exists", () => {
    expect(gfmToPfm("[1][2]")).toBe("[1]\\[2]");
    expect(gfmToPfm("[a][b]\n\n[b]: https://x.y")).toBe(
      "[a][b]\n\n[b]: https://x.y",
    );
  });
});
