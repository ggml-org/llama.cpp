# Markdown

`@ggml-org/llama-ui/markdown` turns the Markdown a model writes into the HTML an app shows, as the text streams in. It parses with [mdsvex](https://mdsvex.pngwn.io), sanitizes every block, and adds math, highlighted code, tables and diagram blocks.

This entry knows no app and no framework: it takes text and returns HTML strings. `@ggml-org/llama-ui/app/markdown` holds the Svelte component that draws them, with the stylesheet and the buttons' behavior (`src/lib/components/app/markdown`).

## Use

```ts
import {
  createBlockProcessor,
  MdsvexBlocks,
  preprocessLaTeX,
  renderMarkdown,
  renderParsedBlock,
} from "@ggml-org/llama-ui/markdown";

const processor = createBlockProcessor();

// a finished document
const html = await renderMarkdown("**Hello** $x^2$", processor);

// a document that grows: only the new text is parsed, and a block that did not change keeps its HTML
const blocks = new MdsvexBlocks();

for await (const text of stream) {
  for (const block of blocks.update(preprocessLaTeX(text))) {
    const blockHtml = await renderParsedBlock(block.html, processor);
  }
}

// no more text: the parser closes what it kept open
blocks.finish();
```

`createBlockProcessor` takes `disableMath`, `highlightAliases` and `passes`, the app's own rehype plugins.

```svelte
<script lang="ts">
	import { Markdown } from '@ggml-org/llama-ui/app/markdown';
</script>

<Markdown content={text} onCodePreview={(code, language) => openPreview(code, language)} />
```

The component draws a streaming code block apart, shows a placeholder for a formula still being written, and draws mermaid and SVG blocks. It opens no dialog and shows no toast: the app gets `onCodePreview`, `onDiagramPreview`, `onDiagramPreviewUpdate`, `copy` and `onclick`, and gives the header buttons of a streaming block as the `streamingActions` snippet.

## What it does

| Step                   | In                            |
| ---------------------- | ----------------------------- |
| LaTeX delimiters       | `latex-protection.ts`         |
| GitHub-style to PFM    | `gfm-to-pfm.ts`               |
| Parsing, per block     | `blocks.ts` (mdsvex)          |
| Sanitizing             | `sanitize.ts` (DOMPurify)     |
| Math, code, tables ... | `rehype/`, `processor.ts`     |
| Diagrams, in the page  | `dom/` (Pele, DOMPurify)      |
| Drawing it             | `../components/app/markdown/` |

Model output is GitHub-style Markdown and mdsvex reads its own dialect, so `gfmToPfm` rewrites what the two read differently. Still different: indented code blocks and `[label]` shortcut reference links.

## Rules

- The order is: `preprocessLaTeX` and `splitGluedClosingCodeFences`, `gfmToPfm` (model output is GFM, the parser reads PFM), `MdsvexBlocks` (only new text goes to mdsvex's `HtmlStream`, which returns HTML per block), DOMPurify (`renderParsedBlock`), then the rehype passes of `createBlockProcessor`.
- The parser has no GFM mode and no sanitizer. A syntax it would read differently from GFM is fixed in `gfmToPfm` when the parser would lose text (`{`, `^`, `~`, `:name[`, `<`, `$math$`, `~~~` fences, setext headings, `[1][2]`), and in a rehype pass when the tree only needs a change (`gfm-emphasis`, `soft-breaks`, `autolink-literals`). Add a case to `tests/unit/markdown/render.spec.ts` with each fix.
- `gfmToPfm` output must only grow at its end when its input does: `MdsvexBlocks` feeds the parser the new text, and starts over when the output changed earlier.
- A `$$` block with no closing line yet is kept from the parser (`gfmToPfmStreamed`), because KaTeX draws half a formula as an error. `MdsvexBlocks.mathPending` tells the component to show a placeholder.
- No app code: no stores, no settings, no dialogs. A pass that needs app data stays in the app and comes in through `passes`; what the `Markdown` component needs from the app comes in as props.
- Imports inside the library go through `#lib` (`#lib/markdown/blocks.js`), not relative paths. `package.json` maps `#lib` to `src/lib`, which is not published, so `scripts/rewrite-lib-imports.mjs` makes them relative in `dist` after `svelte-package`.
- A fixed set of values is an enum in `src/lib/enums` (`MarkdownCopyKind`, `MarkdownStreamingBlockKind`), not a union of strings.
- No Svelte in this folder. `dom/` is the part that needs a browser.
- The class names and data attributes in `constants/` are a contract with `markdown-content.css` and the click handlers in `Markdown.svelte`. Change them together.
- The app loads KaTeX's stylesheet and a highlight.js theme itself.
