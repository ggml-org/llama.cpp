export { type HtmlBlock, MdsvexBlocks } from "#lib/markdown/blocks.js";
export {
  detectIncompleteCodeBlock,
  type IncompleteCodeBlock,
  splitGluedClosingCodeFences,
} from "#lib/markdown/code-fences.js";
export * from "#lib/markdown/constants/index.js";
export { getCodeInfoFromTarget } from "#lib/markdown/dom/code-info.js";
export {
  type DiagramAction,
  getDiagramButtonAction,
  renderMermaidDiagrams,
  renderSvgDiagrams,
  toggleDiagramSource,
  withThemeColors,
} from "#lib/markdown/dom/diagrams.js";
export { getImageErrorFallbackHtml } from "#lib/markdown/dom/image-error-fallback.js";
export { sanitizeSvg } from "#lib/markdown/dom/sanitize-svg.js";
export {
  mountSvgShadow,
  readSvgDimension,
} from "#lib/markdown/dom/svg-shadow.js";
export {
  gfmToPfm,
  type GfmToPfmOptions,
  gfmToPfmStreamed,
  type StreamedPfm,
} from "#lib/markdown/gfm-to-pfm.js";
export {
  maskInlineLaTeX,
  preprocessLaTeX,
} from "#lib/markdown/latex-protection.js";
export {
  type BlockProcessorOptions,
  createBlockProcessor,
  type HtmlBlockProcessor,
} from "#lib/markdown/processor.js";
export { rehypeLazyHighlight } from "#lib/markdown/rehype/lazy-highlight.js";
export { rehypeLazyKatex } from "#lib/markdown/rehype/lazy-katex.js";
export { renderMarkdown, renderParsedBlock } from "#lib/markdown/render.js";
export { escapeHtml } from "#lib/markdown/text.js";
export {
  PARSED_BLOCK_HTML_CONFIG,
  SAFE_HTML_CONFIG,
} from "#lib/markdown/sanitize.js";
