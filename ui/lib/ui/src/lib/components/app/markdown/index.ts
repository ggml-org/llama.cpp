/**
 * The components that show Markdown. They build on Llama UI (@ggml-org/llama-ui), so an app that
 * uses them has it too.
 */

/** Markdown text as it streams: blocks, math, code and diagrams, with the hooks an app wires to its own dialogs. */
export { default as Markdown } from "#lib/components/app/markdown/Markdown.svelte";
/** The element that carries the Markdown styles, for other content drawn the same way. */
export { default as MarkdownSurface } from "#lib/components/app/markdown/MarkdownSurface.svelte";
export type { ScrollFollower } from "#lib/components/app/markdown/types.js";
