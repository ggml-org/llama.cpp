import { createPreTransform } from "#lib/markdown/rehype/pre-transform.js";
import {
  MERMAID_BLOCK_CLASS,
  MERMAID_LANGUAGE,
} from "#lib/markdown/constants/index.js";

/**
 * Converts mermaid code blocks to <pre class="mermaid"> for client-side rendering.
 */
export const rehypeMermaidPre = createPreTransform(
  MERMAID_LANGUAGE,
  MERMAID_BLOCK_CLASS,
);
