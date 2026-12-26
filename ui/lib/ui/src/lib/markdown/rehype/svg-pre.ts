import { createPreTransform } from "#lib/markdown/rehype/pre-transform.js";
import { SVG } from "#lib/markdown/constants/index.js";

/**
 * Converts svg code blocks to <pre class="svg-block"> for client-side rendering.
 * Also claims xml blocks whose content starts with <svg, since models often emit
 * svg inside an xml fence.
 */
export const rehypeSvgPre = createPreTransform(
  [SVG.LANGUAGE, SVG.XML_LANGUAGE],
  SVG.BLOCK_CLASS,
  (text) => text.startsWith(SVG.TAG_PREFIX),
);
