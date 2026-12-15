// Sanitization rules for raw HTML in model cards (MarkdownContent's
// allowHtml mode). Kept as its own module so the adversarial test in
// tests/client can import the exact shipped configuration.
import { EMPHASIS_MARKER } from "#lib/markdown/constants/index.js";
import DOMPurify from "dompurify";

const STYLE_ATTRIBUTE = "style";
const POSITIONED_STYLE_REGEX = /position\s*:\s*(fixed|absolute)/i;
const POSITIONED_DECLARATION_REGEX = /position\s*:\s*(fixed|absolute)\s*;?/gi;

// style is allowed for the KaTeX output, which lays its spans out with inline
// styles; a third party card can use the same attribute to draw a fixed
// overlay over the app, so positioned values are scrubbed
// without a DOM (on a server) DOMPurify has no hooks and cleans nothing: renderParsedBlock escapes there
if (DOMPurify.isSupported)
  DOMPurify.addHook("afterSanitizeAttributes", (node) => {
    if (typeof (node as Element).getAttribute !== "function") return;

    const style = (node as Element).getAttribute(STYLE_ATTRIBUTE);

    if (!style || !POSITIONED_STYLE_REGEX.test(style)) return;

    (node as Element).setAttribute(
      STYLE_ATTRIBUTE,
      style.replace(POSITIONED_DECLARATION_REGEX, ""),
    );
  });

/**
 * Explicit DOMPurify allow list: the tags and attributes model cards may use
 * plus the KaTeX output (spans with inline styles and MathML). Everything
 * else - scripts, event handlers, forms, iframes, style tags - is stripped.
 */
export const SAFE_HTML_CONFIG = {
  ALLOWED_ATTR: [
    "class",
    "style",
    "id",
    "title",
    "role",
    "aria-hidden",
    "aria-label",
    "aria-describedby",
    "aria-expanded",
    "href",
    "target",
    "rel",
    "src",
    "srcset",
    "alt",
    "width",
    "height",
    "align",
    "valign",
    "colspan",
    "rowspan",
    "controls",
    "type",
    // MathML
    "xmlns",
    "display",
    "encoding",
    "mathvariant",
  ],
  ALLOWED_TAGS: [
    // text and structure
    "a",
    "b",
    "i",
    "u",
    "s",
    "em",
    "strong",
    "code",
    "pre",
    "kbd",
    "sub",
    "sup",
    "br",
    "hr",
    "p",
    "span",
    "div",
    "blockquote",
    "center",
    "ul",
    "ol",
    "li",
    "dl",
    "dt",
    "dd",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "table",
    "thead",
    "tbody",
    "tr",
    "th",
    "td",
    "colgroup",
    "col",
    "caption",
    // media
    "img",
    "picture",
    "source",
    "figure",
    "figcaption",
    "video",
    "audio",
    // MathML, for the KaTeX output
    "math",
    "mrow",
    "mi",
    "mo",
    "mn",
    "ms",
    "mtext",
    "mfrac",
    "mroot",
    "msqrt",
    "msub",
    "msup",
    "msubsup",
    "munder",
    "mover",
    "mmultiscripts",
    "mtable",
    "mtr",
    "mtd",
    "mspace",
    "mglyph",
    "maligngroup",
    "malignmark",
    "mpadded",
    "mphantom",
    "mstyle",
    "semantics",
    "annotation",
  ],
};

/**
 * For a block the mdsvex parser wrote, sanitized before the passes add the app's own controls:
 * the same allow list plus what the parser itself writes for GFM (task boxes, strikethrough,
 * footnotes) and the marker rehypeGfmEmphasis reads.
 */
export const PARSED_BLOCK_HTML_CONFIG = {
  ...SAFE_HTML_CONFIG,
  ADD_ATTR: [EMPHASIS_MARKER.ATTRIBUTE, "checked", "disabled", "translate"],
  ADD_TAGS: ["input", "del", "section"],
};
