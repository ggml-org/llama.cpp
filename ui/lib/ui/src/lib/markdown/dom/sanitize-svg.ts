import { SVG } from "#lib/markdown/constants/index.js";
import DOMPurify from "dompurify";

/**
 * animate and set can retarget href or xlink:href to a javascript: uri through
 * to, from, by or values, none of which DOMPurify checks as a uri. Dropping
 * attributeName in that case leaves the animation inert.
 */
if (DOMPurify.isSupported)
  DOMPurify.addHook("uponSanitizeAttribute", (_node, data) => {
    if (
      data.attrName === "attributename" &&
      /href$/i.test(data.attrValue.trim())
    ) {
      data.keepAttr = false;
    }
  });

/**
 * Sanitizes a raw svg string for safe inline rendering.
 * Returns the cleaned svg markup, or an empty string when the input is not a
 * usable svg, exceeds the size ceiling, or sanitizes to nothing. An empty
 * return tells the caller to keep the raw code block instead of rendering.
 */
export function sanitizeSvg(source: string): string {
  const trimmed = source.trim();

  if (!DOMPurify.isSupported) return "";

  if (!trimmed || trimmed.length > SVG.MAX_BYTES) return "";

  if (!trimmed.startsWith(SVG.TAG_PREFIX)) return "";

  const clean = DOMPurify.sanitize(
    trimmed,
    SVG.SANITIZE_CONFIG,
  ) as unknown as string;

  if (!clean || !clean.includes(SVG.TAG_PREFIX)) return "";

  return clean;
}
