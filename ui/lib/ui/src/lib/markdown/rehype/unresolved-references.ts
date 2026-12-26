// A reference whose definition never came is drawn as it was written, `[text][label]` or `![alt][label]`.
// The parser writes it as a link with no href or an image with no src, which holds what followed its text.

import type { Element, ElementContent, Root } from "hast";
import type { Plugin } from "unified";
import { SKIP, visit } from "unist-util-visit";

const ANCHOR_TAG = "a";
const IMAGE_TAG = "img";
const REFERENCE_PROPERTY = "dataReference";
const LINK_OPEN = "[";
const IMAGE_OPEN = "![";

export const rehypeUnresolvedReferences: Plugin<[], Root> = () => {
  return (tree) => {
    visit(tree, "element", (node: Element, index, parent) => {
      const written = node.properties?.[REFERENCE_PROPERTY];
      const isImage = node.tagName === IMAGE_TAG;

      if (
        (node.tagName !== ANCHOR_TAG && !isImage) ||
        typeof written !== "string"
      )
        return;

      delete node.properties[REFERENCE_PROPERTY];

      if (
        (isImage ? node.properties.src : node.properties.href) ||
        !parent ||
        index === undefined
      )
        return;

      const replacement: ElementContent[] = isImage
        ? [
            {
              type: "text",
              value: IMAGE_OPEN + String(node.properties.alt ?? "") + written,
            },
          ]
        : [
            { type: "text", value: LINK_OPEN },
            ...node.children,
            { type: "text", value: written },
          ];

      parent.children.splice(index, 1, ...replacement);

      return [SKIP, index + replacement.length];
    });
  };
};
