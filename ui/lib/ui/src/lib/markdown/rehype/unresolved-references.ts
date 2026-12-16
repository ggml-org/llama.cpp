// A reference link whose definition never came is drawn as it was written, `[text][label]`.
// The parser writes it as a link with no href, which holds what followed its text.

import type { Element, ElementContent, Root } from "hast";
import type { Plugin } from "unified";
import { SKIP, visit } from "unist-util-visit";

const ANCHOR_TAG = "a";
const REFERENCE_PROPERTY = "dataReference";
const REFERENCE_OPEN = "[";

export const rehypeUnresolvedReferences: Plugin<[], Root> = () => {
  return (tree) => {
    visit(tree, "element", (node: Element, index, parent) => {
      const written = node.properties?.[REFERENCE_PROPERTY];

      if (node.tagName !== ANCHOR_TAG || typeof written !== "string") return;

      delete node.properties[REFERENCE_PROPERTY];

      if (node.properties.href || !parent || index === undefined) return;

      const replacement: ElementContent[] = [
        { type: "text", value: REFERENCE_OPEN },
        ...node.children,
        { type: "text", value: written },
      ];

      parent.children.splice(index, 1, ...replacement);

      return [SKIP, index + replacement.length];
    });
  };
};
