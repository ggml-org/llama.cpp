// The mdsvex parser reads PFM, where *x* is strong and _x_ is emphasis; GFM text means *x* and _x_ as emphasis and the doubled forms as strong.
// Maps each run of nested emphasis elements the parser made (marked by EMPHASIS_MARKER) to its GFM meaning. Raw HTML has no marker and stays as written.

import type { Element, ElementContent, Root } from "hast";
import { EMPHASIS_MARKER } from "#lib/markdown/constants/index.js";
import type { Plugin } from "unified";
import { visit } from "unist-util-visit";

const STRONG_TAG = "strong";
const EMPHASIS_TAG = "em";
const EMPHASIS_TAGS = new Set<string>([STRONG_TAG, EMPHASIS_TAG]);
const STRONG_DEPTH = 2;

function isMarked(node: ElementContent | undefined): node is Element {
  return (
    node?.type === "element" &&
    EMPHASIS_TAGS.has(node.tagName) &&
    node.properties?.[EMPHASIS_MARKER.PROPERTY] !== undefined
  );
}

export const rehypeGfmEmphasis: Plugin<[], Root> = () => {
  return (tree) => {
    visit(tree, "element", (node: Element) => {
      if (!isMarked(node)) return;

      let depth = 1;
      let children = node.children;

      while (
        children.length === 1 &&
        isMarked(children[0]) &&
        children[0].tagName === node.tagName
      ) {
        children = children[0].children;
        depth++;
      }

      delete node.properties[EMPHASIS_MARKER.PROPERTY];

      if (depth > STRONG_DEPTH) {
        node.tagName = EMPHASIS_TAG;
        node.children = [
          { children, properties: {}, tagName: STRONG_TAG, type: "element" },
        ];

        return;
      }

      node.tagName = depth === STRONG_DEPTH ? STRONG_TAG : EMPHASIS_TAG;
      node.children = children;
    });
  };
};
