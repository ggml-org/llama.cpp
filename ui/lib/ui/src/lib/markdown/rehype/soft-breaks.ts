// Shows a line end inside a paragraph as a line break, as chat text means it.

import type { Element, ElementContent, Root, Text } from "hast";
import type { Plugin } from "unified";
import { SKIP, visitParents } from "unist-util-visit-parents";

const LINE_END = "\n";
const BREAK_TAG = "br";
const VERBATIM_TAGS = new Set(["pre", "code", "svg", "math"]);
// between these elements' children a line end is layout, not text
const CONTAINER_TAGS = new Set([
  "ul",
  "ol",
  "table",
  "thead",
  "tbody",
  "tr",
  "blockquote",
  "div",
  "section",
  "details",
]);

function isBreak(node: ElementContent | undefined): boolean {
  return node?.type === "element" && node.tagName === BREAK_TAG;
}

export const rehypeSoftBreaks: Plugin<[], Root> = () => {
  return (tree) => {
    visitParents(tree, "text", (node: Text, ancestors) => {
      if (!node.value.includes(LINE_END)) return;

      const parent = ancestors[ancestors.length - 1];

      if (
        ancestors.some(
          (a) => a.type === "element" && VERBATIM_TAGS.has(a.tagName),
        )
      )
        return;

      const inContainer =
        parent.type === "root" ||
        CONTAINER_TAGS.has((parent as Element).tagName);

      if (inContainer && !node.value.trim()) return;

      const siblings = parent.children as ElementContent[];
      const index = siblings.indexOf(node);
      const replacement: ElementContent[] = [];

      for (const [lineIndex, line] of node.value.split(LINE_END).entries()) {
        // the parser already wrote a hard break before this line end
        const afterBreak =
          lineIndex === 1 &&
          !replacement.length &&
          isBreak(siblings[index - 1]);

        if (lineIndex > 0 && !afterBreak) {
          replacement.push({
            children: [],
            properties: {},
            tagName: BREAK_TAG,
            type: "element",
          });
        }

        if (line) replacement.push({ type: "text", value: line });
      }

      siblings.splice(index, 1, ...replacement);

      return [SKIP, index + replacement.length];
    });
  };
};
