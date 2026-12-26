// The parser writes a checkbox for a task list item. Raw HTML may hold any other <input>: those are removed,
// and a checkbox cannot be changed.

import type { Element, Root } from "hast";
import type { Plugin } from "unified";
import { SKIP, visit } from "unist-util-visit";

const INPUT_TAG = "input";
const CHECKBOX_TYPE = "checkbox";

export const rehypeTaskInputs: Plugin<[], Root> = () => {
  return (tree) => {
    visit(tree, "element", (node: Element, index, parent) => {
      if (node.tagName !== INPUT_TAG) return;

      if (node.properties.type === CHECKBOX_TYPE) {
        node.properties.disabled = true;

        return;
      }

      if (!parent || index === undefined) return;

      parent.children.splice(index, 1);

      return [SKIP, index];
    });
  };
};
