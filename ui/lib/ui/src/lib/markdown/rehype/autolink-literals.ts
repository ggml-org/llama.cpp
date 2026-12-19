// Links bare URLs and email addresses in text, as GFM autolink literals. The mdsvex parser links only <url>.

import type { Element, ElementContent, Root, Text } from "hast";
import type { Plugin } from "unified";
import { SKIP, visitParents } from "unist-util-visit-parents";

// a link starts at a word boundary, and the last label of an email domain has a letter (not foo@1.2.3)
const LITERAL =
  /(?<![\w.+@-])(?:(?:https?:\/\/|www\.)[^\s<]+|[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z0-9-]*[A-Za-z][A-Za-z0-9-]*)/g;
const TRAILING_PUNCTUATION = /[?!.,:;*_~'"]+$/;
const SKIPPED_TAGS = new Set(["a", "pre", "code", "svg", "math"]);
const ANCHOR_TAG = "a";
const SCHEME_SEPARATOR = "://";
const WWW_PREFIX = "www.";
const HTTP_PREFIX = "http://";
const MAILTO_PREFIX = "mailto:";

/** Drops trailing punctuation and a closing parenthesis that has no opening one in the link. */
function trimLiteral(literal: string): string {
  let link = literal;

  for (;;) {
    const trimmed = link.replace(TRAILING_PUNCTUATION, "");
    const unbalanced =
      trimmed.endsWith(")") &&
      trimmed.split(")").length > trimmed.split("(").length;
    const next = unbalanced ? trimmed.slice(0, -1) : trimmed;

    if (next === link) return link;

    link = next;
  }
}

function hrefOf(link: string): string {
  if (link.startsWith(WWW_PREFIX)) return `${HTTP_PREFIX}${link}`;

  return link.includes(SCHEME_SEPARATOR) ? link : `${MAILTO_PREFIX}${link}`;
}

export const rehypeAutolinkLiterals: Plugin<[], Root> = () => {
  return (tree) => {
    visitParents(tree, "text", (node: Text, ancestors) => {
      if (
        ancestors.some(
          (a) => a.type === "element" && SKIPPED_TAGS.has(a.tagName),
        )
      )
        return;

      const replacement: ElementContent[] = [];

      let last = 0;

      for (const match of node.value.matchAll(LITERAL)) {
        const link = trimLiteral(match[0]);

        if (!link) continue;

        if (match.index > last) {
          replacement.push({
            type: "text",
            value: node.value.slice(last, match.index),
          });
        }

        const anchor: Element = {
          children: [{ type: "text", value: link }],
          properties: { href: hrefOf(link) },
          tagName: ANCHOR_TAG,
          type: "element",
        };

        replacement.push(anchor);
        last = match.index + link.length;
      }

      if (!replacement.length) return;

      if (last < node.value.length) {
        replacement.push({ type: "text", value: node.value.slice(last) });
      }

      const parent = ancestors[ancestors.length - 1];
      const siblings = parent.children as ElementContent[];
      const index = siblings.indexOf(node);

      siblings.splice(index, 1, ...replacement);

      return [SKIP, index + replacement.length];
    });
  };
};
