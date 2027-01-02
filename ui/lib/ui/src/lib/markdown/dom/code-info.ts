/**
 * Utility functions for markdown processing in MarkdownContent component.
 */

import {
  MARKDOWN_DATA_ATTRS,
  MARKDOWN_SELECTOR,
} from "#lib/markdown/constants/index.js";

export interface CodeInfo {
  rawCode: string;
  language: string;
}

/**
 * Extracts code information from a button click target within a code block.
 * @param target - The clicked button element
 * @returns Object with rawCode and language, or null if extraction fails
 */
export function getCodeInfoFromTarget(target: HTMLElement): CodeInfo | null {
  const wrapper = target.closest(MARKDOWN_SELECTOR.CODE_BLOCK_WRAPPER);

  if (!wrapper) {
    console.error("No wrapper found");

    return null;
  }

  const codeElement = wrapper.querySelector<HTMLElement>(
    `code[${MARKDOWN_DATA_ATTRS.CODE_ID}]`,
  );

  if (!codeElement) {
    console.error("No code element found in wrapper");

    return null;
  }

  const rawCode = codeElement.textContent ?? "";
  const languageLabel = wrapper.querySelector<HTMLElement>(".code-language");
  const language = languageLabel?.textContent?.trim() || "text";

  return { language, rawCode };
}
