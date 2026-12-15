import { CODE_BLOCK_CLASS } from "#lib/constants/index.js";
import { MARKDOWN_DATA_ATTRS } from "#lib/markdown/constants/data-attrs.js";

/** Selectors of what the passes write, for the code that wires it in the page. */
export const MARKDOWN_SELECTOR = {
  CODE_BLOCK_WRAPPER: `.${CODE_BLOCK_CLASS.WRAPPER}`,
  COPY_BTN: `.${CODE_BLOCK_CLASS.COPY_BTN}`,
  IMAGE_NOT_ERROR_BOUND: `img:not([${MARKDOWN_DATA_ATTRS.ERROR_BOUND}])`,
  PREVIEW_BTN: `.${CODE_BLOCK_CLASS.PREVIEW_BTN}`,
} as const;

/** Classes the Markdown component writes itself. */
export const MARKDOWN_CLASS = {
  IMAGE_LOAD_ERROR: "image-load-error",
} as const;

/** The attribute the parser sets on the emphasis it made, and its hast property. Raw <strong> and <em> have none. */
export const EMPHASIS_MARKER = {
  ATTRIBUTE: "data-md",
  PROPERTY: "dataMd",
} as const;
