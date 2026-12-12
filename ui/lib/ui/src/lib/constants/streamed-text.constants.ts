/** How streamed text comes in: once, from transparent and blurred. */
export const STREAMED_TEXT_FADE = {
  DURATION_MS: 400,
  EASING: "ease-out",
  /** A line that is still being written shows after this long with no new text. */
  HOLD_IDLE_MS: 800,
  KEYFRAMES: [{ filter: "blur(4px)", opacity: 0 }, {}],
  /** More text than this in one update was loaded, not streamed, and shows at once. */
  MAX_CHARS_PER_UPDATE: 400,
  REDUCED_MOTION_QUERY: "(prefers-reduced-motion: reduce)",
  /** A word with the whitespace after it, or the whitespace before the first word. */
  WORD_REGEX: /\s+|\S+\s*/g,
} as const;
