/** Markdown structural markers used by `looksLikeMarkdown`. Inline / line-level. */
export const MARKDOWN = {
	ATX_HEADING_REGEX: /^#{1,6}\s+\S/,
	BLOCKQUOTE_REGEX: /^>\s+\S/,
	BOLD_REGEX: /\*\*[^*\n]+\*\*|__[^_\n]+__/,
	CODE_FENCE_REGEX: /^(```|~~~)/m,
	LINK_REGEX: /\[[^\]\n]+\]\([^)\s]+\)/,
	LIST_BULLET_REGEX: /^\s*[-*+]\s+\S/,
	LIST_NUMBERED_REGEX: /^\s*\d+[.)]\s+\S/,
	TABLE_SEPARATOR_REGEX: /^\s*\|?[\s:|-]+\|?\s*$/
} as const;
