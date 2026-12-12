import { MimeTypeAudio, MimeTypeImage } from '#lib/enums/index.ts';
import type { AgenticConfig } from '#lib/types/agentic.js';

export const ATTACHMENT_SAVED_REGEX = /\[Attachment saved: ([^\]]+)\]/;

// JSON detection: an attachment placeholder also starts with `[`, but is
// plain text (`[Attachment saved: ...]`), not an array literal. Require the
// first array value (or the closing bracket for an empty array) to look like
// a valid JSON token before attempting JSON.parse.
export const TOOL_RESULT_JSON_OPEN_REGEX = /^(?:\{|\[\s*(?:[[\]"{\-0-9]|true|false|null))/;

// Search-summary wire format used by file-glob and grep tools:
//   <matches>
//   ---
//   Total matches: N
export const SEARCH_SUMMARY = {
	SEPARATOR: '---\n',
	TOTAL_REGEX: /Total matches:\s*(\d+)/
} as const;

// Separator rendered between stats in the tool-result footer (e.g. between a
// result message and the byte/edit count). Plain ASCII spaces bracket a hyphen
// so the whole " - " sits on one visual line even when the surrounding text
// wraps mid-paragraph.
export const RESULT_STAT_SEPARATOR = ' - ';

// Separator between the assistant text sections of a grouped agentic
// session when they are joined for the clipboard.
export const AGENTIC_TEXT_COPY_SEPARATOR = '\n\n';

export const DEFAULT_AGENTIC_CONFIG: AgenticConfig = {
	enabled: true,
	maxTurns: 100
} as const;

export const REASONING_TAGS = {
	END: '</think>',
	START: '<think>'
} as const;

/**
 * @deprecated Legacy reasoning tags - only used for migration of old stored messages.
 * New messages use the dedicated reasoningContent field.
 */
export const LEGACY_REASONING_TAGS = {
	END: '<<<reasoning_content_end>>>',
	START: '<<<reasoning_content_start>>>'
} as const;

/**
 * @deprecated Legacy regex patterns - only used for migration of old stored messages.
 */
export const LEGACY_AGENTIC_REGEX = {
	AGENTIC_TOOL_CALL_BLOCK: /\n*<<<AGENTIC_TOOL_CALL_START>>>[\s\S]*?<<<AGENTIC_TOOL_CALL_END>>>/g,
	AGENTIC_TOOL_CALL_OPEN: /\n*<<<AGENTIC_TOOL_CALL_START>>>[\s\S]*$/,
	COMPLETED_TOOL_CALL:
		/<<<AGENTIC_TOOL_CALL_START>>>\n<<<TOOL_NAME:(.+?)>>>\n<<<TOOL_ARGS_START>>>([\s\S]*?)<<<TOOL_ARGS_END>>>([\s\S]*?)<<<AGENTIC_TOOL_CALL_END>>>/g,
	HAS_LEGACY_MARKERS: /<<<(?:AGENTIC_TOOL_CALL_START|reasoning_content_start)>>>/,
	REASONING_BLOCK: /<<<reasoning_content_start>>>[\s\S]*?<<<reasoning_content_end>>>/g,
	REASONING_EXTRACT: /<<<reasoning_content_start>>>([\s\S]*?)<<<reasoning_content_end>>>/,
	REASONING_OPEN: /<<<reasoning_content_start>>>[\s\S]*$/
} as const;

// Regex for matching base64-encoded data URIs
export const DATA_URI_BASE64_REGEX = /^data:([^;]+);base64,([A-Za-z0-9+/]+=*)$/;

// Prefix for the filenames of the images and audio a tool result returns
export const MCP_ATTACHMENT_NAME_PREFIX = 'mcp-attachment';

// Default file extension for unknown image types
export const DEFAULT_IMAGE_EXTENSION = 'img';

// Default file extension for unknown audio types
export const DEFAULT_AUDIO_EXTENSION = 'mp3';

/**
 * Mapping from image MIME types to file extensions.
 * Used for generating attachment filenames from MIME types.
 */
export const IMAGE_MIME_TO_EXTENSION: Record<string, string> = {
	[MimeTypeImage.GIF]: 'gif',
	[MimeTypeImage.JPEG]: 'jpg',
	[MimeTypeImage.JPG]: 'jpg',
	[MimeTypeImage.PNG]: 'png',
	[MimeTypeImage.WEBP]: 'webp'
} as const;

/**
 * Mapping from audio MIME types to file extensions.
 * Used for generating attachment filenames from MIME types.
 */
export const AUDIO_MIME_TO_EXTENSION: Record<string, string> = {
	[MimeTypeAudio.MP3]: 'mp3',
	[MimeTypeAudio.MP3_MPEG]: 'mp3',
	[MimeTypeAudio.VND_WAVE]: 'wav',
	[MimeTypeAudio.WAV]: 'wav',
	[MimeTypeAudio.WAVE]: 'wav',
	[MimeTypeAudio.X_PN_WAV]: 'wav',
	[MimeTypeAudio.X_WAV]: 'wav',
	[MimeTypeAudio.X_WAVE]: 'wav'
} as const;
