import {
	MEDIUM_DURATION_THRESHOLD,
	MS_PER_SECOND,
	RELATIVE_TIME_MAX_DAYS,
	SECONDS_PER_DAY,
	SECONDS_PER_HOUR,
	SECONDS_PER_MINUTE,
	SHORT_DURATION_THRESHOLD
} from '#lib/constants/index.ts';

export { formatParameters } from '@ggml-org/llama-ui/models';

/**
 * A speed in tokens per second. A run generating text is read to its decimal; reading a prompt runs
 * orders faster, where a decimal is one more digit of noise. The unit is the caller's (STATS_UNITS).
 */
export function formatTokensPerSecond(tokensPerSecond: number): string {
	return tokensPerSecond >= 100
		? Math.round(tokensPerSecond).toLocaleString()
		: tokensPerSecond.toFixed(1);
}

/**
 * Formats file size in bytes to human readable format
 * Supports Bytes, KB, MB, and GB
 *
 * @param bytes - File size in bytes (or unknown for safety)
 * @returns Formatted file size string
 */
export function formatFileSize(bytes: number | unknown): string {
	if (typeof bytes !== 'number') return 'Unknown';

	if (bytes === 0) return '0 Bytes';

	const k = 1024;
	const sizes = ['Bytes', 'KB', 'MB', 'GB'];
	const i = Math.floor(Math.log(bytes) / Math.log(k));

	return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

/** Separator between the context values shown for one model, e.g. `8192 / 4096`. */
const CONTEXT_VALUE_SEPARATOR = ' / ';
/** Unit the context values are shown in. */
const CONTEXT_UNIT = 'tokens';
/** Shown where a value is unknown. */
const UNKNOWN_VALUE = '-';

/**
 * Context window of a model: `configured / supported tokens`, or whichever is known.
 * Equal values collapse to one, `131 072 tokens` instead of `131 072 / 131 072 tokens`.
 */
export function formatContextLength(values: number[]): string {
	const unique = [...new Set(values)];

	return unique.length
		? `${unique.map((value) => formatNumber(value)).join(CONTEXT_VALUE_SEPARATOR)} ${CONTEXT_UNIT}`
		: UNKNOWN_VALUE;
}

/**
 * Format number with locale-specific thousands separators
 *
 * @param num - Number to format
 * @returns Human-readable number
 */
export function formatNumber(num: number | unknown): string {
	if (typeof num !== 'number') return 'Unknown';

	return num.toLocaleString();
}

/**
 * Format JSON string with pretty printing (2-space indentation)
 * Returns original string if parsing fails
 *
 * @param jsonString - JSON string to format
 * @returns Pretty-printed JSON string or original if invalid
 */
export function formatJsonPretty(jsonString: string): string {
	try {
		const parsed = JSON.parse(jsonString);

		return JSON.stringify(parsed, null, 2);
	} catch {
		return jsonString;
	}
}

/**
 * Formats a past timestamp as a coarse relative label.
 * Examples: "just now", "37 minutes ago", "1 hour ago", "3 days ago"
 *
 * @param timestamp - Epoch milliseconds in the past
 * @returns Relative time string
 */
export function formatRelativeTime(timestamp: number): string {
	const elapsedSeconds = (Date.now() - timestamp) / MS_PER_SECOND;
	const plural = (value: number, unit: string) => `${value} ${unit}${value === 1 ? '' : 's'} ago`;

	if (elapsedSeconds < SECONDS_PER_MINUTE) return 'just now';

	if (elapsedSeconds < SECONDS_PER_HOUR) {
		return plural(Math.floor(elapsedSeconds / SECONDS_PER_MINUTE), 'minute');
	}

	if (elapsedSeconds < SECONDS_PER_DAY) {
		return plural(Math.floor(elapsedSeconds / SECONDS_PER_HOUR), 'hour');
	}

	if (elapsedSeconds < RELATIVE_TIME_MAX_DAYS * SECONDS_PER_DAY) {
		return plural(Math.floor(elapsedSeconds / SECONDS_PER_DAY), 'day');
	}

	return new Date(timestamp).toLocaleDateString();
}

function pad2(value: number): string {
	return String(value).padStart(2, '0');
}

/** ISO 8601 in local time, e.g. `2026-08-17T14:05:09+02:00` */
export function formatLocalIso(date: Date): string {
	// getTimezoneOffset() counts minutes behind UTC, ISO 8601 counts them ahead
	const offset = -date.getTimezoneOffset();
	const sign = offset < 0 ? '-' : '+';
	const absOffset = Math.abs(offset);
	const day = `${date.getFullYear()}-${pad2(date.getMonth() + 1)}-${pad2(date.getDate())}`;
	const time = `${pad2(date.getHours())}:${pad2(date.getMinutes())}:${pad2(date.getSeconds())}`;

	return `${day}T${time}${sign}${pad2(Math.floor(absOffset / 60))}:${pad2(absOffset % 60)}`;
}

/**
 * Format time as HH:MM:SS in 24-hour format
 *
 * @param date - Date object to format
 * @returns Formatted time string (HH:MM:SS)
 */
export function formatTime(date: Date): string {
	return date.toLocaleTimeString('en-US', {
		hour: '2-digit',
		hour12: false,
		minute: '2-digit',
		second: '2-digit'
	});
}

/**
 * Formats milliseconds to a human-readable time string for performance metrics.
 * Examples: "4h 12min 54s", "12min 34s", "45s", "0.5s"
 *
 * @param ms - Time in milliseconds
 * @returns Formatted time string
 */
export function formatPerformanceTime(ms: number): string {
	if (ms < 0) return '0s';

	const totalSeconds = ms / MS_PER_SECOND;

	if (totalSeconds < SHORT_DURATION_THRESHOLD) {
		return `${totalSeconds.toFixed(1)}s`;
	}

	if (totalSeconds < MEDIUM_DURATION_THRESHOLD) {
		return `${totalSeconds.toFixed(1)}s`;
	}

	const hours = Math.floor(totalSeconds / SECONDS_PER_HOUR);
	const minutes = Math.floor((totalSeconds % SECONDS_PER_HOUR) / SECONDS_PER_MINUTE);
	const seconds = Math.floor(totalSeconds % SECONDS_PER_MINUTE);
	const parts: string[] = [];

	if (hours > 0) {
		parts.push(`${hours}h`);
	}

	if (minutes > 0) {
		parts.push(`${minutes}min`);
	}

	if (seconds > 0 || parts.length === 0) {
		parts.push(`${seconds}s`);
	}

	return parts.join(' ');
}

/**
 * A running time that ticks once a second: whole seconds under a minute, so
 * the label does not flicker every tick, then as formatPerformanceTime.
 */
export function formatElapsedTime(ms: number): string {
	const elapsedMs = Math.max(0, ms);

	return elapsedMs < SECONDS_PER_MINUTE * MS_PER_SECOND
		? `${Math.floor(elapsedMs / MS_PER_SECOND)}s`
		: formatPerformanceTime(elapsedMs);
}

/**
 * Formats attachment content for API requests with consistent header style.
 * Used when converting message attachments to text content parts.
 *
 * @param label - Type label (e.g., 'File', 'PDF File', 'MCP Prompt')
 * @param name - File or attachment name
 * @param content - The actual content to include
 * @param extra - Optional extra info to append to name (e.g., server name for MCP)
 * @returns Formatted string with header and content
 */
export function formatAttachmentText(
	label: string,
	name: string,
	content: string,
	extra?: string
): string {
	const header = extra ? `${name} (${extra})` : name;

	return `\n\n--- ${label}: ${header} ---\n${content}`;
}
