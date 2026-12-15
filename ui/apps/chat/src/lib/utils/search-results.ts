import type { SearchResult } from '#lib/types/search.js';

/**
 * Parsers for MCP web-search tool responses shaped like:
 *
 *     Title: <text>
 *     URL: <https url>
 *     Published: <iso date or N/A>
 *     Author: <name or N/A>
 *     Highlights:
 *     <multi-line excerpt>
 *     ---
 *     Title: <next result>
 *     ...
 *
 * The model is content-driven (any tool emitting `Title:` / `URL:` lines
 * separated by `---` qualifies), so it adapts to other web-search MCP
 * servers without hardcoding tool names.
 *
 * Also read: the numbered list the DuckDuckGo MCP server writes, each
 * result a title under its number with indented `URL:` and `Summary:`
 * lines, the summary taken as the result's highlights:
 *
 *     Found 10 search results:
 *
 *     1. <title>
 *        URL: <https url>
 *        Summary: <excerpt>
 *
 *     2. <next title>
 *     ...
 */

const SEPARATOR_LINE_RE = /^\s*---\s*$/;
const URL_SCHEME_RE = /^https?:\/\//i;
// Match either Unix or Windows line endings so chunking/parsing handles
// payloads written by either scheme without off-by-one mismatches.
const LINE_BREAK_RE = /\r?\n/;
// Sentinel the search-result wire format uses when a field is absent
// (e.g. `Author: N/A`). Treated identically to a missing field so the
// rendered card hides the row either way.
const NOT_AVAILABLE_VALUE = 'N/A';
// Section header that announces the start of the multi-line Highlights
// block. Everything from that line onward (until the next `---`
// separator or end of chunk) is captured verbatim as highlight text
// instead of being re-scanned for `Title:`/`URL:`/... field lines.
const HIGHLIGHTS_SECTION_HEADER = 'Highlights:';
// Field name conventionally used by web-search tools (Exa etc.) as the
// user-supplied query parameter. Extracted so future tool schemas that
// adopt the same convention stay grep-compatible with this parser.
const SEARCH_TOOL_QUERY_FIELD = 'query';
// URL schemes the favicon helper will resolve to a hosted favicon. Any
// other scheme (e.g. data:, blob:) intentionally returns null so the UI
// can fall back to a generic globe icon.
const RESOLVABLE_URL_PROTOCOLS: readonly string[] = ['https:', 'http:'];
// Conventional favicon path served by virtually every web host.
// Appended to the URL origin as a best-effort lookup target; ignore
// 404s at render time.
const FAVICON_PATH = '/favicon.ico';

// Wire-format field names emitted by the search-result parser. String
// values match the keys the chunk parser writes into the `fields` map
// (and that callers read off `SearchResult`), so `FieldKey.TITLE` is a
// drop-in for the literal `'title'`.
enum FieldKey {
	AUTHOR = 'author',
	PUBLISHED = 'published',
	TITLE = 'title',
	URL = 'url'
}
// The numbered list's lines: a result's number and title, then its fields.
const NUMBERED_TITLE_RE = /^\d+\.\s+(.+)$/;
const NUMBERED_URL_PREFIX = 'URL:';
const NUMBERED_SUMMARY_PREFIX = 'Summary:';
const FIELD_PREFIXES: ReadonlyArray<{ key: FieldKey; prefix: string }> = [
	{ key: FieldKey.TITLE, prefix: 'Title:' },
	{ key: FieldKey.URL, prefix: 'URL:' },
	{ key: FieldKey.PUBLISHED, prefix: 'Published:' },
	{ key: FieldKey.AUTHOR, prefix: 'Author:' }
];

/**
 * Split a tool result string into individual search-result chunks by
 * scanning line-by-line for `---` separator rows. Handles multi-line
 * safely (line-aware, not regex on the full string) so trailing /
 * leading / consecutive separators are not lost.
 */
function splitChunks(text: string): string[] {
	const lines = text.split(LINE_BREAK_RE);
	const chunks: string[] = [];

	let buffer: string[] = [];

	for (const line of lines) {
		if (SEPARATOR_LINE_RE.test(line)) {
			if (buffer.length > 0) {
				chunks.push(buffer.join('\n'));
				buffer = [];
			}
		} else {
			buffer.push(line);
		}
	}

	if (buffer.length > 0) chunks.push(buffer.join('\n'));

	return chunks;
}

/**
 * Parse a single chunk into a SearchResult. Returns null when the chunk
 * has neither a title nor a URL — those are required for an entry to be
 * actionable (otherwise it is almost certainly malformed or a stray
 * separator line).
 */
function parseChunk(chunk: string): SearchResult | null {
	const trimmed = chunk.trim();

	if (!trimmed) return null;

	const lines = chunk.split(LINE_BREAK_RE);
	const fields: Record<FieldKey, string | undefined> = {
		[FieldKey.AUTHOR]: undefined,
		[FieldKey.PUBLISHED]: undefined,
		[FieldKey.TITLE]: undefined,
		[FieldKey.URL]: undefined
	};
	const highlightLines: string[] = [];

	let inHighlights = false;

	for (const line of lines) {
		if (!inHighlights && line.trim() === HIGHLIGHTS_SECTION_HEADER) {
			inHighlights = true;

			continue;
		}

		if (inHighlights) {
			highlightLines.push(line);

			continue;
		}

		for (const { key, prefix } of FIELD_PREFIXES) {
			if (!line.startsWith(prefix)) continue;

			const value = line.slice(prefix.length).trim();

			if (value && value !== NOT_AVAILABLE_VALUE) {
				fields[key] = value;
			}

			break;
		}
	}

	if (!fields[FieldKey.TITLE] || !fields[FieldKey.URL] || !URL_SCHEME_RE.test(fields[FieldKey.URL]))
		return null;

	const highlights = highlightLines.join('\n').trim();
	const result: SearchResult = {
		title: fields[FieldKey.TITLE],
		url: fields[FieldKey.URL]
	};

	if (fields[FieldKey.PUBLISHED]) result.published = fields[FieldKey.PUBLISHED];

	if (fields[FieldKey.AUTHOR]) result.author = fields[FieldKey.AUTHOR];

	if (highlights) result.highlights = highlights;

	return result;
}

/**
 * Parse the numbered list: a result starts at its number and title, and
 * takes the `URL:` and `Summary:` lines under it, a summary going on over
 * any further indented lines. A result without an http(s) URL is left out,
 * as in the format above: the server writes a `ref://` token for a long one.
 */
function parseNumberedList(text: string): SearchResult[] {
	const results: SearchResult[] = [];

	let current: SearchResult | null = null;
	let summaryLines: string[] | null = null;

	const finish = () => {
		if (!current) return;

		const summary = summaryLines?.join(' ').trim();

		if (summary) current.highlights = summary;

		if (URL_SCHEME_RE.test(current.url)) results.push(current);

		current = null;
		summaryLines = null;
	};

	for (const line of text.split(LINE_BREAK_RE)) {
		const title = NUMBERED_TITLE_RE.exec(line);

		if (title) {
			finish();
			current = { title: title[1].trim(), url: '' };

			continue;
		}

		if (!current) continue;

		const field = line.trim();

		if (field.startsWith(NUMBERED_URL_PREFIX)) {
			current.url = field.slice(NUMBERED_URL_PREFIX.length).trim();
			summaryLines = null;
		} else if (field.startsWith(NUMBERED_SUMMARY_PREFIX)) {
			summaryLines = [field.slice(NUMBERED_SUMMARY_PREFIX.length).trim()];
		} else if (summaryLines && field) {
			summaryLines.push(field);
		}
	}

	finish();

	return results;
}

const EMPTY_SEARCH_RESULTS: SearchResult[] = [];

/**
 * Cheap prefilter for the wire formats: a parseable result needs a `URL:`
 * line and either a `Title:` line or a `Summary:` one (the numbered list),
 * so a blob missing those substrings can never yield a result. A few
 * substring scans cost far less than the line-split parse for the megabyte
 * tool results exec and file tools emit.
 */
export function looksLikeSearchResult(text: string | undefined | null): boolean {
	if (!text || !text.includes('URL:')) return false;

	return text.includes('Title:') || text.includes(NUMBERED_SUMMARY_PREFIX);
}

/** Bounded cache for extractSearchResults results. */
const SEARCH_RESULTS_CACHE_MAX_SIZE = 32;
const searchResultsCache = new Map<string, SearchResult[]>();

/**
 * Extract a SearchResult[] from a tool-result string. Returns `[]` when
 * the input does not match the expected shape — useful for branching
 * between dedicated search-results rendering and the generic tool-call
 * block. Memoized: called per render during streaming on unchanged
 * tool result strings.
 */
export function extractSearchResults(text: string | undefined | null): SearchResult[] {
	if (!text || !looksLikeSearchResult(text)) return EMPTY_SEARCH_RESULTS;

	const cached = searchResultsCache.get(text);

	if (cached) return cached;

	let results: SearchResult[] = [];

	for (const chunk of splitChunks(text)) {
		const parsed = parseChunk(chunk);

		if (parsed) results.push(parsed);
	}

	// not the `Title:` blocks: the numbered list
	if (results.length === 0) results = parseNumberedList(text);

	if (searchResultsCache.size >= SEARCH_RESULTS_CACHE_MAX_SIZE) {
		searchResultsCache.delete(searchResultsCache.keys().next().value!);
	}

	searchResultsCache.set(text, results);

	return results;
}

/** Bounded cache for extractSearchQuery results. */
const SEARCH_QUERY_CACHE_MAX_SIZE = 32;
const searchQueryCache = new Map<string, string>();

/**
 * Best-effort extraction of the search query out of a tool call's JSON
 * argument blob. Currently looks for a `query` field (the convention
 * used by Exa and most web-search MCP servers); returns an empty string
 * if it cannot be located. Memoized: called per render during streaming
 * on unchanged tool args strings.
 */
export function extractSearchQuery(toolArgs: string | undefined | null): string {
	if (!toolArgs) return '';

	const cached = searchQueryCache.get(toolArgs);

	if (cached !== undefined) return cached;

	let result = '';

	try {
		const parsed: unknown = JSON.parse(toolArgs);

		if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
			const candidate = (parsed as Record<string, unknown>)[SEARCH_TOOL_QUERY_FIELD];

			if (typeof candidate === 'string') result = candidate.trim();
		}
	} catch {
		result = '';
	}

	if (searchQueryCache.size >= SEARCH_QUERY_CACHE_MAX_SIZE) {
		searchQueryCache.delete(searchQueryCache.keys().next().value!);
	}

	searchQueryCache.set(toolArgs, result);

	return result;
}

/**
 * Resolve a best-effort favicon URL for a search result, derived from the
 * result's origin (`https://host/favicon.ico`). Returns `null` when the
 * URL is malformed, has no recognizable host, or uses a non-http(s)
 * scheme — callers should fall back to a generic globe icon.
 */
export function faviconForUrl(url: string): string | null {
	try {
		const parsed = new URL(url);

		if (!RESOLVABLE_URL_PROTOCOLS.includes(parsed.protocol)) return null;

		return `${parsed.protocol}//${parsed.host}${FAVICON_PATH}`;
	} catch {
		return null;
	}
}

// Web-search MCP servers broadly follow the `web_search` token convention
// for their primary tool, but the rich pill UI makes assumptions about
// both the request shape (single `query` string) and the response shape
// (Title:/URL:/Published:/Author:/Highlights blocks). Adding a tool here
// is a deliberate signal that the renderer is known to handle its output.
// Continued maintenance note: when broadening this list, verify both the
// tool schema and the response format against the supported spec above.
// `duckduckgo_search` is the DuckDuckGo MCP server's `search`, as llama-server names it after
// the server in its config file.
export const SUPPORTED_WEB_SEARCH_TOOL_NAMES: readonly string[] = [
	'web_search_exa',
	'duckduckgo_search'
];

/**
 * True when the tool's name is in the explicit allow-list of web-search
 * tools above. Returned to the dispatcher so it can route the call's UI
 * early (before results arrive) without false-firing on non-web-search
 * tools that also happen to accept a `query` argument.
 */
export function isWebSearchToolName(toolName: string | undefined | null): boolean {
	if (!toolName) return false;

	// llama-server names a tool after its server's key in mcp.json, whatever its case
	return SUPPORTED_WEB_SEARCH_TOOL_NAMES.includes(toolName.toLowerCase());
}
