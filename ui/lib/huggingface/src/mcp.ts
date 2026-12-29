/**
 * The Hub's MCP server. What counts as its endpoint fails closed, as in huggingface/chat-ui: an
 * app hands this endpoint the account's token, and no other.
 */

const HUB_MCP_HOSTS: ReadonlySet<string> = new Set(['hf.co', 'huggingface.co']);
const HUB_MCP_PATH = '/mcp';
/**
 * Query keys the endpoint may carry and still be the one that is handed the token: `login` asks
 * for a sign-in, `bouquet` picks one of the server's own tool sets. Any other key, `gradio`
 * among them (it names a Space the server hands the token to), is not the endpoint.
 */
const HUB_MCP_QUERY_KEYS: ReadonlySet<string> = new Set(['login', 'bouquet']);

/** Whether a URL is the Hub's MCP endpoint: https, one of its hosts, `/mcp`, and nothing else. */
export function isHuggingFaceMcpUrl(url: string): boolean {
	try {
		const parsed = new URL(url);

		if (parsed.protocol !== 'https:' || !HUB_MCP_HOSTS.has(parsed.hostname.toLowerCase())) {
			return false;
		}

		if (parsed.port || parsed.username || parsed.password) return false;

		if (parsed.pathname !== HUB_MCP_PATH) return false;

		return [...parsed.searchParams.keys()].every((key) => HUB_MCP_QUERY_KEYS.has(key));
	} catch {
		return false;
	}
}
