import McpLogo from '#lib/components/app/misc/McpLogo.svelte';
import { SettingsMcpServers } from '#lib/extensions/mcp/components/index.ts';
import type { ExtensionContext } from '#lib/extensions/types.ts';

const MCP_SERVERS_ACTION_ID = 'mcp-servers';
/** Name of the MCP servers page in the MCP section. */
const MCP_SERVERS_PAGE_TITLE = 'MCP servers';

/** The MCP servers' page, in the MCP section: an empty state until a server is added. */
export function contributeSettings(ctx: ExtensionContext): void {
	ctx.contribute('settingsActions', {
		icon: McpLogo,
		id: MCP_SERVERS_ACTION_ID,
		page: SettingsMcpServers,
		title: MCP_SERVERS_PAGE_TITLE
	});
}
