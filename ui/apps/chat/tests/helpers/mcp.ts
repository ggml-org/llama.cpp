import { BUILT_IN_EXTENSIONS } from '#lib/extensions/builtin.ts';
import { extensions } from '#lib/extensions/index.ts';

/** The MCP extension: its tool provider is what puts MCP among the tool sources */
export const MCP_ID = 'mcp';

extensions.register(BUILT_IN_EXTENSIONS.find((manifest) => manifest.id === MCP_ID)!);

/** Offer the MCP servers' tools, as the app does at startup */
export function activateMcp(): Promise<void> {
	return extensions.activate(MCP_ID);
}
