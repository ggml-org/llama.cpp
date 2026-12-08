import { AGENTIC_ENABLED } from '#lib/constants/index.ts';
import type { ExtensionManifest } from '#lib/extensions/types.ts';

/**
 * The extensions this build of Llama Chat is composed with. Each `load` is a
 * dynamic import, so the core never imports an extension's own code. A
 * chat-only build (VITE_PUBLIC_AGENTIC=false) has no tools, so it is composed
 * without MCP.
 */
export const BUILT_IN_EXTENSIONS: ExtensionManifest[] = AGENTIC_ENABLED
	? [{ id: 'mcp', load: () => import('#lib/extensions/mcp/index.ts') }]
	: [];
