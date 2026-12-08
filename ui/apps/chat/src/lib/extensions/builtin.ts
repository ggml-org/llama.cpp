import { AGENTIC_ENABLED } from '#lib/constants/index.ts';
import type { ExtensionManifest } from '#lib/extensions/types.ts';

/**
 * The extensions this build of Llama Chat is composed with, all on by default. Each `load` is a
 * dynamic import, so the core never imports an extension's own code. Their contributions come
 * in this order: Llama Chat's own tools first. A chat-only build (VITE_PUBLIC_AGENTIC=false) has
 * no tools, so it is composed without either.
 */
export const BUILT_IN_EXTENSIONS: ExtensionManifest[] = AGENTIC_ENABLED
	? [
			{ id: 'built-in-tools', load: () => import('#lib/extensions/built-in-tools/index.ts') },
			{ id: 'mcp', load: () => import('#lib/extensions/mcp/index.ts') }
		]
	: [];
