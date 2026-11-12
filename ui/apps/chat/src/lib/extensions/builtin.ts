import type { ExtensionManifest } from './types';

/**
 * The extensions this build of Llama Chat is composed with. Each `load` is a
 * dynamic import, so the core never imports an extension's own code.
 */
export const BUILT_IN_EXTENSIONS: ExtensionManifest[] = [
	{ id: 'mcp', load: () => import('./mcp') }
];
