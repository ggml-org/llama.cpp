import { BUILT_IN_EXTENSIONS } from '#lib/extensions/builtin.ts';
import { extensions } from '#lib/extensions/index.ts';

/** Llama Chat's own tools, the extension the app activates first at startup */
export const BUILT_IN_TOOLS_ID = 'built-in-tools';

extensions.register(BUILT_IN_EXTENSIONS.find((manifest) => manifest.id === BUILT_IN_TOOLS_ID)!);

/** Offer llama-server's, the browser's and the custom tools, as the app does */
export function activateBuiltInTools(): Promise<void> {
	return extensions.activate(BUILT_IN_TOOLS_ID);
}
