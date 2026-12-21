import { BUILT_IN_EXTENSIONS } from '#lib/extensions/builtin.ts';
import { extensions } from '#lib/extensions/index.ts';

/** Llama Chat's own tools, the extension the app activates first at startup */
export const BUILT_IN_TOOLS_ID = 'built-in-tools';

const builtin = BUILT_IN_EXTENSIONS.find((manifest) => manifest.id === BUILT_IN_TOOLS_ID)!;

extensions.register({
	id: BUILT_IN_TOOLS_ID,
	async load() {
		const { default: tools } = await builtin.load();
		const { llamaServerToolProvider } = await import('./llama-server');

		return {
			default: {
				activate(ctx) {
					ctx.contribute('tools', llamaServerToolProvider);

					return tools.activate(ctx);
				}
			}
		};
	}
});

export function activateBuiltInTools(): Promise<void> {
	return extensions.activate(BUILT_IN_TOOLS_ID);
}
