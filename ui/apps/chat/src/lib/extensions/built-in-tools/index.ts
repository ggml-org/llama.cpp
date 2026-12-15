import { browserToolProvider } from '#lib/extensions/built-in-tools/browser.ts';
import { customToolProvider } from '#lib/extensions/built-in-tools/custom.ts';
import type { Extension } from '#lib/extensions/types.ts';

const builtInTools: Extension = {
	activate(ctx) {
		ctx.contribute('tools', browserToolProvider);
		ctx.contribute('tools', customToolProvider);
	}
};

export default builtInTools;
