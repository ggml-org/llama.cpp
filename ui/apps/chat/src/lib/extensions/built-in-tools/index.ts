/**
 * Llama Chat's own tools, contributed through the same `tools` point as MCP's: llama-server's,
 * the browser's, and the ones written as JSON schema in Custom JSON. They are activated before
 * any other extension, so a tool name both offer resolves to them.
 */

import { browserToolProvider } from '#lib/extensions/built-in-tools/browser.ts';
import { customToolProvider } from '#lib/extensions/built-in-tools/custom.ts';
import { llamaServerToolProvider } from '#lib/extensions/built-in-tools/llama-server.ts';
import type { Extension } from '#lib/extensions/types.ts';

const builtInTools: Extension = {
	activate(ctx) {
		ctx.contribute('tools', llamaServerToolProvider);
		ctx.contribute('tools', browserToolProvider);
		ctx.contribute('tools', customToolProvider);
	}
};

export default builtInTools;
