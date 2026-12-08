/**
 * The MCP extension: everything Llama Chat does with MCP servers reaches the
 * core through what `activate` contributes here.
 *
 * The protocol client is `@ggml-org/llama-mcp`, set up in `client.ts`. The
 * rest is in this folder: `stores/` (mcpStore, the host role), `oauth/` (the
 * sign-in flow), `components/`, and the glue files beside this one, one per
 * group of extension points. The core does not import any of it.
 */

import type { Extension } from '../types';
import { contributeComposer } from './composer';
import { contributeRenderers } from './renderers';
import { contributeSettings } from './settings';
import { startSignIn } from './sign-in';
import { startHealthChecks } from './startup.svelte';
import { contributeTools } from './tools';

const mcp: Extension = {
	activate(ctx) {
		contributeComposer(ctx);
		contributeRenderers(ctx);
		contributeSettings(ctx);
		contributeTools(ctx);

		const stopHealthChecks = startHealthChecks();
		const stopSignIn = startSignIn();

		return () => {
			stopHealthChecks();
			stopSignIn();
		};
	}
};

export default mcp;
