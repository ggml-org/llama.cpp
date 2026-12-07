/**
 * The MCP extension: everything Llama Chat does with MCP servers reaches the
 * core through what `activate` contributes here.
 */

import type { Extension } from '../types';
import { contributeSettings } from './settings';
import { startHealthChecks } from './startup.svelte';
import { contributeTools } from './tools';

const mcp: Extension = {
	activate(ctx) {
		contributeSettings(ctx);
		contributeTools(ctx);
		startHealthChecks();
	}
};

export default mcp;
