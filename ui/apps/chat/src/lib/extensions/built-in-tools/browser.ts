import {
	buildGetDatetimeToolDefinition,
	buildSearchChatsToolDefinition,
	TOOL_SERVER_LABELS
} from '#lib/constants/index.ts';
import { BuiltInTool, ToolSource } from '#lib/enums/index.ts';
import { parseToolArguments } from '#lib/extensions/built-in-tools/arguments.ts';
import type { ToolProvider } from '#lib/extensions/points/tools.ts';
import { SandboxService, SearchChatsService } from '#lib/services/index.ts';
import { settingsStore } from '#lib/stores/index.ts';
import { buildSandboxToolDefinition, executeGetDatetimeTool } from '#lib/utils/index.ts';

export const browserToolProvider: ToolProvider = {
	entries: () => [
		{
			definition: {
				function: {
					description:
						'Delegate a task with fresh history and wait for its answer. Use explore for read-only work or general for other tasks.',
					name: BuiltInTool.SUBAGENT,
					parameters: {
						properties: {
							description: { description: 'Short task title', type: 'string' },
							prompt: { description: 'Self-contained task and relevant context', type: 'string' },
							type: { enum: ['explore', 'general'], type: 'string' }
						},
						required: ['prompt', 'type'],
						type: 'object'
					}
				},
				type: 'function'
			}
		},
		{ definition: buildGetDatetimeToolDefinition() },
		{ definition: buildSearchChatsToolDefinition() },
		{ definition: buildSandboxToolDefinition(!!settingsStore.config.symbolicMathEnabled) }
	],

	async execute(call, { conversationId, signal }) {
		const args = parseToolArguments(call.arguments);

		switch (call.name) {
			case BuiltInTool.BROWSER_GET_DATETIME:
				return executeGetDatetimeTool();
			case BuiltInTool.BROWSER_SEARCH_CHATS:
				return SearchChatsService.executeTool(args, conversationId);
			default:
				return SandboxService.executeTool(call.name, args, signal);
		}
	},

	isConfigured: () => true,
	label: TOOL_SERVER_LABELS[ToolSource.BROWSER],
	source: ToolSource.BROWSER
};
