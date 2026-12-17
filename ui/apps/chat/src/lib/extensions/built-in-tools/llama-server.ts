/**
 * llama-server's own tools, from its `/tools` listing: the ones `--agent` turns on (files,
 * shell, the working folder), but those of a type another provider lists in their place.
 */

import { TOOL_SERVER_LABELS } from '#lib/constants/index.ts';
import { BuiltInTool, ToolSource } from '#lib/enums/index.ts';
import { parseToolArguments } from '#lib/extensions/built-in-tools/arguments.ts';
import { conversationCwd } from '#lib/extensions/built-in-tools/cwd.ts';
import type { ToolProvider, ToolProviderContext } from '#lib/extensions/points/tools.ts';
import { ToolsService } from '#lib/services/tools.service.ts';
import { backgroundTasksStore, toolsStore } from '#lib/stores/index.ts';
import type { ToolExecutionResult } from '#lib/types/index.ts';

/**
 * A shell command shows its output as it comes, and can move to the background from its row
 * while it runs, as a task of the conversation.
 */
async function streamShellCommand(
	callId: string,
	args: Record<string, unknown>,
	{ conversationId, signal }: ToolProviderContext,
	update: (content: string) => void
): Promise<ToolExecutionResult> {
	const cwd = conversationCwd(conversationId);

	let accumulated = '';
	let isError = false;

	// the first update creates the result message, so the output shows live
	update('');

	try {
		for await (const ev of ToolsService.streamTool(
			BuiltInTool.SERVER_EXEC_SHELL_COMMAND,
			args,
			signal,
			cwd,
			conversationId
		)) {
			if (ev.execId !== undefined) backgroundTasksStore.attach(conversationId, callId, ev.execId);

			if (ev.chunk !== null) {
				accumulated += ev.chunk;
				update(accumulated);
			}

			if (ev.done) {
				if (ev.error) {
					accumulated = accumulated ? `${accumulated}\nError: ${ev.error}` : `Error: ${ev.error}`;
					update(accumulated);
					isError = true;
				}

				break;
			}
		}
	} finally {
		backgroundTasksStore.forget(callId);
	}

	return { content: accumulated, isError };
}

export const llamaServerToolProvider: ToolProvider = {
	entries: () => toolsStore.serverTools.map((definition) => ({ definition })),

	async execute(call, context) {
		const args = parseToolArguments(call.arguments);

		if (call.name === BuiltInTool.SERVER_EXEC_SHELL_COMMAND && context.update) {
			return streamShellCommand(call.id, args, context, context.update);
		}

		return ToolsService.executeTool(
			call.name,
			args,
			context.signal,
			conversationCwd(context.conversationId),
			context.conversationId
		);
	},

	isConfigured: () => toolsStore.hasServerTools,
	label: TOOL_SERVER_LABELS[ToolSource.SERVER],
	source: ToolSource.SERVER
};
