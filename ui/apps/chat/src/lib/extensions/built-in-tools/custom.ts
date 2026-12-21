/**
 * The tools written as JSON schema in the Custom JSON setting: the model sees them, and
 * Llama Chat has nothing to run them with.
 */

import { TOOL_SERVER_LABELS } from '#lib/constants/index.ts';
import { ToolSource } from '#lib/enums/index.ts';
import type { ToolProvider } from '#lib/extensions/points/tools.ts';
import { settingsStore } from '#lib/stores/index.ts';
import type { OpenAIToolDefinition } from '#lib/types/index.ts';

function definitions(): OpenAIToolDefinition[] {
	const raw = settingsStore.config.customJson;

	if (!raw || typeof raw !== 'string') return [];

	try {
		const parsed = JSON.parse(raw);

		if (!Array.isArray(parsed)) return [];

		return parsed.filter(
			(t: unknown): t is OpenAIToolDefinition =>
				typeof t === 'object' &&
				t !== null &&
				'type' in t &&
				(t as OpenAIToolDefinition).type === 'function' &&
				'function' in t &&
				typeof (t as OpenAIToolDefinition).function?.name === 'string'
		);
	} catch {
		return [];
	}
}

export const customToolProvider: ToolProvider = {
	entries: () => definitions().map((definition) => ({ definition })),

	async execute(call) {
		throw new Error(`Unknown tool: ${call.name}`);
	},

	isConfigured: () => definitions().length > 0,
	label: TOOL_SERVER_LABELS[ToolSource.CUSTOM],
	source: ToolSource.CUSTOM
};
