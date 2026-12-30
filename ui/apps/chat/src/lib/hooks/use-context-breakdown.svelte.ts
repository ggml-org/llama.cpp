/**
 * What fills the context, part by part, for the gauge's panel: the messages, the system prompt and
 * each group of tools the model is given. The server only reports the whole, so the fixed parts are
 * counted with the model's tokenizer through /tokenize and the messages are what is left of it.
 */

import {
	CONTEXT_CHARS_PER_TOKEN_ESTIMATE,
	CONTEXT_COUNT_CACHE_MAX_ENTRIES,
	CONTEXT_MCP_SERVER_COLOR_CLASSES,
	CONTEXT_PART,
	CONTEXT_PART_COLOR_CLASSES,
	CONTEXT_PART_LABELS,
	CONTEXT_TOOL_SOURCE_COLOR_CLASSES,
	CONTEXT_TOOLS_LABEL,
	SETTINGS_KEYS
} from '#lib/constants/index.ts';
import { MessageRole } from '#lib/enums/index.ts';
import { TokenizeService } from '#lib/services/tokenize.service.ts';
import {
	contextStatsStore,
	conversationsStore,
	settingsStore,
	toolsStore
} from '#lib/stores/index.ts';
import { SvelteMap } from 'svelte/reactivity';

export interface ContextPart {
	key: string;
	label: string;
	colorClass: string;
	tokens: number;
	/** Share of the whole context, 0 to 100; null while the context size is unknown. */
	percent: number | null;
	/** Counted roughly from its length: not counted by the tokenizer yet, or it could not. */
	estimated: boolean;
}

export interface UseContextBreakdownReturn {
	/** Every part that takes room, largest claims first as the context lists them, then the free space. */
	readonly parts: ContextPart[];
	/** The parts that fill the bar: all but the free space. */
	readonly used: ContextPart[];
}

interface FixedPart {
	key: string;
	label: string;
	colorClass: string;
	text: string;
}

// counts by model and text: a tool list or a system prompt is counted once per model. What was
// asked is not reactive state: a count that fails is not asked again, so the part keeps its rough
// estimate rather than the panel asking in a loop. Both are bounded, the oldest text dropped first
const counts = new SvelteMap<string, number>();
// eslint-disable-next-line svelte/prefer-svelte-reactivity
const asked = new Set<string>();
const countKey = (model: string | null, text: string) => `${model ?? ''}\u0000${text}`;

function ask(model: string | null, text: string): void {
	const key = countKey(model, text);

	if (asked.has(key)) return;

	if (asked.size >= CONTEXT_COUNT_CACHE_MAX_ENTRIES) {
		const oldest = asked.values().next().value;

		if (oldest !== undefined) {
			asked.delete(oldest);
			counts.delete(oldest);
		}
	}

	asked.add(key);

	TokenizeService.count(text, model)
		.then((tokens) => counts.set(key, tokens))
		.catch(() => {});
}

export function useContextBreakdown(): UseContextBreakdownReturn {
	const model = $derived(contextStatsStore.activeModelId);
	const systemPrompt = $derived.by(() => {
		const own = conversationsStore.activeMessages.find(
			(message) => message.role === MessageRole.SYSTEM
		)?.content;

		return own ?? String(settingsStore.config[SETTINGS_KEYS.SYSTEM_MESSAGE] ?? '');
	});
	// the system prompt, then the tools the conversation gives the model, a group at a time
	const fixedParts = $derived.by((): FixedPart[] => {
		const fixed: FixedPart[] = [];

		if (systemPrompt.trim()) {
			fixed.push({
				colorClass: CONTEXT_PART_COLOR_CLASSES[CONTEXT_PART.SYSTEM_PROMPT],
				key: CONTEXT_PART.SYSTEM_PROMPT,
				label: CONTEXT_PART_LABELS[CONTEXT_PART.SYSTEM_PROMPT],
				text: systemPrompt
			});
		}

		const groups = toolsStore.toolGroups
			.map((group) => ({
				group,
				tools: group.tools.filter((tool) => conversationsStore.preferences.isToolActive(tool))
			}))
			.filter(({ tools }) => tools.length > 0);

		let mcpServers = 0;

		for (const { group, tools } of groups) {
			const colorClass =
				(group.serverId ? undefined : CONTEXT_TOOL_SOURCE_COLOR_CLASSES[group.source]) ??
				CONTEXT_MCP_SERVER_COLOR_CLASSES[mcpServers++ % CONTEXT_MCP_SERVER_COLOR_CLASSES.length];
			const definitions = tools.map((tool) => tool.definition);

			fixed.push({
				colorClass,
				key: group.key,
				label: CONTEXT_TOOLS_LABEL(group.label),
				text: JSON.stringify(definitions)
			});
		}

		return fixed;
	});

	// only a loaded model can count: asking an unloaded one would load it
	$effect(() => {
		if (!contextStatsStore.isActiveModelLoaded) return;

		for (const part of fixedParts) ask(model, part.text);
	});

	const breakdown = $derived.by(() => {
		const total = contextStatsStore.contextTotal;
		const percentOf = (tokens: number) =>
			total !== null && total > 0 ? (tokens / total) * 100 : null;
		const fixed = fixedParts.map((part): ContextPart => {
			const counted = counts.get(countKey(model, part.text));
			const tokens = counted ?? Math.ceil(part.text.length / CONTEXT_CHARS_PER_TOKEN_ESTIMATE);

			return {
				colorClass: part.colorClass,
				estimated: counted === undefined,
				key: part.key,
				label: part.label,
				percent: percentOf(tokens),
				tokens
			};
		});
		const fixedTokens = fixed.reduce((sum, part) => sum + part.tokens, 0);
		// before the first turn nothing is in the context yet: the fixed parts are what it will open with
		const usedTokens = Math.max(contextStatsStore.contextUsed, fixedTokens);
		const messageTokens = usedTokens - fixedTokens;
		const used: ContextPart[] = [
			{
				colorClass: CONTEXT_PART_COLOR_CLASSES[CONTEXT_PART.MESSAGES],
				estimated: false,
				key: CONTEXT_PART.MESSAGES,
				label: CONTEXT_PART_LABELS[CONTEXT_PART.MESSAGES],
				percent: percentOf(messageTokens),
				tokens: messageTokens
			},
			...fixed
		];
		const parts = [...used];

		if (total !== null && total > 0) {
			const freeTokens = Math.max(0, total - usedTokens);

			parts.push({
				colorClass: CONTEXT_PART_COLOR_CLASSES[CONTEXT_PART.FREE],
				estimated: false,
				key: CONTEXT_PART.FREE,
				label: CONTEXT_PART_LABELS[CONTEXT_PART.FREE],
				percent: percentOf(freeTokens),
				tokens: freeTokens
			});
		}

		return { parts, used };
	});

	return {
		get parts() {
			return breakdown.parts;
		},
		get used() {
			return breakdown.used;
		}
	};
}
