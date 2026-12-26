import { ReasoningEffort } from '#lib/enums/index.ts';
import type { ReasoningEffortLevel } from '#lib/types/index.ts';

/** The initial effort for a chat that has no saved choice. */
export const DEFAULT_REASONING_EFFORT = ReasoningEffort.MEDIUM;

/**
 * Reasoning effort UI labels.
 * Keys match the ReasoningEffort enum values for type-safe lookups.
 */
/** The reasoning effort row's label, in the desktop and phone model pickers. */
export const REASONING_EFFORT_ROW_LABEL = 'Reasoning';

/** The button under a reasoning block that ends its reasoning while it streams */
export const SKIP_REASONING_LABEL = 'Skip reasoning';
export const SKIP_REASONING_TITLE = 'End the reasoning now and let the answer go on';

export const REASONING_EFFORT_LABELS: Record<string, string> = {
	[ReasoningEffort.HIGH]: 'High',
	[ReasoningEffort.LOW]: 'Low',
	[ReasoningEffort.MAX]: 'Max',
	[ReasoningEffort.MEDIUM]: 'Medium',
	[ReasoningEffort.MINIMAL]: 'Minimal',
	[ReasoningEffort.OFF]: 'Off',
	[ReasoningEffort.XHIGH]: 'Extra High'
};

/** Levels of every menu, ahead of the template levels or the budget levels. */
export const REASONING_EFFORT_BASE_LEVELS: ReasoningEffortLevel[] = [
	{ label: 'Off', value: ReasoningEffort.OFF }
];

/** Menu of a chat template that honors no effort level: each level is a token budget. */
export const REASONING_EFFORT_BUDGET_LEVELS: ReasoningEffortLevel[] = [
	...REASONING_EFFORT_BASE_LEVELS,
	{ label: 'Low', value: ReasoningEffort.LOW },
	{ label: 'Medium', value: ReasoningEffort.MEDIUM },
	{ label: 'High', value: ReasoningEffort.HIGH },
	{ hasInfo: true, label: 'Max', value: ReasoningEffort.MAX }
];

/**
 * Reasoning effort to token budget mapping.
 * Maps the ReasoningEffort enum values to concrete token counts for the server.
 */
export const REASONING_EFFORT_TOKENS: Record<string, number> = {
	[ReasoningEffort.HIGH]: 8192,
	[ReasoningEffort.LOW]: 512,
	[ReasoningEffort.MAX]: -1, // unlimited
	[ReasoningEffort.MEDIUM]: 2048
};
