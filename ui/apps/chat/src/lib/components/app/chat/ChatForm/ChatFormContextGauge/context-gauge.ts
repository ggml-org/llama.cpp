import { ColorLevel, MessageRole } from '#lib/enums/index.ts';
import type { ApiProcessingState, DatabaseMessage } from '#lib/types/index.ts';

const WARNING_THRESHOLD = 80;
const CRITICAL_THRESHOLD = 95;

export function colorLevelFromPercent(percent: number | null): ColorLevel {
	if (percent === null) return ColorLevel.NEUTRAL;

	if (percent >= CRITICAL_THRESHOLD) return ColorLevel.CRITICAL;

	if (percent >= WARNING_THRESHOLD) return ColorLevel.WARNING;

	return ColorLevel.OK;
}

// The gauge is a meter, not a verdict: it fills blue while the context is simply being used,
// and only turns yellow, then red, as it runs short. A full circle is no success to celebrate.
export function colorLevelTextClass(level: ColorLevel): string {
	switch (level) {
		case ColorLevel.CRITICAL:
			return 'text-fg-danger';
		case ColorLevel.WARNING:
			return 'text-fg-warning';
		case ColorLevel.OK:
			return 'text-fg-info';
		default:
			return 'text-muted-foreground';
	}
}

// The gauge's numbers, as unlike its meter as they are: a reading wears the panel's own ink, and
// only the alarm colours as the context runs short. The bar stays blue while the window is simply
// being used - a number does not need a colour to be read, so the colour is kept for warning.
export function colorLevelValueTextClass(level: ColorLevel): string {
	switch (level) {
		case ColorLevel.CRITICAL:
			return 'text-fg-danger';
		case ColorLevel.WARNING:
			return 'text-fg-warning';
		default:
			return 'text-foreground';
	}
}

export function colorLevelBgClass(level: ColorLevel): string {
	switch (level) {
		case ColorLevel.CRITICAL:
			return 'bg-fill-danger';
		case ColorLevel.WARNING:
			return 'bg-fill-warning';
		case ColorLevel.OK:
			return 'bg-fill-info';
		default:
			return 'bg-muted';
	}
}

/**
 * Whether the conversation has spent any tokens yet, so the gauge has something to show: the
 * timings its replies recorded, or the live state of a reply still being generated.
 */
export function hasProcessedTokens(
	messages: DatabaseMessage[],
	liveState: ApiProcessingState | null
): boolean {
	let totalHistoricalTokens = 0;

	for (const m of messages) {
		if (m.role !== MessageRole.ASSISTANT) continue;

		const timings = m.timings;

		if (!timings) continue;

		const agenticLlm = timings.agentic?.llm;

		if (agenticLlm?.prompt_n != null || agenticLlm?.predicted_n != null) {
			totalHistoricalTokens += (agenticLlm?.prompt_n ?? 0) + (agenticLlm?.predicted_n ?? 0);
		} else {
			totalHistoricalTokens += (timings.prompt_n ?? 0) + (timings.predicted_n ?? 0);
		}
	}

	if (totalHistoricalTokens > 0) return true;

	if (!liveState) return false;

	const livePromptTokens = Math.max(
		liveState.promptTokens ?? 0,
		liveState.promptProgress?.processed ?? 0
	);
	const liveOutputTokens = liveState.outputTokensUsed ?? 0;

	return livePromptTokens > 0 || liveOutputTokens > 0;
}
