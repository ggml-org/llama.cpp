/* Conversation compaction constants */
import { CONVERSATION_ID_SEPARATOR } from './stream.constants';

const SUMMARY_PLACEHOLDER = '{{SUMMARY}}';

export const COMPACTION = {
	// Characters a token takes on average, to size text no request has measured yet.
	CHARS_PER_TOKEN: 4,
	// What a run reports when a response ran into the end of the model's context.
	CONTEXT_END_ERROR: 'The response ran into the end of the model context',
	CONTEXT_TEMPLATE: `This conversation was compacted. Summary of the earlier exchange:\n\n${SUMMARY_PLACEHOLDER}`,
	// Share of the model's context an agentic run may leave filled before the run is
	// compacted on its own. A setting, this is where its default lives.
	DEFAULT_BUDGET_PERCENT: 80,
	// Steps a compaction keeps as written: a user message, or an assistant
	// message with its tool results.
	DEFAULT_PRESERVED_STEPS: 10,
	DEFAULT_PROMPT:
		'Summarize this conversation so it can seamlessly continue in a fresh context. Capture: the overall goal, key facts and decisions, the current state of any ongoing work (including code, file names, and data discussed), and what remains to be done. Write the summary as dense prose addressed to the assistant that will resume the conversation. Return ONLY the summary, nothing else.',
	// Why the model stops once its output limit cut the answer.
	FINISH_CUT: 'length',
	// What a run reports when the output limit cut a tool call before it finished.
	TOOL_CALL_CUT_ERROR:
		'The response reached its output limit in the middle of a tool call, so the call did not run. Raise Max tokens in Settings and try again.',
	MAX_BUDGET_PERCENT: 100,
	MIN_BUDGET_PERCENT: 1,
	// Steps a compaction keeps as written after the context overflowed a run: their sizes were
	// guessed too low, so all but the latest are summarized.
	OVERFLOW_KEPT_STEPS: 1,
	// Share of the model's context the steps a compaction keeps as written may take: a step
	// past it is summarized too, however few steps there are.
	RETAINED_CONTEXT_PERCENT: 20,
	// Server stream sessions are matched by exact id or by the id::* prefix,
	// so a prefixed identity keeps the summary stream inside the visibility
	// kick and byte-offset resume machinery while the reload probe for the
	// bare conversation id can never reattach it as a chat turn.
	STREAM_ID_PREFIX: `compact${CONVERSATION_ID_SEPARATOR}`,
	SUMMARY_PLACEHOLDER
} as const;
