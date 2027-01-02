import type { HarnessEvent } from '@ggml-org/llama-harness';

/**
 * OpenAI-compatible tool call type.
 */
export enum ToolCallType {
	FUNCTION = 'function'
}

/**
 * OpenAI-compatible tool_choice wire values.
 */
export enum ToolChoice {
	AUTO = 'auto',
	NONE = 'none',
	REQUIRED = 'required'
}

/** Types of sections in agentic content display: the harness's trace step types. */
export { TraceStepType as AgenticSectionType } from '@ggml-org/llama-harness';

/**
 * How a Continue click on an assistant message resumes generation.
 */
export enum ContinueIntentKind {
	APPEND_TEXT = 'append_text',
	NEXT_TURN = 'next_turn',
	RERUN_TURN = 'rerun_turn'
}

/**
 * Renderer tier for a tool-result blob shown in the default tool-call block.
 */
export enum ToolResultKind {
	JSON = 'json',
	MARKDOWN = 'markdown',
	TEXT = 'text'
}

/**
 * Line classification for the unified-diff renderer of `edit_file` results.
 */
export enum DiffLineKind {
	ADD = 'add',
	CONTEXT = 'context',
	REMOVE = 'remove'
}

/**
 * Events of a harness run. The values mirror `HarnessEvent` of `@ggml-org/llama-harness`.
 */
export enum HarnessEventType {
	COMPLETION_ID = 'completion_id',
	DONE = 'done',
	ERROR = 'error',
	MESSAGE = 'message',
	MODEL = 'model',
	REASONING = 'reasoning',
	TEXT = 'text',
	TIMINGS = 'timings',
	TOOL_CALL = 'tool_call',
	TOOL_CALL_DELTA = 'tool_call_delta',
	TOOL_RESULT = 'tool_result',
	TOOL_UPDATE = 'tool_update',
	TURN_END = 'turn_end',
	TURN_START = 'turn_start'
}

/** Fails to compile when `HarnessEventType` and `HarnessEvent`'s types drift apart. */
export type HarnessEventTypeInSync = AssertTrue<
	IsSame<`${HarnessEventType}`, HarnessEvent['type']>
>;
type IsSame<A, B> = [A] extends [B] ? ([B] extends [A] ? true : false) : false;
type AssertTrue<T extends true> = T;

/**
 * Events of one streamed completion. The values mirror `InferenceEvent` of `@ggml-org/llama-harness`.
 */
export enum InferenceEventType {
	COMPLETION_ID = 'completion_id',
	FINISH = 'finish',
	MODEL = 'model',
	REASONING = 'reasoning',
	TEXT = 'text',
	TIMINGS = 'timings',
	TOOL_CALLS = 'tool_calls'
}
