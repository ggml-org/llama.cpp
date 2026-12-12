// Whether the reply a tool row belongs to is still being generated. ToolCallBlock
// sets it once, so the titles inside need no extra prop.

import { getContext, setContext } from 'svelte';

const KEY = Symbol('tool-call-streaming');

export function setToolCallStreamingContext(isStreaming: () => boolean): void {
	setContext(KEY, isStreaming);
}

/** Call during component init. Returns a reader of the flag, false outside a tool row. */
export function useToolCallStreaming(): () => boolean {
	return getContext<(() => boolean) | undefined>(KEY) ?? (() => false);
}
