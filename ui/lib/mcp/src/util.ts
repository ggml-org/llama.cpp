// the standard DOMException name for a cancelled operation
const ABORT_ERROR_NAME = 'AbortError';
// browser TypeError messages for a fetch cut by page unload, navigation or a network drop: aborts in effect
const ABORT_LIKE_MESSAGE_PATTERNS = [/input stream/i, /network connection was lost/i, /load failed/i];

export function throwIfAborted(signal?: AbortSignal): void {
	if (signal?.aborted) throw new DOMException('Operation was aborted', ABORT_ERROR_NAME);
}

export function isAbortError(error: unknown): boolean {
	if (typeof DOMException !== 'undefined' && error instanceof DOMException) {
		return error.name === ABORT_ERROR_NAME;
	}

	if (!(error instanceof Error)) return false;

	if (error.name === ABORT_ERROR_NAME) return true;

	return (
		error instanceof TypeError &&
		ABORT_LIKE_MESSAGE_PATTERNS.some((pattern) => pattern.test(error.message ?? ''))
	);
}

export function createBase64DataUrl(mimeType: string, base64Data: string): string {
	return `data:${mimeType};base64,${base64Data}`;
}
