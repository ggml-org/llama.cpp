import { BACKGROUND_TASK_LOG_MAX_LENGTH } from '#lib/constants/index.ts';
import type { BackgroundTaskLog, BackgroundTaskOutput } from '#lib/types/index.ts';

/** An output nothing has been read of yet */
export function emptyTaskLog(): BackgroundTaskLog {
	return { offset: 0, skipped: 0, text: '' };
}

/**
 * A read added to what the chat has of a task's output. Only the end of a long output is
 * kept: what is cut from the front counts as skipped, like what the server dropped.
 */
export function appendTaskOutput(
	current: BackgroundTaskLog | undefined,
	read: BackgroundTaskOutput
): BackgroundTaskLog {
	const log = current ?? emptyTaskLog();
	const text = log.text + read.output;
	const cut = Math.max(0, text.length - BACKGROUND_TASK_LOG_MAX_LENGTH);

	return {
		offset: Math.max(log.offset, read.next),
		skipped: log.skipped + (read.skipped ?? 0) + cut,
		text: text.slice(cut)
	};
}
