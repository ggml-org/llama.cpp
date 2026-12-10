// how long the task event stream waits before it reads again after it went away, doubling
// each time up to the maximum
export const BACKGROUND_TASKS_RETRY_MS = 1000;
export const BACKGROUND_TASKS_RETRY_MAX_MS = 15_000;

// how much of a task's output the chat keeps, the same as the server does: the front is
// dropped past it
export const BACKGROUND_TASK_LOG_MAX_LENGTH = 256 * 1024;

/** The background tasks dialog's title, and what it says while the conversation runs none */
export const BACKGROUND_TASKS_DIALOG_TITLE = 'Background tasks';
export const BACKGROUND_TASKS_EMPTY_LABEL = 'Nothing is running in the background.';
export const BACKGROUND_TASKS_DIALOG_DESCRIPTION =
	'Commands llama-server keeps running for this conversation, with their output';

/** What an open task row shows before the task printed anything */
export const BACKGROUND_TASK_NO_OUTPUT_LABEL = 'No output yet';

/** Stopping a task, from its row or all of them at once */
export const BACKGROUND_TASK_STOP_LABEL = 'Stop';
export const BACKGROUND_TASK_STOP_ARIA_LABEL = 'Stop task';
export const BACKGROUND_TASK_STOP_FAILED = 'Could not stop the task';
export const BACKGROUND_TASKS_STOP_ALL_LABEL = 'Stop all';

/** Above an output only the end of was kept */
export const BACKGROUND_TASK_SKIPPED_LABEL = (bytes: number): string =>
	`[${bytes} earlier bytes dropped]`;

/** The button under a running shell call that lets it go on as a background task */
export const BACKGROUND_TASK_DETACH_LABEL = 'Move to background';
export const BACKGROUND_TASK_DETACH_TITLE =
	'Keep it running as a background task and let the agent go on';
export const BACKGROUND_TASK_DETACH_FAILED = 'Could not move the command to the background';

/** The chip's label: how many tasks the conversation runs */
export const BACKGROUND_TASKS_RUNNING_LABEL = (count: number): string =>
	`${count} background ${count === 1 ? 'task' : 'tasks'}`;
