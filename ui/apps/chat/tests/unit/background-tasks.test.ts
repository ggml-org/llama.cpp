import { BACKGROUND_TASK_LOG_MAX_LENGTH } from '#lib/constants/index.ts';
import { BackgroundTaskStatus } from '#lib/enums/index.ts';
import type { BackgroundTaskOutput } from '#lib/types/index.ts';
import { appendTaskOutput } from '#lib/utils/background-tasks.ts';
import { describe, expect, it } from 'vitest';

const read = (overrides: Partial<BackgroundTaskOutput>): BackgroundTaskOutput => ({
	command: 'npx -y http-server /tmp/hello-world -p 8780',
	cwd: '/tmp',
	description: 'Serve the hello world page',
	id: 7,
	next: 0,
	output: '',
	started_at: 1_800_000_000,
	status: BackgroundTaskStatus.RUNNING,
	...overrides
});

describe('appendTaskOutput', () => {
	it('adds what a task printed since the last read', () => {
		const log = appendTaskOutput(undefined, read({ next: 6, output: 'hello ' }));

		expect(log).toEqual({ offset: 6, skipped: 0, text: 'hello ' });
		expect(appendTaskOutput(log, read({ next: 11, output: 'world' }))).toEqual({
			offset: 11,
			skipped: 0,
			text: 'hello world'
		});
	});

	it('counts what the server dropped before the read', () => {
		expect(appendTaskOutput(undefined, read({ next: 500, output: 'end', skipped: 497 }))).toEqual({
			offset: 500,
			skipped: 497,
			text: 'end'
		});
	});

	it('keeps only the end of a long output', () => {
		const extra = 10;
		const output = 'a'.repeat(extra) + 'b'.repeat(BACKGROUND_TASK_LOG_MAX_LENGTH);
		const log = appendTaskOutput(undefined, read({ next: output.length, output }));

		expect(log.text).toBe('b'.repeat(BACKGROUND_TASK_LOG_MAX_LENGTH));
		expect(log.skipped).toBe(extra);
		expect(log.offset).toBe(output.length);
	});
});
