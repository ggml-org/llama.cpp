/**
 * backgroundTasksStore - The commands the agent left running in this conversation
 *
 * llama-server runs every `exec_shell_command` as a task, and a task moved to the background
 * belongs to the conversation that started it. This store follows the running tasks of the
 * conversation the chat is on over the server's event stream, reads what they print, moves a
 * command that is still running to the background, and stops one. The chat form lists them; a
 * command still attached to its call is detached from its own row in the trace.
 *
 * The server owns the list and the processes: this only reads the stream, and a conversation
 * keeps its tasks when the user goes back to it.
 */

import {
	BACKGROUND_TASK_DETACH_FAILED,
	BACKGROUND_TASK_STOP_FAILED,
	BACKGROUND_TASKS_RETRY_MAX_MS,
	BACKGROUND_TASKS_RETRY_MS
} from '#lib/constants/index.ts';
import { BackgroundTasksServerEvent, BackgroundTaskStatus, BuiltInTool } from '#lib/enums/index.ts';
import { BackgroundTasksService } from '#lib/services/background-tasks.service.ts';
import { agenticMode } from '#lib/stores/agentic-mode.svelte.ts';
import { toolsStore } from '#lib/stores/tools.svelte.ts';
import type { BackgroundTask, BackgroundTaskLog, BackgroundTasksEvent } from '#lib/types/index.ts';
import { appendTaskOutput, emptyTaskLog, sleep } from '#lib/utils/index.ts';
import { untrack } from 'svelte';
import { toast } from 'svelte-sonner';

class BackgroundTasksStore {
	dialogOpen = $state(false);

	// a command still attached to the call that started it: its tool call, and the server's id of it
	private attached = $state<Record<string, { conversationId: string; execId: number }>>({});

	// the running tasks of the followed conversation, by id
	private byId = $state<Record<number, BackgroundTask>>({});

	// the conversation whose tasks are kept, empty until the chat is on one
	private followed = '';

	// what has been read of each task's output
	private logs = $state<Record<number, BackgroundTaskLog>>({});

	// rows open on screen: only their tasks are read when the server says there is new output
	private open = new Set<number>();

	// a read of a task in flight, so two events do not read it twice
	private reading = new Set<number>();

	// tasks that printed again while a read was in flight: read once more when it lands
	private stale = new Set<number>();

	/** The server runs commands, and keeps the ones that outlive their call */
	get available(): boolean {
		return agenticMode.enabled && toolsStore.hasServerTool(BuiltInTool.SERVER_BACKGROUND_TASK);
	}

	/** The conversation's running tasks, the newest first */
	get tasks(): BackgroundTask[] {
		return Object.values(this.byId).sort((a, b) => b.started_at - a.started_at || b.id - a.id);
	}

	/** A call whose command is running and can still be moved to the background */
	attach(conversationId: string, toolCallId: string, execId: number): void {
		this.attached[toolCallId] = { conversationId, execId };
	}

	/**
	 * Moves the command of a running call to the background: its call returns at once and the
	 * command keeps running as a task of the conversation.
	 */
	async detach(toolCallId: string): Promise<void> {
		const call = this.attached[toolCallId];

		if (!call) return;

		try {
			const task = await BackgroundTasksService.detach(call.conversationId, call.execId);

			this.forget(toolCallId);
			this.keep(call.conversationId, task);
		} catch (error) {
			// a command that ended on its own a moment before has left `attached`: nothing to say
			if (this.attached[toolCallId]) {
				toast.error(BACKGROUND_TASK_DETACH_FAILED, {
					description: error instanceof Error ? error.message : undefined
				});
			}
		}
	}

	/** The command a running call is still attached to, by the id of that call */
	execIdOf(toolCallId?: string): number | undefined {
		return toolCallId ? this.attached[toolCallId]?.execId : undefined;
	}

	/** Its call is over: the command either ended with it or is a task the list shows */
	forget(toolCallId: string): void {
		delete this.attached[toolCallId];
	}

	/** What the chat has read of a task's output */
	log(taskId: number): BackgroundTaskLog {
		return this.logs[taskId] ?? emptyTaskLog();
	}

	/** Stops a task, with everything it started */
	async stop(taskId: number): Promise<void> {
		const conversationId = this.followed;

		if (!this.byId[taskId]) return;

		try {
			this.keep(conversationId, await BackgroundTasksService.stop(conversationId, taskId));
		} catch (error) {
			// a task that ended on its own a moment before has left the list: nothing to say
			if (conversationId === this.followed && this.byId[taskId]) {
				toast.error(BACKGROUND_TASK_STOP_FAILED, {
					description: error instanceof Error ? error.message : undefined
				});
			}
		}
	}

	async stopAll(): Promise<void> {
		await Promise.all(this.tasks.map((task) => this.stop(task.id)));
	}

	/**
	 * Keeps the tasks of a conversation, and reads their event stream while `follow` is set;
	 * call it from an `$effect` and hand the effect the return value. The list starts empty
	 * when the chat moves to another conversation; a stream that stops and starts again on the
	 * same one (the tab was hidden, the server went away) keeps what was read.
	 */
	watch(conversationId: string, follow: boolean): void | (() => void) {
		if (conversationId !== this.followed) this.reset(conversationId);

		if (!conversationId || !follow) return;

		const controller = new AbortController();

		// the request reads settings for its headers: none of that is this effect's business
		untrack(() => void this.follow(conversationId, controller.signal));

		return () => controller.abort();
	}

	/**
	 * Reads a task's output while its row is open, and once at once to fill the row in;
	 * give the return value to an `$effect`.
	 */
	watchOutput(taskId: number): () => void {
		this.open.add(taskId);
		void this.read(taskId);

		return () => this.open.delete(taskId);
	}

	/** One event of the task stream */
	private apply(conversationId: string, event: BackgroundTasksEvent): void {
		switch (event.event) {
			case BackgroundTasksServerEvent.SNAPSHOT:
				this.byId = {};

				for (const task of event.tasks) this.keep(conversationId, task);

				// the stream may have missed what the open rows printed while it was away
				for (const taskId of this.open) void this.read(taskId);

				break;
			case BackgroundTasksServerEvent.TASK_STARTED:
			case BackgroundTasksServerEvent.TASK_EXITED:
				this.keep(conversationId, event.task);

				break;
			case BackgroundTasksServerEvent.TASK_OUTPUT:
				if (this.open.has(event.id)) void this.read(event.id);

				break;
		}
	}

	// Reads the task stream of a conversation, again when it goes away, until it is aborted.
	private async follow(conversationId: string, signal: AbortSignal): Promise<void> {
		let delay = BACKGROUND_TASKS_RETRY_MS;

		while (!signal.aborted) {
			try {
				for await (const event of BackgroundTasksService.events(conversationId, signal)) {
					if (signal.aborted) return;

					delay = BACKGROUND_TASKS_RETRY_MS;
					this.apply(conversationId, event);
				}
			} catch {
				// the server went away: read again below
			}

			if (signal.aborted) return;

			await sleep(delay);
			delay = Math.min(delay * 2, BACKGROUND_TASKS_RETRY_MAX_MS);
		}
	}

	// A task as the server last answered it: listed while it runs, gone once it is done. An
	// answer that lands after the chat moved to another conversation is not this list's.
	private keep(conversationId: string, task: BackgroundTask): void {
		if (conversationId !== this.followed) return;

		if (task.status === BackgroundTaskStatus.RUNNING) {
			this.byId[task.id] = task;
		} else {
			delete this.byId[task.id];
			delete this.logs[task.id];
		}
	}

	// What a running task printed since the last read
	private async read(taskId: number): Promise<void> {
		const conversationId = this.followed;

		if (!this.byId[taskId]) return;

		if (this.reading.has(taskId)) {
			this.stale.add(taskId);

			return;
		}

		this.reading.add(taskId);

		try {
			const read = await BackgroundTasksService.output(
				conversationId,
				taskId,
				this.logs[taskId]?.offset ?? 0
			);

			if (conversationId === this.followed) {
				this.logs[taskId] = appendTaskOutput(this.logs[taskId], read);
			}
		} catch {
			// the server went away, or the task left its list: keep what is known of it
		} finally {
			this.reading.delete(taskId);
		}

		if (this.stale.delete(taskId)) await this.read(taskId);
	}

	/** The chat moved to another conversation: start its list empty */
	private reset(conversationId: string): void {
		this.followed = conversationId;
		this.byId = {};
		this.logs = {};
		this.open.clear();
		this.stale.clear();
	}
}

export const backgroundTasksStore = new BackgroundTasksStore();
