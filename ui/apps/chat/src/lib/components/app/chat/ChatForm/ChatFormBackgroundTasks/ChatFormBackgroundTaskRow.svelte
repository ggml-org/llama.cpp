<script lang="ts">
	// One background task in the dialog: its description and a Stop action, above the same
	// terminal block as a shell tool call, collapsed, with what the task printed inside.
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Square } from '@lucide/svelte';
	import { CollapsibleTerminalBlock, ShellPromptLine } from '#lib/components/app/index.ts';
	import {
		BACKGROUND_TASK_NO_OUTPUT_LABEL,
		BACKGROUND_TASK_SKIPPED_LABEL,
		BACKGROUND_TASK_STOP_ARIA_LABEL,
		BACKGROUND_TASK_STOP_LABEL,
		MS_PER_SECOND,
		TOOL_RUNTIME_SCROLL_AT_BOTTOM_THRESHOLD_PX
	} from '#lib/constants/index.ts';
	import { backgroundTasksStore } from '#lib/stores/index.ts';
	import type { BackgroundTask } from '#lib/types/index.ts';
	import { formatRelativeTime } from '#lib/utils/index.ts';

	interface Props {
		task: BackgroundTask;
	}

	let { task }: Props = $props();

	const log = $derived(backgroundTasksStore.log(task.id));

	let open = $state(false);
	let stopping = $state(false);
	let logEl: HTMLPreElement | undefined = $state();
	// the output follows its end as it grows, until the user scrolls up to read
	let pinned = true;

	// the output is read only while the block is open: the store reads what is new each time the
	// server says the task printed
	$effect(() => {
		if (!open) return;

		return backgroundTasksStore.watchOutput(task.id);
	});

	$effect(() => {
		void log.text;

		if (!pinned) return;

		requestAnimationFrame(() => {
			if (logEl) logEl.scrollTop = logEl.scrollHeight;
		});
	});

	function handleScroll() {
		if (!logEl) return;

		pinned =
			logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight <=
			TOOL_RUNTIME_SCROLL_AT_BOTTOM_THRESHOLD_PX;
	}

	async function stop(event: MouseEvent) {
		event.stopPropagation();
		stopping = true;

		try {
			await backgroundTasksStore.stop(task.id);
		} finally {
			stopping = false;
		}
	}
</script>

<div class="grid gap-2" data-background-task={task.id}>
	<div class="flex items-center gap-2">
		<span class="min-w-0 flex-1 truncate text-body-sm font-medium">
			{task.description || task.command}
		</span>

		<Button
			aria-label={BACKGROUND_TASK_STOP_ARIA_LABEL}
			disabled={stopping}
			onclick={stop}
			size="xs"
			variant="danger-secondary"
		>
			<Square />

			{BACKGROUND_TASK_STOP_LABEL}
		</Button>
	</div>

	<CollapsibleTerminalBlock bind:open>
		{#snippet titleSnippet()}
			<ShellPromptLine command={task.command} cwd={task.cwd} singleLine />
		{/snippet}

		<div class="grid gap-2">
			<div class="font-mono text-caption text-muted-foreground">
				task {task.id} · started
				{formatRelativeTime(task.started_at * MS_PER_SECOND)}
			</div>

			{#if log.skipped > 0}
				<div class="font-mono text-caption text-muted-foreground">
					{BACKGROUND_TASK_SKIPPED_LABEL(log.skipped)}
				</div>
			{/if}

			<pre
				bind:this={logEl}
				class="max-h-80 overflow-auto font-mono text-caption leading-relaxed whitespace-pre-wrap"
				onscroll={handleScroll}>{log.text || BACKGROUND_TASK_NO_OUTPUT_LABEL}</pre>
		</div>
	</CollapsibleTerminalBlock>
</div>
