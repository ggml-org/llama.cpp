<script lang="ts">
	// The chip under the chat form that counts the commands llama-server keeps running for this
	// conversation (dev servers, watchers, builds), and the dialog it opens to read and stop them.
	import ChatFormBackgroundTaskRow from './ChatFormBackgroundTaskRow.svelte';
	import { Button, buttonVariants } from '@ggml-org/llama-ui/ui/button';
	import * as Dialog from '@ggml-org/llama-ui/ui/dialog';
	import { SquareTerminal } from '@lucide/svelte';
	import {
		BACKGROUND_TASKS_DIALOG_DESCRIPTION,
		BACKGROUND_TASKS_DIALOG_TITLE,
		BACKGROUND_TASKS_EMPTY_LABEL,
		BACKGROUND_TASKS_RUNNING_LABEL,
		BACKGROUND_TASKS_STOP_ALL_LABEL,
		CHAT_FORM_CONTROL_TEXT_CLASS
	} from '#lib/constants/index.ts';
	import { backgroundTasksStore as store, conversationsStore } from '#lib/stores/index.ts';

	// a hidden tab lets go of its event stream: a browser only opens a few connections to one
	// server, across all of its tabs
	let hidden = $state(globalThis.document?.hidden ?? false);

	// derived, so the stream is opened again only when one of the two really changes
	const conversationId = $derived(conversationsStore.activeConversation?.id ?? '');
	const follow = $derived(store.available && !hidden);

	$effect(() => store.watch(conversationId, follow));

	const count = $derived(store.tasks.length);
</script>

<svelte:document onvisibilitychange={() => (hidden = document.hidden)} />

{#if store.available && count > 0}
	<!-- one of the controls under the chat form, dressed as the working directory beside it -->
	<div class="grid">
		<button
			class={[
				buttonVariants({ class: CHAT_FORM_CONTROL_TEXT_CLASS, size: 'xs', variant: 'ghost' }),
				'min-w-0 text-muted-foreground'
			]}
			data-background-tasks-chip
			onclick={() => (store.dialogOpen = true)}
			type="button"
		>
			<SquareTerminal class="size-icon-sm" />

			<span class="truncate">{BACKGROUND_TASKS_RUNNING_LABEL(count)}</span>
		</button>
	</div>
{/if}

<Dialog.Root bind:open={store.dialogOpen}>
	<Dialog.Content
		class="max-h-[calc(100vh-4rem)] md:w-[calc(100vw-4rem)]! md:max-w-3xl!"
		variant="panel"
	>
		<Dialog.Header variant="bar">
			<Dialog.Title>{BACKGROUND_TASKS_DIALOG_TITLE}</Dialog.Title>

			{#if count > 1}
				<Button onclick={() => void store.stopAll()} size="xs" variant="secondary">
					{BACKGROUND_TASKS_STOP_ALL_LABEL}
				</Button>
			{/if}
		</Dialog.Header>

		<Dialog.Description class="sr-only">{BACKGROUND_TASKS_DIALOG_DESCRIPTION}</Dialog.Description>

		<Dialog.Body class="grid gap-5">
			{#each store.tasks as task (task.id)}
				<ChatFormBackgroundTaskRow {task} />
			{:else}
				<p class="text-body-sm text-muted-foreground">{BACKGROUND_TASKS_EMPTY_LABEL}</p>
			{/each}
		</Dialog.Body>
	</Dialog.Content>
</Dialog.Root>
