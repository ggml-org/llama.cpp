<script lang="ts">
	import { buttonVariants } from '@ggml-org/llama-ui/ui/button';
	import { MessageSquareText } from '@lucide/svelte';
	import { DialogSystemMessageEdit } from '#lib/components/app/index.ts';
	import {
		CHAT_FORM_CONTROL_TEXT_CLASS,
		SYSTEM_MESSAGE_PLACEHOLDER
	} from '#lib/constants/index.ts';
	import { chatStore } from '#lib/stores/index.ts';

	interface Props {
		content: string;
		disabled?: boolean;
	}

	let { content, disabled = false }: Props = $props();

	let isOpen = $state(false);

	// a placeholder is a system message nobody has written yet
	const hasContent = $derived(content.trim() !== '' && content !== SYSTEM_MESSAGE_PLACEHOLDER);
</script>

{#if hasContent}
	<div class="grid">
		<button
			class={[
				buttonVariants({ class: CHAT_FORM_CONTROL_TEXT_CLASS, size: 'xs', variant: 'ghost' }),
				'min-w-0 text-muted-foreground'
			]}
			{disabled}
			onclick={() => (isOpen = true)}
			title={content}
			type="button"
		>
			<MessageSquareText class="size-icon-sm" />

			<span class="truncate">Custom system message</span>
		</button>
	</div>

	<DialogSystemMessageEdit
		bind:open={isOpen}
		{content}
		onSave={(next) => chatStore.saveSystemPrompt(next)}
	/>
{/if}
