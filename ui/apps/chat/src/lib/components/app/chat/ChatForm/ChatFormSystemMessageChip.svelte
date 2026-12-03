<script lang="ts">
	import { Chip } from '@ggml-org/llama-ui/ui/chip';
	import { MessageSquareText } from '@lucide/svelte';
	import { DialogSystemMessageEdit } from '#lib/components/app/index.ts';
	import { SYSTEM_MESSAGE_PLACEHOLDER } from '#lib/constants/index.ts';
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
		<Chip class="mt-1.5" {disabled} onclick={() => (isOpen = true)} title={content}>
			<MessageSquareText />

			<span class="truncate">Custom system message</span>
		</Chip>
	</div>

	<DialogSystemMessageEdit
		bind:open={isOpen}
		{content}
		onSave={(next) => chatStore.saveSystemPrompt(next)}
	/>
{/if}
