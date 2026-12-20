<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import * as Dialog from '@ggml-org/llama-ui/ui/dialog';
	import { Check, Copy } from '@lucide/svelte';
	import { SyntaxHighlightedCode } from '#lib/components/app/index.ts';
	import { COPY_FEEDBACK_RESET_MS } from '#lib/constants/index.ts';
	import { copyToClipboard } from '#lib/utils/index.ts';

	interface Props {
		open?: boolean;
		chatTemplate: string;
		onOpenChange?: (open: boolean) => void;
	}

	let { chatTemplate, onOpenChange, open = $bindable(false) }: Props = $props();

	function handleOpenChange(value: boolean) {
		open = value;
		onOpenChange?.(value);
	}

	let copied = $state(false);

	async function copy() {
		await copyToClipboard(chatTemplate);
		copied = true;
		setTimeout(() => (copied = false), COPY_FEEDBACK_RESET_MS);
	}
</script>

<Dialog.Root onOpenChange={handleOpenChange} {open}>
	<Dialog.Content
		class="max-h-[calc(100vh-4rem)] md:w-[calc(100vw-4rem)]! md:max-w-4xl!"
		variant="panel"
	>
		<Dialog.Header variant="bar">
			<Dialog.Title>Chat template</Dialog.Title>

			<Button
				aria-label="Copy chat template"
				class="h-auto gap-1.5 px-2 py-1 text-caption"
				onclick={() => void copy()}
				size="sm"
				variant="secondary"
			>
				{#if copied}
					<Check class="size-icon-sm text-fg-success" />
				{:else}
					<Copy class="size-icon-sm" />
				{/if}

				Copy
			</Button>
		</Dialog.Header>

		<SyntaxHighlightedCode
			class="h-full rounded-none border-0 shadow-none"
			code={chatTemplate}
			language="jinja"
			maxHeight="100%"
		/>
	</Dialog.Content>
</Dialog.Root>
