<script lang="ts">
	import { Archive } from '@lucide/svelte';
	import { DialogConfirmation } from '#lib/components/app/index.ts';

	interface Props {
		open: boolean;
		onConfirm: () => void;
		onCancel: () => void;
	}

	let { onCancel, onConfirm, open = $bindable() }: Props = $props();
</script>

<DialogConfirmation
	bind:open
	cancelText="Cancel"
	confirmText="Archive"
	description="The conversation and its forks leave the sidebar until you restore them or write in one again. Their messages, pin and group are kept, and restoring puts them back where they were."
	icon={Archive}
	{onCancel}
	{onConfirm}
	title="Archive Conversation"
/>
