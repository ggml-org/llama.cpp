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
	description="The conversation leaves the sidebar until you restore it. Its messages, pin and group are kept, and restoring it puts it back where it was."
	icon={Archive}
	{onCancel}
	{onConfirm}
	title="Archive Conversation"
/>
