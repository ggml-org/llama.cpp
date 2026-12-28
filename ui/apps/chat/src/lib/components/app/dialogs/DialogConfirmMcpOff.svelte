<!-- Asks before Enable MCP is turned off: the model loses every tool in chats, the MCP servers' and the browser's. -->
<script lang="ts">
	import DialogConfirmation from './DialogConfirmation.svelte';
	import { MCP_TURN_OFF_TEXT } from '#lib/constants/index.ts';

	interface Props {
		onCancel: () => void;
		onConfirm: () => void;
		open: boolean;
	}

	let { onCancel, onConfirm, open = $bindable() }: Props = $props();
</script>

<DialogConfirmation
	bind:open
	cancelText={MCP_TURN_OFF_TEXT.CANCEL}
	confirmText={MCP_TURN_OFF_TEXT.CONFIRM}
	description={MCP_TURN_OFF_TEXT.BODY}
	{onCancel}
	{onConfirm}
	title={MCP_TURN_OFF_TEXT.TITLE}
	variant="destructive"
/>
