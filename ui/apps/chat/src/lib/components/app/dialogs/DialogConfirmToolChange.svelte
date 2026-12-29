<!--
	Asks before the tools of a conversation the model has answered change: they go at the start
	of the context, so the next message processes the whole conversation again. Every tools
	switch (the panel, Settings, the phone's sheet) waits here.
-->
<script lang="ts">
	import DialogConfirmation from './DialogConfirmation.svelte';
	import { TOOL_CHANGE_CONFIRM_TEXT } from '#lib/constants/index.ts';
	import { conversationsStore } from '#lib/stores/index.ts';

	const preferences = conversationsStore.preferences;
</script>

<DialogConfirmation
	cancelText={TOOL_CHANGE_CONFIRM_TEXT.CANCEL}
	confirmText={TOOL_CHANGE_CONFIRM_TEXT.CONFIRM}
	description={TOOL_CHANGE_CONFIRM_TEXT.DESCRIPTION}
	onCancel={() => preferences.cancelToolChanges()}
	onConfirm={() => void preferences.confirmToolChanges()}
	open={preferences.pendingToolChanges.length > 0}
	title={TOOL_CHANGE_CONFIRM_TEXT.TITLE}
/>
