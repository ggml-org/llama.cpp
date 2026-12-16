<!--
	Asks before a model stops transcribing the conversation's dictation. The conversation's own
	model cannot hear, so this model is loaded for the microphone alone and unlinking it unloads
	it; the row's microphone and the phone's row menu both ask here, so both word it identically.
-->
<script lang="ts">
	import DialogConfirmation from './DialogConfirmation.svelte';
	import { VOICE_DICTATION_UNLINK_TEXT } from '#lib/constants/index.ts';
	import { voiceStore } from '#lib/stores/index.ts';

	interface Props {
		/** The model that transcribes dictation now. */
		model: string;
		onClose: () => void;
	}

	let { model, onClose }: Props = $props();
</script>

<DialogConfirmation
	cancelText={VOICE_DICTATION_UNLINK_TEXT.CANCEL}
	confirmText={VOICE_DICTATION_UNLINK_TEXT.CONFIRM}
	description={VOICE_DICTATION_UNLINK_TEXT.BODY(model)}
	onCancel={onClose}
	onConfirm={() => {
		voiceStore.unlinkDictation(model);
		onClose();
	}}
	open
	title={VOICE_DICTATION_UNLINK_TEXT.TITLE}
/>
