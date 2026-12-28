<!--
	The recording's part of the chat form's actions row: Llama UI's VoiceRecordingBar with the form's labels, so
	cancel, the waveform and the time. The row keeps its own microphone, which stops the recording, and its send or
	stop button. After a dictation that streamed nothing, it waits for the text in place of the waveform. Speech that
	stays too quiet even boosted is said inside the row, with the advice in a tooltip above it, so the form does not jump.
-->
<script lang="ts">
	import { VoiceRecordingBar } from '@ggml-org/llama-ui/voice';
	import { VOICE_MODE_MESSAGE, VOICE_RECORDING_BAR_STATUS } from '#lib/constants/index.ts';
	import { type ChatFormVoiceState, VoiceMode } from '#lib/enums/index.ts';

	interface Props {
		class?: string;
		elapsedMs: number;
		levels: number[];
		mode: VoiceMode;
		/** The speech is too quiet even at the highest gain: the row says so, without changing its height. */
		quiet?: boolean;
		state: ChatFormVoiceState;
		onCancel: () => void;
	}

	let {
		class: className = '',
		elapsedMs,
		levels,
		mode,
		onCancel,
		quiet = false,
		state
	}: Props = $props();

	const LABELS = {
		starting: VOICE_MODE_MESSAGE.starting,
		waiting: VOICE_MODE_MESSAGE.transcribing
	};
</script>

<VoiceRecordingBar
	class={className}
	{elapsedMs}
	label={mode === VoiceMode.DICTATION ? VOICE_MODE_MESSAGE.dictating : VOICE_MODE_MESSAGE.recording}
	labels={LABELS}
	{levels}
	{onCancel}
	status={VOICE_RECORDING_BAR_STATUS[state]}
	warning={quiet ? VOICE_MODE_MESSAGE.tooQuiet : null}
>
	{#snippet stop()}{/snippet}
</VoiceRecordingBar>
