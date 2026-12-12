<script lang="ts">
	// Generated text in a tool row's title: its words fade in while the reply streams.

	import { useToolCallStreaming } from './tool-call-streaming';
	import { StreamedText } from '@ggml-org/llama-ui/app/content';

	interface Props {
		text: string;
	}

	let { text }: Props = $props();

	const isStreaming = useToolCallStreaming();
</script>

<StreamedText streaming={isStreaming()} {text} />
