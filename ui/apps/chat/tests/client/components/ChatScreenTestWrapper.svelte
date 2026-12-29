<script lang="ts">
	import * as Tooltip from '@ggml-org/llama-ui/ui/tooltip';
	import ChatScreen from '#lib/components/app/chat/ChatScreen/ChatScreen.svelte';

	let { showCenteredEmpty = false } = $props();
</script>

<Tooltip.Provider>
	<ChatScreen {showCenteredEmpty} />
</Tooltip.Provider>
