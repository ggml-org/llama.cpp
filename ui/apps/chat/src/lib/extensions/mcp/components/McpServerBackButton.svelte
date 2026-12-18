<!-- Back to the list of MCP servers, from a server's details or the add form: in the place of the
     list's heading, and kept in view while the page scrolls. The blur keeps it readable over
     what scrolls under it -->
<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { ChevronLeft } from '@lucide/svelte';
	import { MCP_SERVER_CARD_TEXT as TEXT } from '#lib/extensions/mcp/constants/index.ts';

	interface Props {
		class?: string;
		onclick: () => void;
	}

	let { class: className, onclick }: Props = $props();
</script>

<Button
	class={['sticky top-0 z-10 self-start backdrop-blur-md', className]}
	{onclick}
	size="sm"
	variant="tertiary"
>
	<ChevronLeft />

	{TEXT.BACK}
</Button>
