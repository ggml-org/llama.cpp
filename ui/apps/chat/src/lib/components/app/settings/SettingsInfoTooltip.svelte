<!--
	An info icon beside a setting's title, whose tooltip holds the longer explanation, so the caption
	under the field can stay short.
-->
<script lang="ts">
	import * as Tooltip from '@ggml-org/llama-ui/ui/tooltip';
	import { Info } from '@lucide/svelte';

	interface Props {
		text: string;
	}

	let { text }: Props = $props();
</script>

<Tooltip.Root>
	<Tooltip.Trigger
		aria-label={text}
		class="inline-flex text-muted-foreground hover:text-foreground"
		type="button"
	>
		<Info class="size-icon-sm" />
	</Tooltip.Trigger>

	<Tooltip.Content class="max-w-80">
		<p>{text}</p>
	</Tooltip.Content>
</Tooltip.Root>
