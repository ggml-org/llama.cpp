<script lang="ts">
	// The fast-forward control for a reasoning block that is still streaming:
	// it sits under the block it ends and stops the running reasoning now. The
	// message carries the completion id and the model that produced it, so the
	// control targets exactly this reply.
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { SkipForward } from '@lucide/svelte';
	import { ChatService } from '#lib/services/index.ts';
	import type { DatabaseMessage } from '#lib/types/index.ts';

	interface Props {
		message: DatabaseMessage;
	}

	let { message }: Props = $props();

	function skipReasoning() {
		void ChatService.stopReasoning(message.completionId ?? '', message.model);
	}
</script>

<div class="skip-reasoning-row -mt-1 flex justify-end pr-1">
	<Button
		class="group size-7 rounded-full p-0"
		onclick={skipReasoning}
		title="Skip reasoning"
		type="button"
		variant="secondary"
	>
		<span class="sr-only">Skip reasoning</span>

		<SkipForward class="size-icon-xs stroke-muted-foreground group-hover:stroke-foreground" />
	</Button>
</div>

<style>
	.skip-reasoning-row {
		width: 100%;
	}
</style>
