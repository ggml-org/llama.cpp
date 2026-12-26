<script lang="ts">
	// The fast-forward control for a reasoning block that is still streaming:
	// it sits under the block it ends and stops the running reasoning now. The
	// message carries the completion id and the model that produced it, so the
	// control targets exactly this reply.
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { SkipForward } from '@lucide/svelte';
	import { SKIP_REASONING_LABEL, SKIP_REASONING_TITLE } from '#lib/constants/index.ts';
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

<!-- outside the block, so it shows whether or not the block is open -->
<div class="-mt-1 mb-2 flex">
	<Button
		data-skip-reasoning
		onclick={skipReasoning}
		size="xs"
		title={SKIP_REASONING_TITLE}
		variant="secondary"
	>
		<SkipForward />
		{SKIP_REASONING_LABEL}
	</Button>
</div>
