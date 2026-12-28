<script lang="ts">
	import { isContextUpperBound, modelContextLength } from './ModelsManager/utils';
	import { MODEL_ID } from '#lib/constants/index.ts';
	import { HuggingFaceService } from '#lib/services/index.ts';
	import type { ModelOption } from '#lib/types/models.js';
	import { formatContextLength } from '#lib/utils/formatters.ts';
	import { nearViewport, repoOf } from '#lib/utils/index.ts';

	interface Props {
		class?: string;
		option: ModelOption;
	}

	let { class: className = '', option }: Props = $props();

	let context = $derived(modelContextLength(option));
	let isNearViewport = $state(false);

	$effect(() => {
		// a listing that reports a context window needs no lookup
		if (option.contextLength || !isNearViewport) return;

		// a local GGUF carries its trained context in the model metadata
		const repo = repoOf(option.model);

		// a local file path has no repo to read, and the Hub would answer 404
		if (!repo.includes(MODEL_ID.ORG_SEPARATOR)) return;

		// best-effort: offline or a repo we cannot read keeps the dash
		void HuggingFaceService.getDetails(repo).catch(() => {});
	});
</script>

<span
	{@attach nearViewport(() => (isNearViewport = true))}
	class={['text-body-sm text-muted-foreground', className]}
>
	{formatContextLength(context, isContextUpperBound(option))}
</span>
