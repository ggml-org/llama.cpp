<!--
	What fills the context, part by part: one bar cut into the parts that take room, then a row
	for each with its tokens and its share of the whole context, the free space last.
-->
<script lang="ts">
	import { CONTEXT_PART, CONTEXT_PART_MIN_BAR_PERCENT } from '#lib/constants/index.ts';
	import type { ContextPart } from '#lib/hooks/use-context-breakdown.svelte.ts';
	import { formatParameters } from '#lib/utils/formatters.ts';

	interface Props {
		/** Every part, the free space included: the rows. */
		parts: ContextPart[];
		/** The parts that take room: the bar. */
		used: ContextPart[];
	}

	let { parts, used }: Props = $props();

	const PERCENT_DIGITS = 1;

	const percentText = (part: ContextPart) =>
		part.percent === null ? '' : `${part.percent.toFixed(PERCENT_DIGITS)}%`;
</script>

<div class="flex h-1.5 w-full gap-px overflow-hidden rounded-full bg-muted">
	{#each used as part (part.key)}
		{#if part.tokens > 0 && part.percent !== null}
			<div
				style:width="{Math.max(part.percent, CONTEXT_PART_MIN_BAR_PERCENT)}%"
				class={['h-full shrink-0 transition-[width] duration-300', part.colorClass]}
				title={part.label}
			></div>
		{/if}
	{/each}
</div>

<ul class="flex flex-col gap-2 pt-1 text-caption max-md:gap-3 max-md:text-body-sm">
	{#each parts as part (part.key)}
		<li class="flex items-center gap-2">
			<span
				aria-hidden="true"
				class={[
					'size-2.5 shrink-0 rounded-[3px]',
					part.colorClass,
					part.key === CONTEXT_PART.FREE && 'border border-border'
				]}
			></span>

			<span class="min-w-0 flex-1 truncate text-muted-foreground" title={part.label}>
				{part.label}
			</span>

			<!-- a part not counted by the tokenizer yet shows its rough size -->
			<span class="font-mono text-muted-foreground">
				{part.estimated ? '~' : ''}{formatParameters(part.tokens)}
			</span>

			<span class="w-12 text-right font-mono font-medium">{percentText(part)}</span>
		</li>
	{/each}
</ul>
