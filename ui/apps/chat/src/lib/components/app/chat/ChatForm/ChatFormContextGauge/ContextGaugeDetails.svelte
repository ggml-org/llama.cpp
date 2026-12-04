<script lang="ts">
	import ContextGaugeDetailRow from './ContextGaugeDetailRow.svelte';
	import { ChevronDown, ChevronRight } from '@lucide/svelte';
	import { STATS_UNITS } from '#lib/constants/index.ts';
	import { formatTokensPerSecond } from '#lib/utils/index.ts';
	import { cubicOut } from 'svelte/easing';
	import type { TransitionConfig } from 'svelte/transition';

	interface Props {
		currentRead: number;
		currentFresh: number;
		currentCache: number;
		currentOutput: number;
		kvTotal: number;
		cumulativeRead: number;
		cumulativeOutput: number;
		cumulativeCacheTotal: number;
		transientDetails: string[];
		/** What the conversation has averaged at generating, over every turn it has taken. */
		averageDecodeSpeed: number | null;
		/** What it has averaged at reading prompts, over the same turns. */
		averagePrefillSpeed: number | null;
		/** The two speeds alone, without the token counts behind the gauge. */
		speedsOnly?: boolean;
	}

	let {
		averageDecodeSpeed = null,
		averagePrefillSpeed = null,
		cumulativeCacheTotal,
		cumulativeOutput,
		cumulativeRead,
		currentCache,
		currentFresh,
		currentOutput,
		currentRead,
		kvTotal,
		speedsOnly = false,
		transientDetails
	}: Props = $props();

	const hasCumulative = $derived(cumulativeRead > 0 || cumulativeOutput > 0);
	const hasCurrent = $derived(currentRead > 0 || currentOutput > 0);
	const hasDetails = $derived(
		!speedsOnly && (hasCumulative || hasCurrent || transientDetails.length > 0)
	);

	const DETAILS_REVEAL_MS = 150;

	/**
	 * Uncovers the details where they stand and fades them in, and back: the room for them opens
	 * from the top, clipped, while the text keeps its place. A slide would squeeze the block's own
	 * padding too, and the text would drift down with it.
	 */
	function reveal(node: HTMLElement): TransitionConfig {
		const height = node.offsetHeight;

		return {
			css: (t) => `height: ${t * height}px; opacity: ${t}; overflow-y: clip;`,
			duration: matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : DETAILS_REVEAL_MS,
			easing: cubicOut
		};
	}

	let detailsOpen = $state(false);
</script>

{#snippet speedRow(label: string, tokensPerSecond: number)}
	<div class="flex justify-between">
		<span class="text-muted-foreground">{label}</span>

		<span class="font-mono font-medium">
			{formatTokensPerSecond(tokensPerSecond)}
			{STATS_UNITS.TOKENS_PER_SECOND}
		</span>
	</div>
{/snippet}

<div
	class="mt-1 flex flex-col gap-4 border-t border-border/50 pt-4 text-caption max-md:text-body-sm"
>
	<!-- the run's own summary, always in view: not one turn's speed but every token of that phase
	     over every millisecond the run spent on it -->
	{#if averagePrefillSpeed !== null || averageDecodeSpeed !== null}
		<div class="flex flex-col gap-2.5">
			{#if averagePrefillSpeed !== null}
				{@render speedRow('Average prefill speed', averagePrefillSpeed)}
			{/if}

			{#if averageDecodeSpeed !== null}
				{@render speedRow('Average decode speed', averageDecodeSpeed)}
			{/if}
		</div>
	{/if}

	<!-- the counts behind the gauge stay folded until asked for -->
	{#if hasDetails}
		<!-- one surface around the row and what it unfolds: it shows under the pointer, and stays
		     while the details are open; the negative margin keeps the row's text on the panel's edge -->
		<div
			class={[
				'-mx-2 rounded-lg transition-colors hover:bg-(--action-ghost-hover)',
				detailsOpen && 'bg-(--action-ghost-hover)'
			]}
		>
			<button
				aria-expanded={detailsOpen}
				class="flex w-full cursor-pointer items-center justify-between rounded-lg px-2 py-2 text-muted-foreground hover:text-foreground"
				onclick={() => (detailsOpen = !detailsOpen)}
				type="button"
			>
				Token usage details

				{#if detailsOpen}
					<ChevronDown class="size-icon-sm" />
				{:else}
					<ChevronRight class="size-icon-sm" />
				{/if}
			</button>

			{#if detailsOpen}
				<!-- the padding is inside what is uncovered, so the room for it opens from nothing -->
				<div transition:reveal>
					<div class="flex flex-col gap-5 px-2 pt-2 pb-3 max-md:gap-6">
						{#if hasCumulative}
							<div>
								<h3
									class="text-label-sm uppercase tracking-wide text-muted-foreground/70 mb-2.5 max-md:text-caption"
								>
									Across all turns
								</h3>

								<div class="flex flex-col gap-2.5">
									{#if cumulativeRead > 0}
										<ContextGaugeDetailRow
											label="Prefill tokens"
											subtitle={cumulativeCacheTotal > 0
												? `${cumulativeCacheTotal.toLocaleString()} reused from KV cache`
												: undefined}
											value={`${cumulativeRead.toLocaleString()} tok`}
										/>
									{/if}

									{#if cumulativeOutput > 0}
										<ContextGaugeDetailRow
											label="Decode tokens"
											value={`${cumulativeOutput.toLocaleString()} tok`}
										/>
									{/if}
								</div>
							</div>
						{/if}

						{#if hasCurrent}
							<div>
								<h3
									class="text-label-sm uppercase tracking-wide text-muted-foreground/70 mb-2.5 max-md:text-caption"
								>
									This turn · KV cache
								</h3>

								<div class="flex flex-col gap-2.5">
									{#if currentRead > 0}
										<ContextGaugeDetailRow
											label="Prefill"
											subtitle={currentCache > 0
												? `${currentFresh.toLocaleString()} fresh + ${currentCache.toLocaleString()} cached`
												: undefined}
											value={`${currentRead.toLocaleString()} tok`}
										/>
									{/if}

									{#if currentOutput > 0}
										<ContextGaugeDetailRow
											label="Decode"
											value={`${currentOutput.toLocaleString()} tok`}
										/>
									{/if}

									<div class="mt-1 border-t border-border/30 pt-2.5">
										<div class="flex justify-between">
											<span class="text-muted-foreground">KV cache total</span>

											<span class="font-mono font-medium">{kvTotal.toLocaleString()} tok</span>
										</div>
									</div>
								</div>
							</div>
						{/if}

						{#each transientDetails as detail (detail)}
							<div class="font-mono text-muted-foreground">{detail}</div>
						{/each}
					</div>
				</div>
			{/if}
		</div>
	{/if}
</div>
