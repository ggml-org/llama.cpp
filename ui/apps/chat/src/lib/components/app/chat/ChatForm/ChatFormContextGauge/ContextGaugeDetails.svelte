<script lang="ts">
	import ContextGaugeDetailRow from './ContextGaugeDetailRow.svelte';
	import { STATS_UNITS } from '#lib/constants/index.ts';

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
	}

	let {
		averageDecodeSpeed = null,
		cumulativeCacheTotal,
		cumulativeOutput,
		cumulativeRead,
		currentCache,
		currentFresh,
		currentOutput,
		currentRead,
		kvTotal,
		transientDetails
	}: Props = $props();

	const hasCumulative = $derived(cumulativeRead > 0 || cumulativeOutput > 0);
	const hasCurrent = $derived(currentRead > 0 || currentOutput > 0);
</script>

<div class="mt-3 border-t border-border/50 pt-4">
	<p class="text-caption text-muted-foreground max-md:text-body-sm">Token usage details</p>

	<div class="flex flex-col gap-4 pt-4 text-caption max-md:gap-5 max-md:text-body-sm">
		{#if hasCumulative}
			<div>
				<h3
					class="text-label-sm uppercase tracking-wide text-muted-foreground/70 mb-2 max-md:text-caption"
				>
					Across all turns
				</h3>

				<div class="flex flex-col gap-2">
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
					class="text-label-sm uppercase tracking-wide text-muted-foreground/70 mb-2 max-md:text-caption"
				>
					This turn · KV cache
				</h3>

				<div class="flex flex-col gap-2">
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
						<ContextGaugeDetailRow label="Decode" value={`${currentOutput.toLocaleString()} tok`} />
					{/if}

					<div class="pt-1 mt-0.5 border-t border-border/30">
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

		<!-- the run's own summary at the foot of the details: not one turn's speed but every token
		     generated over every millisecond spent generating them -->
		{#if averageDecodeSpeed !== null}
			<div class="pt-1.5 mt-0.5 border-t border-border/30">
				<div class="flex justify-between">
					<span class="text-muted-foreground">Average decode speed</span>

					<span class="font-mono font-medium">
						{averageDecodeSpeed.toFixed(1)}
						{STATS_UNITS.TOKENS_PER_SECOND}
					</span>
				</div>
			</div>
		{/if}
	</div>
</div>
