<script lang="ts">
	import type { MCPConnectionLog } from '@ggml-org/llama-mcp';
	import * as Collapsible from '@ggml-org/llama-ui/ui/collapsible';
	import { ChevronDown, ChevronRight } from '@lucide/svelte';
	import { getMcpLogLevelClass, getMcpLogLevelIcon } from '#lib/extensions/mcp/utils.ts';
	import { formatTime } from '#lib/utils/index.ts';

	interface Props {
		logs: MCPConnectionLog[];
		connectionTimeMs?: number;
		defaultExpanded?: boolean;
		class?: string;
	}

	let { class: className, connectionTimeMs, defaultExpanded = false, logs }: Props = $props();

	let isExpanded = $derived(defaultExpanded);

	function formatLogDetails(details: unknown): string {
		if (details == null) {
			return '';
		}

		try {
			return JSON.stringify(details, null, 2);
		} catch {
			return String(details);
		}
	}
</script>

{#if logs.length > 0}
	<Collapsible.Root bind:open={isExpanded} class={className}>
		<div class="space-y-2">
			<Collapsible.Trigger
				class="flex w-full items-center gap-1 text-caption text-muted-foreground hover:text-foreground"
			>
				{#if isExpanded}
					<ChevronDown class="size-icon-sm" />
				{:else}
					<ChevronRight class="size-icon-sm" />
				{/if}

				<span>Connection Log ({logs.length})</span>

				{#if connectionTimeMs !== undefined}
					<span class="ml-1">· Connected in {connectionTimeMs}ms</span>
				{/if}
			</Collapsible.Trigger>
		</div>

		<Collapsible.Content>
			<div
				class="mt-2 max-h-64 space-y-1 overflow-y-auto rounded-2xl bg-muted/50 px-4 py-3 font-mono text-caption-sm"
			>
				{#each logs as log (log.timestamp.getTime() + log.message)}
					{@const IconComponent = getMcpLogLevelIcon(log.level)}

					<div class={['flex items-start gap-1.5', getMcpLogLevelClass(log.level)]}>
						<span class="shrink-0 text-muted-foreground">
							{formatTime(log.timestamp)}
						</span>

						<IconComponent class="mt-0.5 size-icon-xs shrink-0" />

						<span class="break-all">{log.message}</span>
					</div>

					{#if log.details !== undefined}
						<details class="ml-11">
							<summary class="cursor-pointer text-caption-sm text-muted-foreground">
								details
							</summary>

							<pre
								class="mt-1 overflow-x-auto rounded-lg bg-background/70 px-3 py-2 text-caption-sm break-all whitespace-pre-wrap text-foreground/80">
{formatLogDetails(log.details)}</pre>
						</details>
					{/if}
				{/each}
			</div>
		</Collapsible.Content>
	</Collapsible.Root>
{/if}
