<script lang="ts">
	import * as Tooltip from '@ggml-org/llama-ui/ui/tooltip';
	import { Folder } from '@lucide/svelte';
	import { SET_WORKING_DIRECTORY_LABEL } from '#lib/constants/index.ts';
	import { abbreviateWorkingDir } from '#lib/utils/index.ts';

	interface Props {
		directory?: string | null;
		homeBase?: string | null;
		showTooltip?: boolean;
	}

	let { directory = null, homeBase = null, showTooltip = false }: Props = $props();

	const displayLabel = $derived(
		directory ? abbreviateWorkingDir(directory, homeBase) : SET_WORKING_DIRECTORY_LABEL
	);
	// Full path surface: hover the abbreviated label to recall the exact directory.
	const displayLabelTitle = $derived(directory ?? '');
</script>

<span
	class={[
		'text-muted-foreground inline-flex items-center gap-1.5 group',
		directory && 'text-foreground'
	]}
>
	<div class="flex min-w-0 items-center gap-1.5 cursor-pointer">
		<Folder class="size-icon-sm" />

		{#if showTooltip && displayLabelTitle}
			<Tooltip.Root>
				<Tooltip.Trigger>
					{#snippet child({ props })}
						<span {...props} class="max-w-64 truncate">{displayLabel}</span>
					{/snippet}
				</Tooltip.Trigger>

				<Tooltip.Content>
					<p>{displayLabelTitle}</p>
				</Tooltip.Content>
			</Tooltip.Root>
		{:else}
			<span class="max-w-64 truncate">{displayLabel}</span>
		{/if}
	</div>
</span>
