<script lang="ts">
	import { InsetList } from '@ggml-org/llama-ui/app/sheets';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import * as Drawer from '@ggml-org/llama-ui/ui/drawer';
	import * as DropdownMenu from '@ggml-org/llama-ui/ui/dropdown-menu';
	import * as Tooltip from '@ggml-org/llama-ui/ui/tooltip';
	import { Brain, Check, Info } from '@lucide/svelte';
	import { CollapsibleSection } from '#lib/components/app/index.ts';
	import { ICON_CLASS_DEFAULT, REASONING_EFFORT_LABELS } from '#lib/constants/index.ts';
	import { useReasoningMenu } from '#lib/hooks/use-reasoning-menu.svelte.ts';
	import { deviceStore } from '#lib/stores/index.ts';
	import type { ReasoningEffortLevel } from '#lib/types/index.ts';

	let { variant = 'menu' }: { variant?: 'label' | 'list' | 'menu' } = $props();

	const reasoning = useReasoningMenu();

	let isOpen = $state(false);

	// a phone picks the level in a drawer, where a thumb reaches it
	let isMobile = $derived(deviceStore.isMobile);

	const MAX_EFFORT_HINT = 'Maximum reasoning effort with extended context usage';

	function select(level: ReasoningEffortLevel): void {
		reasoning.select(level);
		isOpen = false;
	}

	export function close() {
		isOpen = false;
	}
</script>

{#snippet triggerLabel()}
	<span class="text-muted-foreground">{REASONING_EFFORT_LABELS[reasoning.currentEffort]}</span>
{/snippet}

{#snippet levelRow(level: ReasoningEffortLevel)}
	{@const tokenLabel = reasoning.tokenLabel(level)}

	<button
		aria-pressed={reasoning.isSelected(level)}
		class="flex min-h-11 w-full cursor-pointer items-center gap-3 rounded-md px-3 text-left text-body-sm transition-colors hover:bg-accent"
		onclick={() => select(level)}
		type="button"
	>
		{#if reasoning.isSelected(level)}
			<Check class="{ICON_CLASS_DEFAULT} shrink-0 text-foreground" />
		{:else}
			<div class="{ICON_CLASS_DEFAULT} shrink-0"></div>
		{/if}

		<span class="min-w-0 flex-1 truncate">{level.label}</span>

		{#if tokenLabel}
			<span class="shrink-0 text-caption text-muted-foreground opacity-60">{tokenLabel}</span>
		{/if}

		{#if level.hasInfo}
			<!-- no hover on a phone: the hint rides on the icon's own title there -->
			<Info class="size-icon-md shrink-0 text-muted-foreground" title={MAX_EFFORT_HINT} />
		{/if}
	</button>
{/snippet}

{#snippet listHeader()}
	<Brain class="{ICON_CLASS_DEFAULT} shrink-0 text-muted-foreground" />

	<span class="inset-list-row-body">
		<span class="flex-1">Reasoning effort</span>

		{@render triggerLabel()}
	</span>
{/snippet}

{#if variant === 'label'}
	<span class="relative shrink-0">{@render triggerLabel()}</span>
{:else if variant === 'list'}
	<InsetList>
		<CollapsibleSection bind:open={isOpen} trigger={listHeader} triggerClass="inset-list-row">
			{#each reasoning.levels as level (level.value)}
				{@render levelRow(level)}
			{/each}
		</CollapsibleSection>
	</InsetList>
{:else if isMobile}
	<Button
		aria-label="Reasoning effort"
		class="h-auto gap-1 rounded-sm bg-transparent! px-1.5 py-1 text-body-sm font-normal backdrop-blur-none! max-md:h-8"
		onclick={() => (isOpen = true)}
		variant="ghost"
	>
		{@render triggerLabel()}
	</Button>

	<Drawer.Root bind:open={isOpen}>
		<Drawer.Content>
			<Drawer.Header>
				<Drawer.Title>Reasoning effort</Drawer.Title>
			</Drawer.Header>

			<div class="flex flex-col px-2 pb-4">
				{#each reasoning.levels as level (level.value)}
					{@render levelRow(level)}
				{/each}
			</div>
		</Drawer.Content>
	</Drawer.Root>
{:else}
	<DropdownMenu.Root bind:open={isOpen}>
		<DropdownMenu.Trigger>
			{#snippet child({ props })}
				<Button
					{...props}
					aria-label="Reasoning effort"
					class="-mr-px h-6 min-w-6 gap-1 rounded-sm bg-transparent px-1.5 py-0 text-body-sm font-normal backdrop-blur-none! hover:bg-muted-foreground/15 data-[state=open]:bg-muted-foreground/15"
					variant="ghost"
				>
					{@render triggerLabel()}
				</Button>
			{/snippet}
		</DropdownMenu.Trigger>

		<DropdownMenu.Content align="end" class="min-w-56">
			{#each reasoning.levels as level (level.value)}
				{@const tokenLabel = reasoning.tokenLabel(level)}

				<DropdownMenu.Item class="gap-3" onSelect={() => reasoning.select(level)}>
					{#if reasoning.isSelected(level)}
						<Check class="{ICON_CLASS_DEFAULT} shrink-0 text-foreground" />
					{:else}
						<div class="{ICON_CLASS_DEFAULT} shrink-0"></div>
					{/if}

					<span class="min-w-0 flex-1 truncate">{level.label}</span>

					{#if tokenLabel}
						<span class="shrink-0 text-caption text-muted-foreground opacity-60">{tokenLabel}</span>
					{/if}

					{#if level.hasInfo}
						<Tooltip.Root>
							<Tooltip.Trigger>
								<Info class="size-icon-md shrink-0 text-muted-foreground" />
							</Tooltip.Trigger>

							<Tooltip.Content side="right">
								<p>{MAX_EFFORT_HINT}</p>
							</Tooltip.Content>
						</Tooltip.Root>
					{/if}
				</DropdownMenu.Item>
			{/each}
		</DropdownMenu.Content>
	</DropdownMenu.Root>
{/if}
