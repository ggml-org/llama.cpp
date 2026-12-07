<script lang="ts">
	import { ChevronLeft } from '@lucide/svelte';
	import { ICON_CLASS_DEFAULT } from '#lib/constants/index.ts';
	import type { SettingsSection, SettingsSectionTitle } from '#lib/types/index.ts';
	import type { Snippet } from 'svelte';

	interface Props {
		/** The way back out of a nested level, a row above the menu that looks like its items. */
		back?: { label: string; onclick: () => void };
		sections: SettingsSection[];
		isActive: (section: SettingsSection) => boolean;
		onSectionChange?: (section: SettingsSectionTitle) => void;
		/** Above the menu, e.g. the search for settings. */
		header?: Snippet;
	}

	let { back, header, isActive, onSectionChange, sections }: Props = $props();

	const ITEM_CLASS =
		'flex w-full cursor-pointer items-center gap-3 rounded-lg px-3 py-2 text-left text-body-sm transition-colors hover:bg-accent';
</script>

<div class="sticky top-12 hidden w-64 flex-col gap-4 self-start md:flex">
	{@render header?.()}

	<nav class="space-y-1">
		{#if back}
			<button class="{ITEM_CLASS} mb-2 text-muted-foreground" onclick={back.onclick} type="button">
				<ChevronLeft class={ICON_CLASS_DEFAULT} />

				<span class="ml-2">{back.label}</span>
			</button>
		{/if}

		{#each sections as section (section.title)}
			<button
				class={[
					ITEM_CLASS,
					isActive(section) ? 'bg-accent text-accent-foreground' : 'text-muted-foreground'
				]}
				onclick={() => onSectionChange?.(section.title)}
			>
				<section.icon class={ICON_CLASS_DEFAULT} />

				<span class="ml-2">{section.title}</span>
			</button>
		{/each}
	</nav>
</div>
