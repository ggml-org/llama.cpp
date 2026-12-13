<script lang="ts">
	import { ICON_CLASS_DEFAULT } from '#lib/constants/index.ts';
	import type { SettingsSection, SettingsSectionTitle } from '#lib/types/index.ts';
	import type { Snippet } from 'svelte';

	interface Props {
		sections: SettingsSection[];
		isActive: (section: SettingsSection) => boolean;
		onSectionChange?: (section: SettingsSectionTitle) => void;
		/** Above the menu, e.g. the search for settings. */
		header?: Snippet;
	}

	let { header, isActive, onSectionChange, sections }: Props = $props();

	const ITEM_CLASS =
		'flex w-full cursor-pointer items-center gap-2 rounded-md px-3 py-1.5 text-left text-body-sm transition-colors';
</script>

<div class="sticky top-4 hidden flex-col gap-3 md:flex">
	{@render header?.()}

	<nav>
		{#each sections as section (section.title)}
			<button
				class={[
					ITEM_CLASS,
					isActive(section) ? 'bg-accent text-accent-foreground' : 'hover:bg-accent/50'
				]}
				onclick={() => onSectionChange?.(section.title)}
			>
				<section.icon class={ICON_CLASS_DEFAULT} />

				<span>{section.title}</span>
			</button>
		{/each}
	</nav>
</div>
