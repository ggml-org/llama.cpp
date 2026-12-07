<!--
	A field's undo for the little while after its commit: a button at the field's right end,
	counting the window down in its label, putting back the value the key held before the
	window's first commit.
-->

<script lang="ts">
	import { settingsStore } from '#lib/stores/index.ts';
	import { settingsReverts } from '#lib/stores/settings-reverts.svelte.ts';

	interface Props {
		/** The setting key the field commits, whose previous value is put back. */
		fieldKey: string;
		/** Classes for the button, e.g. to place it inside a field. */
		class?: string;
	}

	let { class: className = '', fieldKey }: Props = $props();

	// a SvelteMap tracks a key's get even while it holds nothing, so the button appears the
	// moment its key is committed, without the field being drawn again
	let entry = $derived(settingsReverts.entry(fieldKey));
	let seconds = $derived.by(() => {
		if (!entry) return 0;

		return Math.max(0, Math.ceil((entry.deadline - settingsReverts.now()) / 1000));
	});

	function revert(): void {
		if (!entry) return;

		settingsStore.updateConfig(fieldKey, entry.previous ?? '');
		settingsReverts.clear(fieldKey);
	}
</script>

{#if entry && seconds > 0}
	<button
		class={[
			'inline-flex shrink-0 items-center whitespace-nowrap rounded-md px-1.5 py-0.5 text-caption-sm text-muted-foreground transition-colors hover:bg-muted hover:text-foreground',
			className
		].join(' ')}
		onclick={revert}
		title="Put back the value before this change"
		type="button"
	>
		Revert {seconds}s
	</button>
{/if}
