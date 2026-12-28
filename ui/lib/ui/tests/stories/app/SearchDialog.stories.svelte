<script lang="ts" module>
	import { defineMeta } from '@storybook/addon-svelte-csf';
	import { SearchDialog } from '@ggml-org/llama-ui/app/dialogs';
	import { ICON_CLASS_DEFAULT, ICON_CLASS_SM } from '@ggml-org/llama-ui/constants';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { CornerDownLeft, FileText } from '@lucide/svelte';
	import { screen } from 'storybook/test';

	// the chrome of Llama Chat's search and the llama.app docs search: the field, the caller's
	// results in a listbox moved through with the arrow keys, and the keyboard hints
	const { Story } = defineMeta({
		component: SearchDialog,
		parameters: {
			layout: 'fullscreen'
		},
		title: 'Llama UI/App components/SearchDialog'
	});

	const PAGES = ['Getting started', 'Install', 'Models', 'Server', 'Tool calling', 'Vision'];

	const RESULT_ID_PREFIX = 'story-search-result-';

	const EMPTY_MESSAGE = 'No results found';
</script>

<script lang="ts">
	let open = $state(true);
	let query = $state('');
	let active = $state(0);
	let picked = $state<string | null>(null);

	const results = $derived(
		PAGES.filter((page) => page.toLowerCase().includes(query.trim().toLowerCase()))
	);

	function handleKeydown(event: KeyboardEvent) {
		if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
			event.preventDefault();

			if (results.length === 0) return;

			active = (active + (event.key === 'ArrowDown' ? 1 : -1) + results.length) % results.length;
		} else if (event.key === 'Enter' && results[active]) {
			event.preventDefault();
			picked = results[active];
		}
	}
</script>

{#snippet detail()}
	<p class="p-6 text-body-sm">{picked}</p>
{/snippet}

{#snippet dialog()}
	<div class="p-4">
		<Button onclick={() => (open = true)}>Open the search</Button>
	</div>

	<SearchDialog
		bind:open
		bind:query
		activeDescendant={results.length > 0 ? `${RESULT_ID_PREFIX}${active}` : undefined}
		detail={picked ? detail : undefined}
		emptyMessage={EMPTY_MESSAGE}
		isEmpty={results.length === 0}
		onEscapeKeydown={(event) => {
			if (!picked) return;

			event.preventDefault();
			picked = null;
		}}
		onInput={() => (active = 0)}
		onKeydown={handleKeydown}
		onOpenChange={() => (picked = null)}
	>
		{#each results as page, index (page)}
			<button
				aria-selected={index === active}
				class="flex w-full cursor-pointer items-center gap-2.5 rounded-md px-2.5 py-2 text-left text-body-sm transition-colors {index ===
				active
					? 'bg-accent text-accent-foreground'
					: ''}"
				id="{RESULT_ID_PREFIX}{index}"
				onclick={() => (picked = page)}
				onmousemove={() => (active = index)}
				role="option"
				tabindex={-1}
				type="button"
			>
				<FileText class="{ICON_CLASS_DEFAULT} shrink-0 text-muted-foreground" />

				<span class="min-w-0 flex-1 truncate">{page}</span>

				<CornerDownLeft
					class="{ICON_CLASS_SM} shrink-0 text-muted-foreground {index === active
						? 'opacity-100'
						: 'opacity-0'}"
				/>
			</button>
		{/each}
	</SearchDialog>
{/snippet}

<Story asChild name="Results">
	{@render dialog()}
</Story>

<Story
	asChild
	name="No results"
	play={async ({ userEvent }) => {
		await userEvent.type(await screen.findByRole('combobox'), 'nothing here');
		await screen.findByText(EMPTY_MESSAGE);
	}}
>
	{@render dialog()}
</Story>

<Story
	asChild
	name="Detail"
	play={async ({ userEvent }) => {
		await userEvent.click(await screen.findByRole('option', { name: PAGES[0] }));
		await screen.findByText('Back');
	}}
>
	{@render dialog()}
</Story>
