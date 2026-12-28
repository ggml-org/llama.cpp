<!--
	The chrome of a search dialog, anchored near the top: the field and close key, the caller's
	results in a scrolling listbox, and the keyboard hints. The caller owns the query, the results
	and the keys that move through them. A phone shows it full screen, like every dialog.
-->
<script lang="ts">
	import { ArrowDown, ArrowUp, CornerDownLeft, X } from '@lucide/svelte';
	import type { Dialog as DialogPrimitive } from 'bits-ui';
	import type { Snippet } from 'svelte';
	import { ActionIcon } from '../actions';
	import * as Dialog from '../../ui/dialog';
	import { cn } from '../../ui/utils';
	import {
		ICON_CLASS_DEFAULT,
		ICON_CLASS_XS,
		SEARCH_DIALOG_ESCAPE_KEY,
		SEARCH_DIALOG_LISTBOX_ID,
		SEARCH_DIALOG_TEXT
	} from '../../../constants';
	import type { SearchDialogHint } from './search-dialog';

	interface Props {
		/** The field's `aria-activedescendant`: the id of the highlighted result. */
		activeDescendant?: string;
		/** The results, inside the listbox. */
		children?: Snippet;
		/** Classes of the dialog's content, e.g. its max width. */
		class?: string;
		closeLabel?: string;
		/** Shown in place of the results, e.g. the details of a picked one; the dialog keeps its full height. */
		detail?: Snippet;
		/** Shown in the listbox when it has no results. */
		emptyMessage?: string;
		/** The field's `aria-expanded`. */
		expanded?: boolean;
		/** The footer's hints; by default how to close, move and open, or with `detail` how to go back. */
		hints?: SearchDialogHint[];
		inputLabel?: string;
		inputRef?: HTMLInputElement | null;
		isEmpty?: boolean;
		listboxId?: string;
		onEscapeKeydown?: DialogPrimitive.ContentProps['onEscapeKeydown'];
		onInput?: (event: Event) => void;
		onKeydown?: (event: KeyboardEvent) => void;
		onOpenChange?: (open: boolean) => void;
		open?: boolean;
		placeholder?: string;
		query?: string;
		/** The dialog's title, read by screen readers only. */
		title?: string;
	}

	let {
		activeDescendant,
		children,
		class: className,
		closeLabel = SEARCH_DIALOG_TEXT.CLOSE_SEARCH,
		detail,
		emptyMessage,
		expanded = true,
		hints,
		inputLabel,
		inputRef = $bindable(null),
		isEmpty = false,
		listboxId = SEARCH_DIALOG_LISTBOX_ID,
		onEscapeKeydown,
		onInput,
		onKeydown,
		onOpenChange,
		open = $bindable(false),
		placeholder = SEARCH_DIALOG_TEXT.TITLE,
		query = $bindable(''),
		title = SEARCH_DIALOG_TEXT.TITLE
	}: Props = $props();

	const shownHints = $derived(
		hints ??
			(detail
				? [{ keys: [SEARCH_DIALOG_ESCAPE_KEY], label: SEARCH_DIALOG_TEXT.BACK }]
				: [
						{ keys: [SEARCH_DIALOG_ESCAPE_KEY], label: SEARCH_DIALOG_TEXT.CLOSE },
						{ keys: [ArrowUp, ArrowDown], label: SEARCH_DIALOG_TEXT.NAVIGATE },
						{ end: true, keys: [CornerDownLeft], label: SEARCH_DIALOG_TEXT.OPEN }
					])
	);

	function close() {
		open = false;
		onOpenChange?.(false);
	}
</script>

{#snippet hint({ keys, label }: SearchDialogHint)}
	<span class="flex items-center gap-1.5">
		{label}

		<span class="flex items-center gap-1">
			{#each keys as Key, index (index)}
				<kbd
					class="inline-flex h-5 min-w-5 items-center justify-center rounded border border-border/60 px-1 font-sans text-caption"
				>
					{#if typeof Key === 'string'}
						{Key}
					{:else}
						<Key class={ICON_CLASS_XS} />
					{/if}
				</kbd>
			{/each}
		</span>
	</span>
{/snippet}

<Dialog.Root bind:open {onOpenChange}>
	<Dialog.Content
		class={cn(
			'top-[12%] flex w-full translate-y-0 flex-col gap-0 overflow-hidden rounded-xl p-0 md:w-[calc(100%-2rem)] md:max-w-176!',
			detail ? 'h-[min(36rem,76dvh)]!' : 'max-h-[min(36rem,76dvh)]!',
			className
		)}
		{onEscapeKeydown}
		onOpenAutoFocus={(event) => {
			event.preventDefault();
			inputRef?.focus();
		}}
	>
		<Dialog.Title class="sr-only">{title}</Dialog.Title>

		<div class="border-b border-divider px-4 py-3">
			<div class="flex items-center gap-2">
				<input
					bind:this={inputRef}
					bind:value={query}
					aria-activedescendant={detail ? undefined : activeDescendant}
					aria-controls={listboxId}
					aria-expanded={expanded}
					aria-label={inputLabel}
					autocomplete="off"
					class="h-10 min-w-0 flex-1 border-0 bg-transparent px-1 text-title font-normal outline-none placeholder:text-muted-foreground focus:outline-none focus-visible:ring-0"
					oninput={onInput}
					onkeydown={onKeydown}
					{placeholder}
					role="combobox"
					spellcheck={false}
				/>

				<ActionIcon
					ariaLabel={closeLabel}
					class="size-8 shrink-0 text-muted-foreground"
					icon={X}
					iconSize={ICON_CLASS_DEFAULT}
					onclick={close}
				/>
			</div>
		</div>

		{#if detail}
			{@render detail()}
		{:else}
			<div class="min-h-0 flex-1 overflow-y-auto p-2" id={listboxId} role="listbox">
				{@render children?.()}

				{#if isEmpty && emptyMessage}
					<p class="px-3 py-12 text-center text-body-sm text-muted-foreground">{emptyMessage}</p>
				{/if}
			</div>
		{/if}

		<div
			class="flex items-center gap-5 border-t border-divider px-4 py-2.5 text-caption text-muted-foreground max-md:hidden"
		>
			{#each shownHints as shown (shown.label)}
				{#if shown.end}
					<span class="ml-auto">{@render hint(shown)}</span>
				{:else}
					{@render hint(shown)}
				{/if}
			{/each}
		</div>
	</Dialog.Content>
</Dialog.Root>
