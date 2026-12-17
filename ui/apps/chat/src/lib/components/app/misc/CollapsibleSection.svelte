<script lang="ts">
	import * as Collapsible from '@ggml-org/llama-ui/ui/collapsible';
	import * as DropdownMenu from '@ggml-org/llama-ui/ui/dropdown-menu';
	import { cn } from '@ggml-org/llama-ui/utils';
	import { ChevronDown, ChevronUp } from '@lucide/svelte';
	import { ICON_CLASS_DEFAULT } from '#lib/constants/index.ts';
	import type { Snippet } from 'svelte';

	interface Props {
		children: Snippet;
		/** Trigger content; the chevron is appended. */
		trigger: Snippet;
		/** Render the trigger as a dropdown menu item, so menu keyboard navigation reaches it. */
		inMenu?: boolean;
		/** Start expanded. The section owns the state, so a parent rebuild cannot snap
		 *  it back open; bind `open` to control it from outside. */
		defaultOpen?: boolean;
		/** Controlled open state, for a caller that binds it. */
		open?: boolean;
		/** Called on every toggle, for a caller that persists the state. */
		ontoggle?: ((open: boolean) => void) | null;
		/** Extra classes for the chevron, to line it up with a row's own control. */
		chevronClass?: string;
		/** Hide the chevron while expanded, until the trigger is hovered. */
		revealChevronOnHover?: boolean;
		/** Where the trigger sits relative to the content. */
		triggerPosition?: 'bottom' | 'top';
		triggerClass?: string;
		triggerStyle?: string;
	}

	let {
		chevronClass = '',
		children,
		defaultOpen = true,
		inMenu = false,
		ontoggle = null,
		open = $bindable(defaultOpen),
		revealChevronOnHover = false,
		trigger,
		triggerClass = '',
		triggerPosition = 'top',
		triggerStyle = ''
	}: Props = $props();

	function toggle(): void {
		open = !open;
		ontoggle?.(open);
	}
</script>

{#snippet chevron()}
	<span
		class="ml-auto shrink-0 text-muted-foreground {chevronClass} {open && revealChevronOnHover
			? 'opacity-0 group-hover:opacity-100'
			: ''}"
	>
		{#if open}
			<ChevronUp class={ICON_CLASS_DEFAULT} />
		{:else}
			<ChevronDown class={ICON_CLASS_DEFAULT} />
		{/if}
	</span>
{/snippet}

{#snippet triggerButton()}
	{#if inMenu}
		<!-- A menu item (for keyboard nav) wrapping the trigger via `child`;
		     closeOnSelect keeps the menu open while the section toggles. -->
		<DropdownMenu.Item
			class="group w-full min-w-0 cursor-pointer items-center gap-2 rounded-md text-left text-body-sm"
			closeOnSelect={false}
		>
			{#snippet child({ props })}
				<!-- cn, not a static class: a plain attribute would override the spread props.class -->
				<button
					{...props}
					aria-expanded={open}
					class={cn(props.class as string | undefined, triggerClass)}
					onclick={toggle}
					style={triggerStyle}
					type="button"
				>
					{@render trigger()}

					{@render chevron()}
				</button>
			{/snippet}
		</DropdownMenu.Item>
	{:else}
		<button
			aria-expanded={open}
			class="group {triggerClass}"
			onclick={toggle}
			style={triggerStyle}
			type="button"
		>
			{@render trigger()}

			{@render chevron()}
		</button>
	{/if}
{/snippet}

{#snippet region()}
	<Collapsible.Root {open}>
		<Collapsible.Content>
			{@render children()}
		</Collapsible.Content>
	</Collapsible.Root>
{/snippet}

{#if triggerPosition === 'top'}
	{@render triggerButton()}

	{@render region()}
{:else}
	{@render region()}

	{@render triggerButton()}
{/if}
