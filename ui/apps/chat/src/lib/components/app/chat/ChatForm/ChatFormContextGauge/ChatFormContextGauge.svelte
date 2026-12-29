<script lang="ts">
	import { colorLevelTextClass } from './context-gauge';
	import ContextGaugeDial from './ContextGaugeDial.svelte';
	import ContextGaugePanel from './ContextGaugePanel.svelte';
	import { gaugePopup, gaugePopupToggle } from './gauge-popup.svelte';
	import { buttonVariants } from '@ggml-org/llama-ui/ui/button';
	import * as Popover from '@ggml-org/llama-ui/ui/popover';
	import { cn } from '@ggml-org/llama-ui/utils';
	import GlassKey from '#lib/components/app/actions/GlassKey.svelte';
	import { CHAT_FORM_PANEL_GAP_PX } from '#lib/constants/index.ts';
	import { useContextGauge } from '#lib/hooks/use-context-gauge.svelte.ts';
	import { chatStore, conversationsStore, deviceStore } from '#lib/stores/index.ts';
	import { chatFormCardAnchor } from '#lib/utils/index.ts';
	import { untrack } from 'svelte';

	interface Props {
		/** Sizes and places the trigger. */
		class?: string;
		/** Draws the dial as the icon of a phone's corner key, matching the menu key's glyph. */
		corner?: boolean;
		fill?: boolean;
	}

	let { class: className = '', corner = false, fill = false }: Props = $props();

	const gauge = useContextGauge();

	/** The gap to the dial where it sits under the chat form. */
	const DIAL_SIDE_OFFSET = 8;

	let triggerRef = $state<HTMLElement | null>(null);
	// inside the chat form's card the panel opens clear of the card
	const cardAnchor = $derived(gaugePopup.open ? chatFormCardAnchor(triggerRef) : null);

	$effect(() => {
		const conv = conversationsStore.activeConversation;

		untrack(() => chatStore.processing.setActiveConversation(conv?.id ?? null));
	});

	$effect(() => {
		const conv = conversationsStore.activeConversation;
		const messages = conversationsStore.activeMessages as DatabaseMessage[];

		if (!conv) return;

		if (chatStore.isLoading || chatStore.isStreaming()) return;

		if (messages.length === 0) {
			untrack(() => chatStore.processing.setState(conv.id, null));

			return;
		}

		untrack(() => chatStore.processing.restoreFromMessages(messages, conv.id));
	});

	$effect(() => {
		gauge.startMonitoring();
	});
</script>

{#snippet dial(size: 'sm' | 'md' | 'key')}
	<!-- the dial spins its own arc while the model loads: the popover shows its progress -->
	<ContextGaugeDial
		level={gauge.colorLevel}
		loading={gauge.isActiveModelLoading}
		percent={gauge.contextPercent}
		{size}
	/>
{/snippet}

<!-- a phone's tap opens the drawer the chat form renders; elsewhere a click opens the popover -->
{#if fill}
	<span
		aria-hidden="true"
		class="pointer-events-none absolute inset-0 overflow-hidden rounded-[inherit] {colorLevelTextClass(
			gauge.colorLevel
		)}"
	>
		<span
			style:width="{gauge.contextPercent ?? 0}%"
			class="block h-full bg-current opacity-15 transition-[width] duration-300 ease-out motion-reduce:transition-none"
		></span>
	</span>
{:else if deviceStore.isMobile}
	{#if corner}
		<!-- a phone's corner key, the same glass key as the menu key across from it -->
		<GlassKey
			aria-expanded={gaugePopup.open}
			aria-haspopup="dialog"
			class={className}
			label="Context usage"
			onclick={gaugePopupToggle}
		>
			{@render dial('key')}
		</GlassKey>
	{:else}
		<button
			aria-expanded={gaugePopup.open}
			aria-haspopup="dialog"
			aria-label="Context usage"
			class={['flex size-6 items-center justify-center rounded-full', className]}
			onclick={gaugePopupToggle}
			type="button"
		>
			<!-- a phone gets the larger dial: the trigger is a touch target there -->
			{@render dial('md')}
		</button>
	{/if}
{:else}
	<Popover.Root bind:open={gaugePopup.open}>
		<Popover.Trigger
			bind:ref={triggerRef}
			aria-label="Context usage"
			class={cn(
				buttonVariants({ variant: 'ghost' }),
				'size-7 cursor-pointer rounded-full p-0',
				className
			)}
		>
			{@render dial('sm')}
		</Popover.Trigger>

		<!-- under the dial, and above it where the form sits at the screen's bottom, as the model and
		     permission menus do; the dial ends the chip row, so the panel hangs from its right edge -->
		<!-- bits-ui sets aria-haspopup="dialog" on the trigger but gives the content no role -->
		<Popover.Content
			align="end"
			aria-label="Context"
			class="w-80 rounded-xl p-3 text-body-sm"
			customAnchor={cardAnchor}
			role="dialog"
			side="bottom"
			sideOffset={cardAnchor ? CHAT_FORM_PANEL_GAP_PX : DIAL_SIDE_OFFSET}
		>
			<!-- the popover keeps to the basics -->
			<ContextGaugePanel basic />
		</Popover.Content>
	</Popover.Root>
{/if}
