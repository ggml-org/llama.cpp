<script lang="ts">
	import { Search, X } from '@lucide/svelte';
	import { Input } from '../../ui/input';
	import { ICON_CLASS_DEFAULT } from '../../../constants';

	interface Props {
		autofocus?: boolean;
		value?: string;
		placeholder?: string;
		onInput?: (value: string) => void;
		onClose?: () => void;
		onKeyDown?: (event: KeyboardEvent) => void;
		class?: string;
		/** Classes of the input itself, e.g. to drop its field look inside a surface of the wrapper's. */
		inputClass?: string;
		/** Input height, matching the small size of the other controls. */
		size?: 'sm' | 'default';
		id?: string;
		ref?: HTMLInputElement | null;
		isCancelAlwaysVisible?: boolean;
	}

	let {
		autofocus,
		class: className,
		id,
		inputClass = '',
		isCancelAlwaysVisible = false,
		onClose,
		onInput,
		onKeyDown,
		placeholder = 'Search...',
		ref = $bindable(null),
		size = 'default',
		value = $bindable('')
	}: Props = $props();

	let showClearButton = $derived(isCancelAlwaysVisible || !!value || !!onClose);

	function handleInput(event: Event) {
		const target = event.target as HTMLInputElement;

		value = target.value;
		onInput?.(target.value);
	}

	function handleClear() {
		if (value) {
			value = '';
			onInput?.('');
			ref?.focus({ preventScroll: true });
		} else {
			onClose?.();
		}
	}
</script>

<div class="relative {className}">
	<!-- centred by auto margins, not by a transform: the icon keeps its edges, and the field
	     behind it keeps its own frosted look off so the icon never sits on a blurred patch -->
	<Search
		class="absolute top-0 bottom-0 left-3 z-10 my-auto {ICON_CLASS_DEFAULT} text-muted-foreground"
	/>

	<Input
		bind:ref
		bind:value
		{autofocus}
		class="max-md:h-10 pl-9 {showClearButton ? 'pr-9' : ''} {size === 'sm'
			? 'h-8'
			: ''} [&::-webkit-search-cancel-button]:hidden {inputClass}"
		frosted={false}
		{id}
		oninput={handleInput}
		onkeydown={onKeyDown}
		{placeholder}
		type="search"
	/>

	{#if showClearButton}
		<button
			aria-label={value ? 'Clear search' : 'Close'}
			class="absolute top-1/2 right-3 -translate-y-1/2 transform cursor-pointer text-muted-foreground transition-colors hover:text-foreground"
			onclick={handleClear}
			type="button"
		>
			<X class={ICON_CLASS_DEFAULT} />
		</button>
	{/if}
</div>
