<script lang="ts">
	import { Input } from '@ggml-org/llama-ui/ui/input';
	import { Label } from '@ggml-org/llama-ui/ui/label';
	import { fly } from 'svelte/transition';

	interface Props {
		name: string;
		/** Marks the field with a star and makes it required; on unless the argument says otherwise. */
		required?: boolean;
		/** Defaults to `Enter {name}`. */
		placeholder?: string;
		value: string;
		suggestions?: string[];
		isLoadingSuggestions?: boolean;
		isAutocompleteActive?: boolean;
		autocompleteIndex?: number;
		onInput: (value: string) => void;
		onKeydown: (event: KeyboardEvent) => void;
		onBlur: () => void;
		onFocus: () => void;
		onSelectSuggestion: (value: string) => void;
	}

	let {
		autocompleteIndex = 0,
		isAutocompleteActive = false,
		isLoadingSuggestions = false,
		name,
		onBlur,
		onFocus,
		onInput,
		onKeydown,
		onSelectSuggestion,
		placeholder,
		required = true,
		suggestions = [],
		value = ''
	}: Props = $props();
</script>

<div class="relative grid gap-1">
	<Label class="mb-1 text-muted-foreground" for="arg-{name}">
		<span>
			{name}

			{#if required}
				<span class="text-destructive">*</span>
			{/if}
		</span>

		{#if isLoadingSuggestions}
			<span class="text-caption text-muted-foreground/50">...</span>
		{/if}
	</Label>

	<Input
		autocomplete="off"
		id="arg-{name}"
		onblur={onBlur}
		onfocus={onFocus}
		oninput={(e) => onInput(e.currentTarget.value)}
		onkeydown={onKeydown}
		placeholder={placeholder ?? `Enter ${name}`}
		{required}
		type="text"
		{value}
	/>

	{#if isAutocompleteActive && suggestions.length > 0}
		<div
			transition:fly={{ duration: 100, y: -5 }}
			class="absolute top-full right-0 left-0 z-10 mt-1 max-h-32 overflow-y-auto rounded-lg border matte-float"
		>
			{#each suggestions as suggestion, i (suggestion)}
				<button
					class="w-full px-3 py-1.5 text-left text-body-sm hover:bg-accent {i === autocompleteIndex
						? 'bg-accent'
						: ''}"
					onmousedown={() => onSelectSuggestion(suggestion)}
					type="button"
				>
					{suggestion}
				</button>
			{/each}
		</div>
	{/if}
</div>
