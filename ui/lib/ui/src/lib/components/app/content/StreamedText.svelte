<script lang="ts">
	// A short line of generated text that is written again as it streams, such as the title of a
	// tool call: a word fades in when it arrives or is replaced, and stays as it is while it grows.
	// Long text that renders as Markdown takes fadeInStreamedText instead.

	import { STREAMED_TEXT_FADE } from '../../../constants';
	import { fadeInWord, keyStreamedWords } from '../../../utils';
	import { tick, untrack } from 'svelte';

	interface Props {
		text: string;
		/** The text is being generated. Off, it is plain text, with no element per word. */
		streaming?: boolean;
	}

	let { streaming = false, text }: Props = $props();

	const keyed: { key: number; word: string }[] = [];
	const words = $derived.by(() => {
		const parts = text.match(STREAMED_TEXT_FADE.WORD_REGEX) ?? [];
		const keys = keyStreamedWords(keyed, parts);

		return parts.map((word, index) => ({ key: keys[index], word }));
	});

	// text that streams from the start fades in whole; text that was there before does not
	let fades = untrack(() => streaming);

	$effect(() => {
		const next = streaming;

		tick().then(() => (fades = next));
	});

	function fadeIn(word: HTMLElement) {
		if (fades) fadeInWord(word);
	}
</script>

{#if streaming}
	{#each words as { key, word } (key)}<span use:fadeIn>{word}</span>{/each}
{:else}
	{text}
{/if}
