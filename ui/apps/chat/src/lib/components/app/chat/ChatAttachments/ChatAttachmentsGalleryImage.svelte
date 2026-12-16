<!--
	An image of the thread shown in place, a tool's output for one: a click opens the conversation's
	slideshow at it.
-->
<script lang="ts">
	import { IMAGE_PREVIEW_LABEL } from '#lib/constants/index.ts';
	import { mediaGalleryStore } from '#lib/stores/index.ts';
	import type { DatabaseMessageExtraImageFile } from '#lib/types/database.js';
	import type { ClassValue } from 'svelte/elements';

	interface Props {
		/** The button's classes. */
		class?: ClassValue;
		image: DatabaseMessageExtraImageFile;
		imageClass?: ClassValue;
		/** What the image is called, its file name unless given. */
		name?: string;
	}

	let { class: className, image, imageClass, name }: Props = $props();
</script>

<button
	aria-label={IMAGE_PREVIEW_LABEL(name ?? image.name)}
	class={['block max-w-full cursor-zoom-in', className]}
	onclick={() => mediaGalleryStore.show(image)}
	type="button"
>
	<!-- the button carries the name -->
	<img alt="" class={imageClass} loading="lazy" src={image.base64Url} />
</button>
