<script lang="ts">
	import {
		ChatAttachmentsListItem,
		DialogChatAttachmentsPreview,
		ScrollCarousel
	} from '#lib/components/app/index.ts';
	import { UI_DATA_ATTRS } from '#lib/constants/index.ts';
	import { ScrollCarouselVariant } from '#lib/enums/index.ts';
	import { extensions, findAttachmentRenderer } from '#lib/extensions/index.ts';
	import { mediaGalleryStore } from '#lib/stores/index.ts';
	import { getAttachmentDisplayItems, isMediaExtra } from '#lib/utils/index.ts';
	import type { Snippet } from 'svelte';

	interface Props {
		class?: string;
		style?: string;
		// For ChatMessage - stored attachments
		attachments?: DatabaseMessageExtra[];
		readonly?: boolean;
		// For ChatForm - pending uploads
		onFileRemove?: (fileId: string) => void;
		uploadedFiles?: ChatUploadedFile[];
		// Image size customization
		imageClass?: string;
		imageHeight?: string;
		imageWidth?: string;
		// Limit display to single row with "+ X more" button
		limitToSingleRow?: boolean;
		// For vision modality check
		activeModelId?: string;
		/** A message's attachments: media opens the conversation's slideshow at it */
		conversationGallery?: boolean;
		/** Rendered before the attachments, e.g. the chat form's system message */
		leading?: Snippet;
	}

	let {
		activeModelId,
		attachments = [],
		class: className = '',
		conversationGallery = false,
		// Default to small size for form previews
		imageClass = '',
		imageHeight = 'h-24',
		imageWidth = 'w-auto',
		leading,
		limitToSingleRow = false,
		onFileRemove,
		readonly = false,
		style = '',
		uploadedFiles = $bindable([])
	}: Props = $props();

	let carouselRef: ScrollCarousel | undefined = $state();
	let previewFocusIndex = $state(0);
	let viewAllDialogOpen = $state(false);

	let displayItems = $derived(getAttachmentDisplayItems({ attachments, uploadedFiles }));

	function openPreview(item: ChatAttachmentDisplayItem, event?: MouseEvent) {
		event?.stopPropagation();
		event?.preventDefault();

		if (conversationGallery && item.attachment && isMediaExtra(item.attachment)) {
			mediaGalleryStore.show(item.attachment);

			return;
		}

		// items an extension draws stay out of the built-in preview, so they do not count
		const renderers = extensions.contributions('attachmentRenderers');
		const previewItems = displayItems.filter((i) => !findAttachmentRenderer(renderers, i));
		const index = previewItems.findIndex((i) => i.id === item.id);

		previewFocusIndex = index >= 0 ? index : 0;
		viewAllDialogOpen = true;
	}

	$effect(() => {
		if (carouselRef && displayItems.length) {
			carouselRef.resetScroll();
		}
	});
</script>

{#snippet attachmentitem(item: ChatAttachmentDisplayItem)}
	<!-- no box of its own: it marks the item, and the file a mention attached, for the chat form -->
	<div
		class="contents"
		{...{
			[UI_DATA_ATTRS.ATTACHMENT]: '',
			[UI_DATA_ATTRS.MENTION_PATH]: item.uploadedFile?.mentionPath
		}}
	>
		<ChatAttachmentsListItem
			{imageClass}
			{imageHeight}
			{imageWidth}
			{item}
			{limitToSingleRow}
			{onFileRemove}
			onPreview={(i: ChatAttachmentDisplayItem, event?: MouseEvent) => openPreview(i, event)}
			{readonly}
		/>
	</div>
{/snippet}

{#if displayItems.length > 0 || leading}
	<div class={className} {style}>
		{#if limitToSingleRow}
			<!-- the padding gives the chips' ring and shadow room inside the scroll box; the negative margin keeps the row in place -->
			<!-- the row holds the side inset: each item is the only child of its `contents` wrapper, so `first:`/`last:` would match every one -->
			<ScrollCarousel
				bind:this={carouselRef}
				containerClass="-mb-5 -mt-1 pb-5 pt-1"
				gapSize="2"
				innerClass="px-4"
				variant={ScrollCarouselVariant.CENTER}
			>
				{@render leading?.()}

				{#each displayItems as item (item.id)}
					{@render attachmentitem(item)}
				{/each}
			</ScrollCarousel>
		{:else}
			<div class="flex flex-wrap items-start justify-end gap-3">
				{@render leading?.()}

				{#each displayItems as item (item.id)}
					{@render attachmentitem(item)}
				{/each}
			</div>
		{/if}
	</div>
{/if}

<DialogChatAttachmentsPreview
	bind:open={viewAllDialogOpen}
	{activeModelId}
	{attachments}
	{previewFocusIndex}
	{uploadedFiles}
/>
