<script lang="ts">
	import {
		ChatAttachmentsListItem,
		DialogChatAttachmentsPreview,
		DialogMcpResourcePreview,
		ScrollCarousel
	} from '#lib/components/app/index.ts';
	import { UI_DATA_ATTRS } from '#lib/constants/index.ts';
	import { ScrollCarouselVariant } from '#lib/enums/index.ts';
	import { mediaGalleryStore } from '#lib/stores/index.ts';
	import type { DatabaseMessageExtraMcpResource } from '#lib/types/index.ts';
	import {
		getAttachmentDisplayItems,
		isMcpPrompt,
		isMcpResource,
		isMediaExtra
	} from '#lib/utils/index.ts';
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
	let mcpResourcePreviewOpen = $state(false);
	let mcpResourcePreviewExtra = $state<DatabaseMessageExtraMcpResource | null>(null);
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

		// Find the index of the clicked item among non-MCP attachments
		const nonMcpItems = displayItems.filter((i) => !isMcpPrompt(i) && !isMcpResource(i));
		const index = nonMcpItems.findIndex((i) => i.id === item.id);

		previewFocusIndex = index >= 0 ? index : 0;
		viewAllDialogOpen = true;
	}

	function openMcpResourcePreview(extra: DatabaseMessageExtraMcpResource) {
		mcpResourcePreviewExtra = extra;
		mcpResourcePreviewOpen = true;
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
			onMcpResourcePreview={openMcpResourcePreview}
			onPreview={(i: ChatAttachmentDisplayItem, event?: MouseEvent) => openPreview(i, event)}
			{readonly}
		/>
	</div>
{/snippet}

{#if displayItems.length > 0 || leading}
	<div class={className} {style}>
		{#if limitToSingleRow}
			<!-- a scroll container paints only inside its box, and these chips carry their own
			     elevation: the padding gives that ring and its downward shadow room to show, the
			     matching negative margin keeps the row where it was and the band of room out of the
			     editor's clicks. A chip brings its own edge, so the gap is the form's, not a
			     message's wrap, whose attachments sit flush on the bubble.
			     The inset the row starts and ends with is the row's own padding: an item cannot carry
			     it with `first:`/`last:`, because the `contents` wrappers around the items make every
			     one of them both a first and a last child, and each would gain it twice over -->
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

{#if mcpResourcePreviewExtra}
	<DialogMcpResourcePreview bind:open={mcpResourcePreviewOpen} extra={mcpResourcePreviewExtra} />
{/if}
