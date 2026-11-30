<script lang="ts">
	import { VoiceWaveformSize } from '@ggml-org/llama-ui/voice';
	import {
		ChatAttachmentsListItemThumbnailFile,
		ChatAttachmentsListItemThumbnailImage,
		ChatAttachmentsListItemVoice
	} from '#lib/components/app/index.ts';
	import { AttachmentType } from '#lib/enums/index.ts';
	import { extensions, findAttachmentRenderer } from '#lib/extensions/index.ts';
	import type { ChatAttachmentDisplayItem } from '#lib/types/index.ts';
	import { isAudioFile, isPdfFile } from '#lib/utils/index.ts';

	interface Props {
		class?: string;
		imageClass?: string;
		imageHeight?: string;
		imageWidth?: string;
		item: ChatAttachmentDisplayItem;
		limitToSingleRow?: boolean;
		onFileRemove?: (fileId: string) => void;
		onPreview?: (item: ChatAttachmentDisplayItem) => void;
		readonly?: boolean;
	}

	let {
		class: className = '',
		imageClass = '',
		imageHeight = 'h-24',
		imageWidth = 'w-auto',
		item,
		limitToSingleRow = false,
		onFileRemove,
		onPreview,
		readonly = false
	}: Props = $props();

	const scrollClasses = $derived(limitToSingleRow ? 'first:ml-4 last:mr-4' : '');
	// Carousel items must keep their width; wrapped attachments (message bubbles)
	// shrink so wide images fit the bubble instead of overflowing it
	const layoutClasses = $derived(limitToSingleRow ? 'flex-shrink-0' : 'min-w-0');

	// an extension can claim an item and draw it in place of the default chip
	const renderer = $derived(
		findAttachmentRenderer(extensions.contributions('attachmentRenderers'), item)
	);
</script>

{#if renderer}
	<renderer.component
		class="{className} {scrollClasses}"
		{item}
		onRemove={onFileRemove ? () => onFileRemove(item.id) : undefined}
		{readonly}
	/>
{:else if isAudioFile(item.attachment, item.uploadedFile)}
	<!-- a clip plays where it is: the waveform takes the presses a chip would -->
	<ChatAttachmentsListItemVoice
		class="{layoutClasses} {className} {scrollClasses}"
		{item}
		onRemove={onFileRemove}
		{readonly}
		size={readonly ? VoiceWaveformSize.MD : VoiceWaveformSize.SM}
	/>
{:else if item.isImage && item.preview}
	<ChatAttachmentsListItemThumbnailImage
		class="{layoutClasses} cursor-pointer {className} {scrollClasses}"
		height={imageHeight}
		id={item.id}
		{imageClass}
		name={item.name}
		onRemove={onFileRemove}
		onclick={() => onPreview?.(item)}
		preview={item.preview}
		{readonly}
		width={imageWidth}
	/>
{:else if isPdfFile(item.attachment, item.uploadedFile) && item.preview}
	{@const pageCount =
		// a sent PDF counts the pages the model got; one being written counts its own
		item.attachment?.type === AttachmentType.PDF
			? (item.attachment.images?.length ?? 0)
			: (item.uploadedFile?.pdfPageCount ?? 0)}

	{@const label =
		// the form's row is thumb-sized and its mention already names the file, so the tag there
		// says only PDF; a message's larger thumbnail has the room for the page count as well
		limitToSingleRow || pageCount === 0
			? 'PDF'
			: `PDF, ${pageCount} ${pageCount === 1 ? 'page' : 'pages'}`}

	<ChatAttachmentsListItemThumbnailImage
		class="{layoutClasses} cursor-pointer {className} {scrollClasses}"
		height={imageHeight}
		id={item.id}
		{imageClass}
		{label}
		name={item.name}
		onRemove={onFileRemove}
		onclick={() => onPreview?.(item)}
		preview={item.preview}
		{readonly}
		width={imageWidth}
	/>
{:else}
	<ChatAttachmentsListItemThumbnailFile
		attachment={item.attachment}
		class="flex-shrink-0 cursor-pointer {className} {scrollClasses}"
		id={item.id}
		name={item.name}
		onRemove={onFileRemove}
		onclick={() => onPreview?.(item)}
		{readonly}
		size={item.size}
		textContent={item.textContent}
		uploadedFile={item.uploadedFile}
	/>
{/if}
