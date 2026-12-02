import { AttachmentType, FileTypeCategory, SpecialFileType } from '#lib/enums/index.ts';
import type {
	AttachmentDisplayItemsOptions,
	ChatAttachmentDisplayItem,
	ChatUploadedFile
} from '#lib/types/index.ts';
import {
	getFileTypeCategory,
	getFileTypeCategoryByExtension,
	isImageFile
} from '#lib/utils/index.ts';

/**
 * Check if a display item represents an MCP prompt
 * (either from attachment type or uploaded file with mcpPrompt metadata)
 */
export function isMcpPrompt(item: ChatAttachmentDisplayItem): boolean {
	if (item.attachment?.type === AttachmentType.MCP_PROMPT) {
		return true;
	}

	if (item.uploadedFile?.type === SpecialFileType.MCP_PROMPT && item.uploadedFile.mcpPrompt) {
		return true;
	}

	return false;
}

/**
 * Check if a display item represents an MCP resource
 */
export function isMcpResource(item: ChatAttachmentDisplayItem): boolean {
	return item.attachment?.type === AttachmentType.MCP_RESOURCE;
}

/**
 * Gets the file type category from an uploaded file, checking both MIME type and extension
 */
function getUploadedFileCategory(file: ChatUploadedFile): FileTypeCategory | null {
	const categoryByMime = getFileTypeCategory(file.type);

	if (categoryByMime) {
		return categoryByMime;
	}

	return getFileTypeCategoryByExtension(file.name);
}

/**
 * Creates a unified list of display items from uploaded files and stored attachments.
 * By default, items are returned newest first.
 */
export function getAttachmentDisplayItems(
	options: AttachmentDisplayItemsOptions,
	newestFirst = true
): ChatAttachmentDisplayItem[] {
	const { attachments = [], uploadedFiles = [] } = options;
	const items: ChatAttachmentDisplayItem[] = [];

	// Add uploaded files (ChatForm)
	for (const file of uploadedFiles) {
		items.push({
			id: file.id,
			isImage: getUploadedFileCategory(file) === FileTypeCategory.IMAGE,
			isLoading: file.isLoading,
			loadError: file.loadError,
			name: file.name,
			preview: file.preview,
			size: file.size,
			textContent: file.textContent,
			uploadedFile: file
		});
	}

	// Add stored attachments (ChatMessage)
	for (const [index, attachment] of attachments.entries()) {
		const isImage = isImageFile(attachment);

		let preview: string | undefined;

		if (isImage && 'base64Url' in attachment) {
			preview = attachment.base64Url;
		} else if (attachment.type === AttachmentType.PDF && attachment.processedAsImages) {
			// first rendered page is the thumbnail of a PDF sent as images
			preview = attachment.images?.[0];
		}

		items.push({
			attachment,
			attachmentIndex: index,
			id: `attachment-${index}`,
			isImage,
			name: attachment.name,
			preview,
			size: 'size' in attachment ? attachment.size : undefined,
			textContent: 'content' in attachment ? attachment.content : undefined
		});
	}

	return newestFirst ? items.reverse() : items;
}
