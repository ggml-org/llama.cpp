/**
 * File validation utilities based on model modalities
 * Ensures only compatible file types are processed based on model capabilities
 */

import { FileTypeCategory } from '#lib/enums/index.ts';
import type { ModalityCapabilities } from '#lib/types/index.ts';
import { getFileTypeCategory } from '#lib/utils/index.ts';

/** Whether the model takes a file of this type: images, audio and video need its modality. */
export function isFileTypeSupportedByModel(
	mimeType: string | undefined,
	capabilities: ModalityCapabilities
): boolean {
	switch (mimeType ? getFileTypeCategory(mimeType) : null) {
		case FileTypeCategory.IMAGE:
			return capabilities.hasVision;
		case FileTypeCategory.AUDIO:
			return capabilities.hasAudio;
		case FileTypeCategory.VIDEO:
			return capabilities.hasVideo;
		default:
			return true;
	}
}

/**
 * Filter files based on model modalities and return supported/unsupported lists
 * @param files - Array of files to filter
 * @param capabilities - The modality capabilities to check against
 * @returns Object with supportedFiles and unsupportedFiles arrays
 */
export function filterFilesByModalities(
	files: File[],
	capabilities: ModalityCapabilities
): {
	supportedFiles: File[];
	unsupportedFiles: File[];
	modalityReasons: Record<string, string>;
} {
	const supportedFiles: File[] = [];
	const unsupportedFiles: File[] = [];
	const modalityReasons: Record<string, string> = {};
	const { hasAudio, hasVideo, hasVision } = capabilities;

	for (const file of files) {
		const category = getFileTypeCategory(file.type);

		let isSupported = true;
		let reason = '';

		switch (category) {
			case FileTypeCategory.IMAGE:
				if (!hasVision) {
					isSupported = false;
					reason = 'Images require a vision-capable model';
				}

				break;

			case FileTypeCategory.AUDIO:
				if (!hasAudio) {
					isSupported = false;
					reason = 'Audio files require an audio-capable model';
				}

				break;

			case FileTypeCategory.VIDEO:
				if (!hasVideo) {
					isSupported = false;
					reason = 'Video files require a video-capable model';
				}

				break;

			case FileTypeCategory.TEXT:
			case FileTypeCategory.PDF:
				// Always supported
				break;

			default:
				// For unknown types, check if it's a generally supported file type
				// This handles edge cases and maintains backward compatibility
				break;
		}

		if (isSupported) {
			supportedFiles.push(file);
		} else {
			unsupportedFiles.push(file);
			modalityReasons[file.name] = reason;
		}
	}

	return { modalityReasons, supportedFiles, unsupportedFiles };
}
