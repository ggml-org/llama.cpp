/**
 * Browser-only utility exports
 *
 * These utilities require browser APIs (DOM, Canvas, MediaRecorder, etc.)
 * and cannot be imported during SSR. Import from '#lib/utils/browser-only.ts'
 * only in client-side code or components that are not server-rendered.
 */

// Audio file utilities (Web Audio decoding); microphone support lives in @ggml-org/llama-voice
export { convertToWav, createAudioFile } from './audio-recording';

// PDF processing utilities (pdfjs-dist with DOMMatrix)
export {
	convertPdfToText,
	convertPdfToTextAndThumbnail,
	convertPdfToImage,
	isPdfMimeFile,
	isApplicationMimeType
} from './pdf-processing';

// File conversion utilities (depends on pdf-processing)
export { parseFilesToMessageExtras, reportAttachmentReadFailures } from './convert-files-to-extra';

// File upload processing utilities (depends on pdf-processing, image-to-png)
export { processFilesToChatUploaded } from './process-uploaded-files';

// Image to PNG utilities for SVG and WebP (Canvas/Image API)
export {
	imageBase64UrlToPngDataUrl,
	isSvgFile,
	isSvgMimeType,
	isWebpFile,
	isWebpMimeType
} from './image-to-png';
