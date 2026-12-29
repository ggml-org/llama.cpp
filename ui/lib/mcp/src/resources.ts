import { RESOURCE_TEXT_CONTENT_SEPARATOR } from './constants.js';
import type { MCPResourceRead } from './types.js';

type ResourcePart = MCPResourceRead['contents'][number];

/** The text parts of a read resource, joined. */
export function getResourceTextContent(
	contents: readonly ResourcePart[] | null | undefined
): string {
	return (contents ?? [])
		.flatMap((part) => ('text' in part ? [part.text] : []))
		.join(RESOURCE_TEXT_CONTENT_SEPARATOR);
}

/** The base64 blob parts of a read resource. */
export function getResourceBlobContent<T extends ResourcePart>(
	contents: readonly T[] | null | undefined
): Extract<T, { blob: string }>[] {
	return (contents ?? []).filter((part): part is Extract<T, { blob: string }> => 'blob' in part);
}
