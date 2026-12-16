import {
	MCP_ICON_ALLOWED_MIME_TYPES,
	MCP_ICON_SAFE_PROTOCOLS,
	THEMED_ICON_PAIR_COUNT
} from './constants.js';
import type { MCPIcon } from './types.js';

/** Whether an icon URI uses a scheme the spec allows a client to load: https: or data:. */
export function isValidMcpIconUri(src: string): boolean {
	try {
		return MCP_ICON_SAFE_PROTOCOLS.has(new URL(src).protocol);
	} catch {
		return false;
	}
}

/**
 * The icon to show from those a server publishes, following the spec's security
 * guidance: only https: and data: URIs, only image types a browser renders safely.
 *
 * Prefers the icon for the current color scheme, then a theme-less one (two of them
 * are read as a light and dark pair), then any valid icon.
 */
export function getMcpIconUrl(icons: MCPIcon[] | undefined, isDark = false): string | null {
	const validIcons = (icons ?? []).filter(
		(icon) =>
			icon.src &&
			isValidMcpIconUri(icon.src) &&
			(!icon.mimeType || MCP_ICON_ALLOWED_MIME_TYPES.has(icon.mimeType))
	);

	if (validIcons.length === 0) return null;

	const themedIcon = validIcons.find((icon) => icon.theme === (isDark ? 'dark' : 'light'));

	if (themedIcon) return themedIcon.src;

	const universalIcons = validIcons.filter((icon) => !icon.theme);

	if (universalIcons.length === THEMED_ICON_PAIR_COUNT) {
		return universalIcons[isDark ? 1 : 0].src;
	}

	// none for this scheme: a theme-less icon, else the other scheme's
	return (universalIcons[0] ?? validIcons[0]).src;
}
