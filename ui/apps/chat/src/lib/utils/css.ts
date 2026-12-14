/**
 * Converts a rem CSS value to pixels based on the document root font size.
 */
export function remToPx(rem: string): number {
	const val = parseFloat(rem);
	const fontSize = parseFloat(getComputedStyle(document.documentElement).fontSize);

	return val * fontSize;
}

let colorContext: CanvasRenderingContext2D | null = null;

/** Resolves any CSS color (the computed oklab mix among them) to the plain rgb a theme-color takes. */
export function toRgb(color: string): string {
	colorContext ??= document.createElement('canvas').getContext('2d', { willReadFrequently: true });

	if (!colorContext) return color;

	colorContext.clearRect(0, 0, 1, 1);
	colorContext.fillStyle = color;
	colorContext.fillRect(0, 0, 1, 1);

	const [r, g, b] = colorContext.getImageData(0, 0, 1, 1).data;

	return `rgb(${r}, ${g}, ${b})`;
}

const themeColorSelector = (owner: string) => `meta[name="theme-color"][${owner}]`;

/** Keeps the theme-color marked by `owner`, ahead of the app's ones, at the page background. */
export function syncThemeColor(owner: string): void {
	let meta = document.head.querySelector<HTMLMetaElement>(themeColorSelector(owner));

	if (!meta) {
		meta = document.createElement('meta');
		meta.name = 'theme-color';
		meta.setAttribute(owner, '');
		document.head.prepend(meta);
	}

	meta.content = toRgb(getComputedStyle(document.body).backgroundColor);
}

export function removeThemeColor(owner: string): void {
	document.head.querySelector(themeColorSelector(owner))?.remove();
}
