/**
 * Converts a rem CSS value to pixels based on the document root font size.
 */
export function remToPx(rem: string): number {
	const val = parseFloat(rem);
	const fontSize = parseFloat(getComputedStyle(document.documentElement).fontSize);

	return val * fontSize;
}

let colorContext: CanvasRenderingContext2D | null = null;

/**
 * Resolves any CSS color (the computed oklab mix among them) to the plain rgb a theme-color takes.
 * A translucent color is laid over `backdrop` first, giving the color it shows on it.
 */
export function toRgb(color: string, backdrop?: string): string {
	colorContext ??= document.createElement('canvas').getContext('2d', { willReadFrequently: true });

	if (!colorContext) return color;

	colorContext.clearRect(0, 0, 1, 1);

	if (backdrop) {
		colorContext.fillStyle = backdrop;
		colorContext.fillRect(0, 0, 1, 1);
	}

	colorContext.fillStyle = color;
	colorContext.fillRect(0, 0, 1, 1);

	const [r, g, b] = colorContext.getImageData(0, 0, 1, 1).data;

	return `rgb(${r}, ${g}, ${b})`;
}
