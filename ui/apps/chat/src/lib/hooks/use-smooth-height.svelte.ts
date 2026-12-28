import { onDestroy } from 'svelte';

/** Set on the element while it eases, so its content can hold its place, e.g. at the bottom. */
export const SMOOTH_HEIGHT_EASING_ATTR = 'data-height-easing';

/** CSS transitions that change the height: the easing takes their place, so its end is the real one. */
const HEIGHT_TRANSITIONS = new Set([
	'height',
	'min-height',
	'max-height',
	'padding',
	'padding-top',
	'padding-bottom',
	'padding-block'
]);

interface SmoothHeightOptions {
	durationMs: number;
	easing: string;
	/** Off, the element takes its new height at once. */
	isEnabled: () => boolean;
}

/**
 * Eases an element from its old height to its new one. `capture` reads the height before a change and `play`
 * eases to the height after it. `watch` follows the elements whose size can still change once the change is
 * drawn (a preview that loads, text that wraps): while the element eases, a new height makes it ease on from
 * where it is, instead of jumping to it at the end.
 */
export function useSmoothHeight(
	getElement: () => HTMLElement | undefined,
	options: SmoothHeightOptions
) {
	let animation: Animation | null = null;
	let from = 0;
	let to = 0;
	let before = 0;
	let watched: HTMLElement[] = [];

	/** Where the element is now: an easing that has not drawn its first frame yet is at its start. */
	function shownHeight(element: HTMLElement): number {
		if (!animation) return element.offsetHeight;

		return animation.currentTime === null ? from : element.getBoundingClientRect().height;
	}

	function stop(element: HTMLElement) {
		animation?.cancel();
		animation = null;
		element.style.removeProperty('overflow');
		element.style.removeProperty('transition-property');
		element.removeAttribute(SMOOTH_HEIGHT_EASING_ATTR);
	}

	/** The height the element settles at: its own height transitions end at once, the others go on. */
	function settledHeight(element: HTMLElement): number {
		const kept = getComputedStyle(element)
			.transitionProperty.split(',')
			.map((property) => property.trim())
			.filter((property) => !HEIGHT_TRANSITIONS.has(property));

		element.style.transitionProperty = kept.join(', ') || 'none';

		return element.offsetHeight;
	}

	function run(element: HTMLElement, start: number, end: number, elapsedMs = 0) {
		from = start;
		to = end;
		element.style.overflow = 'clip';
		element.setAttribute(SMOOTH_HEIGHT_EASING_ATTR, '');

		// a min-height would hold the element above the height it eases through
		const running = element.animate(
			[
				{ height: `${start}px`, minHeight: '0px' },
				{ height: `${end}px`, minHeight: '0px' }
			],
			{
				duration: options.durationMs,
				easing: options.easing
			}
		);

		running.currentTime = elapsedMs;
		animation = running;
		running.finished
			.then(() => {
				if (animation === running) stop(element);
			})
			.catch(() => {});
	}

	function easeFrom(element: HTMLElement, start: number) {
		stop(element);

		if (!options.isEnabled() || matchMedia('(prefers-reduced-motion: reduce)').matches) return;

		const end = settledHeight(element);

		if (Math.abs(end - start) < 1) {
			element.style.removeProperty('transition-property');

			return;
		}

		run(element, start, end);
	}

	let retargetFrame = 0;

	/** The content changed while the element eases: it eases on to the new height from where it is. */
	function retarget() {
		retargetFrame = 0;

		const element = getElement();

		// only an easing under way follows the content: typing grows the element at once
		if (!element || !animation) return;

		const current = shownHeight(element);
		const elapsedMs = Number(animation.currentTime ?? 0);
		const start = from;

		stop(element);

		const end = settledHeight(element);

		// the same end: the easing goes on where it was
		if (Math.abs(end - to) < 1) {
			run(element, start, end, elapsedMs);

			return;
		}

		if (Math.abs(end - current) >= 1) run(element, current, end);
		else element.style.removeProperty('transition-property');
	}

	// the next frame, not the observer's callback: a layout change in there would be observed in the same loop
	const observer =
		typeof ResizeObserver === 'undefined'
			? null
			: new ResizeObserver(() => {
					if (animation && !retargetFrame) retargetFrame = requestAnimationFrame(retarget);
				});

	onDestroy(() => {
		cancelAnimationFrame(retargetFrame);
		observer?.disconnect();
		animation?.cancel();
	});

	return {
		/** Reads the height before a change; a second read before `play` keeps the first. */
		capture() {
			const element = getElement();

			if (!element || before) return;

			before = shownHeight(element);
		},
		play() {
			const element = getElement();
			const start = before;

			before = 0;

			if (!element || !start) return;

			easeFrom(element, start);
		},
		/** Follows these elements in place of the ones given before. */
		watch(elements: HTMLElement[]) {
			for (const element of watched) if (!elements.includes(element)) observer?.unobserve(element);
			for (const element of elements) if (!watched.includes(element)) observer?.observe(element);

			watched = elements;
		}
	};
}
