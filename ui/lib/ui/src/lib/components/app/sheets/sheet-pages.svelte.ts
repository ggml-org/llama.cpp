import { cubicOut } from 'svelte/easing';
import { prefersReducedMotion } from 'svelte/motion';
import type { TransitionConfig } from 'svelte/transition';
import {
	SHEET_PAGE_FADE_IN_MS,
	SHEET_PAGE_FADE_OUT_MS,
	SHEET_PAGE_SLIDE_PX
} from '../../../constants';

/** A slide to the next page, or back to the previous one. */
enum SlideDirection {
	BACK = -1,
	FORWARD = 1
}

export interface SheetPagesState<P> {
	/** The page on top of the stack. */
	readonly page: P;
	/** Whether a page sits over the first one, so the header shows back instead of close. */
	readonly canGoBack: boolean;
	push(next: P): void;
	/** Back to the page below; does nothing on the first page. */
	pop(): void;
	/** Back to the first page, for each time the sheet opens. */
	reset(): void;
	/**
	 * The change of page: the one left fades out, then the next fades in, sliding a little from the
	 * right (the previous one from the left), so the two are never seen at once.
	 */
	transition(node: Element, params: { incoming: boolean }): TransitionConfig;
}

/** The page a sheet leaves, or its old title, fading out. */
export function sheetPageFadeOut(): TransitionConfig {
	return { css: (t) => `opacity: ${t}`, duration: SHEET_PAGE_FADE_OUT_MS };
}

/** What a sheet goes to fading in once the page it leaves is gone, sliding `x` px into place. */
export function sheetPageFadeIn(x = 0): TransitionConfig {
	return {
		css: (t, u) => `opacity: ${t}; transform: translateX(${u * x}px)`,
		delay: SHEET_PAGE_FADE_OUT_MS,
		duration: SHEET_PAGE_FADE_IN_MS,
		easing: cubicOut
	};
}

/**
 * A stack of pages inside a sheet, the native way: tapping a row pushes its page, back pops it.
 */
export function useSheetPages<P>(root: P): SheetPagesState<P> {
	let stack = $state<P[]>([root]);
	let direction = SlideDirection.FORWARD;

	return {
		get canGoBack() {
			return stack.length > 1;
		},
		get page() {
			return stack[stack.length - 1];
		},
		pop() {
			if (stack.length <= 1) return;

			direction = SlideDirection.BACK;
			stack = stack.slice(0, -1);
		},
		push(next: P) {
			direction = SlideDirection.FORWARD;
			stack = [...stack, next];
		},
		reset() {
			stack = [root];
		},
		transition(_node: Element, { incoming }: { incoming: boolean }) {
			if (!incoming) return sheetPageFadeOut();

			return sheetPageFadeIn(prefersReducedMotion.current ? 0 : direction * SHEET_PAGE_SLIDE_PX);
		}
	};
}
