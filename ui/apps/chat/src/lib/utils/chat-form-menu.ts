import { CHAT_FORM_INPUT_AREA_SELECTOR } from '#lib/constants/index.ts';

/** What a menu is placed against in place of its trigger. */
export interface ChatFormMenuAnchor {
	contextElement: Element;
	getBoundingClientRect: () => DOMRect;
}

/**
 * How far above its trigger a menu opens so that its bottom edge meets the chat form's: the gap
 * from the form's bottom edge down to the trigger, for a trigger in the row under the form.
 * Undefined for a trigger anywhere else (inside the form, beside a message): that menu keeps its
 * own side and offset.
 */
export function sideOffsetToChatFormBottom(trigger: HTMLElement | null): number | undefined {
	const inputArea = trigger?.closest('form')?.querySelector(CHAT_FORM_INPUT_AREA_SELECTOR);

	if (!trigger || !inputArea) return undefined;

	const gap = trigger.getBoundingClientRect().top - inputArea.getBoundingClientRect().bottom;

	return gap > 0 ? gap : undefined;
}

/**
 * The anchor of a menu whose trigger sits inside the chat form's card: as wide as the trigger
 * and as tall as the card, so the menu opens clear of the card, the same gap under it or above
 * it, and still lines up with its trigger. Null for a trigger anywhere else.
 */
export function chatFormCardAnchor(trigger: HTMLElement | null): ChatFormMenuAnchor | null {
	const card = trigger?.closest(CHAT_FORM_INPUT_AREA_SELECTOR);

	if (!trigger || !card) return null;

	return {
		contextElement: trigger,
		getBoundingClientRect: () => {
			const across = trigger.getBoundingClientRect();
			const down = card.getBoundingClientRect();

			return new DOMRect(across.x, down.y, across.width, down.height);
		}
	};
}
