// The working directory panel opens over the chat form, like the other pickers of the form. It
// opened under it, and its height kept to the room there, so under a form docked at the bottom of
// the page it never flipped and was cut off.

import ChatFormCurrentWorkingDirectory from '#lib/components/app/chat/ChatForm/ChatFormCurrentWorkingDirectory/ChatFormCurrentWorkingDirectory.svelte';
import { afterEach, describe, expect, it } from 'vitest';
import { page } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

const CARD_HEIGHT_PX = 80;
const DESKTOP = { height: 900, width: 1280 };

let card: HTMLDivElement | null = null;

function placeCard(position: 'bottom' | 'middle'): HTMLDivElement {
	const top = position === 'bottom' ? DESKTOP.height - CARD_HEIGHT_PX : DESKTOP.height / 2;

	card = document.createElement('div');
	card.style.cssText = `position: fixed; left: 0; right: 0; top: ${top}px; height: ${CARD_HEIGHT_PX}px;`;
	document.body.append(card);

	return card;
}

async function openPanel(anchor: HTMLElement): Promise<HTMLElement> {
	render(ChatFormCurrentWorkingDirectory, {
		props: { anchor, isOpen: true, query: '', showChip: false }
	});

	await expect.poll(() => document.querySelector('[data-slot="popover-content"]')).not.toBeNull();

	return document.querySelector<HTMLElement>('[data-slot="popover-content"]')!;
}

afterEach(() => {
	card?.remove();
	card = null;
});

describe('ChatFormCurrentWorkingDirectory panel side', () => {
	it.each(['bottom', 'middle'] as const)(
		'opens over a chat form at the %s of the page, fully on screen',
		async (position) => {
			await page.viewport(DESKTOP.width, DESKTOP.height);

			const anchor = placeCard(position);
			const panel = await openPanel(anchor);

			await expect.poll(() => panel.getAttribute('data-side')).toBe('top');
			await expect.poll(() => panel.getBoundingClientRect().top).toBeGreaterThanOrEqual(0);
			expect(panel.getBoundingClientRect().bottom).toBeLessThanOrEqual(
				anchor.getBoundingClientRect().top
			);
		}
	);
});
