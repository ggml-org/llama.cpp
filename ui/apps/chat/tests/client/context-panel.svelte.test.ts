// Guards how the context panel opens - a phone shows it in a drawer, while a wider screen opens a
// popover from the gauge on click (not on hover) and closes it on Escape or a click outside - and
// what its summary line says: the window spent, the speed averaged, and a colour on those numbers
// only once the window is running short.

import {
	conversation,
	conversationMessages,
	MODEL_NAME,
	modelServerProps,
	seedStores,
	ServerRole
} from '../stories/chat/form/fixtures';
import ChatFormContextGauge from '#lib/components/app/chat/ChatForm/ChatFormContextGauge/ChatFormContextGauge.svelte';
import ContextGaugeDrawer from '#lib/components/app/chat/ChatForm/ChatFormContextGauge/ContextGaugeDrawer.svelte';
import ContextGaugePanel from '#lib/components/app/chat/ChatForm/ChatFormContextGauge/ContextGaugePanel.svelte';
import { gaugePopup } from '#lib/components/app/chat/ChatForm/ChatFormContextGauge/gauge-popup.svelte.ts';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { page, userEvent } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

const PHONE = { height: 844, width: 390 };
const DESKTOP = { height: 900, width: 1280 };

describe('context panel', () => {
	beforeEach(async () => {
		gaugePopup.open = false;
	});

	afterEach(async () => {
		gaugePopup.open = false;
		await page.viewport(DESKTOP.width, DESKTOP.height);
	});

	it('shows the panel in a drawer on a phone', async () => {
		await page.viewport(PHONE.width, PHONE.height);

		const screen = render(ContextGaugeDrawer);

		gaugePopup.open = true;

		await expect.element(screen.getByRole('heading', { name: 'Context' })).toBeVisible();
	});

	it('opens the popover on click, not on hover, on a wider screen', async () => {
		await page.viewport(DESKTOP.width, DESKTOP.height);

		render(ChatFormContextGauge);

		const trigger = page.getByRole('button', { name: 'Context usage' });

		await trigger.hover();
		expect(gaugePopup.open).toBe(false);

		await trigger.click();
		await expect.element(page.getByRole('dialog')).toBeVisible();

		await userEvent.keyboard('{Escape}');
		await expect.poll(() => gaugePopup.open).toBe(false);
	});

	it('closes the popover on a click outside', async () => {
		await page.viewport(DESKTOP.width, DESKTOP.height);

		render(ChatFormContextGauge);

		await page.getByRole('button', { name: 'Context usage' }).click();
		await expect.element(page.getByRole('dialog')).toBeVisible();

		await userEvent.click(document.body, { position: { x: 5, y: 5 } });
		await expect.poll(() => gaugePopup.open).toBe(false);
	});
});

const N_CTX = 32768;

/** The two numbers of the summary row, as the classes they are painted with. */
function valueClasses(container: HTMLElement): string[] {
	// the innermost div naming both halves, so the panel around it is not mistaken for the row
	const row = [...container.querySelectorAll('div')]
		.filter((d) => d.textContent?.includes('used') && d.textContent?.includes('remaining'))
		.at(-1);

	if (!row) throw new Error('the gauge summary row is missing');

	return [...row.querySelectorAll(':scope > span > span')].map((span) => span.className);
}

describe('context gauge summary', () => {
	let restore: (() => void) | null = null;

	const seed = (promptTokens: number) => {
		restore = seedStores({
			activeConversation: conversation,
			activeMessages: conversationMessages(promptTokens),
			modelProps: {
				[MODEL_NAME]: modelServerProps({
					default_generation_settings: { n_ctx: N_CTX }
				} as Partial<ApiLlamaCppServerProps>)
			},
			serverProps: modelServerProps(),
			serverRole: ServerRole.MODEL
		});
	};

	afterEach(() => {
		restore?.();
		restore = null;
	});

	it('sums up the run’s speed among the details, not in the window line', async () => {
		seed(6000);

		const screen = render(ContextGaugePanel);

		await expect
			.poll(() => /\d+\.\d\s+tk\/s/.test((screen.container.textContent ?? '').replace(/\s+/g, ' ')))
			.toBe(true);

		// the window's own line stays a window: the label and used over available, nothing else
		const windowLine = [...screen.container.querySelectorAll('div')]
			.filter((d) => (d.textContent ?? '').startsWith('Context'))
			.at(-1);

		expect(windowLine?.textContent).not.toContain('tk/s');
	});

	it('paints its numbers in the panel’s ink while the window has room', async () => {
		seed(6000);

		const screen = render(ContextGaugePanel);

		await expect.poll(() => valueClasses(screen.container).length).toBe(2);
		expect(valueClasses(screen.container)).toEqual(['text-foreground', 'text-foreground']);
	});

	it('colours both numbers as the window runs short', async () => {
		seed(27500);

		const screen = render(ContextGaugePanel);

		await expect
			.poll(() => valueClasses(screen.container).every((c) => c.includes('text-fg-warning')))
			.toBe(true);
	});

	it('colours both numbers red past the critical threshold', async () => {
		seed(31500);

		const screen = render(ContextGaugePanel);

		await expect
			.poll(() => valueClasses(screen.container).every((c) => c.includes('text-fg-danger')))
			.toBe(true);
	});
});
