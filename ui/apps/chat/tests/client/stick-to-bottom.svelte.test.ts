// Guards the follow rules of StickToBottom: right after a press, growth of the
// content stays put (the reader expanded something), while growth of an element
// passed to followSizeOf - the chat form expanding on the reader's click - is
// still followed, so the latest message stays in view above it. A send glides to
// the bottom: eased, never jumping, and handed back the moment the reader scrolls.

import { createStickToBottom } from '#lib/hooks/use-stick-to-bottom.svelte.ts';
import { afterEach, describe, expect, it } from 'vitest';

let cleanup: (() => void)[] = [];

afterEach(() => {
	cleanup.forEach((fn) => fn());
	cleanup = [];
});

function setup() {
	const container = document.createElement('div');
	const content = document.createElement('div');
	const form = document.createElement('div');

	container.style.cssText = 'height: 200px; overflow-y: auto;';
	content.style.height = '600px';
	form.style.height = '50px';
	container.append(content, form);
	document.body.append(container);

	const stick = createStickToBottom();

	stick.attach(container, content);
	stick.scrollToBottom();
	// as the container's scroll handler does, so a later move up reads as the reader's
	stick.handleScroll();
	cleanup.push(() => {
		stick.detach();
		container.remove();
	});

	return { container, content, form, stick };
}

function press(container: HTMLElement) {
	container.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true }));
}

async function resizeObserved() {
	// ResizeObserver reports in the next rendering steps
	await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
}

function frame() {
	return new Promise((resolve) => requestAnimationFrame(resolve));
}

/**
 * Waits until the container rests at its bottom. A glide counts animated
 * time, not wall time, so a runner that drops frames takes longer to get
 * there: the deadline is only a guard against a glide that never arrives,
 * set far beyond what one can take.
 */
const SETTLE_DEADLINE_MS = 20_000;

async function settled(container: HTMLElement) {
	const deadline = performance.now() + SETTLE_DEADLINE_MS;

	while (distanceFromBottom(container) > 1 && performance.now() < deadline) {
		await frame();
	}
}

function distanceFromBottom(el: HTMLElement) {
	return el.scrollHeight - el.clientHeight - el.scrollTop;
}

describe('StickToBottom', () => {
	it('keeps the viewport when the content grows right after a press', async () => {
		const { container, content } = setup();

		press(container);
		content.style.height = '900px';
		await resizeObserved();

		expect(distanceFromBottom(container)).toBeGreaterThan(200);
	});

	it('follows a followed element growing right after a press', async () => {
		const { container, form, stick } = setup();

		cleanup.push(stick.followSizeOf(form));
		await resizeObserved();

		press(container);
		form.style.height = '350px';
		await resizeObserved();

		expect(distanceFromBottom(container)).toBeLessThanOrEqual(1);
	});

	it('leaves a reader who scrolled away where they are', async () => {
		const { container, form, stick } = setup();

		cleanup.push(stick.followSizeOf(form));
		container.scrollTop = 0;
		stick.handleScroll();
		form.style.height = '350px';
		await resizeObserved();

		expect(container.scrollTop).toBe(0);
	});

	it('glides to the new bottom after a send instead of jumping there', async () => {
		const { container, content, stick } = setup();

		stick.glideToBottom();
		content.style.height = '1400px';

		const tops: number[] = [];

		// the first frames after the growth are on their way, not there yet
		await frame();
		tops.push(container.scrollTop);
		await frame();
		tops.push(container.scrollTop);

		expect(distanceFromBottom(container)).toBeGreaterThan(200);

		await settled(container);

		for (let i = 0; i < 5; i++) {
			tops.push(container.scrollTop);
			await frame();
		}

		expect(distanceFromBottom(container)).toBeLessThanOrEqual(1);
		// only ever down: no overshoot, no step back
		expect(tops).toEqual([...tops].sort((a, b) => a - b));
	});

	it('glides to layout that settles shortly after a send', async () => {
		const { container, content, stick } = setup();

		stick.glideToBottom();
		content.style.height = '1400px';
		await settled(container);

		content.style.height = '1700px';
		await resizeObserved();

		expect(distanceFromBottom(container)).toBeGreaterThan(100);

		await settled(container);

		expect(distanceFromBottom(container)).toBeLessThanOrEqual(1);
	});

	it('hands the page back the moment the reader scrolls', async () => {
		const { container, content, stick } = setup();

		stick.glideToBottom();
		content.style.height = '1400px';
		await frame();
		await frame();
		window.dispatchEvent(new WheelEvent('wheel'));

		const top = container.scrollTop;

		await resizeObserved();
		await frame();

		expect(container.scrollTop).toBe(top);
		expect(distanceFromBottom(container)).toBeGreaterThan(200);
	});

	it('keeps gliding while the reader types the next message', async () => {
		const { container, content, stick } = setup();
		const field = document.createElement('textarea');

		document.body.append(field);
		cleanup.push(() => field.remove());

		stick.glideToBottom();
		content.style.height = '1400px';
		await frame();
		field.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: ' ' }));
		await settled(container);

		expect(distanceFromBottom(container)).toBeLessThanOrEqual(1);
	});

	// A new conversation's first message lands at the top: the hold keeps it there until
	// releaseLanding, then a tall message keeps the reader at its top and a short one follows.
	it("holds the viewport while a new conversation's first message lands", async () => {
		const { container, content, stick } = setup();

		// back to the top, where a new conversation's page starts
		container.scrollTop = 0;
		stick.handleScroll();

		stick.holdForLanding();
		content.style.height = '1400px';
		await resizeObserved();
		await frame();

		// the message's own appearance did not drag the viewport down
		expect(container.scrollTop).toBe(0);
	});

	it('keeps a tall first message in place while the reply streams in below it', async () => {
		const { container, content, stick } = setup();

		container.scrollTop = 0;
		stick.handleScroll();

		stick.holdForLanding();
		content.style.height = '900px';
		await resizeObserved();
		stick.releaseLanding();
		await new Promise((resolve) => setTimeout(resolve, 120));

		// the reply streams in under the message, out of sight
		content.style.height = '1400px';
		await resizeObserved();
		await frame();

		// the reader's place is theirs: the viewport did not move
		expect(container.scrollTop).toBe(0);
	});

	it('follows the reply down when the landing leaves the reader at the bottom', async () => {
		// a page the first message leaves unscrollable: the reader sits at its bottom
		const container = document.createElement('div');
		const content = document.createElement('div');

		container.style.cssText = 'height: 600px; overflow-y: auto;';
		content.style.height = '100px';
		container.append(content);
		document.body.append(container);

		const stick = createStickToBottom();

		stick.attach(container, content);
		cleanup.push(() => {
			stick.detach();
			container.remove();
		});

		stick.holdForLanding();
		// a one-line message lands: the page still does not scroll
		content.style.height = '300px';
		await resizeObserved();
		stick.releaseLanding();
		await new Promise((resolve) => setTimeout(resolve, 120));

		// the reply streams in and the page grows past the screen
		content.style.height = '700px';
		await resizeObserved();

		await settled(container);

		expect(distanceFromBottom(container)).toBeLessThanOrEqual(1);
	});

	it('keeps holding through an early layout change until the message is released', async () => {
		const { container, content, stick } = setup();

		container.scrollTop = 0;
		stick.handleScroll();
		stick.holdForLanding();

		// the new-chat screen changes layout, then the message takes a while to arrive
		content.style.height = '150px';
		await resizeObserved();
		await new Promise((resolve) => setTimeout(resolve, 120));

		content.style.height = '900px';
		await resizeObserved();
		stick.releaseLanding();
		await new Promise((resolve) => setTimeout(resolve, 120));

		content.style.height = '1400px';
		await resizeObserved();
		await frame();

		expect(container.scrollTop).toBe(0);
	});

	it('keeps a tall first message in place with reduced motion', async () => {
		const matchMedia = window.matchMedia;

		window.matchMedia = ((query: string) =>
			({ matches: query.includes('reduce') }) as MediaQueryList) as typeof window.matchMedia;
		cleanup.push(() => (window.matchMedia = matchMedia));

		const { container, content, stick } = setup();

		container.scrollTop = 0;
		stick.handleScroll();
		stick.holdForLanding();
		content.style.height = '900px';
		await resizeObserved();
		stick.releaseLanding();
		await new Promise((resolve) => setTimeout(resolve, 120));

		content.style.height = '1400px';
		await resizeObserved();
		await frame();

		expect(container.scrollTop).toBe(0);
	});

	it('releases the hold when a send glides to the bottom instead', async () => {
		const { container, content, stick } = setup();

		container.scrollTop = 0;
		stick.handleScroll();
		stick.holdForLanding();

		// a later send in an existing conversation glides, hold notwithstanding
		stick.glideToBottom();
		content.style.height = '1400px';
		await resizeObserved();

		await settled(container);

		expect(distanceFromBottom(container)).toBeLessThanOrEqual(1);
	});
});
