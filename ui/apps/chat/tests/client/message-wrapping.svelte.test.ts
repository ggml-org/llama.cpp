import '../../src/app.css';
import { cwdChangeMessage } from '../stories/chat/messages/fixtures.ts';
import ChatMessageStatisticsTestWrapper from './components/ChatMessageStatisticsTestWrapper.svelte';
import { ChatMessageCwdChange, ChatMessageUserBubble } from '#lib/components/app/index.ts';
import { ChatMessageStatisticsMode } from '#lib/enums/index.ts';
import { expect, it, vi } from 'vitest';
import { page } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

function textLines(element: Element) {
	const range = document.createRange();

	range.selectNodeContents(element);

	return new Set(Array.from(range.getClientRects(), (rect) => rect.top)).size;
}

it('scrolls mobile statistics in one row without widening the message', async ({
	onTestFinished
}) => {
	await page.viewport(390, 844);
	onTestFinished(() => page.viewport(1280, 900));

	const { container } = render(ChatMessageStatisticsTestWrapper, {
		agenticTimings: {
			llm: { predicted_ms: 1207000, predicted_n: 24852, prompt_ms: 0, prompt_n: 0 },
			toolCalls: [],
			toolCallsCount: 0,
			toolsMs: 0,
			totalMs: 1429000,
			turns: 1
		},
		mode: ChatMessageStatisticsMode.GENERATION,
		predictedMs: 1207000,
		predictedTokens: 24852
	});

	container.style.width = '288px';
	const badges = container.querySelectorAll('button');

	expect(badges).toHaveLength(4);
	const row = badges[0].parentElement!;

	expect(badges[3].offsetTop).toBe(badges[0].offsetTop);
	expect(getComputedStyle(row).overflowX).toBe('auto');
	expect(row.scrollWidth).toBeGreaterThan(row.clientWidth);
	row.scrollLeft = row.scrollWidth;
	expect(row.scrollLeft).toBeGreaterThan(0);
	expect(badges[3].getBoundingClientRect().right).toBeLessThanOrEqual(
		row.getBoundingClientRect().right + 1
	);
	for (const badge of badges) {
		expect(badge.offsetHeight).toBeLessThan(2 * parseFloat(getComputedStyle(badge).lineHeight));
	}
	expect(container.scrollWidth).toBeLessThanOrEqual(container.clientWidth);
});

it('gives the working directory its own line when the label and path do not fit', () => {
	const { container } = render(ChatMessageCwdChange, { message: cwdChangeMessage });

	container.style.width = '288px';
	const path = container.querySelector('[title]')!;

	expect(textLines(path)).toBe(1);
	expect(path.getBoundingClientRect().top).toBeGreaterThanOrEqual(
		path.previousElementSibling!.getBoundingClientRect().bottom
	);
});

it('keeps link text together and still wraps oversized links in a user bubble', async () => {
	const { container } = render(ChatMessageUserBubble, {
		content:
			'Please review this [repository](https://example.org) https://example.org/' + 'a'.repeat(100),
		renderMarkdown: true
	});

	container.style.width = '252px';

	await vi.waitFor(() => expect(container.querySelectorAll('a')).toHaveLength(2));
	const bubble = container.querySelector('.chat-message-user-bubble')!;

	expect(textLines(container.querySelector('a')!)).toBe(1);
	expect(bubble.scrollWidth).toBeLessThanOrEqual(bubble.clientWidth);
});
