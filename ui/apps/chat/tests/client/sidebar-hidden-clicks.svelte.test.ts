// A hidden desktop sidebar keeps its width in the layout, under the page's left edge, so
// whatever it still lets the pointer hit there steals the page's clicks (#31971). Hiding it
// by inherited `visibility` alone is not enough: an open section's CollapsibleRegion sets
// `visibility: visible` again, and bits-ui's context-menu triggers put `pointer-events: auto`
// inline on the rows.

import '../../src/app.css';
import SidebarNavigationHarness from './components/SidebarNavigationHarness.svelte';
import { TitlebarLayout } from '#lib/enums/index.ts';
import { deviceStore, uiStore } from '#lib/stores/index.ts';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

const GRID_STEP_PX = 8;

/** Elements of the sidebar the pointer lands on over its box, the expand toggle aside. */
function hitTargetsInSidebar(aside: HTMLElement): Element[] {
	const toggle = aside.querySelector('[aria-label="Expand navigation"]');
	const box = aside.getBoundingClientRect();
	const hits = new Set<Element>();

	for (let x = box.left + 1; x < box.right; x += GRID_STEP_PX) {
		for (let y = box.top + 1; y < box.bottom; y += GRID_STEP_PX) {
			const el = document.elementFromPoint(x, y);

			if (el && aside.contains(el) && !toggle?.contains(el)) hits.add(el);
		}
	}

	return [...hits];
}

describe('hidden sidebar', () => {
	let wasExpanded: boolean;

	beforeEach(async () => {
		await page.viewport(1280, 900);
		wasExpanded = uiStore.isSidebarExpanded;
	});

	afterEach(() => {
		uiStore.isSidebarExpanded = wasExpanded;
		vi.restoreAllMocks();
	});

	it('lets clicks over its strip through to the page', async () => {
		uiStore.isSidebarExpanded = false;
		render(SidebarNavigationHarness);

		const aside = await vi.waitFor(() => {
			const el = document.querySelector<HTMLElement>('aside');

			if (!el) throw new Error('sidebar not rendered');

			return el;
		});

		// its width settles over a transition; the strip's area is what counts
		await vi.waitFor(() => expect(aside.getBoundingClientRect().width).toBeLessThanOrEqual(48));

		expect(hitTargetsInSidebar(aside).map((el) => el.outerHTML.slice(0, 120))).toEqual([]);
	});

	it('lets clicks over its floating full width through to the page', async () => {
		// with the title bar given to the page the hidden sidebar keeps its full width, conversations included
		vi.spyOn(deviceStore, 'titlebarLayout', 'get').mockReturnValue(TitlebarLayout.CHROME_OVERLAY);
		uiStore.isSidebarExpanded = false;
		render(SidebarNavigationHarness);

		const aside = await vi.waitFor(() => {
			const el = document.querySelector<HTMLElement>('aside');

			if (!el) throw new Error('sidebar not rendered');

			return el;
		});

		// an open section is what used to bring the rows back to the pointer
		await vi.waitFor(() =>
			expect(aside.querySelector('.collapsible-region-content')).not.toBeNull()
		);
		await vi.waitFor(() => expect(aside.getBoundingClientRect().width).toBeGreaterThan(48));

		expect(hitTargetsInSidebar(aside).map((el) => el.outerHTML.slice(0, 120))).toEqual([]);
	});
});
