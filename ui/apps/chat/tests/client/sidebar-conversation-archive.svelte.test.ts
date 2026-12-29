// A conversation filed away from its menu leaves the sidebar's sections entirely: it
// shows in no section, pinned or otherwise, and the search dialog is where it is found
// and brought back. Its menu reads "Restore" on any row that still shows it.

import '../../src/app.css';
import SidebarNavigationHarness from './components/SidebarNavigationHarness.svelte';
import { SIDEBAR_SECTION_IDS, UI_DATA_ATTRS } from '#lib/constants/index.ts';
import { conversationsStore, uiStore } from '#lib/stores/index.ts';
import { beforeEach, describe, expect, it } from 'vitest';
import { page } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

const DESKTOP = { height: 900, width: 1280 };
const TRIGGER_NAME = 'More actions';
const LOOSE = 'loose';
const AWAY = 'archived';
const AWAY_PINNED = 'pinned-away';

/** A loose chat, one filed away, and one that is both filed away and pinned. */
function conversations(): DatabaseConversation[] {
	return [
		{ currNode: null, id: LOOSE, lastModified: 3000, name: 'A chat left in the list' },
		{ archived: true, currNode: null, id: AWAY, lastModified: 2000, name: 'A chat filed away' },
		{
			archived: true,
			currNode: null,
			id: AWAY_PINNED,
			lastModified: 1000,
			name: 'A pinned chat filed away',
			pinned: true
		}
	];
}

/** The sidebar rows of one chat; a row mid-slide belongs to two sections at once. */
function rowsOf(convId: string): HTMLElement[] {
	return [
		...document.querySelectorAll<HTMLElement>(`[${UI_DATA_ATTRS.CONVERSATION_ROW}="${convId}"]`)
	];
}

/** Whether the sidebar shows that chat inside that section. */
function holds(sectionId: string, convId: string): boolean {
	const rows = rowsOf(convId);
	const [row] = rows;

	return rows.length === 1 && Boolean(row?.closest(`[data-sidebar-section="${sectionId}"]`));
}

/** The one row the sidebar shows for that chat. */
async function rowOf(convId: string): Promise<HTMLElement> {
	await expect.poll(() => rowsOf(convId).length).toBe(1);

	const [row] = rowsOf(convId);

	if (!row) throw new Error(`the sidebar shows no row for ${convId}`);

	return row;
}

/**
 * Open a row's "more actions" dropdown. Its trigger renders with the hover, and the pointer
 * never lands on a sidebar row in the tester's frame, so the hover is dispatched by hand -
 * as is the click, since a menu opened this way is not under the pointer.
 */
async function openRowDropdown(convId: string): Promise<void> {
	const row = await rowOf(convId);
	const trigger = () => row.querySelector<HTMLElement>('.actions button');

	row.dispatchEvent(new MouseEvent('mouseover', { bubbles: true }));

	await expect.poll(() => trigger()?.textContent?.trim()).toBe(TRIGGER_NAME);

	trigger()?.click();
}

/** The named action of the menu that is open. */
async function clickMenuItem(label: string): Promise<void> {
	const item = page.getByRole('menuitem', { name: label });

	await expect.element(item).toBeVisible();

	const element = item.element();

	if (!(element instanceof HTMLElement)) throw new Error(`${label} is not a menu item`);

	element.click();
}

describe('archived conversation in the sidebar', () => {
	beforeEach(async () => {
		await page.viewport(DESKTOP.width, DESKTOP.height);

		uiStore.isSidebarExpanded = true;
		conversationsStore.activeConversation = null;
		conversationsStore.conversations = conversations();
	});

	it('shows no row for the chats filed away, in any section', async () => {
		render(SidebarNavigationHarness);

		await expect.poll(() => holds(SIDEBAR_SECTION_IDS.RECENT, LOOSE)).toBe(true);

		// the filed-away chats rest out of the list entirely, pinned one included
		expect(rowsOf(AWAY)).toHaveLength(0);
		expect(rowsOf(AWAY_PINNED)).toHaveLength(0);

		// Pinned shows no filed-away chat, so with only those it is not a section at all
		const pinned = document.querySelector(`[data-sidebar-section="${SIDEBAR_SECTION_IDS.PINNED}"]`);

		expect(pinned).toBeNull();
	});

	it('files a chat away from its dropdown, out of every section', async () => {
		render(SidebarNavigationHarness);

		await expect.poll(() => holds(SIDEBAR_SECTION_IDS.RECENT, LOOSE)).toBe(true);

		await openRowDropdown(LOOSE);
		await clickMenuItem('Archive');

		// filing away asks first: the confirmation is what takes the chat out
		const confirm = page.getByRole('button', { name: 'Archive' });

		await expect.element(confirm).toBeVisible();

		const element = confirm.element();

		if (!(element instanceof HTMLElement)) throw new Error('Archive is not a button');

		element.click();

		await expect.poll(() => rowsOf(LOOSE)).toHaveLength(0);
		expect(conversationsStore.conversations.find((c) => c.id === LOOSE)?.archived).toBe(true);
	});

	it('leaves the chats filed away out of the selection', async () => {
		render(SidebarNavigationHarness);

		const row = await rowOf(LOOSE);

		row.dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true }));

		await clickMenuItem('Select');

		// the one chat the sidebar shows is the whole selection, so Select all has nothing to add
		await expect
			.element(page.getByRole('toolbar', { name: 'Bulk actions for selected conversations' }))
			.toHaveTextContent('1 / 1 selected');
		await expect.element(page.getByRole('checkbox', { name: 'Deselect all' })).toBeVisible();
	});

	it('offers the same action in the row context menu', async () => {
		render(SidebarNavigationHarness);

		const row = await rowOf(LOOSE);

		row.dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true }));

		await expect.element(page.getByRole('menuitem', { name: 'Archive' })).toBeVisible();
	});
});
