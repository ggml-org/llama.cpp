// The sidebar's action rows are the third of three nested surfaces: the page, the sidebar on it
// and a row inset in the sidebar. This holds the rule app.css states for them, on what the browser
// actually renders: a row's corners are concentric with the sidebar's, its radius being the
// sidebar's less the padding between their edges - so the rows read as the panel turned under.
import '../../src/app.css';
import { activateMcp } from '../helpers/mcp';
import SidebarNavigationActions from '#lib/components/app/navigation/SidebarNavigation/SidebarNavigationActions.svelte';
import {
	MODELS_MANAGER_ENABLED,
	SETTINGS_KEYS,
	SIDEBAR_ACTIONS_ITEMS
} from '#lib/constants/index.ts';
import { settingsStore } from '#lib/stores/index.ts';
import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import { page } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

// the strip's px-2: the distance between a row's edge and the sidebar's, which the radius gives up
const ROW_INSET_PX = 8;

function px(value: string): number {
	return parseFloat(value);
}

/** The pixels the browser makes of a CSS length: a token, a rem, a calc() of either. */
function resolvePx(value: string): number {
	const probe = document.createElement('div');

	probe.style.position = 'absolute';
	probe.style.width = value;
	document.body.append(probe);
	const width = probe.getBoundingClientRect().width;

	probe.remove();

	return width;
}

async function renderActions() {
	const screen = render(SidebarNavigationActions, { class: 'px-2' });
	const rows = () => [...screen.container.querySelectorAll<HTMLElement>('[data-slot="button"]')];

	await vi.waitFor(() =>
		expect(rows()).toHaveLength(SIDEBAR_ACTIONS_ITEMS.length - (MODELS_MANAGER_ENABLED ? 0 : 1))
	);

	return { rows: rows(), strip: screen.container.firstElementChild as HTMLElement };
}

describe('nested surfaces', () => {
	// the MCP row shows while MCP's tools are offered, so every action row is measured
	beforeAll(activateMcp);

	beforeEach(async () => {
		await page.viewport(1280, 900);

		// Models wait behind their setting: show them, so every action row is measured
		settingsStore.updateConfig(SETTINGS_KEYS.SHOW_MODELS_MANAGER, true);
		// MCP is off by default: turn it on, so its row is measured too
		settingsStore.updateConfig(SETTINGS_KEYS.ENABLE_MCP, true);
	});

	it('round the action rows from the sidebar radius their tokens state', async () => {
		const { rows } = await renderActions();
		const root = getComputedStyle(document.documentElement);
		const sidebarRadius = resolvePx(root.getPropertyValue('--surface-sidebar-radius'));

		// the tokens resolve, so a row is not left square
		expect(sidebarRadius).toBeGreaterThan(0);
		expect(root.getPropertyValue('--surface-row-radius').trim()).not.toBe('');

		for (const row of rows) {
			const radius = px(getComputedStyle(row).borderTopLeftRadius);

			expect(radius, row.textContent ?? '').toBeCloseTo(sidebarRadius - ROW_INSET_PX, 1);
		}
	});

	it('inset each action row by the padding its radius accounts for', async () => {
		const { rows, strip } = await renderActions();
		const style = getComputedStyle(strip);
		const box = strip.getBoundingClientRect();
		const inner = box.left + px(style.borderLeftWidth) + px(style.paddingLeft);

		for (const row of rows) {
			expect(row.getBoundingClientRect().left, row.textContent ?? '').toBeCloseTo(inner, 0);
		}
	});
});
