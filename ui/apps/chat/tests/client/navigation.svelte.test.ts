// Guards the installed app's single history entry: goto replaces the current entry when the app
// runs standalone and pushes in a browser tab, a caller's own `replace` still decides, and the
// <body> attribute SvelteKit reads for links follows the same mode.

import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$app/navigation', () => ({ goto: vi.fn() }));

import { REPLACE_HISTORY_LINK_ATTRIBUTE } from '#lib/constants/index.ts';
import { deviceStore } from '#lib/stores/device.svelte.ts';
import { goto, syncLinkHistoryMode } from '#lib/utils/navigation.ts';
import { goto as kitGoto } from '$app/navigation';

const kitGotoMock = vi.mocked(kitGoto);
const initialStandalone = deviceStore.isStandalone;

afterEach(() => {
	deviceStore.isStandalone = initialStandalone;
	document.body.removeAttribute(REPLACE_HISTORY_LINK_ATTRIBUTE);
	kitGotoMock.mockClear();
});

describe('goto', () => {
	it('replaces the current entry in an installed app', async () => {
		deviceStore.isStandalone = true;
		await goto('#/chat/a');

		expect(kitGotoMock).toHaveBeenLastCalledWith('#/chat/a', { replace: true });
	});

	it('adds an entry in a browser tab', async () => {
		deviceStore.isStandalone = false;
		await goto('#/chat/a');

		expect(kitGotoMock).toHaveBeenLastCalledWith('#/chat/a', { replace: false });
	});

	it("keeps the caller's own replace and other options", async () => {
		deviceStore.isStandalone = true;
		await goto('#/chat/a', { replace: false, reset: true });

		expect(kitGotoMock).toHaveBeenLastCalledWith('#/chat/a', { replace: false, reset: true });
	});

	it('keeps the installed-app default when replace is passed as undefined', async () => {
		deviceStore.isStandalone = true;
		await goto('#/chat/a', { replace: undefined });

		expect(kitGotoMock).toHaveBeenLastCalledWith('#/chat/a', { replace: true });
	});
});

describe('syncLinkHistoryMode', () => {
	it('sets the link option on <body> in an installed app and removes it in a browser tab', () => {
		deviceStore.isStandalone = true;
		syncLinkHistoryMode();

		expect(document.body.hasAttribute(REPLACE_HISTORY_LINK_ATTRIBUTE)).toBe(true);

		deviceStore.isStandalone = false;
		syncLinkHistoryMode();

		expect(document.body.hasAttribute(REPLACE_HISTORY_LINK_ATTRIBUTE)).toBe(false);
	});
});
