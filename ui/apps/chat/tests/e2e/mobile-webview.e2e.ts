import { mockLlamaServer } from '../../demo/fixtures/llama-server.ts';
import { expect, test } from '@playwright/test';

test.use({ hasTouch: true, isMobile: true, viewport: { height: 844, width: 390 } });

test('a mobile WebView opts into edge-to-edge controls', async ({ page }) => {
	await mockLlamaServer(page);
	await page.goto('/');

	const menu = page.getByRole('button', { name: 'Expand navigation' }).last();
	const form = page.locator('.chat-screen > .sidebar-reveal-pin-bottom');

	await expect(menu).toHaveCSS('width', '40px');
	await expect(form).toHaveCSS('left', '8px');

	await page.evaluate(() => {
		const root = document.documentElement;

		root.style.setProperty('--safe-area-top', '48px');
		root.setAttribute('data-mobile-webview', '');
	});

	await expect(menu).toHaveCSS('top', '48px');
	await expect(menu).toHaveCSS('width', '44px');
	await expect(form).toHaveCSS('left', '16px');
	await expect(form).toHaveCSS('bottom', '24px');
	await menu.tap();

	const search = page.getByRole('button', { exact: true, name: 'Search' });
	const newChat = page.getByRole('button', { exact: true, name: 'New chat' });
	const settings = page.getByRole('button', { exact: true, name: 'Settings' });

	await expect(search).toHaveCSS('height', '44px');
	await expect(newChat).toHaveCSS('width', '48px');
	await expect(settings).toHaveCSS('width', '48px');
	await newChat.tap();
	await expect(menu).toBeVisible();

	await page.getByRole('button', { name: 'Expand editor' }).tap();
	await expect(form).toHaveCSS('bottom', '0px');
	await expect(form).toHaveCSS('left', '0px');
	await page.getByRole('button', { name: 'Collapse editor' }).tap();
	await expect(form).toHaveCSS('bottom', '24px');

	await page.evaluate(() => document.documentElement.removeAttribute('data-mobile-webview'));
	await expect(menu).toHaveCSS('width', '40px');
	await expect(form).toHaveCSS('left', '8px');
});
