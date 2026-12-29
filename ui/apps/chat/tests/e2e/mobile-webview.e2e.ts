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

test('the WebView composer combines model, effort and context only on mobile', async ({ page }) => {
	await mockLlamaServer(page, {
		modelProps: {
			default_generation_settings: { n_ctx: 32768 },
			modalities: { audio: true, vision: true }
		},
		models: ['ggml-org/Qwen3-Omni-30B-A3B-GGUF:Q4_K_M']
	});
	await page.goto('/');

	const effort = page.getByRole('button', { exact: true, name: 'Reasoning effort' });
	const picker = page.getByRole('button', { name: /Qwen3/ }).last();
	const send = page.getByRole('button', { exact: true, name: 'Send' });

	await expect(effort).toBeVisible();
	await expect(send).toBeDisabled();
	await page.evaluate(() => document.documentElement.setAttribute('data-mobile-webview', ''));
	await expect(effort).toHaveCount(0);
	await expect(send).toHaveCount(0);
	await expect(picker).toContainText('Medium');
	await picker.tap();

	const sheet = page.getByRole('dialog', { name: 'Select model' });

	await expect(sheet.getByText('Context', { exact: true })).toBeVisible();
	await expect(sheet.getByText(/remaining/)).toBeVisible();
	await sheet.getByRole('button', { name: /Reasoning effort/ }).tap();
	await sheet.getByRole('button', { name: /^Low/ }).tap();
	await expect(sheet.getByRole('button', { name: /Reasoning effort.*Low/ })).toBeVisible();
	await sheet.getByRole('button', { name: 'All models' }).tap();
	await expect(page.getByRole('dialog', { name: 'All models' })).toBeVisible();
	await page.getByRole('button', { exact: true, name: 'Back' }).tap();
	await sheet.getByRole('button', { exact: true, name: 'Close' }).tap();
	await expect(picker).toContainText('Low');
	await page.getByRole('textbox', { name: 'Type a message...' }).fill('Hello');
	await expect(send).toBeEnabled();
	await page.setViewportSize({ height: 640, width: 320 });
	await expect(send).toBeInViewport({ ratio: 1 });
	await expect(picker).toBeInViewport({ ratio: 1 });
	await page.setViewportSize({ height: 768, width: 1024 });
	await expect(effort).toBeVisible();
	await page.setViewportSize({ height: 844, width: 390 });
	await expect(effort).toHaveCount(0);
	await page.evaluate(() => document.documentElement.removeAttribute('data-mobile-webview'));
	await expect(effort).toHaveText('Low');
	await expect(picker).not.toContainText('Low');
});

test('the mobile picker keeps tool permission confirmation when server tools are on', async ({
	page
}) => {
	await mockLlamaServer(page);
	await page.route(/\/tools$/, (route) =>
		route.fulfill({
			json: [
				{
					definition: {
						function: { name: 'clock', parameters: { type: 'object' } },
						type: 'function'
					},
					display_name: 'Clock',
					permissions: { write: false },
					tool: 'clock',
					type: 'server',
					uses_cwd: false
				}
			]
		})
	);
	await page.goto('/');
	await page.evaluate(() => document.documentElement.setAttribute('data-mobile-webview', ''));
	await page.getByRole('button', { name: /gemma.*Medium/i }).tap();

	const sheet = page.getByRole('dialog', { name: 'Select model' });
	const mode = sheet.getByRole('button', { name: /Tool permissions/ });

	await expect(mode).toContainText('Auto');
	await mode.tap();
	await sheet.getByRole('button', { name: /^Always ask/ }).tap();
	await expect(mode).toContainText('Always ask');
	await sheet.getByRole('button', { name: /^Bypass permissions/ }).tap();

	const confirmation = page.getByRole('alertdialog');

	await confirmation.getByRole('button', { name: 'Confirm' }).tap();
	await expect(confirmation.getByRole('button', { name: 'Bypass permissions' })).toBeDisabled();
	await confirmation.getByRole('button', { name: 'Cancel' }).tap();
	await expect(mode).toContainText('Always ask');
});
