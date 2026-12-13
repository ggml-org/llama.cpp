import { mockLlamaServer } from '../../demo/fixtures/llama-server.ts';
import { expect, test } from '@playwright/test';

test('clicking the editor dismisses Tools and lets the user type', async ({ page }) => {
	await mockLlamaServer(page);
	await page.route('**/tools', (route) =>
		route.fulfill({
			json: [
				{
					definition: { function: { name: 'read_file', parameters: {} }, type: 'function' },
					display_name: 'Read file',
					permissions: { write: false },
					tool: 'read_file',
					type: 'server',
					uses_cwd: false
				}
			]
		})
	);
	await page.goto('/');

	const editor = page.getByRole('textbox');
	const tools = page.getByLabel('Tools', { exact: true });

	await page.getByRole('button', { name: /^Add files/ }).click();
	await page.getByRole('menuitem', { name: /^Tools/ }).click();
	await expect(tools).toBeVisible();

	await editor.click();
	await page.keyboard.type('hello');
	await expect(tools).toBeHidden();
	await expect(editor).toBeFocused();
	await expect(editor).toHaveText('hello');
});
