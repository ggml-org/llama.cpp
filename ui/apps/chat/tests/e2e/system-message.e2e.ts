import { mockLlamaServer } from '../../demo/fixtures/llama-server.ts';
import { expect, test } from '@playwright/test';

test.use({ serviceWorkers: 'block' });

for (const { showSystemMessage, submit } of [
	{ showSystemMessage: true, submit: 'Enter' },
	{ showSystemMessage: false, submit: 'button' }
] as const) {
	test(`saves a system message in an existing chat (${submit}, visible: ${showSystemMessage})`, async ({
		baseURL,
		page
	}) => {
		test.setTimeout(45000);

		if (!baseURL) throw new Error('The test needs a local base URL');

		const origin = new URL(baseURL);

		if (!['localhost', '127.0.0.1', '[::1]'].includes(origin.hostname)) {
			throw new Error('The test needs a local base URL');
		}

		await page.route('**/*', (route) =>
			new URL(route.request().url()).origin === origin.origin ? route.continue() : route.abort()
		);
		await mockLlamaServer(page, { models: ['mock-model'], reply: 'Synthetic reply' });
		await page.addInitScript((show) => {
			if (!show && !localStorage.getItem('LlamaUi.config')) {
				localStorage.setItem('LlamaUi.config', JSON.stringify({ showSystemMessage: show }));
			}
		}, showSystemMessage);
		await page.goto('/');

		const input = page.getByRole('textbox', { name: 'Type a message...' });
		const prompt = 'Respond in concise numbered steps.';

		await input.fill('First user message');
		await input.press('Enter');
		await expect(page.getByRole('main')).toContainText('Synthetic reply');
		await input.fill('A regular draft');
		await page.getByRole('button', { name: /Add files.*prompts/ }).click();
		await page.getByRole('menuitem', { name: 'System Message' }).click();

		const systemInput = page.getByRole('textbox', { name: 'System message...' });

		await systemInput.fill(prompt);

		if (submit === 'Enter') await systemInput.press('Enter');
		else await page.getByRole('button', { exact: true, name: 'Send' }).click();

		await expect.soft(input).toHaveText('A regular draft');
		await expect.soft(page.getByRole('button', { name: 'Custom system message' })).toBeVisible();
		await expect.soft(page.getByRole('textbox', { name: 'Edit system message...' })).toHaveCount(0);
		await page.reload();
		await expect.soft(page.getByRole('button', { name: 'Custom system message' })).toBeVisible();

		const request = page.waitForRequest((request) =>
			new URL(request.url()).pathname.endsWith('/v1/chat/completions')
		);

		await input.fill('Next user message');
		await input.press('Enter');

		const body = (await request).postDataJSON() as {
			messages: { role: string; content: string }[];
		};

		expect(body.messages.filter((message) => message.role === 'system')).toEqual([
			{ content: prompt, role: 'system' }
		]);
	});
}
