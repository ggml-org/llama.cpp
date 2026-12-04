import { mockLlamaServer } from '../../demo/fixtures/llama-server.ts';
import { expect, test } from '@playwright/test';

test('the assistant edits its own system prompt', async ({ page }) => {
	await mockLlamaServer(page, {
		reply: 'Alles klar! Ich antworte ab jetzt auf Deutsch.',
		toolCalls: [
			{
				arguments: { action: 'append', content: 'Answer in German from now on.' },
				name: 'edit_system_prompt'
			}
		]
	});

	await page.goto('/');
	await page.getByRole('textbox', { name: 'Type a message...' }).fill('From now on, answer in German.');
	await page.keyboard.press('Enter');

	// the tool runs in the browser, once its use is allowed
	await page.getByRole('button', { exact: true, name: 'Allow once' }).click();

	await expect(page.getByRole('main')).toContainText(
		'Alles klar! Ich antworte ab jetzt auf Deutsch.'
	);

	// the prompt the tool wrote shows in the chat form and in its dialog
	const chip = page.getByRole('button', { name: 'Custom system message' });

	await expect(chip).toBeVisible();
	await chip.click();

	await expect(
		page.getByRole('alertdialog').getByRole('textbox', { name: 'System message' })
	).toHaveValue('Answer in German from now on.');
});
