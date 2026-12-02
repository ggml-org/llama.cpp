import { mockLlamaServer } from '../../demo/fixtures/llama-server.ts';
import { generateTrace } from '../../demo/fixtures/traces.ts';
import { importTraces } from '../../demo/helpers.ts';
import { expect, test } from '@playwright/test';
import { writeFileSync } from 'node:fs';

test('opens the clicked image and advances in conversation order', async ({ page }, testInfo) => {
	const file = testInfo.outputPath('gallery.jsonl');
	const trace = generateTrace('media-gallery')!;
	const { id } = JSON.parse(trace.slice(0, trace.indexOf('\n')));

	writeFileSync(file, trace);
	await mockLlamaServer(page);
	await page.goto('/');
	await importTraces(page, file);
	await page.goto(`/#/chat/${id}`);

	const dialog = page.getByRole('dialog');
	const names = ['red.svg', 'green.svg', 'blue.svg'];

	for (const [index, name] of names.entries()) {
		await page.getByRole('button', { name: `Preview ${name}` }).click();
		await expect(dialog.getByText(name, { exact: true })).toBeVisible();

		await dialog.getByRole('button', { name: 'Next' }).click();
		await expect(
			dialog.getByText(names[(index + 1) % names.length], { exact: true })
		).toBeVisible();

		await dialog.getByRole('button', { name: 'Close' }).click();
		await expect(dialog).toBeHidden();
	}
});
