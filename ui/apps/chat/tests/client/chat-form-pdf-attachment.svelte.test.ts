// The PDF a chat form attaches: a model that receives the pages sees them previewed on the
// chip, and a model that receives only the text keeps the chip a plain file.

import { pdfWithPages } from './fixtures/pdf-file.ts';
import { SETTINGS_KEYS } from '#lib/constants/index.ts';
import { modelsStore } from '#lib/stores/models/index.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import { processFilesToChatUploaded } from '#lib/utils/browser-only.ts';
import { afterEach, expect, it, vi } from 'vitest';

/** Attach a PDF the way the chat form does, for a model that can or cannot see pages. */
async function attachPdf(
	pdf: File,
	{ pdfAsImage, vision }: { pdfAsImage: boolean; vision: boolean }
) {
	settingsStore.updateConfig(SETTINGS_KEYS.PDF_AS_IMAGE, pdfAsImage);
	vi.spyOn(modelsStore.props, 'modelSupportsVision').mockReturnValue(vision);

	const [uploaded] = await processFilesToChatUploaded([pdf], 'attached-model');

	return uploaded;
}

afterEach(() => {
	vi.restoreAllMocks();
	settingsStore.updateConfig(SETTINGS_KEYS.PDF_AS_IMAGE, false);
});

it('previews the first page of a PDF the model gets as images', async () => {
	const uploaded = await attachPdf(pdfWithPages(['Front page', 'Second page']), {
		pdfAsImage: true,
		vision: true
	});

	expect(uploaded.preview).toMatch(/^data:image\/png;base64,/);
	// what the label of the chip counts
	expect(uploaded.pdfPageCount).toBe(2);
	// the text stays: the preview still has something to show under Text
	expect(uploaded.textContent).toContain('Front page');
});

it('leaves a PDF the model gets as text without a page preview', async () => {
	const uploaded = await attachPdf(pdfWithPages(['Front page', 'Second page']), {
		pdfAsImage: false,
		vision: true
	});

	expect(uploaded.preview).toBeUndefined();
	expect(uploaded.pdfPageCount).toBeUndefined();
	expect(uploaded.textContent).toContain('Second page');
});

it('leaves a PDF a blind model gets as text without a page preview', async () => {
	const uploaded = await attachPdf(pdfWithPages(['Front page', 'Second page']), {
		pdfAsImage: true,
		vision: false
	});

	expect(uploaded.preview).toBeUndefined();
	expect(uploaded.pdfPageCount).toBeUndefined();
	expect(uploaded.textContent).toContain('Front page');
});
