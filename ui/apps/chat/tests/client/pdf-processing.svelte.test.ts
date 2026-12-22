// pdf.js loads on first use, with its worker as a file of its own: extracting a PDF's text
// and drawing its pages go through that load.
import { pdfWithPages, pdfWithText } from './fixtures/pdf-file.ts';
import {
	convertPdfToImage,
	convertPdfToText,
	convertPdfToTextAndThumbnail
} from '#lib/utils/pdf-processing.ts';
import { describe, expect, it } from 'vitest';

function imageDimensions(dataUrl: string): Promise<{ width: number; height: number }> {
	return new Promise((resolve, reject) => {
		const img = new Image();

		img.onload = () => resolve({ height: img.naturalHeight, width: img.naturalWidth });
		img.onerror = () => reject(new Error('Failed to decode the rendered PNG'));
		img.src = dataUrl;
	});
}

describe('pdf-processing', () => {
	it('extracts the text of a PDF', async () => {
		const text = await convertPdfToText(pdfWithText('Hello from a PDF'));

		expect(text).toContain('Hello from a PDF');
	});

	it('draws each page of a PDF as a PNG', async () => {
		const pages = await convertPdfToImage(pdfWithText('Page one'));

		expect(pages).toHaveLength(1);
		expect(pages[0]).toMatch(/^data:image\/png;base64,/);
	});

	it('renders pages at the requested DPI', async () => {
		const onePage = pdfWithText('Page one');
		const atDefault = await convertPdfToImage(onePage);
		const at216 = await convertPdfToImage(onePage, 216);
		const at72 = await convertPdfToImage(onePage, 72);

		expect(atDefault[0]).toMatch(/^data:image\/png;base64,/);

		const defaultSize = await imageDimensions(atDefault[0]);
		const highSize = await imageDimensions(at216[0]);
		const lowSize = await imageDimensions(at72[0]);

		// the fixture page is 612 x 792 PDF points, so 72 DPI is 1:1
		expect(lowSize.width).toBe(612);
		expect(lowSize.height).toBe(792);
		// 216 DPI is 2x the scale the default (108) renders at
		expect(highSize.width).toBeCloseTo(defaultSize.width * 2, 0);
		expect(highSize.height).toBeCloseTo(defaultSize.height * 2, 0);
	});

	it("reads a PDF's text and its first page from one pass", async () => {
		const { pageCount, textContent, thumbnail } = await convertPdfToTextAndThumbnail(
			pdfWithPages(['Front page', 'Second page'])
		);

		expect(pageCount).toBe(2);
		expect(textContent).toContain('Front page');
		expect(textContent).toContain('Second page');
		expect(thumbnail).toMatch(/^data:image\/png;base64,/);
	});

	it('draws a thumbnail at the page scale, not at the DPI pages are sent as', async () => {
		const asThumbnail = await convertPdfToTextAndThumbnail(pdfWithText('Page one'));
		const asPages = await convertPdfToImage(pdfWithText('Page one'));
		const thumbnailSize = await imageDimensions(asThumbnail.thumbnail ?? '');
		const pageSize = await imageDimensions(asPages[0]);

		// the fixture page is 612 x 792 points: a thumbnail renders it 1:1, the send DPI larger
		expect(thumbnailSize.width).toBe(612);
		expect(thumbnailSize.height).toBe(792);
		expect(pageSize.width).toBeGreaterThan(thumbnailSize.width);
	});

	it('draws a thumbnail at a requested DPI', async () => {
		const { thumbnail } = await convertPdfToTextAndThumbnail(pdfWithText('Page one'), 216);
		const size = await imageDimensions(thumbnail ?? '');

		expect(size.width).toBe(1836);
	});

	it('clamps an out-of-range DPI instead of rendering it', async () => {
		const pages = await convertPdfToImage(pdfWithText('Page one'), 10);
		const size = await imageDimensions(pages[0]);

		// 10 DPI clamps to 72, the 1:1 scale
		expect(size.width).toBe(612);
	});
});
