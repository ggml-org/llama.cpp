/**
 * A PDF that shows one line of `texts` per page, with a correct cross-reference table so
 * pdf.js reads it without repairing it.
 */
export function pdfWithPages(texts: string[]): File {
	// 1 is the catalog and 2 the page tree; every page is then its own object plus its content
	const pageObjects = texts.map((_, index) => 3 + index * 2);
	const fontObject = 3 + texts.length * 2;
	const objects = [
		'<< /Type /Catalog /Pages 2 0 R >>',
		`<< /Type /Pages /Kids [${pageObjects.map((object) => `${object} 0 R`).join(' ')}] /Count ${texts.length} >>`
	];

	texts.forEach((text, index) => {
		// each page's line sits lower than the one before it, so the pages are not the same picture
		const stream = `BT /F1 24 Tf 72 ${720 - index * 120} Td (${text}) Tj ET`;

		objects.push(
			`<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents ${pageObjects[index] + 1} 0 R /Resources << /Font << /F1 ${fontObject} 0 R >> >> >>`,
			`<< /Length ${stream.length} >>\nstream\n${stream}\nendstream`
		);
	});

	objects.push('<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>');

	let body = '%PDF-1.4\n';

	const offsets: number[] = [];

	objects.forEach((object, i) => {
		offsets.push(body.length);
		body += `${i + 1} 0 obj\n${object}\nendobj\n`;
	});

	const xref = body.length;
	const entries = offsets.map((offset) => `${String(offset).padStart(10, '0')} 00000 n \n`);

	body += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n${entries.join('')}`;
	body += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`;

	return new File([body], 'hello.pdf', { type: 'application/pdf' });
}

/** A one-page PDF that shows `text`. */
export function pdfWithText(text: string): File {
	return pdfWithPages([text]);
}
