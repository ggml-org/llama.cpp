// The sources import each other through #lib, which package.json maps to src/lib. The package ships
// dist only, so every #lib import in dist becomes a relative path here, after svelte-package.

import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';

const DIST = fileURLToPath(new URL('../dist', import.meta.url));
const REWRITTEN_FILE = /\.(?:js|svelte|d\.ts)$/;
const LIB_IMPORT = /(['"])#lib\/([^'"]+)\1/g;

let rewritten = 0;

for (const entry of readdirSync(DIST, { recursive: true, withFileTypes: true })) {
	if (!entry.isFile() || !REWRITTEN_FILE.test(entry.name)) continue;

	const file = join(entry.parentPath, entry.name);
	const source = readFileSync(file, 'utf8');
	const result = source.replace(LIB_IMPORT, (_match, quote, path) => {
		const target = relative(dirname(file), join(DIST, path)).replaceAll('\\', '/');

		return `${quote}${target.startsWith('.') ? target : `./${target}`}${quote}`;
	});

	if (result === source) continue;

	writeFileSync(file, result);
	rewritten++;
}

console.log(`#lib imports rewritten in ${rewritten} files of dist`);
