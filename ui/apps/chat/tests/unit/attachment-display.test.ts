// The order getAttachmentDisplayItems returns: the order the attachments were added in, as the
// attachment lists show them.

import { AttachmentType } from '#lib/enums/index.ts';
import type { DatabaseMessageExtra } from '#lib/types/database.js';
import { getAttachmentDisplayItems } from '#lib/utils/attachment-display.ts';
import { describe, expect, it } from 'vitest';

const attachments = ['first.png', 'second.png'].map(
	(name): DatabaseMessageExtra => ({
		base64Url: `data:image/png;base64,${name}`,
		name,
		type: AttachmentType.IMAGE
	})
);

describe('getAttachmentDisplayItems', () => {
	it('keeps the order they were added in', () => {
		const names = getAttachmentDisplayItems({ attachments }).map((item) => item.name);

		expect(names).toEqual(['first.png', 'second.png']);
	});
});
