// Archiving files a conversation away with its fork family, out of the Pinned, group
// and Ungrouped sections, and keeps its pin and group so a restore puts
// it back where it was. A chat given a home elsewhere instead - pinned, or moved into a
// group - comes back on its own, so such an action on a filed-away chat never reads as
// doing nothing.

import { beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('#lib/services/database.service.ts', () => ({
	DatabaseService: {
		bulkSetConversationsArchived: vi.fn(),
		bulkToggleConversationPins: vi.fn(),
		setConversationsGroup: vi.fn(),
		toggleConversationPin: vi.fn()
	}
}));

import { DatabaseService } from '#lib/services/database.service.ts';
import { conversationsStore } from '#lib/stores/conversations/index.svelte.ts';
import type { DatabaseConversation } from '#lib/types/database.js';

const bulkSetConversationsArchivedMock = vi.mocked(DatabaseService.bulkSetConversationsArchived);
const bulkToggleConversationPinsMock = vi.mocked(DatabaseService.bulkToggleConversationPins);
const setConversationsGroupMock = vi.mocked(DatabaseService.setConversationsGroup);
const toggleConversationPinMock = vi.mocked(DatabaseService.toggleConversationPin);

function makeConversation(overrides: Partial<DatabaseConversation> = {}): DatabaseConversation {
	return {
		currNode: null,
		id: 'conv-1',
		lastModified: 1000,
		name: 'conversation',
		...overrides
	};
}

/** One row in the list, and the same object as the active conversation. */
function showConversation(overrides: Partial<DatabaseConversation> = {}) {
	const conversation = makeConversation(overrides);

	conversationsStore.conversations = [conversation];
	conversationsStore.activeConversation = conversation;

	return conversation;
}

beforeEach(() => {
	bulkSetConversationsArchivedMock.mockReset();
	bulkSetConversationsArchivedMock.mockResolvedValue(undefined);

	bulkToggleConversationPinsMock.mockReset();
	bulkToggleConversationPinsMock.mockResolvedValue(new Map());

	setConversationsGroupMock.mockReset();
	setConversationsGroupMock.mockResolvedValue(undefined);

	toggleConversationPinMock.mockReset();
	toggleConversationPinMock.mockResolvedValue(false);

	conversationsStore.conversations = [];
	conversationsStore.activeConversation = null;
});

describe('setConversationArchived', () => {
	it('writes the flag through and mirrors it into the row', async () => {
		showConversation();

		await conversationsStore.setConversationArchived('conv-1', true);

		expect(bulkSetConversationsArchivedMock).toHaveBeenCalledWith(['conv-1'], true);
		expect(conversationsStore.conversations[0]?.archived).toBe(true);
	});

	it('mirrors the flag into the active conversation as well', async () => {
		showConversation();

		await conversationsStore.setConversationArchived('conv-1', true);

		expect(conversationsStore.activeConversation?.archived).toBe(true);
	});

	it('brings the chat back with false', async () => {
		showConversation({ archived: true });

		await conversationsStore.setConversationArchived('conv-1', false);

		expect(bulkSetConversationsArchivedMock).toHaveBeenCalledWith(['conv-1'], false);
		expect(conversationsStore.conversations[0]?.archived).toBe(false);
	});

	it('files the whole fork family away together', async () => {
		conversationsStore.conversations = [
			makeConversation(),
			makeConversation({ forkedFromConversationId: 'conv-1', id: 'conv-2' })
		];

		await conversationsStore.setConversationArchived('conv-2', true);

		expect(bulkSetConversationsArchivedMock).toHaveBeenCalledWith(['conv-1', 'conv-2'], true);
		expect(conversationsStore.conversations.every((c) => c.archived)).toBe(true);
	});

	it('keeps the row as it is when the write fails', async () => {
		showConversation();
		bulkSetConversationsArchivedMock.mockRejectedValue(new Error('IndexedDB is closed'));

		await conversationsStore.setConversationArchived('conv-1', true);

		expect(conversationsStore.conversations[0]?.archived).toBeUndefined();
	});
});

describe('bulkSetConversationsArchived', () => {
	it('writes the flag through for the whole selection and mirrors it into the rows', async () => {
		const first = makeConversation({ id: 'conv-1' });
		const second = makeConversation({ archived: true, id: 'conv-2' });

		conversationsStore.conversations = [first, second];
		conversationsStore.activeConversation = first;

		await conversationsStore.bulkSetConversationsArchived(['conv-1', 'conv-2'], true);

		expect(bulkSetConversationsArchivedMock).toHaveBeenCalledWith(['conv-1', 'conv-2'], true);
		expect(first.archived).toBe(true);
		expect(second.archived).toBe(true);
		expect(conversationsStore.activeConversation?.archived).toBe(true);
	});

	it('brings the selection back with false', async () => {
		showConversation({ archived: true });

		await conversationsStore.bulkSetConversationsArchived(['conv-1'], false);

		expect(bulkSetConversationsArchivedMock).toHaveBeenCalledWith(['conv-1'], false);
		expect(conversationsStore.conversations[0]?.archived).toBe(false);
	});

	it('does nothing for an empty selection', async () => {
		showConversation();

		await conversationsStore.bulkSetConversationsArchived([], true);

		expect(bulkSetConversationsArchivedMock).not.toHaveBeenCalled();
		expect(conversationsStore.conversations[0]?.archived).toBeUndefined();
	});

	it('keeps the rows as they are when the write fails', async () => {
		showConversation();
		bulkSetConversationsArchivedMock.mockRejectedValue(new Error('IndexedDB is closed'));

		await conversationsStore.bulkSetConversationsArchived(['conv-1'], true);

		expect(conversationsStore.conversations[0]?.archived).toBeUndefined();
	});
});

describe('a filed-away chat given a home elsewhere', () => {
	it('comes back when it is pinned, which files it under Pinned', async () => {
		showConversation({ archived: true });
		toggleConversationPinMock.mockResolvedValue(true);

		await conversationsStore.toggleConversationPin('conv-1');

		expect(bulkSetConversationsArchivedMock).toHaveBeenCalledWith(['conv-1'], false);
		expect(conversationsStore.conversations[0]?.archived).toBe(false);
		expect(conversationsStore.conversations[0]?.pinned).toBe(true);
	});

	it('stays filed away when its pin is taken off it', async () => {
		showConversation({ archived: true, pinned: true });
		toggleConversationPinMock.mockResolvedValue(false);

		await conversationsStore.toggleConversationPin('conv-1');

		expect(bulkSetConversationsArchivedMock).not.toHaveBeenCalled();
		expect(conversationsStore.conversations[0]?.archived).toBe(true);
	});

	it('comes back when a selection pins it too', async () => {
		showConversation({ archived: true });
		bulkToggleConversationPinsMock.mockResolvedValue(new Map([['conv-1', true]]));

		await conversationsStore.bulkToggleConversationPin(['conv-1']);

		expect(conversationsStore.conversations[0]?.archived).toBe(false);
		expect(conversationsStore.conversations[0]?.pinned).toBe(true);
		expect(conversationsStore.activeConversation?.archived).toBe(false);
	});

	it('comes back when it joins a group, which shows no archived chat either', async () => {
		showConversation({ archived: true });

		await conversationsStore.setConversationGroup('conv-1', 'group-1');

		expect(setConversationsGroupMock).toHaveBeenCalledWith(['conv-1'], 'group-1');
		expect(conversationsStore.conversations[0]?.archived).toBe(false);
	});

	it('stays filed away when it only leaves its group', async () => {
		showConversation({ archived: true, groupId: 'group-1' });

		await conversationsStore.setConversationGroup('conv-1', null);

		expect(conversationsStore.conversations[0]?.archived).toBe(true);
		expect(conversationsStore.conversations[0]?.groupId).toBeUndefined();
	});
});
