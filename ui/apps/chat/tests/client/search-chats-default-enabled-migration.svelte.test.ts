// search_chats is enabled by default: tool policy is a deny-list, so the key an earlier migration added to the global defaults and to every conversation is taken out again

import {
	DISABLED_TOOL_KEYS_LOCALSTORAGE_KEY,
	SEARCH_CHATS_TOOL_KEY
} from '#lib/constants/index.ts';
import { DatabaseService } from '#lib/services/database.service.ts';
import { MigrationService } from '#lib/services/migration.service.ts';
import type { ExportedConversation } from '#lib/types/database.js';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

const MIGRATION_ID = 'search-chats-default-enabled-v1';
const RETIRED_MIGRATION_ID = 'search-chats-default-disabled-v1';

async function runMigration() {
	await MigrationService.getMigrations()
		.find((m) => m.id === MIGRATION_ID)
		?.run();
}

const conversation = (id: string, disabledTools?: string[]) =>
	({
		conv: { currNode: null, disabledTools, id, lastModified: 0, name: id },
		messages: []
	}) as unknown as ExportedConversation;

function storedDefaults(): unknown {
	return JSON.parse(localStorage.getItem(DISABLED_TOOL_KEYS_LOCALSTORAGE_KEY) ?? 'null');
}

describe('search_chats default-enabled migration', () => {
	beforeEach(() => {
		localStorage.removeItem(DISABLED_TOOL_KEYS_LOCALSTORAGE_KEY);
	});

	afterEach(async () => {
		const conversations = await DatabaseService.getAllConversations();

		await DatabaseService.bulkDeleteConversations(conversations.map((c) => c.id));
		localStorage.removeItem(DISABLED_TOOL_KEYS_LOCALSTORAGE_KEY);
	});

	it('is registered, and the migration that disabled the tool no longer is', () => {
		const ids = MigrationService.getMigrations().map((m) => m.id);

		expect(ids).toContain(MIGRATION_ID);
		expect(ids).not.toContain(RETIRED_MIGRATION_ID);
	});

	it('takes the tool out of the global defaults, keeping the other entries', async () => {
		localStorage.setItem(
			DISABLED_TOOL_KEYS_LOCALSTORAGE_KEY,
			JSON.stringify(['server:exec_shell_command', SEARCH_CHATS_TOOL_KEY])
		);
		await runMigration();
		expect(storedDefaults()).toEqual(['server:exec_shell_command']);
	});

	it('leaves a fresh install without defaults, so nothing is disabled', async () => {
		await runMigration();
		expect(storedDefaults()).toBeNull();
	});

	it('enables the tool in every existing conversation, keeping the rest of each policy', async () => {
		await DatabaseService.importConversations([
			conversation('no-policy'),
			conversation('other-policy', ['browser:run_javascript']),
			conversation('with-others', ['browser:run_javascript', SEARCH_CHATS_TOOL_KEY]),
			conversation('only-search-chats', [SEARCH_CHATS_TOOL_KEY])
		]);
		await runMigration();

		expect((await DatabaseService.getConversation('no-policy'))?.disabledTools).toBeUndefined();
		expect((await DatabaseService.getConversation('other-policy'))?.disabledTools).toEqual([
			'browser:run_javascript'
		]);
		expect((await DatabaseService.getConversation('with-others'))?.disabledTools).toEqual([
			'browser:run_javascript'
		]);
		expect(
			(await DatabaseService.getConversation('only-search-chats'))?.disabledTools
		).toBeUndefined();
	});

	it('keeps the tool policy of the source chat on fork', async () => {
		await DatabaseService.importConversations([
			{
				conv: {
					currNode: 'm1',
					disabledTools: [SEARCH_CHATS_TOOL_KEY],
					id: 'source',
					lastModified: 0,
					name: 'source'
				},
				messages: [
					{
						children: [],
						content: 'hi',
						convId: 'source',
						id: 'm1',
						parent: null,
						role: 'user',
						timestamp: 0,
						type: 'text'
					}
				]
			} as unknown as ExportedConversation
		]);

		const fork = await DatabaseService.forkConversation('source', 'm1', {
			includeAttachments: false,
			name: 'fork'
		});

		expect(fork.disabledTools).toEqual([SEARCH_CHATS_TOOL_KEY]);
	});
});
