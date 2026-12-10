// MCP server icons load straight from their host: the UI is served with COEP
// credentialless, which lets a cross-origin image in without the host's consent.

import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import { beforeEach, describe, expect, it } from 'vitest';

// the favicon fallback resolves to the root domain of the server url
const FAVICON = 'https://example.com/favicon.ico';

describe('mcp server icon urls', () => {
	beforeEach(() => {
		settingsStore.updateConfig('mcpServers', '[]');
	});

	it('loads the favicon fallback from its own host, not through a proxy', () => {
		const server = mcpStore.addServer({ enabled: false, url: 'https://mcp.example.com/mcp' });

		expect(mcpStore.getServerFavicon(server.id)).toBe(FAVICON);
	});
});
