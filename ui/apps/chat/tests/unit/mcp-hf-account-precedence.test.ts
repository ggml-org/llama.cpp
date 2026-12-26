// The Hub's MCP server takes the Hugging Face account's token only while that helps: its own
// sign-in wins, and a token it cannot use never stands in the way of that sign-in.

import type { MCPConnection } from '@ggml-org/llama-mcp';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('#lib/extensions/mcp/client.ts', async (importOriginal) => ({
	...(await importOriginal<typeof import('#lib/extensions/mcp/client.ts')>()),
	MCPService: {
		connect: vi.fn(),
		disconnect: vi.fn(async () => {}),
		supportsResources: () => false
	}
}));

import { MCPService } from '#lib/extensions/mcp/client.ts';
import { HealthCheckStatus } from '#lib/extensions/mcp/enums.ts';
import { mcpOAuthFlow } from '#lib/extensions/mcp/oauth/flow.svelte.ts';
import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
import { huggingFace } from '#lib/stores/index.ts';

const connectMock = vi.mocked(MCPService.connect);
const HUB = { enabled: true, id: 'hub', url: 'https://huggingface.co/mcp' };
const CONNECTION = { serverName: 'hub', tools: [] } as unknown as MCPConnection;

let accountToken: string;
let isGranted: boolean;
let isSignedIn: boolean;

const authorizationOf = (server: typeof HUB & { headers?: string }) =>
	mcpStore.buildServerConfig(server)?.headers?.Authorization;

describe("the Hugging Face account's token on the Hub's MCP server", () => {
	beforeEach(() => {
		accountToken = 'hf_account';
		isGranted = true;
		isSignedIn = false;
		vi.spyOn(huggingFace, 'accessToken', 'get').mockImplementation(() => accountToken);
		vi.spyOn(huggingFace, 'freshToken').mockImplementation(async () => accountToken);
		vi.spyOn(huggingFace, 'grants').mockImplementation(() => isGranted);
		vi.spyOn(mcpOAuthFlow, 'isSignedIn').mockImplementation(() => isSignedIn);
		connectMock.mockReset();
	});

	afterEach(() => {
		mcpStore.clearHealthCheck(HUB.id);
		vi.restoreAllMocks();
	});

	it('is sent while the server has no sign-in of its own', () => {
		expect(authorizationOf(HUB)).toBe('Bearer hf_account');
	});

	it("gives way to the server's own sign-in", () => {
		isSignedIn = true;

		expect(authorizationOf(HUB)).toBeUndefined();
	});

	it('is not sent without the scope the server needs', () => {
		isGranted = false;

		expect(authorizationOf(HUB)).toBeUndefined();
	});

	it('is dropped once refused, and the server is connected without it', async () => {
		accountToken = 'hf_refused';
		connectMock.mockImplementation(async (_name, config) => {
			if (config.headers?.Authorization) throw new Error('HTTP 401: Unauthorized');

			return CONNECTION;
		});

		// both at once, as at startup: neither is left with the refusal
		const other = { ...HUB, id: 'hub-login', url: `${HUB.url}?login` };

		await Promise.all([mcpStore.runHealthCheck(HUB), mcpStore.runHealthCheck(other)]);

		expect(connectMock).toHaveBeenCalledTimes(4);
		expect(mcpStore.getHealthCheckState(HUB.id).status).toBe(HealthCheckStatus.SUCCESS);
		expect(mcpStore.getHealthCheckState(other.id).status).toBe(HealthCheckStatus.SUCCESS);
		expect(authorizationOf(HUB)).toBeUndefined();

		// the token of a new sign-in is sent again
		accountToken = 'hf_new';
		expect(authorizationOf(HUB)).toBe('Bearer hf_new');
		mcpStore.clearHealthCheck(other.id);
	});

	it("leaves a refusal of the server's own token alone", async () => {
		const own = { ...HUB, headers: '{"Authorization":"Bearer hf_account"}' };

		connectMock.mockRejectedValue(new Error('HTTP 401: Unauthorized'));
		await mcpStore.runHealthCheck(own);

		expect(connectMock).toHaveBeenCalledOnce();
		expect(mcpStore.getHealthCheckState(HUB.id).status).toBe(HealthCheckStatus.ERROR);
	});
});
