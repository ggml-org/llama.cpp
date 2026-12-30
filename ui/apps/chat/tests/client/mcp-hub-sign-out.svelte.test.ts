import { DialogConversationShare } from '#lib/components/app/dialogs/index.ts';
import McpServerCardSignIn from '#lib/extensions/mcp/components/McpServerCard/McpServerCardSignIn.svelte';
import { mcpOAuthFlow } from '#lib/extensions/mcp/oauth/flow.svelte.ts';
import { startSignIn } from '#lib/extensions/mcp/sign-in.ts';
import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
import { huggingFace, uiStore } from '#lib/stores/index.ts';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';

const HUB = { enabled: true, id: 'hub', url: 'https://huggingface.co/mcp' };
const HUB_LOGIN = { enabled: true, id: 'hub-login', url: `${HUB.url}?login` };
const OTHER = { enabled: true, id: 'other', url: 'https://mcp.example.com/mcp' };

describe('signing out of an MCP server or of Hugging Face', () => {
	let stop: () => void;

	beforeEach(() => {
		vi.spyOn(mcpStore, 'getServers').mockReturnValue([HUB, HUB_LOGIN, OTHER]);
		vi.spyOn(mcpStore, 'isFeatureEnabled', 'get').mockReturnValue(true);
		vi.spyOn(mcpStore, 'disconnectServer').mockResolvedValue();
		vi.spyOn(mcpStore, 'runHealthCheck').mockResolvedValue();
		vi.spyOn(mcpOAuthFlow, 'signOut').mockResolvedValue();
		vi.spyOn(huggingFace, 'signOut');
		stop = startSignIn();
	});

	afterEach(() => {
		stop();
		uiStore.conversationShare = null;
		huggingFace.user = null;
		vi.restoreAllMocks();
	});

	const signedOut = () => vi.mocked(mcpOAuthFlow.signOut).mock.calls.map(([server]) => server.id);
	const reconnected = () =>
		vi.mocked(mcpStore.runHealthCheck).mock.calls.map(([server]) => server.id);

	async function signOutInShareDialog() {
		// the dialog lists the account's datasets once it opens
		vi.spyOn(huggingFace, 'loadDatasets').mockResolvedValue();
		huggingFace.user = { name: 'me' };
		uiStore.conversationShare = { conversationId: 'conversation' };

		const screen = await render(DialogConversationShare);

		await screen.getByRole('button', { name: 'Sign out' }).click();
		await expect.element(screen.getByText('Sign in with Hugging Face to share.')).toBeVisible();
	}

	it("signs Hugging Face out everywhere from a Hub server's card", async () => {
		// connected with the account signed in to share, not with a sign-in of its own
		vi.spyOn(mcpStore, 'usesHuggingFaceAccount').mockReturnValue(true);

		const screen = await render(McpServerCardSignIn, { connected: true, server: HUB });

		await expect.element(screen.getByText('With huggingface.co.')).toBeVisible();
		await screen.getByRole('button', { name: 'Sign out' }).click();

		await vi.waitFor(() => expect(reconnected()).toEqual([HUB.id, HUB_LOGIN.id]));
		expect(signedOut()).toEqual([HUB.id, HUB_LOGIN.id]);
		expect(huggingFace.signOut).toHaveBeenCalledOnce();
	});

	it('signs Hugging Face out everywhere from the share dialog', async () => {
		await signOutInShareDialog();

		await vi.waitFor(() => expect(reconnected()).toEqual([HUB.id, HUB_LOGIN.id]));
		expect(signedOut()).toEqual([HUB.id, HUB_LOGIN.id]);
		expect(huggingFace.signOut).toHaveBeenCalledOnce();
	});

	it('connects nothing on a sign-out while MCP is off', async () => {
		vi.spyOn(mcpStore, 'isFeatureEnabled', 'get').mockReturnValue(false);

		await signOutInShareDialog();

		await vi.waitFor(() => expect(signedOut()).toEqual([HUB.id, HUB_LOGIN.id]));
		expect(reconnected()).toEqual([]);
	});

	it('leaves Hugging Face signed in when it is another server', async () => {
		vi.spyOn(mcpOAuthFlow, 'isSignedIn').mockReturnValue(true);

		const screen = await render(McpServerCardSignIn, { connected: true, server: OTHER });

		await screen.getByRole('button', { name: 'Sign out' }).click();

		await vi.waitFor(() => expect(reconnected()).toEqual([OTHER.id]));
		expect(signedOut()).toEqual([OTHER.id]);
		expect(huggingFace.signOut).not.toHaveBeenCalled();
	});
});
