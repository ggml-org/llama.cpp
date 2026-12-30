/**
 * Signing in to MCP servers with the browser, from the moment the extension
 * is on: a page load that is an authorization server sending the browser back
 * finishes its sign-in, and a server whose sign-in finished (in this tab or a
 * popup) connects again with its new tokens. Signing out of Hugging Face signs
 * the Hub's servers out too.
 */

import { isHuggingFaceMcpUrl } from '@ggml-org/llama-huggingface';
import { mcpOAuthFlow } from '#lib/extensions/mcp/oauth/flow.svelte.ts';
import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
import { onHuggingFaceSignOut } from '#lib/stores/index.ts';
import type { MCPServerSettingsEntry } from '#lib/types/index.ts';
import { toast } from 'svelte-sonner';

/** How long a finished popup waits to close itself before saying it can be closed. */
const POPUP_CLOSE_GRACE_MS = 400;

/** Connects a server afresh: its tools were listed with the sign-in it had until now. */
async function reconnect(server: MCPServerSettingsEntry): Promise<void> {
	await mcpStore.disconnectServer(server.id);
	await mcpStore.runHealthCheck(server, true);
}

/** Signs a server out; the check that follows shows its sign-in again. */
export async function signOutOfServer(server: MCPServerSettingsEntry): Promise<void> {
	await mcpOAuthFlow.signOut(server);

	// Enable MCP off: nothing is connected, and nothing should be
	if (!mcpStore.isFeatureEnabled) return;

	mcpStore.clearHealthCheck(server.id);
	await reconnect(server);
}

async function signOutOfHubServers(): Promise<void> {
	const servers = mcpStore.getServers().filter(({ url }) => isHuggingFaceMcpUrl(url));

	await Promise.all(servers.map(signOutOfServer));
}

/** Start handling sign-ins and sign-outs; returns the function that stops. */
export function startSignIn(): () => void {
	const stopSignOut = onHuggingFaceSignOut(signOutOfHubServers);
	const unsubscribe = mcpOAuthFlow.subscribe((result) => {
		if (!result.ok) return;

		const server = mcpStore.getServerById(result.serverId);

		if (!server?.url.trim()) return;

		void reconnect(server).catch((error) =>
			console.warn(`[mcp] Could not reconnect ${server.id}:`, error)
		);
	});

	void mcpOAuthFlow.completeFromLocation().then((outcome) => {
		if (!outcome?.result) return;

		const { result } = outcome;

		if (outcome.closeWindow) {
			window.close();

			// a browser may keep a window its script did not open in this document: say so
			setTimeout(() => {
				if (result.ok) toast.success('Signed in. You can close this window.');
				else toast.error(`${result.error ?? 'The sign-in failed'}. You can close this window.`);
			}, POPUP_CLOSE_GRACE_MS);

			return;
		}

		if (!result.ok) toast.error(result.error ?? 'The sign-in failed');
	});

	return () => {
		stopSignOut();
		unsubscribe();
	};
}
