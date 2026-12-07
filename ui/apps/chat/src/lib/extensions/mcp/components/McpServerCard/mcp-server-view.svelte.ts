/**
 * What an MCP server's card and its details view both show: how the server is doing, in
 * plain words, and what its last connection reported.
 */

import {
	MCP_SERVER_CARD_TEXT as TEXT,
	MCP_STATUS_LAMP_CLASS as LAMP,
	MCP_STATUS_SEPARATOR
} from '#lib/extensions/mcp/constants/index.ts';
import { HealthCheckStatus } from '#lib/extensions/mcp/enums.ts';
import { mcpOAuthFlow } from '#lib/extensions/mcp/oauth/flow.svelte.ts';
import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
import { detectMcpTransportFromUrl, type MCPTransportType } from '@ggml-org/llama-mcp';
import type { HealthCheckState } from '#lib/extensions/mcp/types.ts';
import type { MCPServerSettingsEntry } from '#lib/types/index.ts';
import { urlWithoutScheme } from '#lib/utils/index.ts';

/** Lets the connection settle on the saved address before it is checked again. */
const RECONNECT_AFTER_SAVE_MS = 100;

export function useMcpServerView(
	getServer: () => MCPServerSettingsEntry,
	getEnabled: () => boolean | undefined = () => undefined
) {
	const server = $derived(getServer());
	const healthState = $derived<HealthCheckState>(mcpStore.getHealthCheckState(server.id));
	const isOn = $derived(getEnabled() ?? server.enabled);
	const isConnecting = $derived(healthState.status === HealthCheckStatus.CONNECTING);
	const isConnected = $derived(healthState.status === HealthCheckStatus.SUCCESS);
	const isError = $derived(healthState.status === HealthCheckStatus.ERROR);
	// a connection that stopped at a sign-in shows the sign-in, not the error it ended with
	const needsSignIn = $derived(mcpOAuthFlow.needsSignIn(server.id));
	const success = $derived(healthState.status === HealthCheckStatus.SUCCESS ? healthState : null);
	const tools = $derived(success?.tools ?? []);
	const status = $derived.by(() => {
		if (!isOn) return { label: TEXT.OFF, lamp: LAMP.OFF };

		if (needsSignIn) return { label: TEXT.NEEDS_SIGN_IN, lamp: LAMP.WAITING };

		if (isError) return { label: TEXT.FAILED, lamp: LAMP.FAILED };

		if (isConnected) {
			// what it offers, each kind it has any of: tools, prompts, resources
			const offers = [
				tools.length ? TEXT.TOOL_COUNT(tools.length) : null,
				success?.promptCount ? TEXT.PROMPT_COUNT(success.promptCount) : null,
				success?.resourceCount ? TEXT.RESOURCE_COUNT(success.resourceCount) : null
			].filter((offer) => offer !== null);

			return {
				label: [TEXT.CONNECTED, ...offers].join(MCP_STATUS_SEPARATOR),
				lamp: LAMP.CONNECTED
			};
		}

		return { label: TEXT.CONNECTING, lamp: LAMP.WAITING };
	});
	// what the last connection used, or what the address points to before there is one
	const transportType = $derived<MCPTransportType>(
		success?.transportType ?? detectMcpTransportFromUrl(server.url.trim())
	);
	// the address without its scheme, as a badge shows it
	const shortAddress = $derived(urlWithoutScheme(server.url));

	return {
		get capabilities() {
			return success?.capabilities;
		},
		get connectionTimeMs() {
			return success?.connectionTimeMs;
		},
		get displayName() {
			return mcpStore.getServerLabel(server);
		},
		/** The error the connection ended with, unless a sign-in is what it needs. */
		get errorMessage() {
			return healthState.status === HealthCheckStatus.ERROR && !needsSignIn
				? healthState.message
				: undefined;
		},
		get faviconUrl() {
			return mcpStore.getServerFavicon(server.id);
		},
		get instructions() {
			return success?.instructions;
		},
		get isConnected() {
			return isConnected;
		},
		get isConnecting() {
			return isConnecting;
		},
		get isError() {
			return isError;
		},
		get isOn() {
			return isOn;
		},
		// a server that is off stays idle (no check at startup), so only one that is on
		// counts as about to connect
		get isPending() {
			return isConnecting || (healthState.status === HealthCheckStatus.IDLE && server.enabled);
		},
		get logs() {
			return healthState.status === HealthCheckStatus.IDLE ? [] : healthState.logs;
		},
		get protocolVersion() {
			return success?.protocolVersion;
		},
		reconnect() {
			mcpStore.runHealthCheck(server);
		},
		/** The edit form's values as an update, and a fresh connection to the saved address. */
		saveEdit(
			onUpdate: (updates: Partial<MCPServerSettingsEntry>) => void,
			url: string,
			headers: string,
			useProxy: boolean,
			name?: string
		) {
			onUpdate({
				// undefined = prefill untouched, keep any existing custom name;
				// empty string = field cleared, back to the automatic label
				displayName: name === undefined ? server.displayName : name.trim() || undefined,
				headers: headers || undefined,
				url,
				useProxy
			});

			if (server.enabled && url) {
				const saved = { ...server, url, useProxy };

				setTimeout(() => mcpStore.runHealthCheck(saved), RECONNECT_AFTER_SAVE_MS);
			}
		},
		get serverInfo() {
			return success?.serverInfo;
		},
		get shortAddress() {
			return shortAddress;
		},
		get status() {
			return status;
		},
		get tools() {
			return tools;
		},
		get transportType() {
			return transportType;
		}
	};
}
