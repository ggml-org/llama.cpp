/**
 * MCPHealthCheckManager - Health checks for MCP servers
 *
 * Owns per-server connectivity probes: connection reuse, capability
 * snapshots, and promotion of a successful check to an active connection.
 * Created and owned by mcpStore; the host owns the connection registry the
 * probes draw from and promote into.
 */

import {
	type ClientCapabilities,
	type MCPConnection,
	type MCPConnectionLog,
	MCPConnectionPhase,
	MCPLogLevel,
	type MCPServerConfig,
	type ServerCapabilities
} from '@ggml-org/llama-mcp';
import { MCPService } from '#lib/extensions/mcp/client.ts';
import { isMcpAuthRejected } from '#lib/extensions/mcp/constants/index.ts';
import { HealthCheckStatus } from '#lib/extensions/mcp/enums.ts';
import {
	dropRefusedHuggingFaceAccount,
	refreshHuggingFaceAccount
} from '#lib/extensions/mcp/hf-account.ts';
import type {
	HealthCheckParams,
	HealthCheckState,
	MCPCapabilitiesInfo
} from '#lib/extensions/mcp/types.ts';

// module-level so the timestamp is not flagged as reactive state by prefer-svelte-reactivity
function createConnectionErrorLog(message: string): MCPConnectionLog {
	return {
		level: MCPLogLevel.ERROR,
		message: `Connection failed: ${message}`,
		phase: MCPConnectionPhase.ERROR,
		timestamp: new Date()
	};
}

/**
 * The slice of mcpStore the probes drive. Kept narrow on purpose so the
 * probes cannot reach around the host's full surface; mcpStore implements
 * this structurally.
 */
export interface McpHealthHost {
	autoReconnect(serverName: string): Promise<void>;
	buildServerConfig(
		entry: Pick<HealthCheckParams, 'headers' | 'id' | 'url' | 'useProxy'>
	): MCPServerConfig | undefined;
	getExistingConnection(serverId: string): MCPConnection | undefined;
	promoteHealthCheckToConnection(serverId: string, connection: MCPConnection): void;
	registerServerConfig(name: string, config: MCPServerConfig): void;
	removeConnection(serverId: string): void;
}

export class MCPHealthCheckManager {
	private _checks = $state<Record<string, HealthCheckState>>({});

	/** Raw per-server check states, for host-side capability scans. */
	get checks(): Record<string, HealthCheckState> {
		return this._checks;
	}

	clear(serverId: string): void {
		const { [serverId]: _removed, ...rest } = this._checks;

		this._checks = rest;
	}

	constructor(private host: McpHealthHost) {}

	getState(serverId: string): HealthCheckState {
		return this._checks[serverId] ?? { status: HealthCheckStatus.IDLE };
	}

	hasState(serverId: string): boolean {
		return serverId in this._checks && this._checks[serverId].status !== HealthCheckStatus.IDLE;
	}

	/**
	 * Run a health check for a server.
	 * If the server already has an active connection, reuses it instead of creating a new one.
	 * If promoteToActive is true and server is enabled, the connection will be kept
	 * and promoted to an active connection instead of being disconnected.
	 */
	async run(server: HealthCheckParams, promoteToActive = false): Promise<void> {
		const existingConnection = this.host.getExistingConnection(server.id);

		if (existingConnection) {
			// Reuse existing connection - just refresh tools list
			try {
				const tools = await MCPService.listTools(existingConnection);
				const capabilities = this.buildCapabilitiesInfo(
					existingConnection.serverCapabilities,
					existingConnection.clientCapabilities
				);

				this.setState(server.id, {
					capabilities,
					connectionTimeMs: existingConnection.connectionTimeMs,
					instructions: existingConnection.instructions,
					logs: [],
					protocolVersion: existingConnection.protocolVersion,
					serverInfo: existingConnection.serverInfo,
					status: HealthCheckStatus.SUCCESS,
					tools: tools.map((tool) => ({
						description: tool.description,
						name: tool.name,
						title: tool.title
					})),
					transportType: existingConnection.transportType
				});
				void this.addOfferCounts(server.id, existingConnection);

				return;
			} catch (error) {
				console.warn(
					`[MCPStore] Failed to reuse connection for ${server.id}, creating new one:`,
					error
				);
				// Connection may be stale, remove it and create new one
				this.host.removeConnection(server.id);
			}
		}

		const trimmedUrl = server.url.trim();
		const logs: MCPConnectionLog[] = [];

		let currentPhase: MCPConnectionPhase = MCPConnectionPhase.IDLE;

		if (!trimmedUrl) {
			this.setState(server.id, {
				logs: [],
				message: 'Please enter a server URL first.',
				status: HealthCheckStatus.ERROR
			});

			return;
		}

		this.setState(server.id, {
			logs: [],
			phase: MCPConnectionPhase.TRANSPORT_CREATING,
			status: HealthCheckStatus.CONNECTING
		});

		// the Hub's MCP server may take the Hugging Face account's token, renewed when due
		await refreshHuggingFaceAccount(server);

		// a config for every entry with a URL
		const serverConfig = this.host.buildServerConfig({ ...server, url: trimmedUrl })!;

		try {
			this.host.registerServerConfig(server.id, serverConfig);

			const connection = await MCPService.connect(server.id, serverConfig, {
				onPhase: (phase, log) => {
					currentPhase = phase;
					logs.push(log);
					this.setState(server.id, {
						logs: [...logs],
						phase,
						status: HealthCheckStatus.CONNECTING
					});

					if (phase === MCPConnectionPhase.DISCONNECTED && promoteToActive) {
						console.log(
							`[MCPStore][${server.id}] Connection lost during health check, starting auto-reconnect`
						);
						this.host.autoReconnect(server.id);
					}
				}
			});
			const tools = connection.tools.map((tool) => ({
				description: tool.description,
				name: tool.name,
				title: tool.title
			}));
			const capabilities = this.buildCapabilitiesInfo(
				connection.serverCapabilities,
				connection.clientCapabilities
			);

			this.setState(server.id, {
				capabilities,
				connectionTimeMs: connection.connectionTimeMs,
				instructions: connection.instructions,
				logs,
				protocolVersion: connection.protocolVersion,
				serverInfo: connection.serverInfo,
				status: HealthCheckStatus.SUCCESS,
				tools,
				transportType: connection.transportType
			});

			if (promoteToActive && server.enabled) {
				this.host.promoteHealthCheckToConnection(server.id, connection);
				void this.addOfferCounts(server.id, connection);
			} else {
				// counted before the connection closes
				await this.addOfferCounts(server.id, connection);
				await MCPService.disconnect(connection);
			}
		} catch (error) {
			const message = error instanceof Error ? error.message : 'Unknown error occurred';

			// without the account's token the server may work, or ask for its own sign-in
			if (
				isMcpAuthRejected(message) &&
				dropRefusedHuggingFaceAccount(server, serverConfig.headers)
			) {
				return this.run(server, promoteToActive);
			}

			if (logs.at(-1)?.phase !== MCPConnectionPhase.ERROR) {
				logs.push(createConnectionErrorLog(message));
			}

			this.setState(server.id, {
				logs,
				message,
				phase: currentPhase,
				status: HealthCheckStatus.ERROR
			});
		}
	}

	async runForServers(
		servers: {
			id: string;
			enabled: boolean;
			url: string;
			headers?: string;
		}[],
		skipIfChecked = true,
		promoteToActive = false
	): Promise<void> {
		const serversToCheck = skipIfChecked
			? servers.filter((s) => !this.hasState(s.id) && s.url.trim())
			: servers.filter((s) => s.url.trim());

		if (serversToCheck.length === 0) {
			return;
		}

		const BATCH_SIZE = 5;

		for (let i = 0; i < serversToCheck.length; i += BATCH_SIZE) {
			const batch = serversToCheck.slice(i, i + BATCH_SIZE);

			await Promise.allSettled(batch.map((server) => this.run(server, promoteToActive)));
		}
	}

	/**
	 * Adds the counts to a connected server's state once they are listed, so a long list does not
	 * keep the server shown as connecting.
	 */
	private async addOfferCounts(serverId: string, connection: MCPConnection): Promise<void> {
		const counts = await this.countOffers(connection);
		const current = this._checks[serverId];

		// a later check may have replaced the state
		if (current?.status === HealthCheckStatus.SUCCESS) {
			this.setState(serverId, { ...current, ...counts });
		}
	}

	private buildCapabilitiesInfo(
		serverCaps?: ServerCapabilities,
		clientCaps?: ClientCapabilities
	): MCPCapabilitiesInfo {
		return {
			client: {
				elicitation: clientCaps?.elicitation
					? { form: !!clientCaps.elicitation.form, url: !!clientCaps.elicitation.url }
					: undefined,
				roots: clientCaps?.roots ? { listChanged: clientCaps.roots.listChanged } : undefined,
				sampling: !!clientCaps?.sampling,
				tasks: !!clientCaps?.tasks
			},
			server: {
				completions: !!serverCaps?.completions,
				logging: !!serverCaps?.logging,
				prompts: serverCaps?.prompts ? { listChanged: serverCaps.prompts.listChanged } : undefined,
				resources: serverCaps?.resources
					? {
							listChanged: serverCaps.resources.listChanged,
							subscribe: serverCaps.resources.subscribe
						}
					: undefined,
				tasks: !!serverCaps?.tasks,
				tools: serverCaps?.tools ? { listChanged: serverCaps.tools.listChanged } : undefined
			}
		};
	}

	/**
	 * How many prompts and resources a server offers, for its card. A list that fails leaves its
	 * count out rather than failing the connection: the tools still work without it.
	 */
	private async countOffers(
		connection: MCPConnection
	): Promise<{ promptCount?: number; resourceCount?: number }> {
		const [prompts, resources, templates] = await Promise.all([
			connection.serverCapabilities?.prompts
				? MCPService.listPrompts(connection).catch(() => undefined)
				: undefined,
			MCPService.supportsResources(connection)
				? MCPService.listAllResources(connection).catch(() => undefined)
				: undefined,
			MCPService.supportsResources(connection)
				? MCPService.listAllResourceTemplates(connection).catch(() => [])
				: []
		]);

		return {
			promptCount: prompts?.length,
			resourceCount: resources && resources.length + templates.length
		};
	}

	private setState(serverId: string, state: HealthCheckState): void {
		this._checks = { ...this._checks, [serverId]: state };
	}
}
