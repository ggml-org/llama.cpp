/**
 * MCPService - Stateless MCP protocol layer
 *
 * Implements the client side of the MCP spec over WebSocket, StreamableHTTP
 * and SSE transports: connect, tool/prompt/resource operations and result
 * formatting. No reactive state; consumed by mcpStore and its managers.
 */

import { mcpOptions, mcpProxy, notifySignInRequired } from './config.js';
import {
	AUTHORIZATION_HEADER,
	DEFAULT_IMAGE_MIME_TYPE,
	MCP_CLIENT_DEFAULTS,
	MCP_RECONNECT,
	PARTIAL_REDACT_HEADERS
} from './constants.js';
import {
	MCPConnectionPhase,
	MCPContentType,
	MCPLogLevel,
	MCPRefType,
	MCPTransportType
} from './enums.js';
import { sanitizeHeaders } from './headers.js';
import { detectMcpTransportFromUrl } from './transport.js';
import {
	McpCredentialsRequiredError,
	McpOAuthProvider,
	McpSignInRequiredError
} from './oauth/provider.js';
import {
	extractJsonRpcMethods,
	formatDiagnosticErrorMessage,
	getRequestBody,
	getRequestMethod,
	getRequestUrl,
	type RequestBodySummary,
	summarizeRequestBody
} from './request-helpers.js';
import type {
	Implementation,
	MCPConnection,
	MCPConnectionLog,
	MCPConnectOptions,
	MCPIcon,
	MCPResourceEntry,
	MCPResourceRead,
	MCPResourceTemplateEntry,
	MCPServerConfig,
	MCPServerInfo,
	ToolCallParams,
	ToolExecutionResult
} from './types.js';
import { isAbortError } from './abort.js';
import type {
	Client,
	GetPromptResult,
	McpSubscription,
	Prompt,
	Tool,
	Transport
} from '@modelcontextprotocol/client';

type McpSdk = typeof import('./sdk.js');

// the SDK's runtime, set once loadSdk() resolved: a connection exists only after that
let sdk: McpSdk | undefined;
let sdkLoading: Promise<McpSdk> | undefined;

function loadedSdk(): McpSdk {
	if (!sdk) throw new Error('The MCP SDK is not loaded yet, call MCPService.loadSdk() first');

	return sdk;
}

// The stores decide when to list again, so a list call must reach the server.
// On a stateless connection the SDK can answer it from a cache the server set a TTL for.
const FRESH_LIST = { cacheMode: 'refresh' } as const;

interface ToolResultContentItem {
	type: string;
	text?: string;
	data?: string;
	mimeType?: string;
	resource?: { text?: string; blob?: string; uri?: string };
}

interface ToolCallResult {
	content?: ToolResultContentItem[];
	structuredContent?: Record<string, unknown>;
	isError?: boolean;
	_meta?: Record<string, unknown>;
}

interface DiagnosticRequestDetails {
	url: string;
	method: string;
	credentials?: RequestCredentials;
	mode?: RequestMode;
	headers: Record<string, string>;
	body: RequestBodySummary;
	jsonRpcMethods?: string[];
}

/** The transport a config names, else the one its URL implies. */
function transportOf(config: MCPServerConfig): MCPTransportType {
	return config.transport ?? detectMcpTransportFromUrl(config.url);
}

export class MCPService {
	/**
	 * Execute a tool call on a connection.
	 * Supports abort signal for cancellable operations (e.g., when user stops generation).
	 * Formats the raw tool result into a string representation.
	 *
	 * @param connection - The MCP connection to execute against
	 * @param params - Tool name and arguments to execute
	 * @param signal - Optional AbortSignal for cancellation support
	 * @returns Formatted tool execution result with content string and error flag
	 * @throws {Error} If tool execution fails or is aborted
	 */
	static async callTool(
		connection: MCPConnection,
		params: ToolCallParams,
		signal?: AbortSignal
	): Promise<ToolExecutionResult> {
		signal?.throwIfAborted();

		try {
			const result = await connection.client.callTool(
				{ arguments: params.arguments, name: params.name },
				{ signal, timeout: connection.requestTimeoutMs }
			);

			return {
				content: this.formatToolResult(result as ToolCallResult),
				isError: (result as ToolCallResult).isError ?? false
			};
		} catch (error) {
			if (isAbortError(error)) {
				throw error;
			}

			// Let session-expired errors propagate unwrapped for reconnection handling
			if (this.isSessionExpiredError(error, connection)) {
				throw error;
			}

			const message = error instanceof Error ? error.message : String(error);

			throw new Error(
				`Tool "${params.name}" execution failed on server "${connection.serverName}": ${message}`,
				{ cause: error }
			);
		}
	}

	/**
	 * Request completion suggestions from a server.
	 * Used for autocompleting prompt arguments or resource URI templates.
	 *
	 * @param connection - The MCP connection to use
	 * @param ref - Reference to the prompt or resource template
	 * @param argument - The argument being completed (name and current value)
	 * @returns Completion result with suggested values
	 */
	static async complete(
		connection: MCPConnection,
		ref: { type: MCPRefType.PROMPT; name: string } | { type: MCPRefType.RESOURCE; uri: string },
		argument: { name: string; value: string }
	): Promise<{ values: string[]; total?: number; hasMore?: boolean } | null> {
		try {
			const result = await connection.client.complete({
				argument,
				ref
			});

			return result.completion;
		} catch (error) {
			console.error(`[MCPService] Failed to get completions:`, error);

			return null;
		}
	}

	/**
	 * Connect to a single MCP server with detailed phase tracking.
	 *
	 * Performs the full MCP connection lifecycle:
	 * 1. Transport creation (with automatic fallback)
	 * 2. Protocol negotiation (stateless `server/discover`, else the `initialize` handshake) and capability exchange
	 * 3. Tool discovery via `listTools`
	 *
	 * Reports progress via `onPhase` callback at each step, enabling
	 * UI progress indicators during connection.
	 *
	 * @param serverName - Display name for the server (used in logging)
	 * @param serverConfig - Server URL, transport type, proxy, and auth configuration
	 * @param options - Client identification and capabilities (the configured ones by default), a
	 * callback for connection phase progress, and handlers for the server's list change notifications
	 * @returns Full connection object with client, transport, tools, server info, and timing
	 * @throws {Error} If transport creation or connection fails
	 */
	static async connect(
		serverName: string,
		serverConfig: MCPServerConfig,
		{ capabilities, clientInfo, listChangedHandlers, onPhase }: MCPConnectOptions = {}
	): Promise<MCPConnection> {
		const startTime = performance.now();
		const effectiveClientInfo = clientInfo ?? mcpOptions().clientInfo;
		const effectiveCapabilities = capabilities ?? MCP_CLIENT_DEFAULTS.capabilities;

		// Phase: Creating transport
		onPhase?.(
			MCPConnectionPhase.TRANSPORT_CREATING,
			this.createLog(
				MCPConnectionPhase.TRANSPORT_CREATING,
				`Creating transport for ${serverConfig.url}`
			)
		);

		if (mcpOptions().debug) {
			console.log(`[MCPService][${serverName}] Creating transport...`);
		}

		const { McpClient } = await this.loadSdk();
		// a server reached without an Authorization header of the user's own may ask for a sign-in
		const authProvider = this.createOAuthProvider(serverName, serverConfig, (message) =>
			onPhase?.(
				MCPConnectionPhase.INITIALIZING,
				this.createLog(MCPConnectionPhase.INITIALIZING, `OAuth: ${message}`)
			)
		);
		const createdTransport = this.createTransport(
			serverName,
			serverConfig,
			(log) => onPhase?.(log.phase, log),
			authProvider
		);
		const transportType = createdTransport.type;

		let { stopPhaseLogging, transport } = createdTransport;

		// Setup WebSocket reconnection handler
		if (transportType === MCPTransportType.WEBSOCKET) {
			transport.onclose = () => {
				console.log(`[MCPService][${serverName}] WebSocket closed, notifying for reconnection`);
				onPhase?.(
					MCPConnectionPhase.DISCONNECTED,
					this.createLog(MCPConnectionPhase.DISCONNECTED, 'WebSocket connection closed')
				);
			};
		}

		// Phase: Transport ready
		onPhase?.(
			MCPConnectionPhase.TRANSPORT_READY,
			this.createLog(MCPConnectionPhase.TRANSPORT_READY, `Transport ready (${transportType})`),
			{ transportType }
		);

		// Streamable HTTP servers can speak the stateless protocol (2026-07-28): probe with
		// server/discover, fall back to the initialize handshake for older servers.
		// SSE and WebSocket servers are session-only, a probe there can only fail the connection.
		const negotiatesProtocol = transportType === MCPTransportType.STREAMABLE_HTTP;
		const handshakeTimeoutMs =
			serverConfig.handshakeTimeoutMs ?? MCP_CLIENT_DEFAULTS.connectionTimeoutMs;
		const client = new McpClient(
			{
				name: effectiveClientInfo.name,
				version: effectiveClientInfo.version ?? MCP_CLIENT_DEFAULTS.clientInfo.version
			},
			{
				capabilities: effectiveCapabilities,
				listChanged: listChangedHandlers,
				versionNegotiation: {
					mode: negotiatesProtocol ? 'auto' : 'legacy',
					// half the handshake time, the rest is for the session handshake retry below
					probe: { timeoutMs: handshakeTimeoutMs / 2 }
				}
			}
		);
		const runtimeErrorHandler = (error: Error) => {
			// the SDK reports any post initialize error here, including the abort we trigger
			// ourselves on the next health check cycle, on tab unload, or on server teardown.
			// these are lifecycle aborts, not actionable errors, so we keep them out of the red console.
			// the SDK wraps the original AbortError in a generic Error like
			//   "SSE stream disconnected: AbortError: The operation was aborted."
			// which isAbortError cannot recognize by name alone, so we also pattern match on the message
			if (isAbortError(error)) {
				return;
			}

			const msg = error?.message ?? '';

			if (
				/SSE stream disconnected:.*AbortError/i.test(msg) ||
				/AbortError: .*aborted/i.test(msg) ||
				/stream locked by a reader/i.test(msg)
			) {
				return;
			}

			console.error(`[MCPService][${serverName}] Protocol error after initialize:`, error);
		};

		client.onerror = (error) => {
			onPhase?.(
				MCPConnectionPhase.ERROR,
				this.createLog(
					MCPConnectionPhase.ERROR,
					`Protocol error: ${error.message}`,
					MCPLogLevel.ERROR,
					{
						error: this.summarizeError(error)
					}
				)
			);
		};

		// Phase: Initializing
		onPhase?.(
			MCPConnectionPhase.INITIALIZING,
			this.createLog(
				MCPConnectionPhase.INITIALIZING,
				negotiatesProtocol ? 'Negotiating protocol version...' : 'Sending initialize request...'
			)
		);

		// The SDK timeout only covers the handshake requests, not transport.start(),
		// which can hang forever on an unreachable host (SSE endpoint wait, WebSocket
		// handshake, proxied fetch). This race bounds the whole handshake and closes
		// the transport on expiry so the underlying fetch or socket is aborted.
		try {
			let handshakeTimer: ReturnType<typeof setTimeout> | undefined;

			const handshakeDeadline = new Promise<never>((_, reject) => {
				handshakeTimer = setTimeout(() => {
					void transport.close().catch(() => {});
					reject(new Error(`Connection timed out after ${Math.round(handshakeTimeoutMs / 1000)}s`));
				}, handshakeTimeoutMs);
			});

			try {
				await Promise.race([
					client.connect(transport, { timeout: handshakeTimeoutMs }),
					handshakeDeadline
				]);
			} catch (error) {
				if (!negotiatesProtocol || !this.isProbeFailure(error)) {
					throw error;
				}

				// The probe got no usable answer, which says nothing about the server.
				// A server that only knows the session handshake can fail this way, so try that once.
				onPhase?.(
					MCPConnectionPhase.INITIALIZING,
					this.createLog(
						MCPConnectionPhase.INITIALIZING,
						`Stateless protocol probe failed (${
							error instanceof Error ? error.message : String(error)
						}), using the session handshake`,
						MCPLogLevel.WARN,
						{ error: this.summarizeError(error) }
					)
				);

				// the SDK closed the probed transport
				stopPhaseLogging();
				({ stopPhaseLogging, transport } = this.createTransport(
					serverName,
					serverConfig,
					(log) => onPhase?.(log.phase, log),
					authProvider
				));

				await Promise.race([
					client.connect(transport, { prior: { kind: 'legacy' }, timeout: handshakeTimeoutMs }),
					handshakeDeadline
				]);
			} finally {
				clearTimeout(handshakeTimer);
			}

			// Transport diagnostics are only for the initial handshake, not long-lived traffic.
			stopPhaseLogging();
			client.onerror = runtimeErrorHandler;
		} catch (error) {
			client.onerror = runtimeErrorHandler;

			if (authProvider?.signInRequired) {
				stopPhaseLogging();
				notifySignInRequired(serverName, true);
				onPhase?.(
					MCPConnectionPhase.ERROR,
					this.createLog(
						MCPConnectionPhase.ERROR,
						'Sign in to use this server',
						MCPLogLevel.WARN
					)
				);

				throw new McpSignInRequiredError(serverName);
			}

			// a 401 with no sign-in on offer: say what to do rather than how the SDK failed
			const failure = authProvider?.credentialsRequired
				? new McpCredentialsRequiredError(serverName)
				: error;
			const url =
				(serverConfig.useProxy ?? false)
					? mcpProxy().url(serverConfig.url)
					: new URL(serverConfig.url);

			onPhase?.(
				MCPConnectionPhase.ERROR,
				this.createLog(
					MCPConnectionPhase.ERROR,
					`Connection failed during handshake: ${
						failure instanceof Error ? failure.message : String(failure)
					}`,
					MCPLogLevel.ERROR,
					{
						browser: this.getBrowserContext(url, serverConfig.useProxy ?? false),
						config: {
							configuredUrl: serverConfig.url,
							credentials: serverConfig.credentials,
							effectiveUrl: url.href,
							headers: sanitizeHeaders(
								serverConfig.headers,
								Object.keys(serverConfig.headers ?? {}),
								PARTIAL_REDACT_HEADERS
							),
							serverName,
							transportType,
							useProxy: serverConfig.useProxy ?? false
						},
						error: this.summarizeError(failure),
						hints: this.getConnectionHints(url, serverConfig, failure)
					}
				)
			);

			throw failure;
		}

		notifySignInRequired(serverName, false);

		const serverVersion = client.getServerVersion();
		const serverCapabilities = client.getServerCapabilities();
		const instructions = client.getInstructions();
		const serverInfo = this.extractServerInfo(serverVersion);
		const protocolVersion = client.getNegotiatedProtocolVersion();
		const isStateless = client.getProtocolEra() === 'modern';

		// list-changed notifications of a stateless connection
		if (client.autoOpenedSubscription) {
			void this.keepListening(serverName, client, client.autoOpenedSubscription);
		}

		// Phase: Capabilities exchanged
		onPhase?.(
			MCPConnectionPhase.CAPABILITIES_EXCHANGED,
			this.createLog(
				MCPConnectionPhase.CAPABILITIES_EXCHANGED,
				`Capabilities exchanged successfully (protocol ${protocolVersion ?? 'unknown'}, ${
					isStateless ? 'stateless' : 'initialize handshake'
				})`,
				MCPLogLevel.INFO,
				{
					protocolVersion,
					serverCapabilities,
					serverInfo
				}
			),
			{
				clientCapabilities: effectiveCapabilities,
				instructions,
				protocolVersion,
				serverCapabilities,
				serverInfo
			}
		);

		// Phase: Listing tools
		onPhase?.(
			MCPConnectionPhase.LISTING_TOOLS,
			this.createLog(MCPConnectionPhase.LISTING_TOOLS, 'Listing available tools...')
		);

		if (mcpOptions().debug) {
			console.log(`[MCPService][${serverName}] Connected, listing tools...`);
		}

		const tools = await this.listTools({
			client,
			connectionTimeMs: 0,
			requestTimeoutMs:
				serverConfig.requestTimeoutMs ?? MCP_CLIENT_DEFAULTS.requestTimeoutSeconds * 1000,
			serverName,
			tools: [],
			transport,
			transportType
		});
		const connectionTimeMs = Math.round(performance.now() - startTime);

		// Phase: Connected
		onPhase?.(
			MCPConnectionPhase.CONNECTED,
			this.createLog(
				MCPConnectionPhase.CONNECTED,
				`Connection established with ${tools.length} tools (${connectionTimeMs}ms)`
			)
		);

		if (mcpOptions().debug) {
			console.log(
				`[MCPService][${serverName}] Initialization complete with ${tools.length} tools in ${connectionTimeMs}ms`
			);
		}

		return {
			client,
			clientCapabilities: effectiveCapabilities,
			connectionTimeMs,
			instructions,
			protocolVersion,
			requestTimeoutMs:
				serverConfig.requestTimeoutMs ?? MCP_CLIENT_DEFAULTS.requestTimeoutSeconds * 1000,
			serverCapabilities,
			serverInfo,
			serverName,
			tools,
			transport,
			transportType
		};
	}

	/**
	 * The OAuth client of a server, for a server that may ask the user to sign
	 * in: an HTTP server whose Authorization header the user did not set. A
	 * header of the user's own wins over a sign-in, so a token pasted in the
	 * server's settings keeps working as before.
	 */
	static createOAuthProvider(
		serverName: string,
		config: MCPServerConfig,
		onStep?: (message: string) => void
	): McpOAuthProvider | undefined {
		if (transportOf(config) === MCPTransportType.WEBSOCKET || typeof window === 'undefined') {
			return undefined;
		}

		const hasOwnAuthorization = Object.keys(config.headers ?? {}).some(
			(key) => key.trim().toLowerCase() === AUTHORIZATION_HEADER.toLowerCase()
		);

		if (hasOwnAuthorization) return undefined;

		return new McpOAuthProvider({
			onStep,
			serverId: serverName,
			serverUrl: config.url,
			useProxy: config.useProxy ?? false
		});
	}

	/**
	 * Create transport based on server configuration.
	 * Supports WebSocket, StreamableHTTP (modern), and SSE (legacy) transports.
	 * When `useProxy` is enabled, routes HTTP requests through the configured CORS proxy.
	 *
	 * **Fallback Order:**
	 * 1. WebSocket — if explicitly configured (no CORS proxy support)
	 * 2. StreamableHTTP — default for HTTP connections
	 * 3. SSE — automatic fallback if StreamableHTTP fails
	 *
	 * @param config - Server configuration with url, transport type, proxy, and auth settings
	 * @returns Object containing the created transport and the transport type used
	 * @throws {Error} If url is missing, WebSocket + proxy combination, or all transports fail
	 */
	static createTransport(
		serverName: string,
		config: MCPServerConfig,
		onLog?: (log: MCPConnectionLog) => void,
		authProvider?: McpOAuthProvider
	): {
		transport: Transport;
		type: MCPTransportType;
		stopPhaseLogging: () => void;
	} {
		if (!config.url) {
			throw new Error('MCP server configuration is missing url');
		}

		const { SSEClientTransport, StreamableHTTPClientTransport, WebSocketClientTransport } =
			loadedSdk();
		const useProxy = config.useProxy ?? false;
		const transportType = transportOf(config);
		const requestInit: RequestInit = {};

		if (config.headers) {
			requestInit.headers = useProxy ? this.proxiedHeaders(config.headers) : config.headers;
		}

		if (useProxy) {
			requestInit.headers = {
				...mcpProxy().headers(),
				...(requestInit.headers as Record<string, string>)
			};
		}

		if (config.credentials) {
			requestInit.credentials = config.credentials;
		}

		if (transportType === MCPTransportType.WEBSOCKET) {
			if (useProxy) {
				throw new Error(
					'WebSocket transport is not supported when using CORS proxy. Use HTTP transport instead.'
				);
			}

			const url = new URL(config.url);

			if (mcpOptions().debug) {
				console.log(`[MCPService] Creating WebSocket transport for ${url.href}`);
			}

			return {
				stopPhaseLogging: () => {},
				transport: new WebSocketClientTransport(url),
				type: MCPTransportType.WEBSOCKET
			};
		}

		if (transportType === MCPTransportType.SSE) {
			// the real URL even through the proxy: the diagnostic fetch sends it there
			const url = new URL(config.url);
			const { disable: stopPhaseLogging, fetch: diagnosticFetch } = this.createDiagnosticFetch(
				serverName,
				config,
				requestInit,
				url,
				useProxy,
				onLog
			);

			if (mcpOptions().debug) {
				console.log(`[MCPService] Creating SSE transport for ${url.href}`);
			}

			return {
				stopPhaseLogging,
				transport: new SSEClientTransport(url, {
					authProvider,
					eventSourceInit: { fetch: diagnosticFetch },
					fetch: diagnosticFetch,
					requestInit
				}),
				type: MCPTransportType.SSE
			};
		}

		// the real URL even through the proxy: the diagnostic fetch sends it there
		const url = new URL(config.url);
		const { disable: stopPhaseLogging, fetch: diagnosticFetch } = this.createDiagnosticFetch(
			serverName,
			config,
			requestInit,
			url,
			useProxy,
			onLog
		);

		if (useProxy && mcpOptions().debug) {
			console.log(`[MCPService] Using CORS proxy for ${config.url}`);
		}

		try {
			if (mcpOptions().debug) {
				console.log(`[MCPService] Creating StreamableHTTP transport for ${url.href}`);
			}

			return {
				stopPhaseLogging,
				transport: new StreamableHTTPClientTransport(url, {
					authProvider,
					fetch: diagnosticFetch,
					requestInit
				}),
				type: MCPTransportType.STREAMABLE_HTTP
			};
		} catch (httpError) {
			console.warn(`[MCPService] StreamableHTTP failed, trying SSE transport...`, httpError);

			try {
				return {
					stopPhaseLogging,
					transport: new SSEClientTransport(url, {
						authProvider,
						eventSourceInit: { fetch: diagnosticFetch },
						fetch: diagnosticFetch,
						requestInit
					}),
					type: MCPTransportType.SSE
				};
			} catch (sseError) {
				const httpMsg = httpError instanceof Error ? httpError.message : String(httpError);
				const sseMsg = sseError instanceof Error ? sseError.message : String(sseError);

				throw new Error(`Failed to create transport. StreamableHTTP: ${httpMsg}; SSE: ${sseMsg}`, {
					cause: sseError
				});
			}
		}
	}

	/**
	 * Disconnect from a server.
	 * Clears the `onclose` handler to prevent reconnection attempts on voluntary disconnect.
	 *
	 * @param connection - The active MCP connection to close
	 */
	static async disconnect(connection: MCPConnection): Promise<void> {
		if (mcpOptions().debug) {
			console.log(`[MCPService][${connection.serverName}] Disconnecting...`);
		}

		try {
			// Terminate the session first for streamable-http transports to cleanly
			// close streams, matching the inspector's disconnect flow.
			// No request is sent when the server gave no session (stateless protocol).
			if (sdk && connection.transport instanceof sdk.StreamableHTTPClientTransport) {
				await connection.transport.terminateSession();
			}

			// Clear error handlers before closing to prevent noise from expected
			// abort errors during shutdown. The inspector avoids this entirely
			// by not setting onerror, but since we use it for protocol logging,
			// we must clear it before disconnect.
			connection.client.onerror = undefined;

			if (connection.transport.onclose) {
				connection.transport.onclose = undefined;
			}

			await connection.client.close();
		} catch (error) {
			console.warn(`[MCPService][${connection.serverName}] Error during disconnect:`, error);
		}
	}

	/**
	 * Get a specific prompt with arguments.
	 * Unlike list operations, this throws on failure since the caller explicitly
	 * requested a specific prompt and needs to handle the error.
	 *
	 * @param connection - The MCP connection to use
	 * @param name - The prompt name to retrieve
	 * @param args - Optional key-value arguments to pass to the prompt
	 * @returns The prompt result with messages and metadata
	 * @throws {Error} If the prompt retrieval fails
	 */
	static async getPrompt(
		connection: MCPConnection,
		name: string,
		args?: Record<string, string>
	): Promise<GetPromptResult> {
		try {
			return await connection.client.getPrompt({ arguments: args, name });
		} catch (error) {
			console.error(`[MCPService][${connection.serverName}] Failed to get prompt:`, error);

			throw error;
		}
	}

	/**
	 * Detect if an error indicates an expired/invalidated MCP session.
	 * Per MCP spec 2025-11-25: HTTP 404 means session invalidated, client MUST
	 * discard its session ID and start a new session with a fresh initialize request.
	 * A connection without a session (stateless protocol) has nothing to expire:
	 * there a 404 is a failed request like any other.
	 *
	 * @param error - The caught error to inspect
	 * @param connection - The connection the request was sent on
	 * @returns true if the error is a StreamableHTTP 404 on a connection that has a session
	 */
	static isSessionExpiredError(error: unknown, connection: MCPConnection): boolean {
		return (
			sdk !== undefined &&
			error instanceof sdk.SdkHttpError &&
			error.status === 404 &&
			connection.transport.sessionId !== undefined
		);
	}

	/**
	 * List all resources from a connection (handles pagination automatically).
	 * @param connection - The MCP connection to use
	 * @returns Array of all available resources
	 */
	static async listAllResources(connection: MCPConnection): Promise<MCPResourceEntry[]> {
		return this.paginate(
			connection,
			(cursor) => this.listResources(connection, cursor),
			(result) => result.resources
		);
	}

	/**
	 * List all resource templates from a connection (handles pagination automatically).
	 * @param connection - The MCP connection to use
	 * @returns Array of all available resource templates
	 */
	static async listAllResourceTemplates(connection: MCPConnection): Promise<MCPResourceTemplateEntry[]> {
		return this.paginate(
			connection,
			(cursor) => this.listResourceTemplates(connection, cursor),
			(result) => result.resourceTemplates
		);
	}

	/**
	 * List prompts from a connection.
	 * Silently returns empty array on failure (logged as warning).
	 *
	 * @param connection - The MCP connection to query
	 * @returns Array of available prompts, or empty array on error
	 */
	static async listPrompts(connection: MCPConnection): Promise<Prompt[]> {
		try {
			const result = await connection.client.listPrompts(undefined, FRESH_LIST);

			return result.prompts ?? [];
		} catch (error) {
			// Let session-expired errors propagate for reconnection handling
			if (this.isSessionExpiredError(error, connection)) {
				throw error;
			}

			console.warn(`[MCPService][${connection.serverName}] Failed to list prompts:`, error);

			return [];
		}
	}

	/**
	 * List resources from a connection.
	 * @param connection - The MCP connection to use
	 * @param cursor - Optional pagination cursor
	 * @returns Array of available resources and optional next cursor
	 */
	static async listResources(
		connection: MCPConnection,
		cursor?: string
	): Promise<{ resources: MCPResourceEntry[]; nextCursor?: string }> {
		try {
			const result = await connection.client.listResources(
				cursor ? { cursor } : undefined,
				FRESH_LIST
			);

			return {
				nextCursor: result.nextCursor,
				resources: (result.resources ?? []) as MCPResourceEntry[]
			};
		} catch (error) {
			if (this.isSessionExpiredError(error, connection)) {
				throw error;
			}

			console.warn(`[MCPService][${connection.serverName}] Failed to list resources:`, error);

			return { resources: [] };
		}
	}

	/**
	 * List resource templates from a connection.
	 * @param connection - The MCP connection to use
	 * @param cursor - Optional pagination cursor
	 * @returns Array of available resource templates and optional next cursor
	 */
	static async listResourceTemplates(
		connection: MCPConnection,
		cursor?: string
	): Promise<{ resourceTemplates: MCPResourceTemplateEntry[]; nextCursor?: string }> {
		try {
			const result = await connection.client.listResourceTemplates(
				cursor ? { cursor } : undefined,
				FRESH_LIST
			);

			return {
				nextCursor: result.nextCursor,
				resourceTemplates: (result.resourceTemplates ?? []) as MCPResourceTemplateEntry[]
			};
		} catch (error) {
			if (this.isSessionExpiredError(error, connection)) {
				throw error;
			}

			console.warn(
				`[MCPService][${connection.serverName}] Failed to list resource templates:`,
				error
			);

			return { resourceTemplates: [] };
		}
	}

	/**
	 * List tools from a connection.
	 * Silently returns empty array on failure (logged as warning).
	 *
	 * @param connection - The MCP connection to query
	 * @returns Array of available tools, or empty array on error
	 */
	static async listTools(connection: MCPConnection): Promise<Tool[]> {
		try {
			const result = await connection.client.listTools(undefined, FRESH_LIST);

			return result.tools ?? [];
		} catch (error) {
			// Let session-expired errors propagate for reconnection handling
			if (this.isSessionExpiredError(error, connection)) {
				throw error;
			}

			console.warn(`[MCPService][${connection.serverName}] Failed to list tools:`, error);

			return [];
		}
	}

	/**
	 * Load the MCP SDK, once. connect() calls it, so the SDK is downloaded only
	 * when a server is actually used.
	 *
	 * @returns The SDK's runtime classes and the WebSocket transport
	 */
	static loadSdk(): Promise<McpSdk> {
		sdkLoading ??= import('./sdk.js').then(
			(module) => (sdk = module),
			(error) => {
				// a failed chunk download may succeed on the next connect
				sdkLoading = undefined;

				throw error;
			}
		);

		return sdkLoading;
	}

	/**
	 * The CORS proxy URL a request through the proxy goes to, or null when it is
	 * already addressed to the proxy (or is not an absolute http(s) request).
	 */
	static proxiedRequestUrl(input: RequestInfo | URL): string | URL | null {
		let requestUrl: URL;

		try {
			if (typeof input === 'string') requestUrl = new URL(input, window.location.origin);
			else if (input instanceof URL) requestUrl = input;
			else return null;
		} catch {
			return null;
		}

		if (requestUrl.protocol !== 'http:' && requestUrl.protocol !== 'https:') return null;

		if (
			requestUrl.origin === window.location.origin &&
			requestUrl.pathname.includes(mcpProxy().path)
		) {
			return null;
		}

		const proxied = mcpProxy().url(requestUrl.href);

		return typeof input === 'string' ? proxied.href : proxied;
	}

	/**
	 * Read the contents of a resource.
	 * @param connection - The MCP connection to use
	 * @param uri - The URI of the resource to read
	 * @returns The resource contents
	 */
	static async readResource(
		connection: MCPConnection,
		uri: string
	): Promise<MCPResourceRead> {
		try {
			const result = await connection.client.readResource({ uri });

			return {
				_meta: result._meta,
				contents: (result.contents ?? []) as MCPResourceRead['contents']
			};
		} catch (error) {
			console.error(`[MCPService][${connection.serverName}] Failed to read resource:`, error);

			throw error;
		}
	}

	/**
	 * Subscribe to updates for a resource.
	 * The server will send notifications/resources/updated when the resource changes.
	 * @param connection - The MCP connection to use
	 * @param uri - The URI of the resource to subscribe to
	 */
	static async subscribeResource(connection: MCPConnection, uri: string): Promise<void> {
		try {
			if (connection.client.getProtocolEra() === 'modern') {
				await this.listenToResource(connection, uri);
			} else {
				await connection.client.subscribeResource({ uri });
			}

			console.log(`[MCPService][${connection.serverName}] Subscribed to resource: ${uri}`);
		} catch (error) {
			console.error(
				`[MCPService][${connection.serverName}] Failed to subscribe to resource:`,
				error
			);

			throw error;
		}
	}

	/**
	 * Check if a connection supports resources.
	 * Per MCP spec: presence of the `resources` key (even as empty object `{}`) indicates support.
	 * Empty object means resources are supported but no sub-features (subscribe, listChanged).
	 *
	 * @param connection - The MCP connection to check
	 * @returns Whether the server declares the resources capability
	 */
	static supportsResources(connection: MCPConnection): boolean {
		// Per MCP spec: "Servers that support resources MUST declare the resources capability"
		// The presence of the key indicates support, even if it's an empty object
		return connection.serverCapabilities?.resources !== undefined;
	}

	/**
	 * Check if a connection supports resource subscriptions.
	 * @param connection - The MCP connection to check
	 * @returns Whether the server supports resource subscriptions
	 */
	static supportsResourceSubscriptions(connection: MCPConnection): boolean {
		return !!connection.serverCapabilities?.resources?.subscribe;
	}

	/**
	 * Unsubscribe from updates for a resource.
	 * @param connection - The MCP connection to use
	 * @param uri - The URI of the resource to unsubscribe from
	 */
	static async unsubscribeResource(connection: MCPConnection, uri: string): Promise<void> {
		try {
			if (connection.client.getProtocolEra() === 'modern') {
				await connection.resourceSubscriptions?.get(uri)?.close();
				connection.resourceSubscriptions?.delete(uri);
			} else {
				await connection.client.unsubscribeResource({ uri });
			}

			if (mcpOptions().debug) {
				console.log(`[MCPService][${connection.serverName}] Unsubscribed from resource: ${uri}`);
			}
		} catch (error) {
			console.error(
				`[MCPService][${connection.serverName}] Failed to unsubscribe from resource:`,
				error
			);

			throw error;
		}
	}

	/** Headers wrapped for the proxy, which forwards only the ones under its prefix. */
	private static proxiedHeaders(headers: Record<string, string>): Record<string, string> {
		const { headerPrefix } = mcpProxy();

		return Object.fromEntries(
			Object.entries(headers).map(([key, value]) => [`${headerPrefix}${key}`, value])
		);
	}

	private static addRequestHeaders(
		requestHeaders: Headers,
		headers: HeadersInit,
		useProxy: boolean
	) {
		for (const [key, value] of new Headers(headers).entries()) {
			const proxiedKey =
				useProxy && !key.toLowerCase().startsWith(mcpProxy().headerPrefix)
					? `${mcpProxy().headerPrefix}${key}`
					: key;

			requestHeaders.set(proxiedKey, value);
		}
	}

	private static createDiagnosticFetch(
		serverName: string,
		config: MCPServerConfig,
		baseInit: RequestInit,
		targetUrl: URL,
		useProxy: boolean,
		onLog?: (log: MCPConnectionLog) => void
	): {
		fetch: typeof fetch;
		disable: () => void;
	} {
		let enabled = true;

		const logIfEnabled = (log: MCPConnectionLog) => {
			if (enabled) {
				onLog?.(log);
			}
		};

		return {
			disable: () => {
				enabled = false;
			},
			fetch: async (input, init) => {
				// Through the proxy every request goes to llama-server's /cors-proxy: the MCP
				// endpoint and, for a server that needs a sign-in, its OAuth discovery,
				// registration and token endpoints. The transport and the OAuth flow keep the
				// real URLs, so the resource they ask a token for and the discovery URLs they
				// derive are the server's own.
				if (useProxy && typeof window !== 'undefined') {
					const proxied = this.proxiedRequestUrl(input);

					if (proxied) input = proxied;
				}

				const startedAt = performance.now();
				const requestHeaders = new Headers(baseInit.headers);

				if (typeof Request !== 'undefined' && input instanceof Request) {
					this.addRequestHeaders(requestHeaders, input.headers, useProxy);
				}

				if (init?.headers) {
					this.addRequestHeaders(requestHeaders, init.headers, useProxy);
				}

				const request = this.createDiagnosticRequestDetails(
					input,
					init,
					baseInit,
					requestHeaders,
					Object.keys(config.headers ?? {})
				);
				const { method, url } = request;

				logIfEnabled(
					this.createLog(
						MCPConnectionPhase.INITIALIZING,
						`HTTP ${method} ${url}`,
						MCPLogLevel.INFO,
						{
							request,
							serverName
						}
					)
				);

				const proxyPath = useProxy ? mcpProxy().path : undefined;

				if (method === 'DELETE' && proxyPath && url.includes(proxyPath)) {
					const response = new Response(null, { status: 200, statusText: 'OK' });

					logIfEnabled(
						this.createLog(
							MCPConnectionPhase.INITIALIZING,
							`HTTP 200 ${method} ${url} (fake response)`,
							MCPLogLevel.INFO,
							{
								response: {
									durationMs: 0,
									isFake: true,
									status: response.status,
									statusText: response.statusText,
									url
								}
							}
						)
					);

					// fake response, bypass real fetch()
					return response;
				}

				try {
					const response = await fetch(input, {
						...baseInit,
						...init,
						headers: requestHeaders
					});
					const durationMs = Math.round(performance.now() - startedAt);

					logIfEnabled(
						this.createLog(
							MCPConnectionPhase.INITIALIZING,
							`HTTP ${response.status} ${method} ${url} (${durationMs}ms)`,
							response.ok ? MCPLogLevel.INFO : MCPLogLevel.WARN,
							{
								response: {
									durationMs,
									headers: sanitizeHeaders(response.headers, undefined, PARTIAL_REDACT_HEADERS),
									status: response.status,
									statusText: response.statusText,
									url
								}
							}
						)
					);

					return response;
				} catch (error) {
					const durationMs = Math.round(performance.now() - startedAt);

					logIfEnabled(
						this.createLog(
							MCPConnectionPhase.ERROR,
							`HTTP ${method} ${url} failed: ${formatDiagnosticErrorMessage(error)}`,
							MCPLogLevel.ERROR,
							{
								browser: this.getBrowserContext(targetUrl, useProxy),
								durationMs,
								error: this.summarizeError(error),
								hints: this.getConnectionHints(targetUrl, config, error),
								request,
								serverName
							}
						)
					);

					throw error;
				}
			}
		};
	}

	private static createDiagnosticRequestDetails(
		input: RequestInfo | URL,
		init: RequestInit | undefined,
		baseInit: RequestInit,
		requestHeaders: Headers,
		extraRedactedHeaders?: Iterable<string>
	): DiagnosticRequestDetails {
		const body = getRequestBody(input, init);
		const details: DiagnosticRequestDetails = {
			body: summarizeRequestBody(body),
			credentials: init?.credentials ?? baseInit.credentials,
			headers: sanitizeHeaders(requestHeaders, extraRedactedHeaders, PARTIAL_REDACT_HEADERS),
			method: getRequestMethod(input, init, baseInit).toUpperCase(),
			mode: init?.mode ?? baseInit.mode,
			url: getRequestUrl(input)
		};
		const jsonRpcMethods = extractJsonRpcMethods(body);

		if (jsonRpcMethods) {
			details.jsonRpcMethods = jsonRpcMethods;
		}

		return details;
	}

	/**
	 * Create a connection log entry for phase tracking.
	 *
	 * @param phase - The connection phase this log belongs to
	 * @param message - Human-readable log message
	 * @param level - Log severity level (default: INFO)
	 * @param details - Optional structured details for debugging
	 * @returns Formatted connection log entry
	 */
	private static createLog(
		phase: MCPConnectionPhase,
		message: string,
		level: MCPLogLevel = MCPLogLevel.INFO,
		details?: unknown
	): MCPConnectionLog {
		return {
			details,
			level,
			message,
			phase,
			timestamp: new Date()
		};
	}

	/**
	 * Extract server info from SDK Implementation type.
	 * Normalizes the SDK's server version response into our MCPServerInfo type.
	 *
	 * @param impl - Raw Implementation object from MCP SDK
	 * @returns Normalized server info or undefined if input is empty
	 */
	private static extractServerInfo(impl: Implementation | undefined): MCPServerInfo | undefined {
		if (!impl) {
			return undefined;
		}

		return {
			description: impl.description,
			icons: (impl.icons as MCPIcon[] | undefined)?.map((icon) => ({
				mimeType: icon.mimeType,
				sizes: icon.sizes,
				src: icon.src,
				theme: icon.theme
			})),
			name: impl.name,
			title: impl.title,
			version: impl.version,
			websiteUrl: impl.websiteUrl
		};
	}

	private static formatSingleContent(content: ToolResultContentItem): string {
		if (content.type === MCPContentType.TEXT && content.text) {
			return content.text;
		}

		if (content.type === MCPContentType.IMAGE && content.data) {
			return `data:${content.mimeType ?? DEFAULT_IMAGE_MIME_TYPE};base64,${content.data}`;
		}

		if (content.type === MCPContentType.RESOURCE && content.resource) {
			const resource = content.resource;

			if (resource.text) return resource.text;

			if (resource.blob) return resource.blob;

			return JSON.stringify(resource);
		}

		if (content.data && content.mimeType) {
			return `data:${content.mimeType};base64,${content.data}`;
		}

		return JSON.stringify(content);
	}

	/**
	 * Format tool result content items to a single string.
	 * Handles text, image (base64 data URL), and embedded resource content types.
	 *
	 * @param result - Raw tool call result from MCP SDK
	 * @returns Concatenated string representation of all content items
	 */
	private static formatToolResult(result: ToolCallResult): string {
		const content = result.content;

		if (!Array.isArray(content)) return '';

		const formatted = content
			.map((item) => this.formatSingleContent(item))
			.filter(Boolean)
			.join('\n');

		if (formatted !== '') {
			return formatted;
		}

		if (result.structuredContent && typeof result.structuredContent === 'object') {
			return JSON.stringify(result.structuredContent);
		}

		return '';
	}

	private static getBrowserContext(
		targetUrl: URL,
		useProxy: boolean
	): Record<string, unknown> | undefined {
		if (typeof window === 'undefined') {
			return undefined;
		}

		return {
			isSecureContext: window.isSecureContext,
			location: window.location.href,
			origin: window.location.origin,
			protocol: window.location.protocol,
			sameOrigin: window.location.origin === targetUrl.origin,
			targetOrigin: targetUrl.origin,
			targetProtocol: targetUrl.protocol,
			useProxy
		};
	}

	private static getConnectionHints(
		targetUrl: URL,
		config: MCPServerConfig,
		error: unknown
	): string[] {
		const hints: string[] = [];
		const message = error instanceof Error ? error.message : String(error);
		const headerNames = Object.keys(config.headers ?? {});

		if (typeof window !== 'undefined') {
			if (
				window.location.protocol === 'https:' &&
				targetUrl.protocol === 'http:' &&
				!config.useProxy
			) {
				hints.push(
					'The page is running over HTTPS but the MCP server is HTTP. Browsers often block this as mixed content; enable the proxy or use HTTPS/WSS for the MCP server.'
				);
			}

			if (window.location.origin !== targetUrl.origin && !config.useProxy) {
				hints.push(
					'This is a cross-origin browser request. If the server is reachable from curl or Node but not from the browser, missing CORS headers are the most likely cause.'
				);
			}
		}

		if (headerNames.length > 0) {
			hints.push(
				`Custom request headers are configured (${headerNames.join(', ')}). That triggers a CORS preflight, so the server must allow OPTIONS and include the matching Access-Control-Allow-Headers response.`
			);
		}

		if (config.credentials && config.credentials !== 'omit') {
			hints.push(
				'Credentials are enabled for this connection. Cross-origin credentialed requests need Access-Control-Allow-Credentials: true and cannot use a wildcard Access-Control-Allow-Origin.'
			);
		}

		if (message.includes('Failed to fetch')) {
			hints.push(
				'"Failed to fetch" is a browser-level network failure. Common causes are CORS rejection, mixed-content blocking, certificate/TLS errors, DNS failures, or nothing listening on the target port.'
			);
		}

		return hints;
	}

	/**
	 * Whether a negotiated connect failed on the server/discover probe itself:
	 * HTTP 5xx, an unusable reply or no reply in time. A 401 or 403 has its own
	 * error code and is not a probe failure. Neither is a probe that was aborted.
	 */
	private static isProbeFailure(error: unknown): boolean {
		return (
			sdk !== undefined &&
			error instanceof sdk.SdkError &&
			(error.code === sdk.SdkErrorCode.EraNegotiationFailed ||
				error.code === sdk.SdkErrorCode.RequestTimeout) &&
			!isAbortError(error.cause)
		);
	}

	/**
	 * Keep a subscriptions/listen stream open on a stateless connection.
	 * The SDK reports that a stream ended but does not listen again, so a stream cut by
	 * the server or a proxy would stop its notifications for good.
	 * Stops when the subscription or the client is closed.
	 *
	 * @param accept - Takes the reopened stream in place of the closed one, false to drop it
	 */
	private static async keepListening(
		serverName: string,
		client: Client,
		subscription: McpSubscription,
		accept: (closed: McpSubscription, reopened: McpSubscription) => boolean = () => true
	): Promise<void> {
		let delay = MCP_RECONNECT.INITIAL_DELAY;

		while (true) {
			const openedAt = performance.now();

			// 'local' is our own close()
			if ((await subscription.closed) === 'local') {
				return;
			}

			// a stream that stayed open was cut, not refused: start the backoff again
			if (performance.now() - openedAt > MCP_RECONNECT.MAX_DELAY) {
				delay = MCP_RECONNECT.INITIAL_DELAY;
			}

			await new Promise((resolve) => setTimeout(resolve, delay));
			delay = Math.min(delay * MCP_RECONNECT.BACKOFF_MULTIPLIER, MCP_RECONNECT.MAX_DELAY);

			// closing the client ends its streams too, and a closed client has no negotiated protocol
			if (!client.transport || client.getProtocolEra() !== 'modern') {
				return;
			}

			try {
				const reopened = await client.listen(subscription.honoredFilter);

				if (!accept(subscription, reopened)) {
					await reopened.close();

					return;
				}

				subscription = reopened;
			} catch (error) {
				console.warn(
					`[MCPService][${serverName}] Failed to reopen the subscriptions/listen stream:`,
					error
				);
			}
		}
	}

	/**
	 * Open a subscriptions/listen stream for one resource.
	 * The stateless protocol has no resources/subscribe request.
	 */
	private static async listenToResource(connection: MCPConnection, uri: string): Promise<void> {
		if (connection.resourceSubscriptions?.has(uri)) {
			return;
		}

		const subscription = await connection.client.listen({ resourceSubscriptions: [uri] });

		if (!subscription.honoredFilter.resourceSubscriptions?.includes(uri)) {
			await subscription.close();

			throw new Error(`Server did not accept the subscription to ${uri}`);
		}

		connection.resourceSubscriptions ??= new Map();
		connection.resourceSubscriptions.set(uri, subscription);

		void this.keepListening(
			connection.serverName,
			connection.client,
			subscription,
			(closed, reopened) => {
				// unsubscribed, or subscribed again, while the stream was down
				if (connection.resourceSubscriptions?.get(uri) !== closed) {
					return false;
				}

				connection.resourceSubscriptions.set(uri, reopened);

				return true;
			}
		);
	}

	/**
	 * Walk a cursor-paginated MCP list endpoint, collecting every page.
	 */
	private static async paginate<T, R extends { nextCursor?: string }>(
		connection: MCPConnection,
		fetchPage: (cursor?: string) => Promise<R>,
		extract: (result: R) => T[]
	): Promise<T[]> {
		const all: T[] = [];

		let cursor: string | undefined;

		do {
			const result = await fetchPage(cursor);

			all.push(...extract(result));
			cursor = result.nextCursor;
		} while (cursor);

		return all;
	}

	private static summarizeError(error: unknown): Record<string, unknown> {
		if (error instanceof Error) {
			return {
				cause:
					error.cause instanceof Error
						? { message: error.cause.message, name: error.cause.name }
						: error.cause,
				message: error.message,
				name: error.name,
				stack: error.stack?.split('\n').slice(0, 6).join('\n')
			};
		}

		return { value: String(error) };
	}
}
