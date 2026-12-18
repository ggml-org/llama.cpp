import type { MCPConnectionPhase, MCPLogLevel, MCPTransportType } from './enums.js';
import type {
	CallToolResult,
	Client,
	ClientCapabilities as SDKClientCapabilities,
	ListChangedHandlers,
	GetPromptResult,
	Implementation as SDKImplementation,
	McpSubscription,
	Prompt,
	PromptMessage,
	ServerCapabilities as SDKServerCapabilities,
	Tool,
	Transport
} from '@modelcontextprotocol/client';

export type { Tool, CallToolResult, Prompt, GetPromptResult, PromptMessage, ListChangedHandlers };
export type ClientCapabilities = SDKClientCapabilities;
export type ServerCapabilities = SDKServerCapabilities;
export type Implementation = SDKImplementation;

/**
 * Log entry for connection events
 */
export interface MCPConnectionLog {
	timestamp: Date;
	phase: MCPConnectionPhase;
	message: string;
	details?: unknown;
	level: MCPLogLevel;
}

/** An icon a server publishes for itself or a resource, as the server sent it. */
export interface MCPIcon {
	src: string;
	mimeType?: string;
	sizes?: string[];
	theme?: 'light' | 'dark';
}

/**
 * Server information returned after initialization
 */
export interface MCPServerInfo {
	name: string;
	version: string;
	title?: string;
	description?: string;
	websiteUrl?: string;
	icons?: MCPIcon[];
}

/**
 * Callback for connection phase changes
 */
export type MCPPhaseCallback = (
	phase: MCPConnectionPhase,
	log: MCPConnectionLog,
	details?: {
		transportType?: MCPTransportType;
		serverInfo?: MCPServerInfo;
		serverCapabilities?: ServerCapabilities;
		clientCapabilities?: ClientCapabilities;
		protocolVersion?: string;
		instructions?: string;
	}
) => void;

/**
 * Represents an active MCP server connection.
 * Returned by MCPService.connect() and used for subsequent operations.
 */
export interface MCPConnection {
	client: Client;
	transport: Transport;
	tools: Tool[];
	serverName: string;
	transportType: MCPTransportType;
	serverInfo?: MCPServerInfo;
	serverCapabilities?: ServerCapabilities;
	clientCapabilities?: ClientCapabilities;
	protocolVersion?: string;
	instructions?: string;
	connectionTimeMs: number;
	/** Configured timeout for individual requests (tool calls, etc.) in milliseconds */
	requestTimeoutMs: number;
	/** Open resource update streams by URI, stateless protocol only */
	resourceSubscriptions?: Map<string, McpSubscription>;
}

export type MCPServerConfig = {
	/** Unset: the transport the URL implies. */
	transport?: MCPTransportType;
	url: string;
	protocols?: string | string[];
	headers?: Record<string, string>;
	credentials?: RequestCredentials;
	handshakeTimeoutMs?: number;
	requestTimeoutMs?: number;
	capabilities?: ClientCapabilities;
	useProxy?: boolean;
};

/** How MCPService.connect() sets up a connection; each field is optional. */
export interface MCPConnectOptions {
	capabilities?: ClientCapabilities;
	clientInfo?: Implementation;
	listChangedHandlers?: ListChangedHandlers;
	onPhase?: MCPPhaseCallback;
}

export interface ToolCallParams {
	name: string;
	arguments: Record<string, unknown>;
}

export interface ToolExecutionResult {
	content: string;
	isError: boolean;
}

/** A resource as the server lists it; the app narrows the MIME types it knows. */
export interface MCPResourceEntry {
	uri: string;
	name: string;
	title?: string;
	description?: string;
	mimeType?: string;
	annotations?: {
		audience?: ('user' | 'assistant')[];
		priority?: number;
		lastModified?: string;
	};
	icons?: MCPIcon[];
	_meta?: Record<string, unknown>;
}

/** A resource template as the server lists it. */
export type MCPResourceTemplateEntry = Omit<MCPResourceEntry, 'uri'> & { uriTemplate: string };

/** What reading a resource returns: text or base64 blobs. */
export interface MCPResourceRead {
	contents: ({ uri: string; mimeType?: string } & ({ text: string } | { blob: string }))[];
	_meta?: Record<string, unknown>;
}
