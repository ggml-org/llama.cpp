/**
 * The MCP extension's own types. The protocol's types (connections, tools,
 * prompts, resources as a server sends them) come from `@ggml-org/llama-mcp`.
 */

import type {
	MCPConnectionLog,
	MCPConnectionPhase,
	MCPResourceEntry,
	MCPResourceRead,
	MCPResourceTemplateEntry,
	MCPServerConfig,
	MCPServerInfo,
	MCPTransportType,
	Tool
} from '@ggml-org/llama-mcp';
import type { HealthCheckStatus } from '#lib/extensions/mcp/enums.ts';
import type { MimeTypeUnion } from '#lib/types/common.js';

/** A server's entry with its MIME type read as one the app knows; a server may send any string. */
type WithKnownMimeType<T> = T extends unknown
	? Omit<T, 'mimeType'> & { mimeType?: MimeTypeUnion }
	: never;

/** A resource a server lists. */
export type MCPResource = WithKnownMimeType<MCPResourceEntry>;

/** A resource template a server lists. */
export type MCPResourceTemplate = WithKnownMimeType<MCPResourceTemplateEntry>;

/** A part of a read resource: text, or a base64 blob. */
export type MCPResourceContent = WithKnownMimeType<MCPResourceRead['contents'][number]>;

/**
 * Detailed capabilities information
 */
export interface MCPCapabilitiesInfo {
	server: {
		tools?: { listChanged?: boolean };
		prompts?: { listChanged?: boolean };
		resources?: { subscribe?: boolean; listChanged?: boolean };
		logging?: boolean;
		completions?: boolean;
		tasks?: boolean;
	};
	client: {
		roots?: { listChanged?: boolean };
		sampling?: boolean;
		elicitation?: { form?: boolean; url?: boolean };
		tasks?: boolean;
	};
}

/**
 * Prompt information for display
 */
export interface MCPPromptInfo {
	name: string;
	description?: string;
	title?: string;
	serverName: string;
	arguments?: Array<{
		name: string;
		description?: string;
		required?: boolean;
	}>;
}

/**
 * Extended health check state with detailed connection info
 */
export type HealthCheckState =
	| { status: HealthCheckStatus.IDLE }
	| {
			status: HealthCheckStatus.CONNECTING;
			phase: MCPConnectionPhase;
			logs: MCPConnectionLog[];
	  }
	| {
			status: HealthCheckStatus.ERROR;
			message: string;
			phase?: MCPConnectionPhase;
			logs: MCPConnectionLog[];
	  }
	| {
			status: HealthCheckStatus.SUCCESS;
			tools: Pick<Tool, 'description' | 'name' | 'title'>[];
			/** How many prompts the server offers; unset when it offers none or could not list them. */
			promptCount?: number;
			/** How many resources the server offers, its templates included; unset as for prompts. */
			resourceCount?: number;
			serverInfo?: MCPServerInfo;
			capabilities?: MCPCapabilitiesInfo;
			transportType?: MCPTransportType;
			protocolVersion?: string;
			instructions?: string;
			connectionTimeMs?: number;
			logs: MCPConnectionLog[];
	  };

/**
 * Health check parameters
 */
export interface HealthCheckParams {
	id: string;
	enabled: boolean;
	url: string;
	headers?: string;
	useProxy?: boolean;
}

export type MCPClientConfig = {
	servers: Record<string, MCPServerConfig>;
	requestTimeoutMs?: number;
};

export type MCPToolCall = {
	id: string;
	function: {
		name: string;
		arguments: string | Record<string, unknown>;
	};
};

/**
 * Pre-defined recommended MCP server shown to the user in picker UIs.
 * Intentionally minimal: rendering must never trigger a network call to
 * the upstream server until the user explicitly adds it.
 */
export interface RecommendedMCPServer {
	id: string;
	name: string;
	description: string;
	url: string;
	/** Local asset path (e.g. "/recommended-mcp/context7.png") for the card favicon. Used regardless of theme. */
	iconUrl?: string;
	/** Light-theme favicon (e.g. "/recommended-mcp/github-light.png"). Preferred over `iconUrl` when paired with `iconUrlDark`. */
	iconUrlLight?: string;
	/** Dark-theme favicon (e.g. "/recommended-mcp/github-dark.png"). Preferred over `iconUrl` when paired with `iconUrlLight`. */
	iconUrlDark?: string;
	/** When true, picking this recommendation also flips the form's "Authorization" switch on so the user can paste a Bearer token right away. */
	needsAuthorization?: boolean;
}

/**
 * Resource information for display in UI
 */
export type MCPResourceInfo = Omit<MCPResource, '_meta'> & { serverName: string };

/**
 * Resource template information for display in UI
 */
export type MCPResourceTemplateInfo = Omit<MCPResourceTemplate, '_meta'> & { serverName: string };

/**
 * Cached resource content with metadata
 */
export interface MCPCachedResource {
	resource: MCPResourceInfo;
	content: MCPResourceContent[];
	fetchedAt: Date;
	/** Whether this resource has an active subscription */
	subscribed?: boolean;
}

/**
 * Resource attachment for chat context
 */
export interface MCPResourceAttachment {
	id: string;
	resource: MCPResourceInfo;
	content?: MCPResourceContent[];
	loading?: boolean;
	error?: string;
}

/**
 * State for resource subscriptions
 */
export interface MCPResourceSubscription {
	uri: string;
	serverName: string;
	subscribedAt: Date;
	lastUpdate?: Date;
}

/**
 * Aggregated resources state per server
 */
export interface MCPServerResources {
	serverName: string;
	resources: MCPResource[];
	templates: MCPResourceTemplate[];
	lastFetched?: Date;
	loading: boolean;
	error?: string;
}
