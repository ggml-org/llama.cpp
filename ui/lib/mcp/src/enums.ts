/**
 * Connection lifecycle phases for MCP protocol
 */
export enum MCPConnectionPhase {
	CAPABILITIES_EXCHANGED = 'capabilities_exchanged',
	CONNECTED = 'connected',
	DISCONNECTED = 'disconnected',
	ERROR = 'error',
	IDLE = 'idle',
	INITIALIZING = 'initializing',
	LISTING_TOOLS = 'listing_tools',
	TRANSPORT_CREATING = 'transport_creating',
	TRANSPORT_READY = 'transport_ready'
}

/**
 * Log level for connection events
 */
export enum MCPLogLevel {
	ERROR = 'error',
	INFO = 'info',
	WARN = 'warn'
}

/**
 * Transport types for MCP connections
 */
export enum MCPTransportType {
	SSE = 'sse',
	STREAMABLE_HTTP = 'streamable_http',
	WEBSOCKET = 'websocket'
}

/**
 * Content types for MCP tool results
 */
export enum MCPContentType {
	IMAGE = 'image',
	RESOURCE = 'resource',
	TEXT = 'text'
}

/**
 * Reference types for MCP completions
 */
export enum MCPRefType {
	PROMPT = 'ref/prompt',
	RESOURCE = 'ref/resource'
}
