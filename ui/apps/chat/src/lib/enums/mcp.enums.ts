// the MCP protocol's own enums live in the MCP client
export {
	MCPConnectionPhase,
	MCPContentType,
	MCPLogLevel,
	MCPRefType,
	MCPTransportType
} from '@ggml-org/llama-mcp';

/**
 * Health check status for MCP servers
 */
export enum HealthCheckStatus {
	CONNECTING = 'connecting',
	ERROR = 'error',
	IDLE = 'idle',
	SUCCESS = 'success'
}

/**
 * JSON Schema types used in MCP tool definitions
 */
export enum JsonSchemaType {
	ARRAY = 'array',
	BOOLEAN = 'boolean',
	NUMBER = 'number',
	OBJECT = 'object',
	STRING = 'string'
}
